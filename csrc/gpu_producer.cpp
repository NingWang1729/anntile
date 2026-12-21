/*
 * anntile: tiled storage of AnnData counts
 * Copyright (C) 2026 Ning Wang
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

// A worker decodes several batches into shared scratch space, then fills ring slots
// one batch at a time. The host condition variable coordinates slot ownership.
// CUDA events order device work that may still be running when the host advances.
#include "gpu_producer.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>

#include "cuda_util.h"
#include "gpu_kernels.h"

namespace anntile {

GpuProducer::GpuProducer(std::shared_ptr<const GpuTiles> tiles, const anntile_gpu_producer_desc &d,
                         anntile_alloc_fn alloc, void *context)
    : tiles_(std::move(tiles)), nnz_(d.nnz), covariates_(d.covariates), C_(tiles_->cell_block()),
      n_genes_(tiles_->n_genes()), n_cov_(d.covariates ? d.n_covariates : 0), width_(n_genes_ + n_cov_),
      k_(d.blocks_per_batch), n_batches_(d.n_batches), g_(d.decode_batches), n_slots_(d.n_slots),
      device_(tiles_->device()) {
  // Settings are checked by the Python side (anntile/_gpu_producer.py); these checks keep a bad call from reading or
  // writing out of bounds
  check_settings(d);
  check_current_device(device_);
  ids_.assign(d.block_ids, d.block_ids + n_batches_ * k_);
  slots_.assign(d.slots, d.slots + n_slots_);
  allocate_scratch(alloc, context);
  make_device_objects();
  try {
    thread_ = std::thread(&GpuProducer::run, this);
  } catch (...) {
    release_device_objects();  // The destructor does not run
    throw;
  }
}

GpuProducer::~GpuProducer() { close(); }

void GpuProducer::check_settings(const anntile_gpu_producer_desc &d) const {
  if (!tiles_->loaded() || !d.nnz) throw std::invalid_argument("a GPU producer needs loaded tiles and their nnz");
  if (k_ < 1 || n_batches_ < 0 || (n_batches_ && !d.block_ids) || g_ < 1 || n_slots_ < 2 || !d.slots ||
      (d.covariates && d.n_covariates < 1))
    throw std::invalid_argument("invalid GPU producer settings");
  for (int64_t i = 0; i < n_batches_ * k_; ++i)
    if (d.block_ids[i] < 0 || d.block_ids[i] >= tiles_->sizes().n_blocks)
      throw std::invalid_argument("block ids must be 0 to the read blocks - 1");
  for (int64_t s = 0; s < n_slots_; ++s)
    if (!d.slots[s]) throw std::invalid_argument("a ring slot is NULL");
}

void GpuProducer::allocate_scratch(anntile_alloc_fn alloc, void *context) {
  if (!alloc) throw std::invalid_argument("a GPU producer needs an allocator");
  const int64_t n = std::min(g_, std::max<int64_t>(n_batches_, 1)) * k_;  // Blocks of the largest group
  decode_ = tiles_->decode_scratch(n, nullptr, alloc, context, true);
  host_ids_ = static_cast<int64_t *>(anntile::allocate(alloc, context, n * 8, true, true));
  device_ids_ = static_cast<int64_t *>(anntile::allocate(alloc, context, n * 8, false, true));
  for (int k = 0; k < GpuTiles::KINDS; ++k)
    rows_[k] = static_cast<uint8_t *>(anntile::allocate(alloc, context, n * tiles_->sizes().chunk_bytes[k], false,
                                                        true));
}

void GpuProducer::make_device_objects() {
  // On failure the destructor does not run, so free what was made
  events_.resize(n_slots_);
  try {
    for (auto &e : events_) {
      check_cuda(cudaEventCreateWithFlags(&e.ready, cudaEventDisableTiming), "cudaEventCreate");
      check_cuda(cudaEventCreateWithFlags(&e.free, cudaEventDisableTiming), "cudaEventCreate");
    }
    check_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreate");
    // The scratch and the ring were allocated on the caller's stream, and a previous producer's consumer may still be
    // using the ring: wait for the work queued on the device so far before the thread writes them
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
  } catch (...) {
    release_device_objects();  // The destructor does not run
    throw;
  }
}

void GpuProducer::release_device_objects() {
  if (stream_) cudaStreamSynchronize(stream_);
  for (auto &e : events_) {
    if (e.ready) cudaEventDestroy(e.ready);
    if (e.free) cudaEventDestroy(e.free);
  }
  if (stream_) cudaStreamDestroy(stream_);
}

int64_t GpuProducer::next(void *stream) {
  std::unique_lock<std::mutex> lock(mutex_);
  if (closed_) throw std::invalid_argument("the producer is closed");
  use_consumer_stream(stream);
  // The current device decides which device's legacy default stream a NULL stream is
  check_current_device(device_);
  auto consumer = static_cast<cudaStream_t>(stream);

  // The consumer is done queuing work on the batch it holds: its slot is free once its stream passes this point
  if (held_ >= 0) {
    check_cuda(cudaEventRecord(events_[held_ % n_slots_].free, consumer), "cudaEventRecord");
    released_ = held_ + 1;
    held_ = -1;
    changed_.notify_all();
  }

  // Wait until the next batch is made, the batches ran out, or it failed
  auto ready = [&] { return next_out_ < made_ || next_out_ >= n_batches_ || next_out_ >= error_batch_ || stop_; };
  if (!ready()) {
    auto t0 = std::chrono::steady_clock::now();
    changed_.wait(lock, ready);
    stats_.consumer_wait_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ++stats_.consumer_waits;
  }
  if (stop_) throw std::invalid_argument("the producer is closed");
  if (next_out_ < made_) {
    held_ = next_out_++;
    check_cuda(cudaStreamWaitEvent(consumer, events_[held_ % n_slots_].ready, 0), "cudaStreamWaitEvent");
    return held_ % n_slots_;
  }
  // Rethrown here, so the caller sees the thread's exception with its type
  if (next_out_ >= error_batch_) std::rethrow_exception(error_);
  return -1;
}

void GpuProducer::use_consumer_stream(void *stream) {
  // Slots are released on, and made ready for, the consumer's stream: work on another stream would not be ordered
  if (!has_consumer_stream_) {
    consumer_stream_ = stream;
    has_consumer_stream_ = true;
  } else if (stream != consumer_stream_) {
    throw std::invalid_argument("batches must be taken on one CUDA stream (torch's current stream at the first "
                                "batch); this call is on another");
  }
}

void GpuProducer::close() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (closed_) return;
    closed_ = stop_ = true;
    changed_.notify_all();
  }
  if (thread_.joinable()) thread_.join();
  // Nothing may still write a slot or read the scratch once the caller releases them
  release_device_objects();
}

void GpuProducer::stats(anntile_producer_stats *out) {
  std::lock_guard<std::mutex> lock(mutex_);
  *out = stats_;
}

void GpuProducer::run() {
  int64_t first = 0;
  try {
    check_cuda(cudaSetDevice(device_), "cudaSetDevice");
    for (; first < n_batches_; first += g_) {
      make_group(first, std::min(g_, n_batches_ - first));
      std::lock_guard<std::mutex> lock(mutex_);
      if (stop_) return;
    }
  } catch (...) {
    // The failed batch is the first of the group not made yet
    std::lock_guard<std::mutex> lock(mutex_);
    fail(made_, std::current_exception());
  }
}

void GpuProducer::make_group(int64_t first, int64_t count) {
  // The previous group's scatters (paced by the consumer releasing slots) read the rows and ids rewritten here
  check_cuda(cudaStreamSynchronize(stream_), "cudaStreamSynchronize");
  // Decode several batches in one call to amortize the launch cost. The
  // scratch rows belong to the group. Only the final dense output needs a
  // free ring slot, so the consumer can still release one batch at a time.
  const int64_t n = count * k_;
  std::copy_n(ids_.begin() + first * k_, n, host_ids_);
  check_cuda(cudaMemcpyAsync(device_ids_, host_ids_, n * 8, cudaMemcpyHostToDevice, stream_), "cudaMemcpyAsync");

  // Decode every block of the group and check every chunk before any scatter reads the rows
  tiles_->queue_decode(n, host_ids_, rows_[0], rows_[1], decode_, stream_);
  check_cuda(cudaStreamSynchronize(stream_), "cudaStreamSynchronize");
  tiles_->check_decoded(decode_);

  for (int64_t b = 0; b < count; ++b) {
    if (!wait_for_slot(first + b)) return;
    make_batch(first + b, b);
    publish();
  }
}

// in_group selects the decoded rows in scratch. The absolute batch number i selects
// the ring slot. Group and ring boundaries need not coincide.
void GpuProducer::make_batch(int64_t i, int64_t in_group) {
  const int64_t slot = i % n_slots_;
  float *out = slots_[slot];
  const auto &chunk_bytes = tiles_->sizes().chunk_bytes;

  // Overwrite the slot only after the consumer's stream is done with its previous batch (an event never recorded, on
  // the first pass over the ring, is passed at once)
  check_cuda(cudaStreamWaitEvent(stream_, events_[slot].free, 0), "cudaStreamWaitEvent");
  check_cuda(cudaMemsetAsync(out, 0, k_ * C_ * width_ * sizeof(float), stream_), "cudaMemsetAsync");
  const int64_t *ids = device_ids_ + in_group * k_;
  launch_scatter(ids, rows_[0] + in_group * k_ * chunk_bytes[0], chunk_bytes[0],
                 reinterpret_cast<const uint16_t *>(rows_[1] + in_group * k_ * chunk_bytes[1]), chunk_bytes[1], nnz_,
                 n_genes_, n_genes_, width_, C_, k_, out, stream_);
  check_cuda(cudaGetLastError(), "scatter kernel launch");
  if (n_cov_) {
    launch_gather_covariates(ids, C_, k_, covariates_, n_cov_, out + n_genes_, width_, stream_);
    check_cuda(cudaGetLastError(), "covariate kernel launch");
  }
  check_cuda(cudaEventRecord(events_[slot].ready, stream_), "cudaEventRecord");
}

bool GpuProducer::wait_for_slot(int64_t i) {
  // Slot i % n_slots holds batch i - n_slots until the consumer releases it
  std::unique_lock<std::mutex> lock(mutex_);
  changed_.wait(lock, [&] { return i < released_ + n_slots_ || stop_; });
  return !stop_;
}

// The ready event has been queued. Wake the consumer so its stream can wait for that
// event without blocking this worker until the scatter kernel finishes.
void GpuProducer::publish() {
  std::lock_guard<std::mutex> lock(mutex_);
  ++made_;
  ++stats_.batches;
  changed_.notify_all();
}

void GpuProducer::fail(int64_t i, std::exception_ptr error) {
  // The caller holds mutex_
  error_batch_ = i;
  error_ = std::move(error);
  changed_.notify_all();
}

}  // namespace anntile
