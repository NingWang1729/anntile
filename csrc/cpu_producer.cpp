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

// Each worker turns scheduled cell blocks into dense batches in a shared ring.
// Workers can finish in any order. The consumer advances in schedule order and
// releases each slot before a later batch may overwrite it.
#include "cpu_producer.h"

#include <time.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <string>

namespace anntile {

namespace {

// This thread's CPU seconds (user + system) so far
double thread_cpu_s() {
  timespec t{};
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
  return t.tv_sec + 1e-9 * t.tv_nsec;
}

// One chunk a batch needs: where it is stored and where its decompressed bytes go
struct ChunkRequest {
  const ShardedArray *array;
  ChunkLocation where;
  uint8_t *dst;
};

// A producer thread's own CUDA stream on the ring's device (none for a host ring), synchronized and destroyed when the
// thread ends, so no copy from the thread's host buffers is in flight after it is joined
class ThreadStream {
 public:
  explicit ThreadStream(int device) : device_(device) {}
  ~ThreadStream() {
#ifdef ANNTILE_WITH_CUDA
    if (stream_) {
      cudaStreamSynchronize(stream_);
      cudaStreamDestroy(stream_);
    }
#endif
  }
  ThreadStream(const ThreadStream &) = delete;
  ThreadStream &operator=(const ThreadStream &) = delete;

  // Make the stream (the thread's current device becomes the ring's)
  void start() {
#ifdef ANNTILE_WITH_CUDA
    if (device_ < 0) return;
    check_cuda(cudaSetDevice(device_), "cudaSetDevice");
    check_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreate");
#endif
  }
  void *get() const { return stream_; }

 private:
  int device_;
#ifdef ANNTILE_WITH_CUDA
  cudaStream_t stream_ = nullptr;
#else
  void *stream_ = nullptr;
#endif
};

}  // namespace

struct CpuProducer::SlotEvents {
#ifdef ANNTILE_WITH_CUDA
  cudaEvent_t ready = nullptr;  // Recorded on a producer stream after the slot's copy to the device
  cudaEvent_t free = nullptr;   // Recorded on the consumer's stream when the consumer releases the slot
#endif
};

struct CpuProducer::BlockPlan {
  const StoreIndex *store;
  int64_t local;      // Its block in the store
  int64_t nnz_at;     // Its first byte in Scratch::nnz: one row of G counts per read gene block
  int64_t entry_at;   // Its first entry in Scratch::idx and Scratch::dat, or -1 if it has no entries
};

struct CpuProducer::Scratch {
  std::vector<uint8_t> nnz, idx, dat, raw;
  std::vector<BlockPlan> blocks;            // Per block of the batch, in batch order
  std::vector<ChunkRequest> requests;       // Chunks to read from their files
  std::vector<ChunkRequest> held_requests;  // Chunks held in memory: decompressed from there
  std::unique_ptr<ZSTD_DCtx, size_t (*)(ZSTD_DCtx *)> dctx{ZSTD_createDCtx(), ZSTD_freeDCtx};
};

CpuProducer::CpuProducer(std::vector<std::shared_ptr<StoreIndex>> stores, const anntile_cpu_producer_desc &d)
    : stores_(std::move(stores)), covariates_(d.covariates), n_genes_(d.n_genes), n_cov_(d.n_covariates),
      k_(d.blocks_per_batch), n_batches_(d.n_batches), n_slots_(d.n_slots) {
  // Settings are checked by the Python side (anntile/_cpu_producer.py); these checks keep a bad call from reading or
  // writing out of bounds
  if (stores_.empty()) throw std::invalid_argument("a producer needs at least one store");
  C_ = stores_[0]->C_;
  for (auto &st : stores_) {
    if (st->C_ != C_) throw std::invalid_argument("the stores must have the same cells per block");
    if (!st->panel.empty() && static_cast<int64_t>(st->panel.size()) != n_genes_)
      throw std::invalid_argument("panel width mismatch");
    if (n_genes_ < 1 || n_genes_ > std::min(st->n_genes_, st->gene_blocks_read_ * st->G_))
      throw std::invalid_argument("n_genes must be 1 to the genes of the gene blocks each store reads");
    block_starts_.push_back(n_blocks_);
    n_blocks_ += st->blocks_read_;
  }
  if (k_ < 1 || n_batches_ < 0 || d.threads < 1 || n_slots_ < d.threads + 2 || n_cov_ < 0 ||
      (n_cov_ > 0 && !covariates_) || (n_batches_ > 0 && !d.block_ids) || !d.host_slots)
    throw std::invalid_argument("invalid producer settings");
  width_ = n_genes_ + n_cov_;

  // Block ids are copied; each must name a read block
  ids_.assign(d.block_ids, d.block_ids + n_batches_ * k_);
  for (int64_t id : ids_)
    if (id < 0 || id >= n_blocks_) throw std::invalid_argument("block ids must be 0 to the stores' read blocks - 1");
  slots_.assign(d.host_slots, d.host_slots + n_slots_);
  for (float *slot : slots_)
    if (!slot) throw std::invalid_argument("a ring slot is NULL");
  slot_batch_.assign(n_slots_, -1);
  start_device_ring(d);
  start_threads(d.threads);
}

CpuProducer::~CpuProducer() { close(); }

int64_t CpuProducer::next(void *stream) {
  std::unique_lock<std::mutex> lock(mutex_);
  if (closed_) throw std::invalid_argument("the producer is closed");
  if (device_ >= 0) check_consumer_stream(stream);

  // The consumer is done with the batch it holds: release its slot
  if (held_ >= 0) {
    if (device_ >= 0) release_on_device(held_ % n_slots_, stream);
    released_ = held_ + 1;
    held_ = -1;
    changed_.notify_all();
  }

  // Wait until the next batch is published, the batches ran out, or a batch at or before it failed
  auto ready = [&] {
    return is_published(next_out_) || next_out_ >= n_batches_ || next_out_ >= error_batch_ || stop_;
  };
  if (!ready()) {
    auto t0 = std::chrono::steady_clock::now();
    changed_.wait(lock, ready);
    stats_.consumer_wait_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ++stats_.consumer_waits;
  }
  if (stop_) throw std::invalid_argument("the producer is closed");
  if (is_published(next_out_)) {
    held_ = next_out_++;
    if (device_ >= 0) wait_on_device(held_ % n_slots_, stream);
    return held_ % n_slots_;
  }
  // Rethrown here, so the caller sees the thread's exception with its type (a damaged store, an unreadable file)
  if (next_out_ >= error_batch_) std::rethrow_exception(error_);
  return -1;
}

void CpuProducer::close() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (closed_) return;
    closed_ = stop_ = true;
    changed_.notify_all();
  }
  for (auto &t : threads_)
    if (t.joinable()) t.join();
  close_device_ring();
}

void CpuProducer::stats(anntile_producer_stats *out) {
  std::lock_guard<std::mutex> lock(mutex_);
  *out = stats_;
}

void CpuProducer::start_threads(int64_t threads) {
  // If a thread cannot start, stop and join those already running before rethrowing: a joinable std::thread
  // destroyed while the constructor unwinds would end the process
  try {
    for (int64_t t = 0; t < threads; ++t) threads_.emplace_back(&CpuProducer::run, this);
  } catch (...) {
    close();
    throw;
  }
}

// One scratch area and decompression context per worker allow concurrent reads.
// For device output the previous transfer must finish reading the host slot before reuse.
void CpuProducer::run() {
  Scratch scratch;
  ThreadStream stream(device_);
  int64_t i = -1;
  try {
    if (!scratch.dctx) throw std::runtime_error("ZSTD_createDCtx failed (out of memory)");
    stream.start();
    double cpu0 = thread_cpu_s();
    while ((i = claim()) >= 0) {
      if (!can_make(i)) break;
      if (device_ >= 0) wait_for_host_buffer(i % n_slots_);
      make_batch(i, slots_[i % n_slots_], scratch);
      if (device_ >= 0) copy_to_device(i, stream.get());
      const double cpu1 = thread_cpu_s();
      publish(i, cpu1 - cpu0);
      cpu0 = cpu1;
    }
  } catch (...) {
    fail(i, std::current_exception());
  }
}

void CpuProducer::start_device_ring(const anntile_cpu_producer_desc &d) {
  if (d.device < 0) {
    if (d.device_slots) throw std::invalid_argument("device_slots need a device");
    return;
  }
#ifndef ANNTILE_WITH_CUDA
  throw std::invalid_argument("this anntile library was built without CUDA, so it has no device ring: build it with a "
                              "CUDA toolkit, or keep batches on the host");
#else
  if (!d.device_slots) throw std::invalid_argument("a device ring needs device_slots");
  device_slots_.assign(d.device_slots, d.device_slots + n_slots_);
  for (float *slot : device_slots_)
    if (!slot) throw std::invalid_argument("a device ring slot is NULL");
  device_ = d.device;
  events_.resize(n_slots_);
  try {
    check_current_device(device_);
    for (auto &e : events_) {
      // Threads wait on the host for ready events: blocking sync sleeps instead of spinning on a CPU core
      check_cuda(cudaEventCreateWithFlags(&e.ready, cudaEventDisableTiming | cudaEventBlockingSync),
                 "cudaEventCreate");
      check_cuda(cudaEventCreateWithFlags(&e.free, cudaEventDisableTiming), "cudaEventCreate");
    }
    // The ring's buffers may still be read or written by work queued before this producer (the previous epoch's
    // consumer, or the allocator's last user): wait for it before the threads write them
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
  } catch (...) {
    close_device_ring();
    throw;
  }
#endif
}

void CpuProducer::close_device_ring() {
#ifdef ANNTILE_WITH_CUDA
  // The threads are joined and their streams synchronized; events still awaited by the consumer's stream are released
  // by CUDA once that work is done
  for (auto &e : events_) {
    if (e.ready) cudaEventDestroy(e.ready);
    if (e.free) cudaEventDestroy(e.free);
    e.ready = e.free = nullptr;
  }
#endif
}

void CpuProducer::check_consumer_stream(void *stream) {
  // Slots are released on, and made ready for, the consumer's stream: work on another stream would not be ordered
  if (!has_consumer_stream_) {
    consumer_stream_ = stream;
    has_consumer_stream_ = true;
  } else if (stream != consumer_stream_) {
    throw std::invalid_argument("batches of a device ring must be taken on one CUDA stream (torch's current stream "
                                "at the first batch); this call is on another");
  }
}

void CpuProducer::release_on_device(int64_t slot, void *stream) {
#ifdef ANNTILE_WITH_CUDA
  // The current device decides which device's legacy default stream a NULL stream is
  check_current_device(device_);
  check_cuda(cudaEventRecord(events_[slot].free, static_cast<cudaStream_t>(stream)), "cudaEventRecord");
#endif
}

void CpuProducer::wait_on_device(int64_t slot, void *stream) {
#ifdef ANNTILE_WITH_CUDA
  check_current_device(device_);
  check_cuda(cudaStreamWaitEvent(static_cast<cudaStream_t>(stream), events_[slot].ready, 0), "cudaStreamWaitEvent");
#endif
}

void CpuProducer::wait_for_host_buffer(int64_t slot) {
#ifdef ANNTILE_WITH_CUDA
  // Normally long done; an event never recorded (the first pass over the ring) is passed at once
  check_cuda(cudaEventSynchronize(events_[slot].ready), "cudaEventSynchronize");
#endif
}

void CpuProducer::copy_to_device(int64_t i, void *thread_stream) {
#ifdef ANNTILE_WITH_CUDA
  // The copy waits on the device for the consumer's release of the slot's previous batch (a never-recorded free event,
  // on the first pass over the ring, is passed at once)
  const int64_t slot = i % n_slots_;
  auto stream = static_cast<cudaStream_t>(thread_stream);
  check_cuda(cudaStreamWaitEvent(stream, events_[slot].free, 0), "cudaStreamWaitEvent");
  check_cuda(cudaMemcpyAsync(device_slots_[slot], slots_[slot], k_ * C_ * width_ * sizeof(float),
                             cudaMemcpyHostToDevice, stream),
             "cudaMemcpyAsync");
  check_cuda(cudaEventRecord(events_[slot].ready, stream), "cudaEventRecord");
#endif
}

int64_t CpuProducer::claim() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (stop_ || next_claim_ >= n_batches_ || next_claim_ >= error_batch_) return -1;
  return next_claim_++;
}

bool CpuProducer::can_make(int64_t i) {
  // Batch i's slot is free once the consumer released the batch n_slots before it
  std::unique_lock<std::mutex> lock(mutex_);
  changed_.wait(lock, [&] { return stop_ || i < released_ + n_slots_ || i > error_batch_; });
  return !stop_ && i <= error_batch_;
}

// Workers can finish out of order. The slot number wraps every n_slots_
// batches, so only the absolute batch number distinguishes successive uses.
bool CpuProducer::is_published(int64_t i) const { return i < n_batches_ && slot_batch_[i % n_slots_] == i; }

// Record the absolute batch number because many batches use the same slot over time.
// A later batch finishing first must never make an earlier batch look ready.
void CpuProducer::publish(int64_t i, double cpu_s) {
  std::lock_guard<std::mutex> lock(mutex_);
  slot_batch_[i % n_slots_] = i;
  ++stats_.batches;
  stats_.cpu_s += cpu_s;
  changed_.notify_all();
}

void CpuProducer::fail(int64_t i, std::exception_ptr error) {
  // Keep the error of the lowest failed batch; a failure before the thread claimed any batch (setting it up) counts
  // as batch 0's, so the consumer's next call raises it
  std::lock_guard<std::mutex> lock(mutex_);
  const int64_t at = std::max<int64_t>(i, 0);
  if (at < error_batch_) {
    error_batch_ = at;
    error_ = error;
  }
  changed_.notify_all();
}

void CpuProducer::plan_batch(const int64_t *ids, Scratch &sc) const {
  sc.requests.clear();
  sc.held_requests.clear();
  sc.blocks.clear();

  // Lay out the scratch buffers: per block its nnz rows (G counts per read gene block) and the whole stream chunks
  // [first / L, ceil(end / L)) holding the entries of its read gene blocks
  int64_t entries = 0, nnz_bytes = 0;
  for (int64_t b = 0; b < k_; ++b) {
    // The store holding block id ids[b]: the last one whose first block id is at or below it
    const auto s = std::upper_bound(block_starts_.begin(), block_starts_.end(), ids[b]) - block_starts_.begin() - 1;
    const StoreIndex *st = stores_[s].get();
    const int64_t local = ids[b] - block_starts_[s];
    const int64_t first = st->offset(local, 0), end = st->offset(local, st->gene_blocks_read_);
    sc.blocks.push_back({st, local, nnz_bytes, end > first ? entries : -1});
    nnz_bytes += st->gene_blocks_read_ * st->G_;
    if (end > first) entries += (ceil_div(end, st->L_) - first / st->L_) * st->L_;
  }
  sc.nnz.resize(nnz_bytes);
  sc.idx.resize(entries * sizeof(uint8_t));
  sc.dat.resize(entries * sizeof(uint16_t));

  // List the chunks with their destinations; a chunk that is not stored is zero-filled now instead
  auto add = [&](const ShardedArray &a, int64_t c0, int64_t c1, uint8_t *dst) {
    int64_t shard, inner;
    a.locate(c0, c1, &shard, &inner);
    ChunkRequest q{&a, {}, dst};
    if (!a.find(shard, inner, &q.where))
      std::memset(dst, 0, a.chunk_bytes());
    else
      (q.where.held ? sc.held_requests : sc.requests).push_back(q);
  };
  for (const auto &blk : sc.blocks) {
    const StoreIndex &st = *blk.store;
    for (int64_t j = 0; j < st.gene_blocks_read_; ++j) {
      if (st.selected(j)) add(*st.arrays[ANNTILE_NNZ], blk.local, j, sc.nnz.data() + blk.nnz_at + j * st.G_);
    }
    if (blk.entry_at < 0) continue;
    // Keep physical offsets in scratch so scatter can use the original tile boundaries.
    const int64_t c0 = st.offset(blk.local, 0) / st.L_;
    st.stream_chunks(blk.local, true, [&](int64_t c) {
      // If chunks 4 and 6 are needed and c0 is 4, leave room for chunk 5.
      // The scatter step can then subtract one origin from every tile offset,
      // even when the selected genes skip entire chunks.
      const int64_t at = blk.entry_at + (c - c0) * st.L_;
      add(*st.arrays[ANNTILE_INDICES], c, 0, sc.idx.data() + at * sizeof(uint8_t));
      add(*st.arrays[ANNTILE_DATA], c, 0, sc.dat.data() + at * sizeof(uint16_t));
    });
  }
}

// Plan destinations in batch order before sorting file reads by location. Both cached
// and file-backed chunks then land in the same layout for scatter.
void CpuProducer::make_batch(int64_t i, float *out, Scratch &sc) {
  const int64_t *ids = ids_.data() + i * k_;
  plan_batch(ids, sc);

  // Held chunks are decompressed straight from memory
  for (const auto &q : sc.held_requests) decompress_chunk(sc.dctx.get(), *q.array, q.where, q.where.held, q.dst);

  read_requests(sc);
  scatter(sc, out);
  if (n_cov_) append_covariates(ids, out);
}

void CpuProducer::read_requests(Scratch &sc) {
  // Chunks in files: sorted by file and offset, and chunks stored next to each other read with one pread
  auto &q = sc.requests;
  std::sort(q.begin(), q.end(), [](const ChunkRequest &a, const ChunkRequest &b) {
    return a.where.fd != b.where.fd ? a.where.fd < b.where.fd : a.where.offset < b.where.offset;
  });
  int64_t bytes = 0, reads = 0;
  for (size_t begin = 0; begin < q.size();) {
    size_t end = begin + 1;
    while (end < q.size() && q[end].where.fd == q[begin].where.fd &&
           q[end].where.offset == q[end - 1].where.offset + q[end - 1].where.nbytes)
      ++end;
    const uint64_t start = q[begin].where.offset, n = q[end - 1].where.offset + q[end - 1].where.nbytes - start;
    sc.raw.resize(n);
    read_exactly(q[begin].where.fd, sc.raw.data(), n, start, q[begin].array->path(q[begin].where.shard));
    for (size_t r = begin; r < end; ++r)
      decompress_chunk(sc.dctx.get(), *q[r].array, q[r].where, sc.raw.data() + (q[r].where.offset - start), q[r].dst);
    bytes += n;
    ++reads;
    begin = end;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  stats_.bytes_read += bytes;
  stats_.preads += reads;
}

void CpuProducer::scatter(const Scratch &sc, float *out) const {
  // Zero the batch, then write every selected entry: out[(block row + local cell) * width + gene]
  // = count. Within a block's segment, tile j starts at tile_offsets[b, j] - (first chunk) * L, and its genes' entries
  // follow each other in gene order, each gene nnz[gene] entries long (docs/format.md).
  std::memset(out, 0, k_ * C_ * width_ * sizeof(float));
  const auto *idx = sc.idx.data();
  const auto *dat = reinterpret_cast<const uint16_t *>(sc.dat.data());
  for (int64_t b = 0; b < k_; ++b) {
    const BlockPlan &blk = sc.blocks[b];
    const StoreIndex &st = *blk.store;
    if (blk.entry_at < 0) continue;  // No entries in its read gene blocks
    float *rows = out + b * C_ * width_;
    const int64_t c0 = st.offset(blk.local, 0) / st.L_;
    // Respect each tile boundary even when skipping unselected genes.
    const int64_t limit = st.panel.empty() ? n_genes_ : st.n_genes_;
    for (int64_t j = 0; j < st.gene_blocks_read_; ++j) {
      if (!st.selected(j)) continue;
      const uint8_t *nnz = sc.nnz.data() + blk.nnz_at + j * st.G_;
      int64_t p = blk.entry_at + st.offset(blk.local, j) - c0 * st.L_;
      const int64_t g_end = std::min((j + 1) * st.G_, limit);
      const int64_t segment_end = blk.entry_at + st.offset(blk.local, j + 1) - c0 * st.L_;
      for (int64_t g = j * st.G_; g < g_end; ++g) {
        const int64_t count = nnz[g - j * st.G_];
        if (p + count > segment_end) throw damaged_store("csc tile entries run past their chunks");
        // A requested panel may reorder genes within a tile. Skipping a gene still
        // consumes its stream entries so the next gene starts at the right position.
        const int64_t dest = st.panel.empty() ? g : st.output[g];
        if (dest < 0) {
          p += count;
          continue;
        }
        for (int64_t e = p; e < p + count; ++e) {
          if (idx[e] >= C_) throw damaged_store("a csc tile has a local cell index past its block");
          rows[idx[e] * width_ + dest] = static_cast<float>(dat[e]);
        }
        p += count;
      }
    }
  }
}

void CpuProducer::append_covariates(const int64_t *ids, float *out) const {
  // Block b's covariate rows are one slice of the table, rows C * b to C * b + C - 1
  for (int64_t b = 0; b < k_; ++b)
    for (int64_t r = 0; r < C_; ++r)
      std::memcpy(out + (b * C_ + r) * width_ + n_genes_, covariates_ + (ids[b] * C_ + r) * n_cov_,
                  n_cov_ * sizeof(float));
}

}  // namespace anntile
