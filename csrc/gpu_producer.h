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

// The GPU producer: one native thread that makes dense float32 batches of whole cell blocks from loaded GPU tiles,
// into a ring of device buffers the caller owns, on the thread's own CUDA stream.
//
// Per group of decode_batches batches, the thread waits for its stream (the previous group's work), uploads the
// group's block ids, decodes every block's chunks with one nvCOMP call per kind into fixed-size rows, and checks every
// chunk's status and size. Then per batch it waits until the batch's ring slot is released (on the host), makes its
// stream wait for the consumer to be past the slot's previous batch (the slot's "free" event), zeroes the slot,
// scatters the blocks' entries into it, copies each cell's covariates after its genes, and records the slot's "ready"
// event. Batch i goes to slot i % n_slots, so batches are handed out in order. The consumer's next() records the held
// slot's free event on the consumer's stream and makes that stream wait for the new batch's ready event, so neither
// side waits on the host for the device.
//
// One consumer thread uses a producer: next() and close() must not run at the same time on different threads.
#ifndef ANNTILE_GPU_PRODUCER_H
#define ANNTILE_GPU_PRODUCER_H

#include <cuda_runtime.h>

#include <condition_variable>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "anntile_native.h"
#include "gpu_tiles.h"

namespace anntile {

class GpuProducer {
 public:
  // The settings as anntile_gpu_producer_desc documents them; scratch from alloc (kept until the producer is freed)
  GpuProducer(std::shared_ptr<const GpuTiles> tiles, const anntile_gpu_producer_desc &desc, anntile_alloc_fn alloc,
              void *context);
  ~GpuProducer();
  GpuProducer(const GpuProducer &) = delete;
  GpuProducer &operator=(const GpuProducer &) = delete;

  // Release the slot the consumer held, wait for the next batch, and return its slot, or -1 once every batch was
  // returned. Throw the thread's error at the batch that failed (after the batches before it), and once closed.
  int64_t next(void *stream);

  // Stop the thread (batches not taken are dropped), join it, and wait for its stream. Idempotent.
  void close();

  void stats(anntile_producer_stats *out);

 private:
  struct SlotEvents {
    cudaEvent_t ready = nullptr;  // Recorded on the producer's stream after the slot's batch is made
    cudaEvent_t free = nullptr;   // Recorded on the consumer's stream when the consumer releases the slot
  };

  void check_settings(const anntile_gpu_producer_desc &desc) const;
  // Allocate the decode scratch, ids, and rows from the caller's allocator
  void allocate_scratch(anntile_alloc_fn alloc, void *context);
  // Make the slots' events and the producer's stream, once the device's queued work is done
  void make_device_objects();
  void release_device_objects();
  // Bind the consumer's stream at the first call; throw invalid_argument if a later call is on another stream
  void use_consumer_stream(void *stream);
  void run();
  void make_group(int64_t first, int64_t count);
  void make_batch(int64_t i, int64_t in_group);
  // Wait until batch i's slot is released; return whether to make the batch (false once stopped)
  bool wait_for_slot(int64_t i);
  void publish();
  // Record batch i's error; called with mutex_ held
  void fail(int64_t i, std::exception_ptr error);

  // Set up by the constructor, read-only afterwards
  std::shared_ptr<const GpuTiles> tiles_;
  const uint8_t *nnz_;
  const float *covariates_;
  int64_t C_, n_genes_, n_cov_, width_, k_, n_batches_, g_, n_slots_;
  std::vector<int64_t> ids_;      // n_batches x k block ids
  std::vector<float *> slots_;
  std::vector<SlotEvents> events_;
  int device_;
  cudaStream_t stream_ = nullptr;
  GpuTiles::DecodeScratch decode_;
  int64_t *host_ids_ = nullptr;   // A group's block ids: page-locked, then on the device for the kernels
  int64_t *device_ids_ = nullptr;
  uint8_t *rows_[GpuTiles::KINDS] = {};  // A group's decoded rows, per kind
  std::thread thread_;

  // Shared between the thread and the consumer, guarded by mutex_
  std::mutex mutex_;
  std::condition_variable changed_;
  int64_t made_ = 0, next_out_ = 0, released_ = 0, held_ = -1;
  void *consumer_stream_ = nullptr;  // The consumer's CUDA stream, once the first batch was taken
  bool has_consumer_stream_ = false;
  int64_t error_batch_ = INT64_MAX;  // The batch that failed
  std::exception_ptr error_;
  bool stop_ = false, closed_ = false;
  anntile_producer_stats stats_{};
};

}  // namespace anntile

#endif  // ANNTILE_GPU_PRODUCER_H
