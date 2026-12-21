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

// The CPU producer: a pool of native threads that make dense float32 batches of whole cell blocks from one or more
// stores, read through their store indexes (from the files with pread, or from held chunks), into a ring of buffers
// the caller owns.
//
// Each pool thread makes whole batches: it claims the next batch number, waits until that batch's ring slot is free,
// reads the chunks the batch needs (chunks of one shard file next to each other in one pread), decompresses them with
// zstd, scatters the csc entries into the slot's dense rows, and appends each row's covariates. Batches are handed out
// in batch order, whatever the thread count. The consumer's next() releases the slot it held, waits until the next
// batch is published, and returns its slot. A slot is written again only after the consumer released it.
//
// With a device ring (CUDA builds), each slot also has a device buffer: the thread that made a batch copies the
// slot's page-locked host buffer to it on the thread's own CUDA stream, after the consumer's stream is past the
// slot's previous batch (the slot's "free" event), and records the slot's "ready" event. The consumer's next() records
// the held slot's free event on the consumer's stream and makes that stream wait for the new batch's ready event, so
// neither side waits on the host for the device. Before writing a host buffer again, a thread waits for its previous
// copy (the ready event) on the host.
//
// One consumer thread uses a producer: next() and close() must not run at the same time on different threads.
#ifndef ANNTILE_CPU_PRODUCER_H
#define ANNTILE_CPU_PRODUCER_H

#include <condition_variable>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#ifdef ANNTILE_WITH_CUDA
#include "cuda_util.h"
#endif

#include "anntile_native.h"
#include "store_index.h"

namespace anntile {

class CpuProducer {
 public:
  // stores: the opened stores, read as one (block ids run through each store's read blocks, one store after the
  // other); the other settings as anntile_cpu_producer_desc documents them
  CpuProducer(std::vector<std::shared_ptr<StoreIndex>> stores, const anntile_cpu_producer_desc &desc);
  ~CpuProducer();
  CpuProducer(const CpuProducer &) = delete;
  CpuProducer &operator=(const CpuProducer &) = delete;

  // Release the slot the consumer held, wait for the next batch, and return its slot, or -1 once every batch was
  // returned. Throw the threads' error at the batch that failed (after the batches before it), and once closed.
  // stream: the consumer's CUDA stream, for a device ring (ignored for a host ring).
  int64_t next(void *stream);

  // Stop the threads (batches not taken are dropped) and join them. Idempotent.
  void close();

  void stats(anntile_producer_stats *out);

 private:
  // A pool thread's reusable buffers for one batch: decompressed chunks, raw bytes of one merged read, zstd context
  struct Scratch;
  // Where one block of a batch comes from and where its chunks go in the scratch buffers
  struct BlockPlan;

  // A device ring slot's events (CUDA builds); host rings have none
  struct SlotEvents;

  // Take the device ring's settings, make its events, and wait for work queued on its buffers (a no-op for a host
  // ring); close_device_ring frees the events once the threads are joined
  void start_device_ring(const anntile_cpu_producer_desc &desc);
  void close_device_ring();
  // Throw invalid_argument unless stream is the consumer stream of the first call
  void check_consumer_stream(void *stream);
  // On the consumer's stream: release a slot once the work queued so far is done, or wait until a slot's copy is done
  void release_on_device(int64_t slot, void *stream);
  void wait_on_device(int64_t slot, void *stream);
  // On a producer thread: wait until slot's previous copy left its host buffer, or copy batch i's host buffer to the
  // device on the thread's stream once the consumer is past the slot's previous batch
  void wait_for_host_buffer(int64_t slot);
  void copy_to_device(int64_t i, void *thread_stream);
  void start_threads(int64_t threads);
  void run();
  // The next batch number to make, or -1 when there is none (all claimed, stopped, or an earlier batch failed)
  int64_t claim();
  // Wait until batch i's slot is free; return whether to make the batch (not once stopped or an earlier batch failed)
  bool can_make(int64_t i);
  bool is_published(int64_t i) const;
  void publish(int64_t i, double cpu_s);
  void fail(int64_t i, std::exception_ptr error);
  void plan_batch(const int64_t *ids, Scratch &sc) const;
  void make_batch(int64_t i, float *out, Scratch &sc);
  void read_requests(Scratch &sc);
  void scatter(const Scratch &sc, float *out) const;
  void append_covariates(const int64_t *ids, float *out) const;

  // Set up by the constructor, read-only afterwards
  std::vector<std::shared_ptr<StoreIndex>> stores_;
  std::vector<int64_t> block_starts_;  // Per store, the block id of its first block
  std::vector<int64_t> ids_;           // n_batches x k block ids
  const float *covariates_;
  int64_t C_ = 0, n_genes_, n_cov_, width_, k_, n_batches_, n_blocks_ = 0, n_slots_;
  std::vector<float *> slots_;
  int device_ = -1;                    // The device ring's CUDA device, or -1 for a host ring
  std::vector<float *> device_slots_;
  std::vector<SlotEvents> events_;
  std::vector<std::thread> threads_;

  // Shared between the threads and the consumer, guarded by mutex_
  std::mutex mutex_;
  std::condition_variable changed_;
  std::vector<int64_t> slot_batch_;  // The batch each slot holds, once made (-1: none)
  int64_t next_claim_ = 0, next_out_ = 0, released_ = 0, held_ = -1;
  void *consumer_stream_ = nullptr;  // The consumer's CUDA stream, once the first batch was taken (device rings)
  bool has_consumer_stream_ = false;
  int64_t error_batch_ = INT64_MAX;  // The lowest batch number that failed
  std::exception_ptr error_;  // The exception of that batch
  bool stop_ = false, closed_ = false;
  anntile_producer_stats stats_{};
};

}  // namespace anntile

#endif  // ANNTILE_CPU_PRODUCER_H
