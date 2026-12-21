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

// Helpers of the GPU library's nvCOMP calls: memory from the caller's allocator, nvCOMP status checks, and the
// per-chunk argument and result arrays of a batched Bitcomp call.
#ifndef ANNTILE_CHUNK_TABLE_H
#define ANNTILE_CHUNK_TABLE_H

#include <nvcomp/bitcomp.h>

#include <algorithm>
#include <cstdint>
#include <new>
#include <string>

#include "anntile_native.h"
#include "cuda_util.h"

namespace anntile {

constexpr int64_t ALIGN = 16;  // Byte alignment of every chunk and row handed to nvCOMP

// Throw cuda_error naming the nvCOMP call that failed
inline void check_nvcomp(nvcompStatus_t status, const char *call) {
  if (status != nvcompSuccess)
    throw cuda_error(std::string("nvCOMP ") + call + " failed with nvcompStatus_t " +
                     std::to_string(static_cast<int>(status)));
}

// Memory from the caller's allocator; a failed allocation is out of memory
inline void *allocate(anntile_alloc_fn alloc, void *context, int64_t nbytes, bool pinned, bool keep) {
  void *p = alloc(context, std::max<int64_t>(nbytes, ALIGN), pinned ? 1 : 0, keep ? 1 : 0);
  if (!p) throw std::bad_alloc();
  return p;
}

// One batched nvCOMP call's per-chunk arguments: pointer and size arrays built on the host (page-locked) and copied to
// the device, and the per-chunk results (sizes, statuses) copied back
struct ChunkTable {
  static constexpr int64_t WORD = sizeof(void *);  // Pointers, sizes (size_t), and statuses each take a word
  static_assert(sizeof(size_t) == WORD && sizeof(nvcompStatus_t) <= WORD, "chunk table words");

  int64_t n = 0;
  void **host = nullptr;  // in pointers, in sizes, out pointers, out buffer sizes, out sizes, statuses (n words each)
  void **device = nullptr;

  // keep: the table lives beyond the call that makes it (allocate's keep)
  ChunkTable(int64_t capacity, anntile_alloc_fn alloc, void *context, bool keep = false)
      : host(static_cast<void **>(allocate(alloc, context, 6 * capacity * WORD, true, keep))),
        device(static_cast<void **>(allocate(alloc, context, 6 * capacity * WORD, false, keep))),
        capacity_(capacity) {}
  void *const *in() const { return device; }
  size_t *in_sizes() const { return reinterpret_cast<size_t *>(device + capacity_); }
  void *const *out() const { return device + 2 * capacity_; }
  size_t *out_buffer_sizes() const { return reinterpret_cast<size_t *>(device + 3 * capacity_); }
  size_t *out_sizes() const { return reinterpret_cast<size_t *>(device + 4 * capacity_); }
  nvcompStatus_t *statuses() const { return reinterpret_cast<nvcompStatus_t *>(device + 5 * capacity_); }
  void set(int64_t i, const void *in, size_t in_size, void *out, size_t out_size) {
    host[i] = const_cast<void *>(in);
    host[capacity_ + i] = reinterpret_cast<void *>(in_size);
    host[2 * capacity_ + i] = out;
    host[3 * capacity_ + i] = reinterpret_cast<void *>(out_size);
  }
  // Copy the arguments of n chunks to the device
  void upload(int64_t count, cudaStream_t stream) {
    n = count;
    for (int a = 0; a < 4; ++a)
      check_cuda(cudaMemcpyAsync(device + a * capacity_, host + a * capacity_, n * WORD, cudaMemcpyHostToDevice,
                                 stream),
                 "cudaMemcpyAsync");
  }
  // Copy the results back, wait for them, and check every chunk's status
  void download(cudaStream_t stream, const char *what) {
    queue_download(stream);
    check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    check(what);
  }
  // Queue the copy of the results back to the host
  void queue_download(cudaStream_t stream) {
    check_cuda(cudaMemcpyAsync(host + 4 * capacity_, device + 4 * capacity_, 2 * capacity_ * WORD,
                               cudaMemcpyDeviceToHost, stream),
               "cudaMemcpyAsync");
  }
  // Throw cuda_error unless every chunk's status (copied back, and waited for) is success
  void check(const char *what) const {
    const auto *status = reinterpret_cast<const nvcompStatus_t *>(host + 5 * capacity_);
    for (int64_t i = 0; i < n; ++i)
      if (status[i] != nvcompSuccess)
        throw cuda_error(std::string("nvCOMP Bitcomp ") + what + " of a chunk failed with nvcompStatus_t " +
                         std::to_string(static_cast<int>(status[i])));
  }
  size_t out_size(int64_t i) const { return reinterpret_cast<size_t>(host[4 * capacity_ + i]); }

 private:
  int64_t capacity_;
};

}  // namespace anntile

#endif  // ANNTILE_CHUNK_TABLE_H
