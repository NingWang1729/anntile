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

// GPU tiles: every read block's entries of a gene prefix, held on a CUDA device as nvCOMP Bitcomp chunks.
//
// Per read block the held entries are the stream range from the block's first tile to the end of gene n_genes - 1:
// the tiles of the gene blocks before the one holding gene n_genes - 1 whole, then that block's genes up to it (their
// entries come first in its tile, gene by gene; docs/format.md). Each block's local cell indices (uint8) and counts
// (uint16) are each one Bitcomp chunk, compressed from a fixed size (the longest block's, rounded up to ALIGN, across
// all stores), so every decompression has the same output size and needs no size readback. One chunk per block keeps
// nvCOMP from splitting it, and a block over nvCOMP's largest Bitcomp chunk (16 MiB) is refused at open.
//
// Loading reads and decompresses the store chunks on host threads (the store index), copies each block's entries into
// a zero-padded row, and compresses a group of rows on the device; the compressed chunks are packed into memory from
// the caller's allocator. Per-gene counts (uint8) go to the caller's buffer as they are.
#ifndef ANNTILE_GPU_TILES_H
#define ANNTILE_GPU_TILES_H

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "anntile_native.h"
#include "chunk_table.h"
#include "store_index.h"

namespace anntile {

class GpuTiles {
 public:
  static constexpr int KINDS = 2;  // Per block: local cell indices (uint8), counts (uint16)

  GpuTiles(std::vector<std::shared_ptr<StoreIndex>> stores, int64_t n_genes, int device, int64_t threads);

  const anntile_gpu_tiles_sizes &sizes() const { return sizes_; }
  const std::vector<int64_t> &lengths() const { return lengths_; }
  int64_t held_bytes() const { return held_bytes_; }
  int64_t n_genes() const { return n_genes_; }
  int64_t cell_block() const { return stores_[0]->C_; }
  int device() const { return device_; }
  bool loaded() const { return loaded_; }

  // Read, compress, and hold every block's chunks (see the file comment); fill nnz (device, n_blocks x n_genes).
  // Work follows what is queued on stream, which is synchronized before returning. Once only, even if it fails.
  void load(uint8_t *nnz, cudaStream_t stream, anntile_alloc_fn alloc, void *context);

  // Decompress n blocks' chunks into idx and data rows (device) on stream, and wait for it
  void decode(int64_t n, const int64_t *block_ids, uint8_t *idx, uint8_t *data, cudaStream_t stream,
              anntile_alloc_fn alloc, void *context);

  // The steps of decode, for callers that queue decodes on their own stream (the GPU producer): scratch for up to
  // capacity blocks per call (kept beyond the call if keep), queuing a decode and its results' copy back, and, once
  // the stream is synchronized, checking every chunk decoded to its full size
  struct DecodeScratch {
    std::array<std::unique_ptr<ChunkTable>, KINDS> tables;  // Per kind
    void *temp = nullptr;                                   // nvCOMP's temp buffer, shared by the kinds' calls
    size_t temp_bytes = 0;
    int64_t capacity = 0;
  };
  DecodeScratch decode_scratch(int64_t capacity, cudaStream_t stream, anntile_alloc_fn alloc, void *context,
                               bool keep) const;
  void queue_decode(int64_t n, const int64_t *block_ids, uint8_t *idx, uint8_t *data, DecodeScratch &s,
                    cudaStream_t stream) const;
  void check_decoded(const DecodeScratch &s) const;

 private:
  // Where one read block's entries are: its store, its block there, and its first stream position
  struct Block {
    const StoreIndex *store;
    int64_t local;
    int64_t first;
  };

  // Load's scratch buffers (gpu_tiles.cpp)
  struct LoadScratch;

  void read_nnz_rows();
  void size_blocks();
  int64_t load_group_blocks() const;
  void load_group(int64_t b0, int64_t b1, uint8_t *nnz, cudaStream_t stream, anntile_alloc_fn alloc, void *context,
                  LoadScratch &s);

  std::vector<std::shared_ptr<StoreIndex>> stores_;
  int64_t n_genes_, threads_;
  int device_;
  std::vector<Block> blocks_;
  std::vector<uint8_t> nnz_rows_;  // Host copy of every block's per-gene counts, until loaded
  std::vector<int64_t> lengths_;
  anntile_gpu_tiles_sizes sizes_{};
  std::array<std::vector<void *>, KINDS> chunks_;
  std::array<std::vector<size_t>, KINDS> chunk_sizes_;
  int64_t held_bytes_ = 0;
  bool load_started_ = false, loaded_ = false;
};

}  // namespace anntile

#endif  // ANNTILE_GPU_TILES_H
