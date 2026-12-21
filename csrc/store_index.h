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

// The store index: a store's sharded X arrays read straight from their shard files (docs/format.md), with every
// shard index read once and kept in memory, and optionally every chunk the reads need held in memory instead of the
// files. Loaded once, and held (if at all) before any reads; afterwards it is read-only, so any number of threads
// read through one index without a lock (pread on a shared file descriptor is thread-safe; held chunks are only
// read). Holding closes the files, so it must not run alongside reads.
#ifndef ANNTILE_STORE_INDEX_H
#define ANNTILE_STORE_INDEX_H

#include <zstd.h>

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "anntile_native.h"

namespace anntile {

// The store's files are not as the format specifies (a shard file shorter than its index, a chunk that is not a
// zstd frame of its size, entries past their chunks)
struct damaged_store : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// A file could not be opened or read
struct io_error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// A CUDA call failed
struct cuda_error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// a / b rounded up, for a >= 0 and b > 0
inline int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }

// Where one stored chunk is: in a held buffer (held set), or else in a shard file (fd and offset)
struct ChunkLocation {
  int64_t shard;
  int fd;
  uint64_t offset, nbytes;
  const uint8_t *held;
};

// One sharded X array: its shard files, kept open, and their indexes. Once held, the planned chunks are in one host
// buffer instead and the files are closed.
class ShardedArray {
 public:
  ShardedArray(std::string name, const anntile_array_desc &desc);
  ~ShardedArray();
  ShardedArray(const ShardedArray &) = delete;
  ShardedArray &operator=(const ShardedArray &) = delete;

  size_t n_shards() const { return paths_.size(); }
  int64_t chunk_bytes() const { return chunk_bytes_; }
  const std::string &name() const { return name_; }
  const std::string &path(int64_t shard) const { return paths_[shard]; }

  // Open shard file s and read its index; a missing file stays closed (all its chunks are zero)
  void load_shard(size_t s);
  void borrow(const anntile_resident_shard *shards);

  // Return whether the other array has the same shards and chunks per shard
  bool has_same_grid(const ShardedArray &other) const {
    return per_shard_ == other.per_shard_ && grid_ == other.grid_;
  }

  // Return whether grid coordinates (c0, c1) name a chunk of one of the array's shards
  bool has_chunk(int64_t c0, int64_t c1) const;

  // Shard and inner chunk of the chunk at grid coordinates (c0, c1) (c1 is 0 for a 1-D array)
  void locate(int64_t c0, int64_t c1, int64_t *shard, int64_t *inner) const;

  // Return whether the chunk is stored; if so, set where its bytes are
  bool find(int64_t shard, int64_t inner, ChunkLocation *where) const;

  // Plan to hold the stored ones of these (shard, inner) chunks (repeats allowed); return the bytes to hold
  int64_t plan_hold(std::vector<std::pair<int64_t, int64_t>> chunks);
  void allocate_held();
  void hold_shard(size_t s, std::vector<uint8_t> &scratch);
  void finish_hold();
  bool is_held() const { return is_held_; }
  int64_t held_bytes() const { return is_held_ ? held_bytes_ : 0; }
  int64_t index_bytes() const;

 private:
  std::vector<std::pair<int64_t, uint64_t>> planned_by_offset(size_t s) const;

  std::string name_;
  std::vector<std::string> paths_;
  int ndim_;
  std::array<int64_t, 2> per_shard_, grid_;
  int64_t chunk_bytes_, n_inner_;
  std::vector<int> fds_;
  std::vector<std::vector<uint64_t>> index_;  // Per shard: (offset, nbytes) per inner chunk; empty if no file
  // Held state: per shard, each inner chunk's position in the held buffer (UINT64_MAX: not held)
  std::vector<std::vector<uint64_t>> held_at_;
  std::unique_ptr<uint8_t[]> held_;
  int64_t held_bytes_ = 0;
  std::vector<const uint8_t *> borrowed_;
  bool is_held_ = false;
};

// pread exactly n bytes at offset into dst; throw io_error naming the file on an error, damaged_store on a short read
void read_exactly(int fd, void *dst, size_t n, uint64_t offset, const std::string &path);

// Decompress one stored chunk of an array into dst (chunk_bytes long); throw damaged_store naming the file unless it
// is a zstd frame of exactly the array's chunk size
void decompress_chunk(ZSTD_DCtx *dctx, const ShardedArray &array, const ChunkLocation &where, const uint8_t *src,
                      uint8_t *dst);

// Call work(i, scratch) for i = 0 .. n - 1 on n_threads temporary threads (or in the calling thread, for one), each
// with its own scratch buffer; the first failure stops the others and is rethrown here
void run_on_threads(size_t n, int64_t n_threads, const std::function<void(size_t, std::vector<uint8_t> &)> &work);

// A store's three sharded X arrays and its tile offsets
class StoreIndex {
 public:
  StoreIndex(const anntile_store_desc &desc, int64_t n_threads,
             const anntile_resident_shard *shards = nullptr, int64_t count = 0);

  // Plan to hold every stored chunk that blocks 0 .. blocks_read - 1 need for gene blocks 0 .. gene_blocks_read - 1:
  // their nnz chunks and the stream chunks that hold their entries (chunks shared by neighboring blocks once).
  // Return the bytes to hold (stored, compressed).
  int64_t plan_hold(bool cpu_panel = false);

  // GPU packing still reads the entire panel span. Only CPU producers skip interior tiles.
  bool selected(int64_t j) const { return panel_blocks.empty() || panel_blocks[j]; }

  template <class Visit>
  void stream_chunks(int64_t b, bool cpu_panel, Visit visit) const {
    if (!cpu_panel || panel_blocks.empty()) {
      const auto first = offset(b, 0), end = offset(b, gene_blocks_read_);
      if (end > first)
        for (auto c = first / L_; c < ceil_div(end, L_); ++c) visit(c);
      return;
    }
    // Adjacent or separated tiles can share a chunk. Read it only once.
    int64_t next = 0;
    for (int64_t j = 0; j < gene_blocks_read_; ++j) {
      if (!selected(j)) continue;
      const auto first = offset(b, j), end = offset(b, j + 1);
      if (end == first) continue;
      if (next < first / L_) next = first / L_;
      for (; next < ceil_div(end, L_); ++next) visit(next);
    }
  }

  // Read the planned chunks into memory on n_threads threads, then close the files. Once, after plan_hold.
  void hold(int64_t n_threads);

  // Decompress n chunks of one array into out (chunk_bytes each); chunks not stored become zeros
  void read_chunks(int array, int64_t n, const int64_t *coords, uint8_t *out, int64_t n_threads) const;

  int64_t index_bytes() const;
  int64_t held_bytes() const;

  // Stream position where tile (b, j) starts; j = n_gene_blocks gives where block b's range ends
  int64_t offset(int64_t b, int64_t j) const { return tile_offsets_[b * (n_gene_blocks_ + 1) + j]; }

  // Physical genes in output order and their inverse (-1 for omitted genes). Empty for prefixes.
  std::vector<int64_t> panel, output;
  std::vector<uint8_t> panel_blocks;
  std::array<std::unique_ptr<ShardedArray>, 3> arrays;  // indices, data, nnz
  int64_t n_cell_blocks_, n_gene_blocks_, C_, G_, L_, n_genes_, blocks_read_, gene_blocks_read_;

 private:
  // Raise damaged_store unless every block's tiles lie, in order, inside the streams
  void check_tile_offsets() const;

  std::vector<int64_t> tile_offsets_;
  bool is_planned_ = false;
};

}  // namespace anntile

#endif  // ANNTILE_STORE_INDEX_H
