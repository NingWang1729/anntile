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

// StoreIndex connects the three X arrays through their common tile offsets. ShardedArray
// resolves a chunk to compressed bytes in a file, a native cache, or a borrowed payload.
// Both direct reads and CPU batch planning use the same location lookup.
#include "store_index.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <exception>
#include <mutex>
#include <thread>

// Shard indexes and counts are stored little-endian and read as native integers
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "anntile's native library needs a little-endian host");

namespace anntile {

namespace {

constexpr uint64_t MISSING = UINT64_MAX;  // Shard index entry of a chunk that is not stored (all zeros)
constexpr int64_t INDEX_ENTRY_BYTES = 2 * sizeof(uint64_t);  // Shard index entry: offset and nbytes, little-endian
constexpr int64_t INDEX_CHECKSUM_BYTES = 4;  // crc32c after the shard index (not checked)
// Holding reads the planned chunks of one shard file that are at most this far apart in one pread, and drops the
// gap bytes: shard files often live on network filesystems, where fewer, larger reads are faster
constexpr uint64_t HOLD_MAX_GAP = 1 << 20;
// ... and ends a run past this many bytes, so each holding thread's scratch buffer stays small next to the held data
constexpr uint64_t HOLD_MAX_RUN = 64 << 20;

}  // namespace

ShardedArray::ShardedArray(std::string name, const anntile_array_desc &desc)
    : name_(std::move(name)), ndim_(desc.ndim), per_shard_{desc.chunks_per_shard[0], desc.chunks_per_shard[1]},
      grid_{desc.shard_grid[0], desc.shard_grid[1]}, chunk_bytes_(desc.chunk_bytes) {
  if (ndim_ != 1 && ndim_ != 2) throw std::invalid_argument(name_ + ": ndim must be 1 or 2");
  if (ndim_ == 1) per_shard_[1] = grid_[1] = 1;
  if (per_shard_[0] < 1 || per_shard_[1] < 1 || grid_[0] < 0 || grid_[1] < 0 || chunk_bytes_ < 1)
    throw std::invalid_argument(name_ + ": chunk grid and chunk size must be positive");
  n_inner_ = per_shard_[0] * per_shard_[1];
  const int64_t n = grid_[0] * grid_[1];
  if (n > 0 && !desc.shard_paths) throw std::invalid_argument(name_ + ": shard_paths is NULL");
  for (int64_t s = 0; s < n; ++s) paths_.emplace_back(desc.shard_paths[s]);
  fds_.assign(n, -1);
  index_.resize(n);
}

ShardedArray::~ShardedArray() {
  for (int fd : fds_)
    if (fd >= 0) ::close(fd);
}

void ShardedArray::load_shard(size_t s) {
  int fd = ::open(paths_[s].c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    if (errno == ENOENT) return;
    throw io_error("cannot open " + paths_[s] + ": " + std::strerror(errno));
  }
  fds_[s] = fd;
  struct stat st {};
  if (fstat(fd, &st) != 0) throw io_error("cannot stat " + paths_[s] + ": " + std::strerror(errno));

  // The index sits at the end of the file, before its checksum
  const int64_t index_bytes = n_inner_ * INDEX_ENTRY_BYTES;
  if (st.st_size < index_bytes + INDEX_CHECKSUM_BYTES)
    throw damaged_store("shard file " + paths_[s] + " is " + std::to_string(st.st_size) +
                        " bytes, too short for its " + std::to_string(index_bytes) + "-byte index");
  index_[s].resize(2 * n_inner_);
  read_exactly(fd, index_[s].data(), index_bytes, st.st_size - index_bytes - INDEX_CHECKSUM_BYTES, paths_[s]);

  // Every stored chunk must lie inside the file, before the index
  const uint64_t data_end = st.st_size - index_bytes - INDEX_CHECKSUM_BYTES;
  for (int64_t i = 0; i < n_inner_; ++i) {
    const uint64_t offset = index_[s][2 * i], nbytes = index_[s][2 * i + 1];
    if (offset != MISSING && (offset > data_end || nbytes > data_end - offset))
      throw damaged_store("shard file " + paths_[s] + " indexes a chunk past its end");
  }
}

void ShardedArray::borrow(const anntile_resident_shard *shards) {
  is_held_ = true;
  for (size_t s = 0; s < n_shards(); ++s) {
    const auto &source = shards[s];
    borrowed_.push_back(source.payload);
    if (!source.payload && !source.index && !source.size && !source.entries) continue;
    if (!source.payload || !source.index || source.entries != static_cast<uint64_t>(n_inner_))
      throw std::invalid_argument("invalid resident shard description");
    index_[s].assign(source.index, source.index + 2 * n_inner_);
    for (int64_t j = 0; j < n_inner_; ++j) {
      const uint64_t offset = index_[s][2 * j], size = index_[s][2 * j + 1];
      if (offset != MISSING && (offset > source.size || size > source.size - offset))
        throw damaged_store("resident chunk outside its shard");
    }
  }
}

bool ShardedArray::has_chunk(int64_t c0, int64_t c1) const {
  return c0 >= 0 && c1 >= 0 && c0 < grid_[0] * per_shard_[0] && c1 < grid_[1] * per_shard_[1];
}

// Divide each chunk coordinate by the shard width on that axis. The quotients select
// the shard and the remainders select its index entry. Flatten both in row-major order.
void ShardedArray::locate(int64_t c0, int64_t c1, int64_t *shard, int64_t *inner) const {
  *shard = (c0 / per_shard_[0]) * grid_[1] + c1 / per_shard_[1];
  *inner = (c0 % per_shard_[0]) * per_shard_[1] + c1 % per_shard_[1];
}

bool ShardedArray::find(int64_t shard, int64_t inner, ChunkLocation *where) const {
  // A shard file that does not exist has no index: all its chunks are zero
  if (index_[shard].empty() || index_[shard][2 * inner] == MISSING) return false;
  *where = {shard, -1, index_[shard][2 * inner], index_[shard][2 * inner + 1], nullptr};
  if (!is_held_) {
    where->fd = fds_[shard];
    return true;
  }
  if (!borrowed_.empty()) {
    where->held = borrowed_[shard] + where->offset;
    return true;
  }
  const uint64_t at = held_at_[shard].empty() ? MISSING : held_at_[shard][inner];
  if (at == MISSING)
    throw std::invalid_argument("a " + name_ + " chunk of " + paths_[shard] + " was not held: after holding, read " +
                                "only the blocks and gene blocks the store was opened to read");
  where->held = held_.get() + at;
  return true;
}

int64_t ShardedArray::plan_hold(std::vector<std::pair<int64_t, int64_t>> chunks) {
  // Mark each stored chunk once
  held_at_.assign(paths_.size(), {});
  for (auto [shard, inner] : chunks) {
    if (index_[shard].empty() || index_[shard][2 * inner] == MISSING) continue;
    if (held_at_[shard].empty()) held_at_[shard].assign(n_inner_, MISSING);
    held_at_[shard][inner] = 0;
  }

  // Lay them out in the held buffer in file order, so holding a shard copies runs of the file in order
  uint64_t total = 0;
  for (size_t shard = 0; shard < held_at_.size(); ++shard)
    for (auto [inner, offset] : planned_by_offset(shard)) {
      held_at_[shard][inner] = total;
      total += index_[shard][2 * inner + 1];
    }
  held_bytes_ = static_cast<int64_t>(total);
  return held_bytes_;
}

void ShardedArray::allocate_held() { held_.reset(new uint8_t[std::max<int64_t>(held_bytes_, 1)]); }

void ShardedArray::hold_shard(size_t s, std::vector<uint8_t> &scratch) {
  // Read in file order to avoid a seek for every selected chunk. A short gap
  // costs less to read than another request. Only scratch includes those gaps.
  // held_at_ maps each selected chunk back to its compact destination.
  const auto chunks = planned_by_offset(s);
  for (size_t first = 0; first < chunks.size();) {
    // Extend the run while the next chunk starts within HOLD_MAX_GAP of the run's end and the run is short
    size_t end = first + 1;
    uint64_t run_end = chunks[first].second + index_[s][2 * chunks[first].first + 1];
    while (end < chunks.size() && chunks[end].second >= run_end && chunks[end].second - run_end <= HOLD_MAX_GAP &&
           run_end - chunks[first].second < HOLD_MAX_RUN) {
      run_end = chunks[end].second + index_[s][2 * chunks[end].first + 1];
      ++end;
    }

    // One read for the run, then each chunk to its place in the held buffer
    const uint64_t run_start = chunks[first].second;
    scratch.resize(run_end - run_start);
    read_exactly(fds_[s], scratch.data(), scratch.size(), run_start, paths_[s]);
    for (size_t c = first; c < end; ++c)
      std::memcpy(held_.get() + held_at_[s][chunks[c].first], scratch.data() + (chunks[c].second - run_start),
                  index_[s][2 * chunks[c].first + 1]);
    first = end;
  }
}

void ShardedArray::finish_hold() {
  for (int &fd : fds_)
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
  is_held_ = true;
}

int64_t ShardedArray::index_bytes() const {
  int64_t total = 0;
  for (auto &ix : index_) total += ix.size() * sizeof(uint64_t);
  return total;
}

std::vector<std::pair<int64_t, uint64_t>> ShardedArray::planned_by_offset(size_t s) const {
  std::vector<std::pair<int64_t, uint64_t>> out;
  if (held_at_.empty() || held_at_[s].empty()) return out;
  for (int64_t inner = 0; inner < n_inner_; ++inner)
    if (held_at_[s][inner] != MISSING) out.emplace_back(inner, index_[s][2 * inner]);
  std::sort(out.begin(), out.end(), [](auto &a, auto &b) { return a.second < b.second; });
  return out;
}

void read_exactly(int fd, void *dst, size_t n, uint64_t offset, const std::string &path) {
  auto *p = static_cast<char *>(dst);
  size_t done = 0;
  while (done < n) {
    ssize_t got = pread(fd, p + done, n - done, static_cast<off_t>(offset + done));
    if (got < 0 && errno == EINTR) continue;
    if (got < 0) throw io_error("cannot read " + path + ": " + std::strerror(errno));
    if (got == 0)
      throw damaged_store("short read of " + path + ": " + std::to_string(done) + " of " + std::to_string(n) +
                          " bytes at offset " + std::to_string(offset));
    done += static_cast<size_t>(got);
  }
}

void decompress_chunk(ZSTD_DCtx *dctx, const ShardedArray &array, const ChunkLocation &where, const uint8_t *src,
                      uint8_t *dst) {
  const size_t got = ZSTD_decompressDCtx(dctx, dst, array.chunk_bytes(), src, where.nbytes);
  if (ZSTD_isError(got) || got != static_cast<size_t>(array.chunk_bytes()))
    throw damaged_store("a " + array.name() + " chunk at offset " + std::to_string(where.offset) + " of " +
                        array.path(where.shard) + " is not a zstd frame of " + std::to_string(array.chunk_bytes()) +
                        " bytes" + (ZSTD_isError(got) ? std::string(" (") + ZSTD_getErrorName(got) + ")" : ""));
}

void run_on_threads(size_t n, int64_t n_threads, const std::function<void(size_t, std::vector<uint8_t> &)> &work) {
  std::atomic<size_t> next{0};
  std::exception_ptr failure;
  std::mutex failure_mutex;
  auto body = [&] {
    std::vector<uint8_t> scratch;
    for (size_t i = next++; i < n; i = next++) {
      try {
        work(i, scratch);
      } catch (...) {
        std::lock_guard<std::mutex> lock(failure_mutex);
        if (!failure) failure = std::current_exception();
        // Stop new claims. Workers already decoding finish before the caller
        // rethrows the first failure, so their output buffers remain live.
        next = n;
      }
    }
  };

  // For serial work, reuse the calling thread and its thread_local zstd context.
  if (n_threads == 1 || n == 1) {
    body();
    if (failure) std::rethrow_exception(failure);
    return;
  }

  // No more threads than items; a thread that cannot start stops the others before the error is rethrown
  std::vector<std::thread> workers;
  try {
    for (int64_t t = 0; t < std::min<int64_t>(n_threads, static_cast<int64_t>(n)); ++t) workers.emplace_back(body);
  } catch (...) {
    next = n;
    for (auto &w : workers) w.join();
    throw;
  }
  for (auto &w : workers) w.join();
  if (failure) std::rethrow_exception(failure);
}

StoreIndex::StoreIndex(const anntile_store_desc &d, int64_t n_threads,
                       const anntile_resident_shard *shards, int64_t count)
    : n_cell_blocks_(d.n_cell_blocks), n_gene_blocks_(d.n_gene_blocks), C_(d.cell_block), G_(d.gene_block),
      L_(d.chunk_entries), n_genes_(d.n_genes), blocks_read_(d.blocks_read), gene_blocks_read_(d.gene_blocks_read) {
  // Settings are checked by the Python side (anntile/_store_index.py); these checks, and those of the tile offsets
  // below, keep a bad call or a damaged store from reading out of bounds
  if (C_ < 1 || C_ > 255 || G_ < 1 || L_ < 1 || n_cell_blocks_ < 0 || n_gene_blocks_ < 1 || n_threads < 1 ||
      blocks_read_ < 0 || blocks_read_ > n_cell_blocks_ || gene_blocks_read_ < 1 ||
      gene_blocks_read_ > n_gene_blocks_ || (n_cell_blocks_ > 0 && !d.tile_offsets))
    throw std::invalid_argument("invalid store description");
  const char *names[3] = {"indices", "data", "nnz"};
  for (int a = 0; a < 3; ++a) arrays[a] = std::make_unique<ShardedArray>(names[a], d.arrays[a]);
  // Stream chunks hold L uint8 local cell indices and L uint16 counts; nnz chunks one gene block of uint8 counts
  if (arrays[ANNTILE_INDICES]->chunk_bytes() != L_ || arrays[ANNTILE_DATA]->chunk_bytes() != 2 * L_ ||
      arrays[ANNTILE_NNZ]->chunk_bytes() != G_)
    throw std::invalid_argument("chunk sizes do not match chunk_entries and gene_block");
  if (!arrays[ANNTILE_INDICES]->has_same_grid(*arrays[ANNTILE_DATA]))
    throw std::invalid_argument("the indices and data streams must have the same chunk grid");
  if (n_cell_blocks_ > 0 && !arrays[ANNTILE_NNZ]->has_chunk(n_cell_blocks_ - 1, n_gene_blocks_ - 1))
    throw std::invalid_argument("the nnz chunk grid must cover every cell block and gene block");
  tile_offsets_.assign(d.tile_offsets, d.tile_offsets + n_cell_blocks_ * (n_gene_blocks_ + 1));
  check_tile_offsets();

  if (shards) {
    if (count < 0 || static_cast<size_t>(count) != arrays[0]->n_shards() + arrays[1]->n_shards() + arrays[2]->n_shards())
      throw std::invalid_argument("invalid resident shard count");
    for (auto &a : arrays) {
      a->borrow(shards);
      shards += a->n_shards();
    }
    return;
  }

  // Open every shard file and read its index, in parallel: many small reads, latency bound on network filesystems
  std::vector<std::pair<ShardedArray *, size_t>> files;
  for (auto &a : arrays)
    for (size_t s = 0; s < a->n_shards(); ++s) files.emplace_back(a.get(), s);
  run_on_threads(files.size(), n_threads,
                 [&](size_t f, std::vector<uint8_t> &) { files[f].first->load_shard(files[f].second); });
}

void StoreIndex::check_tile_offsets() const {
  // Each block's tiles start at 0 or later, follow each other, and end inside the streams' chunk grid
  for (int64_t b = 0; b < n_cell_blocks_; ++b) {
    for (int64_t j = 0; j < n_gene_blocks_; ++j)
      if (offset(b, j) < 0 || offset(b, j + 1) < offset(b, j))
        throw damaged_store("X/tile_offsets row " + std::to_string(b) + " is negative or decreasing");
    const int64_t end = offset(b, n_gene_blocks_);
    if (end > 0 && !arrays[ANNTILE_INDICES]->has_chunk(ceil_div(end, L_) - 1, 0))
      throw damaged_store("X/tile_offsets row " + std::to_string(b) + " ends past the tile streams");
  }
}

// A tile has one nnz chunk, but its entries may share stream chunks with other tiles.
// Plan the stream coordinates once because indices and data have identical entry boundaries.
int64_t StoreIndex::plan_hold(bool cpu_panel) {
  if (arrays[0]->is_held()) throw std::invalid_argument("the store's chunks are already held");
  std::vector<std::pair<int64_t, int64_t>> nnz, stream;
  int64_t shard, inner;
  for (int64_t b = 0; b < blocks_read_; ++b) {
    for (int64_t j = 0; j < gene_blocks_read_; ++j) {
      if (cpu_panel && !selected(j)) continue;
      arrays[ANNTILE_NNZ]->locate(b, j, &shard, &inner);
      nnz.emplace_back(shard, inner);
    }
    stream_chunks(b, cpu_panel, [&](int64_t c) {
      arrays[ANNTILE_INDICES]->locate(c, 0, &shard, &inner);
      stream.emplace_back(shard, inner);
    });
  }
  is_planned_ = true;
  return arrays[ANNTILE_INDICES]->plan_hold(stream) + arrays[ANNTILE_DATA]->plan_hold(stream) +
         arrays[ANNTILE_NNZ]->plan_hold(std::move(nnz));
}

void StoreIndex::hold(int64_t n_threads) {
  if (!is_planned_ || arrays[0]->is_held())
    throw std::invalid_argument("holding needs a plan first (anntile_store_plan_hold), and holds once");
  std::vector<std::pair<ShardedArray *, size_t>> files;
  for (auto &a : arrays) {
    a->allocate_held();
    for (size_t s = 0; s < a->n_shards(); ++s) files.emplace_back(a.get(), s);
  }
  run_on_threads(files.size(), n_threads, [&](size_t f, std::vector<uint8_t> &scratch) {
    files[f].first->hold_shard(files[f].second, scratch);
  });
  for (auto &a : arrays) a->finish_hold();
}

void StoreIndex::read_chunks(int array, int64_t n, const int64_t *coords, uint8_t *out, int64_t n_threads) const {
  if (array < 0 || array > 2 || n < 0 || n_threads < 1) throw std::invalid_argument("invalid chunk read");
  const ShardedArray &a = *arrays[array];
  const int64_t bytes = a.chunk_bytes();

  // Every coordinate must name a chunk of a shard of the array's grid
  for (int64_t i = 0; i < n; ++i)
    if (!a.has_chunk(coords[2 * i], coords[2 * i + 1]))
      throw std::invalid_argument("chunk coordinates outside the " + a.name() + " chunk grid");

  // Each thread decompresses whole chunks with its own zstd context; a chunk not stored becomes zeros
  run_on_threads(static_cast<size_t>(n), n_threads, [&](size_t i, std::vector<uint8_t> &raw) {
    thread_local std::unique_ptr<ZSTD_DCtx, size_t (*)(ZSTD_DCtx *)> dctx(ZSTD_createDCtx(), ZSTD_freeDCtx);
    if (!dctx) throw std::runtime_error("ZSTD_createDCtx failed (out of memory)");
    int64_t shard, inner;
    a.locate(coords[2 * i], coords[2 * i + 1], &shard, &inner);
    ChunkLocation where{};
    uint8_t *dst = out + i * bytes;
    if (!a.find(shard, inner, &where)) {
      std::memset(dst, 0, bytes);
      return;
    }
    const uint8_t *src = where.held;
    if (!src) {
      raw.resize(where.nbytes);
      read_exactly(where.fd, raw.data(), where.nbytes, where.offset, a.path(shard));
      src = raw.data();
    }
    decompress_chunk(dctx.get(), a, where, src, dst);
  });
}

int64_t StoreIndex::index_bytes() const {
  int64_t total = 0;
  for (auto &a : arrays) total += a->index_bytes();
  return total;
}

int64_t StoreIndex::held_bytes() const {
  int64_t total = 0;
  for (auto &a : arrays) total += a->held_bytes();
  return total;
}

}  // namespace anntile
