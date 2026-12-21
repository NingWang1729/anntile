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

// Convert Zstandard store chunks into reusable Bitcomp chunks, one per cell block
// for each entry stream. Loading resolves the gene order once. During training the
// producer can request whole packed rows using just the scheduled block IDs.
#include "gpu_tiles.h"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>

namespace anntile {

namespace {

constexpr int64_t LOAD_GROUP_BLOCKS = 512;   // Most blocks read and compressed at a time while loading
constexpr int64_t LOAD_SCRATCH_BYTES = int64_t{1} << 30;  // Device scratch budget of a load group (roughly)
constexpr int64_t ITEM_BYTES[GpuTiles::KINDS] = {1, 2};  // uint8 local cell indices, uint16 counts
constexpr int STREAM_ARRAYS[GpuTiles::KINDS] = {ANNTILE_INDICES, ANNTILE_DATA};
const nvcompType_t NVCOMP_TYPES[GpuTiles::KINDS] = {NVCOMP_TYPE_UCHAR, NVCOMP_TYPE_USHORT};

int64_t aligned(int64_t n) { return ceil_div(n, ALIGN) * ALIGN; }

// Run work queued on stream; if it throws, wait for what it queued before rethrowing, since the caller then releases
// the scratch that work uses (page-locked host memory may be handed out again at once)
template <class Work>
void synchronized_on_failure(cudaStream_t stream, Work work) {
  try {
    work();
  } catch (...) {
    cudaStreamSynchronize(stream);
    throw;
  }
}

nvcompBatchedBitcompCompressOpts_t compress_opts(int kind) {
  nvcompBatchedBitcompCompressOpts_t opts = nvcompBatchedBitcompCompressDefaultOpts;
  opts.data_type = NVCOMP_TYPES[kind];
  return opts;
}

}  // namespace

// Load's scratch, sized for the largest group: zero-padded rows on the host and the device, compressed slots, and the
// chunk tables
struct GpuTiles::LoadScratch {
  std::array<uint8_t *, GpuTiles::KINDS> host_rows{}, device_rows{}, slots{};
  std::array<int64_t, GpuTiles::KINDS> slot_bytes{};
  std::array<std::vector<uint8_t>, GpuTiles::KINDS> decoded;  // Store chunks, decompressed on host threads
  std::unique_ptr<ChunkTable> table;
};

GpuTiles::GpuTiles(std::vector<std::shared_ptr<StoreIndex>> stores, int64_t n_genes, int device, int64_t threads)
    : stores_(std::move(stores)), n_genes_(n_genes), threads_(threads), device_(device) {
  // Settings are checked by the Python side (anntile/_gpu_tiles.py); these checks keep a bad call from reading out of
  // bounds
  if (stores_.empty()) throw std::invalid_argument("GPU tiles need at least one store");
  if (device_ < 0 || threads_ < 1) throw std::invalid_argument("invalid GPU tiles settings");
  for (const auto &st : stores_) {
    if (st->C_ != stores_[0]->C_) throw std::invalid_argument("the stores must have the same cells per block");
    if (!st->panel.empty() && static_cast<int64_t>(st->panel.size()) != n_genes_)
      throw std::invalid_argument("panel width mismatch");
    if (n_genes_ < 1 || n_genes_ > std::min(st->n_genes_, st->gene_blocks_read_ * st->G_))
      throw std::invalid_argument("n_genes must be 1 to the genes of the gene blocks each store reads");
    for (int64_t b = 0; b < st->blocks_read_; ++b) blocks_.push_back({st.get(), b, st->offset(b, 0)});
  }
  read_nnz_rows();
  size_blocks();
}

// Build the per-block counts in output gene order. The same counts determine how
// much storage each row needs and where the scatter kernel finds each gene.
void GpuTiles::read_nnz_rows() {
  // Read physical counts in groups and retain one count per output gene.
  nnz_rows_.resize(blocks_.size() * n_genes_);
  int64_t row = 0;
  std::vector<int64_t> coords;
  std::vector<uint8_t> chunks;
  for (const auto &st : stores_) {
    const int64_t per_block = st->panel.empty() ? ceil_div(n_genes_, st->G_) : st->gene_blocks_read_;
    for (int64_t b0 = 0; b0 < st->blocks_read_; b0 += LOAD_GROUP_BLOCKS) {
      const int64_t b1 = std::min(b0 + LOAD_GROUP_BLOCKS, st->blocks_read_);
      coords.clear();
      for (int64_t b = b0; b < b1; ++b)
        for (int64_t j = 0; j < per_block; ++j) coords.insert(coords.end(), {b, j});
      chunks.resize((b1 - b0) * per_block * st->G_);
      st->read_chunks(ANNTILE_NNZ, (b1 - b0) * per_block, coords.data(), chunks.data(), threads_);
      for (int64_t b = b0; b < b1; ++b, ++row) {
        auto dst = nnz_rows_.data() + row * n_genes_;
        auto src = chunks.data() + (b - b0) * per_block * st->G_;
        if (st->panel.empty()) std::memcpy(dst, src, n_genes_);
        else for (int64_t i = 0; i < n_genes_; ++i) dst[i] = src[st->panel[i]];
      }
    }
  }
}

void GpuTiles::size_blocks() {
  // Scatter finds each gene by summing counts in output order. For a prefix,
  // those sums must land exactly on every internal tile boundary. Otherwise
  // one damaged tile shifts all later genes or takes scatter past the row.
  lengths_.resize(blocks_.size());
  int64_t longest = 0;
  for (size_t i = 0; i < blocks_.size(); ++i) {
    const Block &blk = blocks_[i];
    const StoreIndex &st = *blk.store;
    const uint8_t *nnz = nnz_rows_.data() + i * n_genes_;
    if (!st.panel.empty()) {
      lengths_[i] = std::accumulate(nnz, nnz + n_genes_, int64_t{0});
      longest = std::max(longest, lengths_[i]);
      continue;
    }
    int64_t length = 0;
    for (int64_t first = 0; first < n_genes_; first += st.G_) {
      const int64_t j = first / st.G_;
      const int64_t end = std::min(first + st.G_, n_genes_);
      const int64_t entries = std::accumulate(nnz + first, nnz + end, int64_t{0});
      const int64_t span = st.offset(blk.local, j + 1) - st.offset(blk.local, j);
      // A partial prefix omits genes. The final physical tile can also contain padding.
      if (entries > span || (entries < span && end == first + st.G_ && j + 1 < st.n_gene_blocks_))
        throw damaged_store("the per-gene counts of cell block " + std::to_string(blk.local) + ", gene block " +
                            std::to_string(j) + (entries > span ? " count more entries" : " count fewer entries") +
                            " than its tile holds");
      length += entries;
    }
    lengths_[i] = length;
    longest = std::max(longest, lengths_[i]);
  }

  // Every chunk is compressed from the same size, so it must fit nvCOMP's largest Bitcomp chunk
  sizes_.n_blocks = static_cast<int64_t>(blocks_.size());
  sizes_.nnz_bytes = sizes_.n_blocks * n_genes_;
  for (int k = 0; k < KINDS; ++k) {
    sizes_.chunk_bytes[k] = aligned(std::max<int64_t>(longest, 1) * ITEM_BYTES[k]);
    if (sizes_.chunk_bytes[k] > static_cast<int64_t>(nvcompBitcompCompressionMaxAllowedChunkSize))
      throw std::invalid_argument("GPU tiles hold each block's entries as one Bitcomp chunk of at most 16 MiB, but "
                                  "the longest block needs " + std::to_string(sizes_.chunk_bytes[k]) +
                                  " bytes: hold fewer genes, write the store with smaller cell blocks, or read "
                                  "the store on the CPU");
  }
}

int64_t GpuTiles::load_group_blocks() const {
  // Per block, a group's device scratch is a padded row and a compressed slot (about a row) of each kind
  const int64_t per_block = 2 * (sizes_.chunk_bytes[0] + sizes_.chunk_bytes[1]);
  const int64_t most = std::min(LOAD_GROUP_BLOCKS, std::max<int64_t>(sizes_.n_blocks, 1));
  int64_t budget = per_block;
  for (const auto &st : stores_) {
    if (!st->panel.empty()) {
      const int64_t extent = st->gene_blocks_read_ * st->G_;
      // Budget a count and a stream offset per physical gene, even when the panel is narrow.
      constexpr int64_t gene_bytes = sizeof(uint8_t) + sizeof(int64_t);
      constexpr int64_t entry_bytes = ITEM_BYTES[0] + ITEM_BYTES[1];
      // Each decoded stream can include an extra chunk at either end of the block.
      const int64_t entries = extent * st->C_ + 2 * st->L_;
      budget = std::max(budget, per_block + gene_bytes * extent + entry_bytes * entries);
    }
  }
  return std::clamp<int64_t>(LOAD_SCRATCH_BYTES / budget, 1, most);
}

void GpuTiles::load(uint8_t *nnz, cudaStream_t stream, anntile_alloc_fn alloc, void *context) {
  // A failed load leaves chunks half made: the tiles are then unusable, and new ones must be opened
  if (load_started_) throw std::invalid_argument("the GPU tiles were loaded already (or a load failed)");
  if (!nnz || !alloc) throw std::invalid_argument("nnz and alloc are needed");
  check_current_device(device_);
  load_started_ = true;

  // nvCOMP's alignment needs must be met by ALIGN
  for (int k = 0; k < KINDS; ++k) {
    nvcompAlignmentRequirements_t a{};
    check_nvcomp(nvcompBatchedBitcompCompressGetRequiredAlignments(compress_opts(k), &a),
                 "nvcompBatchedBitcompCompressGetRequiredAlignments");
    if (ALIGN % a.input || ALIGN % a.output) throw std::runtime_error("nvCOMP needs a larger alignment than anntile's");
  }

  // Scratch for the largest group, then every group in turn
  const int64_t group = load_group_blocks();
  LoadScratch s;
  for (int k = 0; k < KINDS; ++k) {
    const int64_t row = sizes_.chunk_bytes[k];
    size_t cap = 0;
    check_nvcomp(nvcompBatchedBitcompCompressGetMaxOutputChunkSize(row, compress_opts(k), &cap),
                 "nvcompBatchedBitcompCompressGetMaxOutputChunkSize");
    s.slot_bytes[k] = aligned(static_cast<int64_t>(cap));
    s.host_rows[k] = static_cast<uint8_t *>(allocate(alloc, context, group * row, true, false));
    s.device_rows[k] = static_cast<uint8_t *>(allocate(alloc, context, group * row, false, false));
    s.slots[k] = static_cast<uint8_t *>(allocate(alloc, context, group * s.slot_bytes[k], false, false));
    chunks_[k].assign(sizes_.n_blocks, nullptr);
    chunk_sizes_[k].assign(sizes_.n_blocks, 0);
  }
  s.table = std::make_unique<ChunkTable>(group, alloc, context);
  synchronized_on_failure(stream, [&] {
    for (int64_t b0 = 0; b0 < sizes_.n_blocks; b0 += group)
      load_group(b0, std::min(b0 + group, sizes_.n_blocks), nnz, stream, alloc, context, s);
  });
  loaded_ = true;
  std::vector<uint8_t>().swap(nnz_rows_);
}

void GpuTiles::load_group(int64_t b0, int64_t b1, uint8_t *nnz, cudaStream_t stream, anntile_alloc_fn alloc,
                          void *context, LoadScratch &s) {
  for (int k = 0; k < KINDS; ++k)
    std::memset(s.host_rows[k], 0, (b1 - b0) * sizes_.chunk_bytes[k]);

  // Both streams share chunk coordinates and panel spans for this run of blocks.
  for (int64_t r0 = b0; r0 < b1;) {
    const StoreIndex *st = blocks_[r0].store;
    int64_t r1 = r0;
    std::vector<int64_t> coords, first_row;
    for (; r1 < b1 && blocks_[r1].store == st; ++r1) {
      first_row.push_back(static_cast<int64_t>(coords.size() / 2));
      const int64_t first = blocks_[r1].first;
      const int64_t end = st->panel.empty() ? first + lengths_[r1]
          : st->offset(blocks_[r1].local, st->gene_blocks_read_);
      for (int64_t c = first / st->L_; c < ceil_div(end, st->L_); ++c) coords.insert(coords.end(), {c, 0});
    }
    for (int k = 0; k < KINDS; ++k) {
      const int64_t chunk_bytes = st->L_ * ITEM_BYTES[k];
      s.decoded[k].resize(coords.size() / 2 * chunk_bytes);
      st->read_chunks(STREAM_ARRAYS[k], coords.size() / 2, coords.data(), s.decoded[k].data(), threads_);
    }
    // first_row counts source chunks, src and dst count entries, and the copy length
    // is in bytes. Each index uses one byte and its matching count uses two.
    auto copy_entries = [&](int64_t b, int64_t src, int64_t dst, int64_t count) {
      if (!count) return;
      for (int k = 0; k < KINDS; ++k) {
        const auto item = ITEM_BYTES[k];
        std::memcpy(s.host_rows[k] + (b - b0) * sizes_.chunk_bytes[k] + dst * item,
                    s.decoded[k].data() + (first_row[b - r0] * st->L_ + src) * item, count * item);
      }
    };
    if (!st->panel.empty()) {
      // Resolve spans in bounded groups. Physical stream offsets differ from packed offsets.
      std::vector<int64_t> grid;
      const auto width = st->gene_blocks_read_ * st->G_;
      for (auto b = r0; b < r1; ++b)
        for (int64_t j = 0; j < st->gene_blocks_read_; ++j) grid.insert(grid.end(), {blocks_[b].local, j});
      std::vector<uint8_t> counts((r1 - r0) * width);
      st->read_chunks(ANNTILE_NNZ, grid.size() / 2, grid.data(), counts.data(), threads_);
      std::vector<int64_t> starts(width);
      for (auto b = r0; b < r1; ++b) {
        if (lengths_[b] == 0) continue;
        const auto &block = blocks_[b];
        const auto base = block.first / st->L_ * st->L_;
        int64_t dst = 0;
        auto nnz = counts.data() + (b - r0) * width;
        for (int64_t j = 0; j < st->gene_blocks_read_; ++j) {
          auto pos = st->offset(block.local, j);
          for (int64_t g = j * st->G_; g < std::min(st->n_genes_, (j + 1) * st->G_); ++g) {
            starts[g] = pos - base;
            pos += nnz[g];
          }
          if (pos > st->offset(block.local, j + 1)) throw damaged_store("invalid panel offsets");
        }
        for (int64_t col = 0; col < n_genes_; ++col) {
          auto g = st->panel[col];
          if (nnz[g] != nnz_rows_[b * n_genes_ + col]) throw damaged_store("panel counts changed");
          copy_entries(b, starts[g], dst, nnz[g]);
          dst += nnz[g];
        }
      }
    } else {
      for (auto b = r0; b < r1; ++b) copy_entries(b, blocks_[b].first % st->L_, 0, lengths_[b]);
    }
    r0 = r1;
  }

  // GPU scatter trusts the packed indices. Validate populated entries before transfer.
  for (auto b = b0; b < b1; ++b) {
    const auto indices = s.host_rows[0] + (b - b0) * sizes_.chunk_bytes[0];
    uint8_t largest = 0;
    for (int64_t j = 0; j < lengths_[b]; ++j) largest = std::max(largest, indices[j]);
    if (largest >= blocks_[b].store->C_) throw damaged_store("a csc tile has a local cell index past its block");
  }
  check_cuda(cudaMemcpyAsync(nnz + b0 * n_genes_, nnz_rows_.data() + b0 * n_genes_, (b1 - b0) * n_genes_,
                             cudaMemcpyHostToDevice, stream),
             "cudaMemcpyAsync");

  for (int k = 0; k < KINDS; ++k) {
    const int64_t row = sizes_.chunk_bytes[k];
    // Compress every row into its slot, one Bitcomp chunk each
    check_cuda(cudaMemcpyAsync(s.device_rows[k], s.host_rows[k], (b1 - b0) * row, cudaMemcpyHostToDevice, stream),
               "cudaMemcpyAsync");
    for (int64_t b = b0; b < b1; ++b)
      s.table->set(b - b0, s.device_rows[k] + (b - b0) * row, row, s.slots[k] + (b - b0) * s.slot_bytes[k],
                   s.slot_bytes[k]);
    s.table->upload(b1 - b0, stream);
    size_t temp_bytes = 0;
    check_nvcomp(nvcompBatchedBitcompCompressGetTempSize(b1 - b0, row, compress_opts(k), &temp_bytes, (b1 - b0) * row,
                                                         stream),
                 "nvcompBatchedBitcompCompressGetTempSize");
    void *temp = allocate(alloc, context, static_cast<int64_t>(temp_bytes), false, false);
    check_nvcomp(nvcompBatchedBitcompCompressAsync(s.table->in(), s.table->in_sizes(), row, b1 - b0, temp, temp_bytes,
                                                   s.table->out(), s.table->out_sizes(), compress_opts(k),
                                                   s.table->statuses(), stream),
                 "nvcompBatchedBitcompCompressAsync");
    s.table->download(stream, "compression");

    // Pack the compressed chunks end to end, at aligned offsets, into memory kept with the tiles
    // The compressor needs worst-case output space. Retaining that stride
    // would waste GPU memory on sparse blocks. Round each actual size up
    // individually so every chunk can be passed directly to the decoder.
    int64_t total = 0;
    for (int64_t b = b0; b < b1; ++b) total += aligned(static_cast<int64_t>(s.table->out_size(b - b0)));
    auto *packed = static_cast<uint8_t *>(allocate(alloc, context, total, false, true));
    int64_t at = 0;
    for (int64_t b = b0; b < b1; ++b) {
      const size_t size = s.table->out_size(b - b0);
      check_cuda(cudaMemcpyAsync(packed + at, s.slots[k] + (b - b0) * s.slot_bytes[k], size,
                                 cudaMemcpyDeviceToDevice, stream),
                 "cudaMemcpyAsync");
      chunks_[k][b] = packed + at;
      chunk_sizes_[k][b] = size;
      at += aligned(static_cast<int64_t>(size));
    }
    held_bytes_ += total;
    check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
  }
}

void GpuTiles::decode(int64_t n, const int64_t *block_ids, uint8_t *idx, uint8_t *data, cudaStream_t stream,
                      anntile_alloc_fn alloc, void *context) {
  if (!idx || !data || !alloc) throw std::invalid_argument("invalid decode arguments");
  check_current_device(device_);
  DecodeScratch s = decode_scratch(n, stream, alloc, context, false);
  synchronized_on_failure(stream, [&] {
    queue_decode(n, block_ids, idx, data, s, stream);
    check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    check_decoded(s);
  });
}

GpuTiles::DecodeScratch GpuTiles::decode_scratch(int64_t capacity, cudaStream_t stream, anntile_alloc_fn alloc,
                                                 void *context, bool keep) const {
  if (!loaded_) throw std::invalid_argument("the GPU tiles are not loaded");
  if (capacity < 1) throw std::invalid_argument("decoding needs at least one block");
  DecodeScratch s;
  s.capacity = capacity;
  for (int k = 0; k < KINDS; ++k) s.tables[k] = std::make_unique<ChunkTable>(capacity, alloc, context, keep);

  // One temp buffer, large enough for either kind's call
  for (int k = 0; k < KINDS; ++k) {
    const int64_t row = sizes_.chunk_bytes[k];
    size_t bytes = 0;
    check_nvcomp(nvcompBatchedBitcompDecompressGetTempSize(capacity, row, nvcompBatchedBitcompDecompressDefaultOpts,
                                                           &bytes, capacity * row, stream),
                 "nvcompBatchedBitcompDecompressGetTempSize");
    s.temp_bytes = std::max(s.temp_bytes, bytes);
  }
  // nvCOMP 6.1 refuses a NULL temp buffer even when it needs only a few bytes
  s.temp = allocate(alloc, context, static_cast<int64_t>(s.temp_bytes), false, keep);
  return s;
}

// Build the nvCOMP request in scheduled order. The caller must wait for the stream
// and check every result before using the rows, including in the dense scatter kernel.
void GpuTiles::queue_decode(int64_t n, const int64_t *block_ids, uint8_t *idx, uint8_t *data, DecodeScratch &s,
                            cudaStream_t stream) const {
  if (n < 1 || n > s.capacity || !block_ids || !idx || !data) throw std::invalid_argument("invalid decode arguments");
  for (int64_t i = 0; i < n; ++i)
    if (block_ids[i] < 0 || block_ids[i] >= sizes_.n_blocks)
      throw std::invalid_argument("block ids must be 0 to the read blocks - 1");

  // One call per kind: nvCOMP reads one Bitcomp handle per call, so a call takes chunks of one element type
  uint8_t *out[KINDS] = {idx, data};
  for (int k = 0; k < KINDS; ++k) {
    ChunkTable &table = *s.tables[k];
    const int64_t row = sizes_.chunk_bytes[k];
    for (int64_t i = 0; i < n; ++i)
      table.set(i, chunks_[k][block_ids[i]], chunk_sizes_[k][block_ids[i]], out[k] + i * row, row);
    table.upload(n, stream);
    check_nvcomp(nvcompBatchedBitcompDecompressAsync(table.in(), table.in_sizes(), table.out_buffer_sizes(),
                                                     table.out_sizes(), n, s.temp, s.temp_bytes, table.out(),
                                                     nvcompBatchedBitcompDecompressDefaultOpts, table.statuses(),
                                                     stream),
                 "nvcompBatchedBitcompDecompressAsync");
    table.queue_download(stream);
  }
}

void GpuTiles::check_decoded(const DecodeScratch &s) const {
  for (int k = 0; k < KINDS; ++k) {
    const ChunkTable &table = *s.tables[k];
    table.check("decompression");
    for (int64_t i = 0; i < table.n; ++i)
      if (static_cast<int64_t>(table.out_size(i)) != sizes_.chunk_bytes[k])
        throw cuda_error("a Bitcomp chunk decompressed to " + std::to_string(table.out_size(i)) + " bytes, not " +
                         std::to_string(sizes_.chunk_bytes[k]));
  }
}

}  // namespace anntile
