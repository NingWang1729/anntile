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

// Kernels of the GPU producer: scatter the decoded csc entries of a batch of cell blocks into a dense float32 batch,
// and copy each cell's covariate row after its genes.
#include "gpu_kernels.h"

#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>

#include <cstdint>

namespace anntile {

namespace {

constexpr int GENES_PER_CTA = 256;  // Threads per CTA, one gene each

// Grid: (cell blocks of the batch, gene ranges of GENES_PER_CTA). Within a cell block, entries are gene-major: gene g
// holds nnz[g] consecutive entries, each a local cell index (uint8) and a count (uint16). The CTA finds where its
// first gene's entries start (sum of nnz over the genes before its range), scans its genes' nnz for each thread's
// start, and each thread of a gene below n_out writes its gene's entries: out[(b * C + cell) * row_width + gene] =
// count (row_width >= n_out: covariate columns may follow the genes). The batch holds the first n_out genes of the
// n_genes held: genes from n_out on, in the last range, join the scan but are not written; they come after every
// written gene, so no written start changes.
// Re-summing nnz before the range costs O(n_out * n_genes / GENES_PER_CTA) byte reads per block (32K at 4096 genes):
// cheaper than keeping per-gene offsets in device memory for every block.
__global__ void scatter_kernel(const int64_t *ids, const uint8_t *idx_rows, int64_t idx_row_bytes,
                               const uint16_t *data_rows, int64_t data_row_bytes, const uint8_t *nnz, int n_genes,
                               int n_out, int row_width, int C, float *out) {
  using Reduce = cub::BlockReduce<int, GENES_PER_CTA>;
  using Scan = cub::BlockScan<int, GENES_PER_CTA>;
  __shared__ union {
    typename Reduce::TempStorage reduce;
    typename Scan::TempStorage scan;
  } temp;
  __shared__ int before_range;

  const int b = blockIdx.x;
  const int first_gene = blockIdx.y * GENES_PER_CTA;
  const uint8_t *block_nnz = nnz + ids[b] * n_genes;

  // Entries of the genes before this CTA's range
  int partial = 0;
  for (int g = threadIdx.x; g < first_gene; g += GENES_PER_CTA) partial += block_nnz[g];
  const int total = Reduce(temp.reduce).Sum(partial);
  if (threadIdx.x == 0) before_range = total;
  __syncthreads();  // Also lets temp be reused by the scan

  // This thread's gene and where its entries start in the block's rows
  const int gene = first_gene + threadIdx.x;
  const int count = gene < n_genes ? block_nnz[gene] : 0;
  int start;
  // For counts [2, 0, 3] the exclusive scan gives [0, 2, 2]. If five
  // entries precede this range the three genes start at [5, 7, 7].
  // The empty gene writes nothing, so the last two starts can coincide.
  Scan(temp.scan).ExclusiveSum(count, start);
  start += before_range;

  const uint8_t *idx = idx_rows + b * idx_row_bytes;
  const uint16_t *data = reinterpret_cast<const uint16_t *>(reinterpret_cast<const uint8_t *>(data_rows) +
                                                            b * data_row_bytes);
  float *rows = out + static_cast<int64_t>(b) * C * row_width;
  if (gene < n_out)
    for (int j = start; j < start + count; ++j) rows[static_cast<int64_t>(idx[j]) * row_width + gene] = data[j];
}

// One CTA per output row: row r is local cell r % C of the batch's block r / C, whose covariates are table row
// ids[r / C] * C + r % C; out[r * out_row_width + c] = that row's column c, for every column c < width
__global__ void gather_covariates_kernel(const int64_t *ids, int C, const float *table, int width, float *out,
                                         int64_t out_row_width) {
  const int64_t row = blockIdx.x;
  const float *from = table + (ids[row / C] * C + row % C) * width;
  for (int c = threadIdx.x; c < width; c += blockDim.x) out[row * out_row_width + c] = from[c];
}

}  // namespace

void launch_scatter(const int64_t *ids, const uint8_t *idx_rows, int64_t idx_row_bytes, const uint16_t *data_rows,
                    int64_t data_row_bytes, const uint8_t *nnz, int64_t n_genes, int64_t n_out, int64_t row_width,
                    int64_t C, int64_t n_blocks, float *out, cudaStream_t stream) {
  // Only the gene ranges that hold written genes get CTAs: each CTA sums the counts before its range itself
  const auto gene_ranges = (n_out + GENES_PER_CTA - 1) / GENES_PER_CTA;
  const dim3 grid(static_cast<unsigned>(n_blocks), static_cast<unsigned>(gene_ranges));
  scatter_kernel<<<grid, GENES_PER_CTA, 0, stream>>>(ids, idx_rows, idx_row_bytes, data_rows, data_row_bytes, nnz,
                                                     static_cast<int>(n_genes), static_cast<int>(n_out),
                                                     static_cast<int>(row_width), static_cast<int>(C), out);
}

void launch_gather_covariates(const int64_t *ids, int64_t C, int64_t n_blocks, const float *table, int64_t width,
                              float *out, int64_t out_row_width, cudaStream_t stream) {
  const int threads = static_cast<int>(width < GENES_PER_CTA ? width : GENES_PER_CTA);
  gather_covariates_kernel<<<static_cast<unsigned>(n_blocks * C), threads, 0, stream>>>(
      ids, static_cast<int>(C), table, static_cast<int>(width), out, out_row_width);
}

}  // namespace anntile
