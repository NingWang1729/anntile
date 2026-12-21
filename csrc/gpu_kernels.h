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

// Kernels of the GPU producer (gpu_kernels.cu), queued on a stream
#ifndef ANNTILE_GPU_KERNELS_H
#define ANNTILE_GPU_KERNELS_H

#include <cuda_runtime.h>

#include <cstdint>

namespace anntile {

// Queue the scatter of n_blocks cell blocks (device ids, decoded rows of idx_row_bytes and data_row_bytes per block,
// nnz rows of n_genes held genes) into the first n_out columns of out (n_out <= n_genes: the first n_out held
// genes), which must be zero (n_blocks x C rows of row_width floats)
void launch_scatter(const int64_t *ids, const uint8_t *idx_rows, int64_t idx_row_bytes, const uint16_t *data_rows,
                    int64_t data_row_bytes, const uint8_t *nnz, int64_t n_genes, int64_t n_out, int64_t row_width,
                    int64_t C, int64_t n_blocks, float *out, cudaStream_t stream);

// Queue the copy of every batch row's covariates (table: device float32, a row of width columns per cell of the read
// blocks, in block id order) into out's rows (out_row_width apart, starting at the covariate column); the batch's
// blocks are the n_blocks device ids
void launch_gather_covariates(const int64_t *ids, int64_t C, int64_t n_blocks, const float *table, int64_t width,
                              float *out, int64_t out_row_width, cudaStream_t stream);

}  // namespace anntile

#endif  // ANNTILE_GPU_KERNELS_H
