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

// CUDA helpers shared by the libraries' CUDA code: errors become cuda_error exceptions naming the call, and the
// calling thread's current device is checked, never set (the caller sets it).
#ifndef ANNTILE_CUDA_UTIL_H
#define ANNTILE_CUDA_UTIL_H

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "store_index.h"

namespace anntile {

// Throw cuda_error naming the CUDA call that failed
inline void check_cuda(cudaError_t error, const char *call) {
  if (error != cudaSuccess) throw cuda_error(std::string(call) + " failed: " + cudaGetErrorString(error));
}

// Throw invalid_argument unless the calling thread's current CUDA device is device. The caller (torch.cuda.device in
// Python) sets it: setting and restoring it here would create a context on a device the process never used.
inline void check_current_device(int device) {
  int current = -1;
  check_cuda(cudaGetDevice(&current), "cudaGetDevice");
  if (current != device)
    throw std::invalid_argument("the calling thread's current CUDA device (" + std::to_string(current) +
                                ") is not the one asked for (" + std::to_string(device) + ")");
}

}  // namespace anntile

#endif  // ANNTILE_CUDA_UTIL_H
