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

// What every C interface file of a library shares: the store handle, and guarded(), which turns a C++ exception into a
// status code and keeps its message for anntile_last_error(). Each library defines its own last_error
// (c_api_store.cpp), so each reports its own calls' errors.
#ifndef ANNTILE_C_API_H
#define ANNTILE_C_API_H

#include <memory>
#include <new>
#include <stdexcept>
#include <string>

#include "anntile_native.h"
#include "store_index.h"

// A handle to a store: shared, so that later users of the store (producers, GPU tiles) keep it alive after the caller
// frees its handle
struct anntile_store {
  std::shared_ptr<anntile::StoreIndex> index;
};

namespace anntile {

// The message of the calling thread's last failed call into this library
extern thread_local std::string last_error;

// Run body; return ANNTILE_OK, or the status of the exception it threw, keeping the exception's message
template <typename Body>
inline int guarded(Body body) {
  try {
    body();
    last_error.clear();
    return ANNTILE_OK;
  } catch (const std::invalid_argument &e) {
    last_error = e.what();
    return ANNTILE_BAD_ARGUMENT;
  } catch (const anntile::damaged_store &e) {
    last_error = std::string(e.what()) + ": the store is damaged; write it again with anntile.write";
    return ANNTILE_DAMAGED_STORE;
  } catch (const anntile::cuda_error &e) {
    last_error = e.what();
    return ANNTILE_CUDA_ERROR;
  } catch (const anntile::io_error &e) {
    last_error = e.what();
    return ANNTILE_IO;
  } catch (const std::bad_alloc &) {
    last_error = "out of memory";
    return ANNTILE_INTERNAL;
  } catch (const std::exception &e) {
    last_error = e.what();
    return ANNTILE_INTERNAL;
  } catch (...) {
    last_error = "unknown error";
    return ANNTILE_INTERNAL;
  }
}

// Throw std::invalid_argument unless a pointer argument is set
inline void require(const void *pointer, const char *name) {
  if (!pointer) throw std::invalid_argument(std::string(name) + " is NULL");
}

}  // namespace anntile

#endif  // ANNTILE_C_API_H
