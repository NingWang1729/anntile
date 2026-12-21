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

// The C interface (anntile_native.h) of the store index, built into every library, with the library's error message
// and build id
// Python passes array shapes and tile offsets through a descriptor. Opening a handle builds the
// index shared by direct chunk reads, CPU batch producers, and the GPU packing step. Each library
// has its own copy of these entry points. Keep a handle with the library that opened it.
#include "c_api.h"

namespace anntile {
thread_local std::string last_error;
}  // namespace anntile

using anntile::guarded;
using anntile::require;

// Keep both directions of the gene selection. GPU packing visits panel in output order.
// CPU scatter visits stored genes and looks up their destinations in output, where -1 means skip.
// panel_blocks lets the CPU reader skip entire tiles before decompressing them.
static void set_panel(anntile::StoreIndex &st, const int64_t *panel, int64_t n) {
  const auto limit = std::min(st.n_genes_, st.gene_blocks_read_ * st.G_);
  if (n <= 0 || n > limit) throw std::invalid_argument("invalid panel width");
  // With panel [5, 2] and four genes per tile, stored gene 5 writes column
  // 0 and gene 2 writes column 1. Both tiles must be read even though the
  // output is narrower than a single tile.
  st.output.assign(limit, -1);
  st.panel_blocks.resize(st.gene_blocks_read_);
  for (int64_t i = 0; i < n; ++i) {
    auto g = panel[i];
    if (g < 0 || g >= limit || st.output[g] >= 0) throw std::invalid_argument("invalid panel index");
    st.output[g] = i;
    st.panel_blocks[g / st.G_] = 1;
  }
  st.panel.assign(panel, panel + n);
}

extern "C" {

const char *anntile_last_error(void) { return anntile::last_error.c_str(); }

const char *anntile_build_id(void) { return ANNTILE_SOURCE_HASH; }

// For a leading gene prefix the stored column is already the output column.
// The panel variant below installs an explicit mapping before returning the handle.
int anntile_store_open(const anntile_store_desc *desc, int64_t n_threads, anntile_store **out) {
  return guarded([&] {
    require(desc, "desc");
    require(out, "out");
    *out = new anntile_store{std::make_shared<anntile::StoreIndex>(*desc, n_threads)};
  });
}

int anntile_store_open_panel(const anntile_store_desc *desc, int64_t threads, const int64_t *panel,
                            int64_t n, anntile_store **out) {
  return guarded([&] {
    require(desc, "desc");
    require(panel, "panel");
    require(out, "out");
    auto st = std::make_shared<anntile::StoreIndex>(*desc, threads);
    set_panel(*st, panel, n);
    *out = new anntile_store{std::move(st)};
  });
}

// Use the compressed bytes already owned by a Python store. The index can be shared
// by producers, but the caller must keep the underlying shard buffers alive too.
int anntile_store_open_resident(const anntile_store_desc *desc, const anntile_resident_shard *shards,
                                int64_t count, const int64_t *panel, int64_t n, anntile_store **out) {
  return guarded([&] {
    require(desc, "desc");
    require(shards, "shards");
    require(out, "out");
    auto st = std::make_shared<anntile::StoreIndex>(*desc, 1, shards, count);
    if (panel) set_panel(*st, panel, n);
    *out = new anntile_store{std::move(st)};
  });
}

void anntile_store_free(anntile_store *store) { delete store; }

// Plan before allocating so Python can check host memory. The CPU plan can omit interior
// chunks between selected genes. GPU packing reads the full span and needs the general plan.
int anntile_store_plan_cpu_hold(anntile_store *store, int64_t *held_bytes) {
  return guarded([&] {
    require(store, "store");
    require(held_bytes, "held_bytes");
    *held_bytes = store->index->plan_hold(true);
  });
}

int anntile_store_plan_hold(anntile_store *store, int64_t *held_bytes) {
  return guarded([&] {
    require(store, "store");
    require(held_bytes, "held_bytes");
    *held_bytes = store->index->plan_hold();
  });
}

int anntile_store_hold(anntile_store *store, int64_t n_threads) {
  return guarded([&] {
    require(store, "store");
    if (n_threads < 1) throw std::invalid_argument("n_threads must be at least 1");
    store->index->hold(n_threads);
  });
}

int anntile_store_sizes(const anntile_store *store, int64_t *index_bytes, int64_t *held_bytes) {
  return guarded([&] {
    require(store, "store");
    require(index_bytes, "index_bytes");
    require(held_bytes, "held_bytes");
    *index_bytes = store->index->index_bytes();
    *held_bytes = store->index->held_bytes();
  });
}

// Direct reads bypass the producer ring. The caller supplies a destination for each
// requested chunk in request order, including slots for chunks that decode to zeros.
int anntile_store_read_chunks(anntile_store *store, int32_t array, int64_t n, const int64_t *coords, uint8_t *out,
                              int64_t n_threads) {
  return guarded([&] {
    require(store, "store");
    if (n > 0) {
      require(coords, "coords");
      require(out, "out");
    }
    store->index->read_chunks(array, n, coords, out, n_threads);
  });
}

}  // extern "C"
