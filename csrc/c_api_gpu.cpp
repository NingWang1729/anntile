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

// The C interface (anntile_native.h) of the GPU tiles and the GPU producer
// The Python bindings use two lifetimes. Open and load GpuTiles once for a gene selection,
// then start a GpuProducer for each block schedule. The caller allocates device buffers
// through a callback so PyTorch can account for the compressed storage and scratch space.
#include <algorithm>
#include <vector>

#include "c_api.h"
#include "gpu_producer.h"
#include "gpu_tiles.h"

using anntile::guarded;
using anntile::require;

// A handle to GPU tiles, shared with the producers that decode them
struct anntile_gpu_tiles {
  std::shared_ptr<anntile::GpuTiles> tiles;
};

// A handle to a GPU producer
struct anntile_gpu_producer {
  std::unique_ptr<anntile::GpuProducer> producer;
};

extern "C" {

// Read counts and offsets first. Python needs the resulting dimensions to allocate
// the per-gene counts array before load packs the two entry streams.
int anntile_gpu_tiles_open(const anntile_gpu_tiles_desc *desc, anntile_gpu_tiles **out,
                           anntile_gpu_tiles_sizes *sizes) {
  return guarded([&] {
    require(desc, "desc");
    require(out, "out");
    require(sizes, "sizes");
    if (desc->n_stores < 1 || !desc->stores) throw std::invalid_argument("GPU tiles need at least one store");
    std::vector<std::shared_ptr<anntile::StoreIndex>> stores;
    for (int64_t s = 0; s < desc->n_stores; ++s) {
      require(desc->stores[s], "a store");
      stores.push_back(desc->stores[s]->index);
    }
    auto tiles = std::make_shared<anntile::GpuTiles>(std::move(stores), desc->n_genes, desc->device, desc->threads);
    *sizes = tiles->sizes();
    *out = new anntile_gpu_tiles{std::move(tiles)};
  });
}

// Decoded rows have a common capacity. These lengths exclude trailing padding
// and tell a direct caller how many entries in each row are meaningful.
int anntile_gpu_tiles_lengths(const anntile_gpu_tiles *tiles, int64_t *lengths) {
  return guarded([&] {
    require(tiles, "tiles");
    require(lengths, "lengths");
    std::copy(tiles->tiles->lengths().begin(), tiles->tiles->lengths().end(), lengths);
  });
}

// Load in bounded groups and retain the Bitcomp chunks across schedules.
// The callback distinguishes temporary work buffers from allocations the caller must keep.
int anntile_gpu_tiles_load(anntile_gpu_tiles *tiles, uint8_t *nnz, void *stream, anntile_alloc_fn alloc,
                           void *context) {
  return guarded([&] {
    require(tiles, "tiles");
    tiles->tiles->load(nnz, static_cast<cudaStream_t>(stream), alloc, context);
  });
}

int anntile_gpu_tiles_held_bytes(const anntile_gpu_tiles *tiles, int64_t *held_bytes) {
  return guarded([&] {
    require(tiles, "tiles");
    require(held_bytes, "held_bytes");
    *held_bytes = tiles->tiles->held_bytes();
  });
}

// Direct decode returns sparse index and count rows. Training uses the producer
// below to also scatter those rows into dense batches and append covariates.
int anntile_gpu_tiles_decode(anntile_gpu_tiles *tiles, int64_t n, const int64_t *block_ids, uint8_t *idx,
                             uint8_t *data, void *stream, anntile_alloc_fn alloc, void *context) {
  return guarded([&] {
    require(tiles, "tiles");
    tiles->tiles->decode(n, block_ids, idx, data, static_cast<cudaStream_t>(stream), alloc, context);
  });
}

void anntile_gpu_tiles_free(anntile_gpu_tiles *tiles) { delete tiles; }

// The producer shares the loaded tiles and copies the schedule. Its output ring,
// per-gene counts, and optional covariates remain in caller-owned device memory.
int anntile_gpu_producer_start(const anntile_gpu_producer_desc *desc, anntile_gpu_producer **out,
                               anntile_alloc_fn alloc, void *context) {
  return guarded([&] {
    require(desc, "desc");
    require(desc->tiles, "desc->tiles");
    require(out, "out");
    *out = new anntile_gpu_producer{std::make_unique<anntile::GpuProducer>(desc->tiles->tiles, *desc, alloc, context)};
  });
}

// The first call establishes the consumer stream for this schedule. Each advance
// releases the old slot and waits on the next slot's ready event on that stream.
int anntile_gpu_producer_next(anntile_gpu_producer *producer, void *stream, int64_t *slot) {
  return guarded([&] {
    require(producer, "producer");
    require(slot, "slot");
    *slot = producer->producer->next(stream);
  });
}

int anntile_gpu_producer_stats(anntile_gpu_producer *producer, anntile_producer_stats *out) {
  return guarded([&] {
    require(producer, "producer");
    require(out, "out");
    producer->producer->stats(out);
  });
}

// Stop the worker and finish its queued work before reusing the ring.
void anntile_gpu_producer_free(anntile_gpu_producer *producer) { delete producer; }

}  // extern "C"
