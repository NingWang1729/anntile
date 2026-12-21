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

// The C interface (anntile_native.h) of the CPU producer
// Python supplies a block schedule and reusable output slots. One producer runs that
// schedule on worker threads. Each next call hands back a slot number so Python can
// expose the existing buffer. The same interface serves file reads and cached frames.
#include <vector>

#include "c_api.h"
#include "cpu_producer.h"

using anntile::guarded;
using anntile::require;

extern "C" {

// A handle to a CPU producer
struct anntile_cpu_producer {
  std::unique_ptr<anntile::CpuProducer> producer;
};

int anntile_cpu_producer_start(const anntile_cpu_producer_desc *desc, anntile_cpu_producer **out) {
  return guarded([&] {
    require(desc, "desc");
    require(out, "out");
    if (desc->n_stores < 1 || !desc->stores) throw std::invalid_argument("a producer needs at least one store");
    // Retain each index in input order. CpuProducer uses that order to translate
    // global block IDs to a store and a local block number.
    std::vector<std::shared_ptr<anntile::StoreIndex>> stores;
    for (int64_t s = 0; s < desc->n_stores; ++s) {
      require(desc->stores[s], "a store");
      stores.push_back(desc->stores[s]->index);
    }
    *out = new anntile_cpu_producer{std::make_unique<anntile::CpuProducer>(std::move(stores), *desc)};
  });
}

// Advancing releases the previous slot. A successful call with slot -1 ends the
// schedule. For CUDA output, stream orders reuse against the consumer's queued work.
int anntile_cpu_producer_next(anntile_cpu_producer *producer, void *stream, int64_t *slot) {
  return guarded([&] {
    require(producer, "producer");
    require(slot, "slot");
    *slot = producer->producer->next(stream);
  });
}

// Report whether this CPU decoder can stage its output to a CUDA ring.
// Selecting the separate GPU decoder requires loading the GPU library.
int anntile_has_cuda(void) {
#ifdef ANNTILE_WITH_CUDA
  return 1;
#else
  return 0;
#endif
}

int anntile_cpu_producer_stats(anntile_cpu_producer *producer, anntile_producer_stats *out) {
  return guarded([&] {
    require(producer, "producer");
    require(out, "out");
    producer->producer->stats(out);
  });
}

// Destruction joins the workers before the caller can release the borrowed buffers.
void anntile_cpu_producer_free(anntile_cpu_producer *producer) { delete producer; }

}  // extern "C"
