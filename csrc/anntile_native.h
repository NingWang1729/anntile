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

/*
 * The C interface of anntile's native library, loaded from Python with ctypes (anntile/_native.py).
 *
 * For calls that return a status, ANNTILE_OK means success. On failure, anntile_last_error() returns the message
 * of the failure, for the calling thread, until that thread's next call. Buffers and arrays are owned by the caller
 * and passed as pointers; the library keeps no pointer to them after a call returns unless a function says so.
 */
#ifndef ANNTILE_NATIVE_H
#define ANNTILE_NATIVE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ANNTILE_API __attribute__((visibility("default")))

/* Status codes */
enum {
  ANNTILE_OK = 0,
  ANNTILE_BAD_ARGUMENT = 1,   /* an argument the caller should have checked (Python raises ValueError) */
  ANNTILE_DAMAGED_STORE = 2,  /* the store's files are not as the format specifies (ValueError) */
  ANNTILE_IO = 3,             /* a file could not be opened or read (RuntimeError) */
  ANNTILE_INTERNAL = 4,       /* any other failure (RuntimeError) */
  ANNTILE_CUDA_ERROR = 5      /* a CUDA call failed (RuntimeError) */
};

/* The X arrays of a store the library reads, in this order in anntile_store_desc.arrays */
enum { ANNTILE_INDICES = 0, ANNTILE_DATA = 1, ANNTILE_NNZ = 2 };

/* One sharded X array: its chunk grid, cut into shards (docs/format.md) */
typedef struct {
  int32_t ndim;                    /* 1 (indices, data) or 2 (nnz) */
  int64_t chunks_per_shard[2];     /* inner chunks per shard, per dimension */
  int64_t shard_grid[2];           /* shards per dimension */
  int64_t chunk_bytes;             /* decompressed bytes of one inner chunk */
  const char *const *shard_paths;  /* one path per shard, in C order over the shard grid; a missing file is all zero */
} anntile_array_desc;

/* A store: its three sharded X arrays, its tile offsets, and the cell blocks and gene blocks the library will read */
typedef struct {
  anntile_array_desc arrays[3];  /* indices, data, nnz */
  const int64_t *tile_offsets;   /* int64 (n_cell_blocks, n_gene_blocks + 1), row-major; copied at open */
  int64_t n_cell_blocks, n_gene_blocks;
  int64_t cell_block, gene_block, chunk_entries, n_genes;
  int64_t blocks_read;           /* cell blocks 0 .. blocks_read - 1 are the only ones read */
  int64_t gene_blocks_read;      /* gene blocks 0 .. gene_blocks_read - 1 are the only ones read */
} anntile_store_desc;

typedef struct anntile_store anntile_store;

/* The message of the calling thread's last failure ("" if none) */
ANNTILE_API const char *anntile_last_error(void);

/* SHA-256 of the native sources the library was built from (CMakeLists.txt states how it is computed) */
ANNTILE_API const char *anntile_build_id(void);

/* Open a store: open every shard file and read every shard index, on n_threads threads */
// Copy n unique physical columns in output order. All must be in the read gene blocks.
ANNTILE_API int anntile_store_open_panel(const anntile_store_desc *desc, int64_t threads, const int64_t *panel,
                            int64_t n, anntile_store **out);
ANNTILE_API int anntile_store_open(const anntile_store_desc *desc, int64_t n_threads, anntile_store **out);

/* Borrow one buffer per shard. Keep payloads alive until every producer has stopped.
   The index is copied. A null payload represents an entirely empty shard. */
typedef struct {
  const uint8_t *payload;
  uint64_t size;
  const uint64_t *index;
  uint64_t entries;
} anntile_resident_shard;

ANNTILE_API int anntile_store_open_resident(const anntile_store_desc *desc, const anntile_resident_shard *shards,
                                           int64_t count, const int64_t *panel, int64_t n, anntile_store **out);

/* Release the caller's handle; the store is freed once nothing else that uses it remains */
ANNTILE_API void anntile_store_free(anntile_store *store);

/* Plan chunks for the CPU producer and set *held_bytes to their compressed size.
 * Call anntile_store_hold to load them. This plan is unsuitable for GPU packing or arbitrary reads. */
ANNTILE_API int anntile_store_plan_cpu_hold(anntile_store *store, int64_t *held_bytes);

/* Plan to hold every stored chunk the read blocks need; set *held_bytes to their compressed size */
ANNTILE_API int anntile_store_plan_hold(anntile_store *store, int64_t *held_bytes);

/* Read the planned chunks into memory on n_threads threads, then close the store's files */
ANNTILE_API int anntile_store_hold(anntile_store *store, int64_t n_threads);

/* Bytes of the shard indexes and of the held chunks (0 unless held) */
ANNTILE_API int anntile_store_sizes(const anntile_store *store, int64_t *index_bytes, int64_t *held_bytes);

/*
 * Decompress n inner chunks of one array (ANNTILE_INDICES, ANNTILE_DATA, or ANNTILE_NNZ) into out, chunk_bytes
 * each, in the order asked. coords holds n (row, column) chunk-grid coordinates, column 0 for 1-D arrays. A chunk that
 * is not stored is written as zeros.
 */
ANNTILE_API int anntile_store_read_chunks(anntile_store *store, int32_t array, int64_t n, const int64_t *coords,
                                          uint8_t *out, int64_t n_threads);

/* A CPU producer: native threads that make dense float32 batches into a ring of host buffers the caller owns */
typedef struct anntile_cpu_producer anntile_cpu_producer;

typedef struct {
  int64_t n_stores;
  anntile_store *const *stores;  /* read as one: block ids run through each store's read blocks, store after store */
  int64_t n_genes;               /* batch columns: panel or leading genes, then covariates */
  int64_t blocks_per_batch;      /* k: each batch is k x cell_block rows */
  int64_t n_batches;
  const int64_t *block_ids;      /* int64 (n_batches, k); copied at start */
  const float *covariates;       /* float32 (read blocks x cell_block, n_covariates): each read block's cells' rows, in
                                    block id order; or NULL. Read until the producer is freed. */
  int64_t n_covariates;
  int64_t threads;
  int64_t n_slots;               /* at least threads + 2 */
  float *const *host_slots;      /* n_slots float32 buffers of k x cell_block x (n_genes + n_covariates); written
                                    until the producer is freed; page-locked when device >= 0 */
  int32_t device;                /* -1: batches stay in host_slots; else the CUDA device of device_slots */
  float *const *device_slots;    /* with a device: n_slots device buffers the size of the host slots, written
                                    (each from its host slot) until the producer is freed; else NULL */
} anntile_cpu_producer_desc;

/* Counters of a producer since its start */
typedef struct {
  int64_t batches;         /* batches made */
  int64_t consumer_waits;  /* calls of next() that waited for a batch */
  int64_t bytes_read;      /* compressed bytes read from files */
  int64_t preads;          /* reads from files */
  double consumer_wait_s;  /* seconds next() waited */
  double cpu_s;            /* the threads' CPU seconds */
} anntile_producer_stats;

/* Start a producer's threads; with a device ring, the calling thread's current CUDA device must be the ring's */
ANNTILE_API int anntile_cpu_producer_start(const anntile_cpu_producer_desc *desc, anntile_cpu_producer **out);

/*
 * Release the slot the caller held, wait for the next batch, and set *slot to its slot, or to -1 once every batch was
 * returned. A thread's failure is returned at the batch that failed, after the batches before it.
 *
 * With a device ring, the calling thread's current CUDA device must be the ring's, and stream is the consumer's CUDA
 * stream (cudaStream_t; NULL is the legacy default stream), the same at every call: the held slot is released once
 * the work queued on stream so far is done, and stream waits (on the device, not the host) until the new batch is
 * copied. Host rings ignore stream.
 */
ANNTILE_API int anntile_cpu_producer_next(anntile_cpu_producer *producer, void *stream, int64_t *slot);

/* Return 1 if the library was built with CUDA (device rings), else 0 */
ANNTILE_API int anntile_has_cuda(void);

ANNTILE_API int anntile_cpu_producer_stats(anntile_cpu_producer *producer, anntile_producer_stats *out);

/* Stop the threads, join them, and free the producer; batches not taken are dropped */
ANNTILE_API void anntile_cpu_producer_free(anntile_cpu_producer *producer);

/*
 * GPU tiles (libanntile_gpu.so): each block's panel or leading genes, held on a CUDA device
 * compressed with nvCOMP's Bitcomp, one chunk per block and entry stream, for GPU batches. All device and page-locked
 * memory comes from the caller's allocator (anntile_alloc_fn), so it is counted where the caller counts its own.
 */
typedef struct anntile_gpu_tiles anntile_gpu_tiles;

/*
 * Allocate nbytes of device memory (pinned = 0, on the tiles' device) or page-locked host memory (pinned = 1); return
 * its address, or NULL if it cannot. keep = 1: the memory must live until the tiles are freed (the held chunks);
 * keep = 0: it is scratch, unused once the call that asked for it returns.
 */
typedef void *(*anntile_alloc_fn)(void *context, int64_t nbytes, int32_t pinned, int32_t keep);

typedef struct {
  int64_t n_stores;
  anntile_store *const *stores;  /* read as one, as for the CPU producer; each opened to read the gene blocks that hold
                                    n_genes */
  int64_t n_genes;               /* number of panel genes or leading stored genes per block */
  int32_t device;                /* CUDA device; the calling thread's current device must be it */
  int64_t threads;               /* host threads reading and decompressing the store chunks at load */
} anntile_gpu_tiles_desc;

/* Sizes of GPU tiles, known before loading */
typedef struct {
  int64_t n_blocks;        /* read blocks of all stores */
  int64_t chunk_bytes[2];  /* uncompressed bytes of every block's chunk: local cell indices (uint8), counts (uint16) */
  int64_t nnz_bytes;       /* the per-gene entry counts the caller holds: n_blocks x n_genes uint8 */
} anntile_gpu_tiles_sizes;

/*
 * Check the settings and size the tiles from the stores' tile offsets and per-gene counts. Fails (BAD_ARGUMENT) when a
 * block's chunk would exceed nvCOMP's largest Bitcomp chunk (16 MiB).
 */
ANNTILE_API int anntile_gpu_tiles_open(const anntile_gpu_tiles_desc *desc, anntile_gpu_tiles **out,
                                       anntile_gpu_tiles_sizes *sizes);

/* Each read block's held entries (int64 n_blocks): the length of its chunks' meaningful part */
ANNTILE_API int anntile_gpu_tiles_lengths(const anntile_gpu_tiles *tiles, int64_t *lengths);

/*
 * Read every block's entries, compress them on the device, and keep the chunks in memory from alloc. nnz: the caller's
 * device buffer of sizes.nnz_bytes, filled with each block's per-gene counts. Runs on stream after the work queued on
 * it (the allocator's memory is ready there) and synchronizes it; the calling thread's current device must be the
 * tiles'. Once only: after a failed load, the tiles can only be freed.
 */
ANNTILE_API int anntile_gpu_tiles_load(anntile_gpu_tiles *tiles, uint8_t *nnz, void *stream, anntile_alloc_fn alloc,
                                       void *context);

/* Device bytes of the held chunks, once loaded */
ANNTILE_API int anntile_gpu_tiles_held_bytes(const anntile_gpu_tiles *tiles, int64_t *held_bytes);

/*
 * Decompress n blocks' chunks (host block ids) into idx (n x chunk_bytes[0]) and data (n x chunk_bytes[1]) device rows
 * on stream, after the work queued on it, and wait for it; each row's first lengths[block] entries are the block's.
 * Scratch comes from alloc.
 */
ANNTILE_API int anntile_gpu_tiles_decode(anntile_gpu_tiles *tiles, int64_t n, const int64_t *block_ids, uint8_t *idx,
                                         uint8_t *data, void *stream, anntile_alloc_fn alloc, void *context);

ANNTILE_API void anntile_gpu_tiles_free(anntile_gpu_tiles *tiles);

/*
 * A GPU producer (libanntile_gpu.so): a native thread that decodes each batch's blocks from loaded GPU tiles and
 * scatters them into dense float32 batches in a ring of device buffers the caller owns, on its own CUDA stream.
 */
typedef struct anntile_gpu_producer anntile_gpu_producer;

typedef struct {
  anntile_gpu_tiles *tiles;    /* loaded; kept alive by the producer, but its memory (from alloc) and nnz must be too */
  const uint8_t *nnz;          /* the tiles' per-gene counts, as anntile_gpu_tiles_load filled them */
  int64_t blocks_per_batch;    /* k: each batch is k x cell_block rows of the tiles' n_genes genes, then covariates */
  int64_t n_batches;
  const int64_t *block_ids;    /* int64 (n_batches, k), host; copied at start */
  const float *covariates;     /* device float32 (read blocks x cell_block, n_covariates): each read block's cells'
                                  rows, in block id order; or NULL. Read until the producer is freed. */
  int64_t n_covariates;
  int64_t decode_batches;      /* batches whose blocks are decoded per nvCOMP call */
  int64_t n_slots;             /* at least 2: the batch the consumer holds and one being made */
  float *const *slots;         /* n_slots device buffers of k x cell_block x (n_genes + n_covariates) float32, on the
                                  tiles' device; written until the producer is freed */
} anntile_gpu_producer_desc;

/*
 * Start a producer's thread; the calling thread's current CUDA device must be the tiles'. Its scratch comes from alloc
 * (keep = 1) and must live until the producer is freed. Work queued on the device before the start is waited for.
 */
ANNTILE_API int anntile_gpu_producer_start(const anntile_gpu_producer_desc *desc, anntile_gpu_producer **out,
                                           anntile_alloc_fn alloc, void *context);

/*
 * As anntile_cpu_producer_next with a device ring: release the held slot once the work queued on stream so far is
 * done, wait for the next batch, set *slot to its slot (-1 once every batch was returned), and make stream wait on
 * the device until the batch is made. The calling thread's current CUDA device must be the tiles'.
 */
ANNTILE_API int anntile_gpu_producer_next(anntile_gpu_producer *producer, void *stream, int64_t *slot);

/* Counters since the start (batches, consumer waits, and their seconds; the read counters stay 0) */
ANNTILE_API int anntile_gpu_producer_stats(anntile_gpu_producer *producer, anntile_producer_stats *out);

/* Stop the thread, join it, wait for the producer's stream, and free the producer; batches not taken are dropped */
ANNTILE_API void anntile_gpu_producer_free(anntile_gpu_producer *producer);

#ifdef __cplusplus
}
#endif

#endif /* ANNTILE_NATIVE_H */
