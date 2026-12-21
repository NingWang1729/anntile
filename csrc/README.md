# How AnnTile reads a native batch

Start with a row of block IDs. Python chooses which complete cell blocks belong in a read
and supplies reusable output buffers. The native producer fills one buffer with dense
float32 rows and returns its slot number. Python can then expose the tensor without copying it.
Python also handles partial blocks and restores observation order when needed.

## Where to start reading

| Question | Python caller | Native entry point | Implementation |
|---|---|---|---|
| Which bytes hold a block? | [_store_index.py](../src/anntile/_store_index.py) | [c_api_store.cpp](c_api_store.cpp) | [store_index.cpp](store_index.cpp) |
| How do files or host RAM feed a batch? | [_cpu_producer.py](../src/anntile/_cpu_producer.py) | [c_api_cpu.cpp](c_api_cpu.cpp) | [cpu_producer.cpp](cpu_producer.cpp) |
| What stays on the GPU across epochs? | [_gpu_tiles.py](../src/anntile/_gpu_tiles.py) | [c_api_gpu.cpp](c_api_gpu.cpp) | [gpu_tiles.cpp](gpu_tiles.cpp) |
| When is a CUDA batch ready? | [_gpu_producer.py](../src/anntile/_gpu_producer.py) | [c_api_gpu.cpp](c_api_gpu.cpp) | [gpu_producer.cpp](gpu_producer.cpp) and [gpu_kernels.cu](gpu_kernels.cu) |

[anntile_native.h](anntile_native.h) defines the C interface. Python calls it through
[ctypes](../src/anntile/_native.py). The two libraries each include the store implementation.
Open, use, and free a handle through the same library. The CPU library can also deliver
batches to CUDA when built with CUDA support. The GPU library uses nvCOMP to decode on the device.

The C entry points translate descriptors into C++ objects behind opaque handles.
[guarded](c_api.h) converts exceptions to status codes. On failure, read
`anntile_last_error()` on the calling thread in the same library before another guarded call.
Worker failures surface through the consumer's call to `next`.

## From a block ID to a count

Suppose two stores contribute three and five whole blocks. Their first IDs are 0 and 3.
A request for blocks 1 and 4 reads local block 1 from each store. With 32 cells per block,
the second block fills output rows 32 through 63. Its local cell 7 lands in row 39.
The matching covariate row comes from global row 4 × 32 + 7.

The [store format](../docs/format.md) uses three different units.

- Tile offsets count **entries** in the parallel cell-index and count streams.
- A stream chunk contains a fixed number of entries. Several tiles can share a chunk.
- A shard index gives **byte offsets and compressed sizes** for its chunks.

Within a tile, the per-gene nonzero counts delimit consecutive runs of entries.
A gene panel can skip genes or change their order. For a panel requesting stored genes
7 and 2, gene 7 maps to output column 0 and gene 2 to column 1. On the CPU, scatter
uses this map while reading. On the GPU, loading packs the runs in panel order once.

## CPU and backed reads

1. `StoreIndex` indexes the shards. Backed reads use file offsets. CPU storage can
   borrow resident compressed frames or plan and load a cache with `plan_hold` and `hold`.
2. Each worker claims a batch. `CpuProducer::plan_batch` assigns each needed chunk
   a destination in worker-local scratch space. This keeps placement independent of I/O order.
3. `make_batch` decompresses cached frames directly. `read_requests` combines adjacent
   file reads and decompresses each frame into its planned destination.
4. `scatter` starts from zeros and writes only stored counts. `append_covariates`
   adds the matching columns. For CUDA output, the worker queues a copy from pinned host memory.
5. Workers can finish out of order. `next` waits for the scheduled batch number in its slot.

## Native GPU reads

**Once per load**, `GpuTiles` sizes the selected blocks from their metadata.
It reads Zstandard chunks on the host in bounded groups and builds one row per block
for each stream. nvCOMP compresses these rows with Bitcomp on the device.
The compressed rows and per-gene counts can serve successive schedules.
This is a separate representation from the Zstandard frames used for arbitrary indexing.

**During an epoch**, `GpuProducer::make_group` decodes several batches together.
[ChunkTable](chunk_table.h) supplies the arrays of pointers, lengths, and results for
the batched nvCOMP calls. After checking the decoded group, `make_batch` scatters
one batch at a time into a free slot. The CUDA kernel sums preceding gene counts
to find each gene's entries without storing an offset for every gene in every block.

## Who may reuse a buffer?

Batch i uses slot `i % n_slots`. With three slots, batch 3 must wait for the consumer
to release batch 0. Calling `next` releases the previous batch. Clone any result that
must survive another call.

For device output, the producer records a ready event after writing. The stream taking
the batch waits for that event. On the next call, that same stream records a free event
after its queued work. The producer waits for that event before overwriting the slot.
If another stream reads the batch, make it wait for the taking stream before reading,
then synchronize the other stream before advancing or closing.

The caller owns the ring and any borrowed payloads, covariates, and allocator buffers.
A shared C++ handle keeps the referenced object alive, but the caller must also keep
its external buffers alive. Stop and join the producer before releasing them.
See the descriptor comments in [anntile_native.h](anntile_native.h) for exact lifetimes.

## Checking a local build

[CMake](../CMakeLists.txt) hashes the native headers, C++ and CUDA sources, and linker
map at configure time. [The test setup](../tests/conftest.py) checks that hash against
the installed libraries. Reconfigure, rebuild, and reinstall after editing those files,
even for comment changes. See [the test runner](../tests/run_tests.sh) for installation
and test commands.
