"""
TritonGpuSource replays one CUDA graph per batch on its own stream. The graph
decodes the counts, scatters them into the output, and copies the covariates.
Importing this module loads neither Triton nor the native libraries.

anntile: tiled storage of AnnData counts
Copyright (C) 2026 Ning Wang

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU Lesser General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU Lesser General Public License for more details.

You should have received a copy of the GNU Lesser General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

import platform
import re
import subprocess
import weakref

import numpy as np

from anntile._gpu_producer import check_covariates

HELD_BITS_PER_ENTRY = 12  # Typical held size of an entry (gap and count), for the estimate before loading
# _triton_tiles' SEGMENT (1024 entries) and MINIBLOCKS_PER_SEGMENT (64), copied: this module imports without Triton
SEGMENT_ENTRIES = 1024
SEGMENT_BYTES = 24 + 2 * 64  # Per segment: position and entries (int32), two bit offsets (int64), two rows of widths
MIN_TORCH = {'aarch64': (2, 7)}  # The first torch shipping Triton per machine (aarch64 CUDA wheels), else DEFAULT
DEFAULT_MIN_TORCH = (2, 3)
MIN_TRITON = (2, 3)  # The oldest Triton the kernel is tested with (torch 2.3's)

def check_triton_imports():
    """Raise ImportError, naming the fix, unless Triton imports and this torch and Triton can run the backend."""
    import torch

    try:
        import triton
    except ImportError as error:
        raise ImportError(f"backend='triton' needs Triton, which failed to import ({error}). It needs torch 2.3 or "
                          "later on Linux x86_64 (2.7 on aarch64), which ships Triton (with torch 2.3 on Python 3.12, "
                          "also uv pip install setuptools); or use backend='native'") from error
    check_versions(torch.__version__, triton.__version__, platform.machine())

def check_versions(torch_version, triton_version, machine):
    """Raise ImportError, naming the upgrade, unless the backend runs on this torch and Triton on this machine."""
    min_torch = MIN_TORCH.get(machine, DEFAULT_MIN_TORCH)
    if major_minor(torch_version) < min_torch:
        raise ImportError(f"backend='triton' needs torch {min_torch[0]}.{min_torch[1]} or later on {machine}, got "
                          f"{torch_version}: uv pip install --upgrade torch, or use backend='native'")
    if major_minor(triton_version) < MIN_TRITON:
        raise ImportError(f"backend='triton' needs Triton {MIN_TRITON[0]}.{MIN_TRITON[1]} or later, got "
                          f"{triton_version}: uv pip install --upgrade torch (which pins its Triton), or use "
                          "backend='native'")

def major_minor(version):
    """Return a version string's major and minor numbers ('2.3.1+cu121' gives (2, 3))."""
    return tuple(int(part) for part in re.findall(r'\d+', version)[:2])

class KernelUnavailable(RuntimeError):
    """Triton cannot build or launch this kernel on the current system."""

def check_kernel_build(device):
    """
    Raise RuntimeError, naming the fix, if Triton cannot build or run the kernel here; any other error of the first
    launch (such as CUDA running out of memory) is raised unchanged.
    """
    from anntile import _triton_tiles

    # Triton builds its launcher with the host's C compiler at a kernel's first launch, then compiles the kernel
    try:
        _triton_tiles.launch_dummy(device)
    except Exception as error:
        if is_build_failure(error):
            raise KernelUnavailable(f"Triton could not build its kernel launcher ({error}): install a C compiler with "
                               "Python's headers (or point CC at one), or use backend='native'") from error
        # Triton's own errors, and failures of the commands it runs (ptxas, ldconfig), mean Triton cannot run here
        if is_triton_error(error) or isinstance(error, subprocess.SubprocessError):
            raise KernelUnavailable(f"Triton cannot compile or run its kernel here ({type(error).__name__}: {error}): use "
                               "backend='native'") from error
        raise

def is_build_failure(error):
    """Return whether an exception from Triton's first launch is a failed launcher build (no compiler, or it failed)."""
    # Triton links its launcher as a shared library; the other commands it runs (ptxas, ldconfig) are not that build
    failed_link = isinstance(error, subprocess.CalledProcessError) and '-shared' in list(map(str, error.cmd))
    return 'C compiler' in str(error) or failed_link

def is_triton_error(error):
    """Return whether an exception is Triton's own (compilation, ptxas, or out of resources), in any Triton version."""
    # Triton's error classes moved between modules over its versions, but all live in the triton package
    return type(error).__module__.split('.')[0] == 'triton'

class TritonGpuSource:
    """GPU mode on Triton: bit-packed tiles of the selected genes, and per-slot CUDA graphs that make the batches."""

    def __init__(self, stores, n_genes, device, *, covariates=None, reader='auto', columns=None):
        """
        :param reader: the reader the load reads the stores through: 'auto', 'native', or 'zstandard' (TritonTiles).
        :raises ImportError: if Triton does not import or is too old here, naming the fix.
        :raises RuntimeError: if Triton cannot build its kernel launcher here, naming the fix.
        :raises ValueError: for settings the tiles cannot hold (TritonTiles), or covariates of the wrong shape.
        :raises NativeLibraryMissing: for reader='native' without the native library, naming the fix.
        """
        check_triton_imports()
        from anntile._gpu_tiles import cuda_device
        from anntile._triton_tiles import TritonTiles

        self.device = cuda_device(device)
        check_covariates(covariates, stores, self.device)
        self.tiles = TritonTiles(stores, n_genes, self.device, reader=reader, columns=columns)
        check_kernel_build(self.device)  # After the cheap checks: its first launch compiles the kernel
        self.covariates = covariates
        self.n_genes = n_genes
        self.graphs = None  # The per-slot graphs, captured at the first epoch of a ring (SlotGraphs)
        self.epoch = None  # A weak reference to the last epoch, closed with the source

    def estimate_bytes(self):
        tiles = self.tiles
        entries = sum(held_entry_bound(m, int(cols.max()) + 1) for m, cols in zip(tiles.matrices, tiles.columns))
        segments = -(-entries // SEGMENT_ENTRIES) + tiles.n_blocks
        return entries * HELD_BITS_PER_ENTRY // 8 + segments * SEGMENT_BYTES + tiles.n_blocks * 8

    def load(self):
        import torch

        # Graphs captured on held arrays a reload replaces would read the old ones: drop them once their replays ran
        if self.graphs is not None:
            torch.cuda.synchronize(self.device)
            self.graphs = None
        self.tiles.load()

    def device_bytes(self):
        """
        Return the device bytes of the held arrays. The graphs captured at an epoch's start add their block ids,
        cells, and capture pool (about a batch's covariates), which are not counted.
        """
        if self.tiles.held is None:
            raise ValueError("the source must be loaded first")
        return self.tiles.device_bytes()

    def start_epoch(self, block_ids, ring):
        import torch

        if self.tiles.held is None:
            raise ValueError("the source must be loaded first")
        block_ids = check_block_ids(block_ids, self.tiles.n_blocks)
        check_ring(ring, self.tiles, block_ids.shape[1], self.covariates)
        # Earlier epochs' consumers may still use the ring's slots, on any stream: wait for them, as the other
        # sources do
        torch.cuda.synchronize(self.device)
        if self.graphs is None or not self.graphs.fits(ring, block_ids.shape[1]):
            self.graphs = None  # Free the old graphs' memory before capturing new ones
            self.graphs = SlotGraphs(self.tiles, ring, block_ids.shape[1], self.covariates)
        epoch = TritonEpoch(self.graphs, block_ids, ring)
        self.epoch = weakref.ref(epoch)
        return epoch

    def close(self):
        import torch

        # Queued replays read the held arrays: finish them, then drop the graphs (which keep the arrays) and close the
        # last epoch, so its next batch raises instead of keeping them
        if self.tiles.held is not None:
            torch.cuda.synchronize(self.device)
        epoch = self.epoch() if self.epoch is not None else None
        if epoch is not None:
            epoch.close()
        self.graphs = None
        self.tiles.held = None

def held_entry_bound(matrix, n_genes):
    """Return an upper bound of the held entries of a store's whole blocks, from its tile offsets alone."""
    n_blocks = matrix.shape[0] // matrix.cell_block
    covering = -(-n_genes // matrix.gene_block)
    offsets = matrix.tile_offsets[:n_blocks]
    return int((offsets[:, covering] - offsets[:, 0]).sum())

class SlotGraphs:
    """
    One CUDA graph per ring slot, each making a batch into its slot from the block ids in the slot's ids buffer, all
    replayed on one stream of their own. They are kept for one ring at a time: epochs alternating between two rings
    capture anew each time.
    """

    def __init__(self, tiles, ring, blocks_per_batch, covariates):
        import torch

        device = tiles.device
        self.stream = torch.cuda.Stream(device)
        self.slots = tuple(ring.slots)
        self.blocks_per_batch = blocks_per_batch
        with torch.cuda.device(device):
            # Every tensor a graph reads or writes must live as long as the graph, which keeps only its address: the
            # graphs keep the held arrays, covariates, and these, and the ring keeps its slots
            self.held, self.covariates = tiles.held, covariates
            self.stream.wait_stream(torch.cuda.current_stream(device))
            # The graphs replay one after another on one stream, so they can share one memory pool
            pool = torch.cuda.graph_pool_handle()
            with torch.cuda.stream(self.stream):
                # Allocated on the graphs' stream, which alone uses them. Valid ids (block 0), so the warm-up launches
                # and the captures read real blocks.
                self.ids = [torch.zeros(blocks_per_batch, dtype=torch.int64, device=device) for _ in self.slots]
                self.cells = torch.arange(tiles.cell_block, device=device)
                # Triton compiles a kernel per specialization at its first launch, which a capture cannot hold: launch
                # each graph's work once first
                for ids, slot in zip(self.ids, self.slots):
                    make_batch(tiles, ids, slot, covariates, self.cells)
                self.graphs = []
                for ids, slot in zip(self.ids, self.slots):
                    graph = torch.cuda.CUDAGraph()
                    # Thread-local, so other threads' CUDA calls (such as pin-memory threads) do not fail the capture
                    with torch.cuda.graph(graph, pool=pool, stream=self.stream, capture_error_mode='thread_local'):
                        make_batch(tiles, ids, slot, covariates, self.cells)
                    self.graphs.append(graph)
            self.ready = [torch.cuda.Event() for _ in self.slots]
            self.free = [torch.cuda.Event() for _ in self.slots]

    def fits(self, ring, blocks_per_batch):
        """Return whether these graphs write this ring's slots for batches of this many blocks."""
        return (blocks_per_batch == self.blocks_per_batch and len(ring.slots) == len(self.slots)
                and all(a is b for a, b in zip(ring.slots, self.slots)))

def make_batch(tiles, ids, slot, covariates, cells):
    """Write the batch of these block ids into slot: the counts, then each cell's covariates (if any)."""
    tiles.write_counts(ids, slot)
    if covariates is not None:
        rows = (ids[:, None] * tiles.cell_block + cells).reshape(-1)
        slot[:, tiles.n_genes:] = covariates[rows]

class TritonEpoch:
    """
    Iterate over the batches of these block ids, each made in ring slot i mod R by a graph replay on the graphs'
    stream, up to R - 1 batches ahead of the consumer. Every batch is taken on the same CUDA stream (torch's current
    stream at the first batch) and used only on that stream until the next is taken. Every wait between the two
    streams is an event wait on the device; the host never waits for a batch.
    """

    def __init__(self, graphs, block_ids, ring):
        import torch

        self.graphs, self.n_batches, self.next_batch = graphs, len(block_ids), 0
        self.device, self.consumer = graphs.stream.device, None
        with torch.cuda.device(self.device), torch.cuda.stream(graphs.stream):
            # Allocated and copied on the graphs' stream, so the allocator cannot reuse it while its copies queue
            self.block_ids = torch.from_numpy(block_ids).pin_memory().to(self.device, non_blocking=True)
        for i in range(min(len(graphs.slots) - 1, self.n_batches)):
            self.enqueue(i)
        # The ring records its producer while the epoch is open, as with the other sources
        self._finalizer = weakref.finalize(self, int)
        ring.producer = self._finalizer

    def enqueue(self, i):
        """Queue batch i on the graphs' stream into slot i mod R, after the consumer frees that slot."""
        import torch

        graphs = self.graphs
        s = i % len(graphs.slots)
        stream = graphs.stream
        with torch.cuda.device(self.device):
            # Batch i - R, the slot's last, was released at batch i - R + 1 (in this epoch: before that, the epoch's
            # start synchronized the device)
            if i >= len(graphs.slots):
                stream.wait_event(graphs.free[s])
            with torch.cuda.stream(stream):
                # Replay uses the addresses captured for this slot. Copy the
                # next IDs into that same allocation so a new permutation
                # changes what the graph reads without another capture.
                graphs.ids[s].copy_(self.block_ids[i])
                graphs.graphs[s].replay()
                graphs.ready[s].record(stream)

    def __iter__(self):
        return self

    def __next__(self):
        import torch

        if not self._finalizer.alive:
            raise ValueError("the producer is closed")
        if self.next_batch >= self.n_batches:
            raise StopIteration
        graphs, i = self.graphs, self.next_batch
        n_slots = len(graphs.slots)
        consumer = self.consumer_stream()
        with torch.cuda.device(self.device):
            # The consumer is done with batch i - 1 once it asks for batch i: free its slot for batch i + R - 1
            if i > 0:
                graphs.free[(i - 1) % n_slots].record(consumer)
            if i + n_slots - 1 < self.n_batches:
                self.enqueue(i + n_slots - 1)
            consumer.wait_event(graphs.ready[i % n_slots])
        self.next_batch += 1
        slot = graphs.slots[i % n_slots]
        slot.record_stream(consumer)  # torch's allocator must not reuse it before the consumer's stream is done
        return slot

    def consumer_stream(self):
        """Return the epoch's stream, fixed at the first batch; raise ValueError if the current stream is another."""
        import torch

        stream = torch.cuda.current_stream(self.device)
        if self.consumer is None:
            self.consumer = stream
        elif stream != self.consumer:
            raise ValueError("batches must be taken on one CUDA stream (torch's current stream at the first batch)")
        return stream

    def close(self):
        """Stop queueing batches and free the ring for the next epoch; those queued finish. Idempotent."""
        self._finalizer()
        self.block_ids = None  # Freed once its queued copies ran: it was allocated on the graphs' stream
        self.graphs = None  # So a closed epoch keeps no held arrays alive

    def stats(self):
        """Return the batches taken (the native producers' other counters do not apply)."""
        return {'batches': self.next_batch}

def check_block_ids(block_ids, n_blocks):
    """Return block_ids as contiguous int64 (batches, blocks per batch), raising ValueError unless valid."""
    if not np.issubdtype(np.asarray(block_ids).dtype, np.integer):
        raise ValueError(f"block_ids must be integers, got {np.asarray(block_ids).dtype}")
    block_ids = np.ascontiguousarray(block_ids, dtype=np.int64)
    if block_ids.ndim != 2 or block_ids.shape[1] < 1:
        raise ValueError("block_ids must be (batches, blocks per batch), at least 1 block per batch")
    if block_ids.size and (block_ids.min() < 0 or block_ids.max() >= n_blocks):
        raise ValueError(f"block ids must be 0 to {n_blocks - 1}, the tiles' blocks")
    return block_ids

def check_ring(ring, tiles, blocks_per_batch, covariates):
    """Raise ValueError unless the ring holds at least 2 device slots of the batch shape on the tiles' device."""
    if getattr(ring, 'torch_device', None) != tiles.device:
        raise ValueError(f"the ring must be a DeviceRing on the tiles' device, {tiles.device}")
    width = tiles.n_genes + (0 if covariates is None else covariates.shape[1])
    ring.check(2, (blocks_per_batch * tiles.cell_block, width), staged=False)
    if ring.producer is not None and ring.producer.alive:
        raise ValueError("the ring is in use by another producer: close that one first")
