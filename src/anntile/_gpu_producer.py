"""
NativeGpuSource holds GPU tiles as nvCOMP Bitcomp chunks. Importing this module
loads neither the GPU library nor nvCOMP.

All GPU sources estimate_bytes() before load() and report device_bytes() afterwards.
Each start_epoch(block_ids, ring) takes a matrix of whole block IDs, one row per batch.
Blocks are numbered across stores in input order. Each float32 slot holds the selected
counts followed by covariates in the same physical row order. A slot is ready on the
consumer's current CUDA stream and remains valid until the next batch is taken.
Close the epoch before reusing its ring. Close the source to release its tiles.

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

import ctypes
import weakref

import numpy as np

from anntile import _native

BITCOMP_RATIO = 2.2  # Bitcomp's typical compression of the held entries, to estimate held bytes before loading
DECODE_BATCHES = 16  # Batches whose blocks the native producer decodes per nvCOMP call
LOAD_THREADS = 8  # Host threads reading and decompressing the store chunks when the native tiles load

class NativeGpuSource:
    """GPU mode on the native GPU library: GPU tiles, and a native producer thread per epoch."""

    def __init__(self, stores, n_genes, device, *, covariates=None, columns=None):
        """
        :raises NativeLibraryMissing: if the GPU library or nvCOMP cannot be loaded, naming the fix.
        :raises ValueError: for settings the tiles cannot honor (such as a block over nvCOMP's 16 MiB chunk limit).
        """
        from anntile._gpu_tiles import GpuTiles, cuda_device
        from anntile._store_index import NativeStore

        self.device = cuda_device(device)
        lib = _native.gpu_library()
        check_covariates(covariates, stores, self.device)
        self.covariates = covariates
        self.n_genes = n_genes
        native_stores = []
        try:
            for i, m in enumerate(stores):
                cols = None if columns is None else columns[i]
                native_stores.append(NativeStore.for_training(m, n_genes, cols, threads=1, lib=lib))
            self.tiles = GpuTiles(native_stores, n_genes, self.device, threads=LOAD_THREADS)
        finally:
            for store in native_stores:
                store.close()  # The tiles keep what they read

    def estimate_bytes(self):
        entries = int(self.tiles.lengths.sum())
        return int(entries * 3 / BITCOMP_RATIO) + self.tiles.n_blocks * self.n_genes

    def load(self):
        self.tiles.load()

    def device_bytes(self):
        if self.tiles.nnz is None:
            raise ValueError("the source must be loaded first")
        return self.tiles.held_bytes() + self.tiles.nnz.numel()

    def start_epoch(self, block_ids, ring):
        return GpuProducer(self.tiles, block_ids, ring, covariates=self.covariates)

    def close(self):
        self.tiles.close()

class GpuProducer:
    """
    Iterate over the batches of these block ids, made by the native GPU producer from loaded GPU tiles into a device
    ring. Every batch is taken on the same CUDA stream (torch's current stream at the first batch) and used only on
    that stream until the next is taken; a later producer on the same ring waits for the work queued before it starts.
    """

    def __init__(self, tiles, block_ids, ring, *, covariates=None, decode_batches=DECODE_BATCHES):
        """
        :param tiles: loaded GpuTiles.
        :param block_ids: int64 (batches, blocks per batch).
        :param ring: a DeviceRing of at least 2 slots of (blocks per batch x cells per block, n_genes + covariate
            columns) on the tiles' device.
        :param covariates: float32 (read blocks x cells per block, columns) on the tiles' device, or None.
        :raises ValueError: for settings the producer cannot honor.
        """
        import torch

        if not np.issubdtype(np.asarray(block_ids).dtype, np.integer):
            raise ValueError(f"block_ids must be integers, got {np.asarray(block_ids).dtype}")
        block_ids = np.ascontiguousarray(block_ids, dtype=np.int64)
        check_settings(tiles, block_ids, ring, covariates, decode_batches)
        self.lib = tiles.lib

        desc = _native.GpuProducerDesc()
        desc.tiles, desc.nnz = tiles._live_handle(), tiles.nnz.data_ptr()
        desc.blocks_per_batch, desc.n_batches = block_ids.shape[1], block_ids.shape[0]
        desc.block_ids = block_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
        if covariates is not None:
            desc.covariates, desc.n_covariates = covariates.data_ptr(), covariates.shape[1]
        desc.decode_batches = decode_batches
        desc.n_slots, desc.slots = len(ring.slots), ring.device_pointers()

        from anntile._gpu_tiles import Allocator

        kept = []
        allocator = Allocator(tiles.device, kept)
        handle = ctypes.c_void_p()
        with torch.cuda.device(tiles.device):
            allocator.call(self.lib, 'anntile_gpu_producer_start', ctypes.byref(desc), ctypes.byref(handle))
        self.handle = handle

        # The thread reads the tiles' chunks and nnz, the covariates, and its scratch, and writes the ring, until the
        # producer is freed: the finalizer holds them until then (the native tiles are shared by the library)
        self.ring, self._slots, self.device = ring, tuple(ring.slots), tiles.device
        held = (tuple(tiles._held), tiles.nnz, covariates, tuple(kept), ring.buffers())
        self._finalizer = weakref.finalize(self, free_producer, self.lib, handle, held)
        ring.producer = self._finalizer

    def __iter__(self):
        return self

    def __next__(self):
        import torch

        slot = ctypes.c_int64()
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            _native.call(self.lib, 'anntile_gpu_producer_next', self._live_handle(), stream.cuda_stream,
                         ctypes.byref(slot))
        if slot.value < 0:
            raise StopIteration
        batch = self._slots[slot.value]
        batch.record_stream(stream)  # torch's allocator must not reuse it before the consumer's stream is done
        return batch

    def _live_handle(self):
        """Return the library's handle, raising ValueError once the producer is closed."""
        if not self._finalizer.alive:
            raise ValueError("the producer is closed")
        return self.handle

    def close(self):
        """Stop the thread and free the producer; batches not taken are dropped. Idempotent."""
        self._finalizer()

    def stats(self):
        """Return the batches made and the consumer's waits."""
        out = _native.ProducerStats()
        _native.call(self.lib, 'anntile_gpu_producer_stats', self._live_handle(), ctypes.byref(out))
        return dict(batches=out.batches, consumer_waits=out.consumer_waits, consumer_wait_s=out.consumer_wait_s)

def free_producer(lib, handle, held):
    """Free a native GPU producer (joining its thread and waiting for its stream); then what it used may be released."""
    lib.anntile_gpu_producer_free(handle)

def check_settings(tiles, block_ids, ring, covariates, decode_batches):
    """Raise ValueError unless the producer can make these batches."""
    tiles._live_handle()  # Raises once the tiles are closed
    if tiles.nnz is None:
        raise ValueError("the GPU tiles must be loaded first")
    if block_ids.ndim != 2 or block_ids.shape[1] < 1:
        raise ValueError("block_ids must be (batches, blocks per batch), at least 1 block per batch")
    if block_ids.size and (block_ids.min() < 0 or block_ids.max() >= tiles.n_blocks):
        raise ValueError(f"block ids must be 0 to {tiles.n_blocks - 1}, the tiles' blocks")
    if decode_batches < 1:
        raise ValueError(f"decode_batches must be at least 1, got {decode_batches}")
    cell_block = tiles.cell_block
    n_covariates = 0
    if covariates is not None:
        check_device_covariates(covariates, tiles.n_blocks * cell_block, tiles.device)
        n_covariates = covariates.shape[1]
    if getattr(ring, 'torch_device', None) != tiles.device:
        raise ValueError(f"the ring must be a DeviceRing on the tiles' device, {tiles.device}")
    ring.check(2, (block_ids.shape[1] * cell_block, tiles.n_genes + n_covariates), staged=False)
    if ring.producer is not None and ring.producer.alive:
        raise ValueError("the ring is in use by another producer: close that one first")

def check_covariates(covariates, stores, device):
    """Raise ValueError unless covariates (or None) has a row per cell of the stores' whole blocks, on device."""
    if covariates is not None:
        check_device_covariates(covariates, sum(m.shape[0] // m.cell_block * m.cell_block for m in stores), device)

def check_device_covariates(covariates, n_rows, device):
    """Raise ValueError unless covariates is contiguous float32 (n_rows, at least 1 column) on device."""
    import torch

    if (not isinstance(covariates, torch.Tensor) or covariates.dtype != torch.float32 or covariates.ndim != 2
            or covariates.shape[0] != n_rows or covariates.shape[1] < 1 or not covariates.is_contiguous()
            or covariates.device != device):
        raise ValueError(f"covariates must be contiguous float32 of a row per cell of the read blocks ({n_rows}) and "
                         f"at least 1 column, on {device}")
