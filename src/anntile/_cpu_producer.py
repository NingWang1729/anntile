"""
Make batches of whole cell blocks with the native CPU producer: threads that read and decompress each batch's chunks
from the stores' files or held chunks, and write dense float32 rows into a ring of buffers owned here.

A batch is valid until the next is taken: its slot is then given back to the threads. One thread uses a producer:
iterating and closing it must not happen at the same time on different threads. A ring serves one producer at a time.
With a device ring, every batch is taken on the same CUDA stream (torch's current stream at the first batch), and a
batch is used only on that stream and only until the next is taken; a later producer on the same ring waits for the
work queued before it starts, but not for work queued after.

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

import contextlib
import ctypes
import weakref

import numpy as np

from anntile import _native

class HostRing:
    """The ring a producer writes: n_slots float32 host buffers of (rows, width), reusable by later producers."""

    device = -1  # Batches stay on the host

    def __init__(self, n_slots, rows, width):
        self.slots = [np.empty((rows, width), dtype=np.float32) for _ in range(n_slots)]
        self.producer = None  # The finalizer of the producer writing the ring, once one started

    def buffers(self):
        """Return every buffer the producer's threads write, to keep alive until they are joined."""
        return tuple(self.slots)

    def check(self, min_slots, shape):
        """Raise ValueError unless the ring has at least min_slots C-contiguous float32 slots of this shape."""
        if len(self.slots) < min_slots or any(slot.shape != shape or slot.dtype != np.float32
                                              or not slot.flags.c_contiguous for slot in self.slots):
            raise ValueError(f"the ring must hold at least threads + 2 ({min_slots}) C-contiguous float32 slots of "
                             f"shape {shape}")

    def host_pointers(self):
        """Return the host slots' addresses, as the C array the library takes."""
        return addresses([slot.ctypes.data for slot in self.slots])

    def device_pointers(self):
        """Return the device slots' addresses: a host ring has none (NULL)."""
        return None

    def consumer_stream(self):
        """Return the consumer's CUDA stream for next(): a host ring has none."""
        return None

    def device_context(self):
        """Return the context the library is called in: nothing to set for a host ring."""
        return contextlib.nullcontext()

class DeviceRing:
    """
    A ring of batches on a CUDA device: n_slots device buffers of float32 (rows, width), allocated by torch once and
    reusable by later producers, and, when staged, n_slots page-locked host buffers the CPU producer copies from.
    """

    def __init__(self, n_slots, rows, width, device, *, staged=True):
        """
        :param staged: whether the ring has host buffers: the CPU producer's batches are made on the host; GPU sources
            make theirs on the device, and need no native library to allocate the ring.
        :raises RuntimeError: if staged and the native library was built without CUDA (before allocating anything).
        """
        if staged and not _native.cpu_library().anntile_has_cuda():
            raise RuntimeError("this anntile library was built without CUDA, so batches cannot be copied to a GPU: "
                               "build anntile with a CUDA toolkit (ANNTILE_CUDA=ON), or keep batches on the host")
        import torch  # Only device rings need torch

        device = torch.device(device)
        if device.type != 'cuda':
            raise ValueError(f"a device ring needs a CUDA device, got {device}")
        self.device = device.index if device.index is not None else torch.cuda.current_device()
        self.torch_device = torch.device('cuda', self.device)
        # Page-locked memory is allocated in the current device's context: the ring's, so no other device gets one
        with torch.cuda.device(self.device):
            self.host = [torch.empty((rows, width), dtype=torch.float32, pin_memory=True)
                         for _ in range(n_slots if staged else 0)]
        self.producer = None  # The finalizer of the producer writing the ring, once one started
        self.slots = [torch.empty((rows, width), dtype=torch.float32, device=self.torch_device)
                      for _ in range(n_slots)]

    def buffers(self):
        """Return every buffer the producer's threads write, to keep alive until they are joined."""
        return tuple(self.host) + tuple(self.slots)

    def check(self, min_slots, shape, *, staged=True):
        """
        Raise ValueError unless the ring has at least min_slots contiguous float32 slots of this shape on its device,
        and, if staged, as many pinned on the host.
        """
        import torch

        tensors = self.host + self.slots
        if (len(self.slots) < min_slots or (staged and len(self.host) != len(self.slots))
                or any(tuple(t.shape) != shape or t.dtype != torch.float32 or not t.is_contiguous() for t in tensors)
                or any(not t.is_pinned() for t in self.host) or any(t.device != self.torch_device for t in self.slots)):
            where = f"pinned on the host and on {self.torch_device}" if staged else f"on {self.torch_device}"
            raise ValueError(f"the ring must hold at least {min_slots} contiguous float32 slots of shape {shape}, "
                             f"{where}")

    def host_pointers(self):
        """Return the page-locked host slots' addresses, as the C array the library takes."""
        return addresses([t.data_ptr() for t in self.host])

    def device_pointers(self):
        """Return the device slots' addresses, as the C array the library takes."""
        return addresses([t.data_ptr() for t in self.slots])

    def consumer_stream(self):
        """Return torch's current stream on the ring's device, which consumes the batches."""
        import torch

        return torch.cuda.current_stream(self.torch_device)

    def device_context(self):
        """Return the context the library is called in: the ring's device current (torch sets it only if needed)."""
        import torch

        return torch.cuda.device(self.device)

def addresses(pointers):
    """Return buffer addresses as the C array of pointers the library takes."""
    return (ctypes.c_void_p * len(pointers))(*pointers)

class CpuProducer:
    """
    Iterate over the batches of these block ids, made by the native CPU producer into a ring.

    Block ids number the read cell blocks of the stores one store after the other: store s's block b is the read
    blocks of the stores before it plus b. Each batch is (blocks per batch x cells per block) rows of the first n_genes
    stored genes, then the covariate columns.
    """

    def __init__(self, stores, n_genes, block_ids, ring, *, covariates=None, threads):
        """
        :param stores: NativeStore objects read as one, with the same cells per block.
        :param block_ids: int64 (batches, blocks per batch).
        :param ring: a HostRing or DeviceRing of at least threads + 2 slots of (blocks per batch x cells per block,
            n_genes + covariate columns). With a DeviceRing, batches are device tensors, made ready on torch's current
            stream at each next().
        :param covariates: float32 (read blocks x cells per block, columns): the rows of every read block's cells, in
            block id order; or None.
        :raises ValueError: for settings the producer cannot honor.
        """
        if not np.issubdtype(np.asarray(block_ids).dtype, np.integer):
            raise ValueError(f"block_ids must be integers, got {np.asarray(block_ids).dtype}")
        block_ids = np.ascontiguousarray(block_ids, dtype=np.int64)
        covariates = None if covariates is None else np.ascontiguousarray(covariates, dtype=np.float32)
        check_settings(stores, n_genes, block_ids, ring, covariates, threads)
        self.lib = _native.cpu_library()

        desc = _native.CpuProducerDesc()
        handles = (ctypes.c_void_p * len(stores))(*(s._live_handle() for s in stores))
        desc.n_stores, desc.stores = len(stores), handles
        desc.n_genes = n_genes
        desc.blocks_per_batch, desc.n_batches = block_ids.shape[1], block_ids.shape[0]
        desc.block_ids = block_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
        if covariates is not None:
            desc.covariates = covariates.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            desc.n_covariates = covariates.shape[1]
        desc.threads = threads
        desc.n_slots, desc.host_slots = len(ring.slots), ring.host_pointers()
        desc.device, desc.device_slots = ring.device, ring.device_pointers()
        handle = ctypes.c_void_p()
        with ring.device_context():
            _native.call(self.lib, 'anntile_cpu_producer_start', ctypes.byref(desc), ctypes.byref(handle))
        self.handle = handle

        # The threads write the ring's buffers and read the covariates until the producer is freed: the finalizer
        # holds them until then (block ids and the store handles' stores are copied or shared by the library). The
        # consumer gets the slots as passed to the library (host arrays, or device tensors), and the ring records its
        # producer until that is freed.
        self.ring, self._slots = ring, tuple(ring.slots)
        # A native producer may outlive closed store handles. Retain borrowed frames until its threads stop.
        owners = tuple(store._owners for store in stores)
        self._finalizer = weakref.finalize(self, free_producer, self.lib, handle, ring.buffers(), covariates, owners)
        ring.producer = self._finalizer

    def __iter__(self):
        return self

    def __next__(self):
        slot = ctypes.c_int64()
        stream = self.ring.consumer_stream()
        with self.ring.device_context():
            _native.call(self.lib, 'anntile_cpu_producer_next', self._live_handle(),
                         None if stream is None else stream.cuda_stream, ctypes.byref(slot))
        if slot.value < 0:
            raise StopIteration
        batch = self._slots[slot.value]
        if stream is not None:
            batch.record_stream(stream)  # torch's allocator must not reuse it before the consumer's stream is done
        return batch

    def _live_handle(self):
        """Return the library's handle, raising ValueError once the producer is closed."""
        if not self._finalizer.alive:
            raise ValueError("the producer is closed")
        return self.handle

    def close(self):
        """Stop the threads and free the producer; batches not taken are dropped. Idempotent."""
        self._finalizer()

    def stats(self):
        """Return the batches made, the consumer's waits, the bytes read and reads made, and the threads' CPU time."""
        out = _native.ProducerStats()
        _native.call(self.lib, 'anntile_cpu_producer_stats', self._live_handle(), ctypes.byref(out))
        return {name: getattr(out, name) for name, _ in out._fields_}

def free_producer(lib, handle, *buffers):
    """Free a native producer (stopping and joining its threads); then its buffers may be released."""
    lib.anntile_cpu_producer_free(handle)

def check_settings(stores, n_genes, block_ids, ring, covariates, threads):
    """Raise ValueError unless the producer can make these batches."""
    if not stores:
        raise ValueError("a producer needs at least one store")
    cell_block = stores[0].cell_block
    if any(s.cell_block != cell_block for s in stores):
        raise ValueError("the stores must have the same cells per block")
    read_genes = min(min(s.gene_blocks_read * s.gene_block, s.n_genes) for s in stores)
    if not 1 <= n_genes <= read_genes:
        raise ValueError(f"n_genes must be 1 to {read_genes}, the genes of the gene blocks every store reads")
    if threads < 1:
        raise ValueError(f"threads must be at least 1, got {threads}")
    n_blocks = sum(s.blocks_read for s in stores)
    if block_ids.ndim != 2 or block_ids.shape[1] < 1:
        raise ValueError("block_ids must be (batches, blocks per batch), at least 1 block per batch")
    if block_ids.size and (block_ids.min() < 0 or block_ids.max() >= n_blocks):
        raise ValueError(f"block ids must be 0 to {n_blocks - 1}, the stores' read blocks")
    n_covariates = 0
    if covariates is not None:
        if covariates.ndim != 2 or len(covariates) != n_blocks * cell_block:
            raise ValueError(f"covariates must have a row per cell of the read blocks ({n_blocks * cell_block}), got "
                             f"shape {covariates.shape}")
        n_covariates = covariates.shape[1]
    ring.check(threads + 2, (block_ids.shape[1] * cell_block, n_genes + n_covariates))
    if ring.producer is not None and ring.producer.alive:
        raise ValueError("the ring is in use by another producer: close that one first")
