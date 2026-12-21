"""
Hold every read block's entries of a gene prefix on a CUDA device, compressed with nvCOMP's Bitcomp, and decompress
blocks back to their entries.

Per block, the held entries are its local cell indices (uint8) and counts (uint16) from its first tile to the end of
gene n_genes - 1, in the store's order (gene blocks in turn, cells by gene within each tile); nnz holds its per-gene
entry counts. Decoding gives each block's rows zero-padded to a fixed width, the first lengths[block] entries its own.
The native library allocates every device and page-locked buffer through torch, so torch's allocator sees all memory.
One thread uses the tiles at a time: closing them while another thread decodes is not safe.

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

class GpuTiles:
    """
    The read blocks of stores opened in the GPU library (NativeStore(..., lib=_native.gpu_library())), numbered one
    store after the other as for the CPU producer, held on a CUDA device once loaded. Loading is done once: after a
    failed load, the tiles can only be closed.
    """

    def __init__(self, stores, n_genes, device, *, threads):
        """
        Size the tiles from the stores' indexes; nothing is read or allocated on the device until load().

        :param stores: NativeStore objects opened in the GPU library, with the same cells per block.
        :param n_genes: the first n_genes stored genes are held.
        :param device: a CUDA torch device (or anything torch.device takes).
        :param threads: host threads reading and decompressing the store chunks at load.
        :raises ValueError: for settings the tiles cannot honor, such as a block too long for one Bitcomp chunk.
        """
        self.lib = _native.gpu_library()
        check_settings(stores, n_genes, threads, self.lib)
        self.device = cuda_device(device)
        self.n_genes, self.cell_block = n_genes, stores[0].cell_block

        desc = _native.GpuTilesDesc()
        handles = (ctypes.c_void_p * len(stores))(*(s._live_handle() for s in stores))
        desc.n_stores, desc.stores, desc.n_genes = len(stores), handles, n_genes
        desc.device, desc.threads = self.device.index, threads
        sizes = _native.GpuTilesSizes()
        handle = ctypes.c_void_p()
        _native.call(self.lib, 'anntile_gpu_tiles_open', ctypes.byref(desc), ctypes.byref(handle), ctypes.byref(sizes))
        # The library frees its tiles first, then the held chunks (torch tensors) may go
        self.handle, self._held = handle, []
        self._finalizer = weakref.finalize(self, free_tiles, self.lib, handle, self._held)

        self.n_blocks, self.chunk_bytes = sizes.n_blocks, tuple(sizes.chunk_bytes)
        self.lengths = np.empty(self.n_blocks, dtype=np.int64)
        _native.call(self.lib, 'anntile_gpu_tiles_lengths', handle, self.lengths.ctypes.data)
        self.nnz = None  # uint8 (n_blocks, n_genes) on the device, once loaded

    def load(self):
        """
        Read, compress, and hold every block's entries, and their per-gene counts as nnz. Runs after the work queued on
        torch's current stream and waits for it to end.
        """
        import torch

        nnz = torch.empty((self.n_blocks, self.n_genes), dtype=torch.uint8, device=self.device)
        allocator = Allocator(self.device, self._held)
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            try:
                allocator.call(self.lib, 'anntile_gpu_tiles_load', self._live_handle(), nnz.data_ptr(),
                               stream.cuda_stream)
            except Exception:
                self._held.clear()  # The half-made chunks are never used
                raise
        self.nnz = nnz

    def held_bytes(self):
        """Return the device bytes of the held chunks."""
        out = ctypes.c_int64()
        _native.call(self.lib, 'anntile_gpu_tiles_held_bytes', self._live_handle(), ctypes.byref(out))
        return out.value

    def decode(self, block_ids, idx=None, data=None):
        """
        Decompress these blocks' entries on torch's current stream, after the work queued on it, and wait for it.

        :param block_ids: 1-D integer block ids, at least one.
        :param idx: uint8 device rows (blocks, chunk_bytes[0]) to fill, ready on the current stream; or None for new
            ones.
        :param data: uint8 device rows (blocks, chunk_bytes[1]) to fill with uint16 counts, ready on the current
            stream; or None for new ones.
        :return: idx and data; block i's entries are idx[i, :n] and data[i].view(uint16)[:n], n = lengths[block_ids[i]].
        """
        import torch

        block_ids = np.asarray(block_ids)
        if block_ids.ndim != 1 or len(block_ids) < 1 or not np.issubdtype(block_ids.dtype, np.integer):
            raise ValueError(f"block_ids must be 1-D integers, at least one, got {block_ids.dtype} of shape "
                             f"{block_ids.shape}")
        block_ids = np.ascontiguousarray(block_ids, dtype=np.int64)
        n = len(block_ids)
        if idx is None:
            idx = torch.empty((n, self.chunk_bytes[0]), dtype=torch.uint8, device=self.device)
        if data is None:
            data = torch.empty((n, self.chunk_bytes[1]), dtype=torch.uint8, device=self.device)
        check_rows(idx, (n, self.chunk_bytes[0]), self.device)
        check_rows(data, (n, self.chunk_bytes[1]), self.device)
        allocator = Allocator(self.device, held=None)  # Decoding asks for scratch only
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            allocator.call(self.lib, 'anntile_gpu_tiles_decode', self._live_handle(), n, block_ids.ctypes.data,
                           idx.data_ptr(), data.data_ptr(), stream.cuda_stream)
        return idx, data

    def _live_handle(self):
        """Return the library's handle, raising ValueError once the tiles are closed."""
        if not self._finalizer.alive:
            raise ValueError("the GPU tiles are closed")
        return self.handle

    def close(self):
        """Free the tiles and their device memory. Idempotent."""
        self._finalizer()
        self.nnz = None

class Allocator:
    """
    The library's allocator (anntile_alloc_fn) for one call: torch tensors, the kept ones appended to held (the
    tiles' chunks) and the scratch ones released when the call returns.
    """

    def __init__(self, device, held):
        import torch

        # The callback refers to these lists, not to self: a cycle through self would keep the memory until the
        # garbage collector runs
        scratch, errors = [], []

        def allocate(context, nbytes, pinned, keep):
            # An exception must not cross the C boundary: keep it for call() to raise, and return NULL
            try:
                if pinned:
                    tensor = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
                else:
                    tensor = torch.empty(nbytes, dtype=torch.uint8, device=device)
                (held if keep else scratch).append(tensor)
            except Exception as err:
                errors.append(err)
                return None
            return tensor.data_ptr()

        # The ctypes callback must outlive every call that uses it: this object holds it
        self.scratch, self.errors = scratch, errors
        self.callback = _native.ALLOC_FN(allocate)

    def call(self, lib, name, *arguments):
        """
        Call a library function with this allocator (its last two arguments); raise what an allocation raised, if one
        failed. Scratch is released after the call, whose work is synchronized by then.
        """
        try:
            _native.call(lib, name, *arguments, self.callback, None)
        except Exception as err:
            if self.errors:
                raise self.errors[0] from err
            raise
        finally:
            self.scratch.clear()

def free_tiles(lib, handle, held):
    """Free native GPU tiles; then their held chunks may be released."""
    lib.anntile_gpu_tiles_free(handle)
    held.clear()

def check_settings(stores, n_genes, threads, lib):
    """Raise ValueError unless GPU tiles can hold these stores' blocks."""
    if not stores:
        raise ValueError("GPU tiles need at least one store")
    if any(s.lib is not lib for s in stores):
        raise ValueError("GPU tiles need stores opened in the GPU library: NativeStore(..., lib=_native.gpu_library())")
    if any(s.cell_block != stores[0].cell_block for s in stores):
        raise ValueError("the stores must have the same cells per block")
    read_genes = min(min(s.gene_blocks_read * s.gene_block, s.n_genes) for s in stores)
    if not 1 <= n_genes <= read_genes:
        raise ValueError(f"n_genes must be 1 to {read_genes}, the genes of the gene blocks every store reads")
    if threads < 1:
        raise ValueError(f"threads must be at least 1, got {threads}")

def cuda_device(device):
    """Return device as an indexed CUDA torch device, raising ValueError unless it is a CUDA device of this machine."""
    import torch

    device = torch.device(device)
    if device.type != 'cuda':
        raise ValueError(f"GPU tiles need a CUDA device, got {device}")
    index = device.index if device.index is not None else torch.cuda.current_device()
    if not 0 <= index < torch.cuda.device_count():
        raise ValueError(f"GPU tiles need a CUDA device of this machine (0 to {torch.cuda.device_count() - 1}), got "
                         f"{index}")
    return torch.device('cuda', index)

def check_rows(rows, shape, device):
    """Raise ValueError unless rows is a contiguous uint8 tensor of this shape on the device."""
    import torch

    if tuple(rows.shape) != shape or rows.dtype != torch.uint8 or not rows.is_contiguous() or rows.device != device:
        raise ValueError(f"decode rows must be contiguous uint8 of shape {shape} on {device}")
