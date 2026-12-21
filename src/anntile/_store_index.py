"""
Open a store in the native library: its shard files and indexes, and optionally its chunks held in memory.

The native readers parse the store's files by the layout docs/format.md specifies, which anntile.open has already
checked (spec.validate_format). This module describes that layout to the library: each sharded X array's chunk grid
and shard file paths, and the tile offsets.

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
import os
import resource
import weakref

import numpy as np

from anntile import _native
from anntile.shards import ShardReader
from anntile.tiles import n_blocks

# File descriptors left for everything else in the process when the native index keeps every shard file open
FILE_MARGIN = 64

def resident_shards(matrix):
    """Describe the CPU reader's shards in native array and grid order, including implicit zeros."""
    # Native code addresses shards by flat grid position. Skipping an absent
    # shard would shift every later lookup. Keep a null descriptor in its place
    # and keep Python owners alive for the descriptors that borrow bytes.
    shards, owners = [], []
    for name in _native.ARRAYS:
        reader = matrix._readers[name]
        for coord in np.ndindex(reader.grid):
            payload = reader._payloads.get(coord)
            if payload is None:
                shards.append(_native.ResidentShard())
                continue
            index = reader._indexes[coord]
            if (payload.dtype != np.uint8 or not payload.flags.c_contiguous or index.dtype != np.uint64
                    or not index.flags.c_contiguous or index.shape != (int(np.prod(reader.chunks_per_shard)), 2)):
                raise ValueError("invalid resident shard buffers")
            owners.extend((payload, index))
            shards.append(_native.ResidentShard(payload.ctypes.data, payload.nbytes, index.ctypes.data, len(index)))
    return (_native.ResidentShard * len(shards))(*shards), owners

class NativeStore:
    """
    A store opened in the native library, for reads of cell blocks 0 to blocks_read - 1 and gene blocks 0 to
    gene_blocks_read - 1.

    A borrowed store reads indexes from memory and opens no files. A disk store reads each index and keeps
    the shard files open. hold() must finish before any reads on other
    threads start, since it closes the files. close() frees the library's handle; the files stay open until nothing
    else in the library (a producer) uses the store.
    """

    @classmethod
    def for_training(cls, matrix, n_genes, columns, *, threads, lib=None, borrow=False):
        """Open complete cell blocks through the last gene needed by this selection."""
        # The index spans storage coordinates. Selecting columns 2 and 100
        # needs offsets through column 100, even though the output is two genes
        # wide. Ceiling division includes the last partially covered gene block.
        extent = n_genes if columns is None else int(columns.max()) + 1
        blocks = -(-extent // matrix.gene_block)
        return cls(matrix, matrix.shape[0] // matrix.cell_block, blocks, threads=threads, lib=lib, columns=columns, borrow=borrow)

    def __init__(self, matrix, blocks_read, gene_blocks_read, *, threads, lib=None, columns=None, borrow=False):
        """
        :param matrix: the store's TiledMatrix (AnnTile.X).
        :param borrow: use resident CPU frames and keep them alive through producer shutdown.
        :param columns: unique physical gene positions in output order, or None for a prefix.
        :param lib: the native library that uses the store (_native.gpu_library() for GPU tiles); the CPU library if
            None.
        :raises ValueError: if a setting is out of range, the process may not open every shard file, or a shard file
            is damaged.
        :raises RuntimeError: if a shard file cannot be read.
        """
        if not 0 <= blocks_read <= matrix.n_cell_blocks or not 1 <= gene_blocks_read <= matrix.n_gene_blocks:
            raise ValueError(f"blocks_read must be 0 to {matrix.n_cell_blocks} and gene_blocks_read 1 to "
                             f"{matrix.n_gene_blocks}, got {blocks_read} and {gene_blocks_read}")
        if threads < 1:
            raise ValueError(f"threads must be at least 1, got {threads}")
        if not borrow and not os.path.isdir(matrix.path):
            raise FileNotFoundError(f"native training needs the original AnnTile files at {matrix.path}")
        self.lib = lib if lib is not None else _native.cpu_library()
        self.borrowed = borrow
        self._owners = ()
        self.cell_block, self.gene_block, self.n_genes = matrix.cell_block, matrix.gene_block, matrix.shape[1]
        self.blocks_read, self.gene_blocks_read = blocks_read, gene_blocks_read
        self.chunk_bytes = {}
        desc, keep, n_files = self._describe(matrix, blocks_read, gene_blocks_read)
        if not borrow:
            check_open_files(n_files)
        handle = ctypes.c_void_p()
        if borrow:
            shards, self._owners = resident_shards(matrix)
            panel = None if columns is None else np.ascontiguousarray(columns, dtype=np.int64)
            _native.call(self.lib, 'anntile_store_open_resident', ctypes.byref(desc), shards, len(shards),
                         None if panel is None else panel.ctypes.data, 0 if panel is None else len(panel),
                         ctypes.byref(handle))
        elif columns is None:
            _native.call(self.lib, 'anntile_store_open', ctypes.byref(desc), threads, ctypes.byref(handle))
        else:
            columns = np.ascontiguousarray(columns, dtype=np.int64)
            _native.call(self.lib, 'anntile_store_open_panel', ctypes.byref(desc), threads, columns.ctypes.data,
                         columns.size, ctypes.byref(handle))
        del keep  # The library copied what it needs
        self.handle = handle
        self._finalizer = weakref.finalize(self, self.lib.anntile_store_free, handle)

    def _describe(self, matrix, blocks_read, gene_blocks_read):
        """
        Return the store's StoreDesc, the Python objects its pointers point into (keep them alive), and how many of
        its shard files exist (zero for a borrowed store).
        """
        desc = _native.StoreDesc()
        keep = []
        n_files = 0
        for name, number in _native.ARRAYS.items():
            reader = ShardReader(matrix.arrays[name])
            per_shard = reader.chunks_per_shard
            grid, paths = shard_grid(matrix, name), shard_paths(matrix, name)
            if not self.borrowed:
                n_files += sum(os.path.exists(p) for p in paths)
            c_paths = (ctypes.c_char_p * max(len(paths), 1))(*paths)
            keep.append(c_paths)
            self.chunk_bytes[name] = int(np.prod(reader.chunk_shape)) * reader.dtype.itemsize
            array = desc.arrays[number]
            array.ndim = len(grid)
            for d, (k, g) in enumerate(zip(per_shard, grid)):
                array.chunks_per_shard[d], array.shard_grid[d] = k, g
            array.chunk_bytes = self.chunk_bytes[name]
            array.shard_paths = c_paths

        # The library copies the tile offsets at open
        offsets = np.ascontiguousarray(matrix.tile_offsets, dtype=np.int64)
        keep.append(offsets)
        desc.tile_offsets = offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
        desc.n_cell_blocks, desc.n_gene_blocks = matrix.n_cell_blocks, matrix.n_gene_blocks
        desc.cell_block, desc.gene_block = matrix.cell_block, matrix.gene_block
        desc.chunk_entries, desc.n_genes = matrix.chunk_entries, matrix.shape[1]
        desc.blocks_read, desc.gene_blocks_read = blocks_read, gene_blocks_read
        return desc, keep, n_files

    def _live_handle(self):
        """Return the library's handle, raising ValueError once the store is closed."""
        if not self._finalizer.alive:
            raise ValueError("the native store is closed")
        return self.handle

    def plan_hold(self, *, cpu_panel=False):
        """Plan to hold in memory every stored chunk the read blocks need; return their compressed bytes."""
        n_bytes = ctypes.c_int64()
        plan = 'anntile_store_plan_hold'
        if cpu_panel and hasattr(self.lib, 'anntile_store_plan_cpu_hold'):
            plan = 'anntile_store_plan_cpu_hold'
        _native.call(self.lib, plan, self._live_handle(), ctypes.byref(n_bytes))
        return n_bytes.value

    def hold(self, *, threads):
        """Read the planned chunks into memory and close the store's files; reads then decompress from memory."""
        _native.call(self.lib, 'anntile_store_hold', self._live_handle(), threads)

    def sizes(self):
        """Return the bytes of the in-memory shard indexes and of the held chunks (0 unless held)."""
        index, held = ctypes.c_int64(), ctypes.c_int64()
        _native.call(self.lib, 'anntile_store_sizes', self._live_handle(), ctypes.byref(index), ctypes.byref(held))
        return dict(index=index.value, held=held.value)

    def read_chunks(self, name, coords, *, threads=1):
        """
        Return the decompressed inner chunks of one array at these chunk-grid coordinates, one row each, as uint8.

        :param name: 'indices', 'data', or 'nnz'.
        :param coords: (n, 2) chunk-grid coordinates, column 0 for the 1-D streams. A chunk that is not stored reads
            as zeros.
        """
        coords = np.ascontiguousarray(coords, dtype=np.int64).reshape(-1, 2)
        out = np.empty((len(coords), self.chunk_bytes[name]), dtype=np.uint8)
        _native.call(self.lib, 'anntile_store_read_chunks', self._live_handle(), _native.ARRAYS[name], len(coords),
                     coords.ctypes.data, out.ctypes.data, threads)
        return out

    def close(self):
        """Free the library's handle. Idempotent."""
        self._finalizer()

def shard_grid(matrix, name):
    """Return the shard grid of one X array: shards per dimension."""
    reader = ShardReader(matrix.arrays[name])
    shard_shape = [c * k for c, k in zip(reader.chunk_shape, reader.chunks_per_shard)]
    return [n_blocks(n, s) for n, s in zip(matrix.arrays[name].shape, shard_shape)]

def shard_paths(matrix, name):
    """Return the path (bytes) of every shard file of one X array, in grid order, whether it exists or not."""
    reader = ShardReader(matrix.arrays[name])
    return [os.fsencode(reader.shard_file(shard)) for shard in np.ndindex(*shard_grid(matrix, name))]

def count_shard_files(matrix):
    """Return how many shard files of a store's X arrays exist: the files a native store keeps open."""
    return sum(os.path.exists(p) for name in _native.ARRAYS for p in shard_paths(matrix, name))

def check_open_files(n_files):
    """Raise ValueError, naming the fix, if the process may not keep n_files shard files open."""
    soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft != resource.RLIM_INFINITY and soft < n_files + FILE_MARGIN:
        raise ValueError(f"{n_files} shard files must stay open, more than the open-file limit {soft} allows: raise "
                         "it (ulimit -n) before starting Python")
