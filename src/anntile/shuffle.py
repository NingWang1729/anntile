"""
Shuffle the cells of a backed AnnData's X out of core, in two passes.

A store's cells are written in windows of shard_cells stored cells, but a shuffled window's cells are scattered over
the whole source file, and reading them one by one from an .h5ad is very slow. After sizing the buckets, the shuffle reads X in
input order and sends each cell's counts to the bucket of its stored position: buckets are consecutive ranges of output
windows, sized so that one bucket fits in max_memory. Then it takes the buckets one at a time, sorts the bucket's
cells by stored position, and yields its windows in stored order. With one bucket, everything stays in memory;
otherwise buckets are zstd-compressed files in a temporary directory, each deleted once read.
A backed view needs an extra pass over its rows to size the buckets for just the selected genes.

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

import os
import re
import tempfile
import warnings

import numcodecs
import numpy as np
import scipy.sparse as sp

from anntile import tiles
from anntile.sources import stored_windows

DEFAULT_MAX_MEMORY = 8 * 10 ** 9  # Bytes: '8GB'

# Estimated memory of a bucket while it is sorted, per cell: its stored position and entry count (int64 each) in the
# decompressed frames and again concatenated (32 bytes), the cumulative sum and indptr (16), and the sort order (8).
# Per entry see bucket_bytes_per_entry
BUCKET_BYTES_PER_CELL = 56

TEMP_ZSTD_LEVEL = 1  # Bucket files are written once and read once: fast compression over small files
MEMORY_UNITS = {'': 1, 'B': 1, 'KB': 10 ** 3, 'MB': 10 ** 6, 'GB': 10 ** 9, 'TB': 10 ** 12,
                'KIB': 2 ** 10, 'MIB': 2 ** 20, 'GIB': 2 ** 30, 'TIB': 2 ** 40}

def memory_bytes(max_memory):
    """
    Return max_memory in bytes.

    :param max_memory: None for DEFAULT_MAX_MEMORY, a number of bytes, or a string such as '8GB' or '512MiB'.
    :raises ValueError: for anything else, or a size that is not positive and finite.
    """
    if max_memory is None:
        return DEFAULT_MAX_MEMORY
    if isinstance(max_memory, str):
        match = re.fullmatch(r'\s*(\d+(?:\.\d+)?)\s*([A-Za-z]*)\s*', max_memory)
        if match is None or match.group(2).upper() not in MEMORY_UNITS:
            raise ValueError(f"max_memory must be a number of bytes or a size such as '8GB', got {max_memory!r}")
        size = float(match.group(1)) * MEMORY_UNITS[match.group(2).upper()]
    elif isinstance(max_memory, (int, float, np.integer, np.floating)) and not isinstance(max_memory, bool):
        size = max_memory
    else:
        raise ValueError(f"max_memory must be a number of bytes or a size such as '8GB', got {max_memory!r}")
    if not (np.isfinite(size) and size > 0):
        raise ValueError(f"max_memory must be positive and finite, got {max_memory!r}")
    return int(size)

def gene_index_dtype(n_genes):
    """Return the dtype of the gene indices in bucket files: the smallest unsigned type holding every gene."""
    return np.dtype('<u2') if n_genes <= 2 ** 16 else np.dtype('<u4')

def bucket_bytes_per_entry(n_genes):
    """Return the estimated memory per entry of a bucket while it is sorted."""
    # Gene index and count in the decompressed frames and again concatenated, plus scipy's int32 gene indices
    return 2 * (gene_index_dtype(n_genes).itemsize + 2) + 4

def source_cell_entries(adata, shard_cells):
    """Count entries per input cell to budget the shuffle buckets."""
    if adata.is_view:
        # The parent indptr includes genes outside the view. Count the selected
        # entries in a bounded first pass so the budget reflects the actual rows.
        entries = np.empty(adata.n_obs, dtype=np.int64)
        for start, counts in stored_windows(adata, shard_cells):
            entries[start:start + counts.shape[0]] = np.diff(counts.indptr)
        return entries

    # anndata's backed sparse datasets keep their HDF5 or zarr group, whose indptr is small enough to read whole
    indptr = adata.X.group['indptr'][:]
    return np.diff(indptr.astype(np.int64))

def bucket_bounds(cell_entries, stored_cells, shard_cells, budget, n_genes):
    """
    Return the output windows of each bucket: bucket i holds windows bounds[i] to bounds[i + 1] - 1.

    Windows are added to a bucket while its estimated memory stays within budget.

    :param cell_entries: entries of each source cell.
    :param stored_cells: the source position of each stored cell.
    :param n_genes: genes of X, which set the bucket files' gene index type.
    :raises ValueError: naming the fix, if a single window does not fit the budget.
    """
    n_windows = tiles.n_blocks(len(stored_cells), shard_cells)
    window_of_source = np.empty(len(stored_cells), dtype=np.int64)
    window_of_source[stored_cells] = np.arange(len(stored_cells)) // shard_cells
    entries = np.bincount(window_of_source, weights=cell_entries, minlength=n_windows)
    cells = np.bincount(window_of_source, minlength=n_windows)
    window_bytes = entries * bucket_bytes_per_entry(n_genes) + cells * BUCKET_BYTES_PER_CELL
    if window_bytes.max() > budget:
        raise ValueError(f"one window of {shard_cells} cells needs about {window_bytes.max() / 1e9:.2f} GB to shuffle, "
                         f"more than max_memory ({budget / 1e9:.2f} GB): raise max_memory or lower shard_cells")
    bounds = [0]
    used = 0
    for window, size in enumerate(window_bytes):
        if used + size > budget:
            bounds.append(window)
            used = 0
        used += size
    bounds.append(n_windows)
    return np.array(bounds, dtype=np.int64)

def shuffled_windows(adata, stored_cells, shard_cells, bounds, buckets):
    """
    Yield (first stored cell, canonical counts with source gene columns) for each window, in stored order.

    Pass 1 reads X once in file order and fills the buckets; pass 2 empties them one at a time.
    """
    fill_buckets(adata, stored_cells, shard_cells, bounds, buckets)
    for bucket in range(len(bounds) - 1):
        first = bounds[bucket] * shard_cells
        stored, counts = buckets.take(bucket)

        # The bucket holds stored cells first to first + len - 1, each once: sorting puts them in stored order
        order = np.argsort(stored)
        for start in range(first, min(bounds[bucket + 1] * shard_cells, len(stored_cells)), shard_cells):
            yield start, counts[order[start - first:start - first + shard_cells]]

        # Free this bucket before the next is taken, so only one bucket is in memory at a time
        del stored, counts, order

def fill_buckets(adata, stored_cells, shard_cells, bounds, buckets):
    """Read X in file order, in pieces of shard_cells cells, and add each cell to the bucket of its stored window."""
    stored_of_source = np.empty(len(stored_cells), dtype=np.int64)
    stored_of_source[stored_cells] = np.arange(len(stored_cells))
    bucket_of_window = np.repeat(np.arange(len(bounds) - 1), np.diff(bounds))
    for start, counts in stored_windows(adata, shard_cells):
        stored = stored_of_source[start:start + counts.shape[0]]
        bucket_of_cell = bucket_of_window[stored // shard_cells]
        for bucket in np.unique(bucket_of_cell):
            cells = np.flatnonzero(bucket_of_cell == bucket)
            buckets.add(int(bucket), stored[cells], counts[cells])

class MemoryBuckets:
    """Buckets held in memory, for a shuffle whose cells all fit in one bucket."""

    def __init__(self):
        self.parts = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.parts.clear()

    def add(self, bucket, stored, counts):
        """Add cells (their stored positions and CSR counts) to a bucket."""
        self.parts.setdefault(bucket, []).append((stored, counts))

    def take(self, bucket):
        """Return a bucket's stored positions and CSR counts, cells in the order added, and forget the bucket."""
        parts = self.parts.pop(bucket, [])
        return (np.concatenate([stored for stored, _ in parts]),
                sp.vstack([counts for _, counts in parts], format='csr'))

class FileBuckets:
    """
    Buckets kept as files of zstd-compressed frames in a temporary directory, removed when the context exits.

    A frame holds some cells of one bucket: a header of three little-endian int64 (cells, entries, compressed
    bytes), then the compressed stored positions (int64), entry counts (int64), gene indices, and counts (uint16).
    """

    def __init__(self, n_genes, directory):
        self.n_genes = n_genes
        self.gene_dtype = gene_index_dtype(n_genes)
        self.directory = directory
        self.codec = numcodecs.Zstd(level=TEMP_ZSTD_LEVEL)
        self._temp = None

    def __enter__(self):
        # Cleanup errors (as on some network file systems) must not hide the error that ended the write
        self._temp = tempfile.TemporaryDirectory(prefix='anntile_shuffle_', dir=self.directory,
                                                 ignore_cleanup_errors=True)
        return self

    def __exit__(self, *exc):
        self._temp.cleanup()
        if os.path.exists(self._temp.name):
            warnings.warn(f"could not remove the shuffle's bucket files in {self._temp.name}: remove them by hand",
                          stacklevel=2)

    def _path(self, bucket):
        return os.path.join(self._temp.name, f'bucket_{bucket}')

    def add(self, bucket, stored, counts):
        """Append cells (their stored positions and CSR counts) to a bucket's file, as one frame."""
        payload = b''.join([stored.astype('<i8').tobytes(), np.diff(counts.indptr).astype('<i8').tobytes(),
                            counts.indices.astype(self.gene_dtype).tobytes(), counts.data.astype('<u2').tobytes()])
        blob = self.codec.encode(payload)
        header = np.array([len(stored), counts.nnz, len(blob)], dtype='<i8').tobytes()
        with open(self._path(bucket), 'ab') as f:
            f.write(header + blob)

    def take(self, bucket):
        """Return a bucket's stored positions and CSR counts, cells in the order added, and delete its file."""
        path = self._path(bucket)
        stored, lengths, indices, data = [], [], [], []
        with open(path, 'rb') as f:
            while header := f.read(24):
                n_cells, n_entries, n_bytes = np.frombuffer(header, dtype='<i8')
                payload = self.codec.decode(f.read(int(n_bytes)))

                # Views into the one decompressed payload: slicing it would copy it once per array
                offset = 0
                for parts, dtype, n in ((stored, '<i8', n_cells), (lengths, '<i8', n_cells),
                                        (indices, self.gene_dtype, n_entries), (data, '<u2', n_entries)):
                    parts.append(np.frombuffer(payload, dtype=dtype, count=int(n), offset=offset))
                    offset += int(n) * np.dtype(dtype).itemsize
        os.remove(path)
        indptr = np.concatenate([[0], np.cumsum(np.concatenate(lengths))])
        counts = sp.csr_matrix((np.concatenate(data), np.concatenate(indices), indptr),
                               shape=(len(indptr) - 1, self.n_genes))
        return np.concatenate(stored), counts
