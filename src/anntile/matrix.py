"""
TiledMatrix: read any cells and genes of a store's X.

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

import copy
import os

import numpy as np
import scipy.sparse as sp

from anntile import spec, tiles
from anntile.order import selector_array
from anntile.shards import ShardReader

READ_GROUP_BLOCKS = 512  # Cell blocks fetched and decoded at a time, so a large read never holds all its tiles

class TiledMatrix:
    """
    A store's X, read lazily: only the tiles holding the cells and genes asked for are read.

    Cells and genes are stored positions (rows of the store's obs and var). The attributes below describe the layout
    for readers outside the package (docs/format.md).
    """

    def __init__(self, root):
        attrs = root.attrs[spec.ATTRS_KEY]
        x = root['X']
        self.path = os.path.join(x.store.root, x.path)  # Directory of the X arrays
        self.shape = tuple(attrs['shape'])
        self.dtype = np.dtype(spec.X_ARRAY_DTYPES['data'])
        self.nnz = attrs['nnz']
        self.cell_block = attrs['cell_block']
        self.gene_block = attrs['gene_block']
        self.chunk_entries = attrs['chunk_entries']
        self.n_cell_blocks = tiles.n_blocks(self.shape[0], self.cell_block)
        self.n_gene_blocks = tiles.n_blocks(self.shape[1], self.gene_block)
        self.tile_offsets = x['tile_offsets'][:]
        self.arrays = {name: x[name] for name in spec.SHARDED_X_ARRAYS}
        self.mode = "backed"
        self._readers = {name: ShardReader(array) for name, array in self.arrays.items()}

    def to_memory(self, mode, cells, genes):
        """Load the compressed chunks that intersect the selected physical axes."""
        result = copy.copy(self)
        result.mode = mode
        if cells is None and genes is None:
            result._readers = {name: reader.to_memory(mode) for name, reader in self._readers.items()}
            return result

        blocks = np.arange(self.n_cell_blocks) if cells is None else np.unique(cells // self.cell_block)
        touched = np.arange(self.n_gene_blocks) if genes is None else np.unique(genes // self.gene_block)
        nnz = ((b, g) for b in blocks for g in touched)
        result._readers = {'nnz': self._readers['nnz'].to_memory(mode, nnz)}
        # Disjoint gene runs can share the same compressed stream chunk.
        chunks = set()
        if len(touched):
            for i in range(0, len(blocks), READ_GROUP_BLOCKS):
                segments, _ = self._segments(blocks[i:i + READ_GROUP_BLOCKS], touched)
                for start, stop in segments:
                    chunks.update(range(start, stop))
        for name in ('indices', 'data'):
            result._readers[name] = self._readers[name].to_memory(mode, ((c,) for c in chunks))
        return result

    def read(self, cells=None, genes=None):
        """
        Return the counts of these cells and genes as a CSR uint16 matrix, rows and columns in the order asked.

        :param cells: stored cell positions (any order, repeats allowed), or None for all cells.
        :param genes: stored gene positions (any order, repeats allowed), or None for all genes.
        :raises ValueError: for positions that are not integers within X's shape.
        """
        cells = checked_positions(cells, self.shape[0], 'cells')
        genes = checked_positions(genes, self.shape[1], 'genes')
        if len(cells) == 0 or len(genes) == 0:
            return sp.csr_matrix((len(cells), len(genes)), dtype=self.dtype)

        # Read each distinct gene once into its own column, then repeat or reorder columns at the end
        distinct_genes, gene_columns = np.unique(genes, return_inverse=True)
        colmap = np.full(self.shape[1], -1, dtype=np.int32)
        colmap[distinct_genes] = np.arange(len(distinct_genes), dtype=np.int32)
        touched = np.unique(distinct_genes // self.gene_block)

        # Visit the asked cells by cell block, so each group of blocks is fetched once and only its asked rows kept
        order = np.argsort(cells // self.cell_block, kind='stable')
        sorted_cells = cells[order]
        sorted_blocks = sorted_cells // self.cell_block
        blocks = np.unique(sorted_blocks)
        parts = []
        for i in range(0, len(blocks), READ_GROUP_BLOCKS):
            group = blocks[i:i + READ_GROUP_BLOCKS]
            lo, hi = np.searchsorted(sorted_blocks, [group[0], group[-1] + 1])

            # Row of each asked cell among the group's rows (blocks end to end, cell_block rows each)
            rows = (np.searchsorted(group, sorted_blocks[lo:hi]) * self.cell_block
                    + sorted_cells[lo:hi] % self.cell_block)
            parts.append(self._read_blocks(group, colmap, touched, len(distinct_genes))[rows])
        m = parts[0] if len(parts) == 1 else sp.vstack(parts, format='csr')
        del parts

        # Put rows back in the order asked and columns in the genes' order, skipping either step when it is a no-op
        if not np.array_equal(order, np.arange(len(cells))):
            inverse = np.empty_like(order)
            inverse[order] = np.arange(len(order))
            m = m[inverse]
        if not np.array_equal(gene_columns, np.arange(len(distinct_genes))):
            m = m[:, gene_columns]
        return m.tocsr()

    def _read_blocks(self, blocks, colmap, touched, n_genes):
        """
        Return CSR counts of whole cell blocks (cell_block rows each, increasing) for the selected genes.

        colmap maps each gene to its output column (-1 when not selected), touched lists the gene blocks holding
        selected genes, and n_genes is the number of output columns.
        """
        rows, cols, values = self.block_entries(blocks, colmap, touched)
        shape = (len(blocks) * self.cell_block, n_genes)
        return sp.csr_matrix((values, (rows, cols)), shape=shape, dtype=self.dtype)

    def block_entries(self, blocks, colmap, touched, *, readers=None):
        """
        Return the stored entries of whole cell blocks for the selected genes, as (rows, columns, counts).

        Rows count cell_block rows per block, the blocks end to end in the order given. Entries come block by block,
        then by gene, then by cell, as tiles store them.

        :param blocks: cell block numbers.
        :param colmap: colmap[stored gene] is the gene's output column, or -1 to skip the gene.
        :param touched: the gene blocks holding selected genes, increasing.
        :param readers: chunk readers of the sharded X arrays by name, each with ShardReader's read_chunks; the
            store's own ShardReaders if None.
        :returns: int64 rows, int32 columns, and uint16 counts, one per entry.
        """
        readers = self._readers if readers is None else readers
        nnz_rows = self._fetch_nnz(blocks, touched, readers['nnz'])
        segments, tile_pos = self._segments(blocks, touched)
        coords = [(c,) for c0, c1 in segments for c in range(c0, c1)]
        indices = self._fetch_stream('indices', coords, readers['indices'])
        data = self._fetch_stream('data', coords, readers['data'])
        row_off = np.arange(len(blocks), dtype=np.int64) * self.cell_block
        return tiles.decode_entries(nnz_rows, indices, data, tile_pos, colmap, row_off, self.gene_block)

    def _fetch_nnz(self, blocks, touched, reader=None):
        """
        Return the per-gene entry counts of these cell blocks; genes of untouched gene blocks are left 0. Chunks are
        read through reader, the store's own if None.
        """
        reader = self._readers['nnz'] if reader is None else reader
        rows = np.zeros((len(blocks), self.n_gene_blocks * self.gene_block), dtype=np.uint8)
        coords = [(int(b), int(j)) for b in blocks for j in touched]
        for (i, j), chunk in zip(((i, j) for i in range(len(blocks)) for j in touched),
                                 reader.read_chunks(coords)):
            if chunk is not None:
                rows[i, j * self.gene_block:(j + 1) * self.gene_block] = chunk
        return rows[:, :self.shape[1]]

    def _segments(self, blocks, touched):
        """
        Return the chunk ranges a read fetches and where each fetched tile starts in the fetched entries.

        Ranges of whole chunks [first, end) do not overlap within a cell block; the
        fetched entries are these ranges end to end. tile_pos[i, j] is where tile (blocks[i], j) starts in them, or
        -1 if it is not fetched.
        """
        L = self.chunk_entries
        # Adjacent gene blocks occupy consecutive tiles in every cell block. Plan their runs
        # once for all rows. For example, [1, 2, 5] gives the half-open runs [1, 3) and [5, 6).
        breaks = np.flatnonzero(np.diff(touched) != 1) + 1
        runs = [(int(r[0]), int(r[-1]) + 1) for r in np.split(touched, breaks)]
        tile_pos = np.full((len(blocks), self.n_gene_blocks), -1, dtype=np.int64)
        segments = []
        # The decoder sees all fetched chunks joined end to end. Track the length of that
        # buffer in entries, including padding and any genes we will later skip.
        fetched = 0
        for i, b in enumerate(blocks):
            previous_end = 0
            for first, end in runs:
                # The extra offset at the end of each row lets us look up the exclusive end
                # even when the run includes the last tile in this cell block.
                start, stop = self.tile_offsets[b, first], self.tile_offsets[b, end]
                if stop == start:
                    continue
                # Round [start, stop) out to whole chunks, using floor for the start and
                # ceiling for the end. Skip chunks already covered by the previous run.
                c0, c1 = max(previous_end, start // L), -(-stop // L)
                # Entry c0 * L in the stored stream corresponds to position fetched in the
                # joined buffer. A tile can start before this boundary. With L=8, a tile
                # starting at 14 when c0=2 starts two entries back in the previous chunk.
                # Record its position even if the entire run is already in the buffer.
                tile_pos[i, first:end] = fetched + self.tile_offsets[b, first:end] - c0 * L
                if c0 == c1:
                    continue
                previous_end = c1
                segments.append((int(c0), int(c1)))
                fetched += (c1 - c0) * L
        return segments, tile_pos

    def _fetch_stream(self, name, coords, reader):
        """Join the requested chunks in order, filling missing chunks with zeros."""
        dtype = np.dtype(spec.X_ARRAY_DTYPES[name])
        chunks = reader.read_chunks(coords)
        if not chunks:
            return np.zeros(0, dtype=dtype)
        return np.concatenate([np.zeros(self.chunk_entries, dtype) if c is None else c for c in chunks])

def checked_positions(positions, n, name):
    """Return positions as int64 (all of range(n) for None); raise ValueError unless they are integers in [0, n)."""
    if positions is None:
        return np.arange(n, dtype=np.int64)
    positions = selector_array(positions, name)
    if positions.ndim != 1 or not (np.issubdtype(positions.dtype, np.integer) or positions.size == 0):
        raise ValueError(f"{name} must be a 1-D array of integer positions within the selected axis, or None for all")
    positions = positions.astype(np.int64)
    if positions.size and (positions.min() < 0 or positions.max() >= n):
        raise ValueError(f"{name} holds positions outside 0 to {n - 1}")
    return positions
