"""
Make batches of whole cell blocks from backed reads or cached sparse counts on the calling thread.

A batch is valid until the next is taken: the producer rewrites one buffer.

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

import numpy as np
import scipy.sparse as sp

class PythonProducer:
    """
    Iterate over the batches of these block ids, read from the files or sparse cache into one buffer.

    Block ids number the whole cell blocks of the stores one store after the other, as the native producers number
    them. Each
    batch is (blocks per batch x cells per block) rows of the selected genes, then the covariate columns.
    """

    def __init__(self, matrices, n_genes, block_ids, out, *, cell_block, columns, covariates=None):
        """
        :param matrices: tiled matrices or selected CSR counts.
        :param cell_block: number of cells in one block.
        :param columns: per-store column positions for backed reads, or None for prefixes.
        :param n_genes: the selected genes, the batch's first columns.
        :param block_ids: int (batches, blocks per batch), each row increasing.
        :param out: float32 (blocks per batch x cells per block, n_genes + covariate columns), rewritten by each batch.
        :param covariates: float32 (whole blocks x cells per block, columns): the rows of every whole block's cells, in
            block id order; or None.
        """
        self.matrices, self.n_genes, self.out, self.covariates = matrices, n_genes, out, covariates
        self.block_ids = np.asarray(block_ids, dtype=np.int64)
        self.cell_block = cell_block
        # Store s's blocks are the ids from first[s] up to first[s + 1]
        self.first = np.cumsum([0] + [m.shape[0] // cell_block for m in matrices])
        self.genes = columns if columns is not None else [np.arange(n_genes)] * len(matrices)
        self.within = np.arange(cell_block)
        self.made, self.closed = 0, False

    def __iter__(self):
        return self

    def __next__(self):
        if self.closed or self.made >= len(self.block_ids):
            raise StopIteration
        ids = self.block_ids[self.made]
        self.made += 1

        # A batch's increasing ids take the stores in order: read each store's run of blocks in one call
        stores = np.searchsorted(self.first, ids, side='right') - 1
        row = 0
        for s in np.unique(stores):
            local = ids[stores == s] - self.first[s]
            cells = (local[:, None] * self.cell_block + self.within).ravel()
            matrix = self.matrices[s]
            counts = matrix[cells] if isinstance(matrix, sp.csr_matrix) else matrix.read(cells, self.genes[s])
            self.out[row:row + len(cells), :self.n_genes] = counts.toarray()
            row += len(cells)

        # Covariate rows are numbered as the blocks are, across the stores
        if self.covariates is not None:
            self.out[:, self.n_genes:] = self.covariates[(ids[:, None] * self.cell_block + self.within).ravel()]
        return self.out

    def close(self):
        """End the epoch: later next() calls raise StopIteration. Idempotent."""
        self.closed = True

    def stats(self):
        """Return the batches made (the native producers' other counters do not apply)."""
        return {'batches': self.made}
