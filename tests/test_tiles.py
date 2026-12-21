"""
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

# Encode then decode: csc tiles give back exactly the counts they were made from, for every selection of genes. The
# source has the edge cases tiles must handle: all-zero cells (whole empty cell blocks, hence empty tiles), an
# all-zero gene band, partial last cell and gene blocks, and the largest uint16 count.

import numpy as np
import pytest
import scipy.sparse as sp

from anntile import tiles

N_CELLS, N_GENES = 70, 37

def source_counts(seed=0):
    """Return a dense uint16 matrix with the edge cases above."""
    rng = np.random.default_rng(seed)
    dense = (rng.random((N_CELLS, N_GENES)) < 0.3) * rng.integers(1, 300, (N_CELLS, N_GENES))
    dense[rng.random((N_CELLS, N_GENES)) < 0.02] = 65535
    dense[8:24] = 0
    dense[:, 10:15] = 0
    return dense.astype(np.uint16)

def whole_window_positions(tile_lengths):
    """Return where each tile of an encoded window starts in its streams."""
    return np.concatenate([[0], np.cumsum(tile_lengths.ravel())[:-1]]).reshape(tile_lengths.shape)

def decode_dense(encoded, cell_block, gene_block, genes):
    """Return the dense counts of these genes (in this order) for every cell of an encoded window."""
    nnz, tile_lengths, idx, dat = encoded
    colmap = np.full(N_GENES, -1, dtype=np.int32)
    colmap[genes] = np.arange(len(genes))
    row_off = np.arange(nnz.shape[0], dtype=np.int64) * cell_block
    rows, cols, values = tiles.decode_entries(nnz, idx, dat, whole_window_positions(tile_lengths), colmap, row_off,
                                              gene_block)
    return sp.coo_matrix((values, (rows, cols)), shape=(N_CELLS, len(genes))).toarray()

@pytest.mark.parametrize('cell_block,gene_block,chunk_entries', [(4, 8, 16), (32, 37, 64), (7, 5, 1), (255, 64, 8)])
def test_encode_then_decode_gives_the_counts_back(cell_block, gene_block, chunk_entries):
    dense = source_counts()
    m = sp.csr_matrix(dense)
    encoded = tiles.encode_window(m.indptr, m.indices, m.data, N_GENES, cell_block, gene_block, chunk_entries)
    rng = np.random.default_rng(1)
    for genes in (np.arange(N_GENES), rng.permutation(N_GENES)[:9], np.array([N_GENES - 1]), np.arange(10, 15)):
        np.testing.assert_array_equal(decode_dense(encoded, cell_block, gene_block, genes), dense[:, genes])

def test_every_cell_block_starts_on_a_chunk_boundary():
    m = sp.csr_matrix(source_counts())
    nnz, tile_lengths, idx, dat = tiles.encode_window(m.indptr, m.indices, m.data, N_GENES, 4, 8, 16)
    block_lengths = tile_lengths.sum(axis=1)
    assert np.all(block_lengths % 16 == 0)
    assert len(idx) == len(dat) == block_lengths.sum()

    # Padding sits after each block's entries and holds zeros only
    block_starts = np.concatenate([[0], np.cumsum(block_lengths)[:-1]])
    for start, length, entries in zip(block_starts, block_lengths, nnz.sum(axis=1, dtype=np.int64)):
        assert np.all(dat[start + entries:start + length] == 0)
        assert np.all(dat[start:start + entries] > 0)

def test_per_gene_counts_are_the_entries_of_each_cell_block():
    dense = source_counts()
    m = sp.csr_matrix(dense)
    nnz = tiles.encode_window(m.indptr, m.indices, m.data, N_GENES, 4, 8, 16)[0]
    expected = np.add.reduceat((dense > 0).astype(np.int64), np.arange(0, N_CELLS, 4), axis=0)
    np.testing.assert_array_equal(nnz, expected)

def test_a_single_cell_window():
    dense = source_counts()[:1]
    m = sp.csr_matrix(dense)
    nnz, tile_lengths, idx, dat = tiles.encode_window(m.indptr, m.indices, m.data, N_GENES, 32, 8, 16)
    assert nnz.shape == (1, N_GENES)
    colmap = np.arange(N_GENES, dtype=np.int32)
    rows, cols, values = tiles.decode_entries(nnz, idx, dat, whole_window_positions(tile_lengths), colmap,
                                              np.zeros(1, dtype=np.int64), 8)
    np.testing.assert_array_equal(sp.coo_matrix((values, (rows, cols)), shape=(1, N_GENES)).toarray(), dense)

def test_n_blocks_counts_a_partial_last_block():
    assert tiles.n_blocks(64, 32) == 2 and tiles.n_blocks(65, 32) == 3 and tiles.n_blocks(0, 32) == 0

def test_a_small_window_encodes_exactly_as_the_format_specifies():
    # 3 cells x 3 genes in tiles of 2 cells x 2 genes, chunks of 4 entries:
    #   cell 0: gene 0 = 1, gene 2 = 3      cell 1: gene 0 = 2, gene 1 = 5      cell 2: gene 1 = 7
    # Tile (0, 0): gene 0 (cells 0, 1), then gene 1 (cell 1); tile (0, 1): gene 2 (cell 0), then block 0's padding to
    # 4 entries (none needed: 3 + 1). Tile (1, 0): gene 1 (cell 2); tile (1, 1): empty, then padding of 3.
    m = sp.csr_matrix(np.array([[1, 0, 3], [2, 5, 0], [0, 7, 0]], dtype=np.uint16))
    nnz, tile_lengths, idx, dat = tiles.encode_window(m.indptr, m.indices, m.data, 3, 2, 2, 4)
    np.testing.assert_array_equal(nnz, [[2, 1, 1], [0, 1, 0]])
    np.testing.assert_array_equal(tile_lengths, [[3, 1], [1, 3]])
    np.testing.assert_array_equal(idx, [0, 1, 1, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(dat, [1, 2, 5, 3, 7, 0, 0, 0])

def test_decoding_reads_only_the_fetched_tiles():
    # The window above, with only tiles (1, 0) and (0, 1) fetched and packed end to end, cell block 1 first and its
    # output rows first; gene 2 is skipped and gene 1 goes to column 0
    m = sp.csr_matrix(np.array([[1, 0, 3], [2, 5, 0], [0, 7, 0]], dtype=np.uint16))
    nnz, _, idx, dat = tiles.encode_window(m.indptr, m.indices, m.data, 3, 2, 2, 4)
    fetched_idx = np.concatenate([idx[4:5], idx[3:4]])
    fetched_dat = np.concatenate([dat[4:5], dat[3:4]])
    tile_pos = np.array([[0, -1], [-1, 1]])
    colmap = np.array([1, 0, -1], dtype=np.int32)
    rows, cols, values = tiles.decode_entries(nnz[[1, 0]], fetched_idx, fetched_dat, tile_pos, colmap,
                                              np.array([0, 1]), 2)
    np.testing.assert_array_equal(rows, [0])
    np.testing.assert_array_equal(cols, [0])
    np.testing.assert_array_equal(values, [7])

def test_a_gene_in_every_cell_of_a_255_cell_block():
    # 255 entries of one gene in one cell block: the largest uint8 count and local cell index 254
    dense = np.zeros((300, 3), dtype=np.uint16)
    dense[:, 1] = np.arange(1, 301)
    m = sp.csr_matrix(dense)
    nnz, tile_lengths, idx, dat = tiles.encode_window(m.indptr, m.indices, m.data, 3, 255, 3, 16)
    assert nnz[0, 1] == 255 and idx.max() == 254
    colmap = np.arange(3, dtype=np.int32)
    rows, cols, values = tiles.decode_entries(nnz, idx, dat, whole_window_positions(tile_lengths), colmap,
                                              np.array([0, 255]), 3)
    np.testing.assert_array_equal(sp.coo_matrix((values, (rows, cols)), shape=(300, 3)).toarray(), dense)
