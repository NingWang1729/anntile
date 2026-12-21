"""
Encode rows of counts into csc tiles, and decode tiles back into entries.

These internal kernels rely on validated inputs. The writer limits cell blocks to 255 cells.
For decoding, the caller supplies tile positions and gene counts that fit both streams,
one column mapping per stored gene, and one row offset per fetched cell block.

A store cuts its (cells x genes) matrix into tiles of C cells by G genes, laid end to end cell-block-major in two
streams: the local cell index of every entry (uint8) and its count (uint16). Inside a tile, entries are sorted by gene,
then by cell. The per-gene entry counts of each cell block, nnz[cell block, gene] (uint8, at most C <= 255 per gene),
say where each gene's entries are. Each cell block's stream range is padded with zeros to a whole number of chunks of
L entries, so every cell block starts on a chunk boundary. docs/format.md describes the layout.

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
from numba import njit

def n_blocks(n, block):
    """Return how many blocks of size block cover n items (the last one may be partial)."""
    # Python rounds // toward negative infinity. Negating before and after division rounds up
    # without floating point, so 9 items in blocks of 4 need -(-9 // 4) = 3 blocks.
    return -(-n // block)

def block_aligned_lengths(tile_nnz, chunk_entries):
    """
    Return each tile's stream length, padding added, from the tiles' entry counts (cell blocks x gene blocks).

    The last tile of each cell block gets the block's padding: zeros up to the next multiple of chunk_entries.
    """
    lengths = tile_nnz.astype(np.int64)
    totals = lengths.sum(axis=1)
    lengths[:, -1] += n_blocks(totals, chunk_entries) * chunk_entries - totals
    return lengths

@njit(cache=True)
def _gene_counts(indptr, indices, n_cell_blocks, cell_block, n_genes):
    # CSR stores one cell per row. Count its genes so the next pass can reserve a contiguous
    # range for each gene in the block. Each cell contributes at most once per gene, so a
    # block of at most 255 cells fits in uint8 even when every cell expresses the gene.
    counts = np.zeros((n_cell_blocks, n_genes), dtype=np.uint8)
    for cell in range(len(indptr) - 1):
        b = cell // cell_block
        for k in range(indptr[cell], indptr[cell + 1]):
            counts[b, indices[k]] += 1
    return counts

@njit(cache=True)
def _fill_streams(indptr, indices, data, cell_block, gene_block, counts, tile_start, out_idx, out_data):
    # Starting at each tile's offset, reserve one range per gene. For example, counts [2, 0, 3]
    # at offset 10 give starting positions [10, 12, 12]. The empty gene takes no space.
    n_cell_blocks, n_genes = counts.shape
    cursor = np.empty((n_cell_blocks, n_genes), dtype=np.int64)
    for b in range(n_cell_blocks):
        for g0 in range(0, n_genes, gene_block):
            pos = tile_start[b, g0 // gene_block]
            for g in range(g0, min(g0 + gene_block, n_genes)):
                cursor[b, g] = pos
                pos += counts[b, g]
    # Each cursor now points to its gene's next free slot. Visiting CSR rows in order keeps
    # the local cell indices sorted within each gene without a separate sort.
    for cell in range(len(indptr) - 1):
        b = cell // cell_block
        for k in range(indptr[cell], indptr[cell + 1]):
            p = cursor[b, indices[k]]
            out_idx[p] = cell - b * cell_block
            out_data[p] = data[k]
            cursor[b, indices[k]] = p + 1

def encode_window(indptr, indices, data, n_genes, cell_block, gene_block, chunk_entries):
    """
    Encode CSR rows of counts into csc tiles.

    The rows are a window of at least one stored cell that starts at a cell block boundary, with stored gene
    indices below n_genes (at least one gene), no explicit zeros, and no repeated gene within a row; data must fit
    uint16. The caller checks these: the kernels do not, and would write out of bounds or wrap values.

    :returns: (nnz, tile_lengths, stream_indices, stream_data). nnz[b, g] (uint8) counts gene g's entries in the
        window's cell block b; tile_lengths[b, j] (int64) is tile (b, j)'s stream length with padding; the streams
        hold every tile of the window, cell-block-major, padded as block_aligned_lengths says.
    """
    n_cell_blocks = n_blocks(len(indptr) - 1, cell_block)
    nnz = _gene_counts(indptr, indices, n_cell_blocks, cell_block, n_genes)

    # reduceat sums from each gene block start up to the next, including a short final block.
    # A tile can contain more than 255 entries even though each gene's count fits in uint8.
    tile_nnz = np.add.reduceat(nnz.astype(np.int64), np.arange(0, n_genes, gene_block), axis=1)
    tile_lengths = block_aligned_lengths(tile_nnz, chunk_entries)

    # Flatten in storage order. The cumulative sums are tile ends, so prepend zero and
    # drop the final end to get tile starts. The next cell block starts after any padding.
    tile_start = np.concatenate([[0], np.cumsum(tile_lengths.ravel())[:-1]]).reshape(tile_lengths.shape)
    total = int(tile_lengths.sum())
    stream_idx = np.zeros(total, dtype=np.uint8)
    stream_data = np.zeros(total, dtype=np.uint16)
    _fill_streams(indptr, indices, data, cell_block, gene_block, nnz, tile_start, stream_idx, stream_data)
    return nnz, tile_lengths, stream_idx, stream_data

# These two read kernels release the GIL, so reads on several threads decode in parallel
@njit(cache=True, nogil=True)
def _count_selected(nnz_rows, tile_pos, colmap, gene_block):
    # Entries of the fetched tiles whose gene is selected (colmap >= 0)
    n_genes = nnz_rows.shape[1]
    total = 0
    for i in range(tile_pos.shape[0]):
        for j in range(tile_pos.shape[1]):
            if tile_pos[i, j] < 0:
                continue
            for g in range(j * gene_block, min((j + 1) * gene_block, n_genes)):
                if colmap[g] >= 0:
                    total += nnz_rows[i, g]
    return total

@njit(cache=True, nogil=True)
def _fill_selected(nnz_rows, idx, dat, tile_pos, colmap, row_off, gene_block, rows, cols, values):
    n_genes = nnz_rows.shape[1]
    # p tracks the input position in both fetched streams. n tracks the next output entry
    # across all tiles. Only selected genes advance n.
    n = 0
    for i in range(tile_pos.shape[0]):
        for j in range(tile_pos.shape[1]):
            p = tile_pos[i, j]
            # A negative offset marks a tile the reader skipped entirely.
            if p < 0:
                continue
            for g in range(j * gene_block, min((j + 1) * gene_block, n_genes)):
                count = nnz_rows[i, g]
                c = colmap[g]
                if c >= 0:
                    # idx holds cell numbers within this block. Add its output row offset
                    # and use colmap to place the gene in its assigned output column.
                    for t in range(p, p + count):
                        rows[n] = row_off[i] + idx[t]
                        cols[n] = c
                        values[n] = dat[t]
                        n += 1
                # Even an unselected gene occupies space in a fetched tile. Advance past
                # its entries so the next gene reads its own cells and counts.
                p += count

def decode_entries(nnz_rows, idx, dat, tile_pos, colmap, row_off, gene_block):
    """
    Return the entries of fetched csc tiles whose genes are selected, as (rows, columns, counts).

    :param nnz_rows: nnz_rows[i] holds the per-gene entry counts of the i-th fetched cell block.
    :param idx, dat: the fetched index and count streams.
    :param tile_pos: tile_pos[i, j] is where tile (i, j) starts in idx and dat, or -1 if it was not fetched.
    :param colmap: colmap[stored gene] is its output column, or -1 to skip the gene.
    :param row_off: row_off[i] is the output row of the i-th fetched block's first cell.
    :returns: int64 rows, int32 columns, and uint16 counts, one per entry.
    """
    # Count from metadata first so _fill_selected can fill exactly sized arrays in a
    # single pass over the entry streams. Both passes must skip the same tiles and genes.
    total = _count_selected(nnz_rows, tile_pos, colmap, gene_block)
    rows = np.empty(total, dtype=np.int64)
    cols = np.empty(total, dtype=np.int32)
    values = np.empty(total, dtype=np.uint16)
    _fill_selected(nnz_rows, idx, dat, tile_pos, colmap, row_off, gene_block, rows, cols, values)
    return rows, cols, values
