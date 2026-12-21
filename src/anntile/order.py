"""
The stored order of cells and genes.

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
import pandas as pd

CELL_ORDERS = ('shuffle', 'file')
DEFAULT_SEED = 0  # Seed of the shuffle when none is given, so writing the same AnnData twice gives the same store

def rows_of(value, rows):
    """Return these rows of an array or data frame, in this order."""
    return value.iloc[rows] if hasattr(value, 'iloc') else value[rows]

def select_obsp(graphs, cells):
    """Keep both endpoints of each edge in the requested cell order, including repeats."""
    if cells is None:
        return graphs
    # Paired indices would pick only the diagonal. The outer index selects a
    # square submatrix without densifying sparse graphs.
    index = np.ix_(cells, cells)
    return {key: graph[index] for key, graph in graphs.items()}

def selector_array(values, name, error=ValueError):
    """Reject mixed Python sequences before NumPy turns booleans into positions or positions into names."""
    array = np.asarray(values)
    if not isinstance(values, (list, tuple)) or not values:
        return array
    if array.dtype.kind in 'iu' and any(isinstance(v, (bool, np.bool_)) for v in values):
        raise error(f"{name} cannot mix booleans and positions")
    if array.dtype.kind in 'US' and not all(isinstance(v, (str, bytes)) for v in values):
        raise error(f"{name} cannot mix names and positions")
    return array

def canonical_gene_order(var_names, gene_order):
    """
    Return the source position of each stored gene, and how many genes the caller listed.

    :param var_names: the source's var names.
    :param gene_order: None for file order, or genes to store first, as var names (one name or a list) or as
        integer positions, each at most once. Genes not listed follow in file order.
    :returns: (int64 permutation of all genes, number of listed genes or None for file order).
    :raises ValueError: for unknown, repeated, or out-of-range genes.
    """
    n_genes = len(var_names)
    if gene_order is None:
        return np.arange(n_genes, dtype=np.int64), None
    listed = listed_positions(var_names, gene_order)
    rest = np.setdiff1d(np.arange(n_genes, dtype=np.int64), listed)
    return np.concatenate([listed, rest]), len(listed)

def listed_positions(var_names, gene_order):
    """Return the source positions of the genes in gene_order (names or integer positions), checked."""
    if isinstance(gene_order, str):
        gene_order = [gene_order]
    if not isinstance(gene_order, np.ndarray):
        gene_order = list(gene_order)
    values = selector_array(gene_order, "gene_order")
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("gene_order must be a non-empty list of var names or positions, or None for file order")
    if values.dtype.kind in 'fcb':
        raise ValueError(f"gene_order positions must be integers, got dtype {values.dtype}")
    if np.issubdtype(values.dtype, np.integer):
        positions = values.astype(np.int64)
        if positions.min() < 0 or positions.max() >= len(var_names):
            raise ValueError(f"gene_order holds positions outside 0 to {len(var_names) - 1}")
    else:
        index = pd.Index(var_names)
        positions = index.get_indexer(values).astype(np.int64)
        if (positions < 0).any():
            raise ValueError(f"gene_order names genes that are not in var_names, e.g. {values[positions < 0][0]!r}")
    if len(np.unique(positions)) < len(positions):
        raise ValueError("gene_order lists a gene more than once")
    return positions

def canonical_cell_order(n_cells, cell_order, seed):
    """
    Return the source position of each stored cell, and the description of the order the store records.

    :param cell_order: 'shuffle' (a random permutation drawn from seed), 'file', or a permutation of all source
        positions.
    :param seed: the shuffle's seed, a non-negative integer, or None for DEFAULT_SEED.
    :returns: (int64 permutation of range(n_cells), description dict).
    :raises ValueError: for an unknown order name, a bad seed, or an array that is not a permutation.
    """
    if isinstance(cell_order, str):
        if cell_order not in CELL_ORDERS:
            raise ValueError(f"cell_order must be one of {CELL_ORDERS} or a permutation of the cells, got "
                             f"{cell_order!r}")
        if cell_order == 'file':
            return np.arange(n_cells, dtype=np.int64), {'kind': 'file'}
        seed = DEFAULT_SEED if seed is None else seed
        if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool) or seed < 0:
            raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
        return np.random.default_rng(seed).permutation(n_cells).astype(np.int64), {'kind': 'shuffle', 'seed': int(seed)}
    return checked_permutation(cell_order, n_cells), {'kind': 'given'}

def checked_permutation(positions, n):
    """Return positions as int64; raise ValueError unless they hold every integer of range(n) exactly once."""
    positions = selector_array(positions, "cell_order")
    if positions.ndim != 1 or len(positions) != n or not np.issubdtype(positions.dtype, np.integer):
        raise ValueError(f"cell_order must be 'shuffle', 'file', or a 1-D integer permutation of the {n} cells")
    positions = positions.astype(np.int64)
    if positions.min() < 0 or positions.max() >= n or len(np.unique(positions)) < n:
        raise ValueError(f"cell_order must hold every cell position from 0 to {n - 1} exactly once")
    return positions
