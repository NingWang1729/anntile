"""
Read an AnnData's X in pieces of rows, in memory or backed.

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

from anntile.counts import canonical_counts

def validate_x(adata):
    """
    Raise ValueError, naming the fix, unless anntile can read X of this AnnData in pieces of rows.

    In memory, X may be dense or sparse; backed, X may be dense or CSR (CSC would be read whole for every piece).
    """
    X = adata.X
    if X is None:
        raise ValueError("the AnnData has no X: anntile stores X, the raw counts")
    if adata.n_obs == 0 or adata.n_vars == 0:
        raise ValueError(f"X is empty ({adata.n_obs} cells x {adata.n_vars} genes): there is nothing to store")
    if adata.isbacked and getattr(X, 'format', None) == 'csc':
        raise ValueError("X of this backed AnnData is CSC, which can only be read whole: write the file with CSR X, "
                         "or load the AnnData into memory first")
    dtype = np.dtype(X.dtype)
    if not (np.issubdtype(dtype, np.integer) or np.issubdtype(dtype, np.floating) or dtype == bool):
        raise ValueError(f"X has dtype {dtype}: anntile stores raw counts (integers, or floats holding whole numbers)")

def row_readable(adata):
    """
    Return X in a form that reads a range of rows quickly.

    An in-memory sparse X that is not CSR is converted to CSR once (a copy: its memory is used twice meanwhile).
    """
    X = adata.X
    if not adata.isbacked and sp.issparse(X) and X.format != 'csr':
        return sp.csr_matrix(X)
    return X

def stored_windows(adata, stored_cells, is_file_order, window):
    """
    Yield (first stored cell, canonical counts) for each window of `window` stored cells, in stored order.

    In file order X is read in row ranges, in memory or backed. Any other order gathers each window's rows from an
    in-memory X. Counts come back with source gene columns, checked as canonical_counts checks them.
    """
    X = row_readable(adata)
    for start in range(0, adata.n_obs, window):
        stop = min(start + window, adata.n_obs)
        rows = stored_cells[start:stop]
        piece = X[start:stop] if is_file_order else X[rows]
        yield start, canonical_counts(piece, adata.obs_names[rows])
