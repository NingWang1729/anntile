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

def source_matrix(adata):
    """Return the unsliced matrix and its view selectors without evaluating a backed view's X."""
    if adata.isbacked and adata.is_view:
        # AnnData resolves view indices against the original object. It has no public
        # accessor for these selectors, so keep the dependency on its internals here.
        # AnnData 0.13 wraps array selectors in IndexManager. Use its NumPy
        # conversion for both axes, keeping slices lazy even for large inputs.
        cells, genes = (idx if isinstance(idx, slice) else np.asarray(idx)
                        for idx in (adata._oidx, adata._vidx))
        return adata._adata_ref.X, cells, genes
    return adata.X, slice(None), slice(None)

def validate_x(adata):
    """
    Raise ValueError, naming the fix, unless anntile can read X of this AnnData in pieces of rows.

    In memory, X may be dense or sparse; backed, X may be dense or CSR (CSC would be read whole for every piece).
    """
    X, _, _ = source_matrix(adata)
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

def stored_windows(adata, window, stored_cells=None):
    """Read rows in input order for the shuffle pass, or directly in the requested storage order."""
    X, cells, genes = source_matrix(adata)
    backed_view = adata.isbacked and adata.is_view
    if backed_view:
        # Resolve masks and negative indices once, using only axis-sized metadata.
        if isinstance(cells, slice):
            cells = range(*cells.indices(X.shape[0]))
        elif cells.dtype == bool:
            cells = np.flatnonzero(cells)
        else:
            cells = np.where(cells < 0, cells + X.shape[0], cells)
    elif not adata.isbacked and sp.issparse(X) and X.format != 'csr':
        X = sp.csr_matrix(X)

    for start in range(0, adata.n_obs, window):
        stop = min(start + window, adata.n_obs)
        rows = slice(start, stop) if stored_cells is None else stored_cells[start:stop]
        if backed_view:
            # HDF5 needs increasing, unique row indices. Read all columns of just
            # these rows first. Indexing a backed CSR by arbitrary genes can load
            # the whole matrix. Restore repeated rows and view order in memory.
            selected = cells[rows]
            if isinstance(selected, range) and selected.step == 1:
                piece = X[selected.start:selected.stop, :][:, genes]
            else:
                unique, restore = np.unique(selected, return_inverse=True)
                piece = X[unique, :][:, genes][restore]
        else:
            piece = X[rows]
        yield start, canonical_counts(piece, adata.obs_names[rows])
