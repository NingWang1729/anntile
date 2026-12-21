"""
Turn pieces of an AnnData's X into the canonical counts a store holds.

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

MAX_COUNT = np.iinfo(np.uint16).max  # Counts are stored as uint16

def canonical_counts(piece, cell_names):
    """
    Return a piece of X as CSR uint16 counts with sorted gene indices, repeated entries summed, and no stored zeros.

    :param piece: rows of X, dense or sparse.
    :param cell_names: the obs names of the piece's rows, to name a bad cell.
    :raises ValueError: if a value is not finite, not a whole number, negative, or above 65535 (raw counts only).
    """
    m = sp.csr_matrix(piece)
    # Sort first so unsorted rows with unique genes need no wider count buffer.
    m.sort_indices()
    if not m.has_canonical_format:
        # SciPy sums in the input dtype. Check entries before casting and totals before storage.
        validate_count_values(m, cell_names)
        m.data = m.data.astype(np.int64, copy=False)
        m.sum_duplicates()
    m.eliminate_zeros()
    validate_count_values(m, cell_names)
    return sp.csr_matrix((m.data.astype(np.uint16), m.indices, m.indptr), shape=m.shape)

def validate_count_values(m, cell_names):
    """Raise ValueError naming the first cell of CSR m with a value that is not a uint16 raw count."""
    data = m.data
    bad = ~np.isfinite(data) | (data < 0) | (data > MAX_COUNT)
    if np.issubdtype(data.dtype, np.floating):
        bad |= data != np.floor(np.where(np.isfinite(data), data, 0))
    if not bad.any():
        return

    # Row of the first bad entry: the last row whose first entry is at or before it
    k = int(np.argmax(bad))
    row = int(np.searchsorted(m.indptr, k, side='right')) - 1
    raise ValueError(f"X holds {data[k]!r} for cell {cell_names[row]!r}: anntile stores raw counts, whole numbers from "
                     f"0 to {MAX_COUNT}; pass an AnnData whose X holds the raw counts")
