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

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

N_CELLS, N_GENES = 150, 37

# Small tiles so that tiny data spans several cell blocks, gene blocks, cell shards, and stream shards; cells in file
# order, so stored cells are source cells (test_shuffle.py tests the other orders)
SMALL = dict(cell_block=8, gene_block=16, shard_cells=32, chunk_entries=64, stream_shard_chunks=2, cell_order='file')

def source_counts(seed=0):
    """
    Return dense raw counts (int64) with all-zero cells covering whole cell blocks, an all-zero gene band, the largest
    uint16 count, and partial last cell and gene blocks under SMALL.
    """
    rng = np.random.default_rng(seed)
    dense = (rng.random((N_CELLS, N_GENES)) < 0.3) * rng.integers(1, 300, (N_CELLS, N_GENES))
    dense[rng.random((N_CELLS, N_GENES)) < 0.01] = 65535
    dense[16:40] = 0
    dense[:, 20:24] = 0
    return dense

def source_adata(seed=0):
    """Return an in-memory AnnData of source_counts (CSR float32) with obs, var, uns, obsm, and varm."""
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame({'batch': pd.Categorical(rng.choice(['a', 'b', 'c'], N_CELLS)),
                        'depth': rng.random(N_CELLS).astype(np.float32),
                        'donor': rng.integers(0, 5, N_CELLS)},
                       index=[f'cell{i}' for i in range(N_CELLS)])
    var = pd.DataFrame({'symbol': [f'G{i}' for i in range(N_GENES)]}, index=[f'gene{i}' for i in range(N_GENES)])
    adata = ad.AnnData(sp.csr_matrix(source_counts(seed).astype(np.float32)), obs=obs, var=var)
    adata.uns['note'] = {'kind': 'test'}
    adata.obsm['X_umap'] = rng.random((N_CELLS, 2))
    adata.obsm['coords'] = pd.DataFrame({'x': np.arange(N_CELLS)}, index=adata.obs_names)
    adata.varm['loadings'] = rng.random((N_GENES, 3))
    return adata
