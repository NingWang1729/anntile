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

# Shared test data: a small AnnData of raw counts with the edge cases a store must handle, and small store settings.
# Also checks, before any test runs, that the native library under test was built from this tree's sources.

import hashlib
import importlib.util
import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from anntile import _native

# A pure-Python build (ANNTILE_NATIVE=OFF, as for the build itself) has no native library: its tests are skipped
IS_NATIVE_BUILD = os.environ.get('ANNTILE_NATIVE', 'ON').upper() != 'OFF'
needs_native = pytest.mark.skipif(not IS_NATIVE_BUILD, reason='a pure-Python build (ANNTILE_NATIVE=OFF)')

NATIVE_SOURCES = Path(__file__).resolve().parents[1] / 'csrc'
NATIVE_SUFFIXES = ('.h', '.cpp', '.cu', '.map')  # The files CMakeLists.txt hashes

N_CELLS, N_GENES = 150, 37

# Tests of the triton backend need Triton (which torch ships on Linux)
needs_triton = pytest.mark.skipif(importlib.util.find_spec('triton') is None, reason='needs Triton')

GPU_BACKENDS = ['native', 'python', pytest.param('triton', marks=needs_triton)]

def gpu_source(backend):
    """Return the GPU source class for cross-backend tests."""
    if backend == 'python':
        from anntile._python_gpu import PythonGpuSource

        return PythonGpuSource
    if backend == 'triton':
        from anntile._triton_source import TritonGpuSource

        return TritonGpuSource
    from anntile._gpu_producer import NativeGpuSource

    return NativeGpuSource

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

def native_source_hash(folder):
    """Return the hash CMakeLists.txt compiles into the library: SHA-256 of "<name>:<SHA-256>\n" lines, by name."""
    sources = sorted((path for path in folder.iterdir() if path.suffix in NATIVE_SUFFIXES), key=lambda p: p.name)
    lines = ''.join(f'{path.name}:{hashlib.sha256(path.read_bytes()).hexdigest()}\n' for path in sources)
    return hashlib.sha256(lines.encode()).hexdigest()

def installed_build_ids():
    """Return the source hash of every installed native library (the GPU library's only if it was built)."""
    ids = [_native.build_id()]
    if (_native.LIB_DIR / _native.GPU_LIBRARY).exists():
        ids.append(_native.build_id(_native.gpu_library()))
    return ids

def pytest_sessionstart(session):
    """Stop the run if a native library is missing or was built from other sources than this tree's."""
    if not IS_NATIVE_BUILD or not NATIVE_SOURCES.is_dir():
        return
    try:
        built = installed_build_ids()
    except _native.NativeLibraryMissing as err:
        pytest.exit(f"{err}. Build and install this tree (uv pip install .), or set ANNTILE_NATIVE=OFF to test a "
                    "pure-Python build", returncode=1)
    if any(b != native_source_hash(NATIVE_SOURCES) for b in built):
        pytest.exit("an installed native library was built from other sources than this tree's csrc/: rebuild "
                    "and reinstall it (uv pip install .)", returncode=1)
