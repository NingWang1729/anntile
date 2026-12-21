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

# Tests of the stored cell order: the default shuffle, its seed, a given permutation, and file order. Every store
# must still hold exactly its source, with obs, obsm, and X rows in the same stored order.

import os
import warnings
import weakref

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp
import zarr
from conftest import N_CELLS, N_GENES, SMALL, source_adata, source_counts
from test_read import assert_same_anndata
from test_write import decode_store, read_annotation

import anntile
from anntile import spec, tiles
from anntile.shuffle import FileBuckets, bucket_bounds, memory_bytes

TILES = {k: v for k, v in SMALL.items() if k != 'cell_order'}  # SMALL without its file cell order

def stored_cells(path):
    """Return the source position of each stored cell of a store."""
    return read_annotation(path, 'obs')[spec.POSITION_COLUMN].to_numpy()

def test_cells_are_shuffled_by_default_from_seed_0(tmp_path):
    adata = source_adata()
    anntile.write(adata, tmp_path / 's', **TILES)
    expected = np.random.default_rng(0).permutation(N_CELLS)
    np.testing.assert_array_equal(stored_cells(tmp_path / 's'), expected)
    np.testing.assert_array_equal(decode_store(tmp_path / 's'), source_counts()[expected])
    np.testing.assert_array_equal(read_annotation(tmp_path / 's', 'obsm')['X_umap'], adata.obsm['X_umap'][expected])
    assert_same_anndata(anntile.open(tmp_path / 's').to_anndata(), adata)

def test_the_seed_decides_the_order(tmp_path):
    for name, seed in (('a', 5), ('b', 5), ('c', 6)):
        anntile.write(source_adata(), tmp_path / name, seed=seed, **TILES)
    np.testing.assert_array_equal(stored_cells(tmp_path / 'a'), stored_cells(tmp_path / 'b'))
    np.testing.assert_array_equal(decode_store(tmp_path / 'a'), decode_store(tmp_path / 'b'))
    assert not np.array_equal(stored_cells(tmp_path / 'a'), stored_cells(tmp_path / 'c'))

def test_a_given_permutation_is_the_stored_order(tmp_path):
    order = np.random.default_rng(3).permutation(N_CELLS)
    anntile.write(source_adata(), tmp_path / 's', cell_order=order, **TILES)
    np.testing.assert_array_equal(stored_cells(tmp_path / 's'), order)
    np.testing.assert_array_equal(decode_store(tmp_path / 's'), source_counts()[order])

def test_file_order_keeps_the_source_order(tmp_path):
    anntile.write(source_adata(), tmp_path / 's', cell_order='file', **TILES)
    np.testing.assert_array_equal(stored_cells(tmp_path / 's'), np.arange(N_CELLS))

@pytest.mark.parametrize('cell_order', ['file', np.arange(N_CELLS)[::-1]], ids=['file', 'given'])
def test_a_seed_without_a_shuffle_warns(tmp_path, cell_order):
    with pytest.warns(UserWarning, match='seed'):
        anntile.write(source_adata(), tmp_path / 's', cell_order=cell_order, seed=1, **TILES)

def test_the_default_shuffle_does_not_warn(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        # AnnData 0.12 announces its future metadata layout even on a valid write.
        warnings.filterwarnings('ignore', r'^zarr v3 autosharding will be the default in the next minor release\.$',
                                UserWarning)
        anntile.write(source_adata(), tmp_path / 's', seed=2, **TILES)

@pytest.mark.parametrize('bad', [dict(cell_order='random'), dict(cell_order=np.arange(N_CELLS - 1)),
                                 dict(cell_order=np.zeros(N_CELLS, dtype=int)),
                                 dict(cell_order=np.arange(N_CELLS) + 0.0), dict(seed=-1), dict(seed=1.5)], ids=str)
def test_bad_cell_orders_raise_before_anything_is_written(tmp_path, bad):
    with pytest.raises(ValueError, match=next(iter(bad))):
        anntile.write(source_adata(), tmp_path / 's', **TILES, **bad)
    assert os.listdir(tmp_path) == []

def test_a_backed_dense_anndata_in_another_order_names_file_order(tmp_path):
    adata = source_adata()
    adata.X = adata.X.toarray()
    adata.write_h5ad(tmp_path / 'source.h5ad')
    with pytest.raises(NotImplementedError, match="cell_order='file'"):
        anntile.write(ad.read_h5ad(tmp_path / 'source.h5ad', backed='r'), tmp_path / 's', **TILES)
    assert sorted(os.listdir(tmp_path)) == ['source.h5ad']

def backed_source(tmp_path, adata=None, name='source.h5ad'):
    """Return source_adata() (or adata) written to an .h5ad named name and opened backed."""
    (source_adata() if adata is None else adata).write_h5ad(tmp_path / name)
    return ad.read_h5ad(tmp_path / name, backed='r')

def assert_same_stores(path, other):
    """Assert that two stores hold identical X arrays and obs."""
    x, y = (zarr.open_group(p, mode='r')['X'] for p in (path, other))
    for name in spec.X_ARRAY_DTYPES:
        np.testing.assert_array_equal(x[name][:], y[name][:])
    assert read_annotation(path, 'obs').equals(read_annotation(other, 'obs'))

# A budget below two windows of the source, so every bucket holds one window (see test_a_small_budget_...)
SMALL_BUDGET = 10_000

def test_a_small_budget_makes_several_buckets():
    # The out-of-core path writes bucket files only with several buckets; this budget must give them
    counts = source_counts()
    bounds = bucket_bounds(np.count_nonzero(counts, axis=1), np.random.default_rng(0).permutation(N_CELLS),
                           TILES['shard_cells'], SMALL_BUDGET, N_GENES)
    assert len(bounds) - 1 >= 3

@pytest.mark.parametrize('max_memory', [None, SMALL_BUDGET], ids=['one bucket in memory', 'bucket files'])
def test_a_backed_shuffle_writes_the_same_store_as_in_memory(tmp_path, max_memory):
    anntile.write(source_adata(), tmp_path / 'memory', **TILES)
    temp = tmp_path / 'temp'
    temp.mkdir()
    anntile.write(backed_source(tmp_path), tmp_path / 'backed', max_memory=max_memory,
                  temp_dir=temp if max_memory else None, **TILES)
    assert_same_stores(tmp_path / 'backed', tmp_path / 'memory')
    assert_same_anndata(anntile.open(tmp_path / 'backed').to_anndata(), source_adata())
    assert os.listdir(temp) == []

def test_bucket_files_go_inside_the_partial_directory_by_default(tmp_path):
    anntile.write(backed_source(tmp_path), tmp_path / 's', max_memory=SMALL_BUDGET, **TILES)
    assert sorted(os.listdir(tmp_path)) == ['s', 'source.h5ad']
    assert sorted(os.listdir(tmp_path / 's')) == ['X', 'obs', 'obsm', 'uns', 'var', 'varm', 'zarr.json']

def test_a_failure_while_emptying_buckets_removes_every_file(tmp_path, monkeypatch):
    # Fail in pass 2, after the bucket files are written: the third window encoded raises
    encode_window = tiles.encode_window
    calls = []
    def failing_encode_window(*args):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError('disk full')
        return encode_window(*args)
    monkeypatch.setattr(tiles, 'encode_window', failing_encode_window)
    temp = tmp_path / 'temp'
    temp.mkdir()
    with pytest.raises(RuntimeError, match='disk full'):
        anntile.write(backed_source(tmp_path), tmp_path / 's', max_memory=SMALL_BUDGET, temp_dir=temp, **TILES)
    assert os.listdir(temp) == [] and sorted(os.listdir(tmp_path)) == ['source.h5ad', 'temp']

def test_bad_counts_in_a_backed_shuffle_name_the_cell(tmp_path):
    adata = source_adata()
    dense = adata.X.toarray()
    dense[N_CELLS - 2, 3] = 0.5
    adata.X = sp.csr_matrix(dense)
    temp = tmp_path / 'temp'
    temp.mkdir()
    with pytest.raises(ValueError, match=f'cell{N_CELLS - 2}'):
        anntile.write(backed_source(tmp_path, adata), tmp_path / 's', max_memory=SMALL_BUDGET, temp_dir=temp,
                      **TILES)
    assert os.listdir(temp) == [] and sorted(os.listdir(tmp_path)) == ['source.h5ad', 'temp']

def test_a_budget_below_one_window_raises_before_anything_is_written(tmp_path):
    with pytest.raises(ValueError, match='max_memory'):
        anntile.write(backed_source(tmp_path), tmp_path / 's', max_memory=1000, **TILES)
    assert sorted(os.listdir(tmp_path)) == ['source.h5ad']

@pytest.mark.parametrize('max_memory,size', [('1GB', 10 ** 9), ('512MiB', 512 * 2 ** 20), (2e9, 2 * 10 ** 9),
                                             (None, 8 * 10 ** 9)])
def test_max_memory_sizes(max_memory, size):
    assert memory_bytes(max_memory) == size

@pytest.mark.parametrize('bad', [dict(max_memory='lots'), dict(max_memory=-1), dict(max_memory='0GB'),
                                 dict(max_memory='1.2.3GB'), dict(max_memory=float('inf')),
                                 dict(temp_dir='/nonexistent/dir')], ids=str)
def test_bad_shuffle_settings_raise_before_anything_is_written(tmp_path, bad):
    with pytest.raises(ValueError, match=next(iter(bad))):
        anntile.write(source_adata(), tmp_path / 's', **TILES, **bad)
    assert os.listdir(tmp_path) == []

def test_shuffle_settings_without_effect_warn(tmp_path):
    with pytest.warns(UserWarning, match='^max_memory has no effect'):
        anntile.write(source_adata(), tmp_path / 'a', max_memory='1GB', **TILES)
    with pytest.warns(UserWarning, match='^temp_dir has no effect: only a backed'):
        anntile.write(backed_source(tmp_path, name='b.h5ad'), tmp_path / 'b', temp_dir=tmp_path,
                      **{**TILES, 'cell_order': 'file'})
    with pytest.warns(UserWarning, match='temp_dir has no effect'):
        anntile.write(backed_source(tmp_path, name='c.h5ad'), tmp_path / 'c', temp_dir=tmp_path, **TILES)

def test_bucket_files_hold_more_than_65536_genes(tmp_path):
    # Gene indices beyond uint16 take the 4-byte type in bucket files
    n_genes = 70_000
    counts = sp.csr_matrix((np.array([1, 7, 3], dtype=np.uint16), np.array([5, 69_999, 65_536]), np.array([0, 2, 3])),
                           shape=(2, n_genes))
    with FileBuckets(n_genes, tmp_path) as buckets:
        buckets.add(0, np.array([4, 1]), counts)
        stored, got = buckets.take(0)
    np.testing.assert_array_equal(stored, [4, 1])
    assert (got != counts).nnz == 0 and got.shape == counts.shape

def test_argument_checks_come_before_sizing_the_shuffle(tmp_path):
    # A budget below one window would raise while sizing the buckets: the covariate error must come first
    with pytest.raises(ValueError, match='no_such_column'):
        anntile.write(backed_source(tmp_path), tmp_path / 's', covariates='no_such_column', max_memory=1000, **TILES)

def test_a_bucket_is_freed_before_the_next_is_taken(tmp_path, monkeypatch):
    # Only one bucket may be in memory at a time: max_memory sizes one bucket, not two
    take = FileBuckets.take
    taken = []
    def checked_take(self, bucket):
        assert all(ref() is None for ref in taken), 'an earlier bucket is still in memory'
        stored, counts = take(self, bucket)
        taken.append(weakref.ref(counts))
        return stored, counts
    monkeypatch.setattr(FileBuckets, 'take', checked_take)
    anntile.write(backed_source(tmp_path), tmp_path / 's', max_memory=SMALL_BUDGET, **TILES)
    assert len(taken) >= 3
