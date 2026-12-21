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

# Tests of anntile.write: the store's X decodes to the source counts (read here with zarr-python alone, as any reader
# of the format would), its arrays have the layout the format specifies, annotations are in stored order, and bad
# arguments or counts raise before or without leaving anything behind.

import os
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import zarr
from conftest import N_CELLS, N_GENES, SMALL, source_adata, source_counts

import anntile
from anntile import spec, tiles

def decode_store(path):
    """Return a store's X as dense counts in stored order, read with zarr-python and the tile decoder."""
    root = zarr.open_group(path, mode='r')
    attrs = root.attrs[spec.ATTRS_KEY]
    x = root['X']
    nnz, offsets = x['nnz'][:], x['tile_offsets'][:]
    n_cells, n_genes = attrs['shape']
    colmap = np.arange(n_genes, dtype=np.int32)
    row_off = np.arange(len(nnz), dtype=np.int64) * attrs['cell_block']
    rows, cols, values = tiles.decode_entries(nnz, x['indices'][:], x['data'][:], offsets[:, :-1], colmap, row_off,
                                              attrs['gene_block'])
    return sp.coo_matrix((values, (rows, cols)), shape=(n_cells, n_genes)).toarray()

def read_annotation(path, name):
    """Return an annotation of a store, read with anndata."""
    return ad.io.read_elem(zarr.open_group(path, mode='r')[name])

def backed(adata, tmp_path, name='source.h5ad'):
    """Return the AnnData written to an .h5ad and opened backed."""
    adata.write_h5ad(tmp_path / name)
    return ad.read_h5ad(tmp_path / name, backed='r')

def with_x(adata, X):
    """Return a copy of the AnnData with another X."""
    out = adata.copy()
    out.X = X
    return out

INPUTS = {
    'csr float32': lambda a, tmp: a,
    'csc': lambda a, tmp: with_x(a, sp.csc_matrix(a.X)),
    'dense int64': lambda a, tmp: with_x(a, a.X.toarray().astype(np.int64)),
    'csr_array uint16': lambda a, tmp: with_x(a, sp.csr_array(a.X.astype(np.uint16))),
    'backed csr': lambda a, tmp: backed(a, tmp),
    'backed dense': lambda a, tmp: backed(with_x(a, a.X.toarray()), tmp),
}

@pytest.mark.parametrize('kind', sorted(INPUTS))
def test_stored_counts_equal_the_source(tmp_path, kind):
    adata = INPUTS[kind](source_adata(), tmp_path)
    anntile.write(adata, tmp_path / 's.anntile', **SMALL)
    np.testing.assert_array_equal(decode_store(tmp_path / 's.anntile'), source_counts())

@pytest.mark.parametrize('gene_order', [np.arange(N_GENES)[::-1], ['gene30', 'gene2', 'gene21'], [36, 0]])
def test_stored_genes_follow_gene_order(tmp_path, gene_order):
    anntile.write(source_adata(), tmp_path / 's', gene_order=gene_order, **SMALL)
    positions = read_annotation(tmp_path / 's', 'var')[spec.POSITION_COLUMN].to_numpy()

    # Listed genes come first, in the order given, then the rest in file order
    listed = [int(g.removeprefix('gene')) if isinstance(g, str) else int(g) for g in gene_order]
    expected = np.array(listed + [g for g in range(N_GENES) if g not in listed])
    np.testing.assert_array_equal(positions, expected)
    np.testing.assert_array_equal(decode_store(tmp_path / 's'), source_counts()[:, expected])
    description = zarr.open_group(tmp_path / 's', mode='r').attrs[spec.ATTRS_KEY]
    assert description['gene_order'] == {'kind': 'given', 'n_listed': len(listed)}

def test_annotations_are_stored_in_stored_order(tmp_path):
    adata = source_adata()
    gene_order = ['gene5', 'gene1']
    anntile.write(adata, tmp_path / 's', gene_order=gene_order, **SMALL)
    stored_genes = np.concatenate([[5, 1], [g for g in range(N_GENES) if g not in (5, 1)]])

    obs = read_annotation(tmp_path / 's', 'obs')
    np.testing.assert_array_equal(obs[spec.POSITION_COLUMN], np.arange(N_CELLS))
    assert obs.drop(columns=spec.POSITION_COLUMN).equals(adata.obs)
    var = read_annotation(tmp_path / 's', 'var')
    assert var.drop(columns=spec.POSITION_COLUMN).equals(adata.var.iloc[stored_genes])
    np.testing.assert_array_equal(read_annotation(tmp_path / 's', 'varm')['loadings'],
                                  adata.varm['loadings'][stored_genes])
    obsm = read_annotation(tmp_path / 's', 'obsm')
    np.testing.assert_array_equal(obsm['X_umap'], adata.obsm['X_umap'])
    assert obsm['coords'].equals(adata.obsm['coords'])
    assert read_annotation(tmp_path / 's', 'uns') == {'note': {'kind': 'test'}}

def test_the_description_records_the_store(tmp_path):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    description = zarr.open_group(tmp_path / 's', mode='r').attrs[spec.ATTRS_KEY]
    assert description['shape'] == [N_CELLS, N_GENES]
    assert description['nnz'] == np.count_nonzero(source_counts())
    assert description['cell_order'] == {'kind': 'file'} and description['gene_order'] == {'kind': 'file'}
    assert [description[k] for k in ('cell_block', 'gene_block', 'shard_cells', 'chunk_entries')] == [8, 16, 32, 64]
    spec.validate_format(zarr.open_group(tmp_path / 's', mode='r'))

def test_x_arrays_have_the_layout_native_readers_expect(tmp_path):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    x = zarr.open_group(tmp_path / 's', mode='r')['X']
    for name in spec.SHARDED_X_ARRAYS:
        (sharding,) = x[name].metadata.to_dict()['codecs']
        conf = sharding['configuration']
        assert sharding['name'] == 'sharding_indexed'
        assert conf['index_location'] == spec.SHARD_INDEX_LOCATION
        assert tuple(c['name'] for c in conf['index_codecs']) == spec.SHARD_INDEX_CODECS
        assert tuple(c['name'] for c in conf['codecs']) == spec.INNER_CODECS
        bytes_codec, zstd = conf['codecs']
        # zarr leaves the endianness out for one-byte dtypes
        assert bytes_codec.get('configuration', {}).get('endian', 'little') == 'little'
        assert zstd['configuration'] == {'level': spec.ZSTD_LEVEL, 'checksum': False}
        assert str(x[name].dtype) == spec.X_ARRAY_DTYPES[name]
    assert x['nnz'].chunks == (1, 16) and x['nnz'].shards == (4, 48)
    assert x['indices'].chunks == (64,) and x['indices'].shards == (128,)

    # The streams span several shard files, and every cell block starts on a chunk boundary
    assert len(os.listdir(tmp_path / 's' / 'X' / 'data' / 'c')) > 2
    assert np.all(x['tile_offsets'][:, 0] % 64 == 0)
    assert x['tile_offsets'][-1, -1] == x['data'].shape[0]

def test_default_streams_have_8192_entry_chunks_in_shards_of_8192_chunks(tmp_path):
    anntile.write(source_adata(), tmp_path / 's')
    root = zarr.open_group(tmp_path / 's', mode='r')
    assert root.attrs[spec.ATTRS_KEY]['chunk_entries'] == 8192
    for name in ('indices', 'data'):
        assert root['X'][name].chunks == (8192,) and root['X'][name].shards == (8192 * 8192,)

BAD_SETTINGS = [dict(cell_block=0), dict(cell_block=256), dict(cell_block=8, shard_cells=36), dict(chunk_entries=0),
                dict(gene_block=2.5), dict(stream_shard_chunks=-1), dict(gene_order=['nope']),
                dict(gene_order=[True, 2]), dict(gene_order=[1, 1]), dict(gene_order=[N_GENES]), dict(gene_order=[]),
                dict(gene_order=[1.0, 2.0]), dict(gene_order='nope')]

@pytest.mark.parametrize('bad', BAD_SETTINGS, ids=str)
def test_bad_settings_raise_before_anything_is_written(tmp_path, bad):
    with pytest.raises(ValueError, match=next(iter(bad))):
        anntile.write(source_adata(), tmp_path / 's', **{**SMALL, **bad})
    assert os.listdir(tmp_path) == []

def test_gene_names_need_unique_var_names(tmp_path):
    adata = source_adata()
    adata.var_names = ['g'] * N_GENES
    with pytest.raises(pd.errors.InvalidIndexError):
        anntile.write(adata, tmp_path / 's', gene_order=['g'], **SMALL)
    assert os.listdir(tmp_path) == []

@pytest.mark.parametrize('frame', ['obs', 'var'])
def test_an_existing_position_column_raises(tmp_path, frame):
    adata = source_adata()
    getattr(adata, frame)[spec.POSITION_COLUMN] = 0
    with pytest.raises(ValueError, match=spec.POSITION_COLUMN):
        anntile.write(adata, tmp_path / 's', **SMALL)
    assert os.listdir(tmp_path) == []

def test_x_that_cannot_be_read_in_pieces_raises(tmp_path):
    adata = backed(with_x(source_adata(), sp.csc_matrix(source_adata().X)), tmp_path)
    with pytest.raises(ValueError, match='CSC'):
        anntile.write(adata, tmp_path / 's', **SMALL)
    with pytest.raises(ValueError, match='no X'):
        anntile.write(ad.AnnData(obs=source_adata().obs), tmp_path / 's', **SMALL)
    with pytest.raises(ValueError, match='empty'):
        anntile.write(source_adata()[:0].copy(), tmp_path / 's', **SMALL)
    assert sorted(os.listdir(tmp_path)) == ['source.h5ad']

def test_an_existing_store_or_partial_directory_raises(tmp_path):
    (tmp_path / 's').mkdir()
    with pytest.raises(ValueError, match='already exists'):
        anntile.write(source_adata(), tmp_path / 's', **SMALL)
    (tmp_path / 't.partial').mkdir()
    with pytest.raises(ValueError, match='t.partial'):
        anntile.write(source_adata(), tmp_path / 't', **SMALL)

@pytest.mark.parametrize('value', [0.5, -1, 65536, np.nan, np.inf])
def test_counts_that_are_not_raw_counts_name_the_cell(tmp_path, value):
    # The bad value sits in the last piece of X, so the write fails after storing earlier pieces
    dense = source_counts().astype(np.float64)
    dense[N_CELLS - 3, 4] = value
    adata = with_x(source_adata(), sp.csr_matrix(dense))
    with pytest.raises(ValueError, match=f'cell{N_CELLS - 3}'):
        anntile.write(adata, tmp_path / 's', **SMALL)

    # A failed write leaves neither a store nor its partial directory
    assert os.listdir(tmp_path) == []

def test_elements_that_are_not_stored_warn(tmp_path):
    adata = source_adata()
    adata.layers['counts'] = adata.X.copy()
    adata.varp['distances'] = sp.identity(N_GENES, format='csr')
    with pytest.warns(UserWarning, match='layers, varp'):
        anntile.write(adata, tmp_path / 's', **SMALL)

def test_an_anndata_with_only_stored_elements_writes_without_warnings(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        # AnnData 0.12 announces its future metadata layout even on a valid write.
        warnings.filterwarnings('ignore', r'^zarr v3 autosharding will be the default in the next minor release\.$',
                                UserWarning)
        anntile.write(source_adata(), tmp_path / 's', **SMALL)

def test_per_gene_counts_and_tile_offsets_follow_the_source(tmp_path):
    # Checked against the source directly, not through the package's tile decoder
    gene_order = np.random.default_rng(4).permutation(N_GENES)
    anntile.write(source_adata(), tmp_path / 's', gene_order=gene_order, **SMALL)
    x = zarr.open_group(tmp_path / 's', mode='r')['X']
    nnz, offsets = x['nnz'][:], x['tile_offsets'][:]
    present = (source_counts()[:, gene_order] > 0).astype(np.int64)
    np.testing.assert_array_equal(nnz, np.add.reduceat(present, np.arange(0, N_CELLS, 8), axis=0))

    # Tiles end to end from 0; every tile but a block's last is exactly its genes' entries; padding under a chunk
    tile_entries = np.add.reduceat(nnz.astype(np.int64), np.arange(0, N_GENES, 16), axis=1)
    assert offsets[0, 0] == 0
    np.testing.assert_array_equal(offsets[1:, 0], offsets[:-1, -1])
    np.testing.assert_array_equal(np.diff(offsets[:, :-1], axis=1), tile_entries[:, :-1])
    padding = offsets[:, -1] - offsets[:, -2] - tile_entries[:, -1]
    assert np.all((padding >= 0) & (padding < 64))

@pytest.mark.parametrize('dtype, values, total', [
    (np.uint8, [200, 100], 300),
    (np.int8, [100, 100], 200),
    (np.uint16, [65534, 1], 65535),
    (np.bool_, [True, True], 2),
])
def test_duplicate_entries_sum_without_wrapping(tmp_path, dtype, values, total):
    # The same gene appears on both sides of a different gene in the second cell.
    data = np.array([values[0], 1, values[1]], dtype=dtype)
    x = sp.csr_matrix((data, [1, 0, 1], [0, 0, 3]), shape=(2, 2))
    adata = ad.AnnData(x)
    original = x.copy()
    anntile.write(adata, tmp_path / 's', **SMALL)
    np.testing.assert_array_equal(decode_store(tmp_path / 's'), [[0, 0], [1, total]])
    for name in ('data', 'indices', 'indptr'):
        np.testing.assert_array_equal(getattr(x, name), getattr(original, name))

@pytest.mark.parametrize('kind, dtype', [('csr', np.uint16), ('csc', np.uint16), ('backed', np.uint16),
                                         ('csr', np.uint64)])
def test_duplicate_overflow_reports_cell(tmp_path, kind, dtype):
    data = np.array([np.iinfo(dtype).max, 1], dtype=dtype)
    x = sp.csr_matrix((data, [1, 1], [0, 0, 2]), shape=(2, 2))
    adata = ad.AnnData(x.T if kind == 'csc' else x)
    adata.obs_names = ['first', 'overflow']
    if kind == 'backed':
        adata = backed(adata, tmp_path)
    with pytest.raises(ValueError, match="cell 'overflow'"):
        anntile.write(adata, tmp_path / 's', **(SMALL | dict(cell_order='shuffle')))
    assert not (tmp_path / 's').exists()
    assert not (tmp_path / 's.partial').exists()

def test_the_source_anndata_is_unchanged(tmp_path):
    # Unsorted gene indices and an explicit zero: canonical counts must not be made in place
    adata = source_adata()
    adata.X.data[0] = 0
    adata.X.indices[:2] = adata.X.indices[:2][::-1].copy()
    X = adata.X.copy()
    anntile.write(adata, tmp_path / 's', **SMALL)
    for name in ('data', 'indices', 'indptr'):
        np.testing.assert_array_equal(getattr(adata.X, name), getattr(X, name))

def test_a_trailing_separator_in_the_path(tmp_path):
    anntile.write(source_adata(), str(tmp_path / 's') + os.sep, **SMALL)
    assert sorted(os.listdir(tmp_path)) == ['s']
    np.testing.assert_array_equal(decode_store(tmp_path / 's'), source_counts())

def test_a_missing_parent_directory_raises(tmp_path):
    with pytest.raises(ValueError, match='create it first'):
        anntile.write(source_adata(), tmp_path / 'missing' / 's', **SMALL)
    assert os.listdir(tmp_path) == []

def test_a_store_of_one_cell(tmp_path):
    adata = source_adata()[:1].copy()
    anntile.write(adata, tmp_path / 's', **SMALL)
    np.testing.assert_array_equal(decode_store(tmp_path / 's'), source_counts()[:1])

def test_covariates_are_recorded_by_name(tmp_path):
    anntile.write(source_adata(), tmp_path / 's', covariates=['batch', 'depth', 'donor'], **SMALL)
    description = zarr.open_group(tmp_path / 's', mode='r').attrs[spec.ATTRS_KEY]
    assert description['covariates'] == ['batch', 'depth', 'donor']
    anntile.write(source_adata(), tmp_path / 't', covariates='batch', **SMALL)
    assert zarr.open_group(tmp_path / 't', mode='r').attrs[spec.ATTRS_KEY]['covariates'] == ['batch']

@pytest.mark.parametrize('covariates,match', [(['nope'], 'nope'), (['batch', 'batch'], 'more than once'),
                                              (['label'], "astype\\('category'\\)"), ([0], 'strings')])
def test_bad_covariates_raise_before_anything_is_written(tmp_path, covariates, match):
    adata = source_adata()
    adata.obs['label'] = [f'type{i % 3}' for i in range(N_CELLS)]
    with pytest.raises(ValueError, match=match):
        anntile.write(adata, tmp_path / 's', covariates=covariates, **SMALL)
    assert os.listdir(tmp_path) == []

@pytest.mark.parametrize('values', [[-1, 2], [0.5, 0.5]])
def test_duplicate_entries_cannot_hide_invalid_counts(tmp_path, values):
    x = sp.csr_matrix((values, [0, 0], [0, 2]), shape=(1, 1))
    with pytest.raises(ValueError, match='raw counts'):
        anntile.write(ad.AnnData(x), tmp_path / 's', **SMALL)

@pytest.mark.parametrize('extra', [0, 2])
def test_stream_flush_retains_only_unwritten_values(tmp_path, extra):
    root = zarr.open_group(tmp_path / 's', mode='w', zarr_format=3)
    stream = anntile.writer.StreamWriter(anntile.writer.create_stream(root, 'data', 4, 2))
    values = np.arange(stream.shard_len + extra, dtype=np.uint16)
    stream.append(values[:3])
    stream.append(values[3:])
    assert stream.n_pending == extra
    assert len(stream.pending) == int(extra > 0)
    if extra:
        assert stream.pending[0].flags.owndata
    stream.close()
    assert not stream.pending
    np.testing.assert_array_equal(stream.array[:], values)

@pytest.mark.parametrize('dense, order', [(False, 'file'), (False, 'shuffle'), (True, 'file')])
def test_backed_view_windows(tmp_path, monkeypatch, dense, order):
    """A large selection must never become a single read, even for noncontiguous genes."""
    source = source_adata()
    if dense:
        source.X = source.X.toarray()
    disk = backed(source, tmp_path)
    try:
        rows = np.random.default_rng(42).permutation(N_CELLS)[:105]
        rows[[1, 64]] = rows[0]
        genes = [7, 2, 16, 0, 7]
        view = disk[rows, genes]
        expected = source[rows, genes]
        matrix = disk.X
        read = type(matrix).__getitem__
        sizes = []

        def check_window(self, key):
            if not dense or self.name == '/X':
                selection = key[0] if isinstance(key, tuple) else key
                size = np.size(np.arange(N_CELLS)[selection])
                assert size <= SMALL['shard_cells']
                sizes.append(size)
            return read(self, key)

        monkeypatch.setattr(type(matrix), '__getitem__', check_window)
        anntile.write(view, tmp_path / 's', **{**SMALL, 'cell_order': order})
        assert sum(sizes) >= len(np.unique(rows))
        result = anntile.open(tmp_path / 's').to_anndata()
        np.testing.assert_array_equal(result.X.toarray(), expected.X if dense else expected.X.toarray())
        assert result.obs_names.equals(expected.obs_names)
        assert result.var_names.equals(expected.var_names)
        np.testing.assert_array_equal(result.obsm['coords'], expected.obsm['coords'])
        np.testing.assert_array_equal(result.varm['loadings'], expected.varm['loadings'])
    finally:
        disk.file.close()

def test_backed_view_shuffle_budget(tmp_path):
    """A bucket can hold 32 rows of one gene but would overflow if charged for the parent CSR."""
    source = source_adata()
    disk = backed(source, tmp_path)
    try:
        anntile.write(disk[3:119, :1], tmp_path / 's', max_memory=2300, seed=42,
                      **{**SMALL, 'cell_order': 'shuffle'})
        result = anntile.open(tmp_path / 's').to_anndata()
        np.testing.assert_array_equal(result.X.toarray(), source.X[3:119, :1].toarray())
    finally:
        disk.file.close()

@pytest.mark.parametrize('order', ['shuffle', 'file'])
def test_obsp_round_trip(tmp_path, order):
    adata = source_adata()
    scores = np.arange(N_CELLS ** 2).reshape(N_CELLS, N_CELLS)
    edges = sp.diags(np.arange(1, N_CELLS), 1, format='csr', dtype=np.float32)
    adata.obsp['scores'] = scores
    adata.obsp['edges'] = edges
    path = tmp_path / 's'
    anntile.write(adata, path, **(SMALL | dict(cell_order=order)))
    cells = read_annotation(path, 'obs')[spec.POSITION_COLUMN].to_numpy()
    stored = read_annotation(path, 'obsp')
    np.testing.assert_array_equal(stored['scores'], scores[cells][:, cells])
    for mode in ('backed', 'cpu'):
        tiles = anntile.open(path, mode=mode)
        np.testing.assert_array_equal(tiles.obsp['scores'], scores)
        assert sp.issparse(tiles.obsp['edges'])
        np.testing.assert_array_equal(tiles.obsp['edges'].toarray(), edges.toarray())
