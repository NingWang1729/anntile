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

# Round-trip tests against anndata: a store opened with anntile.open gives back the AnnData it was written from, and
# reads any cells and genes exactly.

import os
import sys
from concurrent.futures import ThreadPoolExecutor

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from conftest import N_CELLS, N_GENES, SMALL, source_adata, source_counts

import anntile

def assert_same_anndata(got, expected):
    """Assert that two AnnDatas hold the same counts and annotations (X compared as numbers, not by dtype)."""
    np.testing.assert_array_equal(got.X.toarray(), expected.X.toarray())
    pd.testing.assert_frame_equal(got.obs, expected.obs)
    pd.testing.assert_frame_equal(got.var, expected.var)
    assert got.uns == expected.uns
    assert sorted(got.obsm) == sorted(expected.obsm) and sorted(got.varm) == sorted(expected.varm)
    for key in expected.obsm:
        np.testing.assert_array_equal(np.asarray(got.obsm[key]), np.asarray(expected.obsm[key]))
    for key in expected.varm:
        np.testing.assert_array_equal(got.varm[key], expected.varm[key])

@pytest.mark.parametrize('gene_order', [None, ['gene30', 'gene2', 'gene21'], np.arange(N_GENES)[::-1]])
@pytest.mark.parametrize('is_backed', [False, True])
def test_to_anndata_gives_back_the_source(tmp_path, gene_order, is_backed):
    adata = source_adata()
    source = adata
    if is_backed:
        adata.write_h5ad(tmp_path / 'source.h5ad')
        source = ad.read_h5ad(tmp_path / 'source.h5ad', backed='r')
    anntile.write(source, tmp_path / 's', gene_order=gene_order, **SMALL)
    got = anntile.open(tmp_path / 's').to_anndata()
    assert got.X.dtype == np.uint16 and sp.isspmatrix_csr(got.X)
    assert_same_anndata(got, adata)

def test_read_returns_any_cells_and_genes_in_the_order_asked(tmp_path):
    anntile.write(source_adata(), tmp_path / 's', gene_order=['gene33', 'gene1'], **SMALL)
    tiles = anntile.open(tmp_path / 's')
    source = source_counts()
    rng = np.random.default_rng(0)
    selections = [
        (rng.integers(0, N_CELLS, 40), rng.integers(0, N_GENES, 12)),  # Any order, with repeats
        (np.array([N_CELLS - 1, 0]), np.array([N_GENES - 1])),  # Last partial cell block and gene block
        (np.arange(16, 40), np.arange(N_GENES)),  # All-zero cells: whole empty cell blocks
        (np.arange(N_CELLS), np.arange(20, 24)),
        (np.arange(N_CELLS), np.array([35, 2, 2])),  # Genes in the last and first gene blocks only
    ]
    for cells, genes in selections:
        got = tiles.X.read(cells, genes)
        assert got.dtype == np.uint16 and got.shape == (len(cells), len(genes))
        np.testing.assert_array_equal(got.toarray(), source[np.ix_(cells, genes)])
    np.testing.assert_array_equal(tiles.X.read().toarray(), source)

@pytest.mark.parametrize('mode', ['backed', 'cpu'])
@pytest.mark.parametrize('group_blocks, stream_shard_chunks', [(2, 2), (512, 3)])
def test_reads_across_block_groups_and_stream_shards(tmp_path, monkeypatch, group_blocks, stream_shard_chunks, mode):
    # Few cell blocks per group make a read span several groups; 3 chunks per stream shard put tiles across shards
    monkeypatch.setattr(anntile.matrix, 'READ_GROUP_BLOCKS', group_blocks)
    anntile.write(source_adata(), tmp_path / 's', **{**SMALL, 'stream_shard_chunks': stream_shard_chunks})
    tiles = anntile.open(tmp_path / 's', mode=mode)
    source = source_counts()
    cells = np.random.default_rng(1).integers(0, N_CELLS, 60)
    genes = np.array([35, 2, 2, 20])
    np.testing.assert_array_equal(tiles.X.read(cells, genes).toarray(), source[np.ix_(cells, genes)])
    np.testing.assert_array_equal(tiles.X.read().toarray(), source)

@pytest.mark.parametrize('mode', ['backed', 'cpu'])
def test_reads_on_several_threads_equal_the_source(tmp_path, mode):
    # The read kernels release the GIL: concurrent reads of one store must still each return their own cells
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    tiles = anntile.open(tmp_path / 's', mode=mode)
    source = source_counts()
    rng = np.random.default_rng(2)
    selections = [(rng.integers(0, N_CELLS, 50), rng.integers(0, N_GENES, 15)) for _ in range(32)]
    with ThreadPoolExecutor(8) as pool:
        reads = list(pool.map(lambda selection: tiles.X.read(*selection), selections))
    for (cells, genes), got in zip(selections, reads):
        np.testing.assert_array_equal(got.toarray(), source[np.ix_(cells, genes)])

def test_empty_selections_read_as_empty_matrices(tmp_path):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    X = anntile.open(tmp_path / 's').X
    assert X.read([], [1, 2]).shape == (0, 2) and X.read([3], []).shape == (1, 0)

@pytest.mark.parametrize('cells,genes', [([N_CELLS], None), ([-1], None), (None, [N_GENES]), ([0.5], None),
                                         ([[0, 1]], None)])
def test_bad_positions_raise(tmp_path, cells, genes):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    with pytest.raises(ValueError, match='cells' if cells is not None else 'genes'):
        anntile.open(tmp_path / 's').X.read(cells, genes)

@pytest.mark.parametrize('order', ['shuffle', np.roll(np.arange(N_CELLS), 7)])
def test_public_axes_match_source(tmp_path, order):
    source = source_adata()
    anntile.write(source, tmp_path / 's', gene_order=[5, 1], **(SMALL | dict(cell_order=order)))
    tiles = anntile.open(tmp_path / 's')
    pd.testing.assert_frame_equal(tiles.obs, source.obs)
    pd.testing.assert_frame_equal(tiles.var, source.var)
    for key in source.obsm:
        np.testing.assert_array_equal(tiles.obsm[key], source.obsm[key])
    np.testing.assert_array_equal(tiles.varm['loadings'], source.varm['loadings'])
    np.testing.assert_array_equal(tiles.X.read().toarray(), source.X.toarray())
    assert_same_anndata(tiles.to_anndata(), source)
    with pytest.raises(TypeError):
        tiles.to_anndata(original_order=False)

def test_an_anntile_describes_its_store(tmp_path):
    anntile.write(source_adata(), tmp_path / 's', covariates=['batch'], gene_order=['gene3'], **SMALL)
    tiles = anntile.open(tmp_path / 's')
    assert tiles.shape == (N_CELLS, N_GENES) and (tiles.n_obs, tiles.n_vars) == (N_CELLS, N_GENES)
    assert tiles.covariates == ['batch']
    assert tiles.var_names[0] == 'gene0' and tiles.obs_names[0] == 'cell0'
    assert not hasattr(tiles, 'gene_order') and not hasattr(tiles, 'cell_order')
    assert tiles.X.nnz == np.count_nonzero(source_counts())
    assert 'X_umap' in tiles.obsm and 'loadings' in tiles.varm and tiles.uns == {'note': {'kind': 'test'}}

def test_a_store_without_obsm_varm_or_uns_opens(tmp_path):
    adata = ad.AnnData(sp.csr_matrix(source_counts().astype(np.float32)))
    anntile.write(adata, tmp_path / 's', **SMALL)
    got = anntile.open(tmp_path / 's').to_anndata()
    np.testing.assert_array_equal(got.X.toarray(), source_counts())
    assert len(got.obsm) == 0 and len(got.varm) == 0

def test_opening_something_else_names_the_fix(tmp_path):
    with pytest.raises(ValueError, match='not a directory'):
        anntile.open(tmp_path / 'nothing')
    os.mkdir(tmp_path / 'empty')
    with pytest.raises(ValueError, match='anntile.write'):
        anntile.open(tmp_path / 'empty')

@pytest.fixture
def tiles(tmp_path):
    path = tmp_path / 'shuffled'
    anntile.write(source_adata(), path, **(SMALL | dict(cell_order='shuffle', seed=8, gene_order=['gene4', 'gene2'])))
    return anntile.open(path)

@pytest.mark.parametrize('mode', ['backed', 'cpu'])
def test_lazy_nested_selection(tiles, monkeypatch, mode):
    tiles = anntile.open(tiles.path, mode=mode)
    source = source_adata()
    with monkeypatch.context() as guard:
        guard.setattr(type(tiles.X), 'read', lambda *args: pytest.fail('slicing read counts'))
        view = tiles[::-1, ['gene2', 'gene4', 'gene3']]
        subset = view[[3, 0, 3], [2, 1]]
    assert not tiles.is_view and subset.is_view
    assert subset.mode == mode and subset.isbacked == (mode == 'backed')
    assert subset.X._matrix is tiles.X._matrix
    assert len(subset) == 3
    expected = source[::-1, ['gene2', 'gene4', 'gene3']][[3, 0, 3], [2, 1]]
    got = subset.to_anndata()
    np.testing.assert_array_equal(got.X.toarray(), expected.X.toarray())
    assert got.obs_names.equals(expected.obs_names) and got.var_names.equals(expected.var_names)
    np.testing.assert_array_equal(got.obsm['coords'], expected.obsm['coords'])
    np.testing.assert_array_equal(got.varm['loadings'], expected.varm['loadings'])
    np.testing.assert_array_equal(subset.X.read([2, 1], [1]).toarray(), got.X[[2, 1], 1].toarray())
    with pytest.raises(ValueError):
        subset.X.read([-1])

def test_masks_labels_and_empty_axes(tiles):
    mask = tiles.obs['donor'] == 1
    assert tiles[mask].obs_names.equals(tiles.obs_names[mask])
    assert tiles['cell1', 'gene2'].shape == (1, 1)
    assert tiles[[], :0].to_anndata().shape == (0, 0)
    assert tiles[-1].obs_names[0] == tiles.obs_names[-1]
    with pytest.raises(KeyError):
        tiles[:, ['missing']]
    with pytest.raises(IndexError):
        tiles[[False, True]]

def test_loader_rejects_view_even_after_full_store(tiles):
    pytest.importorskip('torch')
    with pytest.raises(ValueError, match='view'):
        anntile.AnnTileLoader([tiles, tiles[::-1]], n_genes=2, batch_size=16, mode='backed', device='cpu',
                              backend='python')

def test_materialization_preserves_view_order_and_repeats(tiles):
    cells, genes = [3, 1, 3, *range(12)], [4, 2, 4]
    view = tiles[cells, genes]
    result = view.to_anndata()
    assert isinstance(result, ad.AnnData) and not result.isbacked
    assert_same_anndata(result, source_adata()[cells, genes].copy())

def test_block_size_depends_on_order_and_view(tiles, tmp_path):
    size = SMALL['cell_block']
    assert tiles.block_size(shuffle=True) == size
    assert tiles[:, [2, 0]].block_size(shuffle=True) == size
    assert tiles.block_size(shuffle=False) is None
    assert tiles[::-1].block_size(shuffle=True) is None
    anntile.write(source_adata(), tmp_path / 'file', **SMALL)
    ordered = anntile.open(tmp_path / 'file')
    assert ordered.block_size(shuffle=False) == size
    assert ordered.block_size(shuffle=True) is None

def test_gene_subset_shares_cell_annotations(tiles):
    view = tiles[:, ['gene1', 'gene3']]
    assert view.obs is tiles.obs and view.obsm is tiles.obsm
    selected = view[['cell2', 'cell0']][:, ::-1]
    np.testing.assert_array_equal(selected.X.read().toarray(), source_adata().X[[2, 0]][:, [3, 1]].toarray())

def test_full_view_keeps_known_nnz(tiles, monkeypatch):
    monkeypatch.setattr(type(tiles.X), 'read', lambda *args: pytest.fail('slicing read counts'))
    assert tiles[:, :][:].X.nnz == np.count_nonzero(source_counts())
    assert not hasattr(tiles[[8, 2, 8], :][:].X, 'nnz')
    assert not hasattr(tiles[:, [1]].X, 'nnz')

def test_read_positions_describe_the_selected_axis(tiles):
    with pytest.raises(ValueError, match='cells.*integer positions within the selected axis'):
        tiles[[8, 2, 8], :].X.read(cells=[0.5])

@pytest.mark.parametrize('mode', ['cpu', 'gpu'])
def test_resident_shards_survive_store_move(tiles, tmp_path, mode):
    if mode == 'gpu':
        torch = pytest.importorskip('torch')
        if not torch.cuda.is_available():
            pytest.skip('needs CUDA')
    resident = tiles if mode == 'cpu' else anntile.open(tiles.path, mode='gpu')
    assert resident.mode == mode and not resident.isbacked
    for reader in resident.X._matrix._readers.values():
        assert reader._payloads
        for shard, data in reader._payloads.items():
            if mode == 'gpu':
                assert data.is_cuda and data.dtype == torch.uint8
                data = data.cpu().numpy()
            assert isinstance(data, np.ndarray) and data.dtype == np.uint8
            with open(reader.shard_file(shard), 'rb') as f:
                assert data.tobytes() == f.read(len(data))
    os.rename(tiles.path, tmp_path / 'moved')
    view = resident[[8, 2, 8], :][:, [35, 1, 35]]
    assert view.mode == mode and not view.isbacked
    expected = source_adata()[[8, 2, 8], [35, 1, 35]].copy()
    # AnnTile preserves the original categories, including those absent from this view.
    expected.obs = source_adata().obs.iloc[[8, 2, 8]].copy()
    assert_same_anndata(view.to_anndata(), expected)
    np.testing.assert_array_equal(resident.X.read().toarray(), source_counts())
    if mode == 'gpu':
        cpu = resident.to_memory()
        assert cpu.mode == 'cpu'
        np.testing.assert_array_equal(cpu.X.read().toarray(), source_counts())
        np.testing.assert_array_equal(cpu.to_memory(mode='gpu').X.read().toarray(), source_counts())

def test_backed_to_memory_without_torch(tiles, monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, 'torch', None)
    backed = anntile.open(tiles.path, mode='backed')
    assert backed.isbacked and backed.mode == 'backed'
    assert all(reader._payloads is None for reader in backed.X._matrix._readers.values())
    resident = backed.to_memory()
    assert backed.isbacked and not resident.isbacked
    assert not anntile.open(tiles.path).isbacked
    with pytest.raises(ImportError, match='torch'):
        backed.to_memory(mode='gpu')
    os.rename(tiles.path, tmp_path / 'moved')
    assert_same_anndata(resident.to_anndata(), source_adata())

def test_invalid_residency(tiles, monkeypatch):
    with pytest.raises(ValueError, match='mode'):
        anntile.open(tiles.path, mode='disk')
    with pytest.raises(ValueError, match='mode'):
        tiles.to_memory(mode='backed')
    torch = pytest.importorskip('torch')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='CUDA'):
        anntile.open(tiles.path, mode='gpu')

@pytest.mark.parametrize('mode', ['cpu', 'gpu'])
def test_to_memory_loads_only_selected_chunks(tiles, tmp_path, mode):
    if mode == 'gpu' and not pytest.importorskip('torch').cuda.is_available():
        pytest.skip('needs CUDA')
    backed = anntile.open(tiles.path, mode='backed')
    view = backed[[8, 2, 8], :][:, [35, 35]]
    selected = view.to_memory(mode=mode)
    assert selected.mode == mode and not selected.isbacked and view.isbacked
    assert view.X._matrix is backed.X._matrix
    full = tiles.X._matrix._readers['nnz']._payloads
    kept = selected.X._matrix._readers['nnz']._payloads
    assert 0 < sum(map(len, kept.values())) < sum(map(len, full.values()))
    empty = backed[[], :].to_memory(mode=mode)
    os.rename(tiles.path, tmp_path / 'moved')
    expected = source_adata()[[8, 2, 8], [35, 35]].copy()
    # AnnTile preserves the original categories, including those absent from this view.
    expected.obs = source_adata().obs.iloc[[8, 2, 8]].copy()
    assert_same_anndata(selected.to_anndata(), expected)
    assert empty.X.read().shape == (0, N_GENES)

@pytest.mark.parametrize('mode', ['cpu', 'backed', 'gpu'])
def test_matrix_indexing(tiles, mode):
    if mode == 'gpu' and not pytest.importorskip('torch').cuda.is_available():
        pytest.skip('needs CUDA')
    x = anntile.open(tiles.path, mode=mode)[::-1, [35, 2, 0]].X
    expected = sp.csr_matrix(source_counts()[::-1][:, [35, 2, 0]])
    csr = x.tocsr()
    assert sp.isspmatrix_csr(csr)
    csr.data.fill(0)
    dense = x.toarray()
    dense.fill(0)
    np.testing.assert_array_equal(x.tocsr().toarray(), expected.toarray())
    np.testing.assert_array_equal(x.toarray(), expected.toarray())
    mask = np.arange(x.shape[0]) % 7 == 0
    for key in (slice(None), -1, ([8, 2, 8], slice(None)), (mask, 1), (slice(2, 7), [2, 0]),
                (slice(None), slice(None, None, -1)), ([], slice(None)), np.ix_([1, 2], [0, 2])):
        result = x[key]
        assert sp.isspmatrix_csr(result)
        np.testing.assert_array_equal(result.toarray(), expected[key].toarray())
    assert np.isscalar(x[5, -1]) and x[5, -1] == expected[5, -1] != 0
    for key in (([9, 5, 9], [1, 2, 0]), ([5], [1, 2]), ([9, 5], [2])):
        np.testing.assert_array_equal(x[key], expected[key])
    assert x[[9, 5, 9], [1, 2, 0]].max() == 65535
    with pytest.raises(IndexError):
        x[x.shape[0]]

@pytest.mark.parametrize('chunk_entries', [80, 128])
def test_separated_genes_fetch_each_stream_chunk_once(tmp_path, monkeypatch, chunk_entries):
    # The two outer tiles share a chunk. The second can also extend into another chunk.
    data = source_adata()[:8, :12].copy()
    counts = np.arange(1, 97, dtype=np.uint16).reshape(8, 12)
    data.X = sp.csr_matrix(counts)
    path = tmp_path / 's'
    anntile.write(data, path, **(SMALL | dict(gene_block=4, chunk_entries=chunk_entries)))
    tiles = anntile.open(path, mode='backed')
    seen = {}
    original = anntile.shards.ShardReader.read_chunks

    def record(reader, coords):
        seen.setdefault(reader.path, []).extend(coords)
        return original(reader, coords)

    monkeypatch.setattr(anntile.shards.ShardReader, 'read_chunks', record)
    cells, genes = [7, 1, 7], [11, 0, 9, 0]
    np.testing.assert_array_equal(tiles.X.read(cells, genes).toarray(), counts[np.ix_(cells, genes)])
    for name in ('indices', 'data'):
        chunks = seen[os.fspath(path / 'X' / name)]
        assert len(chunks) == len(set(chunks))

def test_obsp_follows_cell_views(tiles, monkeypatch):
    tiles = anntile.open(tiles.path, mode='backed')
    assert not tiles.obsp
    graph = np.arange(N_CELLS ** 2).reshape(N_CELLS, N_CELLS)
    tiles.obsp['scores'] = graph
    tiles.obsp['edges'] = sp.csr_matrix(graph)
    with monkeypatch.context() as guard:
        guard.setattr(type(tiles.X), 'read', lambda *args: pytest.fail('slicing read counts'))
        assert tiles[:, :2].obsp is tiles.obsp
        view = tiles[[8, 1, 2]][[0, 2, 0]]
        assert view[:0].obsp['edges'].shape == (0, 0)
    expected = graph[np.ix_([8, 2, 8], [8, 2, 8])]
    np.testing.assert_array_equal(view.obsp['scores'], expected)
    assert sp.issparse(view.obsp['edges'])
    result = view.to_anndata()
    np.testing.assert_array_equal(result.obsp['edges'].toarray(), expected)
    result.obsp['scores'][0, 0] = -1
    np.testing.assert_array_equal(view.obsp['scores'], expected)

def test_cell_views_do_not_share_empty_obsp(tiles):
    view = tiles[:2]
    view.obsp['small'] = np.eye(2)
    assert not tiles.obsp
    tiles.obsp['full'] = np.eye(tiles.n_obs)
    assert 'full' not in view.obsp
