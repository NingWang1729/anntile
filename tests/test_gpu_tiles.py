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

# Tests of GPU tiles: held blocks decode to the entries and per-gene counts the Python reader gives, for gene prefixes
# ending inside and at the end of a gene block and covering every gene (with a partial or whole last gene block), for
# a partial last cell block, for blocks whose entries span many store chunks, for several stores of different layouts
# across load groups, for held stores and some of a store's blocks, and on a side stream and a second GPU; damaged
# per-gene counts, blocks too long for one Bitcomp chunk, and other settings the tiles cannot honor raise at open; a
# failed allocation raises its own error and ends the tiles' use; missing nvCOMP names the package to install.

import sys

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp
import zarr
from conftest import SMALL, needs_native, source_adata

import anntile
from anntile import _native
from anntile._gpu_tiles import GpuTiles
from anntile._store_index import NativeStore

torch = pytest.importorskip('torch')
pytestmark = [needs_native, pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')]

# A store whose blocks' entries span several store chunks and gene blocks (the prefix tiles' regression case)
WIDE = dict(cell_block=128, gene_block=256, shard_cells=256, chunk_entries=4096, cell_order='file')

def write_wide(path, seed=0):
    """Write 3 blocks of 128 cells x 640 genes, 90% of counts non-zero, and return the store's matrix."""
    rng = np.random.default_rng(seed)
    dense = (rng.random((384, 640)) < 0.9) * rng.integers(1, 1000, (384, 640))
    anntile.write(ad.AnnData(sp.csr_matrix(dense.astype(np.float32))), path, **WIDE)
    return anntile.open(path).X._matrix

def write_small(path, seed=0):
    anntile.write(source_adata(seed), path, **SMALL)
    return anntile.open(path).X._matrix

def write_random(path, n_cells, n_genes, seed=0, **layout):
    """Write random counts, a third of them non-zero, in this layout (SMALL's by default), and return the matrix."""
    rng = np.random.default_rng(seed)
    dense = (rng.random((n_cells, n_genes)) < 0.3) * rng.integers(1, 300, (n_cells, n_genes))
    anntile.write(ad.AnnData(sp.csr_matrix(dense.astype(np.float32))), path, **(SMALL | layout))
    return anntile.open(path).X._matrix

def open_gpu_store(matrix, n_genes, blocks_read=None):
    """Open a store in the GPU library for every cell block (a partial last one too) and the genes' gene blocks."""
    return NativeStore(matrix, matrix.n_cell_blocks if blocks_read is None else blocks_read,
                       -(-n_genes // matrix.gene_block), threads=2, lib=_native.gpu_library())

def expected_entries(matrix, block, n_genes):
    """Return a block's local cell indices, counts, and per-gene counts of genes 0 to n_genes - 1, gene by gene."""
    C = matrix.cell_block
    cells = np.arange(block * C, min((block + 1) * C, matrix.shape[0]))
    tile = sp.csc_matrix(matrix.read(cells, np.arange(n_genes)))
    tile.sort_indices()
    return tile.indices.astype(np.uint8), tile.data.astype(np.uint16), np.diff(tile.indptr).astype(np.uint8)

def check_decoded(tiles, matrices, n_genes, block_ids, idx, data):
    """Assert the decoded rows hold each block's entries, then zeros."""
    starts = np.cumsum([0] + [m.n_cell_blocks for m in matrices])
    idx, data = idx.cpu().numpy(), data.cpu().numpy().view(np.uint16)
    for row, b in enumerate(block_ids):
        s = np.searchsorted(starts, b, side='right') - 1
        indices, counts, nnz = expected_entries(matrices[s], b - starts[s], n_genes)
        n = tiles.lengths[b]
        assert n == len(indices)
        np.testing.assert_array_equal(idx[row, :n], indices)
        np.testing.assert_array_equal(data[row, :n], counts)
        assert not idx[row, n:].any() and not data[row, n:].any()
        np.testing.assert_array_equal(tiles.nnz[b].cpu().numpy(), nnz)

def loaded_tiles(matrices, n_genes, device='cuda'):
    tiles = GpuTiles([open_gpu_store(m, n_genes) for m in matrices], n_genes, device, threads=3)
    tiles.load()
    return tiles

# 1 gene, a prefix ending inside a gene block, at its end, at the end of an all-zero gene band, and every gene (a
# partial last gene block)
@pytest.mark.parametrize('n_genes', [1, 10, 16, 24, 37])
def test_held_blocks_decode_to_their_entries(tmp_path, n_genes):
    matrix = write_small(tmp_path / 's')
    tiles = loaded_tiles([matrix], n_genes)
    ids = np.arange(tiles.n_blocks)
    check_decoded(tiles, [matrix], n_genes, ids, *tiles.decode(ids))
    assert tiles.held_bytes() > 0

def test_every_gene_of_a_whole_last_gene_block_is_held(tmp_path):
    matrix = write_random(tmp_path / 's', 150, 32)  # Two whole gene blocks of 16
    tiles = loaded_tiles([matrix], 32)
    ids = np.arange(tiles.n_blocks)
    check_decoded(tiles, [matrix], 32, ids, *tiles.decode(ids))

@pytest.mark.parametrize('n_genes', [300, 512, 640])
def test_blocks_spanning_many_store_chunks_decode_to_their_entries(tmp_path, n_genes):
    matrix = write_wide(tmp_path / 's')
    tiles = loaded_tiles([matrix], n_genes)
    ids = np.array([2, 0, 1, 2])
    check_decoded(tiles, [matrix], n_genes, ids, *tiles.decode(ids))

def test_several_stores_are_held_as_one(tmp_path):
    matrices = [write_small(tmp_path / 'a', seed=0), write_small(tmp_path / 'b', seed=1)]
    tiles = loaded_tiles(matrices, 30)
    assert tiles.n_blocks == sum(m.n_cell_blocks for m in matrices)
    ids = np.random.default_rng(0).permutation(tiles.n_blocks)
    check_decoded(tiles, matrices, 30, ids, *tiles.decode(ids))

def test_stores_of_different_layouts_across_load_groups_are_held_as_one(tmp_path):
    # 526 blocks (a partial last one), past the 512 blocks of a load group, then a store of other gene blocks and chunks
    matrices = [write_random(tmp_path / 'a', 4203, 20, seed=0),
                write_random(tmp_path / 'b', 150, 20, seed=1, gene_block=8, chunk_entries=32)]
    tiles = loaded_tiles(matrices, 20)
    assert tiles.n_blocks == 526 + 19
    ids = np.arange(tiles.n_blocks)
    check_decoded(tiles, matrices, 20, ids, *tiles.decode(ids))

def test_held_stores_and_some_of_a_stores_blocks(tmp_path):
    matrix = write_small(tmp_path / 's')
    store = open_gpu_store(matrix, 37, blocks_read=5)
    store.plan_hold()
    store.hold(threads=2)
    tiles = GpuTiles([store], 37, 'cuda', threads=2)
    tiles.load()
    assert tiles.n_blocks == 5
    check_decoded(tiles, [matrix], 37, np.arange(5), *tiles.decode(np.arange(5)))

def test_decoding_into_given_rows_on_a_side_stream(tmp_path):
    matrix = write_small(tmp_path / 's')
    tiles = loaded_tiles([matrix], 37)
    ids = np.array([3, 18, 0])
    idx = torch.full((3, tiles.chunk_bytes[0]), 7, dtype=torch.uint8, device='cuda')
    data = torch.full((3, tiles.chunk_bytes[1]), 7, dtype=torch.uint8, device='cuda')
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())  # The rows are filled on the default stream
    with torch.cuda.stream(side):
        got = tiles.decode(ids, idx, data)
    assert got[0] is idx and got[1] is data
    check_decoded(tiles, [matrix], 37, ids, idx, data)

@pytest.mark.skipif(torch.cuda.device_count() < 2, reason='needs two GPUs')
def test_tiles_on_a_second_gpu(tmp_path):
    matrix = write_small(tmp_path / 's')
    tiles = loaded_tiles([matrix], 37, device='cuda:1')
    idx, data = tiles.decode(np.arange(tiles.n_blocks))
    assert idx.device == torch.device('cuda', 1) and tiles.nnz.device == torch.device('cuda', 1)
    check_decoded(tiles, [matrix], 37, np.arange(tiles.n_blocks), idx, data)

def test_a_block_too_long_for_one_bitcomp_chunk_raises_at_open(tmp_path):
    # 128 cells x 66,000 genes, all non-zero: over 16 MiB of uint16 counts in one block
    dense = sp.csr_matrix(np.ones((128, 66_000), dtype=np.float32))
    anntile.write(ad.AnnData(dense), tmp_path / 's', cell_block=128, gene_block=4096, shard_cells=128,
                  chunk_entries=1 << 20, cell_order='file')
    matrix = anntile.open(tmp_path / 's').X._matrix
    with pytest.raises(ValueError, match='16 MiB.*hold fewer genes'):
        GpuTiles([open_gpu_store(matrix, 66_000)], 66_000, 'cuda', threads=2)
    GpuTiles([open_gpu_store(matrix, 32_000)], 32_000, 'cuda', threads=2).close()  # A shorter prefix fits

def test_short_complete_tile_cannot_shift_the_next_gene(tmp_path):
    write_small(tmp_path / 's')
    nnz = zarr.open_array(tmp_path / 's' / 'X' / 'nnz', mode='r+')
    nnz[0, :16] = 0
    with pytest.raises(ValueError, match='fewer entries'):
        GpuTiles([open_gpu_store(anntile.open(tmp_path / 's').X._matrix, 37)], 37, 'cuda', threads=2)

@pytest.mark.parametrize('prefix', [10, 16, 37])
def test_damaged_per_gene_counts_raise_at_open(tmp_path, prefix):
    matrix = write_small(tmp_path / 's')
    nnz = zarr.open_array(tmp_path / 's' / 'X' / 'nnz', mode='r+')
    nnz[0, 0] = 200  # More entries than cell block 0's first tile holds
    with pytest.raises(ValueError, match='count more entries than its tile holds'):
        GpuTiles([open_gpu_store(anntile.open(tmp_path / 's').X._matrix, prefix)], prefix, 'cuda', threads=2)

@pytest.mark.parametrize('change, match', [
    (dict(n_genes=0), 'n_genes must be 1 to'),
    (dict(n_genes=38), 'n_genes must be 1 to'),
    (dict(threads=0), 'threads must be at least 1'),
    (dict(device='cpu'), 'a CUDA device'),
    (dict(device=f'cuda:{torch.cuda.device_count()}'), 'a CUDA device of this machine'),
    (dict(stores='cpu'), 'opened in the GPU library'),
    (dict(stores='none'), 'at least one store'),
])
def test_settings_it_cannot_honor_raise(tmp_path, change, match):
    matrix = write_small(tmp_path / 's')
    settings = dict(stores=[open_gpu_store(matrix, 37)], n_genes=37, device='cuda', threads=2) | change
    if change.get('stores') == 'cpu':
        settings['stores'] = [NativeStore(matrix, 2, 3, threads=2)]
    elif change.get('stores') == 'none':
        settings['stores'] = []
    with pytest.raises(ValueError, match=match):
        GpuTiles(settings.pop('stores'), settings.pop('n_genes'), settings.pop('device'), **settings)

def test_decoding_raises_for_unknown_blocks_before_loading_and_after_closing(tmp_path):
    matrix = write_small(tmp_path / 's')
    tiles = GpuTiles([open_gpu_store(matrix, 37)], 37, 'cuda', threads=2)
    with pytest.raises(ValueError, match='not loaded'):
        tiles.decode([0])
    tiles.load()
    with pytest.raises(ValueError, match='block ids must be'):
        tiles.decode([tiles.n_blocks])
    for ids in ([0.5], [[0]], []):
        with pytest.raises(ValueError, match='1-D integers'):
            tiles.decode(ids)
    with pytest.raises(ValueError, match='loaded already'):
        tiles.load()
    tiles.close()
    tiles.close()
    with pytest.raises(ValueError, match='closed'):
        tiles.decode([0])

def test_a_closed_store_still_serves_its_tiles(tmp_path):
    matrix = write_small(tmp_path / 's')
    store = open_gpu_store(matrix, 37)
    tiles = GpuTiles([store], 37, 'cuda', threads=2)
    store.close()
    tiles.load()
    ids = np.arange(tiles.n_blocks)
    check_decoded(tiles, [matrix], 37, ids, *tiles.decode(ids))

def test_a_failed_allocation_raises_its_error_and_ends_the_tiles_use(tmp_path, monkeypatch):
    matrix = write_small(tmp_path / 's')
    tiles = GpuTiles([open_gpu_store(matrix, 37)], 37, 'cuda', threads=2)
    empty, calls = torch.empty, []

    def failing_empty(*args, **kwargs):
        # The third allocation of the load (after nnz and one scratch buffer) fails
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError('test allocation failure')
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, 'empty', failing_empty)
    with pytest.raises(RuntimeError, match='test allocation failure'):
        tiles.load()
    monkeypatch.undo()
    with pytest.raises(ValueError, match='loaded already'):
        tiles.load()
    tiles.close()

def test_missing_nvcomp_names_the_extra(monkeypatch):
    # None in sys.modules makes the import fail, as when nvidia-libnvcomp-cu12 is not installed
    monkeypatch.setitem(sys.modules, 'nvidia.libnvcomp', None)
    with pytest.raises(_native.NativeLibraryMissing, match=r'uv pip install "anntile\[torch\]"'):
        _native.gpu_library.__wrapped__()

def test_held_panel_with_unused_middle_tile(tmp_path):
    matrix = write_small(tmp_path / 'panel')
    columns = [36, 0]
    store = NativeStore(matrix, 5, 3, threads=2, columns=columns, lib=_native.gpu_library())
    store.plan_hold()
    store.hold(threads=2)
    tiles = GpuTiles([store], len(columns), 'cuda', threads=2)
    tiles.load()
    idx, data = tiles.decode(np.arange(5))
    for b in range(5):
        cells = np.arange(matrix.cell_block) + b * matrix.cell_block
        expected = matrix.read(cells, np.array(columns)).tocsc()
        expected.sort_indices()
        n = tiles.lengths[b]
        np.testing.assert_array_equal(tiles.nnz[b].cpu().numpy(), np.diff(expected.indptr))
        np.testing.assert_array_equal(idx[b, :n].cpu().numpy(), expected.indices)
        np.testing.assert_array_equal(data[b].cpu().numpy().view(np.uint16)[:n], expected.data)

@pytest.mark.parametrize('panel', [False, True])
def test_load_rejects_invalid_local_cell(tmp_path, panel):
    matrix = write_small(tmp_path / "s")
    indices = zarr.open_array(tmp_path / "s" / 'X' / 'indices', mode='r+')
    indices[:int(matrix.tile_offsets[0, -1])] = SMALL['cell_block']
    genes = list(range(36, -1, -1)) if panel else None
    with anntile.AnnTileLoader(tmp_path / 's', batch_size=SMALL["cell_block"], device='cpu', mode='backed',
                               backend='native', genes=genes) as loader:
        with pytest.raises(ValueError, match='local cell index'):
            list(loader)
    matrix = anntile.open(tmp_path / "s").X._matrix
    columns = np.arange(36, -1, -1, dtype=np.int64) if panel else None
    store = NativeStore(matrix, matrix.n_cell_blocks, matrix.n_gene_blocks, threads=2,
                        lib=_native.gpu_library(), columns=columns)
    try:
        tiles = GpuTiles([store], 37, 'cuda', threads=2)
        try:
            with pytest.raises(ValueError, match='local cell index'):
                tiles.load()
        finally:
            tiles.close()
    finally:
        store.close()
