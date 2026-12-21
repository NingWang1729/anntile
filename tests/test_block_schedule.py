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

# Check explicit physical block schedules against the source rows in file order.

import numpy as np
import pytest
from conftest import N_CELLS, SMALL, needs_native, needs_triton, source_adata, source_counts

import anntile

torch = pytest.importorskip('torch')
pytestmark = needs_native
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')
MODES = [('cpu', 'cpu'), ('backed', 'cpu'), pytest.param('gpu', 'cuda', marks=needs_cuda)]
C = SMALL['cell_block']
TAIL = N_CELLS // C

@pytest.fixture(scope='module')
def paths(tmp_path_factory):
    root = tmp_path_factory.mktemp('blocks')
    full, tiny = root / 'full', root / 'tiny'
    data = source_adata()
    anntile.write(data, full, **SMALL)
    anntile.write(data[:C - 1].copy(), tiny, **SMALL)
    return full, tiny

@pytest.mark.parametrize('mode, device', MODES)
def test_retained_blocks_after_close_and_reuse(paths, mode, device):
    covariates = np.arange(N_CELLS, dtype=np.float32)[:, None]
    schedule = [9, TAIL, 0, 7, 1, 12, 5, 11]
    with anntile.AnnTileDataset(paths[0], mode=mode, device=device, covariates=covariates) as dataset:
        first = dataset.iter_blocks([8, 1, 0], blocks_per_read=2)
        retained = next(first)
        first.close()
        blocks = list(dataset.iter_blocks(schedule, blocks_per_read=2))
        # Holding one block must not expose mutations of another block from the same read.
        first, second = dataset.iter_blocks([0, 1], blocks_per_read=2, output="joined")
        first.zero_()
        np.testing.assert_array_equal(second[:, :-1].cpu().numpy(), source_counts()[C:2 * C])
        tail = list(dataset.iter_blocks([TAIL], blocks_per_read=3))
        assert list(dataset.iter_blocks([], blocks_per_read=2)) == []

    # Delay every comparison until the producer has recycled its buffers.
    expected = source_counts()
    assert len(blocks) == len(schedule) and len(tail) == 1
    for block, (counts, cov) in zip([8, *schedule, TAIL], [retained, *blocks, *tail], strict=True):
        rows = slice(block * C, (block + 1) * C)
        assert counts.device.type == cov.device.type == device
        np.testing.assert_array_equal(counts.cpu().numpy(), expected[rows])
        np.testing.assert_array_equal(cov.cpu().numpy(), covariates[rows])
    blocks[1][0].fill_(-1)
    np.testing.assert_array_equal(tail[0][0].cpu().numpy(), expected[TAIL * C:])

@pytest.mark.parametrize('mode, device', MODES)
def test_store_with_only_a_tail(paths, mode, device):
    with anntile.AnnTileDataset(paths[1], mode=mode, device=device) as dataset:
        [(counts, cov)] = list(dataset.iter_blocks([0], blocks_per_read=2))
        assert cov is None
        np.testing.assert_array_equal(counts.cpu().numpy(), source_counts()[:C - 1])

def test_invalid_schedules(paths):
    with anntile.AnnTileDataset(paths[0], mode='cpu', device='cpu') as dataset:
        for ids, width in [([-1], 1), ([TAIL + 1], 1), ([1, 0, 1], 2), ([0], 0), ([0], -1)]:
            with pytest.raises(ValueError):
                list(dataset.iter_blocks(ids, blocks_per_read=width))
    with anntile.AnnTileDataset(list(paths), mode='cpu', device='cpu') as dataset:
        with pytest.raises(ValueError):
            list(dataset.iter_blocks([0], blocks_per_read=1))

@pytest.mark.parametrize('mode, device', MODES)
def test_joined_blocks_own_physical_rows_and_aligned_covariates(tmp_path, mode, device):
    path = tmp_path / 'packed'
    order = np.random.default_rng(8).permutation(N_CELLS)
    anntile.write(source_adata(), path, gene_order=[35, 2], **(SMALL | dict(cell_order='shuffle', seed=8)))
    cov = np.arange(N_CELLS, dtype=np.float32)[:, None]
    with anntile.AnnTileDataset(path, n_genes=3, mode=mode, device=device, covariates=cov) as dataset:
        blocks = list(dataset.iter_blocks([TAIL, 1, 0], blocks_per_read=1, output='joined'))
        again = list(dataset.iter_blocks([TAIL, 1], blocks_per_read=2, output='joined'))
    expected = np.column_stack([source_counts()[:, :3], cov])[order]
    for block, index in zip(blocks, [TAIL, 1, 0], strict=True):
        assert isinstance(block, torch.Tensor) and block.device.type == device
        np.testing.assert_array_equal(block.cpu().numpy(), expected[index * C:(index + 1) * C])
        block.fill_(-1)
    np.testing.assert_array_equal(again[0].cpu().numpy(), expected[TAIL * C:])
    np.testing.assert_array_equal(again[1].cpu().numpy(), expected[C:2 * C])

def test_block_reads_share_the_loader_lease(paths):
    with anntile.AnnTileDataset(paths[0], mode='cpu', device='cpu') as dataset:
        blocks = dataset.iter_blocks([0, 1], blocks_per_read=1)
        next(blocks)
        with pytest.raises(RuntimeError, match='in use'):
            next(dataset.iter_blocks([1], blocks_per_read=1))
        with pytest.raises(RuntimeError, match='in use'):
            anntile.AnnTileLoader(dataset, batch_size=C)
        with pytest.raises(RuntimeError, match='in use'):
            dataset.close()
        blocks.close()

        with pytest.raises(ValueError, match='output'):
            next(dataset.iter_blocks([0], blocks_per_read=1, output='bad'))
        with anntile.AnnTileLoader(dataset, batch_size=C) as loader:
            with pytest.raises(RuntimeError, match='in use'):
                next(dataset.iter_blocks([1], blocks_per_read=1))
            counts, _ = next(iter(loader))
            np.testing.assert_array_equal(counts.numpy(), source_counts()[:C])

def test_active_schedule_keeps_validated_order(paths):
    schedule = np.array([0, 1], dtype=np.int64)
    with anntile.AnnTileDataset(paths[0], mode='cpu', device='cpu') as dataset:
        blocks = dataset.iter_blocks(schedule, blocks_per_read=1)
        next(blocks)
        schedule[1] = 2
        [(counts, _)] = list(blocks)
        np.testing.assert_array_equal(counts.numpy(), source_counts()[C:2 * C])

@pytest.mark.parametrize('mode, device', MODES)
def test_map_batches_preserves_dataset_snapshot(tmp_path, mode, device):
    paths, counts, cov = [], [], []
    for i, (size, order) in enumerate([(3, 'file'), (19, 'shuffle'), (10, 'file'), (5, 'shuffle')]):
        path = tmp_path / str(i)
        data = source_adata(i)[:size].copy()
        anntile.write(data, path, **(SMALL | dict(cell_order=order)))
        paths.append(path)
        counts.append(data.X[:, [36, 0]].toarray())
        cov.append(np.arange(size, dtype=np.float32)[:, None] + 100 * i)
    expected = np.column_stack((np.vstack(counts), np.vstack(cov)))
    with anntile.AnnTileDataset(paths, mode=mode, device=device, genes=[36, 0], covariates=cov) as dataset:
        cov[2].fill(-1)
        sizes = []

        def predict(x, c):
            sizes.append(len(x))
            return torch.cat((x, c), dim=1)

        with anntile.AnnTileLoader(dataset, batch_size=2 * C) as loader:
            output = loader.map_batches(predict)
        assert sizes == [16, 16, 5]
        np.testing.assert_array_equal(output.cpu().numpy(), expected)
        with anntile.AnnTileLoader(dataset, batch_size=C) as loader:
            np.testing.assert_array_equal(loader.map_batches(predict).cpu().numpy(), expected)

@pytest.mark.parametrize('mode, device', MODES)
def test_map_batches_writes_directly_across_stores(tmp_path, mode, device):
    paths, cov, expected = [], [], []
    for i, (n, order) in enumerate([(3, 'file'), (27, 'shuffle'), (7, 'file')]):
        path = tmp_path / str(i)
        data = source_adata(i)[:n].copy()
        anntile.write(data, path, **(SMALL | dict(cell_order=order)))
        paths.append(path)
        cov.append(np.arange(n, dtype=np.float32)[:, None] + 100 * i)
        expected.append(data.X[:, [36, 0]].toarray() + cov[-1])
    expected = np.vstack(expected)
    # Reuse the prediction buffer. The loader must copy each result before the next call.
    buffer = np.empty((2 * C, 2), dtype=np.float32)

    def predict(x, c):
        buffer[:len(x)] = (x + c).cpu().numpy()
        return buffer[:len(x)]

    with anntile.AnnTileLoader(paths, batch_size=2 * C, device=device, mode=mode, genes=[36, 0],
                               covariates=cov) as loader:
        np.testing.assert_array_equal(loader.map_batches(predict), expected)
        result = loader.map_batches(lambda x, c: x + c)
        assert result.device.type == device
        np.testing.assert_array_equal(result.cpu().numpy(), expected)
        with pytest.warns(UserWarning, match='indexed reads'):
            np.testing.assert_array_equal(np.vstack([(x + c).cpu().numpy().copy() for x, c in loader]), expected)

def test_map_batches_rejects_broadcast_and_releases_buffers(paths):
    with anntile.AnnTileLoader(paths[0], batch_size=C, mode='cpu', device='cpu', output='joined') as loader:
        with pytest.raises(ValueError, match='shape'):
            loader.map_batches(lambda x: x[:1])
        with pytest.raises(ValueError, match='shape'):
            loader.map_batches(lambda x: x if len(x) == C else x[:, :1])
        with pytest.raises(ValueError, match='dtype'):
            loader.map_batches(lambda x: x if len(x) == C else x.double())
        np.testing.assert_array_equal(loader.map_batches(lambda x: x).numpy(), source_counts())

@pytest.mark.parametrize('option', ['shuffle', 'drop_last'])
def test_map_batches_requires_complete_unshuffled_iteration(paths, option):
    with anntile.AnnTileLoader(paths[0], batch_size=C, mode='backed', device='cpu', **{option: True}) as loader:
        with pytest.raises(ValueError, match=option):
            loader.map_batches(lambda x, c: x)

def test_inference_declines_other_sources(paths):
    tile = anntile.open(paths[0])
    assert tile.inference_loader_for_stores([tile, object()], mode="cpu", batch_size=C, device="cpu",
                                            genes=None, covariates=None) is None

def test_inference_loader_declines_gpu_storage_with_cpu_output(paths):
    tile = anntile.open(paths[0])
    assert tile.inference_loader_for_stores([tile], mode='gpu', batch_size=C, device='cpu', genes=None, covariates=None) is None

def test_inference_loader_declines_missing_cpu_backend(paths, monkeypatch):
    from anntile import _native

    def missing():
        raise _native.NativeLibraryMissing("CPU library unavailable")

    tile = anntile.open(paths[0])
    monkeypatch.setattr(_native, 'cpu_library', missing)
    assert tile.inference_loader_for_stores([tile], mode='cpu', batch_size=C, device='cpu', genes=None, covariates=None) is None

def test_inference_loader_reports_invalid_genes(paths):
    tile = anntile.open(paths[0])
    with pytest.raises(IndexError):
        tile.inference_loader_for_stores([tile], mode='cpu', batch_size=C, device='cpu', genes=[tile.n_vars], covariates=None)

def test_mapping_rejects_nested_iteration(paths):
    with anntile.AnnTileLoader(paths[0], batch_size=C, mode='backed', device='cpu') as loader:
        for nested in (lambda x, c: iter(loader), lambda x, c: loader.map_batches(lambda y: y),
                       lambda x, c: loader.close()):
            with pytest.raises(RuntimeError, match='mapping'):
                loader.map_batches(nested)
            np.testing.assert_array_equal(loader.map_batches(lambda x, c: x).numpy(), source_counts())

def test_cpu_panel_fallback(paths, monkeypatch):
    from anntile import _native

    def missing():
        raise _native.NativeLibraryMissing("CPU library unavailable")

    tile = anntile.open(paths[0])
    monkeypatch.setattr(_native, 'cpu_library', missing)
    with tile.inference_loader_for_stores([tile], mode='cpu', batch_size=C, device='cpu', genes=[36, 0], covariates=None) as loader:
        np.testing.assert_array_equal(loader.map_batches(lambda x: x).numpy(), source_counts()[:, [36, 0]])

def test_grouped_inference_loader(tmp_path, paths):
    first = anntile.open(paths[0])
    second = anntile.open(paths[1])
    options = dict(batch_size=2 * C, mode='backed', device='cpu', covariates=None, genes=None)
    factory = anntile.AnnTile.inference_loader_for_stores
    with factory([first, second], **options) as loader:
        expected = np.vstack([source_counts(), source_counts()[:C - 1]])
        np.testing.assert_array_equal(loader.map_batches(lambda x: x).numpy(), expected)
    assert factory([first, second[:2]], **options) is None
    anntile.write(source_adata(), tmp_path / 'wide', **(SMALL | dict(cell_block=2 * C)))
    assert factory([first, anntile.open(tmp_path / 'wide')], **options) is None

def test_map_writes_into_source_slice(paths):
    out = np.full((N_CELLS + 2, 37), -1, dtype=np.float32)
    with anntile.AnnTileLoader(paths[0], batch_size=C, mode='cpu', device='cpu', output='joined') as loader:
        target = out[1:-1]
        assert loader.map_batches(lambda x: x.numpy(), out=target) is target
        np.testing.assert_array_equal(target, source_counts())
        assert (out[[0, -1]] == -1).all()
        with pytest.raises(ValueError, match='shape'):
            loader.map_batches(lambda x: x.numpy(), out=out)

@needs_cuda
@pytest.mark.parametrize('error', [ImportError("missing Triton"),
                                   pytest.param(RuntimeError("no C compiler"), marks=needs_triton)])
def test_gpu_panel_without_backends(paths, monkeypatch, error):
    from anntile import _native, _triton_source

    def missing():
        raise _native.NativeLibraryMissing("no native GPU library")

    def fail(*args):
        raise error

    monkeypatch.setattr(_native, 'gpu_library', missing)
    if isinstance(error, ImportError):
        monkeypatch.setattr(_triton_source, 'check_triton_imports', fail)
    else:
        from anntile import _triton_tiles
        monkeypatch.setattr(_triton_tiles, 'launch_dummy', fail)
    tile = anntile.open(paths[0], mode='backed')
    settings = dict(mode='gpu', device='cuda', batch_size=C, covariates=None)
    assert tile.inference_loader_for_stores([tile], genes=[3, 0], **settings) is None
    with pytest.raises(IndexError):
        tile.inference_loader_for_stores([tile], genes=[tile.n_vars], **settings)
    expected = ImportError if isinstance(error, ImportError) else _triton_source.KernelUnavailable
    with pytest.raises(expected, match=str(error)):
        anntile.AnnTileLoader(tile, genes=[3, 0], backend='triton', **settings)
    with pytest.raises(_native.NativeLibraryMissing):
        anntile.AnnTileLoader(tile, genes=[3, 0], backend='native', **settings)
    error = torch.cuda.OutOfMemoryError("no space")
    with pytest.raises(torch.cuda.OutOfMemoryError):
        tile.inference_loader_for_stores([tile], genes=[3, 0], **settings)

def test_preferred_read_order_respects_view_rows(tmp_path):
    anntile.write(source_adata(), tmp_path / 's', **dict(SMALL, cell_order='shuffle', seed=8))
    tile = anntile.open(tmp_path / 's', mode='backed')
    rows = np.array([8, 2, 8, 40, 0, 32, 14, 52])
    view = tile[rows, :]
    requested = np.array([2, 1, 5, 6, 4, 7, 0, 3, 0])
    order = view.X.preferred_read_order(requested)
    blocks = np.argsort(tile._source_rows)[rows[requested]] // C
    np.testing.assert_array_equal(order, np.argsort(blocks, kind='stable'))

def test_training_options_require_keywords(paths):
    with pytest.raises(TypeError):
        anntile.AnnTileLoader(paths[0], 10, batch_size=C, mode='backed', device='cpu')
    with pytest.raises(TypeError):
        anntile.AnnTileDataset(paths[0], 10, mode='backed', device='cpu')
    with pytest.raises(TypeError, match='batch_size'):
        anntile.AnnTileLoader(paths[0], n_genes=10, mode='backed', device='cpu')
    with anntile.AnnTileLoader(paths[0], n_genes=10, batch_size=C, mode='backed', device='cpu') as loader:
        counts, _ = next(iter(loader))
        np.testing.assert_array_equal(counts, source_counts()[:C, :10])

@pytest.mark.parametrize('rows', [[True, 2], [0, np.bool_(False)]])
def test_mixed_mask_and_positions(paths, rows):
    tiles = anntile.open(paths[0])
    with pytest.raises(IndexError):
        tiles[rows]
    with pytest.raises(IndexError):
        tiles.X[rows, :]
    with pytest.raises(IndexError):
        tiles.X[[[v] for v in rows], [0]]
    with pytest.raises(IndexError):
        tiles.X[[[0]], [rows]]
    with pytest.raises(ValueError):
        tiles.X.read(rows)

@pytest.mark.parametrize('error', [RuntimeError('unexpected'), torch.cuda.OutOfMemoryError('no space')])
def test_auto_prefix_preserves_runtime_errors(monkeypatch, error):
    from anntile import _backends

    def fail(mode, device):
        raise error

    monkeypatch.setitem(_backends.BACKEND_CHECKS, 'native', fail)
    with pytest.raises(type(error), match=str(error)):
        _backends.choose_backend('auto', 'backed', torch.device('cpu'))
