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

# Tests of AnnTileLoader: every mode gives the Python reader's rows of each epoch's blocks, with covariates, from
# several stores read as one, up to the last gene block; epochs cover every whole block once, in a pinned order drawn
# from (seed, epoch), set_epoch picks one, and shuffle=False gives source order; an early stop then a new epoch gives
# exactly that epoch, and a superseded iterator raises; output layouts are views of one buffer; close() frees the
# loader; one store and its covariate matrix need no lists; settings it cannot honor raise at creation and settings
# without effect warn; 'auto' picks native, then triton in gpu mode, then python where it runs; without Triton (a C
# compiler for it, or a kernel it can compile), a native library, or CUDA, the errors name the fix, and 'auto' passes
# that backend by; the triton and python backends give the native backend's batches; the reader follows the backend,
# except that the triton backend reads through the reader asked for, and an explicit native reader without the native
# library names the fix; and a tiny training loop runs an epoch in every mode and backend. The package-level checks (no
# torch, the [torch] extra) are in test_package.py.

import sys
import warnings
import weakref
from io import StringIO
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from conftest import N_CELLS, N_GENES, SMALL, needs_native, needs_triton, source_adata

import anntile
from anntile import _native

torch = pytest.importorskip('torch')
pytestmark = needs_native

HAS_CUDA = torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not HAS_CUDA, reason='needs a CUDA GPU')
C = SMALL['cell_block']
WHOLE = N_CELLS // C  # Whole blocks per store

# Every mode, with the device it delivers to and the backend making it; the host modes deliver to the CPU too
MODES = [pytest.param('gpu', 'cuda', 'triton', marks=[needs_cuda, needs_triton]),
         pytest.param('gpu', 'cuda', 'native', marks=needs_cuda),
         pytest.param('gpu', 'cuda', 'python', marks=needs_cuda),
         pytest.param('cpu', 'cuda', 'native', marks=needs_cuda),
         pytest.param('backed', 'cuda', 'native', marks=needs_cuda), ('cpu', 'cpu', 'native'),
         ('backed', 'cpu', 'native'), pytest.param('backed', 'cuda', 'python', marks=needs_cuda),
         ('backed', 'cpu', 'python')]

@pytest.fixture(scope='module')
def partial_stores(tmp_path_factory):
    """Two small stores of different cells, and their covariates (one matrix per store, a row per source cell)."""
    root = tmp_path_factory.mktemp('stores')
    paths = []
    for seed in (0, 1):
        anntile.write(source_adata(seed), root / f's{seed}', **SMALL)
        paths.append(root / f's{seed}')
    covariates = [np.random.default_rng(seed).random((N_CELLS, 3)).astype(np.float32) for seed in (0, 1)]
    return paths, covariates

@pytest.fixture(scope='module')
def stores(tmp_path_factory, partial_stores):
    """Aligned stores retain the original whole-block permutation."""
    root = tmp_path_factory.mktemp('aligned')
    paths = [root / str(seed) for seed in (0, 1)]
    for seed, path in enumerate(paths):
        anntile.write(source_adata(seed)[:WHOLE * C].copy(), path, **SMALL)
    return paths, [cov[:WHOLE * C] for cov in partial_stores[1]]

def expected_batch(paths, blocks, n_genes, covariates=None):
    """Return the Python reader's rows of these blocks (numbered through the stores' whole blocks), then covariates."""
    rows = []
    for b in blocks:
        s, local = divmod(int(b), WHOLE)
        cells = local * C + np.arange(C)
        counts = anntile.open(paths[s], mode="backed").X.read(cells, np.arange(n_genes)).toarray().astype(np.float32)
        rows.append(counts if covariates is None else np.hstack([counts, covariates[s][cells]]))
    return np.vstack(rows)

def joined(batch):
    """Return a copy of a batch in any output layout as one host array (counts, then covariates)."""
    if isinstance(batch, dict):
        batch = (batch['counts'], batch['covariates'])
    if isinstance(batch, tuple):
        batch = batch[0] if batch[1] is None else torch.cat(batch, 1)
    return batch.cpu().numpy().copy()  # A copy: the batch's ring buffer is reused

def small_ring(mode, backend):
    """Return small ring settings for the native backend's modes (the python backend has no ring to size)."""
    if backend == 'python':
        return {}
    return dict(prefetch_factor=1) if mode == 'gpu' else dict(prefetch_factor=1, threads=2)

def check_epoch(loader, epoch, paths, n_genes, covariates=None):
    """Assert one epoch's batches equal the reader's rows of the loader's blocks for that epoch."""
    got = [joined(b) for b in loader]
    blocks = loader._epoch_blocks(epoch)
    assert len(got) == len(loader) == len(blocks)
    for g, ids in zip(got, blocks):
        np.testing.assert_array_equal(g, expected_batch(paths, ids, n_genes, covariates))

@pytest.mark.parametrize('mode, device, backend', MODES)
@pytest.mark.parametrize('n_genes', [20, N_GENES])
def test_every_mode_gives_the_readers_rows(stores, mode, device, backend, n_genes):
    paths, covariates = stores
    with anntile.AnnTileLoader(paths, n_genes=n_genes, batch_size=4 * C, mode=mode, covariates=covariates,
                               device=device, seed=3,
                               backend=backend, shuffle=True, drop_last=True) as loader:
        assert loader.backend == backend and loader.batch_size == 4 * C and loader.drop_last
        for epoch in range(2):
            check_epoch(loader, epoch, paths, n_genes, covariates)

def test_epochs_cover_every_whole_block_once_in_a_pinned_order(stores):
    paths, _ = stores
    loader = anntile.AnnTileLoader(paths, n_genes=10, batch_size=4 * C, mode='backed', device='cpu', shuffle=True)
    loader.close()  # Epoch orders need no open loader
    assert len(loader) == 2 * WHOLE // 4
    assert loader._epoch_blocks(0)[:3].tolist() == [[2, 4, 30, 34], [3, 20, 21, 26], [0, 1, 11, 18]]
    seeded = anntile.AnnTileLoader(paths, n_genes=10, batch_size=4 * C, mode='backed', device='cpu',
                                   shuffle=True, seed=7)
    seeded.close()
    assert seeded._epoch_blocks(1)[:2].tolist() == [[0, 6, 15, 34], [12, 17, 19, 26]]
    for epoch in range(3):
        blocks = loader._epoch_blocks(epoch)
        assert sorted(blocks.ravel().tolist()) == list(range(2 * WHOLE))
        assert (np.diff(blocks, axis=1) > 0).all()
    assert not np.array_equal(loader._epoch_blocks(0), loader._epoch_blocks(1))

def test_iteration_advances_the_epoch_and_set_epoch_picks_one(stores):
    paths, _ = stores
    loader = anntile.AnnTileLoader(paths, n_genes=10, batch_size=4 * C, mode='backed', device='cpu', shuffle=True)
    first = [joined(b) for b in loader]
    assert loader.epoch == 1
    loader.set_epoch(0)
    again = [joined(b) for b in loader]
    assert all(np.array_equal(a, b) for a, b in zip(first, again))
    check_epoch(loader, 1, paths, 10)
    for bad in (-1, 1.5, True):
        with pytest.raises(ValueError, match='non-negative int'):
            loader.set_epoch(bad)
    loader.close()

@pytest.mark.parametrize('batch_size, sizes', [(4 * C, [32] * 9 + [12]), (40 * C, [300])])
def test_default_order_includes_every_cell(partial_stores, batch_size, sizes):
    paths, _ = partial_stores
    expected = np.vstack([source_adata(i).X[:, :10].toarray() for i in range(2)])
    with anntile.AnnTileLoader(paths, n_genes=10, batch_size=batch_size, mode='backed', device='cpu') as loader:
        for _ in range(2):
            batches = [joined(batch) for batch in loader]
            assert len(loader) == len(sizes)
            assert list(map(len, batches)) == sizes
            np.testing.assert_array_equal(np.vstack(batches), expected)

def test_shuffle_false_gives_source_order_and_warns_of_dropped_cells(partial_stores):
    paths, _ = partial_stores
    with pytest.warns(UserWarning, match=r'12 of 300 cells are dropped.*drop_last=False'):
        loader = anntile.AnnTileLoader(paths, n_genes=10, batch_size=4 * C, mode='backed', device='cpu', drop_last=True)
    with loader:
        expected = np.vstack([source_adata(i).X[:, :10].toarray() for i in range(2)])[:288]
        for _ in range(2):
            np.testing.assert_array_equal(np.vstack([joined(b) for b in loader]), expected)
    with pytest.warns(UserWarning, match='seed has no effect'):
        anntile.AnnTileLoader(paths, n_genes=10, batch_size=4 * C, mode='backed', device='cpu', seed=1).close()

@pytest.mark.parametrize('replace', [False, True])
def test_retained_iterator_releases_stopped_producer(stores, replace):
    paths, _ = stores
    with anntile.AnnTileLoader(paths, batch_size=2 * C, mode='backed', device='cpu',
                               shuffle=True, backend='python') as loader:
        stale = iter(loader)
        next(stale)
        producer = weakref.ref(loader._blocks.producer)
        if replace:
            iter(loader)
        else:
            loader.close()
        assert producer() is None
        with pytest.raises(RuntimeError, match='newer iteration' if replace else 'closed'):
            next(stale)

@pytest.mark.parametrize('mode, device, backend', MODES)
def test_an_early_stop_then_a_new_epoch_gives_that_epoch(stores, mode, device, backend):
    paths, covariates = stores
    loader = anntile.AnnTileLoader(paths, n_genes=N_GENES, batch_size=2 * C, mode=mode,
                                   covariates=covariates, device=device,
                                   shuffle=True, backend=backend, **small_ring(mode, backend))
    stale = iter(loader)
    next(stale)
    check_epoch(loader, 1, paths, N_GENES, covariates)
    with pytest.raises(RuntimeError, match='newer iteration'):
        next(stale)
    loader.close()
    loader.close()
    with pytest.raises(RuntimeError, match='closed'):
        iter(loader)

@pytest.mark.parametrize('mode, device, backend', MODES)
@pytest.mark.parametrize('with_covariates', [True, False])
def test_output_layouts_are_views_of_the_joined_batch(stores, mode, device, backend, with_covariates):
    paths, covariates = stores
    covariates = covariates if with_covariates else None
    batches = {}
    for output in ('tuple', 'dict', 'joined'):
        loader = anntile.AnnTileLoader(paths, n_genes=20, batch_size=2 * C, mode=mode,
                                       covariates=covariates, device=device, output=output,
                                       backend=backend, **small_ring(mode, backend))
        batches[output] = next(iter(loader))
        counts = {'tuple': lambda b: b[0], 'dict': lambda b: b['counts'], 'joined': lambda b: b}[output](
            batches[output])
        assert counts.device.type == torch.device(device).type
        if output != 'joined':
            cov = batches[output][1] if output == 'tuple' else batches[output]['covariates']
            assert (cov is None) == (not with_covariates)
            if cov is not None:
                assert cov.data_ptr() == counts.data_ptr() + 20 * 4  # The columns after the genes, same buffer
        np.testing.assert_array_equal(joined(batches[output]), expected_batch(paths, loader._epoch_blocks(0)[0], 20,
                                                                              covariates))
        loader.close()

@needs_cuda
@pytest.mark.parametrize('backend', [pytest.param('triton', marks=needs_triton), 'native', 'python'])
def test_closing_frees_the_gpu_memory(stores, backend):
    paths, covariates = stores
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    with anntile.AnnTileLoader(paths, n_genes=N_GENES, batch_size=2 * C, mode='gpu', covariates=covariates,
                               backend=backend) as loader:
        for batch in loader:
            pass
        assert loader._memory_bytes()['where'] == 'gpu' and torch.cuda.memory_allocated() > before
    del loader, batch  # A batch kept by the caller keeps its ring buffer
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == before

def test_cached_tail_bytes(partial_stores):
    paths, covariates = partial_stores
    with anntile.AnnTileLoader(paths, n_genes=10, batch_size=2 * C, mode='backed', device='cpu',
                               covariates=covariates) as loader:
        assert loader._memory_bytes()['tail'] == 2 * (N_CELLS % C) * (10 + 3) * 4

def test_memory_bytes_name_where_the_data_is(stores):
    paths, _ = stores
    with anntile.AnnTileLoader(paths, n_genes=10, batch_size=2 * C, mode='cpu', device='cpu') as loader:
        held = loader._memory_bytes()
    assert loader._blocks._host_views is None  # close() lets go of the host ring
    with anntile.AnnTileLoader(paths, n_genes=10, batch_size=2 * C, mode='backed', device='cpu') as loader:
        backed = loader._memory_bytes()
    assert held['where'] == 'ram' and held['data'] > 0 and held['index'] > 0
    assert backed['where'] == 'files' and backed['data'] == 0

@pytest.mark.parametrize('change, error, match', [
    (dict(mode='disk'), ValueError, 'mode must be one of gpu, cpu, backed'),
    (dict(output='list'), ValueError, 'output must be one of'),
    (dict(backend='cuda'), ValueError, 'backend must be one of'),
    (dict(reader='zarr'), ValueError, 'reader must be one of'),
    (dict(backend='native', reader='zstandard'), ValueError,
     "backend='native' reads the stores with reader='native', got reader='zstandard'.*backend='python'"),
    (dict(backend='python', reader='native'), ValueError,
     "backend='python' reads the stores with reader='zstandard', got reader='native'.*backend='native'"),
    (dict(mode='cpu', reader='zstandard'), ValueError, r"reader='native', got reader='zstandard': pass reader='auto'$"),
    (dict(batch_size=12), ValueError, 'positive multiple of the cells per block'),
    (dict(batch_size=0), ValueError, 'positive multiple'),
    (dict(batch_size=40 * C, drop_last=True), ValueError, 'more cells'),
    (dict(n_genes=0), ValueError, 'n_genes must be 1 to'),
    (dict(n_genes=N_GENES + 1), ValueError, 'n_genes must be 1 to'),
    (dict(covariates=[np.zeros((N_CELLS, 2))]), ValueError, 'one matrix per store'),
    (dict(covariates=[np.zeros((N_CELLS - 1, 2))] * 2), ValueError, 'a row per source cell'),
    (dict(seed=-1), ValueError, 'seed must be a non-negative int'),
    (dict(threads=0), ValueError, 'threads must be a positive int'),
    (dict(prefetch_factor=0), ValueError, 'prefetch_factor must be a positive int'),
    (dict(device='gpu'), ValueError, "device must be a torch device such as 'cuda' or 'cpu'"),
    (dict(device='cpu', mode='gpu'), ValueError, "mode='gpu' delivers batches to a CUDA device"),
    (dict(mode='cpu', backend='python'), NotImplementedError,
     "backend='python' makes batches in mode gpu and backed only"),
    (dict(mode='cpu', backend='triton'), NotImplementedError,
     "backend='triton' makes batches in mode gpu only.*backend='native'"),
    (dict(num_workers=4), TypeError, 'use threads'),
    (dict(generator=None), TypeError, 'use seed'),
    (dict(pin_memory=True), TypeError, 'pins its own buffers'),
    (dict(collate_fn=None), TypeError, 'not supported'),
    (dict(shufle=True), TypeError, 'unexpected keyword argument'),
])
def test_settings_it_cannot_honor_raise(stores, change, error, match):
    paths, _ = stores
    settings = dict(tiles=paths, n_genes=10, batch_size=2 * C, mode='backed', device='cpu') | change
    with pytest.raises(error, match=match):
        anntile.AnnTileLoader(**settings)

def test_strings_are_case_insensitive(stores):
    paths, _ = stores
    with anntile.AnnTileLoader(paths, n_genes=10, batch_size=2 * C, mode='Backed', device='cpu',
                               output='JOINED', backend='Native') as loader:
        assert (loader.mode, loader.output, loader.backend) == ('backed', 'joined', 'native')

def test_one_store_and_its_covariate_matrix_need_no_lists(stores):
    paths, covariates = stores
    tiles = anntile.open(paths[0])
    for cov in (covariates[0], torch.from_numpy(covariates[0]), covariates[0].tolist(), pd.DataFrame(covariates[0])):
        with anntile.AnnTileLoader(tiles, n_genes=10, batch_size=2 * C, mode='backed', device='cpu', covariates=cov,
                                   shuffle=True, seed=2) as loader:
            check_epoch(loader, 0, paths[:1], 10, covariates[:1])

def test_stores_must_agree(stores, tmp_path):
    paths, _ = stores
    anntile.write(source_adata(), tmp_path / 'other', **(SMALL | dict(cell_block=4)))
    with pytest.raises(ValueError, match='same cells per block'):
        anntile.AnnTileLoader([paths[0], tmp_path / 'other'], n_genes=10, batch_size=2 * C, mode='backed', device='cpu')
    adata = source_adata()
    adata.var_names = [f'other{i}' for i in range(N_GENES)]
    anntile.write(adata, tmp_path / 'renamed', **SMALL)
    with pytest.raises(ValueError, match='same first 10 genes'):
        anntile.AnnTileLoader([paths[0], tmp_path / 'renamed'], n_genes=10, batch_size=2 * C,
                              mode='backed', device='cpu')

@needs_cuda
def test_settings_without_effect_and_short_memory_warn(stores, monkeypatch):
    paths, _ = stores
    with pytest.warns(UserWarning, match="threads has no effect in mode='gpu'"):
        anntile.AnnTileLoader(paths, n_genes=10, batch_size=2 * C, mode='gpu', threads=4).close()
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda device=None: (1000, 10**10))
    with pytest.warns(UserWarning, match=r"look bigger than the free GPU memory.*mode='cpu'"):
        anntile.AnnTileLoader(paths, n_genes=10, batch_size=2 * C, mode='gpu').close()

def test_held_chunks_bigger_than_the_ram_warn(stores, monkeypatch):
    from anntile import dataset as dataset_module

    paths, _ = stores
    monkeypatch.setattr(dataset_module, 'available_ram_bytes', lambda: 10)
    with pytest.warns(UserWarning, match=r"look bigger than the available RAM.*mode='backed'"):
        anntile.AnnTileLoader(paths, n_genes=10, batch_size=2 * C, mode='cpu', device='cpu').close()

@pytest.mark.parametrize('meminfo', ['MemAvailable: 1 kB', 'MemTotal: 1 kB', OSError()])
def test_ram_check_reads_meminfo_once(monkeypatch, meminfo):
    from anntile import dataset

    read = Mock(side_effect=meminfo if isinstance(meminfo, OSError) else lambda path: StringIO(meminfo))
    monkeypatch.setattr(dataset, 'open', read, raising=False)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        dataset.warn_if_ram_short(1024)
    read.assert_called_once_with('/proc/meminfo')
    if meminfo == 'MemAvailable: 1 kB':
        with pytest.warns(UserWarning, match='available RAM'):
            dataset.warn_if_ram_short(1025)

def test_a_failed_load_closes_what_it_opened(stores, monkeypatch):
    from anntile._store_index import NativeStore

    paths, _ = stores
    closed = []
    close = NativeStore.close
    monkeypatch.setattr(NativeStore, 'close', lambda self: (closed.append(self), close(self)))
    holds = iter([None, MemoryError('no RAM')])

    def hold(self, threads=None):
        error = next(holds)
        if error is not None:
            raise error

    monkeypatch.setattr(NativeStore, 'hold', hold)
    with pytest.raises(MemoryError, match='no RAM'):
        anntile.AnnTileLoader(paths, n_genes=10, batch_size=2 * C, mode='cpu', device='cpu')
    assert len(closed) == 2  # Both stores opened, the first held, the second failing to hold

def test_a_missing_native_library_names_the_fix_and_auto_falls_back_to_python(stores, tmp_path, monkeypatch):
    paths, covariates = stores
    monkeypatch.setattr(_native, 'LIB_DIR', tmp_path)
    _native.cpu_library.cache_clear()
    try:
        with pytest.raises(_native.NativeLibraryMissing, match="wheel for Linux.*backend='python'"):
            anntile.AnnTileLoader(paths, n_genes=10, batch_size=2 * C, mode='backed', device='cpu', backend='native')
        with pytest.raises(RuntimeError, match=r"no backend can make mode='cpu' batches here.*wheel for Linux.*"
                                               r"python: backend='python' makes batches in mode gpu and backed only"):
            anntile.AnnTileLoader(paths, n_genes=10, batch_size=2 * C, mode='cpu', device='cpu')
        with pytest.warns(UserWarning, match="backend='auto' chose the slow pure-Python backend"):
            loader = anntile.AnnTileLoader(paths, n_genes=10, batch_size=2 * C, mode='backed',
                                           device='cpu', covariates=covariates)
        with loader:
            assert loader.backend == 'python'
            check_epoch(loader, 0, paths, 10, covariates)
    finally:
        monkeypatch.undo()
        _native.cpu_library.cache_clear()

def remove_the_gpu_library(monkeypatch):
    """Make the native GPU library fail to load, as where nvCOMP or a CUDA driver is missing."""
    def missing():
        raise _native.NativeLibraryMissing("no GPU library")

    monkeypatch.setattr(_native, 'gpu_library', missing)

@needs_cuda
def test_without_triton_or_the_gpu_library_auto_makes_gpu_batches_with_python(stores, monkeypatch):
    paths, covariates = stores
    remove_the_gpu_library(monkeypatch)
    monkeypatch.setitem(sys.modules, 'triton', None)  # As when Triton is not installed
    with pytest.raises(_native.NativeLibraryMissing, match="no GPU library; or pass backend='triton', or "
                                                           "backend='python'"):
        anntile.AnnTileLoader(paths, n_genes=10, batch_size=2 * C, mode='gpu', backend='native')
    with pytest.warns(UserWarning, match="backend='auto' chose the slow pure-Python backend: neither the native "
                                         "library nor Triton can run here"):
        loader = anntile.AnnTileLoader(paths, n_genes=10, batch_size=2 * C, mode='gpu', covariates=covariates)
    with loader:
        assert loader.backend == 'python'
        check_epoch(loader, 0, paths, 10, covariates)

@needs_cuda
def test_auto_picks_native_in_every_mode(stores):
    paths, _ = stores
    with warnings.catch_warnings():
        warnings.simplefilter('error')  # The choice does not warn
        for mode in ('gpu', 'cpu', 'backed'):
            with anntile.AnnTileLoader(paths, n_genes=10, batch_size=2 * C, mode=mode) as loader:
                assert loader.backend == 'native'

@needs_cuda
@needs_triton
def test_without_the_gpu_library_auto_makes_gpu_batches_with_triton(stores, monkeypatch):
    paths, covariates = stores
    remove_the_gpu_library(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter('error')  # Triton is fast: no warning
        loader = anntile.AnnTileLoader(paths, n_genes=10, batch_size=2 * C, mode='gpu', covariates=covariates)
    with loader:
        assert loader.backend == 'triton'
        check_epoch(loader, 0, paths, 10, covariates)

@needs_cuda
def test_without_triton_the_triton_backend_names_the_fix(stores, monkeypatch):
    paths, _ = stores
    monkeypatch.setitem(sys.modules, 'triton', None)
    with pytest.raises(ImportError, match=r"backend='triton' needs Triton.*backend='native'"):
        anntile.AnnTileLoader(paths, n_genes=10, batch_size=2 * C, mode='gpu', backend='triton')

@needs_cuda
@needs_triton
@pytest.mark.parametrize('failure', ['no compiler', 'ptxas'])
def test_where_triton_cannot_build_its_kernel_it_names_the_fix_and_auto_passes_it_by(stores, monkeypatch, failure):
    paths, _ = stores

    class PTXASError(Exception):  # As Triton raises when its ptxas cannot compile for this GPU
        __module__ = 'triton.runtime.errors'

    def failed_launch(device):
        if failure == 'no compiler':
            raise RuntimeError("Failed to find C compiler. Please specify via CC environment variable.")
        raise PTXASError('ptxas fatal: Value sm_200 is not defined for option gpu-name')

    monkeypatch.setattr('anntile._triton_tiles.launch_dummy', failed_launch)
    match = {'no compiler': r"could not build its kernel launcher.*C compiler.*backend='native'",
             'ptxas': r"cannot compile or run its kernel here.*backend='native'"}[failure]
    with pytest.raises(RuntimeError, match=match):
        anntile.AnnTileLoader(paths, n_genes=10, batch_size=2 * C, mode='gpu', backend='triton')
    # Without the GPU library either, auto passes Triton by to the python backend
    remove_the_gpu_library(monkeypatch)
    with pytest.warns(UserWarning, match="backend='auto' chose the slow pure-Python backend"):
        loader = anntile.AnnTileLoader(paths, n_genes=10, batch_size=2 * C, mode='gpu')
    with loader:
        assert loader.backend == 'python'

@needs_cuda
@needs_triton
def test_the_triton_backend_gives_the_native_backends_batches(stores):
    paths, covariates = stores
    epochs = {}
    for backend in ('triton', 'native'):
        with anntile.AnnTileLoader(paths, n_genes=N_GENES, batch_size=4 * C, mode='gpu',
                                   covariates=covariates, shuffle=True, seed=5,
                                   backend=backend) as loader:
            epochs[backend] = [[joined(b) for b in loader] for _ in range(2)]
    for triton, native in zip(epochs['triton'], epochs['native'], strict=True):
        assert len(triton) == len(native)
        assert all(np.array_equal(t, n) for t, n in zip(triton, native))

def test_the_reader_follows_the_backend(stores):
    paths, _ = stores
    for backend, reader in (('native', 'native'), ('python', 'zstandard')):
        for asked in ('auto', reader.upper()):  # 'auto' or the backend's own reader, in any case
            with anntile.AnnTileLoader(paths, n_genes=10, batch_size=2 * C, mode='backed', device='cpu',
                                       backend=backend,
                                       reader=asked) as loader:
                assert loader.reader == reader

@needs_cuda
def test_auto_in_gpu_mode_takes_another_reader_only_with_backend_triton(stores):
    paths, _ = stores
    # 'auto' chooses native, which reads through its own reader: the error names the backends that take this one
    with pytest.raises(ValueError, match="backend='native' reads the stores with reader='native', got "
                                         "reader='zstandard'.*backend='triton' or backend='python'"):
        anntile.AnnTileLoader(paths, n_genes=10, batch_size=2 * C, mode='gpu', reader='zstandard')

@needs_cuda
@needs_triton
def test_the_triton_backend_reads_through_the_reader_asked_for(stores, tmp_path, monkeypatch):
    paths, covariates = stores
    epochs = {}
    for asked, reader in (('auto', 'native'), ('native', 'native'), ('zstandard', 'zstandard')):
        with anntile.AnnTileLoader(paths, n_genes=N_GENES, batch_size=4 * C, mode='gpu',
                                   covariates=covariates, shuffle=True, seed=5,
                                   backend='triton',
                                   reader=asked) as loader:
            assert loader.reader == reader
            epochs[asked] = [joined(b) for b in loader]
    for other in ('native', 'zstandard'):
        assert all(np.array_equal(a, b) for a, b in zip(epochs['auto'], epochs[other], strict=True))

    # Without the native library, auto reads through zstandard, and an explicit native reader names the fix
    monkeypatch.setattr(_native, 'LIB_DIR', tmp_path)
    _native.cpu_library.cache_clear()
    try:
        with anntile.AnnTileLoader(paths, n_genes=10, batch_size=2 * C, mode='gpu', backend='triton') as loader:
            assert loader.reader == 'zstandard'
        with pytest.raises(_native.NativeLibraryMissing, match="reader='native' cannot run here.*reader='zstandard'"):
            anntile.AnnTileLoader(paths, n_genes=10, batch_size=2 * C, mode='gpu', backend='triton', reader='native')
    finally:
        monkeypatch.undo()
        _native.cpu_library.cache_clear()

@needs_cuda
def test_python_gpu_batches_without_nvcomps_python_package_name_the_extra(stores, monkeypatch):
    paths, _ = stores
    monkeypatch.setitem(sys.modules, 'nvidia.nvcomp', None)  # As when the package is not installed
    with pytest.raises(ImportError, match=r'nvCOMP\'s Python package.*uv pip install "anntile\[torch\]"'):
        anntile.AnnTileLoader(paths, n_genes=10, batch_size=2 * C, mode='gpu', backend='python')

def test_the_python_backend_gives_the_native_backends_batches(stores, tmp_path):
    paths, covariates = stores
    # Stores of different sizes too, so a store's first block id is not a multiple of one store's blocks
    anntile.write(source_adata(2)[:100].copy(), tmp_path / 'short', **SMALL)
    short = np.random.default_rng(2).random((100, 3)).astype(np.float32)
    for tiles, cov in (([paths[0], tmp_path / 'short', paths[1]], [covariates[0], short, covariates[1]]),
                       (paths, covariates)):
        epochs = {}
        for backend in ('native', 'python'):
            with anntile.AnnTileLoader(tiles, n_genes=N_GENES, batch_size=4 * C, mode='backed',
                                       covariates=cov, device='cpu',
                                       shuffle=True, seed=5,
                                       backend=backend) as loader:
                epochs[backend] = [[joined(b) for b in loader] for _ in range(2)]
                memory = loader._memory_bytes()
        assert memory['data'] == memory['index'] == 0  # The python backend holds nothing
        for native, python in zip(epochs['native'], epochs['python']):
            assert len(native) == len(python)
            assert all(np.array_equal(n, p) for n, p in zip(native, python))

def test_settings_without_effect_on_the_python_backend_warn(stores):
    paths, _ = stores
    with pytest.warns(UserWarning, match="threads has no effect with backend='python'"):
        anntile.AnnTileLoader(paths, n_genes=10, batch_size=2 * C, mode='backed', device='cpu',
                              backend='python', threads=4).close()
    with pytest.warns(UserWarning, match="prefetch_factor has no effect with backend='python'"):
        anntile.AnnTileLoader(paths, n_genes=10, batch_size=2 * C, mode='backed', device='cpu',
                              backend='python', prefetch_factor=4).close()

def test_without_cuda_or_on_rocm_the_errors_name_the_fix(stores, monkeypatch):
    paths, _ = stores
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(ValueError, match="mode='backed' can deliver batches with device='cpu'"):
        anntile.AnnTileLoader(paths, n_genes=10, batch_size=2 * C, mode='backed')
    monkeypatch.setattr(torch.version, 'hip', '6.2')
    with pytest.raises(NotImplementedError, match='ROCm'):
        anntile.AnnTileLoader(paths, n_genes=10, batch_size=2 * C, mode='backed', device='cpu')

@pytest.mark.parametrize('mode, device, backend', MODES)
def test_a_tiny_training_loop_runs_an_epoch(stores, mode, device, backend):
    paths, covariates = stores
    torch.manual_seed(0)
    model = torch.nn.Linear(N_GENES + 3, 1).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-6)
    steps = 0
    with anntile.AnnTileLoader(paths, n_genes=N_GENES, batch_size=2 * C, mode=mode, covariates=covariates,
                               device=device,
                               output='joined', backend=backend) as loader:
        for batch in loader:
            loss = model(torch.log1p(batch)).square().mean()  # log1p: counts reach 65,535
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            steps += 1
    assert steps == len(loader) and torch.isfinite(loss)

@pytest.mark.parametrize('mode, device, backend', [
    ('cpu', 'cpu', 'auto'), ('backed', 'cpu', 'auto'), ('cpu', 'cpu', 'native'), ('backed', 'cpu', 'native'),
    pytest.param('gpu', 'cuda', 'native', marks=needs_cuda),
    pytest.param('gpu', 'cuda', 'auto', marks=needs_cuda),
    pytest.param('gpu', 'cuda', 'triton', marks=[needs_cuda, needs_triton]),
])
@pytest.mark.parametrize('as_views', [False, True])
def test_selected_genes(tmp_path, mode, device, as_views, backend):
    """Two different panels must give aligned counts and keep the same rows of covariates."""
    names = ['gene35', 'gene0', 'gene17']
    stores, expected, covariates = [], [], []
    for seed in (0, 1):
        data = source_adata(seed)
        if seed:
            data = data[:, -2::-1].copy()
        path = tmp_path / str(seed)
        anntile.write(data, path, **SMALL)
        tiles = anntile.open(path)
        stores.append(tiles[:, ::-1][:, names] if as_views else tiles)
        cov = (seed * N_CELLS + np.arange(N_CELLS, dtype=np.float32))[:, None]
        covariates.append(cov)
        expected.append(np.column_stack([data[:, names].X.toarray(), cov]))
    options = {} if as_views else dict(genes=names)
    with anntile.AnnTileLoader(stores, batch_size=4 * C, mode=mode, device=device, covariates=covariates,
                               backend=backend, shuffle=True, **options) as loader:
        assert loader.n_genes == len(names)
        assert loader.backend == ('native' if backend == 'auto' else backend)
        for _ in range(2):
            actual = np.vstack([joined(batch) for batch in loader])
            np.testing.assert_array_equal(actual[np.argsort(actual[:, -1])], np.vstack(expected))

def test_gene_slice(stores):
    paths, _ = stores
    tiles = anntile.open(paths[0])
    with anntile.AnnTileLoader(tiles, batch_size=C, mode='backed', device='cpu', genes=slice(-1, 4, -7),
                               shuffle=False) as loader:
        np.testing.assert_array_equal(joined(next(iter(loader))), tiles.X.read(cells=np.arange(C)).toarray()[:, -1:4:-7])

def test_invalid_gene_selection(stores):
    paths, _ = stores
    options = dict(tiles=paths, batch_size=C, mode='backed', device='cpu')
    with pytest.raises(ValueError, match='n_genes'):
        anntile.AnnTileLoader(**options, genes=['gene2'], n_genes=1)
    with pytest.raises(KeyError, match='missing'):
        anntile.AnnTileLoader(**options, genes=['missing'])
    for genes in ([], ['gene1', 'gene1']):
        with pytest.raises(ValueError, match='genes'):
            anntile.AnnTileLoader(**options, genes=genes)

@pytest.mark.parametrize('mode, device, backend', [
    ('cpu', 'cpu', 'python'), ('backed', 'cpu', 'python'),
    pytest.param('gpu', 'cuda', 'triton', marks=[needs_cuda, needs_triton]),
])
def test_selected_reads(stores, mode, device, backend, monkeypatch):
    """Skip the middle gene block and visit selected blocks only at load time for resident modes."""
    paths, _ = stores
    tiles = anntile.open(paths[0], mode='backed')
    columns = [35, 1]
    expected = tiles.X.read(genes=columns).toarray()[:WHOLE * C]
    reads = []
    original = tiles.X._matrix.block_entries

    def record(blocks, colmap, touched, **options):
        np.testing.assert_array_equal(touched, [0, 2])
        np.testing.assert_array_equal(np.flatnonzero(colmap >= 0), [1, 35])
        reads.extend(blocks)
        return original(blocks, colmap, touched, **options)

    monkeypatch.setattr(tiles.X._matrix, 'block_entries', record)
    with anntile.AnnTileLoader(tiles, genes=columns, batch_size=C, mode=mode, backend=backend,
                               device=device, shuffle=False) as loader:
        assert loader.backend == backend
        loaded = len(reads)
        assert loaded == (0 if mode == 'backed' else WHOLE)
        for epoch in (1, 2):
            np.testing.assert_array_equal(np.vstack([joined(batch) for batch in loader]), expected)
            assert len(reads) == (epoch * WHOLE if mode == 'backed' else loaded)


@pytest.mark.parametrize('selection', [dict(n_genes=3), dict(genes=slice(3))])
def test_prefix_allows_duplicate_names(tmp_path, selection):
    data = source_adata()
    data.var_names = ['same'] * data.n_vars
    path = tmp_path / 'duplicates'
    anntile.write(data, path, **SMALL)
    with anntile.AnnTileLoader(path, **selection, batch_size=C, mode='backed', backend='python',
                               device='cpu', shuffle=False) as loader:
        np.testing.assert_array_equal(joined(next(iter(loader))), data.X[:C, :3].toarray())

@pytest.mark.parametrize('mode, device', [('cpu', 'cpu'), ('backed', 'cpu'),
                                          pytest.param('gpu', 'cuda', marks=needs_cuda)])
@pytest.mark.parametrize('columns', [[21, 20], [36, 0, 1, 17], [17, 3, 9, 0, 34]])
def test_native_panel(stores, mode, device, columns):
    paths, cov = stores
    t = anntile.open(paths[0])
    with anntile.AnnTileLoader(t, genes=columns, batch_size=C, mode=mode, backend='native',
                               covariates=cov[0], device=device, shuffle=False) as loader:
        assert loader.backend == 'native'
        rows = np.arange(WHOLE * C)
        expected = np.column_stack([t.X.read(cells=rows, genes=columns).toarray(), cov[0][rows]])
        np.testing.assert_array_equal(np.vstack([joined(batch) for batch in loader]), expected)

@pytest.mark.parametrize('mode', ['cpu', 'backed'])
@pytest.mark.parametrize('old_library', [False, True])
def test_panel_fallback(stores, mode, old_library, monkeypatch):
    """Host panels still work without a library or with a library that only supports prefixes."""
    def library():
        if old_library:
            return object()
        raise _native.NativeLibraryMissing('missing library')

    tiles = anntile.open(stores[0][0])
    expected = tiles.X.read(cells=np.arange(C), genes=[35, 1]).toarray()
    monkeypatch.setattr(_native, 'cpu_library', library)
    options = dict(tiles=tiles, genes=[35, 1], batch_size=C, mode=mode, device='cpu', shuffle=False)
    with pytest.raises(_native.NativeLibraryMissing):
        anntile.AnnTileLoader(**options, backend='native')
    with anntile.AnnTileLoader(**options) as loader:
        assert loader.backend == 'python'
        np.testing.assert_array_equal(joined(next(iter(loader))), expected)

@needs_cuda
@needs_triton
def test_gpu_panel_fallback(stores, monkeypatch):
    """Without native GPU support, Triton is the only alternative for non-prefix panels."""
    remove_the_gpu_library(monkeypatch)
    tiles = anntile.open(stores[0][0])
    options = dict(tiles=tiles, genes=[35, 1], batch_size=C, mode='gpu', shuffle=False)
    with pytest.raises(_native.NativeLibraryMissing, match="backend='triton'") as error:
        anntile.AnnTileLoader(**options, backend='native')
    assert "backend='python'" not in str(error.value)
    with anntile.AnnTileLoader(**options) as loader:
        assert loader.backend == 'triton'
        expected = tiles.X.read(cells=np.arange(C), genes=[35, 1]).toarray()
        np.testing.assert_array_equal(joined(next(iter(loader))), expected)

@needs_cuda
def test_panel_reader_suggests_supported_backends(stores):
    with pytest.raises(ValueError, match="backend='triton'") as error:
        anntile.AnnTileLoader(stores[0][0], genes=[35, 1], batch_size=C, mode='gpu',
                              backend='native', reader='zstandard')
    assert "backend='python'" not in str(error.value)

@pytest.mark.parametrize('mode, device, backend', MODES)
@pytest.mark.parametrize('drop_last', [False, True])
def test_global_tail(partial_stores, mode, device, backend, drop_last):
    """Covariates identify each cell independently of how the loader groups it."""
    paths, _ = partial_stores
    ids = np.arange(2 * N_CELLS, dtype=np.float32)
    cov = np.split(ids[:, None], 2)
    counts = np.vstack([source_adata(i).X[:, :10].toarray() for i in range(2)])
    with anntile.AnnTileLoader(paths, n_genes=10, batch_size=4 * C, mode=mode, covariates=cov,
                               device=device, shuffle=True, seed=7,
                               backend=backend, drop_last=drop_last) as loader:
        epochs = []
        # Epoch 13 leaves the remainder in place. Epoch 20 ends with a cached block alone.
        for epoch in (0, 1, 2, 13, 20, 0):
            loader.set_epoch(epoch)
            batches = [joined(b) for b in loader]
            assert len(batches) == len(loader)
            assert list(map(len, batches)) == [32] * 9 + ([] if drop_last else [12])
            actual = np.vstack(batches)
            order = actual[:, -1].astype(int)
            # Pack the two six-cell tails after the whole blocks. Choose the remainder
            # by row, wrapping within the chosen block, then sort blocks within each batch.
            packed = np.r_[0:144, 150:294, 144:150, 294:300]
            rng = np.random.default_rng([7, epoch])
            perm = rng.permutation(37)
            block, shift = divmod(rng.integers(len(packed)), C)
            if block < 37:
                indices = block * C + (shift + np.arange(C)) % C
                rotated = packed[indices]
                packed[block * C:(block + 1) * C] = np.r_[packed[-4:], rotated[4:]]
                packed[-4:] = rotated[:4]
            expected = np.concatenate([packed[b * C:b * C + C] for i in range(0, 37, 4)
                                       for b in sorted(perm[i:i + 4])] + [packed[-4:]])
            np.testing.assert_array_equal(order, expected[:len(order)])
            assert len(np.unique(order)) == len(order)
            np.testing.assert_array_equal(actual[:, :-1], counts[order])
            if not drop_last:
                np.testing.assert_array_equal(np.sort(order), ids)
            epochs.append(order)
        np.testing.assert_array_equal(epochs[0], epochs[-1])
        assert not np.array_equal(epochs[0], epochs[1])
        np.testing.assert_array_equal(np.unique(epochs), ids)

@pytest.mark.parametrize('drop_last', [False, True])
@pytest.mark.parametrize('backend', ['native', 'python'])
def test_two_tails_complete_second_batch(tmp_path, drop_last, backend):
    paths, expected = [], []
    for i, size in enumerate((513, 511)):
        data = source_adata(i)[np.arange(size) % N_CELLS].copy()
        data.obs_names = [str(j) for j in range(size)]
        paths.append(tmp_path / str(i))
        anntile.write(data, paths[-1], **SMALL)
        expected.append(data.X.toarray())
    with anntile.AnnTileLoader(paths, n_genes=N_GENES, batch_size=512, mode='backed', device='cpu', backend=backend,
                               shuffle=False, drop_last=drop_last) as loader:
        batches = [joined(batch) for batch in loader]
        assert len(loader) == 2 and list(map(len, batches)) == [512, 512]
        np.testing.assert_array_equal(np.vstack(batches), np.vstack(expected))

@pytest.mark.parametrize('sizes', [(3, 4), (8, 16), (3, 20)])
def test_short_stores_and_final_batch(tmp_path, sizes):
    paths, expected = [], []
    for i, size in enumerate(sizes):
        data = source_adata(i)[:size].copy()
        paths.append(tmp_path / str(i))
        anntile.write(data, paths[-1], **SMALL)
        expected.append(data.X.toarray())
    with anntile.AnnTileLoader(paths, n_genes=N_GENES, batch_size=16, mode='cpu', device='cpu',
                               shuffle=False, drop_last=False) as loader:
        batches = [joined(batch) for batch in loader]
        assert len(loader) == len(batches) == (sum(sizes) + 15) // 16
        np.testing.assert_array_equal(np.vstack(batches), np.vstack(expected))

@pytest.mark.parametrize('shuffle', [False, True])
def test_partial_epoch_lifetime(partial_stores, shuffle):
    paths, _ = partial_stores
    with anntile.AnnTileLoader(paths, n_genes=10, batch_size=4 * C, mode='backed', device='cpu', backend='python',
                               shuffle=shuffle, drop_last=False) as loader:
        stale = iter(loader)
        first = joined(next(stale))
        loader.set_epoch(0)
        active = iter(loader)
        np.testing.assert_array_equal(joined(next(active)), first)
        with pytest.raises(RuntimeError, match='newer iteration'):
            next(stale)
    with pytest.raises(RuntimeError, match='closed'):
        next(active)

@pytest.mark.parametrize('shuffle', [False, True])
@pytest.mark.parametrize('repeats', [1, 3])
def test_tail_only_cache_survives_mutation(tmp_path, repeats, shuffle):
    path = tmp_path / 'tail'
    anntile.write(source_adata()[:4].copy(), path, **SMALL)
    with anntile.AnnTileLoader([path] * repeats, n_genes=10, batch_size=C, mode='backed', device='cpu',
                               output='joined', shuffle=shuffle, drop_last=False) as loader:
        before = [batch.clone() for batch in loader]
        assert loader._memory_bytes()['tail'] == repeats * 4 * 10 * 4
        loader.set_epoch(0)
        for batch in loader:
            batch.fill_(-1)
        loader.set_epoch(0)
        torch.testing.assert_close([batch.clone() for batch in loader], before)

def test_shuffle_can_drop_any_cell_in_a_single_block(tmp_path):
    data = source_adata()[:C + 2].copy()
    ids = np.arange(C + 2, dtype=np.float32)[:, None]
    path = tmp_path / 'single'
    anntile.write(data, path, **SMALL)
    with anntile.AnnTileLoader(path, n_genes=10, batch_size=C, mode='backed', covariates=ids, device='cpu',
                               shuffle=True, seed=17, backend='python', drop_last=True) as loader:
        visits = np.zeros(len(data), dtype=int)
        for _ in range(64):
            counts, cov = next(iter(loader))
            rows = cov[:, 0].numpy().astype(int)
            assert len(np.unique(rows)) == C
            np.testing.assert_array_equal(counts.numpy(), data.X[rows, :10].toarray())
            visits[rows] += 1
        assert np.all((visits > 0) & (visits < 64))

@pytest.mark.parametrize('mode, device, backend', MODES)
def test_dataset_reuse_matches_loading_from_paths(tmp_path, mode, device, backend):
    paths = [tmp_path / 'first', tmp_path / 'second']
    sizes = [3 * C + 2, 5 * C + 3]
    for seed, (path, size) in enumerate(zip(paths, sizes)):
        anntile.write(source_adata(seed)[:size].copy(), path, **SMALL)
    covariates = np.split(np.arange(sum(sizes), dtype=np.float32)[:, None], sizes[:1])
    selection = dict(n_genes=3) if backend == 'python' else dict(genes=[35, 0, 17])
    options = dict(mode=mode, device=device, backend=backend, covariates=covariates, **selection)
    with anntile.AnnTileDataset(paths, **options) as dataset:
        assert len(dataset) == sum(sizes)
        assert dataset.n_genes == 3 and dataset.cell_block == C
        with anntile.AnnTileLoader(dataset, batch_size=C) as first:
            active = iter(first)
            next(active)
        for shuffle, size in [(False, 2 * C), (True, 3 * C)]:
            batches = dict(batch_size=size, shuffle=shuffle, seed=7 if shuffle else None)
            with anntile.AnnTileLoader(paths, **options, **batches) as direct:
                assert (dataset.backend, dataset.reader) == (direct.backend, direct.reader)
                expected = [joined(batch) for batch in direct]
            with anntile.AnnTileLoader(dataset, **batches) as borrowed:
                for batch, rows in zip(borrowed, expected, strict=True):
                    np.testing.assert_array_equal(joined(batch), rows)

def test_dataset_allows_one_loader_until_close(stores):
    with anntile.AnnTileDataset(stores[0], n_genes=10, mode='cpu', device='cpu') as dataset:
        with pytest.raises(ValueError, match='positive multiple'):
            anntile.AnnTileLoader(dataset, batch_size=0)
        with anntile.AnnTileLoader(dataset, batch_size=C) as first:
            with pytest.raises(RuntimeError):
                anntile.AnnTileLoader(dataset, batch_size=C)
            with pytest.raises(RuntimeError):
                dataset.close()
            expected = joined(next(iter(first)))
        with anntile.AnnTileLoader(dataset, batch_size=2 * C) as second:
            np.testing.assert_array_equal(joined(next(iter(second)))[:C], expected)
    dataset.close()
    with pytest.raises(RuntimeError, match='closed'):
        anntile.AnnTileLoader(dataset, batch_size=C)

def test_dataset_holds_each_cpu_store_once(stores, monkeypatch):
    from anntile._store_index import NativeStore

    paths, _ = stores
    held, closed = [], []
    hold, close = NativeStore.hold, NativeStore.close

    def record_hold(self, *, threads):
        hold(self, threads=threads)
        held.append(self)

    def record_close(self):
        closed.append(self)
        close(self)

    monkeypatch.setattr(NativeStore, 'hold', record_hold)
    monkeypatch.setattr(NativeStore, 'close', record_close)
    with anntile.AnnTileDataset(paths, n_genes=10, mode='cpu', device='cpu', backend='native') as dataset:
        assert len(set(held)) == len(paths)
        for size in (C, 2 * C):
            with anntile.AnnTileLoader(dataset, batch_size=size) as loader:
                assert sum(len(joined(batch)) for batch in loader) == len(dataset)
            assert len(held) == len(paths)
            assert not closed
    assert len(closed) == len(paths) and set(closed) == set(held)

def test_dataset_can_retry_after_buffer_allocation_fails(stores, monkeypatch):
    from anntile._cpu_producer import HostRing

    def fail_allocation(*args, **kwargs):
        raise MemoryError('no buffer space')

    with anntile.AnnTileDataset(stores[0], n_genes=10, mode='cpu', device='cpu', backend='native') as dataset:
        with monkeypatch.context() as patch:
            patch.setattr(HostRing, '__init__', fail_allocation)
            with pytest.raises(MemoryError, match='no buffer space'):
                anntile.AnnTileLoader(dataset, batch_size=2 * C)
        with anntile.AnnTileLoader(dataset, batch_size=C) as loader:
            np.testing.assert_array_equal(joined(next(iter(loader))), expected_batch(stores[0], [0], 10))

@pytest.mark.parametrize('size', [C + 1, (WHOLE + 1) * C])
def test_invalid_batch_precedes_storage_load(stores, monkeypatch, size):
    def unexpected_load(*args):
        pytest.fail("loaded counts before checking the batch size")

    monkeypatch.setattr(anntile.AnnTileDataset, '_load_host', unexpected_load)
    with pytest.raises(ValueError, match='positive multiple|more cells'):
        anntile.AnnTileLoader(stores[0][0], n_genes=10, batch_size=size, drop_last=True,
                              mode='cpu', device='cpu', backend='native')

@pytest.mark.parametrize('shuffle', [False, True])
@pytest.mark.parametrize('mode, device, backend', [('cpu', 'cpu', 'native'), ('backed', 'cpu', 'python'),
                                                   pytest.param('gpu', 'cuda', 'native', marks=needs_cuda)])
def test_packed_prefix_and_covariates_follow_source(tmp_path, shuffle, mode, device, backend):
    path = tmp_path / 'packed'
    data = source_adata()
    anntile.write(data, path, gene_order=[35, 2], **(SMALL | dict(cell_order='shuffle', seed=8)))
    cov = np.arange(N_CELLS, dtype=np.float32)[:, None]
    with anntile.AnnTileLoader(path, n_genes=3, batch_size=2 * C, mode=mode, covariates=cov, device=device,
                               backend=backend,
                               shuffle=shuffle) as loader:
        actual = np.vstack([joined(batch) for batch in loader])
    if shuffle:
        actual = actual[np.argsort(actual[:, -1])]
    np.testing.assert_array_equal(actual, np.column_stack([data.X[:, :3].toarray(), cov]))

def test_ordered_reuse_across_permuted_stores(tmp_path):
    sources = [source_adata(1), source_adata(2)]
    paths = [tmp_path / 'first', tmp_path / 'second']
    for data, path in zip(sources, paths):
        anntile.write(data, path, **(SMALL | dict(cell_order=np.roll(np.arange(N_CELLS), 7))))
    with anntile.AnnTileDataset(paths, genes=[2, 5], mode='cpu', device='cpu') as dataset:
        with anntile.AnnTileLoader(dataset, batch_size=2 * C, drop_last=True) as loader:
            actual = np.vstack([joined(batch) for batch in loader])
    expected = np.vstack([data.X[:, [2, 5]].toarray() for data in sources])
    np.testing.assert_array_equal(actual, expected[:len(expected) // (2 * C) * (2 * C)])

def test_source_order_skips_unused_preload(tmp_path, monkeypatch):
    path = tmp_path / 'permuted'
    anntile.write(source_adata(), path, **(SMALL | dict(cell_order='shuffle')))

    def unexpected_load(*args):
        pytest.fail("ordered indexed reads should not preload compressed blocks")

    monkeypatch.setattr(anntile.AnnTileDataset, '_load_host', unexpected_load)
    with anntile.AnnTileLoader(path, batch_size=C, mode='cpu', device='cpu', backend='native') as loader:
        np.testing.assert_array_equal(joined(next(iter(loader))), source_adata().X[:C].toarray())

def test_paths_skip_resident_preload(stores, monkeypatch):
    def unexpected_load(*args, **kwargs):
        pytest.fail('a training path should open backed')

    monkeypatch.setattr(anntile.AnnTile, 'to_memory', unexpected_load)
    with anntile.AnnTileDataset(stores[0], mode='cpu', device='cpu') as dataset:
        assert all(t.isbacked for t in dataset._tiles)

@pytest.mark.parametrize('panel', [False, True])
def test_native_cpu_borrows_resident_counts(tmp_path, panel):
    path = tmp_path / 'training'
    data = source_adata()
    anntile.write(data, path, **SMALL)
    tile = anntile.open(path, mode='backed')
    if panel:
        tile = tile[:, [36, 0]]
        data = data[:, [36, 0]]
    resident = tile.to_memory()
    path.rename(tmp_path / 'moved')
    with anntile.AnnTileLoader(resident, batch_size=2 * C, mode='cpu', device='cpu',
                               output='joined', backend='native') as loader:
        assert loader._memory_bytes()['data'] == 0
        for _ in range(2):
            np.testing.assert_array_equal(loader.map_batches(lambda x: x).numpy(), data.X.toarray())
    np.testing.assert_array_equal(resident.X.toarray(), data.X.toarray())

def test_reusable_dataset_snapshots_shuffled_covariates(tmp_path):
    path = tmp_path / 's'
    anntile.write(source_adata(), path, **(SMALL | dict(cell_order='shuffle', seed=8)))
    expected = np.arange(N_CELLS, dtype=np.float32)[:, None]
    cov = expected.copy()
    with anntile.AnnTileDataset(path, mode='cpu', device='cpu', covariates=cov) as dataset:
        cov.fill(-1)
        with anntile.AnnTileLoader(dataset, batch_size=C, shuffle=False) as loader:
            with pytest.warns(UserWarning, match='indexed reads'):
                np.testing.assert_array_equal(np.vstack([c.numpy().copy() for _, c in loader]), expected)
        with anntile.AnnTileLoader(dataset, batch_size=C, shuffle=True) as loader:
            actual = np.vstack([c.numpy().copy() for _, c in loader])
            np.testing.assert_array_equal(np.sort(actual, axis=0), expected)

@needs_cuda
def test_gpu_training_warns_about_two_representations(stores):
    tile = anntile.open(stores[0][0], mode='gpu')
    with pytest.warns(UserWarning, match="separate representation.*backed"):
        with anntile.AnnTileLoader(tile, batch_size=C, mode='gpu') as loader:
            assert len(next(iter(loader))[0]) == C
