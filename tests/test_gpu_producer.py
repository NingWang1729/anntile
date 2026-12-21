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

# Tests of GPU mode's batch sources and the native GPU producer: batches equal the Python reader's rows of the same
# blocks (gene prefixes inside and at the end of the gene blocks, blocks spanning many chunks and gene ranges, several
# stores, covariates by block over many columns, decode groups with a short last group, an empty epoch), also when the
# consumer's stream runs late (within an epoch, across an epoch boundary on the same or another stream, and taking
# batches it skips), across epochs on the same ring, after an early stop, and on a second GPU; batches are the ring's
# own buffers, a loaded source holds the device bytes it reports and close() frees them, and epochs allocate nothing
# that stays; a failed decode reaches next() after the batches before it; the source modules load no native library
# or nvCOMP; bad settings raise, and a block over one Bitcomp chunk raises before loading (the triton backend holds
# it). Each source test runs on the native, the python, and the triton backend.

import gc
import subprocess
import sys

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp
from conftest import GPU_BACKENDS, SMALL, gpu_source, needs_native, needs_triton, source_adata

import anntile
from anntile._cpu_producer import DeviceRing
from anntile._gpu_producer import GpuProducer

torch = pytest.importorskip('torch')
pytestmark = [needs_native, pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')]

SLEEP_CYCLES = 50_000_000  # Tens of milliseconds of GPU time: the producer runs far ahead of a late consumer

def write_small(path, seed=0):
    anntile.write(source_adata(seed), path, **SMALL)
    return anntile.open(path).X._matrix

def write_wide(path):
    """3 blocks of 128 cells x 640 genes, 90% non-zero: entries over many store chunks and three gene ranges."""
    rng = np.random.default_rng(0)
    dense = (rng.random((384, 640)) < 0.9) * rng.integers(1, 1000, (384, 640))
    anntile.write(ad.AnnData(sp.csr_matrix(dense.astype(np.float32))), path, cell_block=128, gene_block=256,
                  shard_cells=256, chunk_entries=4096, cell_order='file')
    return anntile.open(path).X._matrix

def expected_batches(matrices, block_ids, n_genes, covariates=None):
    """Return the Python reader's rows of each batch's blocks (numbered through the stores' whole blocks)."""
    starts = np.cumsum([0] + [m.shape[0] // m.cell_block for m in matrices])
    covariates = None if covariates is None else covariates.cpu().numpy()
    batches = []
    for ids in block_ids:
        rows = []
        for b in ids:
            s = np.searchsorted(starts, b, side='right') - 1
            m = matrices[s]
            cells = (b - starts[s]) * m.cell_block + np.arange(m.cell_block)
            rows.append(m.read(cells, np.arange(n_genes)).toarray().astype(np.float32))
        batch = np.vstack(rows)
        if covariates is not None:
            C = matrices[0].cell_block
            batch = np.hstack([batch, covariates[(np.asarray(ids)[:, None] * C + np.arange(C)).ravel()]])
        batches.append(batch)
    return batches

def drawn_ids(n_blocks, n_batches, k, seed=0):
    return np.random.default_rng(seed).integers(0, n_blocks, (n_batches, k))

def block_covariates(matrices, columns=3):
    n_rows = sum(m.shape[0] // m.cell_block * m.cell_block for m in matrices)
    return torch.arange(n_rows * columns, dtype=torch.float32, device='cuda').reshape(n_rows, columns) / 7

def loaded_source(backend, matrices, n_genes, covariates=None, device='cuda'):
    source = gpu_source(backend)(matrices, n_genes, device, covariates=covariates)
    source.load()
    return source

def ring_for(matrices, n_genes, k, covariates=None, n_slots=3, device='cuda'):
    width = n_genes + (0 if covariates is None else covariates.shape[1])
    return DeviceRing(n_slots, k * matrices[0].cell_block, width, device, staged=False)

def copies(batches):
    return [b.clone() for b in batches]

def assert_batches_equal(got, expected):
    assert len(got) == len(expected)
    for g, e in zip(got, expected):
        np.testing.assert_array_equal(g.cpu().numpy(), e)

@pytest.mark.parametrize('backend', GPU_BACKENDS)
@pytest.mark.parametrize('n_genes, k', [(1, 1), (16, 2), (20, 3), (37, 2)])
def test_batches_equal_the_python_reader(tmp_path, backend, n_genes, k):
    matrix = write_small(tmp_path / 's')
    source = loaded_source(backend, [matrix], n_genes)
    ids = drawn_ids(18, 7, k)
    assert_batches_equal(copies(source.start_epoch(ids, ring_for([matrix], n_genes, k))),
                         expected_batches([matrix], ids, n_genes))

@pytest.mark.parametrize('backend', GPU_BACKENDS)
def test_wide_blocks_and_several_stores_with_covariates(tmp_path, backend):
    matrices = [write_wide(tmp_path / 'a'), write_wide(tmp_path / 'b')]
    covariates = block_covariates(matrices, columns=300)  # More columns than a covariate CTA's threads
    source = loaded_source(backend, matrices, 600, covariates)
    ids = np.array([[0, 5], [3, 2], [4, 1]])
    assert_batches_equal(copies(source.start_epoch(ids, ring_for(matrices, 600, 2, covariates))),
                         expected_batches(matrices, ids, 600, covariates))

@pytest.mark.parametrize('backend', GPU_BACKENDS)
def test_epochs_on_one_ring_after_an_early_stop(tmp_path, backend):
    matrices = [write_small(tmp_path / 'a'), write_small(tmp_path / 'b', seed=1)]
    covariates = block_covariates(matrices)
    source = loaded_source(backend, matrices, 30, covariates)
    ring = ring_for(matrices, 30, 2, covariates)
    first = source.start_epoch(drawn_ids(36, 10, 2, seed=1), ring)
    next(first)
    first.close()  # Stopped early, with batches made ahead
    for seed in (2, 3):
        ids = drawn_ids(36, 9, 2, seed=seed)
        epoch = source.start_epoch(ids, ring)
        assert_batches_equal(copies(epoch), expected_batches(matrices, ids, 30, covariates))
        epoch.close()
    source.close()
    source.close()

@pytest.mark.parametrize('backend', GPU_BACKENDS)
@pytest.mark.parametrize('stream', ['default', 'side'])
def test_a_late_consumer_stream_sees_each_batch_unchanged(tmp_path, backend, stream):
    # The smallest ring, so each slot is rewritten as soon as the consumer releases it
    matrix = write_small(tmp_path / 's')
    source = loaded_source(backend, [matrix], 37)
    ids = drawn_ids(18, 24, 2)
    context = torch.cuda.stream(torch.cuda.Stream()) if stream == 'side' else torch.cuda.stream(None)
    with context:
        got = []
        for batch in source.start_epoch(ids, ring_for([matrix], 37, 2, n_slots=2)):
            torch.cuda._sleep(SLEEP_CYCLES)
            got.append(batch.clone())
        torch.cuda.synchronize()
    assert_batches_equal(got, expected_batches([matrix], ids, 37))

@pytest.mark.parametrize('backend', GPU_BACKENDS)
def test_a_late_consumer_across_an_epoch_boundary_keeps_its_batch(tmp_path, backend):
    matrix = write_small(tmp_path / 's')
    source = loaded_source(backend, [matrix], 37)
    ring = ring_for([matrix], 37, 2, n_slots=2)
    ids = drawn_ids(18, 6, 2)
    epoch = source.start_epoch(ids, ring)
    batch = next(epoch)
    torch.cuda._sleep(SLEEP_CYCLES)
    kept = batch.clone()  # Queued behind the sleep, so it runs while the next epoch starts
    epoch.close()
    later_ids = drawn_ids(18, 6, 2, seed=5)
    later = copies(source.start_epoch(later_ids, ring))
    assert_batches_equal([kept], expected_batches([matrix], ids[:1], 37))
    assert_batches_equal(later, expected_batches([matrix], later_ids, 37))

@pytest.mark.parametrize('backend', GPU_BACKENDS)
def test_a_late_consumer_on_another_stream_keeps_its_batch_into_the_next_epoch(tmp_path, backend):
    # The next epoch takes its batches on another stream: its first slot is the one the late consumer still reads
    matrix = write_small(tmp_path / 's')
    source = loaded_source(backend, [matrix], 37)
    ring = ring_for([matrix], 37, 2, n_slots=2)
    ids = drawn_ids(18, 6, 2)
    with torch.cuda.stream(torch.cuda.Stream()):
        epoch = source.start_epoch(ids, ring)
        batch = next(epoch)
        torch.cuda._sleep(SLEEP_CYCLES)
        kept = batch.clone()
        epoch.close()
    later_ids = drawn_ids(18, 6, 2, seed=5)
    with torch.cuda.stream(torch.cuda.Stream()):
        later = copies(source.start_epoch(later_ids, ring))
    torch.cuda.synchronize()
    assert_batches_equal([kept], expected_batches([matrix], ids[:1], 37))
    assert_batches_equal(later, expected_batches([matrix], later_ids, 37))

@pytest.mark.parametrize('backend', GPU_BACKENDS)
def test_a_loaded_source_holds_what_it_reports_and_close_frees_it(tmp_path, backend):
    matrices = [write_small(tmp_path / 'a'), write_small(tmp_path / 'b', seed=1)]
    # Measured as what close() frees, in requested bytes (torch rounds each allocation up to its block size): a load
    # can also release earlier tests' slots, whose stream uses torch frees at its next allocation
    source = loaded_source(backend, matrices, 37)
    reported = source.device_bytes()
    torch.cuda.synchronize()
    loaded = torch.cuda.memory_stats()['requested_bytes.all.current']
    source.close()
    gc.collect()
    torch.cuda.synchronize()
    assert loaded - torch.cuda.memory_stats()['requested_bytes.all.current'] == reported

@pytest.mark.parametrize('backend', GPU_BACKENDS)
def test_a_consumer_waits_for_each_batch_it_takes(tmp_path, backend):
    # The consumer's stream sleeps, then releases a slot and takes the next batch at once: that batch's slot is
    # rewritten after the sleep (its free event), at the same time as the consumer's copy unless the copy waits for it
    matrix = write_small(tmp_path / 's')
    source = loaded_source(backend, [matrix], 37)
    ids = drawn_ids(18, 24, 2)
    epoch = source.start_epoch(ids, ring_for([matrix], 37, 2, n_slots=2))
    got = []
    for _ in range(len(ids) // 2):
        torch.cuda._sleep(SLEEP_CYCLES)
        next(epoch)
        got.append(next(epoch).clone())
    torch.cuda.synchronize()
    assert_batches_equal(got, expected_batches([matrix], ids[1::2], 37))

@pytest.mark.parametrize('backend', GPU_BACKENDS)
def test_batches_are_the_rings_buffers_and_epochs_keep_no_memory(tmp_path, backend):
    matrix = write_small(tmp_path / 's')
    source = loaded_source(backend, [matrix], 37)
    ring = ring_for([matrix], 37, 2)
    slots = {t.data_ptr() for t in ring.slots}
    ids = drawn_ids(18, 12, 2)
    epoch = source.start_epoch(ids, ring)
    assert {b.data_ptr() for b in epoch} <= slots
    epoch.close()
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    for _ in range(3):
        epoch = source.start_epoch(ids, ring)
        for _ in epoch:
            pass
        epoch.close()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == before
    assert source.device_bytes() > 0 and source.estimate_bytes() > 0

@pytest.mark.parametrize('backend', GPU_BACKENDS)
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason='needs two GPUs')
def test_a_source_on_a_second_gpu(tmp_path, backend):
    matrix = write_small(tmp_path / 's')
    covariates = block_covariates([matrix]).to('cuda:1')
    source = loaded_source(backend, [matrix], 37, covariates, device='cuda:1')
    ids = drawn_ids(18, 6, 2)
    with torch.cuda.device(0):  # The current device is another one
        got = copies(source.start_epoch(ids, ring_for([matrix], 37, 2, covariates, device='cuda:1')))
    assert all(g.device == torch.device('cuda', 1) for g in got)
    assert_batches_equal(got, expected_batches([matrix], ids, 37, covariates))

@pytest.mark.parametrize('decode_batches', [1, 3, 64])
def test_decode_groups_with_a_short_last_group(tmp_path, decode_batches):
    matrix = write_small(tmp_path / 's')
    source = loaded_source('native', [matrix], 37)
    ids = drawn_ids(18, 10, 2)
    producer = GpuProducer(source.tiles, ids, ring_for([matrix], 37, 2), decode_batches=decode_batches)
    assert_batches_equal(copies(producer), expected_batches([matrix], ids, 37))
    assert producer.stats()['batches'] == 10

@pytest.mark.parametrize('backend', GPU_BACKENDS)
def test_an_empty_epoch_ends_at_once(tmp_path, backend):
    matrix = write_small(tmp_path / 's')
    source = loaded_source(backend, [matrix], 37)
    assert list(source.start_epoch(np.zeros((0, 2), np.int64), ring_for([matrix], 37, 2))) == []

def test_a_failed_decode_reaches_next_after_the_batches_before_it(tmp_path):
    # Fault injection through the held layout: 520 blocks load as two groups, each kind's chunks of a group in one
    # held buffer (kind 0 then 1, group by group):
    # zeroing the counts of the second group (blocks 512 on) fails the decode of any batch that uses them
    rng = np.random.default_rng(0)
    dense = (rng.random((4160, 20)) < 0.3) * rng.integers(1, 300, (4160, 20))
    anntile.write(ad.AnnData(sp.csr_matrix(dense.astype(np.float32))), tmp_path / 's', **SMALL)
    matrix = anntile.open(tmp_path / 's').X._matrix
    source = loaded_source('native', [matrix], 20)
    assert len(source.tiles._held) == 4
    source.tiles._held[3].zero_()
    ids = np.array([[0, 1], [2, 3], [4, 5], [515, 6], [7, 8]])
    producer = GpuProducer(source.tiles, ids, ring_for([matrix], 20, 2), decode_batches=1)
    got = [next(producer).clone() for _ in range(3)]
    assert_batches_equal(got, expected_batches([matrix], ids[:3], 20))
    for _ in range(2):
        with pytest.raises(RuntimeError, match='Bitcomp'):
            next(producer)
    producer.close()

@pytest.mark.parametrize('backend', GPU_BACKENDS)
def test_a_producer_dropped_without_close_frees_its_ring(tmp_path, backend):
    matrix = write_small(tmp_path / 's')
    source = loaded_source(backend, [matrix], 37)
    ring = ring_for([matrix], 37, 2)
    producer = source.start_epoch(drawn_ids(18, 10, 2), ring)
    next(producer)
    del producer  # Freed by its finalizer
    ids = drawn_ids(18, 5, 2, seed=4)
    assert_batches_equal(copies(source.start_epoch(ids, ring)), expected_batches([matrix], ids, 37))

@pytest.mark.parametrize('backend', GPU_BACKENDS)
def test_batches_must_be_taken_on_one_stream(tmp_path, backend):
    matrix = write_small(tmp_path / 's')
    source = loaded_source(backend, [matrix], 37)
    producer = source.start_epoch(drawn_ids(18, 5, 2), ring_for([matrix], 37, 2))
    next(producer)
    with torch.cuda.stream(torch.cuda.Stream()), pytest.raises(ValueError, match='one CUDA stream'):
        next(producer)
    producer.close()
    with pytest.raises(ValueError, match='closed'):
        next(producer)

@pytest.mark.parametrize('change, match', [
    (dict(ids=np.array([[0, 18]])), 'block ids must be 0 to 17'),
    (dict(ids=np.array([0, 1])), r'\(batches, blocks per batch\)'),
    (dict(ids=np.array([[0.5, 1]])), 'must be integers'),
    (dict(ring='shape'), 'slots of shape'),
    (dict(ring='one slot'), 'at least 2'),
    (dict(ring='host'), 'DeviceRing on'),
    (dict(covariates='rows'), 'a row per cell'),
    (dict(decode_batches=0), 'decode_batches must be at least 1'),
])
def test_settings_it_cannot_honor_raise(tmp_path, change, match):
    matrix = write_small(tmp_path / 's')
    source = loaded_source('native', [matrix], 37)
    ids = change.get('ids', np.array([[0, 1]]))
    rings = {'shape': DeviceRing(3, 16, 36, 'cuda', staged=False),
             'one slot': DeviceRing(1, 16, 37, 'cuda', staged=False), 'host': np.zeros((16, 37), np.float32)}
    ring = rings.get(change.get('ring'), ring_for([matrix], 37, 2))
    covariates = torch.zeros((5, 2), device='cuda') if change.get('covariates') else None
    with pytest.raises(ValueError, match=match):
        GpuProducer(source.tiles, ids, ring, covariates=covariates, decode_batches=change.get('decode_batches', 16))

@pytest.mark.parametrize('backend', GPU_BACKENDS)
def test_a_ring_serves_one_producer_at_a_time(tmp_path, backend):
    matrix = write_small(tmp_path / 's')
    source = loaded_source(backend, [matrix], 37)
    ring = ring_for([matrix], 37, 2)
    first = source.start_epoch(drawn_ids(18, 5, 2), ring)
    with pytest.raises(ValueError, match='in use by another producer'):
        source.start_epoch(drawn_ids(18, 5, 2), ring)
    first.close()

def write_long_block(path):
    """One block of 128 cells x 66,000 genes, all non-zero: over 16 MiB of uint16 counts, more than a Bitcomp chunk."""
    dense = sp.csr_matrix(np.ones((128, 66_000), dtype=np.float32))
    anntile.write(ad.AnnData(dense), path, cell_block=128, gene_block=4096, shard_cells=128, chunk_entries=1 << 20,
                  cell_order='file')
    return anntile.open(path).X._matrix

@pytest.mark.parametrize('backend', ['native', 'python'])
def test_a_block_too_long_for_one_bitcomp_chunk_raises_before_loading(tmp_path, backend):
    matrix = write_long_block(tmp_path / 's')
    with pytest.raises(ValueError, match='16 MiB.*hold fewer genes'):
        gpu_source(backend)([matrix], 66_000, 'cuda')

@needs_triton
def test_the_triton_backend_holds_a_block_too_long_for_one_bitcomp_chunk(tmp_path):
    matrix = write_long_block(tmp_path / 's')
    source = loaded_source('triton', [matrix], 66_000)
    ids = np.array([[0]])
    assert_batches_equal(copies(source.start_epoch(ids, ring_for([matrix], 66_000, 1, n_slots=2))),
                         expected_batches([matrix], ids, 66_000))

@pytest.mark.parametrize('backend', GPU_BACKENDS)
def test_unloaded_tiles_and_bad_covariates_raise(tmp_path, backend):
    matrix = write_small(tmp_path / 's')
    with pytest.raises(ValueError, match='a row per cell'):
        # 144 whole-block cells
        gpu_source(backend)([matrix], 37, 'cuda', covariates=torch.zeros((150, 2), device='cuda'))
    source = gpu_source(backend)([matrix], 37, 'cuda')
    with pytest.raises(ValueError, match='loaded first'):
        source.start_epoch(np.array([[0, 1]]), ring_for([matrix], 37, 2))

def test_importing_the_sources_loads_no_native_library():
    code = ("import sys, anntile._gpu_producer, anntile._cpu_producer, anntile._python_gpu, anntile._triton_source; "
            "maps = open('/proc/self/maps').read(); "
            "print('libanntile' in maps, 'nvcomp' in maps, 'nvidia.libnvcomp' in sys.modules, "
            "'nvidia.nvcomp' in sys.modules)")
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True).stdout
    assert out.split() == ['False', 'False', 'False', 'False']
