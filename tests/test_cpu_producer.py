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

# Tests of the native CPU producer: its batches equal the Python reader's rows of the same cell blocks, whatever the
# thread count and whether chunks are read from the files or held in memory, over one or several stores, with
# covariates; it ends, fails, and closes cleanly; and a later producer reuses the same ring.

import gc
import weakref

import numpy as np
import pytest
from conftest import SMALL, needs_native, source_adata

import anntile
from anntile import _native
from anntile._cpu_producer import CpuProducer, DeviceRing, HostRing
from anntile._store_index import NativeStore
from anntile.shards import ShardReader
from anntile.tiles import n_blocks

pytestmark = needs_native

def open_store(path, n_genes, *, hold=False):
    """Open a store natively for every whole cell block and the gene blocks covering n_genes, optionally held."""
    matrix = anntile.open(path).X._matrix
    store = NativeStore(matrix, matrix.shape[0] // matrix.cell_block, n_blocks(n_genes, matrix.gene_block), threads=2)
    if hold:
        store.plan_hold()
        store.hold(threads=2)
    return store, matrix

def expected_batch(matrices, block_ids, n_genes, covariates=None):
    """Return the rows of these block ids (numbered through the stores' whole blocks), read by the Python reader."""
    starts = np.cumsum([0] + [m.shape[0] // m.cell_block for m in matrices])
    rows = []
    for b in block_ids:
        s = np.searchsorted(starts, b, side='right') - 1
        m = matrices[s]
        cells = (b - starts[s]) * m.cell_block + np.arange(m.cell_block)
        rows.append(m.read(cells, np.arange(n_genes)).toarray().astype(np.float32))
    batch = np.vstack(rows)
    if covariates is not None:
        C = matrices[0].cell_block
        batch = np.hstack([batch, covariates[(np.asarray(block_ids)[:, None] * C + np.arange(C)).ravel()]])
    return batch

def run_producer(stores, n_genes, block_ids, *, covariates=None, threads=3, ring=None):
    """Return copies of every batch a producer makes."""
    width = n_genes + (0 if covariates is None else covariates.shape[1])
    ring = ring or HostRing(threads + 2, block_ids.shape[1] * stores[0].cell_block, width)
    producer = CpuProducer(stores, n_genes, block_ids, ring, covariates=covariates, threads=threads)
    batches = [batch.copy() for batch in producer]
    producer.close()
    return batches

def drawn_block_ids(n_read, n_batches, k, seed=0):
    return np.random.default_rng(seed).integers(0, n_read, (n_batches, k))

@pytest.mark.parametrize('n_genes', [37, 20, 16, 1])
@pytest.mark.parametrize('threads', [1, 8])
@pytest.mark.parametrize('hold', [False, True])
def test_batches_equal_the_python_reader(tmp_path, n_genes, threads, hold):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    store, matrix = open_store(tmp_path / 's', n_genes, hold=hold)
    ids = drawn_block_ids(store.blocks_read, 12, 3)
    for batch, blocks in zip(run_producer([store], n_genes, ids, threads=threads), ids, strict=True):
        np.testing.assert_array_equal(batch, expected_batch([matrix], blocks, n_genes))

def test_several_stores_are_read_as_one(tmp_path):
    anntile.write(source_adata(0), tmp_path / 'a', **SMALL)
    anntile.write(source_adata(1)[:100].copy(), tmp_path / 'b', **SMALL)
    (a, ma), (b, mb) = open_store(tmp_path / 'a', 30), open_store(tmp_path / 'b', 30, hold=True)
    ids = drawn_block_ids(a.blocks_read + b.blocks_read, 10, 4)
    assert ids.max() >= a.blocks_read and ids.min() < a.blocks_read
    for batch, blocks in zip(run_producer([a, b], 30, ids), ids, strict=True):
        np.testing.assert_array_equal(batch, expected_batch([ma, mb], blocks, 30))

def test_covariates_follow_their_cells(tmp_path):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    store, matrix = open_store(tmp_path / 's', 37)
    covariates = np.random.default_rng(1).random((store.blocks_read * 8, 3)).astype(np.float32)
    ids = drawn_block_ids(store.blocks_read, 6, 2)
    for batch, blocks in zip(run_producer([store], 37, ids, covariates=covariates), ids, strict=True):
        np.testing.assert_array_equal(batch, expected_batch([matrix], blocks, 37, covariates))

def test_iteration_ends_after_the_last_batch(tmp_path):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    store, _ = open_store(tmp_path / 's', 37)
    for n_batches in (0, 5):
        ring = HostRing(4, 16, 37)
        producer = CpuProducer([store], 37, drawn_block_ids(store.blocks_read, n_batches, 2), ring, threads=2)
        assert len(list(producer)) == n_batches
        with pytest.raises(StopIteration):
            next(producer)
        producer.close()

def test_a_damaged_chunk_fails_the_batch_that_reads_it_after_the_batches_before(tmp_path):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    store, matrix = open_store(tmp_path / 's', 37)

    # Overwrite the stored count chunks of the last read block with entries only (their places from the shard
    # indexes, docs/format.md); three batches of the first two blocks come before the one that reads it
    L = matrix.chunk_entries
    last = max(b for b in range(store.blocks_read) if matrix.tile_offsets[b, -1] > matrix.tile_offsets[b, 0])
    first_chunk = matrix.tile_offsets[last, 0] // L
    assert first_chunk >= -(-matrix.tile_offsets[1, -1] // L)  # Blocks 0 and 1 share no chunk with it
    reader = ShardReader(matrix.arrays['data'])
    per_shard = reader.chunks_per_shard[0]
    for c in range(first_chunk, -(-matrix.tile_offsets[last, -1] // L)):
        offset, nbytes = reader._shard_index((c // per_shard,))[c % per_shard]
        with open(reader.shard_file((c // per_shard,)), 'r+b') as f:
            f.seek(int(offset))
            f.write(b'\xff' * int(nbytes))

    ids = np.array([[0, 1], [1, 0], [0, 0], [last, 0], [1, 1]])
    producer = CpuProducer([store], 37, ids, HostRing(5, 16, 37), threads=3)
    for blocks in ids[:3]:
        np.testing.assert_array_equal(next(producer), expected_batch([matrix], blocks, 37))
    for _ in range(2):
        with pytest.raises(ValueError, match='damaged'):
            next(producer)
    producer.close()

def test_a_later_producer_on_the_same_ring_gives_its_own_batches(tmp_path):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    store, matrix = open_store(tmp_path / 's', 37)
    ring = HostRing(5, 16, 37)

    # The first producer is closed early, with batches still queued; the second then makes all of its own
    first = CpuProducer([store], 37, drawn_block_ids(store.blocks_read, 20, 2, seed=1), ring, threads=3)
    next(first), next(first)
    first.close()
    ids = drawn_block_ids(store.blocks_read, 8, 2, seed=2)
    for batch, blocks in zip(run_producer([store], 37, ids, threads=3, ring=ring), ids, strict=True):
        np.testing.assert_array_equal(batch, expected_batch([matrix], blocks, 37))

def test_a_producer_dropped_without_close_is_freed(tmp_path):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    store, matrix = open_store(tmp_path / 's', 37)
    ring = HostRing(5, 16, 37)
    producer = CpuProducer([store], 37, drawn_block_ids(store.blocks_read, 20, 2), ring, threads=3)
    next(producer)
    finalizer = producer._finalizer
    alive = weakref.ref(producer)
    del producer
    gc.collect()
    assert alive() is None and not finalizer.alive
    ids = drawn_block_ids(store.blocks_read, 4, 2, seed=3)
    for batch, blocks in zip(run_producer([store], 37, ids, threads=3, ring=ring), ids, strict=True):
        np.testing.assert_array_equal(batch, expected_batch([matrix], blocks, 37))

def test_a_closed_producer_or_store_raises_on_use(tmp_path):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    store, _ = open_store(tmp_path / 's', 37)
    producer = CpuProducer([store], 37, drawn_block_ids(store.blocks_read, 4, 2), HostRing(4, 16, 37), threads=2)
    producer.close()
    producer.close()
    for use in (lambda: next(producer), producer.stats):
        with pytest.raises(ValueError, match='closed'):
            use()
    store.close()
    with pytest.raises(ValueError, match='closed'):
        CpuProducer([store], 37, drawn_block_ids(1, 4, 2), HostRing(4, 16, 37), threads=2)

def test_stats_count_the_batches_and_reads(tmp_path):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    store, _ = open_store(tmp_path / 's', 37)
    producer = CpuProducer([store], 37, drawn_block_ids(store.blocks_read, 6, 2), HostRing(4, 16, 37), threads=2)
    list(producer)
    stats = producer.stats()
    producer.close()
    assert stats['batches'] == 6 and stats['bytes_read'] > 0 and stats['preads'] > 0 and stats['cpu_s'] > 0

def test_a_store_closed_while_its_producer_runs_is_still_read(tmp_path):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    store, matrix = open_store(tmp_path / 's', 37)
    ids = drawn_block_ids(store.blocks_read, 6, 2)
    producer = CpuProducer([store], 37, ids, HostRing(4, 16, 37), threads=2)
    store.close()
    for batch, blocks in zip(producer, ids, strict=True):
        np.testing.assert_array_equal(batch, expected_batch([matrix], blocks, 37))
    producer.close()

def test_a_ring_serves_one_producer_at_a_time(tmp_path):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    store, _ = open_store(tmp_path / 's', 37)
    ring = HostRing(4, 16, 37)
    first = CpuProducer([store], 37, drawn_block_ids(store.blocks_read, 4, 2), ring, threads=2)
    with pytest.raises(ValueError, match='in use'):
        CpuProducer([store], 37, drawn_block_ids(store.blocks_read, 4, 2), ring, threads=2)
    first.close()
    CpuProducer([store], 37, drawn_block_ids(store.blocks_read, 4, 2), ring, threads=2).close()

def test_a_device_ring_needs_a_cuda_build(monkeypatch):
    # Raised before torch is imported or anything allocated, so it runs on builds without CUDA or torch too
    lib = _native.cpu_library()
    if lib.anntile_has_cuda():
        monkeypatch.setattr(lib, 'anntile_has_cuda', lambda: 0)
    with pytest.raises(RuntimeError, match='ANNTILE_CUDA=ON'):
        DeviceRing(4, 16, 37, 'cuda')

@pytest.mark.parametrize('change, match', [
    (dict(n_genes=38), 'n_genes'),
    (dict(n_genes=0), 'n_genes'),
    (dict(block_ids='past the last block'), 'block ids'),
    (dict(block_ids=np.array([[0.5, 1.0]])), 'integers'),
    (dict(block_ids=np.array([0, 1])), 'block_ids'),
    (dict(ring=HostRing(4, 16, 37), threads=3), 'ring'),
    (dict(ring=HostRing(4, 8, 37)), 'ring'),
    (dict(ring='float64 slots'), 'float32'),
    (dict(covariates=np.zeros((10, 2), np.float32)), 'covariates'),
    (dict(threads=0), 'threads'),
])
def test_settings_it_cannot_honor_raise(tmp_path, change, match):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    store, _ = open_store(tmp_path / 's', 37)
    settings = dict(n_genes=37, block_ids=np.array([[0, 1]]), ring=HostRing(4, 16, 37), threads=2, covariates=None)
    settings.update(change)
    if isinstance(settings['block_ids'], str):
        settings['block_ids'] = np.array([[0, store.blocks_read]])
    if isinstance(settings['ring'], str):
        settings['ring'] = HostRing(4, 16, 37)
        settings['ring'].slots = [slot.astype(np.float64) for slot in settings['ring'].slots]
    with pytest.raises(ValueError, match=match):
        CpuProducer([store], settings.pop('n_genes'), settings.pop('block_ids'), settings.pop('ring'), **settings)

def test_producer_owns_borrowed_frames(tmp_path):
    data = source_adata()
    anntile.write(data, tmp_path / 's', **SMALL)
    matrix = anntile.open(tmp_path / 's').X._matrix
    frame = weakref.ref(next(iter(matrix._readers['data']._payloads.values())))
    store = NativeStore.for_training(matrix, 37, None, threads=2, borrow=True)
    producer = CpuProducer([store], 37, np.arange(6).reshape(-1, 1), HostRing(5, 8, 37), threads=2)
    store.close()
    del matrix, store
    gc.collect()
    try:
        assert frame() is not None
        np.testing.assert_array_equal(next(producer), data.X[:8, :37].toarray())
    finally:
        producer.close()
    gc.collect()
    assert frame() is None

@pytest.mark.parametrize("past_end", [True, False])
def test_resident_chunk_bounds(tmp_path, past_end):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    matrix = anntile.open(tmp_path / 's').X._matrix
    reader = matrix._readers['data']
    coord, frame = next(iter(reader._payloads.items()))
    index = reader._indexes[coord].copy()
    index[0] = (frame.nbytes + int(past_end), 1)
    reader._indexes[coord] = index
    with pytest.raises(ValueError, match="outside its shard"):
        NativeStore.for_training(matrix, 37, None, threads=2, borrow=True)
