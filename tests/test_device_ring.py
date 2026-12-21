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

# Tests of the CPU producer's device ring: device batches equal the host batches, also when the consumer's stream
# runs late (on torch's default stream or another), across a second producer on the same ring, and on a second GPU;
# batches are the ring's own buffers (no copies, no allocations); and the library was built with CUDA.

import subprocess
import sys

import numpy as np
import pytest
from conftest import SMALL, needs_native, source_adata

import anntile
from anntile import _native
from anntile._cpu_producer import CpuProducer, DeviceRing, HostRing
from anntile._store_index import NativeStore

torch = pytest.importorskip('torch')
pytestmark = [needs_native, pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')]

N_GENES, K, C = 37, 2, SMALL['cell_block']
SLEEP_CYCLES = 50_000_000  # Tens of milliseconds of GPU time: the producer runs far ahead of a late consumer

def open_store(path):
    """Write a small store and open it natively for every whole cell block and every gene block."""
    anntile.write(source_adata(), path, **SMALL)
    matrix = anntile.open(path).X._matrix
    return NativeStore(matrix, matrix.shape[0] // C, matrix.n_gene_blocks, threads=2)

def block_ids(store, n_batches, seed=0):
    return np.random.default_rng(seed).integers(0, store.blocks_read, (n_batches, K))

def host_batches(store, ids):
    """Return copies of the host producer's batches of these block ids: the expected values."""
    producer = CpuProducer([store], N_GENES, ids, HostRing(5, K * C, N_GENES), threads=3)
    batches = [batch.copy() for batch in producer]
    producer.close()
    return batches

def late_copies(producer):
    """Copy each device batch on the consumer's stream after a GPU sleep, so the copy runs well after next()."""
    copies = []
    for batch in producer:
        torch.cuda._sleep(SLEEP_CYCLES)
        copies.append(batch.clone())
    torch.cuda.synchronize()
    return [c.cpu().numpy() for c in copies]

def test_the_library_has_its_device_ring():
    assert _native.cpu_library().anntile_has_cuda() == 1

@pytest.mark.parametrize('threads', [1, 4])
def test_device_batches_equal_host_batches(tmp_path, threads):
    store = open_store(tmp_path / 's')
    ids = block_ids(store, 20)
    producer = CpuProducer([store], N_GENES, ids, DeviceRing(threads + 2, K * C, N_GENES, 'cuda'), threads=threads)
    got = [batch.cpu().numpy() for batch in producer]
    producer.close()
    for g, expected in zip(got, host_batches(store, ids), strict=True):
        np.testing.assert_array_equal(g, expected)

@pytest.mark.parametrize('stream', ['default', 'side'])
def test_a_late_consumer_stream_sees_each_batch_unchanged(tmp_path, stream):
    # The smallest ring, so the producer reuses each slot as soon as the consumer releases it
    store = open_store(tmp_path / 's')
    ids = block_ids(store, 24)
    context = torch.cuda.stream(torch.cuda.Stream()) if stream == 'side' else torch.cuda.stream(None)
    with context:
        producer = CpuProducer([store], N_GENES, ids, DeviceRing(4, K * C, N_GENES, 'cuda'), threads=2)
        got = late_copies(producer)
        producer.close()
    for g, expected in zip(got, host_batches(store, ids), strict=True):
        np.testing.assert_array_equal(g, expected)

def test_a_second_producer_does_not_overwrite_the_last_batch_still_in_use(tmp_path):
    store = open_store(tmp_path / 's')
    ring = DeviceRing(4, K * C, N_GENES, 'cuda')
    first_ids, second_ids = block_ids(store, 6, seed=1), block_ids(store, 6, seed=2)

    # The consumer's stream is still asleep before it copies the first producer's last batch when the second starts
    first = CpuProducer([store], N_GENES, first_ids, ring, threads=2)
    *_, last = list(first)
    torch.cuda._sleep(SLEEP_CYCLES)
    kept = last.clone()
    first.close()
    second = CpuProducer([store], N_GENES, second_ids, ring, threads=2)
    got = [batch.clone() for batch in second]
    second.close()
    torch.cuda.synchronize()
    np.testing.assert_array_equal(kept.cpu().numpy(), host_batches(store, first_ids)[-1])
    for g, expected in zip(got, host_batches(store, second_ids), strict=True):
        np.testing.assert_array_equal(g.cpu().numpy(), expected)

def test_batches_are_the_ring_buffers_and_allocate_nothing(tmp_path):
    store = open_store(tmp_path / 's')
    ring = DeviceRing(5, K * C, N_GENES, 'cuda')
    slots = {t.data_ptr() for t in ring.slots}
    ids = block_ids(store, 300)
    torch.cuda.synchronize()
    allocations = torch.cuda.memory_stats()['allocation.all.allocated']
    free_before, _ = torch.cuda.mem_get_info()
    producer = CpuProducer([store], N_GENES, ids, ring, threads=3)
    assert all(batch.data_ptr() in slots for batch in producer)
    producer.close()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()['allocation.all.allocated'] == allocations
    # Native allocations would show here (events and streams take no measurable device memory)
    assert torch.cuda.mem_get_info()[0] >= free_before - (2 << 20)

def test_batches_are_taken_on_one_stream(tmp_path):
    store = open_store(tmp_path / 's')
    producer = CpuProducer([store], N_GENES, block_ids(store, 4), DeviceRing(4, K * C, N_GENES, 'cuda'), threads=2)
    next(producer)
    with torch.cuda.stream(torch.cuda.Stream()):
        with pytest.raises(ValueError, match='one CUDA stream'):
            next(producer)
    producer.close()

@pytest.mark.skipif(torch.cuda.device_count() < 2, reason='needs two GPUs')
def test_a_ring_on_the_second_gpu(tmp_path):
    torch.cuda.set_device(0)
    store = open_store(tmp_path / 's')
    ids = block_ids(store, 10)
    producer = CpuProducer([store], N_GENES, ids, DeviceRing(4, K * C, N_GENES, 'cuda:1'), threads=2)
    got = []
    for batch in producer:
        assert batch.device == torch.device('cuda', 1)
        got.append(batch.cpu().numpy())
    producer.close()
    assert torch.cuda.current_device() == 0  # The library restored the caller's device
    for g, expected in zip(got, host_batches(store, ids), strict=True):
        np.testing.assert_array_equal(g, expected)

# Run in a fresh process: a ring on cuda:1 only, then whether device 0 has a primary context (the driver's state)
ONLY_SECOND_GPU = """
import ctypes, sys
import numpy as np, torch
import anntile
from anntile._cpu_producer import CpuProducer, DeviceRing
from anntile._store_index import NativeStore
matrix = anntile.open(sys.argv[1]).X._matrix
store = NativeStore(matrix, matrix.shape[0] // matrix.cell_block, matrix.n_gene_blocks, threads=2)
ids = np.zeros((4, 2), dtype=np.int64)
producer = CpuProducer([store], 37, ids, DeviceRing(4, 2 * matrix.cell_block, 37, 'cuda:1'), threads=2)
batches = [b.sum().item() for b in producer]
producer.close()
cuda = ctypes.CDLL('libcuda.so.1')
device, flags, active = ctypes.c_int(), ctypes.c_uint(), ctypes.c_int()
assert cuda.cuInit(0) == 0 and cuda.cuDeviceGet(ctypes.byref(device), 0) == 0
assert cuda.cuDevicePrimaryCtxGetState(device, ctypes.byref(flags), ctypes.byref(active)) == 0
print('device 0 context active:', active.value)
"""

@pytest.mark.skipif(torch.cuda.device_count() < 2, reason='needs two GPUs')
def test_a_ring_on_the_second_gpu_leaves_the_first_alone(tmp_path):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    out = subprocess.run([sys.executable, '-c', ONLY_SECOND_GPU, str(tmp_path / 's')], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert 'device 0 context active: 0' in out.stdout

def test_a_device_ring_on_the_cpu_raises():
    with pytest.raises(ValueError, match='CUDA device'):
        DeviceRing(4, K * C, N_GENES, 'cpu')
