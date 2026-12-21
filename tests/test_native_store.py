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

# Tests of the native store index: its chunk reads equal the Python shard reader's, read from the files or held in
# memory; missing chunks and shard files read as zeros; damaged stores and bad settings raise naming the problem; and
# the library links and exports nothing but its own C interface.

import os
import shutil
import subprocess

import numpy as np
import pytest
import scipy.sparse as sp
from conftest import SMALL, needs_native, source_adata, source_counts

import anntile
from anntile import _native, _store_index
from anntile.shards import ShardReader

pytestmark = needs_native

def chunk_grid(matrix, name):
    """Return every chunk-grid coordinate of one X array, as (row, column) pairs (column 0 for the streams)."""
    array = matrix.arrays[name]
    grid = [-(-n // k) for n, k in zip(array.shape, ShardReader(array).chunk_shape)]
    return [c if len(c) == 2 else (c[0], 0) for c in np.ndindex(*grid)]

def python_chunks(matrix, name, coords):
    """Return the chunks the Python shard reader reads, as uint8 rows (zeros for chunks not stored)."""
    reader = ShardReader(matrix.arrays[name])
    coords = [c[:len(reader.chunk_shape)] for c in coords]
    n_bytes = int(np.prod(reader.chunk_shape)) * reader.dtype.itemsize
    rows = [np.zeros(n_bytes, np.uint8) if c is None else c.view(np.uint8) for c in reader.read_chunks(coords)]
    return np.stack(rows)

def open_native(matrix, **kwargs):
    """Open a store natively for reads of every whole cell block and every gene block."""
    return _store_index.NativeStore(matrix, matrix.shape[0] // matrix.cell_block, matrix.n_gene_blocks, threads=4,
                                    **kwargs)

@pytest.mark.parametrize('name', ['indices', 'data', 'nnz'])
def test_chunk_reads_equal_the_python_reader(tmp_path, name):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    matrix = anntile.open(tmp_path / 's').X._matrix
    store = open_native(matrix)

    # Every chunk, then a shuffled selection with repeats, on one and on several threads
    coords = chunk_grid(matrix, name)
    rng = np.random.default_rng(0)
    for request in (coords, [coords[i] for i in rng.integers(0, len(coords), 2 * len(coords))]):
        for threads in (1, 3):
            np.testing.assert_array_equal(store.read_chunks(name, request, threads=threads),
                                          python_chunks(matrix, name, request))

def test_held_chunks_equal_the_files(tmp_path):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    matrix = anntile.open(tmp_path / 's').X._matrix
    from_files = open_native(matrix)
    held = open_native(matrix)
    n_bytes = held.plan_hold()
    held.hold(threads=2)
    assert n_bytes > 0 and held.sizes()['held'] == n_bytes and from_files.sizes()['held'] == 0

    # Every chunk the whole blocks need is held: the nnz rows of those blocks and the stream chunks of their ranges
    whole = matrix.shape[0] // matrix.cell_block
    nnz = [c for c in chunk_grid(matrix, 'nnz') if c[0] < whole]
    end = matrix.tile_offsets[whole - 1, -1]
    stream = [(c, 0) for c in range(-(-end // matrix.chunk_entries))]
    for name, coords in (('nnz', nnz), ('indices', stream), ('data', stream)):
        np.testing.assert_array_equal(held.read_chunks(name, coords), from_files.read_chunks(name, coords))

    # The partial last cell block was not planned, so its chunks are not held
    with pytest.raises(ValueError, match='not held'):
        held.read_chunks('nnz', [(matrix.n_cell_blocks - 1, 0)])

def stored_bytes(matrix, name, coords):
    """Return the summed stored (compressed) sizes of these chunks of one X array, each counted once."""
    reader = ShardReader(matrix.arrays[name])
    per_shard = reader.chunks_per_shard
    total = 0
    for c in set(c[:len(per_shard)] for c in coords):
        shard = tuple(i // k for i, k in zip(c, per_shard))
        inner = int(np.ravel_multi_index(tuple(i % k for i, k in zip(c, per_shard)), per_shard))
        index = reader._shard_index(shard)
        if index is not None and index[inner, 0] != np.iinfo(np.uint64).max:
            total += int(index[inner, 1])
    return total

def test_holding_some_blocks_and_gene_blocks_holds_just_their_chunks(tmp_path):
    # Five blocks end inside the second cell shard, and one gene block of three leaves gaps between held chunks
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    matrix = anntile.open(tmp_path / 's').X._matrix
    blocks_read, gene_blocks_read = 5, 1
    from_files = _store_index.NativeStore(matrix, blocks_read, gene_blocks_read, threads=2)
    held = _store_index.NativeStore(matrix, blocks_read, gene_blocks_read, threads=2)

    # The nnz rows of the read gene block, and the stream chunks of each block's read tiles
    nnz = [(b, j) for b in range(blocks_read) for j in range(gene_blocks_read)]
    L = matrix.chunk_entries
    stream = sorted({(c, 0) for b in range(blocks_read)
                     for first, end in [(matrix.tile_offsets[b, 0], matrix.tile_offsets[b, gene_blocks_read])]
                     for c in range(first // L, -(-end // L)) if end > first})
    expected = stored_bytes(matrix, 'nnz', nnz) + sum(stored_bytes(matrix, n, stream) for n in ('indices', 'data'))
    assert held.plan_hold() == expected
    held.hold(threads=2)
    assert held.sizes()['held'] == expected

    # Held chunks read as the files do; a gene block that was not read is not held
    for name, coords in (('nnz', nnz), ('indices', stream), ('data', stream)):
        np.testing.assert_array_equal(held.read_chunks(name, coords, threads=2), from_files.read_chunks(name, coords))
    with pytest.raises(ValueError, match='not held'):
        held.read_chunks('nnz', [(0, 1)])

def test_reads_after_the_files_are_gone_come_from_memory(tmp_path):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    matrix = anntile.open(tmp_path / 's').X._matrix
    store = open_native(matrix)
    expected = store.read_chunks('data', [(0, 0), (1, 0)])
    store.plan_hold()
    store.hold(threads=2)
    shutil.rmtree(tmp_path / 's' / 'X')
    np.testing.assert_array_equal(store.read_chunks('data', [(0, 0), (1, 0)]), expected)

def test_missing_shard_files_read_as_zeros(tmp_path):
    # Cells 32 to 63 are all zero: one whole shard of the per-gene counts holds only zeros and is never written
    dense = source_counts()
    dense[32:64] = 0
    adata = source_adata()
    adata.X = sp.csr_matrix(dense.astype(np.float32))
    anntile.write(adata, tmp_path / 's', **SMALL)
    assert not os.path.exists(tmp_path / 's' / 'X' / 'nnz' / 'c' / '1' / '0')
    matrix = anntile.open(tmp_path / 's').X._matrix
    coords = chunk_grid(matrix, 'nnz')
    got = open_native(matrix).read_chunks('nnz', coords)
    np.testing.assert_array_equal(got, python_chunks(matrix, 'nnz', coords))
    assert not got[[coords.index((4, 0)), coords.index((5, 1))]].any()

def test_a_truncated_shard_file_raises_naming_it(tmp_path):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    matrix = anntile.open(tmp_path / 's').X._matrix
    shard = tmp_path / 's' / 'X' / 'data' / 'c' / '0'
    with open(shard, 'r+b') as f:
        f.truncate(10)
    with pytest.raises(ValueError, match=f'{shard}.*damaged'):
        open_native(matrix)

def test_a_corrupt_chunk_raises_naming_its_file(tmp_path):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    matrix = anntile.open(tmp_path / 's').X._matrix
    store = open_native(matrix)

    # Overwrite the first stored chunk's bytes (chunks come first in a shard file, the index at its end)
    shard = tmp_path / 's' / 'X' / 'data' / 'c' / '0'
    with open(shard, 'r+b') as f:
        f.write(b'\xff' * 8)
    with pytest.raises(ValueError, match=f'{shard}.*damaged'):
        store.read_chunks('data', [(0, 0)])

def test_chunks_outside_the_grid_raise(tmp_path):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    matrix = anntile.open(tmp_path / 's').X._matrix
    store = open_native(matrix)
    n_rows = len(chunk_grid(matrix, 'indices'))
    stream_shards = -(-n_rows // SMALL['stream_shard_chunks'])
    for name, coord in (('indices', (stream_shards * SMALL['stream_shard_chunks'], 0)), ('indices', (0, 1)),
                        ('nnz', (-1, 0))):
        with pytest.raises(ValueError, match='outside'):
            store.read_chunks(name, [coord])

@pytest.mark.parametrize('blocks_read, gene_blocks_read', [(-1, 1), (100, 1), (1, 0), (1, 4)])
def test_blocks_to_read_must_be_in_the_store(tmp_path, blocks_read, gene_blocks_read):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    with pytest.raises(ValueError, match='blocks_read'):
        _store_index.NativeStore(anntile.open(tmp_path / 's').X._matrix, blocks_read, gene_blocks_read, threads=1)

@pytest.mark.parametrize('row, column, value, message', [(1, 1, -1, 'negative or decreasing'),
                                                       (-1, -1, 10**9, 'past the tile streams')])
def test_tile_offsets_outside_the_streams_raise(tmp_path, row, column, value, message):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    matrix = anntile.open(tmp_path / 's').X._matrix
    matrix.tile_offsets[row, column] = value
    with pytest.raises(ValueError, match=message):
        open_native(matrix)

def test_a_closed_store_raises_on_use(tmp_path):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    store = open_native(anntile.open(tmp_path / 's').X._matrix)
    store.close()
    store.close()
    for use in (store.plan_hold, lambda: store.hold(threads=1), store.sizes,
                lambda: store.read_chunks('nnz', [(0, 0)])):
        with pytest.raises(ValueError, match='closed'):
            use()

def test_too_many_shard_files_for_the_open_file_limit_raise(tmp_path, monkeypatch):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    monkeypatch.setattr(_store_index.resource, 'getrlimit', lambda kind: (70, 70))
    with pytest.raises(ValueError, match='ulimit -n'):
        open_native(anntile.open(tmp_path / 's').X._matrix)

def test_a_missing_library_names_the_fix(tmp_path, monkeypatch):
    monkeypatch.setattr(_native, 'LIB_DIR', tmp_path)
    _native.cpu_library.cache_clear()
    try:
        with pytest.raises(_native.NativeLibraryMissing, match='wheel for Linux x86_64'):
            _native.cpu_library()
    finally:
        monkeypatch.undo()
        _native.cpu_library.cache_clear()

def library_tool_output(tool, *args, library):
    """Return a binutils tool's output on an installed library, or skip if the tool or library is not installed."""
    if shutil.which(tool) is None:
        pytest.skip(f'{tool} is not installed')
    if not (_native.LIB_DIR / library).exists():
        pytest.skip(f'{library} is not built')  # The GPU library needs CUDA and nvCOMP at build time
    return subprocess.run([tool, *args, str(_native.LIB_DIR / library)], check=True, capture_output=True,
                          text=True).stdout

LIBRARIES = [_native.CPU_LIBRARY, _native.GPU_LIBRARY]

@pytest.mark.parametrize('library', LIBRARIES)
def test_the_library_links_neither_python_nor_torch_nor_a_shared_zstd(library):
    output = library_tool_output('readelf', '-d', library=library)
    needed = [line.split('[')[1].rstrip(']') for line in output.splitlines() if '(NEEDED)' in line]
    forbidden = ('libtorch', 'libc10', 'libpython', 'libzstd', 'libcudart')
    assert needed and not [lib for lib in needed if lib.startswith(forbidden)]

def test_the_gpu_library_links_nvcomp_from_its_wheel_and_only_system_libraries():
    output = library_tool_output('readelf', '-d', library=_native.GPU_LIBRARY)
    needed = {line.split('[')[1].rstrip(']') for line in output.splitlines() if '(NEEDED)' in line}
    system = ('libstdc++.so', 'libm.so', 'libgcc_s.so', 'libc.so', 'libdl.so', 'librt.so', 'libpthread.so', 'ld-linux')
    assert 'libnvcomp.so.6' in needed
    assert not [lib for lib in needed - {'libnvcomp.so.6'} if not lib.startswith(system)], needed
    paths = [line.split('[')[1].rstrip(']') for line in output.splitlines() if 'RUNPATH' in line or 'RPATH' in line]
    assert paths == ['$ORIGIN/../../nvidia/libnvcomp/lib64']

@pytest.mark.parametrize('library', LIBRARIES)
def test_the_library_exports_only_its_c_interface(library):
    output = library_tool_output('nm', '-D', '--defined-only', library=library)
    names = [line.split()[-1] for line in output.splitlines() if line]
    assert names and all(name.startswith('anntile_') for name in names), names

@pytest.mark.parametrize('mode', ['cpu', 'backed'])
@pytest.mark.parametrize('chunk_entries', [64, 512])
def test_native_panel_skips_interior_blocks(tmp_path, mode, chunk_entries):
    """The middle tile occupies two separate chunks or shares one chunk with both neighbors."""
    pytest.importorskip('torch')
    path = tmp_path / 'panel'
    data = source_adata()[:8].copy()
    counts = np.arange(1, 8 * 37 + 1).reshape(8, 37)
    data.X = sp.csr_matrix(counts)
    anntile.write(data, path, **(SMALL | dict(chunk_entries=chunk_entries)))
    matrix = anntile.open(path, mode='backed').X._matrix
    # Each of the first two tiles has 8 * 16 entries. The last has 8 * 5.
    stream = [(0,), (1,), (4,)] if chunk_entries == 64 else [(0,)]
    expected = stored_bytes(matrix, 'nnz', [(0, 0), (0, 2)])
    expected += sum(stored_bytes(matrix, name, stream) for name in ('indices', 'data'))
    with anntile.AnnTileLoader(path, genes=[36, 0], batch_size=8, mode=mode, device='cpu', backend='native') as loader:
        x, _ = next(iter(loader))
        np.testing.assert_array_equal(x.numpy(), counts[:, [36, 0]])
        actual = loader._memory_bytes()['data'] if mode == 'cpu' else loader._stats()['bytes_read']
        assert actual == expected
