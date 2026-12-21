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

# Tests of the shard reader: it returns the same chunks zarr-python reads, in any order and with repeats, and None for
# chunks or whole shard files that were not written (all zeros).

import os
from concurrent.futures import ThreadPoolExecutor

import numcodecs
import numpy as np
import pytest
import scipy.sparse as sp
import zarr
import zstandard
from conftest import SMALL, source_adata, source_counts

import anntile
from anntile import shards
from anntile.shards import INDEX_CHECKSUM_BYTES, INDEX_ENTRY_BYTES, MISSING, ShardReader

def chunk_from_zarr(array, coord):
    """Return one inner chunk of a zarr array, flat, read through zarr-python (zeros past the array's end)."""
    chunks = array.chunks
    region = tuple(slice(c * k, (c + 1) * k) for c, k in zip(coord, chunks))
    values = array[region]
    padded = np.zeros(chunks, dtype=array.dtype)
    padded[tuple(slice(0, n) for n in values.shape)] = values
    return padded.ravel()

@pytest.mark.parametrize('name', ['indices', 'data', 'nnz'])
def test_chunks_equal_zarr_reads(tmp_path, name):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    array = zarr.open_group(tmp_path / 's', mode='r')['X'][name]
    grid = [-(-n // k) for n, k in zip(array.shape, array.chunks)]
    coords = list(np.ndindex(*grid))

    # Every chunk, then a shuffled selection with repeats
    rng = np.random.default_rng(0)
    for request in (coords, [coords[i] for i in rng.integers(0, len(coords), 2 * len(coords))]):
        got = ShardReader(array).read_chunks(request)
        for coord, chunk in zip(request, got):
            expected = chunk_from_zarr(array, coord)
            if chunk is None:
                assert not expected.any()
            else:
                np.testing.assert_array_equal(chunk, expected)

@pytest.mark.parametrize('name', ['indices', 'data', 'nnz'])
def test_written_frames_decode_as_numcodecs_decodes_them(tmp_path, name):
    # The reader decompresses with zstandard; every frame the writer stored (zarr's zstd codec, through numcodecs)
    # must decode to the same bytes numcodecs gives
    anntile.write(source_adata(), tmp_path / 's', **{**SMALL, 'chunk_entries': 4096})
    array = zarr.open_group(tmp_path / 's', mode='r')['X'][name]
    reader = ShardReader(array)
    shard_dir = tmp_path / 's' / 'X' / name / 'c'
    n_frames = 0
    for root, _, files in os.walk(shard_dir):
        for file in files:
            with open(os.path.join(root, file), 'rb') as f:
                raw = f.read()
            index_bytes = INDEX_ENTRY_BYTES * int(np.prod(reader.chunks_per_shard))
            index = np.frombuffer(raw[-INDEX_CHECKSUM_BYTES - index_bytes:-INDEX_CHECKSUM_BYTES], '<u8').reshape(-1, 2)
            for offset, nbytes in index[index[:, 0] != MISSING]:
                frame = raw[int(offset):int(offset) + int(nbytes)]
                # The batch decompression sizes its outputs from the frames' recorded content size
                assert zstandard.frame_content_size(frame) == array.dtype.itemsize * np.prod(array.chunks)
                assert zstandard.ZstdDecompressor().decompress(frame) == numcodecs.Zstd().decode(frame)
                n_frames += 1
    assert n_frames > 0

def assert_chunks_equal_zarr_reads(array, request, got):
    """Assert that chunks read by a ShardReader equal zarr-python's reads (None for a chunk of zeros)."""
    for coord, chunk in zip(request, got):
        expected = chunk_from_zarr(array, coord)
        if chunk is None:
            assert not expected.any()
        else:
            np.testing.assert_array_equal(chunk, expected)

def test_reads_on_several_threads_equal_zarr_reads(tmp_path):
    # Reads of one reader may run at once (each decompresses outside the GIL): each must still get its own chunks
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    array = zarr.open_group(tmp_path / 's', mode='r')['X']['data']
    reader = ShardReader(array)
    coords = [(c,) for c in range(-(-array.shape[0] // array.chunks[0]))]
    requests = [[coords[i] for i in np.random.default_rng(seed).integers(0, len(coords), 20)] for seed in range(32)]
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(reader.read_chunks, requests))
    for request, got in zip(requests, results):
        assert_chunks_equal_zarr_reads(array, request, got)

def test_a_zstandard_without_the_batch_api_raises_at_open_naming_the_fix(tmp_path, monkeypatch):
    # Some builds lack multi_decompress_to_buffer: opening a store says so before reading anything, so even a path
    # that holds no store gets this error first
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    monkeypatch.setattr(shards, 'HAS_BATCH_DECODE', False)
    for path in (tmp_path / 's', tmp_path / 'nothing'):
        with pytest.raises(ImportError, match='no batch API.*uv pip install --force-reinstall zstandard'):
            anntile.open(path)

def test_a_chunk_without_its_size_names_the_fix(tmp_path):
    # Frames from another zstd writer may omit their decompressed size, which the batch decode needs
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    reader = ShardReader(zarr.open_group(tmp_path / 's', mode='r')['X']['data'])
    frame = zstandard.ZstdCompressor(write_content_size=False).compress(bytes(64))
    run = zstandard.BufferWithSegments(frame, np.array([(0, len(frame))], dtype='<u8').tobytes())
    with pytest.raises(ValueError, match='anntile.write'):
        reader._decode([run], 1)

def test_an_empty_request_reads_nothing(tmp_path):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    assert ShardReader(zarr.open_group(tmp_path / 's', mode='r')['X']['data']).read_chunks([]) == []

def test_chunks_of_a_missing_shard_file_read_as_none(tmp_path):
    # Cells 32 to 63 are all zero: one whole shard of the per-gene counts holds only zeros and is never written
    dense = source_counts()
    dense[32:64] = 0
    adata = source_adata()
    adata.X = sp.csr_matrix(dense.astype(np.float32))
    anntile.write(adata, tmp_path / 's', **SMALL)
    array = zarr.open_group(tmp_path / 's', mode='r')['X']['nnz']
    assert not os.path.exists(tmp_path / 's' / 'X' / 'nnz' / 'c' / '1' / '0')
    assert ShardReader(array).read_chunks([(4, 0), (5, 1)]) == [None, None]
    assert ShardReader(array).read_chunks([(0, 0)])[0] is not None

def test_a_truncated_shard_file_names_the_damage(tmp_path):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    array = zarr.open_group(tmp_path / 's', mode='r')['X']['data']
    shard = tmp_path / 's' / 'X' / 'data' / 'c' / '0'
    with open(shard, 'r+b') as f:
        f.truncate(10)
    with pytest.raises(ValueError, match='damaged'):
        ShardReader(array).read_chunks([(0,)])

def test_missing_frames_stay_zero_in_memory(tmp_path):
    data = source_adata()
    data.X = sp.csr_matrix(data.shape, dtype=np.float32)
    anntile.write(data, tmp_path / 'zero', **SMALL)
    tiles = anntile.open(tmp_path / 'zero')
    assert tiles.X.tocsr().nnz == 0
    assert tiles[:10, :5].to_memory().X.tocsr().nnz == 0

def test_residency_skips_unused_space_before_frames(tmp_path):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    array = zarr.open_group(tmp_path / 's', mode='r')['X']['data']
    reader = ShardReader(array)
    shard = (0,)
    expected = reader.read_chunks([(1,), (0,), (1,)])
    # Simulate a writer leaving unused bytes before the first compressed frame.
    index = reader._shard_index(shard).copy()
    stored = index[:, 0] != MISSING
    padding = b'gap'
    index[stored, 0] += len(padding)
    reader._indexes[shard] = index
    path = tmp_path / 's' / 'X' / 'data' / 'c' / '0'
    path.write_bytes(padding + path.read_bytes())
    loaded = reader.to_memory('cpu')
    assert loaded._payloads[shard].size == index[stored, 1].sum()
    for got, want in zip(loaded.read_chunks([(1,), (0,), (1,)]), expected, strict=True):
        np.testing.assert_array_equal(got, want)

def test_residency_rejects_short_read_after_indexing(tmp_path):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    array = zarr.open_group(tmp_path / 's', mode='r')['X']['data']
    reader = ShardReader(array)
    reader._shard_index((0,))
    os.truncate(reader.shard_file((0,)), 0)
    with pytest.raises(ValueError, match="X/data/c/0.*damaged"):
        reader.to_memory('cpu')
