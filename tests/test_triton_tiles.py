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

# Tests of the GPU tiles held for the Triton backend: every batch of cell blocks they write must equal the package's
# reader on the same cells and genes. They need torch, Triton, and a CUDA device, and are skipped otherwise.

import contextlib

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

from conftest import N_GENES, SMALL, needs_native, source_adata, source_counts

import anntile
from anntile import _native
from anntile.shards import ShardReader

torch = pytest.importorskip('torch')
pytest.importorskip('triton')
if not torch.cuda.is_available():
    pytest.skip('the Triton GPU tiles need a CUDA device', allow_module_level=True)

import triton  # noqa: E402 (after the skips above)
import triton.language as tl  # noqa: E402

import anntile._triton_tiles as triton_tiles  # noqa: E402
from anntile._triton_tiles import TritonTiles, bit_length, pack, unpack  # noqa: E402

@triton.jit
def unpack_kernel(words_ptr, offsets_ptr, widths_ptr, out_ptr, n, BLOCK: tl.constexpr):
    # Unpack n values packed at these bit offsets and widths, BLOCK per program
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    bit = tl.load(offsets_ptr + i, mask=mask, other=0)
    width = tl.load(widths_ptr + i, mask=mask, other=0)
    tl.store(out_ptr + i, unpack(words_ptr, bit, width, mask), mask=mask)

def write_store(path, dense, cell_block, gene_block=16, chunk_entries=64):
    """Write dense counts as a store in file order with small tiles, and return it opened."""
    adata = ad.AnnData(sp.csr_matrix(dense.astype(np.float32)))
    anntile.write(adata, path, cell_block=cell_block, gene_block=gene_block, chunk_entries=chunk_entries,
                  stream_shard_chunks=2, shard_cells=4 * cell_block, cell_order='file')
    return anntile.open(path)

def expected_batch(matrices, ids, n_genes):
    """Return the reader's float32 counts of these global block ids (stores end to end), rows block by block."""
    parts = []
    for block in ids:
        for matrix in matrices:
            n_blocks = matrix.shape[0] // matrix.cell_block
            if block < n_blocks:
                cells = np.arange(block * matrix.cell_block, (block + 1) * matrix.cell_block)
                parts.append(matrix.read(cells, np.arange(n_genes)).toarray())
                break
            block -= n_blocks
    return np.concatenate(parts).astype(np.float32)

def written_batch(tiles, ids, row_width=None):
    """Return what tiles.write_counts writes for these global block ids, in a batch buffer filled with -1."""
    row_width = tiles.n_genes if row_width is None else row_width
    out = torch.full((len(ids) * tiles.cell_block, row_width), -1.0, device='cuda')
    tiles.write_counts(torch.as_tensor(np.asarray(ids), dtype=torch.int64, device='cuda'), out)
    return out.cpu().numpy()

def loaded_tiles(stores, n_genes):
    """Return TritonTiles of these opened stores, loaded onto the current CUDA device."""
    tiles = TritonTiles([store.X._matrix for store in stores], n_genes, 'cuda')
    tiles.load()
    return tiles

# Under SMALL (8 cells by 16 genes per tile): one whole gene block, a partial last gene block, and all genes
@pytest.mark.parametrize('n_genes', [16, 21, N_GENES])
def test_batches_equal_the_reader(tmp_path, n_genes):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    store = anntile.open(tmp_path / 's')
    tiles = loaded_tiles([store], n_genes)

    # Every whole cell block once in a shuffled order, which includes the all-zero blocks, then one block twice
    n_blocks = store.shape[0] // store.X._matrix.cell_block
    for ids in (np.random.default_rng(0).permutation(n_blocks), [3, 0, 3]):
        np.testing.assert_array_equal(written_batch(tiles, ids), expected_batch([store.X._matrix], ids, n_genes))

def test_columns_after_the_genes_are_left_alone(tmp_path):
    # Covariate columns follow the genes in a batch buffer: writing the counts must not touch them
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    store = anntile.open(tmp_path / 's')
    tiles = loaded_tiles([store], 21)
    out = written_batch(tiles, [1, 0], row_width=25)
    np.testing.assert_array_equal(out[:, :21], expected_batch([store.X._matrix], [1, 0], 21))
    assert (out[:, 21:] == -1).all()

def test_several_stores_are_read_as_one(tmp_path):
    first = write_store(tmp_path / 'a', source_counts(seed=1)[:50], cell_block=8)
    second = write_store(tmp_path / 'b', source_counts(seed=2), cell_block=8)
    tiles = TritonTiles([first.X._matrix, second.X._matrix], 30, 'cuda')
    assert tiles.device_bytes() == 0
    tiles.load()
    assert tiles.device_bytes() > 0

    # Global ids: the first store's 6 whole blocks (its partial last block is not held), then the second's 18
    ids = [23, 0, 5, 6, 17]
    expected = expected_batch([first.X._matrix, second.X._matrix], ids, 30)
    np.testing.assert_array_equal(written_batch(tiles, ids), expected)

def test_groups_within_a_store_are_read_as_one(tmp_path, monkeypatch):
    # Groups of about 50 held entries: each group is a block or two, encoded apart and joined on the device
    monkeypatch.setattr(triton_tiles, 'GROUP_ENTRIES', 50)
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    store = anntile.open(tmp_path / 's')
    assert len(triton_tiles.block_groups(store.X._matrix, N_GENES)) > 2
    tiles = loaded_tiles([store], N_GENES)
    ids = np.random.default_rng(0).permutation(store.shape[0] // store.X._matrix.cell_block)
    np.testing.assert_array_equal(written_batch(tiles, ids), expected_batch([store.X._matrix], ids, N_GENES))

@contextlib.contextmanager
def native_library_missing(tmp_path):
    """Within the block, anntile's native library fails to load, as on an install without it."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_native, 'LIB_DIR', tmp_path / 'no_library')
        _native.cpu_library.cache_clear()
        try:
            yield
        finally:
            _native.cpu_library.cache_clear()

def test_without_the_native_library_the_tiles_load_through_the_zstandard_reader(tmp_path):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    store = anntile.open(tmp_path / 's')
    with native_library_missing(tmp_path):
        tiles = loaded_tiles([store], 21)
    assert tiles.reader == 'zstandard'
    ids = np.random.default_rng(0).permutation(store.shape[0] // store.X._matrix.cell_block)
    np.testing.assert_array_equal(written_batch(tiles, ids), expected_batch([store.X._matrix], ids, 21))

def failing_read_chunks(self, coords):
    """Stand in for ShardReader.read_chunks where a load must read through the native store index only."""
    raise AssertionError("read through the zstandard reader, not the native store index")

@needs_native
def test_the_native_reader_holds_what_the_zstandard_reader_holds(tmp_path, monkeypatch):
    # Groups of about 50 entries, over three stores, the middle one without a whole cell block: loaded through the
    # native store index when it is installed (the zstandard reader made to fail), then through the zstandard reader
    # without it, the held arrays must be the same, bit for bit
    monkeypatch.setattr(triton_tiles, 'GROUP_ENTRIES', 50)
    stores = [write_store(tmp_path / 'a', source_counts(seed=1)[:50], cell_block=8),
              write_store(tmp_path / 'b', source_counts(seed=3)[:5], cell_block=8),
              write_store(tmp_path / 'c', source_counts(seed=2), cell_block=8)]
    with monkeypatch.context() as patch:
        patch.setattr(ShardReader, 'read_chunks', failing_read_chunks)
        native = loaded_tiles(stores, 30)
    assert native.reader == 'native'
    with native_library_missing(tmp_path):
        plain = loaded_tiles(stores, 30)
    assert plain.reader == 'zstandard'
    assert native.held.keys() == plain.held.keys()
    for key in native.held:
        assert torch.equal(native.held[key], plain.held[key]), key

def failing_native_read_chunks(self, coords):
    """Stand in for NativeChunks.read_chunks where a load must read through the zstandard reader only."""
    raise AssertionError("read through the native store index, not the zstandard reader")

@needs_native
def test_an_explicit_reader_is_used_even_with_the_library_installed(tmp_path, monkeypatch):
    # Asked case-insensitively; each reader must not touch the other's chunk reads, and both hold the same arrays
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    store = anntile.open(tmp_path / 's')
    with monkeypatch.context() as patch:
        patch.setattr(ShardReader, 'read_chunks', failing_read_chunks)
        native = TritonTiles([store.X._matrix], 21, 'cuda', reader='Native')
        native.load()
    assert native.reader == 'native'
    with monkeypatch.context() as patch:
        patch.setattr(triton_tiles.NativeChunks, 'read_chunks', failing_native_read_chunks)
        plain = TritonTiles([store.X._matrix], 21, 'cuda', reader='zstandard')
        plain.load()
    assert plain.reader == 'zstandard'
    for key in native.held:
        assert torch.equal(native.held[key], plain.held[key]), key

def test_an_explicit_native_reader_without_the_library_raises_at_creation_naming_the_fix(tmp_path):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    store = anntile.open(tmp_path / 's')
    with native_library_missing(tmp_path):
        with pytest.raises(_native.NativeLibraryMissing, match="reader='native'.*install.*reader='zstandard'"):
            TritonTiles([store.X._matrix], 21, 'cuda', reader='native')
        # Without the library, 'zstandard' and the default 'auto' still load
        for reader in ('zstandard', 'auto'):
            tiles = TritonTiles([store.X._matrix], 21, 'cuda', reader=reader)
            tiles.load()
            assert tiles.reader == 'zstandard'

def test_an_unknown_reader_raises_naming_the_choices(tmp_path):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    store = anntile.open(tmp_path / 's')
    for reader in ('zstd', None):
        with pytest.raises(ValueError, match="'auto', 'native', or 'zstandard'"):
            TritonTiles([store.X._matrix], 21, 'cuda', reader=reader)

def test_held_arrays_do_not_depend_on_the_read_threads(tmp_path, monkeypatch):
    # Groups of about 50 entries read on 1 thread, then on 8: the held arrays must be the same, bit for bit
    monkeypatch.setattr(triton_tiles, 'GROUP_ENTRIES', 50)
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    store = anntile.open(tmp_path / 's')
    held = []
    for threads in (1, 8):
        monkeypatch.setattr(triton_tiles, 'MAX_READ_THREADS', threads)
        monkeypatch.setattr(triton_tiles.os, 'sched_getaffinity', lambda pid: range(threads))
        held.append(loaded_tiles([store], N_GENES).held)
    assert held[0].keys() == held[1].keys()
    for key in held[0]:
        assert torch.equal(held[0][key], held[1][key]), key

@pytest.mark.parametrize('cell_block', [1, 7, 32, 255])
def test_any_cell_block_size(tmp_path, cell_block):
    # With one cell per block every local cell index is 0, so index chunks hold only zeros (stored as missing)
    rng = np.random.default_rng(cell_block)
    dense = (rng.random((3 * cell_block, 40)) < 0.4) * rng.integers(1, 1000, (3 * cell_block, 40))
    store = write_store(tmp_path / 's', dense, cell_block=cell_block)
    tiles = loaded_tiles([store], 40)
    np.testing.assert_array_equal(written_batch(tiles, [2, 0, 1]), expected_batch([store.X._matrix], [2, 0, 1], 40))

def test_store_with_no_counts(tmp_path):
    store = write_store(tmp_path / 's', np.zeros((24, 20), dtype=np.int64), cell_block=8)
    tiles = loaded_tiles([store], 20)
    assert (written_batch(tiles, [2, 1]) == 0).all()

def test_wide_blocks(tmp_path):
    # Blocks of 128 cells x 640 genes at 90% density: about 74,000 entries each, over 64 KiB per stream and spanning
    # many held segments, the last one partial
    rng = np.random.default_rng(0)
    dense = (rng.random((3 * 128, 640)) < 0.9) * rng.integers(1, 65536, (3 * 128, 640))
    store = write_store(tmp_path / 's', dense, cell_block=128, gene_block=256, chunk_entries=8192)
    tiles = loaded_tiles([store], 640)
    np.testing.assert_array_equal(written_batch(tiles, [1, 2, 0]), expected_batch([store.X._matrix], [1, 2, 0], 640))

def test_whole_segments_and_a_far_last_entry(tmp_path):
    # Block 0 holds exactly two segments of entries (128 cells x 16 genes); block 1 holds its first and last
    # positions only, a 20-bit gap
    dense = np.zeros((256, 8192), dtype=np.int64)
    dense[:128, :16] = np.arange(1, 2049).reshape(128, 16)
    dense[128, 0] = dense[255, 8191] = 7
    store = write_store(tmp_path / 's', dense, cell_block=128, gene_block=1024, chunk_entries=1024)
    tiles = loaded_tiles([store], 8192)
    np.testing.assert_array_equal(written_batch(tiles, [1, 0, 1]), expected_batch([store.X._matrix], [1, 0, 1], 8192))

def test_bit_lengths_at_powers_of_two():
    values = [v for k in range(32) for v in (2 ** k - 1, 2 ** k, 2 ** k + 1)]
    lengths = bit_length(torch.tensor(values, device='cuda')).tolist()
    assert lengths == [v.bit_length() for v in values]

@pytest.mark.parametrize('fixed_width', [False, True])
def test_packed_values_unpack_to_themselves(fixed_width):
    # Values whose bit lengths run 0 to 31, packed at their own widths (so offsets fall anywhere in a word) or all at
    # width 31 (so most values spill into the next word)
    values = torch.tensor([v for k in range(32) for v in (2 ** k - 1, 2 ** k, 2 ** k + 1) if v < 2 ** 31] + [0],
                          device='cuda')
    widths = torch.full_like(values, 31) if fixed_width else bit_length(values)
    words, offsets = pack(values, widths)
    out = torch.empty(len(values), dtype=torch.int32, device='cuda')
    unpack_kernel[(triton.cdiv(len(values), 128),)](words, offsets, widths.int(), out, len(values), BLOCK=128)
    assert out.tolist() == values.tolist()

def test_values_at_powers_of_two(tmp_path):
    # One cell per block, so an entry's position is its gene: put entries at gene gaps and with counts of 2^k - 1,
    # 2^k, and 2^k + 1, the values whose bit width changes (gaps up to 2^12 + 1, counts up to 65535)
    gaps = [g for k in range(13) for g in (2 ** k - 1, 2 ** k, 2 ** k + 1)]
    genes = np.cumsum(np.array(gaps) + 1)
    counts = [c for k in range(17) for c in (2 ** k - 1, 2 ** k, 2 ** k + 1) if 1 <= c <= 65535]
    dense = np.zeros((2, genes[-1] + 1), dtype=np.int64)
    dense[0, genes] = np.resize(counts, len(genes))
    dense[1, :len(counts)] = counts
    store = write_store(tmp_path / 's', dense, cell_block=1, gene_block=1024, chunk_entries=1024)
    tiles = loaded_tiles([store], dense.shape[1])
    expected = expected_batch([store.X._matrix], [0, 1], dense.shape[1])
    np.testing.assert_array_equal(written_batch(tiles, [0, 1]), expected)

def test_bad_settings_raise(tmp_path):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    other = write_store(tmp_path / 'b', source_counts()[:, :20], cell_block=4)
    store = anntile.open(tmp_path / 's')
    for n_genes in (0, N_GENES + 1):
        with pytest.raises(ValueError, match='n_genes'):
            TritonTiles([store.X._matrix], n_genes, 'cuda')
    with pytest.raises(ValueError, match='same cells per block'):
        TritonTiles([store.X._matrix, other.X._matrix], 10, 'cuda')
    with pytest.raises(ValueError, match='cuda'):
        TritonTiles([store.X._matrix], 10, 'cpu')
    with pytest.raises(ValueError, match='visible'):
        TritonTiles([store.X._matrix], 10, f'cuda:{torch.cuda.device_count()}')
    with pytest.raises(ValueError, match='at least one store'):
        TritonTiles([], 10, 'cuda')
    short = write_store(tmp_path / 'c', source_counts()[:5, :20], cell_block=8)
    with pytest.raises(ValueError, match='whole cell block'):
        TritonTiles([short.X._matrix], 10, 'cuda')

def test_writing_before_loading_raises(tmp_path):
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    tiles = TritonTiles([anntile.open(tmp_path / 's').X._matrix], 10, 'cuda')
    with pytest.raises(RuntimeError, match='load'):
        written_batch(tiles, [0])

def test_too_many_positions_raise(tmp_path, monkeypatch):
    # The kernel's positions are int32; a smaller limit stands in for C * n_genes over 2^31
    monkeypatch.setattr(triton_tiles, 'MAX_POSITIONS', 8 * 9)
    anntile.write(source_adata(), tmp_path / 's', **SMALL)
    with pytest.raises(ValueError, match='positions'):
        TritonTiles([anntile.open(tmp_path / 's').X._matrix], 10, 'cuda')
