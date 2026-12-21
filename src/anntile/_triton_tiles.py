"""
Hold the counts of selected genes of AnnTile stores on a CUDA device, bit-packed, and write batches of cell blocks with
a Triton kernel.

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

Held format. Inside a cell block of C cells, each stored entry of the selected genes is a position
p = gene * C + cell, and positions increase in the order tiles store entries (by gene, then by cell). A block is thus
a sorted list of positions with one count each. The entries of each block are cut into segments of SEGMENT entries,
and each segment into miniblocks of MINIBLOCK entries. Two streams are bit-packed into 32-bit words, end to end:

- gaps: p_j - p_(j-1) - 1, and 0 for the first entry of a segment;
- counts minus 1 (stored counts are at least 1).

Each miniblock stores, per stream, the bit width of its largest value (uint8), and its entries use that width. Each
segment stores its first position, its entry count, and the bit offset of its first entry in each stream; each block
stores its first segment and its segment count. A segment decodes on its own, so every segment of a batch is decoded
in parallel. This holds less than the native backend's Bitcomp tiles, and needs neither nvCOMP nor compiled code
beyond what Triton builds.

Loading reads the stores through a reader: anntile's native store index, which reads and decompresses outside Python,
or the package's zstandard reader. By default it picks the fastest one that can run (native when the native library
loads, else zstandard). Both hold the same arrays.

Blocks of several stores are held as one: global block ids number the whole cell blocks of the first store, then of
the next. A store's partial last cell block is not held.
"""

import contextlib
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import triton
import triton.language as tl

from anntile import _native, spec

MINIBLOCK = 16  # Entries sharing a bit width; smaller saves bits on outliers but stores more widths
SEGMENT = 1024  # Entries decoded by one kernel program (a multiple of MINIBLOCK, a power of two for tl.arange)
MINIBLOCKS_PER_SEGMENT = SEGMENT // MINIBLOCK
GROUP_ENTRIES = 1 << 23  # Entries encoded at a time: about 120 bytes of device temporaries each, about 1 GB
MAX_POSITIONS = 1 << 31  # C * n_genes positions must fit the kernel's int32 positions
MAX_READ_THREADS = 16  # Reader threads while loading (each read still runs some Python steps one at a time)
READERS = ('auto', 'native', 'zstandard')  # The readers a load can read the stores through; auto picks one

class TritonTiles:
    """
    The counts of the selected genes of every whole cell block of one or more stores, held on a CUDA
    device in the bit-packed format of this module, written into batches by a Triton kernel.

    :param matrices: the stores' X (TiledMatrix), read as one: global block ids follow the stores' order.
    :param n_genes: the number of output genes.
    :param columns: stored gene positions per matrix, or None for prefixes.
    :param device: a CUDA device.
    :param reader: what loads read the stores through, case-insensitive: 'native' (anntile's native store index),
        'zstandard' (the package's reader), or 'auto' for the fastest of these that can run.
    :raises ValueError: if there is no store or no whole cell block, the stores disagree in cells per block, n_genes
        is not 1 to every store's gene count, C * n_genes exceeds the format's positions, the device is not a
        visible CUDA device, or the reader is not one of READERS.
    :raises NativeLibraryMissing: naming the fix, if reader is 'native' and the native library cannot be loaded.
    """

    def __init__(self, matrices, n_genes, device, *, reader='auto', columns=None):
        self.matrices = list(matrices)
        self.n_genes = n_genes
        self.device = torch.device(device)
        self.requested_reader = canonical_reader(reader)
        validate_settings(self.matrices, n_genes, self.device)
        if self.requested_reader == 'native':
            check_native_reader()
        self.columns = columns if columns is not None else [np.arange(n_genes)] * len(self.matrices)
        self.cell_block = self.matrices[0].cell_block
        self.n_blocks = sum(m.shape[0] // m.cell_block for m in self.matrices)
        self.held = None  # Device arrays of the held format (see load), None until loaded
        self.reader = None  # The reader the last load used: 'native' (the store index) or 'zstandard'
        self.max_segments = 0  # The most segments of one block: the kernel grid's first axis

    def load(self):
        """
        Read the held genes of every whole cell block from the stores and hold them on the device.

        :raises ValueError: naming the fix, if the stores are read natively (reader 'native', or 'auto' with the
            native library installed) and the process may not keep every shard file of a store open.
        """
        parts = []
        # Groups are read whole, one per thread; the CPUs this process may use (a Slurm job's, not the node's)
        threads = min(MAX_READ_THREADS, len(os.sched_getaffinity(0)))
        reader = chosen_reader(self.requested_reader)
        for matrix, columns in zip(self.matrices, self.columns):
            # Size the native index and read groups through the last physical column, not the output width.
            extent = int(columns.max()) + 1
            # One store at a time, so only its shard files count against the open-file limit. The pool exits first,
            # once its reads are done, and then the store closes, also when a step fails.
            with chunk_readers(matrix, extent, threads, reader) as readers, ThreadPoolExecutor(threads) as pool:
                for entries in read_groups(pool, threads, matrix, readers, extent, columns):
                    parts.append(encode_group(*entries, self.cell_block, self.device))
        self.held = assemble(parts, self.device)
        self.reader = reader
        self.max_segments = int(self.held['block_segments'].max()) if self.held['block_segments'].numel() else 0

    def device_bytes(self):
        """Return the device bytes of the held arrays (0 before load)."""
        if self.held is None:
            return 0
        return sum(t.numel() * t.element_size() for t in self.held.values())

    def write_counts(self, ids, out):
        """
        Write the counts of these cell blocks into the first n_genes columns of out, on the current CUDA stream.

        Columns after the first n_genes are left as they are (a batch buffer's covariates follow its genes).

        :param ids: global block ids, a 1-D int64 tensor on the device; a block may appear more than once.
        :param out: a contiguous float32 (len(ids) * C, row_width) tensor on the device, row_width >= n_genes; rows
            are block by block in the order of ids, cells in stored order.
        :raises RuntimeError: if the tiles are not loaded yet.
        """
        if self.held is None:
            raise RuntimeError("load() the Triton GPU tiles before writing batches")
        held = self.held
        out[:, :self.n_genes].zero_()
        # A store with no entries in its held genes has no segments: the zeros are the whole batch
        if self.max_segments == 0 or len(ids) == 0:
            return
        grid = (self.max_segments, len(ids))
        with torch.cuda.device(self.device):
            decode_scatter_kernel[grid](ids, held['block_first_segment'], held['block_segments'],
                                        held['segment_position'], held['segment_entries'], held['gap_offset'],
                                        held['count_offset'], held['gap_widths'], held['count_widths'],
                                        held['gap_words'], held['count_words'], out, out.shape[1],
                                        C=self.cell_block, M=MINIBLOCK, SEGMENT=SEGMENT)

def launch_dummy(device):
    """
    Launch the kernel once, on one block with nothing held, and wait for it: Triton compiles the kernel and builds its
    launcher (with the host's C compiler) at the first launch, so this raises what that build raises.
    """
    device = torch.device(device)
    ints = torch.zeros(1, dtype=torch.int32, device=device)
    offsets = torch.zeros(1, dtype=torch.int64, device=device)
    widths = torch.zeros(1, dtype=torch.uint8, device=device)
    out = torch.zeros((1, 1), dtype=torch.float32, device=device)
    with torch.cuda.device(device):
        decode_scatter_kernel[(1, 1)](offsets, ints, ints, ints, ints, offsets, offsets, widths, widths, ints, ints,
                                      out, 1, C=1, M=MINIBLOCK, SEGMENT=SEGMENT)
        torch.cuda.synchronize(device)

def validate_settings(matrices, n_genes, device):
    """Raise ValueError unless these stores, n_genes, and device can be held."""
    if not matrices:
        raise ValueError("TritonTiles needs at least one store")
    if len({m.cell_block for m in matrices}) > 1:
        raise ValueError(f"the stores must have the same cells per block, got {[m.cell_block for m in matrices]}")
    fewest_genes = min(m.shape[1] for m in matrices)
    if not 1 <= n_genes <= fewest_genes:
        raise ValueError(f"n_genes must be 1 to {fewest_genes} (the stores' fewest genes), got {n_genes}")
    if matrices[0].cell_block * n_genes > MAX_POSITIONS:
        raise ValueError(f"{matrices[0].cell_block} cells per block x {n_genes} genes exceed the GPU tiles' "
                         f"{MAX_POSITIONS} positions per block; hold fewer genes or use mode='cpu'")
    if all(m.shape[0] < m.cell_block for m in matrices):
        raise ValueError("the stores hold no whole cell block, so there is nothing to hold")
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise ValueError(f"the Triton GPU tiles need an available cuda device, got {device}")
    if device.index is not None and device.index >= torch.cuda.device_count():
        raise ValueError(f"{device} is not a CUDA device here ({torch.cuda.device_count()} visible); pick another")

def canonical_reader(reader):
    """Return a reader name in lower case; raise ValueError, naming the choices, unless it is one of READERS."""
    canonical = reader.lower() if isinstance(reader, str) else reader
    if canonical not in READERS:
        raise ValueError(f"reader must be 'auto', 'native', or 'zstandard', got {reader!r}")
    return canonical

def chosen_reader(requested):
    """Return the reader a load uses when this one is asked for: auto is native if the library loads, else zstandard."""
    if requested != 'auto':
        return requested
    return 'native' if has_native_reader() else 'zstandard'

def check_native_reader():
    """Raise NativeLibraryMissing, naming the reason and the fix, unless the native reader can run here."""
    try:
        _native.cpu_library()
    except _native.NativeLibraryMissing as error:
        raise _native.NativeLibraryMissing(f"reader='native' cannot run here: {error}; or use reader='zstandard' "
                                           "(or 'auto', which picks it when the library is missing)") from error

def has_native_reader():
    """Return True if anntile's native library is installed and loads here, so loads read through its store index."""
    try:
        _native.cpu_library()
    except _native.NativeLibraryMissing:
        return False
    return True

@contextlib.contextmanager
def chunk_readers(matrix, n_genes, threads, reader):
    """
    Yield the chunk readers a load of the store reads through, for TiledMatrix.block_entries: the native store
    index's for reader 'native', or None for the store's own readers.

    The native store is open only within the with statement. A store with no whole cell block, which the load does
    not read, is not opened.
    """
    if reader != 'native' or matrix.shape[0] < matrix.cell_block:
        yield None
        return
    from anntile._store_index import NativeStore  # Only with the library: it imports the Unix-only resource module

    store = NativeStore(matrix, matrix.shape[0] // matrix.cell_block, -(-n_genes // matrix.gene_block),
                        threads=threads)
    try:
        yield {name: NativeChunks(store, name) for name in _native.ARRAYS}
    finally:
        store.close()

class NativeChunks:
    """One sharded X array of a NativeStore, read like ShardReader.read_chunks (TiledMatrix.block_entries' readers)."""

    def __init__(self, store, name):
        self.store = store
        self.name = name
        self.dtype = np.dtype(spec.X_ARRAY_DTYPES[name]).newbyteorder('<')  # Chunks are stored little-endian

    def read_chunks(self, coords):
        """Return the decoded items of the chunks at these chunk-grid coordinates, flat (zeros if not stored)."""
        # The library takes two coordinates per chunk, the second 0 for the 1-D streams
        grid = np.zeros((len(coords), 2), dtype=np.int64)
        if len(coords):
            given = np.asarray(coords, dtype=np.int64)
            grid[:, :given.shape[1]] = given
        return list(self.store.read_chunks(self.name, grid).view(self.dtype))

def read_groups(pool, ahead, matrix, readers, extent, columns):
    """
    Yield the held entries of every whole cell block of the store, group by group, as read_group returns them.

    Groups are read in the pool, up to ahead groups beyond the one yielded, so reading overlaps the caller's
    encoding while only a few groups are in host memory at once. Each group is read on one thread, so a store of
    fewer groups than threads reads on fewer threads (a possible optimization: read a group's chunks in the pool).
    """
    colmap = np.full(matrix.shape[1], -1, dtype=np.int32)
    colmap[columns] = np.arange(len(columns), dtype=np.int32)
    touched = np.unique(columns // matrix.gene_block)
    # Filtering sorted genes preserves position order. A panel like [9, 2]
    # reverses the order of the two genes, so read_group must sort again
    # before we can represent the distances between entries as unsigned gaps.
    reorder = np.any(columns[1:] < columns[:-1])
    pending = deque()
    for blocks in block_groups(matrix, extent):
        pending.append(pool.submit(read_group, matrix, blocks, colmap, touched, reorder, readers))
        if len(pending) > ahead:
            yield pending.popleft().result()
    while pending:
        yield pending.popleft().result()

def block_groups(matrix, n_genes):
    """Return the store's whole cell blocks cut into consecutive groups of about GROUP_ENTRIES held entries."""
    n_blocks = matrix.shape[0] // matrix.cell_block
    # The stream range of a block's covering gene blocks bounds its held entries from above (it can include genes
    # past n_genes and, for the last gene block, the block's padding)
    covering = -(-n_genes // matrix.gene_block)
    offsets = matrix.tile_offsets[:n_blocks]
    bound = offsets[:, covering] - offsets[:, 0]
    # Assign each block by its cumulative end. A change of group marks a
    # split between blocks. GROUP_ENTRIES is a target because splitting
    # inside a block would separate entries needed by the same decoder.
    group = np.cumsum(bound) // GROUP_ENTRIES
    return [blocks for blocks in np.split(np.arange(n_blocks), np.flatnonzero(np.diff(group)) + 1) if len(blocks)]

def read_group(matrix, blocks, colmap, touched, reorder, readers):
    """Read selected entries once in the block, output gene, and cell order required by gap encoding."""
    rows, genes, counts = matrix.block_entries(blocks, colmap, touched, readers=readers)
    if reorder:
        # A stable sort preserves the stored cell order within each gene.
        order = np.lexsort((genes, rows // matrix.cell_block))
        rows, genes, counts = rows[order], genes[order], counts[order]
    return rows, genes, counts, len(blocks)

def encode_group(rows, genes, counts, n_blocks, C, device):
    """
    Return one group's held arrays, in host memory, with offsets relative to the group.

    The group's entries (block by block, positions increasing within each block) are encoded on the device.
    """
    rows, genes, counts = (to_device(a, device) for a in (rows, genes, counts))
    n_entries = rows.numel()

    # Each entry's block and cell (rows count C per block), each block's entry count, the entry's index within its
    # block, its segment (numbered across the group), and its miniblock (numbered MINIBLOCKS_PER_SEGMENT per segment,
    # so a segment's widths are one fixed-size row)
    block = rows // C
    cells = rows - block * C
    del rows  # Not used past here: keeps the group's device peak down
    lengths = torch.bincount(block, minlength=n_blocks)
    index = torch.arange(n_entries, device=device) - (torch.cumsum(lengths, 0) - lengths)[block]
    block_segments = -(-lengths // SEGMENT)
    first_segment = torch.cumsum(block_segments, 0) - block_segments
    segment = first_segment[block] + index // SEGMENT
    miniblock = segment * MINIBLOCKS_PER_SEGMENT + (index % SEGMENT) // MINIBLOCK
    starts = index % SEGMENT == 0
    n_segments = int(block_segments.sum())

    # Gaps between consecutive positions of a segment, minus 1 (positions strictly increase); 0 at a segment's start
    # For positions [4, 5, 9], store base 4 and gaps [0, 0, 3].
    # Adding the entry number and a prefix sum of gaps recovers each
    # position independently of any preceding segment.
    positions = genes.long() * C + cells
    gaps = positions - torch.roll(positions, 1) - 1
    gaps[starts] = 0
    held = dict(block_segments=block_segments.int(), segment_position=positions[starts].int(),
                segment_entries=torch.bincount(segment, minlength=n_segments).int())
    for name, values in (('gap', gaps), ('count', counts.long() - 1)):
        widths = torch.zeros(n_segments * MINIBLOCKS_PER_SEGMENT, dtype=torch.int64, device=device)
        # Use the widest value in each miniblock so the decoder can locate
        # entries without a per-entry index. One large count widens only its
        # miniblock. A run of ones becomes zeros and takes no payload bits.
        widths.scatter_reduce_(0, miniblock, bit_length(values), 'amax')
        words, offsets = pack(values, widths[miniblock])
        held[name + '_widths'] = widths.to(torch.uint8)
        held[name + '_words'] = words
        held[name + '_offset'] = offsets[starts]
    # Pageable host memory: pinned blocks would stay cached by torch after load, about twice the held size
    return {key: value.cpu() for key, value in held.items()}

def bit_length(values):
    """Return the bits needed for each non-negative int64 value below 2^53 (0 for 0)."""
    # frexp writes v = m * 2^e with m in [0.5, 1): e is the bit length, exactly, for doubles holding integers
    return torch.frexp(values.double()).exponent.long()

def pack(values, widths):
    """
    Return (words, bit offsets): values packed end to end at these widths into int32 words, and each one's offset.

    The words are 32-bit patterns (int32 storage); a value may spill from one word into the next.
    """
    offsets = torch.cumsum(widths, 0) - widths
    total_bits = int(offsets[-1] + widths[-1]) if len(values) else 0
    n_words = -(-total_bits // 32)
    # Two spare words: a zero-width value at the very end sits at word n_words, and its spill goes one past that
    words = torch.zeros(n_words + 2, dtype=torch.int64, device=values.device)
    # A five-bit value starting at bit 30 leaves two bits in this word
    # and puts its upper three bits at the start of the next word.
    word, shift = offsets // 32, offsets % 32
    # Values occupy disjoint bits, so adding them into the words is the same as OR-ing them in
    words.index_add_(0, word, (values << shift) & 0xFFFFFFFF)
    words.index_add_(0, word + 1, values >> (32 - shift))
    # The spare words hold only zeros; reinterpret each 32-bit pattern as int32 for storage
    words = words[:n_words]
    return (words - (words >= 1 << 31).long() * (1 << 32)).int(), offsets

def assemble(parts, device):
    """
    Return the held arrays of all groups on the device, each allocated once at its final size.

    Each group's segment numbers and bit offsets are shifted by the segments and words of the groups before it (the
    parts are updated in place, gaining their block_first_segment).
    """
    segments_before, gap_words_before, count_words_before = 0, 0, 0
    for part in parts:
        n_segments = len(part['segment_entries'])
        block_segments = part['block_segments'].numpy().astype(np.int64)
        part['block_first_segment'] = (np.cumsum(block_segments) - block_segments + segments_before).astype(np.int32)
        # Every group starts on a new word. Advance by whole words, including
        # unused bits at the tail, before adding the group's local bit offsets.
        part['gap_offset'] = part['gap_offset'].numpy() + 32 * gap_words_before
        part['count_offset'] = part['count_offset'].numpy() + 32 * count_words_before
        segments_before += n_segments
        gap_words_before += len(part['gap_words'])
        count_words_before += len(part['count_words'])
    held = {}
    for key in parts[0]:
        values = [torch.as_tensor(part[key]) for part in parts]
        out = torch.empty(sum(len(v) for v in values), dtype=values[0].dtype, device=device)
        start = 0
        for v in values:
            out[start:start + len(v)].copy_(v)
            start += len(v)
        held[key] = out
    return held

def to_device(array, device):
    """Return a host array as a device tensor."""
    return torch.from_numpy(np.ascontiguousarray(array)).to(device)

@triton.jit
def unpack(words_ptr, bit, width, mask):
    """Return the width-bit values (width 0 to 31) starting at these bit offsets of a packed 32-bit stream."""
    word = bit // 32
    shift = (bit % 32).to(tl.uint32)
    width = width.to(tl.uint32)
    # Only the words a value occupies are read: none for width 0 (which may sit just past the stream's last word),
    # and the next word only when the value spills into it
    lo = tl.load(words_ptr + word, mask=mask & (width > 0), other=0).to(tl.uint32, bitcast=True)
    hi = tl.load(words_ptr + word + 1, mask=mask & (shift + width > 32), other=0).to(tl.uint32, bitcast=True)
    # Logical shifts on uint32. The bits above the value's first word come from the next word, unless shift is 0
    # (a shift by 32 is undefined). Then the value's width low bits are kept by shifting them to the top and back,
    # with width 0 giving 0 (again avoiding a shift by 32).
    v = (lo >> shift) | tl.where(shift == 0, 0, hi << (32 - shift))
    return tl.where(width == 0, 0, (v << (32 - width)) >> (32 - width)).to(tl.int32)

# Grid: (the largest segment count of a block, blocks of the batch). Program (j, b) decodes segment j of block ids[b]
# (nothing if that block has fewer segments) and writes its counts into the batch rows of block b:
# out[(b * C + cell) * row_width + gene] = count. Only 1-D tensors and 1-D scans are used: Triton 2.3 fails to compile
# scans along an axis of a 2-D tensor.
@triton.jit
def decode_scatter_kernel(ids_ptr, first_segment_ptr, segments_ptr, position_ptr, entries_ptr, gap_offset_ptr,
                          count_offset_ptr, gap_widths_ptr, count_widths_ptr, gap_words_ptr, count_words_ptr,
                          out_ptr, row_width, C: tl.constexpr, M: tl.constexpr, SEGMENT: tl.constexpr):
    # The grid covers the longest block. For a shorter block, mask entire
    # surplus segments with live, then mask the unused lanes of its last
    # segment with valid. Only live segments have an entry count to read.
    j = tl.program_id(0)
    b = tl.program_id(1)
    block = tl.load(ids_ptr + b)
    live = j < tl.load(segments_ptr + block)
    s = tl.load(first_segment_ptr + block) + j
    n = tl.load(entries_ptr + s, mask=live, other=0)
    e = tl.arange(0, SEGMENT)
    valid = e < n

    # Gaps: an entry's width is its miniblock's, and its bit offset is the sum of the widths of the entries before it
    width = tl.load(gap_widths_ptr + s * (SEGMENT // M) + e // M, mask=valid, other=0).to(tl.int32)
    bit = tl.load(gap_offset_ptr + s, mask=live, other=0) + (tl.cumsum(width, 0) - width).to(tl.int64)
    gap = tl.where(valid, unpack(gap_words_ptr, bit, width, valid), 0)

    # Position of entry e: p_e = p_0 + sum over 0 < i <= e of (gap_i + 1) = p_0 + e + (gaps up to e, as gap_0 = 0)
    position = tl.load(position_ptr + s, mask=live, other=0) + e + tl.cumsum(gap, 0)

    # Counts, stored minus 1, the same way
    width = tl.load(count_widths_ptr + s * (SEGMENT // M) + e // M, mask=valid, other=0).to(tl.int32)
    bit = tl.load(count_offset_ptr + s, mask=live, other=0) + (tl.cumsum(width, 0) - width).to(tl.int64)
    count = unpack(count_words_ptr, bit, width, valid) + 1

    gene = position // C
    cell = position - gene * C
    tl.store(out_ptr + (b * C + cell).to(tl.int64) * row_width + gene, count.to(tl.float32), mask=valid)
