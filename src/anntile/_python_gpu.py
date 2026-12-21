"""
The python GPU batch source: GPU mode without the native library, over nvCOMP's Python package (nvidia-nvcomp-cu12).
Slow next to the native source, for portability and for checking it: the same batches from the same block ids.

At load the package's Python reader reads every whole cell block's counts of the first n_genes genes, and each block's
entries are held on the device gene by gene, as the native GPU tiles hold them: the local cell indices (uint8) and
the counts (uint16, held as int16 bits) are each one Bitcomp chunk per block, compressed from a fixed size (the
longest block's, across the stores), so every decompression has the same output size. One chunk per block keeps
nvCOMP from splitting it (its Python codec cuts buffers into 64 KiB chunks by default), and a block over nvCOMP's
largest Bitcomp chunk (16 MiB) is refused before loading. Per-gene entry counts (uint8) are held as they are.

Each batch is made when it is taken, on torch's current stream: its blocks' chunks are decoded by nvCOMP, and the
entries are scattered into a ring slot with plain torch ops. An epoch's batches are taken on one stream, and a new
epoch waits for the device, so a slot is rewritten only after its earlier uses. The tiles, the decode outputs, and
the ring are torch tensors; nvCOMP's codecs allocate their own scratch.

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

import weakref

import numpy as np
import torch

from anntile._gpu_producer import BITCOMP_RATIO, check_covariates
from anntile._gpu_tiles import cuda_device

ALIGN = 16  # Byte alignment of every chunk handed to nvCOMP
LOAD_GROUP_BLOCKS = 512  # Cell blocks read, encoded, and compressed at a time while loading
KINDS = dict(indices=torch.uint8, data=torch.int16)  # Per entry: local cell index; count (uint16 as int16 bits)
NVCOMP_DATA_TYPES = dict(indices='|u1', data='<u2')  # Bitcomp compresses by element type
BITCOMP_MAX_CHUNK_BYTES = 1 << 24  # nvcompBitcompCompressionMaxAllowedChunkSize in nvCOMP 6.1's bitcomp.h

def nvcomp_module():
    """Return nvCOMP's Python package, raising ImportError naming the install fix if it is missing."""
    try:
        import nvidia.nvcomp as nvcomp  # Not 'from nvidia import nvcomp', which skips sys.modules
    except ImportError:
        raise ImportError("backend='python' in mode='gpu' needs nvCOMP's Python package (nvidia-nvcomp-cu12): "
                          'uv pip install "anntile[torch]"') from None
    return nvcomp

def aligned(n):
    """Return n rounded up to a multiple of ALIGN."""
    return -(-n // ALIGN) * ALIGN

def expand_positions(starts, lengths, total):
    """
    Return the positions starts[i] + 0..lengths[i]-1, for every i in order (device tensors; total = lengths.sum()).

    Output position j of item i is j - out_start[i] + starts[i], where out_start[i] is where item i begins in the
    output; repeat_interleave spreads the per-item shift over its positions.
    """
    # For padded rows starting at [0, 8] with lengths [2, 3], the compact
    # row starts are [0, 2]. Adding shifts [0, 0, 6, 6, 6] to consecutive
    # indices gathers [0, 1, 8, 9, 10] without copying the padding.
    out_start = torch.cumsum(lengths, 0) - lengths
    return torch.arange(total, device=lengths.device) + torch.repeat_interleave(starts - out_start, lengths,
                                                                                output_size=total)

def prefix_nnz(matrix, n_genes, blocks):
    """Return the per-gene entry counts (uint8, blocks x n_genes) of these cell blocks' first n_genes genes."""
    touched = np.arange(-(-n_genes // matrix.gene_block))
    return matrix._fetch_nnz(blocks, touched)[:, :n_genes]

def block_entries(matrix, n_genes, blocks):
    """
    Return these whole cell blocks' entries of the first n_genes genes, gene by gene within each block, as (per-gene
    counts uint8 (blocks x n_genes), local cell indices uint8, counts uint16), the blocks end to end.
    """
    C = matrix.cell_block
    cells = (blocks[:, None] * C + np.arange(C)).ravel()
    coo = matrix.read(cells, np.arange(n_genes)).tocoo()
    block, local = coo.row // C, coo.row % C
    # Gene-major within a block, cells increasing within a gene: the order the GPU tiles hold
    order = np.lexsort((local, coo.col, block))
    nnz = np.bincount(block * n_genes + coo.col, minlength=len(blocks) * n_genes).reshape(len(blocks), n_genes)
    return nnz.astype(np.uint8), local[order].astype(np.uint8), coo.data[order].astype(np.uint16)

class PythonGpuSource:
    """GPU mode over nvCOMP's Python package: Bitcomp chunks per block, and batches made when taken."""

    def __init__(self, stores, n_genes, device, *, covariates=None):
        """
        :raises ImportError: if nvCOMP's Python package is missing, naming the fix.
        :raises ValueError: for settings the tiles cannot honor (such as a block over nvCOMP's 16 MiB chunk limit).
        """
        self.nvcomp = nvcomp_module()
        self.device = cuda_device(device)
        check_stores(stores, n_genes)
        check_covariates(covariates, stores, self.device)
        self.stores, self.n_genes, self.covariates = stores, n_genes, covariates
        self.cell_block = stores[0].cell_block

        # Entries per whole block of every store, from the per-gene counts, in block id order
        self.lengths = np.concatenate([prefix_nnz(m, n_genes, np.arange(m.shape[0] // m.cell_block)).sum(
            1, dtype=np.int64) for m in stores])
        self.n_blocks = len(self.lengths)

        # Every chunk of a kind is compressed from the longest block's size, so it must fit one Bitcomp chunk
        longest = max(int(self.lengths.max()), 1)
        self.chunk_bytes = {kind: aligned(longest * dtype.itemsize) for kind, dtype in KINDS.items()}
        if max(self.chunk_bytes.values()) > BITCOMP_MAX_CHUNK_BYTES:
            raise ValueError(f"GPU tiles hold each block's entries as one Bitcomp chunk of at most 16 MiB, but the "
                             f"longest block needs {max(self.chunk_bytes.values())} bytes: hold fewer genes, write the "
                             "store with smaller cell blocks, or read the store on the CPU")
        self.nnz = self.packed = None
        self.offsets = {kind: np.zeros(self.n_blocks, dtype=np.int64) for kind in KINDS}
        self.sizes = {kind: np.zeros(self.n_blocks, dtype=np.int64) for kind in KINDS}
        self._per_stream = {}  # Per CUDA stream: nvCOMP codecs, configs, and decode buffers

    def estimate_bytes(self):
        return int(self.lengths.sum() * 3 / BITCOMP_RATIO) + self.n_blocks * self.n_genes

    def load(self):
        with torch.cuda.device(self.device):
            self.nnz = torch.empty((self.n_blocks, self.n_genes), dtype=torch.uint8, device=self.device)
            groups = {kind: [] for kind in KINDS}  # Compressed groups: (packed buffer, offsets, sizes)
            first = 0  # Block id of the store's first block
            for m in self.stores:
                n = m.shape[0] // m.cell_block
                for start in range(0, n, LOAD_GROUP_BLOCKS):
                    blocks = np.arange(start, min(start + LOAD_GROUP_BLOCKS, n))
                    nnz, local, counts = block_entries(m, self.n_genes, blocks)
                    ids = first + blocks
                    # The entries read must be the ones the per-gene counts promised (their offsets come from them)
                    if not np.array_equal(nnz.sum(1, dtype=np.int64), self.lengths[ids]):
                        raise RuntimeError("the store's per-gene counts disagree with its entries: the store is "
                                           "damaged")
                    self.nnz[ids[0]:ids[-1] + 1] = torch.from_numpy(nnz).to(self.device)
                    for kind, values in (('indices', local), ('data', counts.view(np.int16))):
                        groups[kind].append(self._compress(kind, ids, torch.from_numpy(values).to(self.device)))
                first += n
            self._join(groups)
            # The load ran on the current stream: finish it before batches are made on another
            torch.cuda.synchronize(self.device)

    def device_bytes(self):
        if self.nnz is None:
            raise ValueError("the source must be loaded first")
        return sum(b.numel() for b in self.packed.values()) + self.nnz.numel()

    def start_epoch(self, block_ids, ring):
        return PythonGpuProducer(self, block_ids, ring)

    def close(self):
        # Batches may still be decoding from the held tensors on a consumer's stream
        if self.nnz is not None:
            torch.cuda.synchronize(self.device)
        self.nnz = self.packed = self.covariates = None
        self._per_stream.clear()

    def use_stream(self, stream):
        """Drop the codecs and decode buffers of every stream but this one: an epoch uses one stream."""
        for key in [key for key in self._per_stream if key != stream.cuda_stream]:
            del self._per_stream[key]

    def _codecs(self, stream):
        """Return the nvCOMP codecs and per-batch-size state bound to this CUDA stream (built once per stream)."""
        key = stream.cuda_stream
        if key not in self._per_stream:
            # One Bitcomp chunk per block: the codec's chunk size is the fixed size every chunk is compressed from
            codecs = {kind: self.nvcomp.Codec(algorithm='Bitcomp', cuda_stream=key, device_id=self.device.index,
                                              data_type=NVCOMP_DATA_TYPES[kind],
                                              uncomp_chunk_size=self.chunk_bytes[kind]) for kind in KINDS}
            self._per_stream[key] = dict(stream=key, codecs=codecs, configs={}, buffers={})
        return self._per_stream[key]

    def _configs(self, ctx, k):
        """Return, per kind, the (compression, decompression) configs of k fixed-size chunks (built once per k)."""
        if k not in ctx['configs']:
            ctx['configs'][k] = {}
            for kind, codec in ctx['codecs'].items():
                comp = codec.compression_config([self.chunk_bytes[kind]] * k)
                ctx['configs'][k][kind] = (comp, codec.decompression_config(comp))
        return ctx['configs'][k]

    def _decode_buffers(self, ctx, k):
        """Return, per kind, a (k, chunk bytes) decode buffer and its nvCOMP views (built once per batch size)."""
        if k not in ctx['buffers']:
            ctx['buffers'][k] = {}
            for kind in KINDS:
                S = self.chunk_bytes[kind]
                buffer = torch.empty((k, S), dtype=torch.uint8, device=self.device)
                ctx['buffers'][k][kind] = (buffer, self.nvcomp.as_arrays(buffer, [i * S for i in range(k)], [S] * k,
                                                                         cuda_stream=ctx['stream']))
        return ctx['buffers'][k]

    def _compress(self, kind, ids, values):
        """Return (packed buffer, offsets, sizes): these blocks' entries of one kind, one compressed chunk each."""
        ctx = self._codecs(torch.cuda.current_stream(self.device))
        codec, k, S, dtype = ctx['codecs'][kind], len(ids), self.chunk_bytes[kind], KINDS[kind]

        # Each block's entries at the start of its own fixed-size, zero-padded row
        lengths = torch.from_numpy(self.lengths[ids]).to(self.device)
        padded = torch.zeros((k, S), dtype=torch.uint8, device=self.device)
        row_starts = torch.arange(k, device=self.device) * (S // dtype.itemsize)
        padded.view(dtype).view(-1)[expand_positions(row_starts, lengths, len(values))] = values

        # Compress every row into its own slot of the largest compressed size
        cap = aligned(int(codec.get_max_comp_buffer_size(self.nvcomp.as_array(padded[0]))))
        slots = torch.empty((k, cap), dtype=torch.uint8, device=self.device)
        comp, _ = self._configs(ctx, k)[kind]
        encoded = codec.encode(
            self.nvcomp.as_arrays(padded, [i * S for i in range(k)], [S] * k, cuda_stream=ctx['stream']),
            out=self.nvcomp.as_arrays(slots, [i * cap for i in range(k)], [cap] * k, cuda_stream=ctx['stream']),
            compression_config=comp)
        sizes = np.array([int(encoded[i].buffer_size) for i in range(k)], dtype=np.int64)

        # Pack the compressed chunks end to end at aligned offsets
        offsets = np.concatenate([[0], np.cumsum(-(-sizes // ALIGN) * ALIGN)]).astype(np.int64)
        packed = torch.empty(int(offsets[-1]), dtype=torch.uint8, device=self.device)
        sizes_device = torch.from_numpy(sizes).to(self.device)
        n = int(sizes.sum())
        src = expand_positions(torch.arange(k, device=self.device) * cap, sizes_device, n)
        dst = expand_positions(torch.from_numpy(offsets[:-1]).to(self.device), sizes_device, n)
        packed[dst] = slots.view(-1)[src]
        return packed, offsets[:-1], sizes

    def _join(self, groups):
        """Hold each kind's compressed groups as one buffer, with every block's chunk offset and size in it."""
        self.packed = {}
        for kind, parts in groups.items():
            base, block = 0, 0
            for buffer, offsets, sizes in parts:
                self.offsets[kind][block:block + len(sizes)] = base + offsets
                self.sizes[kind][block:block + len(sizes)] = sizes
                base += buffer.numel()  # A multiple of ALIGN, so offsets stay aligned
                block += len(sizes)
            self.packed[kind] = torch.cat([buffer for buffer, _, _ in parts])

    def make_batch(self, ids, out):
        """Write the batch of these block ids (host, int64) into out, on torch's current stream."""
        if self.nnz is None:
            raise ValueError("the source is closed or not loaded")
        ctx = self._codecs(torch.cuda.current_stream(self.device))
        configs, buffers = self._configs(ctx, len(ids)), self._decode_buffers(ctx, len(ids))
        k, C, n_genes, width = len(ids), self.cell_block, self.n_genes, out.shape[1]

        # Decode every block's chunk of each kind into a fixed-size row, then gather the rows' entries end to end
        lengths = torch.from_numpy(self.lengths[ids]).to(self.device)
        total = int(self.lengths[ids].sum())
        entries = {}
        for kind, dtype in KINDS.items():
            buffer, dsts = buffers[kind]
            srcs = self.nvcomp.as_arrays(self.packed[kind], self.offsets[kind][ids].tolist(),
                                         self.sizes[kind][ids].tolist(), cuda_stream=ctx['stream'])
            ctx['codecs'][kind].decode(srcs, out=dsts, decompression_config=configs[kind][1])
            row_starts = torch.arange(k, device=self.device) * (self.chunk_bytes[kind] // dtype.itemsize)
            entries[kind] = buffer.view(dtype).view(-1)[expand_positions(row_starts, lengths, total)]

        # Scatter: within a block, gene g's entries come nnz[block, g] at a time; row = block's first row + cell
        ids_device = torch.from_numpy(ids).to(self.device)
        nnz = self.nnz[ids_device].reshape(-1).long()
        gene = torch.repeat_interleave(torch.arange(n_genes, device=self.device).repeat(k), nnz, output_size=total)
        row = entries['indices'].long() + torch.repeat_interleave(torch.arange(k, device=self.device) * C, lengths,
                                                                  output_size=total)
        out[:, :n_genes] = 0
        # Counts are uint16 held as int16 bits: widen and mask to get the unsigned value back
        out.view(-1)[row * width + gene] = (entries['data'].int() & 0xFFFF).float()

        # Each cell's covariates after its genes
        if self.covariates is not None:
            out[:, n_genes:] = self.covariates[(ids_device[:, None] * C + torch.arange(C, device=self.device)).ravel()]

class PythonGpuProducer:
    """
    Iterate over the batches of these block ids, each made into the next ring slot when taken. Every batch is taken on
    the same CUDA stream (torch's current stream at the first batch), made ready there, and used only on that stream
    until the next is taken; a later producer on the same ring waits for the work queued before it starts.
    """

    def __init__(self, source, block_ids, ring):
        """
        :param source: a loaded PythonGpuSource.
        :param block_ids: int64 (batches, blocks per batch).
        :param ring: a DeviceRing (staged=False) of (blocks per batch x cells per block, n_genes + covariate columns)
            on the source's device.
        :raises ValueError: for settings the producer cannot honor.
        """
        block_ids = np.ascontiguousarray(block_ids, dtype=np.int64)
        check_settings(source, block_ids, ring)
        self.source, self.block_ids, self.ring = source, block_ids, ring
        self.made, self.stream = 0, None
        # Earlier epochs' consumers may still use the ring's slots, on any stream: wait for them, as the native
        # producers do
        torch.cuda.synchronize(source.device)
        # The ring records its producer while it is open, as the native producers' rings do
        self._finalizer = weakref.finalize(self, int)
        ring.producer = self._finalizer

    def __iter__(self):
        return self

    def __next__(self):
        if not self._finalizer.alive:
            raise ValueError("the producer is closed")
        if self.made >= len(self.block_ids):
            raise StopIteration
        stream = self.consumer_stream()
        slot = self.ring.slots[self.made % len(self.ring.slots)]
        with torch.cuda.device(self.source.device), torch.cuda.stream(stream):
            self.source.make_batch(self.block_ids[self.made], slot)
        self.made += 1
        slot.record_stream(stream)  # torch's allocator must not reuse it before the consumer's stream is done
        return slot

    def consumer_stream(self):
        """Return the epoch's stream, fixed at the first batch; raise ValueError if the current stream is another."""
        stream = torch.cuda.current_stream(self.source.device)
        if self.stream is None:
            self.stream = stream
            self.source.use_stream(stream)
        elif stream != self.stream:
            raise ValueError("batches must be taken on one CUDA stream (torch's current stream at the first batch)")
        return stream

    def close(self):
        """End the epoch and free the ring for the next producer. Idempotent."""
        self._finalizer()

    def stats(self):
        """Return the batches made (the native producers' other counters do not apply)."""
        return {'batches': self.made}

def check_settings(source, block_ids, ring):
    """Raise ValueError unless the producer can make these batches."""
    if source.nnz is None:
        raise ValueError("the source must be loaded first")
    if block_ids.ndim != 2 or block_ids.shape[1] < 1:
        raise ValueError("block_ids must be (batches, blocks per batch), at least 1 block per batch")
    if block_ids.size and (block_ids.min() < 0 or block_ids.max() >= source.n_blocks):
        raise ValueError(f"block ids must be 0 to {source.n_blocks - 1}, the source's blocks")
    n_covariates = 0 if source.covariates is None else source.covariates.shape[1]
    if getattr(ring, 'torch_device', None) != source.device:
        raise ValueError(f"the ring must be a DeviceRing on the source's device, {source.device}")
    ring.check(1, (block_ids.shape[1] * source.cell_block, source.n_genes + n_covariates), staged=False)
    if ring.producer is not None and ring.producer.alive:
        raise ValueError("the ring is in use by another producer: close that one first")

def check_stores(stores, n_genes):
    """Raise ValueError unless the source can hold these stores' first n_genes genes."""
    if not stores:
        raise ValueError("GPU tiles need at least one store")
    if any(m.cell_block != stores[0].cell_block for m in stores):
        raise ValueError("the stores must have the same cells per block")
    n_min = min(m.shape[1] for m in stores)
    if not 1 <= n_genes <= n_min:
        raise ValueError(f"n_genes must be 1 to {n_min}, the genes of every store")
