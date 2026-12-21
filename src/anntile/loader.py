"""
AnnTileLoader: batches of float32 counts, with covariates, from one or more AnnTile stores, for training.

Three modes hold the data in different places and share one sampling scheme:

- mode='gpu': every whole cell block's tiles of the genes asked for are held on the GPU, compressed, and each batch
  is decoded there: by the native library (nvCOMP Bitcomp tiles), or by Triton kernels (backend='triton', bit-packed
  tiles), which need no compiled library of anntile's. For prefixes only, backend='python' can also decode
  GPU tiles with nvCOMP's Python package.
- mode='cpu': the store's compressed chunks are read into host RAM once; native threads decompress each batch from
  memory and copy it to the device. For non-prefix panels, Python can cache sparse counts instead.
- mode='backed': shard indexes stay in memory; native threads read each batch's chunks from the store's
  files, decompress them, and copy the batch to the device. Where the native library cannot run, backend='python'
  reads each batch on the calling thread with AnnTile.X.read, slowly.

Shuffling packs store tails into extra blocks and varies which rows form the final remainder.
Epoch e permutes blocks using (seed, e) and sorts each batch's blocks. Without shuffling, rows follow source order.
By default, each epoch returns every cell in source order, including the final incomplete batch.

A batch is valid only until the next one is taken: its buffer is then reused. Use it in one step, or clone it.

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

from contextlib import closing
import warnings

import numpy as np

try:
    import torch
except ImportError:
    raise ImportError('AnnTileLoader needs torch: uv pip install "anntile[torch]"') from None

from anntile._blocks import BlockReader, DEFAULT_PREFETCH, OUTPUTS
from anntile.dataset import AnnTileDataset, canonical_choice, open_tiles, positive_int

# DataLoader options the loader does not take, and what to use instead
DATALOADER_OPTIONS = {
    'num_workers': "use threads", 'generator': "use seed",
    'pin_memory': "not needed: the loader pins its own buffers", 'collate_fn': "not supported",
    'sampler': "not supported", 'batch_sampler': "not supported", 'worker_init_fn': "not supported",
    'persistent_workers': "not supported", 'timeout': "not supported",
}

class AnnTileLoader:
    """
    Iterate over batches of float32 counts from one or more AnnTile stores, on device, one epoch per iter().

    Pass an open AnnTileDataset as tiles to reuse its storage. Specify storage
    options on the dataset and batch_size by keyword on the loader. Closing
    the loader leaves a supplied dataset open.

    :param tiles: a dataset, an AnnTile, a store path, or a list of stores read in order.
    :param n_genes: take this many leading genes, or all columns of each input when omitted.
    :param genes: select genes as in tiles[:, genes] instead of n_genes. Every store must yield the
        same names in the same order with distinct positions. Only gene views are supported, not cell subsets.
        Native GPU packing reads through the last requested physical gene block. Native CPU and
        backed readers request chunks that overlap selected tiles. For non-prefix panels, Python
        supports CPU and backed modes, and Triton supports GPU mode.
    :param batch_size: cells per batch, a positive multiple of the stores' cells per block.
    :param mode: where block reads keep counts. Use 'gpu' (default) for GPU memory, 'cpu' for host RAM,
        or 'backed' for disk. A supplied dataset already sets the mode and device.
    :param shuffle: shuffle blocks each epoch. The default (False) preserves source cell order across stores.
    :param drop_last: drop the final incomplete batch. The default (False) returns every cell.
    :param seed: epoch e's order is drawn from (seed, e); None means 0.
    :param covariates: one float matrix per store (one matrix for one store), a row per cell in tiles.obs order;
        each batch row gets its cell's covariates after the genes.
    :param device: where batches arrive. The default is 'cuda' even in CPU and backed modes.
        Use device='cpu' with mode='cpu' or mode='backed' for CPU training.
    :param threads: native reader threads in modes 'cpu' and 'backed'; None means 8.
    :param prefetch_factor: batches made ahead per thread, as DataLoader's: the ring holds about prefetch_factor x
        threads + 1 batches in modes 'cpu' and 'backed', and prefetch_factor + 1 in mode 'gpu'; None means 2. The
        python backend makes each batch when taken.
    :param output: 'tuple' (counts, covariates), 'dict' {'counts', 'covariates'}, both views of one buffer, or
        'joined', that buffer (cells, n_genes + covariate columns); covariates is None without covariates.
    :param backend: implementation for block reads. Leave 'auto' to prefer native and fall back to
        Triton or Python where supported. Set 'native', 'triton', or 'python' to require one implementation.
        The selected backend is available as loader.backend.
    :param reader: how to decompress stored chunks. Leave 'auto' unless selecting the Triton backend's
        'native' or 'zstandard' reader. Native and Python backends have fixed readers. For non-prefix
        panels, reader='zstandard' with backend='auto' selects Triton on GPU or Python on the host.

    When unshuffled blocks would change public row order, the loader warns and reads
    indexed rows from the input. It skips preloading when constructed directly from stores.

    A batch is valid only until the next one is taken (its ring buffer is then reused): use it in one step, or
    .clone() it to keep it. Take all CUDA batches on one stream. If another stream uses a batch,
    make it wait for the stream that took the batch before reading it. Synchronize the other stream
    before taking the next batch or closing the loader.

    iter() starts epoch loader.epoch and advances it by one. With shuffle=True, each loop reshuffles the blocks.
    To resume at epoch e, call set_epoch(e) before iter(). Only one epoch can be active. A new iter() supersedes the
    previous iterator, whose next() then raises RuntimeError. One thread takes the batches. close() releases
    everything; the loader is also a context manager.
    """

    def __init__(self, tiles, *, batch_size, n_genes=None, genes=None, mode=None, shuffle=False,
                 drop_last=False, seed=None, covariates=None, device=None, threads=None, prefetch_factor=None,
                 output='tuple', backend='auto', reader='auto', **options):
        check_dataloader_options(options)
        self.output = canonical_choice(output, OUTPUTS, 'output')
        self.shuffle = shuffle
        self.drop_last, self.seed = drop_last, check_seed(seed)
        if seed is not None and not shuffle:
            warnings.warn("seed has no effect with shuffle=False: cells come in source order", stacklevel=2)
        self.prefetch_factor = positive_int(prefetch_factor, 'prefetch_factor', DEFAULT_PREFETCH)

        # Validate the batch size before loading counts or borrowing a dataset.
        self._owns_dataset = not isinstance(tiles, AnnTileDataset)
        if self._owns_dataset:
            tiles = open_tiles(tiles)
            self.batch_size = validate_batch_size(batch_size, tiles[0].X._matrix.cell_block,
                                                  sum(t.n_obs for t in tiles), drop_last)
            dataset = AnnTileDataset(tiles, n_genes=n_genes, genes=genes, mode="gpu" if mode is None else mode,
                                     covariates=covariates, device='cuda' if device is None else device,
                                     threads=threads, backend=backend, reader=reader, _ordered_only=not shuffle)
        else:
            self.batch_size = validate_batch_size(batch_size, tiles.cell_block, len(tiles), drop_last)
            if (any(x is not None for x in (n_genes, genes, mode, device, covariates, threads))
                    or backend != 'auto' or reader != 'auto'):
                raise ValueError("set gene selection, covariates, mode, device, threads, backend, and reader "
                                 "on AnnTileDataset")
            dataset = tiles

        self._dataset = dataset
        self.mode, self.device, self.threads = dataset.mode, dataset.device, dataset.threads
        self.n_genes, self.cell_block = dataset.n_genes, dataset.cell_block
        self._n_cells, self._n_blocks = len(dataset), dataset._n_blocks
        self.blocks_per_batch = self.batch_size // self.cell_block
        self._batches = None
        self._epoch, self._generation, self._closed = 0, 0, False
        self._mapping = False
        try:
            if prefetch_factor is not None and self.backend == 'python':
                warnings.warn("prefetch_factor has no effect with backend='python': each batch is made when taken",
                              stacklevel=2)
            dropped = self._n_cells % self.batch_size if drop_last else 0
            if not shuffle and dropped:
                warnings.warn(f"{dropped} of {self._n_cells} cells are dropped every epoch "
                              "(incomplete batch). Use drop_last=False to read every cell", stacklevel=2)
            # Producers read only whole physical blocks. A small store may have fewer than
            # one batch of them, or none at all. Cached tail rows make up the difference.
            self._read_size = min(self.batch_size, self._n_blocks * self.cell_block)
            self._restore_order = not shuffle and bool(dataset._logical_reads)
            self._blocks = BlockReader(dataset, self._read_size, self.output, self.prefetch_factor,
                                       lazy=self._restore_order)
        except BaseException:
            if self._owns_dataset:
                dataset.close()
            raise

    @property
    def reader(self):
        """The reader for whole blocks. Partial blocks always use the Python reader."""
        return self._dataset.reader

    @property
    def backend(self):
        """The configured block backend. Indexed reads that restore source order bypass it."""
        return self._dataset.backend

    @property
    def epoch(self):
        """The epoch the next iter() uses."""
        return self._epoch

    def set_epoch(self, epoch):
        """Make the next iter() use this epoch's order; an active iterator is left alone."""
        if isinstance(epoch, bool) or not isinstance(epoch, (int, np.integer)) or epoch < 0:
            raise ValueError(f"epoch must be a non-negative int, got {epoch!r}")
        self._epoch = int(epoch)

    def __len__(self):
        full, extra = divmod(self._n_cells, self.batch_size)
        return full + int(bool(extra) and not self.drop_last)

    def _begin_iteration(self):
        if self._closed:
            raise RuntimeError("the loader is closed")
        if self._mapping:
            raise RuntimeError("cannot reuse a loader while mapping predictions")
        self._stop_epoch()
        self._generation += 1

    def __iter__(self):
        self._begin_iteration()
        # Choose the traversal once per epoch. If storage order differs from source order,
        # ordered iteration needs indexed reads. Otherwise the producer can serve complete
        # batches directly whenever no tail rows or short final batch need assembly.
        if self._restore_order:
            warnings.warn("Using indexed reads to preserve source order", stacklevel=2)
            self._batches = self._ordered_batches(self._dataset._logical_pieces(self.batch_size))
        elif self._dataset._tails is None and (self.drop_last or self._n_cells % self.batch_size == 0):
            self._batches = self._blocks.start(self._epoch_blocks(self._epoch))
        elif self.shuffle:
            self._batches = self._shuffled_batches(self._epoch)
        else:
            self._batches = self._ordered_batches(self._ordered_pieces())
        self._epoch += 1
        return _Epoch(self, self._generation)

    def _indexed_batches(self):
        """Read full physical batches with their global source positions."""
        if self.shuffle or self.drop_last:
            raise ValueError("map_batches requires shuffle=False and drop_last=False")
        self._begin_iteration()
        dataset = self._dataset
        try:
            dataset._prepare_blocks()
        except BaseException:
            self.close()
            raise
        self._mapping = True
        try:
            batches = self._ordered_batches(self._ordered_pieces())
            for rows, batch in zip(dataset._source_indices(self.batch_size), batches, strict=True):
                yield rows, self._blocks.batch(batch)
        finally:
            self._mapping = False
            self._blocks.stop()

    @torch.no_grad()
    def map_batches(self, predict, *, out=None):
        """Return independent per-cell predictions in source order without retaining batches.

        Use shuffle=False and drop_last=False. The callback receives counts and
        covariates as two arguments for tuple output or one joined tensor or
        dictionary otherwise. Return a NumPy array or torch tensor with one row
        per cell and consistent dimensions, dtype, and device across batches.
        Supply a matching writable out array or tensor to fill it in place.
        A failed prediction can leave earlier rows of out populated.
        """
        with closing(self._indexed_batches()) as batches:
            for rows, batch in batches:
                values = predict(*batch) if self.output == 'tuple' else predict(batch)
                if not isinstance(values, (np.ndarray, torch.Tensor)):
                    raise TypeError("predict must return a NumPy array or torch tensor")
                if not values.ndim or len(values) != len(rows):
                    raise ValueError("prediction shape must have one row per cell")
                shape = (self._n_cells, *values.shape[1:])
                if out is None:
                    out = values.new_empty(shape) if torch.is_tensor(values) else np.empty(shape, dtype=values.dtype)
                if torch.is_tensor(out) != torch.is_tensor(values):
                    raise TypeError("prediction type changed between batches")
                if out.shape != shape or out.dtype != values.dtype:
                    raise ValueError("prediction shape or dtype changed between batches")
                if torch.is_tensor(out):
                    if out.device != values.device:
                        raise ValueError("prediction device changed between batches")
                    rows = torch.as_tensor(rows, device=out.device)
                out[rows] = values
        if out is None:
            raise ValueError("cannot infer the output shape for an empty dataset")
        return out

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        """Stop this epoch, free the ring, and release the dataset."""
        if self._closed:
            return
        if self._mapping:
            raise RuntimeError("cannot close a loader while mapping predictions")
        self._closed = True
        try:
            self._stop_epoch()
        finally:
            try:
                self._blocks.close()
            finally:
                if self._owns_dataset:
                    self._dataset.close()

    def _shuffled_batches(self, epoch):
        """Shuffle whole blocks and rotate which cells form the final remainder."""
        c, k = self.cell_block, self.blocks_per_batch
        # Pool all stores' tails before counting blocks. With 8 cells per block, tails
        # of 6 and 5 rows add one complete cached block and a 3-row remainder.
        # The permutation includes that cached block alongside the physical blocks.
        full, residual = divmod(self._n_cells, c)
        rng = np.random.default_rng([self.seed, epoch])
        order = rng.permutation(full)
        if not full:
            yield self._dataset._tails.clone()
            return
        # A uniform start within a full block gives each row residual / n_cells probability
        # of moving to the end. Drawing a tail row leaves the remainder in place.
        swap_group = -1
        if residual:
            swap, shift = divmod(int(rng.integers(self._n_cells)), c)
            if swap < full:
                swap_group = np.flatnonzero(order == swap)[0] // k
            else:
                displaced = self._dataset._tails[-residual:].clone()

        # groups describes what to yield. requests contains only reads the producer can
        # perform. Consume one producer result per group with physical blocks, even if
        # some of its rows will be replaced by cached rows.
        groups, requests, partial = self._plan_block_reads(order)
        if requests.size:
            producer = self._blocks.start(requests)
        for i, ids in enumerate(groups):
            if i not in partial:
                batch = self._blocks.joined(next(producer))
            else:
                ids, positions = partial[i]
                parts = []
                if len(positions):
                    batch = self._blocks.joined(next(producer))
                    parts.extend(batch[j * c:(j + 1) * c] for j in positions)
                for block in ids[len(positions):]:
                    offset = (block - self._n_blocks) * c
                    parts.append(self._dataset._tails[offset:offset + c])
                batch = torch.cat(parts)

            # Rotate the chosen block so the displaced rows form one contiguous slice.
            # Clone the batch before inserting tail rows so the producer slot stays intact.
            # The displaced rows share the rolled tensor, which survives slot reuse.
            if i == swap_group:
                offset = np.searchsorted(ids, swap) * c
                batch = batch.clone()
                rotated = batch[offset:offset + c].roll(-shift, dims=0)
                displaced = rotated[:residual]
                batch[offset:offset + residual] = self._dataset._tails[-residual:]
                batch[offset + residual:offset + c] = rotated[residual:]
            if residual and not self.drop_last and len(ids) < k:
                batch = torch.cat([batch, displaced])
            yield batch
        # If the last group was already a full batch, the displaced rows need their
        # own batch. Otherwise they were appended to the short group inside the loop.
        if residual and not self.drop_last and full % k == 0:
            yield displaced

    def _plan_block_reads(self, order):
        """Group shuffled IDs by batch and prepare fixed-width reads for physical blocks.

        Cached blocks follow the physical IDs. Only batches with cached blocks or
        padding need a record of which positions to keep from the producer.
        """
        full = len(order)
        k = self.blocks_per_batch
        rows = min(len(self), (full + k - 1) // k)
        # The sentinel sorts after all valid IDs in the final short group.
        groups = np.full((rows, min(full, k)), full, dtype=np.int64)
        groups.ravel()[:full] = order[:groups.size]
        # Sorting preserves batch membership and puts physical IDs first, then cached
        # IDs, then padding. That makes the last ID enough to detect exceptional groups.
        groups.sort(axis=1)
        affected = np.flatnonzero(groups[:, -1] >= self._n_blocks)
        if not len(affected):
            return groups, groups, {}

        width = self._read_size // self.cell_block
        requests = groups[:, :width].copy()
        partial = {}
        for i in affected:
            ids = groups[i, groups[i] < full]
            physical = ids[ids < self._n_blocks]
            if len(physical):
                # Pad with distinct IDs so the producer can read a full row.
                filler = np.setdiff1d(np.arange(width), physical, assume_unique=True)
                requests[i] = np.sort(np.r_[physical, filler[:width - len(physical)]])
            # Keep the real block IDs and their positions in the sorted read. For a read
            # of [0, 1, 5] with filler 0, positions [1, 2] recover physical blocks 1 and 5.
            partial[i] = ids, np.searchsorted(requests[i], physical)

        # Batches made entirely from cached rows consume no producer output.
        if np.any(groups[:, 0] >= self._n_blocks):
            requests = requests[groups[:, 0] < self._n_blocks]
        return groups, requests, partial

    def _ordered_pieces(self):
        """Interleave contiguous producer slices and cached tails at stored cell boundaries."""
        width = self._read_size // self.cell_block
        if width:
            starts = np.arange(0, self._n_blocks, width)
            # Shift the final read back to keep its width fixed. For five blocks read
            # two at a time, request [0, 1], [2, 3], [3, 4] and keep only 4 from the last.
            starts[-1] = self._n_blocks - width
            producer = self._blocks.start(starts[:, None] + np.arange(width))
        # Boundaries count only cells from complete blocks. Track cached rows separately
        # so inserting one store's tail never shifts the next physical read.
        position = tail = 0
        end = self._n_blocks * self.cell_block
        for boundary, size in self._dataset._boundaries + [(end, 0)]:
            while position < boundary:
                offset = position % self._read_size
                if not offset:
                    batch = self._blocks.joined(next(producer))
                    # Padding for the final read precedes the requested blocks.
                    batch = batch[-min(self._read_size, end - position):]
                piece = batch[offset:offset + boundary - position]
                yield piece
                position += len(piece)
            if size:
                yield self._dataset._tails[tail:tail + size]
                tail += size

    def _ordered_batches(self, pieces):
        """Copy split pieces before advancing a producer that can reuse its buffer."""
        used = 0
        for piece in pieces:
            # Forward a complete piece directly. When a batch spans stores or includes a
            # tail, copy each fragment into the output before asking for the next piece.
            if not used and len(piece) == self.batch_size:
                yield piece
                continue
            while len(piece):
                if not used:
                    out = piece.new_empty((min(self.batch_size, self._n_cells), piece.shape[1]))
                take = min(len(piece), self.batch_size - used)
                out[used:used + take].copy_(piece[:take])
                used += take
                piece = piece[take:]
                if used == self.batch_size:
                    yield out
                    used = 0
        if used and not self.drop_last:
            yield out[:used]

    def _epoch_blocks(self, epoch):
        """Return the block ids of an epoch's batches, int64 (batches, blocks per batch), each row increasing."""
        n_used = len(self) * self.blocks_per_batch
        if self.shuffle:
            order = np.random.default_rng([self.seed, epoch]).permutation(self._n_blocks)[:n_used]
        else:
            order = np.arange(n_used)
        # Sorted within a batch: the readers take a batch's blocks in increasing order, and a batch's rows are
        # shuffled by the permutation's choice of blocks, not by their order
        return np.sort(order.reshape(len(self), self.blocks_per_batch), axis=1)

    def _stop_epoch(self):
        """Close the active epoch's producer, if any; its batches not taken are dropped."""
        if self._batches is not None and self._batches is not self._blocks.producer:
            self._batches.close()
        self._batches = None
        self._blocks.stop()

    def _memory_bytes(self):
        return self._dataset._memory_bytes()

    def _stats(self):
        """Return the active epoch's producer counters, or None."""
        return None if self._blocks.producer is None else self._blocks.producer.stats()

class _Epoch:
    """An epoch's iterator: the loader's batches until it ends, is closed, or a newer iter() supersedes it."""

    def __init__(self, loader, generation):
        self.loader, self.generation = loader, generation

    def __iter__(self):
        return self

    def __next__(self):
        loader = self.loader
        if loader._generation != self.generation:
            raise RuntimeError("a newer iteration of this loader started; one epoch is active at a time")
        if loader._closed:
            raise RuntimeError("the loader is closed")
        return loader._blocks.batch(next(loader._batches))

def check_dataloader_options(options):
    """Raise TypeError for keywords the loader does not take, naming the replacement of DataLoader's options."""
    for name in options:
        if name in DATALOADER_OPTIONS:
            raise TypeError(f"AnnTileLoader does not take DataLoader's {name}: {DATALOADER_OPTIONS[name]}")
        raise TypeError(f"AnnTileLoader() got an unexpected keyword argument {name!r}")

def check_seed(seed):
    """Return the seed (0 for None), raising ValueError unless it is a non-negative int."""
    if seed is None:
        return 0
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed!r}")
    return int(seed)

def validate_batch_size(batch_size, cell_block, n_cells, drop_last):
    """Require whole blocks and at least one batch when dropping the remainder."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)) or batch_size < cell_block \
            or batch_size % cell_block:
        raise ValueError(f"batch_size must be a positive multiple of the cells per block ({cell_block}), got "
                         f"{batch_size!r}")
    if drop_last and batch_size > n_cells:
        raise ValueError(f"a batch of {batch_size} needs more cells than available. Use drop_last=False")
    return int(batch_size)
