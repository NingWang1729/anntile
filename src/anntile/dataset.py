"""Manage compressed training storage, gene selection, and covariates.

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

import os
import threading
from contextlib import closing
import warnings

import numpy as np
import torch

from anntile import _backends
from anntile._blocks import BlockReader, OUTPUTS, warn_if_gpu_short
from anntile.store import AnnTile, _positions, open as open_store

DEFAULT_THREADS = 8  # cpu and backed modes: native reader threads

class AnnTileDataset:
    """Hold selected counts and covariates for successive AnnTileLoader instances.

    Storage options have the same meaning as on AnnTileLoader. len(dataset) counts
    cells across stores. Close each loader before creating another or closing the
    dataset. A context manager closes the dataset on exit.
    """

    def __init__(self, tiles, *, n_genes=None, genes=None, mode='gpu', covariates=None,
                 device='cuda', threads=None, backend='auto', reader='auto', _ordered_only=False):
        self.mode = canonical_choice(mode, _backends.MODES, 'mode')
        backend = canonical_choice(backend, _backends.BACKENDS, 'backend')
        reader = canonical_choice(reader, _backends.READERS, 'reader')
        self.device = _backends.check_device(device, self.mode)
        self.threads = positive_int(threads, 'threads', DEFAULT_THREADS)

        self._tiles = open_tiles(tiles)
        matrices, self.n_genes, self._columns = resolve_genes(self._tiles, n_genes, genes)
        self._backend, self._reader = _backends.select_backend(
            backend, self.mode, self.device, reader, panel=self._columns is not None)
        _backends.warn_if_threads_unused(threads, self.mode, self._backend)

        self.cell_block = matrices[0].cell_block
        self._n_blocks = sum(m.shape[0] // m.cell_block for m in matrices)  # Whole blocks of all stores
        self._n_cells = sum(m.shape[0] for m in matrices)
        self._lock = threading.Lock()
        self._closed = False
        self._source = self._stores = self._matrices = self._tails = None
        # A failed load (out of memory, say) releases what it already holds before raising
        try:
            cov = store_covariates(covariates, matrices)
            self._deferred = None
            self._logical_reads = []
            if any(t._source_rows is not None for t in self._tiles):
                for i, tile in enumerate(self._tiles):
                    columns = np.arange(self.n_genes) if self._columns is None else self._columns[i]
                    # Both read orders use the same snapshot, independent of later caller edits.
                    if cov is not None:
                        order = tile._source_rows
                        cov[i] = cov[i].copy(order='C') if order is None else cov[i][order]
                    self._logical_reads.append((tile, columns, None if cov is None else cov[i]))
                if _ordered_only:
                    # Ordinary source-order reads need no block cache. Mapping builds it on first use.
                    self._deferred = matrices, cov, reader
                    self._covariates = None if cov is None else cov[0][:0]
                    return
            self._load_blocks(matrices, cov, reader)
        except BaseException:
            self.close()
            raise

    def _logical_pieces(self, batch_size):
        """Read one source-order slice at a time when physical blocks would reorder cells."""
        for tile, columns, cov in self._logical_reads:
            for start in range(0, len(tile), batch_size):
                stop = min(start + batch_size, len(tile))
                rows, _ = tile.X._stored_positions(np.arange(start, stop), None)
                counts = tile.X._matrix.read(rows, columns).toarray()
                values = counts if cov is None else np.column_stack((counts, cov[rows]))
                yield torch.as_tensor(values, device=self.device, dtype=torch.float32)

    def _load_blocks(self, matrices, cov, reader):
        matrices = self._split_stores(matrices, cov)
        if not matrices:
            return
        if self.mode == 'gpu':
            self._load_gpu(matrices, reader)
        elif self._backend == 'python':
            self._load_python(matrices)
        else:
            self._load_host(matrices)

    @property
    def reader(self):
        """The reader for whole blocks. Partial blocks always use the Python reader."""
        return self._reader

    @property
    def backend(self):
        """The configured block backend. Indexed reads that restore source order bypass it."""
        return self._backend

    def __len__(self):
        return self._n_cells

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _acquire(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("the dataset is already in use")
        if self._closed:
            self._lock.release()
            raise RuntimeError("the dataset is closed")

    def _release(self):
        self._lock.release()

    def close(self):
        """Free the stored data and native handles after the loader closes."""
        if self._closed:
            return
        self._acquire()
        try:
            self._closed = True
            if self._source is not None:
                self._source.close()
            for store in self._stores or ():
                store.close()
            self._source = self._stores = self._matrices = self._tiles = self._deferred = None
            self._covariates = self._tails = self._columns = self._logical_reads = None
        finally:
            self._lock.release()

    def _prepare_blocks(self):
        """Build the block cache only when source-order reads cannot serve the request."""
        if self._deferred is not None:
            self._load_blocks(*self._deferred)
            self._deferred = None

    def _source_indices(self, batch_size):
        """Map consecutive physical batches to positions across the input stores."""
        # map_batches reads cells in physical order. Each number yielded here is the
        # destination for the prediction at that position in the batch. Build only
        # one batch of destinations at a time, even when a store has millions of rows.
        stores = iter(self._tiles)
        tile = next(stores)
        # offset counts all rows in preceding stores. local counts physical rows
        # already consumed in the current store. Both persist across batch boundaries.
        offset = local = 0
        for start in range(0, len(self), batch_size):
            # A batch may cross several stores. Map just its rows to global source positions.
            rows = np.empty(min(batch_size, len(self) - start), dtype=np.int64)
            used = 0
            while used < len(rows):
                if local == len(tile):
                    offset += local
                    tile = next(stores)
                    local = 0
                    continue
                # Fill as much of this batch as the current store can supply. For stores
                # of sizes 3 and 5, a batch of 4 ends with the second store's first
                # physical row. If that row maps to local source row 2, write it at 3 + 2.
                take = min(len(tile) - local, len(rows) - used)
                # dest is a view into rows. Fill it with store-local source positions
                # (identity for unshuffled storage), then shift into the combined output.
                dest = rows[used:used + take]
                if tile._source_rows is None:
                    dest[:] = np.arange(local, local + take)
                else:
                    dest[:] = tile._source_rows[local:local + take]
                dest += offset
                local += take
                used += take
            yield rows

    def iter_blocks(self, block_ids, *, blocks_per_read, output='tuple'):
        """Yield owned blocks in the requested order. The default gives (counts, covariates).
        Use output='joined' to keep covariates as the last columns.
        Blocks from one read can share an allocation. Holding one keeps that read alive.

        Pass distinct zero-based block IDs for one store. The last block may be
        short. Exhaust the iterator or close it before reusing the dataset.
        """
        if self._closed:
            raise RuntimeError("the dataset is closed")
        if len(self._tiles) != 1:
            raise ValueError("block IDs require a single store")
        ids = np.asarray(block_ids)
        if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
            raise ValueError("block_ids must be a one-dimensional sequence of integers")
        limit = self._n_blocks + int(self._tails is not None)
        if np.any(ids < 0) or np.any(ids >= limit) or len(np.unique(ids)) != len(ids):
            raise ValueError("block_ids must be distinct and within the store")
        width = positive_int(blocks_per_read, 'blocks_per_read', 1)
        if not len(ids):
            return
        # Keep the validated order stable while the caller consumes blocks.
        ids = ids.astype(np.int64)
        full = ids[ids < self._n_blocks]
        width = min(width, len(full))
        output = canonical_choice(output, OUTPUTS, "output")
        with closing(BlockReader(self, width * self.cell_block, output)) as reader:
            if len(full):
                # Producers need sorted, equal-width rows. Fill a short last
                # request from the start of the schedule and ignore those extras.
                rows = (len(full) + width - 1) // width
                requests = np.resize(full, (rows, width))
                requests.sort(axis=1)
                producer = reader.start(requests)
            position = 0
            for block in ids:
                if block == self._n_blocks:
                    yield reader.batch(self._tails.clone())
                    continue
                row, offset = divmod(position, width)
                if offset == 0:
                    # Copy the producer buffer once. Its disjoint block views survive reuse.
                    batch = reader.joined(next(producer)).clone()
                start = np.searchsorted(requests[row], block) * self.cell_block
                yield reader.batch(batch[start:start + self.cell_block])
                position += 1

    def _split_stores(self, matrices, cov):
        """Separate full physical blocks from cached tails."""
        self._covariates = None
        self._boundaries = []
        keep, tails, rows = [], [], []
        total = 0
        for i, matrix in enumerate(matrices):
            n = matrix.shape[0]
            end = n - n % self.cell_block
            total += end
            if end:
                keep.append(i)
                if cov is not None:
                    rows.append(cov[i][:end])
            if end < n:
                genes = np.arange(self.n_genes) if self._columns is None else self._columns[i]
                counts = matrix.read(np.arange(end, n), genes).toarray()
                tails.append(counts if cov is None else np.column_stack([counts, cov[i][end:]]))
                self._boundaries.append((total, n - end))
        if tails:
            self._tails = torch.as_tensor(np.vstack(tails).astype(np.float32), device=self.device)
        if len(rows) == 1 and self._logical_reads:
            self._covariates = rows[0]
        elif rows:
            self._covariates = np.ascontiguousarray(np.concatenate(rows))
        elif cov is not None:
            self._covariates = cov[0][:0].copy()
        if self._columns is not None:
            self._columns = [self._columns[i] for i in keep]
        return [matrices[i] for i in keep]

    def _load_gpu(self, matrices, reader):
        """Load the selected counts and covariates on the GPU."""
        if any(t.mode == 'gpu' for t in self._tiles):
            warnings.warn("GPU training creates a separate representation alongside GPU-resident AnnTile counts. "
                          "Open with mode='backed' for training or mode='cpu' for analysis.", stacklevel=4)
        if self._covariates is not None:
            self._covariates = torch.from_numpy(self._covariates).to(self.device)

        if self._backend == 'python':
            from anntile._python_gpu import PythonGpuSource

            self._source = PythonGpuSource(matrices, self.n_genes, self.device, covariates=self._covariates)
        elif self._backend == 'triton':
            from anntile._triton_source import TritonGpuSource

            self._source = TritonGpuSource(matrices, self.n_genes, self.device, covariates=self._covariates,
                                           columns=self._columns, reader=reader)
        else:
            from anntile._gpu_producer import NativeGpuSource

            self._source = NativeGpuSource(matrices, self.n_genes, self.device, covariates=self._covariates,
                                           columns=self._columns)

        warn_if_gpu_short(self._source.estimate_bytes(), self.device)
        self._source.load()
        if self._backend == 'triton':
            self._reader = self._source.tiles.reader

    def _load_host(self, matrices):
        """Open the stores natively (holding their chunks in mode='cpu')."""
        from anntile import _native
        from anntile._store_index import NativeStore, check_open_files, count_shard_files

        if self.mode == 'backed':
            # Backed producers keep every store's shard files open at once: stricter than each NativeStore's check
            check_open_files(sum(count_shard_files(m) for m in matrices))
        self._stores = []
        for i, m in enumerate(matrices):
            cols = None if self._columns is None else self._columns[i]
            borrow = (self.mode == m.mode == 'cpu' and hasattr(_native.cpu_library(), 'anntile_store_open_resident'))
            store = NativeStore.for_training(m, self.n_genes, cols, threads=self.threads, borrow=borrow)
            self._stores.append(store)
            if self.mode == 'cpu' and not store.borrowed:
                warn_if_ram_short(store.plan_hold(cpu_panel=cols is not None))
                store.hold(threads=self.threads)

    def _load_python(self, matrices):
        self._matrices = matrices
        if self.mode == 'cpu':
            # Cache only selected counts, in output order. Partial blocks are already cached.
            self._matrices = [m.read(cells=np.arange(m.shape[0] // self.cell_block * self.cell_block), genes=cols)
                              for m, cols in zip(matrices, self._columns)]

    def _memory_bytes(self):
        """
        Return the dataset's held bytes by kind, with the data's location: where ('gpu', 'ram', or 'files'), data (GPU
        tiles in gpu mode, held chunks in cpu mode, 0 when backed), index (the shard indexes), and covariates.
        The tail field counts cached partial rows on the output device, including their covariates.
        Temporary batch buffers are excluded.
        """
        covariates = 0 if self._covariates is None else self._covariates.nbytes
        tail = 0 if self._tails is None else self._tails.nbytes
        if self._deferred is not None or not self._n_blocks:
            where = 'gpu' if self.device.type == 'cuda' else 'ram'
            return dict(where=where, data=0, index=0, covariates=0, tail=tail)
        if self.mode == 'gpu':
            return dict(where='gpu', data=self._source.device_bytes(), index=0, covariates=covariates, tail=tail)
        if self._backend == 'python':
            if self.mode == 'cpu':
                data = sum(m.data.nbytes + m.indices.nbytes + m.indptr.nbytes for m in self._matrices)
                return dict(where='ram', data=data, index=0, covariates=covariates, tail=tail)
            return dict(where='files', data=0, index=0, covariates=covariates, tail=tail)
        sizes = [s.sizes() for s in self._stores]
        where = 'ram' if self.mode == 'cpu' else 'files'
        return dict(where=where, data=sum(s['held'] for s in sizes), index=sum(s['index'] for s in sizes),
                    covariates=covariates, tail=tail)


def canonical_choice(value, valid, name):
    """Return value lowercased if it names one of valid, else raise ValueError listing them."""
    if isinstance(value, str) and value.lower() in valid:
        return value.lower()
    raise ValueError(f"{name} must be one of {', '.join(valid)}, got {value!r}")

def open_tiles(tiles):
    """Return the AnnTiles of tiles: an AnnTile or store path, or a list of them."""
    tiles = list(tiles) if isinstance(tiles, (list, tuple)) else [tiles]
    if not tiles:
        raise ValueError("tiles must name at least one store")
    return [t if isinstance(t, AnnTile) else open_store(os.fspath(t), mode='backed') for t in tiles]

def resolve_genes(tiles, n_genes, genes):
    """Return the physical matrices, output width, and per-store positions (None for a shared prefix)."""
    if n_genes is not None:
        if genes is not None:
            raise ValueError("pass either n_genes or genes")
        if isinstance(n_genes, bool) or not isinstance(n_genes, (int, np.integer)):
            raise ValueError(f"n_genes must be an int, got {n_genes!r}")
    matrices, columns = [], []
    for t in tiles:
        if t._cell_view:
            raise ValueError("AnnTileLoader does not support cell-subset views. Use view.X.read() for cell subsets.")
        matrix = t.X._matrix
        if matrices and matrix.cell_block != matrices[0].cell_block:
            raise ValueError("the stores must have the same cells per block")
        if n_genes is not None and not 1 <= n_genes <= t.n_vars:
            raise ValueError(f"n_genes must be 1 to {t.path}'s {t.n_vars} genes, got {n_genes}")
        local = _positions(t.var_names, genes) if genes is not None else None
        if local is None:
            local = np.arange(t.n_vars if n_genes is None else n_genes)
        names = t.var_names[local]
        physical = t.X._stored_positions(None, local)[1]
        if not len(names) or ((genes is not None or t.is_view) and len(np.unique(physical)) != len(names)):
            raise ValueError("select genes at distinct positions for training (at least one)")
        if not matrices:
            expected = names
        elif not names.equals(expected):
            raise ValueError(f"the stores must store the same first {len(expected)} genes, in the same order"
                             if n_genes is not None else "select the same genes in the same order in every store")
        matrices.append(matrix)
        columns.append(physical)
    prefix = np.arange(len(expected))
    return matrices, len(expected), None if all(np.array_equal(c, prefix) for c in columns) else columns

def positive_int(value, name, default):
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return int(value)

def store_covariates(covariates, matrices):
    """Validate and normalize one covariate matrix per store."""
    if covariates is None:
        return None
    # One store's covariates may come as its matrix (an array, tensor, or list of rows) rather than a list of one
    if len(matrices) == 1 and (getattr(covariates, 'ndim', None) == 2
                               or (len(covariates) and np.ndim(covariates[0]) == 1)):
        covariates = [covariates]
    if len(covariates) != len(matrices):
        raise ValueError(f"covariates must be one matrix per store ({len(matrices)}), got {len(covariates)}")
    rows = []
    for m, cov in zip(matrices, covariates):
        cov = cov.detach().cpu().numpy() if isinstance(cov, torch.Tensor) else np.asarray(cov)
        if cov.ndim != 2 or len(cov) != m.shape[0] or cov.shape[1] < 1:
            raise ValueError(f"covariates must be a matrix of at least one column with a row per source cell "
                             f"({m.shape[0]}), got shape {cov.shape}")
        rows.append(np.asarray(cov, dtype=np.float32))
    if len({r.shape[1] for r in rows}) > 1:
        raise ValueError("the stores' covariates must have the same columns")
    return rows

def warn_if_ram_short(n_bytes):
    """Warn if mode='cpu''s held chunks look bigger than the available RAM, naming mode='backed'."""
    available = available_ram_bytes()
    if available is not None and n_bytes > available:
        warnings.warn(f"the held chunks ({n_bytes / 1e9:.1f} GB) look bigger than the available RAM "
                      f"({available / 1e9:.1f} GB): mode='backed' reads them from the store's files instead",
                      stacklevel=4)

def available_ram_bytes():
    """Return the available RAM in bytes, or None when Linux memory statistics are unavailable."""
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None
