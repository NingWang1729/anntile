"""
AnnTile: an opened store, with obs and var in memory and X read lazily.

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

import copy
import os

import anndata as ad
import numpy as np
import zarr
import zarr.errors

from anntile import spec
from anntile.matrix import TiledMatrix, checked_positions
from anntile.order import rows_of, select_obsp, selector_array
from anntile.shards import check_zstandard

# Elements read into memory at open, besides obs and var; each is missing from stores of AnnDatas without it
OPTIONAL_ELEMENTS = ('uns', 'obsm', 'obsp', 'varm')

# Cap each intermediate rectangle at 256 × 256 entries (128 KiB of uint16 values before sparse indexing).
PAIRS_PER_READ = 256

def open(path, *, mode='cpu'):  # Shadows the builtin inside this module only, as zarr.open does
    """
    Open a store with compressed counts in RAM ('cpu'), on the current CUDA
    device ('gpu'), or on disk ('backed'). Annotations and indexes use host RAM.

    :raises ValueError: naming the fix, if path is not an AnnTile store this version of anntile reads.
    :raises ImportError: naming the fix, if the installed zstandard lacks the batch API the reader decompresses with.
    """
    if mode not in ('cpu', 'gpu', 'backed'):
        raise ValueError("mode must be 'cpu', 'gpu', or 'backed'")
    check_zstandard()  # Before reading anything
    path = os.fspath(path)
    if not os.path.isdir(path):
        raise ValueError(f"{path} is not a directory: an AnnTile store is the directory anntile.write wrote")
    try:
        root = zarr.open_group(path, mode='r')
    except zarr.errors.GroupNotFoundError:
        raise ValueError(f"{path} is not an AnnTile store (it holds no zarr group); write one with "
                         "anntile.write(adata, path)") from None
    # Direct chunk reads rely on the store layout. Check it before opening shard files
    # or allocating resident buffers, regardless of the requested memory mode.
    spec.validate_format(root)
    tiles = AnnTile(path, root)
    return tiles if mode == 'backed' else tiles.to_memory(mode=mode)

def _positions(names, key):
    """Resolve one AnnData axis to positions, keeping scalar selections two-dimensional."""
    if isinstance(key, slice):
        if key == slice(None):
            return None  # Keep an untouched axis implicit, even for millions of cells.
        if isinstance(key.start, str) or isinstance(key.stop, str):
            if isinstance(names, range):
                raise IndexError("use tiles[cells, genes] to select by name")
            key = names.slice_indexer(key.start, key.stop, key.step)
        return np.arange(*key.indices(len(names)), dtype=np.int64)
    values = np.atleast_1d(selector_array(key, "index", IndexError))
    if values.ndim != 1 or (values.dtype.kind == 'b' and np.ndim(key) == 0):
        raise IndexError("select rows or columns with a one-dimensional index")
    if values.dtype.kind == 'b':
        if len(values) != len(names):
            raise IndexError(f"mask has length {len(values)}, expected {len(names)}")
        return np.flatnonzero(values)
    if not values.size:
        return np.empty(0, dtype=np.int64)
    if values.dtype.kind in 'iu':
        if (values >= len(names)).any() or (values.dtype.kind == 'i' and (values < -len(names)).any()):
            raise IndexError("position outside the selected axis")
        # After the bounds check, modulo converts negative positions to their positive
        # equivalents without silently wrapping an out-of-range request.
        return values.astype(np.int64) % len(names)
    if isinstance(names, range):
        raise IndexError("X indices must be integers, slices, or boolean masks")
    positions = names.get_indexer(values)
    if (positions < 0).any():
        raise KeyError(values[positions < 0][0])
    return positions

def _logical_axis(frame, aligned, size):
    """Restore annotation order and return both directions of the storage permutation."""
    if len(frame) != size or spec.POSITION_COLUMN not in frame:
        raise ValueError("missing or incomplete AnnTile position column")
    # The writer permutes annotations and counts together. Each stored row carries
    # its original position. For source rows A, B, C stored as C, A, B, positions
    # is [2, 0, 1]. Remove this bookkeeping column from the public annotations.
    positions = frame.pop(spec.POSITION_COLUMN).to_numpy()
    if positions.dtype.kind not in 'iu' or np.any(positions < 0) or np.any(positions >= size):
        raise ValueError("invalid AnnTile positions")
    dtype = np.int32 if size <= np.iinfo(np.int32).max else np.int64
    indices = np.arange(size, dtype=dtype)
    # An identity mapping needs no lookup arrays. Keep both directions implicit
    # so a store already in source order pays no lasting per-row index cost.
    if np.array_equal(positions, indices):
        return frame, aligned, None, None
    # Invert the permutation by placing each stored row number at its source position.
    # In the example, stored is [1, 2, 0], so looking up A reads physical row 1.
    # With one slot per row, a repeated source position leaves another slot at -1.
    stored = np.full(size, -1, dtype=dtype)
    stored[positions] = indices
    if np.any(stored < 0):
        raise ValueError("duplicate AnnTile positions")
    positions = positions.astype(dtype, copy=False)
    # Views share these maps. Reorder annotations and aligned arrays such as obsm
    # once, and leave the compressed counts in place until a read requests them.
    positions.flags.writeable = stored.flags.writeable = False
    values = {key: rows_of(value, stored) for key, value in aligned.items()}
    return frame.iloc[stored].copy(), values, stored, positions

class _SelectedMatrix:
    """Map public row and column positions to the compressed matrix without reading counts."""

    def __init__(self, matrix, cells, genes):
        self._matrix = matrix
        self._cells, self._genes = cells, genes
        self.shape = (matrix.shape[0] if cells is None else len(cells),
                      matrix.shape[1] if genes is None else len(genes))
        self.dtype = matrix.dtype

    def preferred_read_order(self, rows):
        """Return a permutation of request positions that groups reads of the same cell block."""
        rows = checked_positions(rows, self.shape[0], 'rows')
        cells = rows if self._cells is None else self._cells[rows]
        # Return positions within the request so callers can place results back in order.
        # A stable sort keeps repeated requests in their original order within each block.
        return np.argsort(cells // self._matrix.cell_block, kind='stable')

    def _stored_positions(self, cells, genes):
        # Compose positions in this view with its direct map to storage. For a view of
        # stored cells [8, 2, 5], selecting [1, 0, 1] reads [2, 8, 2]. None selects the
        # entire current axis. Apply the same rule independently to the gene axis.
        if self._cells is not None:
            cells = self._cells if cells is None else self._cells[cells]
        if self._genes is not None:
            genes = self._genes if genes is None else self._genes[genes]
        return cells, genes

    def __getitem__(self, key):
        """Decode positional selections with SciPy matrix indexing semantics."""
        if not isinstance(key, tuple):
            key = (key, slice(None))
        if len(key) != 2:
            raise IndexError("use X[rows, columns]")
        rows, cols = (slice(None) if k is Ellipsis else k for k in key)
        # np.ix_ requests a rectangular selection. Two 1-D arrays request pairs.
        outer = np.ndim(rows) == 2 and np.shape(rows)[1] == 1 and not isinstance(cols, slice)
        if outer:
            if np.ndim(cols) == 2 and np.shape(cols)[0] == 1:
                cols = cols[0]
            rows = rows[:, 0] if isinstance(rows, np.ndarray) else [row[0] for row in rows]
        cells = _positions(range(self.shape[0]), rows)
        genes = _positions(range(self.shape[1]), cols)
        if np.isscalar(rows) and np.isscalar(cols):
            return self.read(cells, genes)[0, 0]
        if not outer and np.ndim(rows) == np.ndim(cols) == 1:
            return self._read_pairs(cells, genes)
        return self.read(cells, genes)

    def _read_pairs(self, cells, genes):
        """Bound the intermediate rectangle when reading pairs of positions."""
        try:
            cells, genes = np.broadcast_arrays(cells, genes)
        except ValueError:
            raise IndexError("row and column indices cannot be broadcast together") from None
        values = np.empty(len(cells), dtype=self.dtype)
        for start in range(0, len(cells), PAIRS_PER_READ):
            part = slice(start, start + PAIRS_PER_READ)
            # Read each distinct row and column once per rectangle. The inverse indices
            # pick the requested pairs from it, restoring duplicates and request order.
            rows, i = np.unique(cells[part], return_inverse=True)
            cols, j = np.unique(genes[part], return_inverse=True)
            values[part] = np.asarray(self.read(rows, cols)[i, j]).ravel()
        return values[None, :]

    def tocsr(self):
        """Decode this selection into an independent SciPy CSR matrix in host memory."""
        return self.read()

    def toarray(self):
        """Return an independent dense NumPy array in host memory."""
        return self.read().toarray()

    def read(self, cells=None, genes=None):
        """Read logical positions in requested order, including repeats."""
        if cells is not None:
            cells = checked_positions(cells, self.shape[0], 'cells')
        if genes is not None:
            genes = checked_positions(genes, self.shape[1], 'genes')
        return self._matrix.read(*self._stored_positions(cells, genes))

class AnnTile:
    """An AnnData-ordered view of annotations and lazily read counts. Open with anntile.open()."""

    def __init__(self, path, root):
        attrs = root.attrs[spec.ATTRS_KEY]
        self.path = path
        matrix = TiledMatrix(root)
        elements = {name: ad.io.read_elem(root[name]) if name in root else {} for name in OPTIONAL_ELEMENTS}
        self.uns = elements['uns']
        # X uses the source-to-storage maps for random access. Keep the opposite cell
        # map too, so results computed in physical order can return to source rows.
        self.obs, self.obsm, cells, self._source_rows = _logical_axis(
            ad.io.read_elem(root['obs']), elements['obsm'], matrix.shape[0])
        self.obsp = select_obsp(elements['obsp'], cells)
        self.var, self.varm, genes, _ = _logical_axis(
            ad.io.read_elem(root['var']), elements['varm'], matrix.shape[1])
        self.X = _SelectedMatrix(matrix, cells, genes)
        self.X.nnz = matrix.nnz
        self.covariates = list(attrs['covariates'])
        self._randomized = attrs['cell_order']['kind'] == 'shuffle'
        self._cell_view = False
        self.is_view = False

        self.mode = 'backed'

    @property
    def isbacked(self):
        return self.mode == 'backed'

    def to_memory(self, *, mode='cpu'):
        """Return a compressed AnnTile in CPU or GPU memory, keeping the original unchanged.

        Slice first to load only chunks touched by the view. Annotations remain
        shared, as with slicing. Use to_anndata() to materialize an AnnData.
        """
        if mode not in ('cpu', 'gpu'):
            raise ValueError("mode must be 'cpu' or 'gpu'")
        if mode == 'gpu':
            try:
                import torch
            except ImportError:
                raise ImportError('GPU storage needs torch: install "anntile[torch]"') from None
            if not torch.cuda.is_available():
                raise RuntimeError("mode='gpu' needs a CUDA device and torch with CUDA support")
        result = copy.copy(self)
        if not self.is_view and mode == self.mode:
            return result
        # A full axis can have a permutation even when every chunk is needed. Only
        # restrict the load for a selection. Keep the view's coordinates when replacing
        # the backing matrix so reads still resolve to the original physical positions.
        cells = self.X._cells if self._cell_view else None
        genes = self.X._genes if self.is_view else None
        result.X = copy.copy(self.X)
        result.X._matrix = self.X._matrix.to_memory(mode, cells, genes)
        result.mode = mode
        return result

    @staticmethod
    def inference_loader_for_stores(stores, *, batch_size, genes, covariates, mode, device):
        """Return a joined loader for one or more full stores, or None for indexed reads.

        All stores must use the same cell block width and batch_size must be a multiple of it.

        Supply shared gene names when columns differ and one covariate matrix per store, or None.
        """
        if not stores:
            raise ValueError("provide at least one store")
        if not all(isinstance(store, AnnTile) for store in stores):
            return None
        width = stores[0].X._matrix.cell_block
        if batch_size % width or any(t._cell_view or t.X._matrix.cell_block != width for t in stores):
            return None
        import torch

        from anntile._backends import BackendUnavailable
        from anntile.loader import AnnTileLoader

        if mode == 'gpu' and torch.device(device).type != 'cuda':
            return None
        try:
            return AnnTileLoader(stores, batch_size=batch_size, genes=genes, covariates=covariates,
                                 mode=mode, device=device, output='joined')
        except BackendUnavailable:
            return None

    def block_size(self, *, shuffle):
        """Return cells per block when blocks support this sampling order, otherwise None."""
        if self._cell_view:
            return None
        # Shuffling whole blocks assumes cells were randomized at write time. For
        # ordered iteration, whole blocks work only when physical order is source order.
        eligible = self._randomized if shuffle else self._source_rows is None
        return self.X._matrix.cell_block if eligible else None

    def __len__(self):
        return self.n_obs

    def __getitem__(self, key):
        """Select cells and genes without reading counts. Nested selections share the original store."""
        if not isinstance(key, tuple):
            key = (key, slice(None))
        if len(key) != 2:
            raise IndexError("use tiles[cells] or tiles[cells, genes]")
        cells = _positions(self.obs_names, key[0])
        genes = _positions(self.var_names, key[1])
        view = copy.copy(self)
        view.is_view = True
        if cells is None and genes is None:
            return view
        # Map counts straight to the original matrix, even for a view of a view.
        # Annotations already follow this view's order, so slice them with local positions.
        view.X = _SelectedMatrix(self.X._matrix, *self.X._stored_positions(cells, genes))
        if cells is not None:
            view._cell_view = True
            view.obs = self.obs.iloc[cells].copy()
            view.obsm = {k: rows_of(v, cells) for k, v in self.obsm.items()}
            view.obsp = select_obsp(self.obsp, cells)
        if genes is not None:
            view.var = self.var.iloc[genes].copy()
            view.varm = {k: rows_of(v, genes) for k, v in self.varm.items()}
        return view

    @property
    def shape(self):
        return self.X.shape

    @property
    def n_obs(self):
        return self.X.shape[0]

    @property
    def n_vars(self):
        return self.X.shape[1]

    @property
    def obs_names(self):
        return self.obs.index

    @property
    def var_names(self):
        return self.var.index

    def __repr__(self):
        return f"AnnTile of {self.n_obs} cells x {self.n_vars} genes at {self.path!r}"

    def to_anndata(self):
        """Return an in-memory AnnData with the selected cells and genes in order, including repeats."""
        return ad.AnnData(X=self.X.read(), obs=self.obs.copy(), var=self.var.copy(), uns=copy.deepcopy(self.uns),
                          obsm=copy.deepcopy(self.obsm), obsp=copy.deepcopy(self.obsp),
                          varm=copy.deepcopy(self.varm))
