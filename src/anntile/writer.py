"""
Write an AnnData's raw counts and annotations as an AnnTile store.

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

import contextlib
import os
import shutil
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import zarr
from zarr.codecs import BytesCodec, ZstdCodec

from anntile import spec, tiles
from anntile.order import canonical_cell_order, canonical_gene_order, rows_of, select_obsp
from anntile.shuffle import (FileBuckets, MemoryBuckets, bucket_bounds, memory_bytes, shuffled_windows,
                             source_cell_entries)
from anntile.sources import source_matrix, stored_windows, validate_x

PARTIAL_SUFFIX = '.partial'  # A store is written under path + PARTIAL_SUFFIX and renamed to path when complete

# AnnData elements a store does not hold (raw X only, with per-cell and per-gene annotations)
DROPPED_ELEMENTS = ('layers', 'raw', 'varp')

def write(adata, path, *, gene_order=None, cell_order='shuffle', seed=None, covariates=None, cell_block=32,
          gene_block=1024, shard_cells=16384, chunk_entries=8192, stream_shard_chunks=8192, max_memory=None,
          temp_dir=None):
    """
    Write an AnnData's raw counts X, with obs, var, uns, obsm, obsp, and varm, as an AnnTile store at path.

    Backed views read up to shard_cells rows across all source genes before selecting columns in memory.
    Shuffling a backed CSR view makes an extra windowed pass to count the selected entries per cell.
    Every argument is checked before X is read. The store is written under path + '.partial' and renamed to path
    once complete, so path holds either nothing or a whole store; a failed write removes its partial directory.

    :param adata: the AnnData, in memory or backed. X must hold raw counts: whole numbers from 0 to 65535.
        Repeated sparse entries for the same cell and gene are summed. Each entry and its total must fit this range.
    :param path: the store's directory (by convention named '*.anntile'); it must not exist yet.
    :param gene_order: None to store genes in file order, or genes (var names or positions) to store first, e.g.
        highly variable genes by rank, so the top n genes are always the first n stored genes; the rest follow in
        file order.
    :param cell_order: 'shuffle' (default) stores cells in a random order drawn from seed, so any cell block is a
        random sample of cells, as training batches need; 'file' keeps the AnnData's order; or a permutation of all
        cell positions. A backed AnnData with CSR X is shuffled out of core: X is read in input order into
        buckets of cells sorted by stored position. A backed AnnData with dense X is written in file order only.
    :param seed: the shuffle's seed (default 0, so the same AnnData always gives the same store).
    :param covariates: obs columns meant as training covariates (categorical or numeric), recorded in the store so
        loaders know which columns to encode; their values stay in obs.
    :param cell_block: cells per tile, 1 to 255; reads and training batches draw whole cell blocks.
    :param gene_block: genes per tile.
    :param shard_cells: cells per shard file of the per-gene counts, a multiple of cell_block.
    :param chunk_entries: entries per compressed chunk of the tile streams (default 8192). Each cell block's entries
        are padded with zeros up to a multiple of it. Shorter chunks add less padding, which matters most for narrow
        gene panels, where a cell block holds few entries. Longer chunks mean fewer chunks, so less per-chunk overhead
        and a smaller shard index.
    :param stream_shard_chunks: chunks per shard file of the tile streams (default 8192). With the default
        chunk_entries, a shard file holds 2^26 entries.
    :param max_memory: memory for one bucket of an out-of-core shuffle, as bytes or a size such as '8GB' (default);
        reading X adds about one window of shard_cells cells. Used only to shuffle a backed AnnData.
    :param temp_dir: directory for the bucket files of an out-of-core shuffle (default: inside path + '.partial',
        on the store's disk). They take a few bytes per stored count and are removed as they are read.
    :raises ValueError: for a bad argument, an existing path or partial directory, or X that is not raw counts.
    :raises NotImplementedError: for a backed AnnData with dense X in an order other than 'file'.
    """
    # Without a trailing separator, path + '.partial' is a sibling of path, not a directory inside it
    path = os.path.normpath(os.fspath(path))
    validate_tile_settings(cell_block, gene_block, shard_cells, chunk_entries, stream_shard_chunks)
    validate_paths(path)
    validate_x(adata)
    validate_annotations(adata)
    stored_genes, n_listed = canonical_gene_order(adata.var_names, gene_order)
    stored_cells, cell_description = canonical_cell_order(adata.n_obs, cell_order, seed)
    is_file_order = cell_description['kind'] == 'file'
    validate_cell_order_source(adata, is_file_order)
    warn_if_seed_is_unused(cell_description, seed)
    budget = memory_bytes(max_memory)
    validate_temp_dir(temp_dir)
    covariates = canonical_covariates(adata.obs, covariates)
    warn_about_dropped_elements(adata)

    # Sizing the shuffle's buckets reads the source, so it comes after every argument check
    bounds = None
    if must_shuffle_out_of_core(adata, is_file_order):
        bounds = bucket_bounds(source_cell_entries(adata, shard_cells), stored_cells, shard_cells, budget, adata.n_vars)
    warn_if_shuffle_settings_are_unused(bounds, max_memory, temp_dir)

    # Opened outside the try: if another process created the partial directory meanwhile, it is not ours to remove
    partial = path + PARTIAL_SUFFIX
    root = zarr.open_group(partial, mode='w-', zarr_format=3)
    try:
        write_annotations(root, adata, stored_cells, stored_genes, is_file_order)
        with stored_window_source(adata, stored_cells, is_file_order, shard_cells, bounds,
                                  temp_dir or partial) as windows:
            nnz = write_x(root, windows, adata.shape, stored_genes, cell_block, gene_block, shard_cells,
                          chunk_entries, stream_shard_chunks)
        root.attrs[spec.ATTRS_KEY] = spec.store_attrs(
            shape=adata.shape, cell_block=cell_block, gene_block=gene_block, shard_cells=shard_cells,
            chunk_entries=chunk_entries, nnz=nnz, cell_order=cell_description,
            gene_order={'kind': 'file'} if n_listed is None else {'kind': 'given', 'n_listed': n_listed},
            covariates=covariates)
        os.rename(partial, path)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise

def validate_tile_settings(cell_block, gene_block, shard_cells, chunk_entries, stream_shard_chunks):
    """Raise ValueError unless the tile settings describe a store the format can hold."""
    for name, value in dict(cell_block=cell_block, gene_block=gene_block, shard_cells=shard_cells,
                            chunk_entries=chunk_entries, stream_shard_chunks=stream_shard_chunks).items():
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if cell_block > spec.MAX_CELL_BLOCK:
        raise ValueError(f"cell_block must be at most {spec.MAX_CELL_BLOCK} (tiles index cells with uint8), "
                         f"got {cell_block}")
    if shard_cells % cell_block:
        raise ValueError(f"shard_cells ({shard_cells}) must be a multiple of cell_block ({cell_block})")

def validate_paths(path):
    """
    Raise ValueError, naming the fix, unless the store's directory can be created: its parent exists, and neither
    path nor its partial directory does.
    """
    parent = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(parent):
        raise ValueError(f"the parent directory of {path} does not exist: create it first")
    if os.path.lexists(path):
        raise ValueError(f"{path} already exists: remove it or choose another path")
    if os.path.lexists(path + PARTIAL_SUFFIX):
        raise ValueError(f"{path + PARTIAL_SUFFIX} exists, left by an interrupted write: remove it, then write again")

def validate_cell_order_source(adata, is_file_order):
    """Raise NotImplementedError, naming the fix, if X must be stored in another order but is backed and dense."""
    if adata.isbacked and not is_file_order and getattr(source_matrix(adata)[0], 'format', None) != 'csr':
        raise NotImplementedError("shuffling a backed AnnData with dense X is not available yet: pass "
                                  "cell_order='file', or load the AnnData into memory first")

def validate_temp_dir(temp_dir):
    """Raise ValueError unless temp_dir is None or an existing directory."""
    if temp_dir is not None and not os.path.isdir(temp_dir):
        raise ValueError(f"temp_dir {temp_dir!r} is not an existing directory")

def must_shuffle_out_of_core(adata, is_file_order):
    """Return True if X must be stored in another order than the file's but is backed (read from disk)."""
    return adata.isbacked and not is_file_order

def warn_if_shuffle_settings_are_unused(bounds, max_memory, temp_dir):
    """Warn about out-of-core shuffle settings that have no effect for this write."""
    given = [name for name, value in (('max_memory', max_memory), ('temp_dir', temp_dir)) if value is not None]
    if bounds is None and given:
        warnings.warn(f"{' and '.join(given)} {'has' if len(given) == 1 else 'have'} no effect: only a backed "
                      "AnnData written in another order than the file's is shuffled out of core", stacklevel=3)
    elif bounds is not None and len(bounds) == 2 and temp_dir is not None:
        warnings.warn("temp_dir has no effect: the shuffle fits max_memory and writes no bucket files",
                      stacklevel=3)

@contextlib.contextmanager
def stored_window_source(adata, stored_cells, is_file_order, shard_cells, bounds, temp_dir):
    """
    Give the windows of stored cells (first stored cell, canonical counts) that write_x writes, in stored order.

    Without bucket bounds, X is read or gathered window by window; with them, it is shuffled out of core, holding
    one bucket in memory, or with several buckets their files in a temporary directory under temp_dir that is
    removed on exit.
    """
    if bounds is None:
        yield stored_windows(adata, shard_cells, None if is_file_order else stored_cells)
        return
    buckets = MemoryBuckets() if len(bounds) == 2 else FileBuckets(adata.n_vars, temp_dir)
    with buckets:
        yield shuffled_windows(adata, stored_cells, shard_cells, bounds, buckets)

def warn_if_seed_is_unused(cell_description, seed):
    """Warn if a seed was given for a cell order that draws nothing at random."""
    if seed is not None and cell_description['kind'] != 'shuffle':
        warnings.warn(f"seed has no effect with cell_order {cell_description['kind']!r}", stacklevel=3)

def validate_annotations(adata):
    """Raise ValueError if obs or var already has the column a store adds."""
    for name, frame in (('obs', adata.obs), ('var', adata.var)):
        if spec.POSITION_COLUMN in frame.columns:
            raise ValueError(f"{name} already has a column {spec.POSITION_COLUMN!r}, which the store adds: drop or "
                             "rename it first")

def canonical_covariates(obs, covariates):
    """
    Return the covariate columns as a list of obs column names.

    :param covariates: None (no covariates), one column name, or a list of names.
    :raises ValueError: for a name that is not a string or not an obs column, a repeated name, or a column that is
        neither categorical nor numeric.
    """
    if covariates is None:
        return []
    names = [covariates] if isinstance(covariates, str) else list(covariates)
    if not all(isinstance(name, str) for name in names):
        raise ValueError(f"covariates must be obs column names (strings), got {names}")
    unknown = [name for name in names if name not in obs.columns]
    if unknown:
        raise ValueError(f"covariates names columns that are not in obs: {unknown}")
    if len(set(names)) < len(names):
        raise ValueError(f"covariates names a column more than once: {names}")
    for name in names:
        dtype = obs[name].dtype
        if not (isinstance(dtype, pd.CategoricalDtype) or pd.api.types.is_numeric_dtype(dtype)):
            raise ValueError(f"covariate {name!r} has dtype {dtype}: covariates must be categorical or numeric; "
                             f"convert it with adata.obs[{name!r}] = adata.obs[{name!r}].astype('category')")
    return names

def warn_about_dropped_elements(adata):
    """Warn, listing them, about the AnnData's elements a store does not hold."""
    dropped = [name for name in DROPPED_ELEMENTS if has_element(adata, name)]
    if dropped:
        warnings.warn(f"the store holds X, obs, var, uns, obsm, obsp, and varm; these elements are not stored: "
                      f"{', '.join(dropped)}", stacklevel=3)

def has_element(adata, name):
    """Return True if the AnnData has a non-empty element of this name."""
    element = getattr(adata, name)
    if element is None or name == 'raw':
        return element is not None

    # anndata 0.13 lists X itself under layers, with the key None
    return any(key is not None for key in element.keys())

def write_annotations(root, adata, stored_cells, stored_genes, is_file_order):
    """Write obs, var, uns, obsm, obsp, and varm in stored order, each of obs and var with its position column."""
    obs = adata.obs.iloc[stored_cells].copy()
    obs[spec.POSITION_COLUMN] = stored_cells
    var = adata.var.iloc[stored_genes].copy()
    var[spec.POSITION_COLUMN] = stored_genes
    ad.io.write_elem(root, 'obs', obs)
    ad.io.write_elem(root, 'var', var)
    ad.io.write_elem(root, 'uns', dict(adata.uns))
    ad.io.write_elem(root, 'obsm', {key: rows_of(value, stored_cells) for key, value in adata.obsm.items()})
    if adata.obsp:
        # File order already matches both graph axes. Avoid copying every edge.
        graphs = dict(adata.obsp) if is_file_order else select_obsp(adata.obsp, stored_cells)
        ad.io.write_elem(root, 'obsp', graphs)
    ad.io.write_elem(root, 'varm', {key: rows_of(value, stored_genes) for key, value in adata.varm.items()})

def write_x(root, windows, shape, stored_genes, cell_block, gene_block, shard_cells, chunk_entries,
            stream_shard_chunks):
    """
    Write X's tiles into root's X group, one window of stored cells at a time; return the entries stored.

    :param windows: (first stored cell, canonical counts with source gene columns) for consecutive windows of
        shard_cells stored cells, in stored order.
    """
    n_cells, n_genes = shape
    n_cell_blocks = tiles.n_blocks(n_cells, cell_block)
    n_gene_blocks = tiles.n_blocks(n_genes, gene_block)
    x = root.create_group('X')
    # The two streams grow together. For each nonzero entry, indices gives the cell within
    # its block and data gives that cell's count. Their final length depends on sparsity
    # and padding, so append each encoded window as it becomes available.
    streams = {name: StreamWriter(create_stream(x, name, chunk_entries, stream_shard_chunks))
               for name in ('indices', 'data')}
    # One nnz chunk holds the per-gene counts for one tile. Group a window's cell
    # blocks into one shard, rounding the width up to a whole number of gene blocks.
    nnz_array = x.create_array(
        'nnz', shape=(n_cell_blocks, n_genes), dtype=spec.X_ARRAY_DTYPES['nnz'], chunks=(1, gene_block),
        shards={'shape': (shard_cells // cell_block, n_gene_blocks * gene_block),
                'index_location': spec.SHARD_INDEX_LOCATION}, **x_codecs())
    # Each row needs one more boundary than it has tiles. Tile j occupies the
    # half-open interval [offsets[b, j], offsets[b, j + 1]) in both streams.
    offsets = np.empty((n_cell_blocks, n_gene_blocks + 1), dtype=np.int64)
    stream_start = 0

    # stored_of_source[g]: stored position of source gene g
    # stored_genes lists source columns in storage order. Invert that permutation
    # once so each window can translate its CSR column indices by direct lookup.
    source = np.arange(n_genes)
    stored_of_source = None
    if not np.array_equal(stored_genes, source):
        stored_of_source = np.empty_like(source)
        stored_of_source[stored_genes] = source
    n_entries = 0
    for start, counts in windows:
        if stored_of_source is not None:
            counts = stored_gene_columns(counts, stored_of_source)
        # The store reports real nonzeros. Stream positions also include padding
        # that aligns each cell block with the next chunk boundary.
        n_entries += counts.nnz
        window_nnz, lengths, indices, data = tiles.encode_window(counts.indptr, counts.indices, counts.data, n_genes,
                                                                 cell_block, gene_block, chunk_entries)
        b0 = start // cell_block
        nnz_array[b0:b0 + len(window_nnz)] = window_nnz
        # Accumulate padded tile ends one window at a time. Each end starts the next tile.
        # Without an axis, cumsum continues across cell blocks in storage order.
        # Adding the length of earlier windows turns these local ends into absolute
        # stream positions. For lengths [3, 5] starting at 16, the ends are 19 and 24.
        ends = np.cumsum(lengths).reshape(lengths.shape)
        ends += stream_start
        offsets[b0:b0 + len(lengths), 1:] = ends
        stream_start += len(data)
        streams['indices'].append(indices)
        streams['data'].append(data)
    for stream in streams.values():
        stream.close()
    # Column zero is the start of each cell block. The first starts at zero and
    # each later block starts at the preceding block's padded end, even across windows.
    offsets[0, 0] = 0
    offsets[1:, 0] = offsets[:-1, -1]
    x.create_array('tile_offsets', data=offsets)
    return n_entries

def stored_gene_columns(counts, stored_of_source):
    """Return CSR counts with source gene columns renamed to stored gene positions, sorted within each row."""
    m = sp.csr_matrix((counts.data, stored_of_source[counts.indices], counts.indptr), shape=counts.shape)
    m.sort_indices()
    return m

def x_codecs():
    """Return the create_array arguments that give a sharded X array the inner codecs the format specifies."""
    return dict(serializer=BytesCodec(endian='little'), compressors=[ZstdCodec(level=spec.ZSTD_LEVEL, checksum=False)],
                fill_value=0)

def create_stream(x, name, chunk_entries, stream_shard_chunks):
    """Create an empty 1-D tile stream of X, sharded as the format specifies; it grows as tiles are appended."""
    return x.create_array(
        name, shape=(0,), dtype=spec.X_ARRAY_DTYPES[name], chunks=(chunk_entries,),
        shards={'shape': (chunk_entries * stream_shard_chunks,), 'index_location': spec.SHARD_INDEX_LOCATION},
        **x_codecs())

class StreamWriter:
    """
    Append values to a 1-D sharded zarr array, writing whole shards only until close().

    Writing whole shards means each shard file is written once, never read back and rewritten.
    """

    def __init__(self, array):
        self.array = array
        self.shard_len = array.shards[0]
        self.written = 0
        self.pending = []
        self.n_pending = 0

    def append(self, values):
        """Queue values, writing every whole shard now queued."""
        self.pending.append(values)
        self.n_pending += len(values)
        if self.n_pending >= self.shard_len:
            self.flush(whole_shards_only=True)

    def close(self):
        """Write the rest, a partial last shard."""
        self.flush(whole_shards_only=False)

    def flush(self, whole_shards_only):
        """Write the queued values (only whole shards of them if whole_shards_only), growing the array to fit."""
        if not self.pending:
            return
        queued = self.pending[0] if len(self.pending) == 1 else np.concatenate(self.pending)
        n = (len(queued) // self.shard_len) * self.shard_len if whole_shards_only else len(queued)
        if n:
            self.array.resize((self.written + n,))
            self.array[self.written:self.written + n] = queued[:n]
            self.written += n
        # A slice would keep the whole allocation alive until the next flush.
        self.n_pending = len(queued) - n
        self.pending = [queued[n:].copy()] if self.n_pending else []
