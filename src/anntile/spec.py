"""
The AnnTile store format: its version, attributes, and arrays, and the check that a group is a store this
version of anntile reads. docs/format.md describes the layout in full.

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

import importlib.metadata

import zarr

# (major, minor). A reader reads every minor version of its major version: a minor version only adds optional
# entries, which older readers ignore. A new major version changes what existing entries mean.
FORMAT_VERSION = (1, 0)

# The root group's attribute that holds the store's description (store_attrs)
ATTRS_KEY = 'anntile'

# obs and var column holding each cell's or gene's position in the AnnData the store was written from
POSITION_COLUMN = 'anntile_position'

# The one tile layout of this format version: gene-major (csc) tiles, every cell block's stream starting on a chunk
# boundary, chunks compressed with zstd level 3
ENCODING = 'csc'
ALIGN = 'block'
COMPRESSOR = 'zstd3'
ZSTD_LEVEL = 3

# Arrays of the X group and their dtypes. Local cell indices and per-gene entry counts of a tile are uint8, so a cell
# block holds at most MAX_CELL_BLOCK cells.
X_ARRAY_DTYPES = dict(indices='uint8', data='uint16', nnz='uint8', tile_offsets='int64')
MAX_CELL_BLOCK = 255

# Codecs of the sharded X arrays, as zarr v3 metadata names them: shard index at the end of each shard file, as
# little-endian (offset, nbytes) uint64 pairs then a crc32c checksum; inner chunks stored little-endian, then zstd.
# Readers outside zarr (native loaders) parse shard files by this layout.
SHARD_INDEX_LOCATION = 'end'
SHARD_INDEX_CODECS = ('bytes', 'crc32c')
INNER_CODECS = ('bytes', 'zstd')
SHARDED_X_ARRAYS = ('indices', 'data', 'nnz')

# Entries every format 1.x description has; later minor versions may add more
REQUIRED_ATTRS = ('format_version', 'shape', 'encoding', 'align', 'compressor', 'cell_block', 'gene_block',
                  'shard_cells', 'chunk_entries', 'nnz', 'cell_order', 'gene_order', 'covariates', 'written_by')

def store_attrs(*, shape, cell_block, gene_block, shard_cells, chunk_entries, nnz, cell_order, gene_order,
                covariates):
    """
    Return the description a store keeps in its root group's ATTRS_KEY attribute.

    :param shape: (cells, genes) of X.
    :param cell_order: how stored cells were ordered, e.g. {'kind': 'shuffle', 'seed': 0}.
    :param gene_order: how stored genes were ordered, e.g. {'kind': 'given', 'n_listed': 2000}.
    :param covariates: names of the obs columns meant as training covariates.
    """
    return dict(format_version=list(FORMAT_VERSION), shape=[int(n) for n in shape], encoding=ENCODING, align=ALIGN,
                compressor=COMPRESSOR, cell_block=int(cell_block), gene_block=int(gene_block),
                shard_cells=int(shard_cells), chunk_entries=int(chunk_entries), nnz=int(nnz), cell_order=cell_order,
                gene_order=gene_order, covariates=list(covariates),
                written_by=f"anntile {importlib.metadata.version('anntile')}")

def validate_format(group):
    """
    Raise ValueError, naming the fix, unless a zarr group is an AnnTile store this version of anntile reads.

    :param group: the store's root zarr group.
    """
    if ATTRS_KEY not in group.attrs:
        raise ValueError(f"{group.store} is not an AnnTile store (its root has no '{ATTRS_KEY}' attribute); "
                         "create a store from the source data")
    attrs = group.attrs[ATTRS_KEY]
    if not isinstance(attrs, dict):
        raise ValueError(f"the AnnTile store's '{ATTRS_KEY}' attribute is not a mapping: the store is damaged; "
                         "write it again from the source data")
    validate_version(attrs.get('format_version'))
    missing = [key for key in REQUIRED_ATTRS if key not in attrs]
    if missing:
        raise ValueError(f"the AnnTile store's description lacks {missing}: the store is incomplete or damaged; "
                         "write it again from the source data")
    layout = (attrs['encoding'], attrs['align'], attrs['compressor'])
    if layout != (ENCODING, ALIGN, COMPRESSOR):
        raise ValueError(f"the AnnTile store has tile layout {layout}, but format {FORMAT_VERSION[0]} stores "
                         f"{(ENCODING, ALIGN, COMPRESSOR)}: the store is damaged; write it again from the source data")
    validate_described_tiles(attrs)
    validate_x_arrays(group, attrs)

def validate_version(version):
    """Raise ValueError, naming the fix, unless a store's format version is one this anntile reads."""
    is_number = [isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in version] if isinstance(
        version, list) else []
    if len(is_number) != 2 or not all(is_number):
        raise ValueError(f"the AnnTile store's format_version is {version!r}, not [major, minor]: the store is "
                         "damaged; write it again from the source data")
    if version[0] > FORMAT_VERSION[0]:
        raise ValueError(f"the AnnTile store has format version {version[0]}.{version[1]}, newer than the "
                         f"{FORMAT_VERSION[0]}.x this anntile reads: upgrade anntile (uv pip install -U anntile)")
    if version[0] < FORMAT_VERSION[0]:
        raise ValueError(f"the AnnTile store has format version {version[0]}.{version[1]}, older than the "
                         f"{FORMAT_VERSION[0]}.x this anntile reads: write it again from the source data")

def validate_described_tiles(attrs):
    """Raise ValueError unless a store description's tile settings are ones the format allows."""
    cell_block, shard_cells = attrs['cell_block'], attrs['shard_cells']
    shape = attrs['shape']
    if not isinstance(shape, list) or len(shape) != 2 or any(type(n) is not int or n < 1 for n in shape):
        raise ValueError(f"invalid shape {shape!r}: expected positive cell and gene counts. "
                         "Write the store again from the source data.")
    sizes_are_valid = all(type(attrs[key]) is int and attrs[key] >= 1
                          for key in ('cell_block', 'gene_block', 'shard_cells', 'chunk_entries'))
    if not sizes_are_valid or cell_block > MAX_CELL_BLOCK or shard_cells % cell_block:
        raise ValueError(f"the AnnTile store's tile settings are invalid (cell_block {cell_block}, gene_block "
                         f"{attrs['gene_block']}, shard_cells {shard_cells}, chunk_entries {attrs['chunk_entries']}): "
                         "the store is damaged; write it again from the source data")

def validate_x_arrays(group, attrs):
    """
    Raise ValueError, naming the fix, unless the store's X group holds every array as the format specifies.

    Each array must have its dtype and a shape that fits the description; the sharded ones must have the codecs and
    inner chunks that readers outside zarr rely on.
    """
    n_cells, n_genes = attrs['shape']
    n_cell_blocks = -(-n_cells // attrs['cell_block'])
    n_gene_blocks = -(-n_genes // attrs['gene_block'])
    shapes = dict(nnz=(n_cell_blocks, n_genes), tile_offsets=(n_cell_blocks, n_gene_blocks + 1))
    chunks = dict(indices=(attrs['chunk_entries'],), data=(attrs['chunk_entries'],), nnz=(1, attrs['gene_block']))
    nnz_shard = (attrs['shard_cells'] // attrs['cell_block'], n_gene_blocks * attrs['gene_block'])
    stream_shape = None
    for name, dtype in X_ARRAY_DTYPES.items():
        array = group.get(f'X/{name}')
        if not isinstance(array, zarr.Array):
            raise_damaged_array(name, 'missing')
        if str(array.dtype) != dtype:
            raise_damaged_array(name, f"of dtype {array.dtype}, not {dtype}")
        if name in shapes and array.shape != shapes[name]:
            raise_damaged_array(name, f"of shape {array.shape}, not {shapes[name]}")
        if name == 'nnz' and array.shards != nnz_shard:
            raise_damaged_array(name, f"sharded as {array.shards}, expected {nnz_shard}")
        if name in ('indices', 'data'):
            if array.ndim != 1 or array.shape[0] % attrs['chunk_entries']:
                raise_damaged_array(name, "not a one-dimensional stream of whole chunks")
            if stream_shape is not None and array.shape != stream_shape:
                raise_damaged_array(name, "of a different length from the other stream")
            stream_shape = array.shape
        if name in SHARDED_X_ARRAYS:
            validate_sharded_codecs(name, array, chunks[name])

def validate_sharded_codecs(name, array, chunk_shape):
    """Raise ValueError unless a sharded X array has the inner chunks and codecs the format specifies."""
    # Direct readers use c/<shard> paths and interpret absent chunks as zeros.
    meta = array.metadata.to_dict()
    keys = meta.get('chunk_key_encoding', {})
    if keys.get('name') != 'default' or keys.get('configuration', {}).get('separator') != '/':
        raise_damaged_array(name, "missing the default slash-separated chunk keys")
    if array.fill_value != 0:
        raise_damaged_array(name, "configured with a nonzero fill value")
    codecs = meta['codecs']
    if len(codecs) != 1 or codecs[0]['name'] != 'sharding_indexed':
        raise_damaged_array(name, f"not sharded as the format specifies (codecs {[c['name'] for c in codecs]})")
    conf = codecs[0]['configuration']
    inner = conf['codecs']
    layout = (conf.get('index_location', 'end'), tuple(c['name'] for c in conf.get('index_codecs', [])),
              tuple(c['name'] for c in inner), tuple(conf['chunk_shape']))
    expected = (SHARD_INDEX_LOCATION, SHARD_INDEX_CODECS, INNER_CODECS, chunk_shape)
    if any(c.get('configuration', {}).get('endian') == 'big' for c in (*inner, *conf.get('index_codecs', []))):
        raise_damaged_array(name, "encoded with big-endian data or index entries")
    if layout != expected:
        raise_damaged_array(name, f"laid out as {layout}, not {expected}")

def raise_damaged_array(name, problem):
    """Raise the ValueError for an X array that is not as the format specifies."""
    raise ValueError(f"the AnnTile store's X/{name} is {problem}: the store is incomplete or damaged; write it again "
                     "from the source data")
