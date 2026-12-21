# The AnnTile store format, version 1.1

An AnnTile store holds one AnnData's raw count matrix X as tiles of a few cells by many genes, so that a read of
some cells and some genes touches only the tiles that hold them. It is a Zarr v3 group, by convention in a directory
named `*.anntile`. Writers must follow this specification so readers can locate and decode chunks directly.

## Layout

```
sample.anntile/
  zarr.json          the root group; its "anntile" attribute describes the store (below)
  obs/  var/  uns/   anndata's own encoding of obs, var, and uns
  obsm/  varm/       anndata's own encoding of obsm and varm (empty groups when the source has none)
  obsp/              optional pairwise observation matrices in anndata encoding (added in 1.1)
  X/indices          uint8 local cell index of every stored entry
  X/data             uint16 count of every stored entry
  X/nnz              uint8 entries of each gene in each cell block
  X/tile_offsets     int64 position in the streams where each tile starts
```

## Stored order

Cells and genes are stored in an order chosen at write time. Every element of the store uses that order: row r of
obs, obsm, and X is the same stored cell, and row k of var and varm and column k of X are the same stored gene.
Both axes of each obsp matrix follow the stored cell order. For example, if the stored cells are C, A, B,
entry (0, 1) describes C and A. A missing obsp group means an empty mapping, including for 1.0 stores.

obs and var each have an int64 column `anntile_position`: the cell's or gene's row in the AnnData the store was
written from. Sorting by it restores the source order. The cell order is usually a random shuffle, so that any 32
consecutive stored cells are a random sample of cells. The gene order usually puts chosen genes (for example highly
variable genes, by rank) first, so that the top n genes are always the first n stored genes.

## The "anntile" attribute

| Key | Meaning |
|---|---|
| `format_version` | `[major, minor]`, here `[1, 1]`. A reader reads every minor version of its major version; a newer minor version only adds entries that older readers ignore. |
| `shape` | `[cells, genes]` of X, both positive integers. |
| `encoding`, `align`, `compressor` | `"csc"`, `"block"`, and `"zstd3"`: the tile layout below, the only one in format version 1. |
| `cell_block` | C, the cells of a tile (1 to 255). |
| `gene_block` | G, the genes of a tile. |
| `shard_cells` | Cells per shard of `X/nnz`, a multiple of C. |
| `chunk_entries` | L, the entries of a chunk of the streams `X/indices` and `X/data`. |
| `nnz` | Entries stored in X (its nonzero counts). |
| `cell_order` | How cells were ordered: `{"kind": "file"}`, `{"kind": "shuffle", "seed": s}`, or `{"kind": "given"}`. |
| `gene_order` | How genes were ordered: `{"kind": "file"}`, or `{"kind": "given", "n_listed": n}` when the n genes the writer was given come first and the rest follow in source order. |
| `covariates` | Names of obs columns meant as training covariates (raw values; encoding is left to the reader). |
| `written_by` | `"anntile <version>"`. |

## Tiles

Stored cells are cut into cell blocks of C cells and stored genes into gene blocks of G genes; the last block of
each may be partial. Tile (b, j) holds the entries of cell block b and gene block j. Tiles are laid end to end in
cell-block-major order (all gene blocks of cell block 0, then of cell block 1, and so on), so any run of gene blocks
of one cell block is one contiguous range of the streams.

Inside a tile, entries are gene-major: sorted by gene, then by cell. Entry t of the streams has its local cell index
(0 to C - 1, the cell's row within its block) in `X/indices[t]` and its count in `X/data[t]`. Only nonzero counts are
stored. `X/nnz[b, g]` is the number of entries of stored gene g in cell block b; the entries of gene g in tile
(b, j) start after those of the tile's earlier genes.

`X/tile_offsets[b, j]` is the stream position of the first entry of tile (b, j), for j from 0 to the number of gene
blocks minus 1; `X/tile_offsets[b, n_gene_blocks]` is where cell block b's stream range ends, including its padding.
Each cell block's range is padded with zeros up to a multiple of L, so every cell block starts on a chunk boundary.
The padding follows the block's last tile; that tile's own length is the sum of its genes' `X/nnz` counts.
`X/tile_offsets[0, 0]` is 0, each cell block starts where the one before ends
(`X/tile_offsets[b + 1, 0] == X/tile_offsets[b, n_gene_blocks]`), and the streams are exactly
`X/tile_offsets[-1, -1]` entries long.

## Arrays

`X/indices`, `X/data`, and `X/nnz` are sharded Zarr v3 arrays:

- the sharding codec `sharding_indexed`, with the shard index at the end of each shard file, encoded as `bytes`
  (little-endian (offset, nbytes) uint64 pairs, one per inner chunk) then `crc32c`;
- inner chunks encoded as `bytes` (little-endian; Zarr omits the endianness of one-byte dtypes) then `zstd` level 3,
  without filters or checksums;
- the default chunk key encoding with separator `/` (shard files `X/<array>/c/<i>` or `c/<i>/<j>`).

| Array | Shape | Inner chunk | Shard |
|---|---|---|---|
| `X/indices`, `X/data` | (stream length,) | (L,) | (L × chunks per shard,) |
| `X/nnz` | (cell blocks, genes) | (1, G) | (shard_cells / C, gene blocks × G) |
| `X/tile_offsets` | (cell blocks, gene blocks + 1) | Zarr's choice | not sharded |

Every array has fill value 0. A chunk that holds only zeros may be missing: its shard index entry is then
(2^64 - 1, 2^64 - 1), and a shard file that holds no chunks may be missing altogether. The shards of the streams
hold a fixed number of chunks, given by the array's `zarr.json`; they are not
aligned with the cell shards of `X/nnz`. `X/tile_offsets`, obs, var, uns, obsm, obsp, and varm use Zarr's and anndata's
default codecs and are meant to be read through a Zarr library; only the three sharded arrays have a pinned byte
layout.

`align` and `compressor` are recorded even though format version 1 allows one value each, so that a reader can
check the layout it relies on without knowing the format's version history.
