# anntile

Tiled storage of an AnnData's raw count matrix, for fast reads of any cells and genes and for training on data that
does not fit in memory.

## Writing and reading a store

```python
import anntile

anntile.write(adata, 'cells.anntile')  # The raw counts in adata.X, with obs and var
tiles = anntile.open('cells.anntile')
counts = tiles[[0, 5, 9], :100].X.tocsr()  # A CSR matrix of uint16 counts
```

For a backed AnnData view such as `adata[:, hvg_mask]`, the writer reads up to
`shard_cells` rows at a time across all source genes, then selects genes in memory.
Reduce `shard_cells` for wide inputs. Shuffling a backed CSR view makes one extra
pass to count selected entries for the shuffle budget.

The store can shuffle cells and pack selected genes first on disk. Opening the store
restores the original AnnData order for both axes. An index maps reads to the compressed
counts, so there is only one copy of the counts. No store conversion is needed.

## Selecting cells and genes

Index by position, name, slice, or boolean mask. A single index selects cells.
Selecting a subset leaves counts compressed. By default, `anntile.open(path)` loads compressed counts into RAM.
Use `mode='backed'` to keep them on disk or `mode='gpu'` for CUDA storage with PyTorch.
`tiles[rows, genes].to_memory()` loads the selected chunks into a new CPU AnnTile.
Pass `mode='gpu'` to load those chunks onto the GPU. Annotations stay on the CPU.

Index `tiles.X[rows, :]` directly or use `tiles[rows, genes].X` for a rectangular selection.
`X.tocsr()` and `X.toarray()` each return a fresh CPU copy of the selection.
Editing either result leaves the compressed data unchanged. GPU reads transfer compressed data to the CPU for decoding.

```python
view = tiles[tiles.obs['batch'] == 'a', ['GAD1', 'GAD2']]
first = view[:100]
counts = first.X.tocsr()  # Only these cells and genes, in the requested order
adata = first.to_anndata()  # Load just this view into an in-memory AnnData
```

`X.read` on a view uses positions within that view. `tiles[[8, 2, 8], :].to_anndata()`
returns three rows in that order, including two copies of row 8. The selected counts
and annotations must fit in RAM. To write the resulting AnnData to a new store,
use `anntile.write(adata, 'subset.anntile')`.

Views share `uns` and annotations of unchanged axes with the store. Treat shared annotations as read-only.
