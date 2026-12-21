# Changelog

## [0.1.1] - 2026-12-21

- Preserve observation graphs in `.obsp` through writing, opening, slicing, and conversion to AnnData.
  Graphs use host memory in every mode. Store format 1.1 adds an optional group that older readers ignore.

## [0.1.0] - 2026-12-21

First public release of AnnTile, a compressed store for single-cell raw counts.

### Storage and selection

- Write dense or sparse AnnData counts with `anntile.write`. Convert backed CSR
  views in row windows. Backed dense inputs require file order.
- Open a store with `anntile.open(path)` to keep compressed counts in CPU memory.
  Choose `mode="backed"` for disk access or `mode="gpu"` for CUDA storage.
- Select cells and genes in AnnData order, even when storage is shuffled.
  Use `tiles.X.tocsr()` or `tiles.X.toarray()` for independent count matrices,
  `tiles.to_memory()` for compressed storage, and `tiles.to_anndata()` for AnnData.
- Store whole counts from 0 through 65,535. The writer checks repeated sparse
  entries before storing their sum.

### Training and prediction

- Install `anntile[torch]` for `AnnTileDataset` and `AnnTileLoader`. Load one or
  more stores with matching genes. Select a prefix with `n_genes=` or a panel
  with `genes=`.
- Keep every cell in source order by default. Set `shuffle=True` to shuffle
  blocks each epoch. Set `drop_last=True` to omit the final incomplete batch
  across all stores.
- Use `loader.map_batches` to fill predictions in source order. Custom schedulers
  can request blocks from a single store with `dataset.iter_blocks`.

### Packaging

- Build native Linux wheels for x86_64 and aarch64 with CUDA 12.8 and
  manylinux_2_28. The GPU backend uses nvCOMP. Triton and Python backends
  support alternative loading paths.
- Build a pure-Python wheel without a C or C++ compiler with `ANNTILE_NATIVE=OFF`.
  See the README for platform requirements and backend selection.
