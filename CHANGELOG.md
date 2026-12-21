# Changelog

All notable changes to anntile are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/),
and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

- Mixed booleans and positions are rejected. Repeated labels work with positional selection.
- Automatic backend selection propagates unexpected runtime errors, including allocation failures.

- Pass loader and dataset options by keyword after `tiles`. The loader requires `batch_size=`.
  Use `n_genes=` for a prefix or `genes=` for a selection.

- `X.preferred_read_order(rows)` lets batch readers group selected cells without exposing storage coordinates.

- Automatic inference falls back to indexed reads when neither native nor Triton can decode a GPU gene panel.

- Native CPU loaders borrow compressed CPU-resident frames. GPU loaders warn when a separate
  training representation will coexist with GPU-resident counts.

- Use `AnnTileLoader.map_batches` for independent per-cell predictions in source order.
  Pass `out` to fill a preallocated result or slice.
  `AnnTile.inference_loader_for_stores` supplies a joined loader for one or more compatible stores.

- Reject out-of-range cell indices when packing native GPU tiles.
- Use the Python CPU reader for non-prefix inference panels when native support is unavailable.

- Skip unused gene blocks when caching or reading native CPU and backed panels.
- Snapshot covariates when creating an AnnTileDataset so later edits to the input
  do not change ordered or shuffled batches.

- Sum duplicate sparse counts without wrapping in the input dtype. Writing rejects
  invalid entries and totals above 65,535 and names the affected cell.

- Open cells and genes in AnnData order. Views keep requested order and duplicates on export.
  The position columns, `cell_order` and `gene_order` attributes, and `original_order` export
  argument are no longer public. Use `block_size(shuffle=...)` to check block eligibility.
- Keep `X.nnz` on full slices and describe read positions relative to the selected axis.
- Accept covariates in public row order. Scheduled readers can return joined tensors.

- Read selected physical blocks in a specified order with `AnnTileDataset.iter_blocks`.

### Changed

- Opening a store now loads compressed counts into CPU memory by default. Use
  `mode="backed"` for on-demand reads or `mode="gpu"` for CUDA storage.
- `to_memory()` returns a compressed AnnTile. Use `to_anndata()` for AnnData.
- Index `tiles.X` directly or request independent copies with `X.tocsr()` or
  `X.toarray()`. The top-level `anntile.TiledMatrix` export has been removed.

- Configure pure Python builds without C or C++ compilers when `ANNTILE_NATIVE=OFF`.

- `AnnTileLoader` now returns every cell in source order by default. Pass `shuffle=True` to shuffle blocks
  each epoch and `drop_last=True` to skip the final incomplete batch across all stores.

### Added

- Reuse one `AnnTileDataset` across successive loaders. Closing a loader releases its buffers and
  leaves the supplied dataset ready for another loader.

- Include partial store blocks in training batches.

- Select a common training panel with `AnnTileLoader(..., genes=...)` or pass gene-only views.
  All three modes prefer native panel reads when available.
  Supplying neither `genes` nor `n_genes` uses all input columns.

- Select cells and genes with `tiles[cells, genes]` and read counts lazily.
  Use `to_anndata()` to materialize an AnnData in the selected order.

- `anntile.AnnTileLoader`, which delivers shuffled training batches of whole cell blocks from one or more stores in
  three modes. `mode='gpu'` holds the stores' tiles on the GPU, compressed, and decodes each batch there.
  `mode='cpu'` holds the compressed chunks in RAM. `mode='backed'` reads each batch from the store's files.
- `backend='python'` for `mode='backed'` and `mode='gpu'`: slow batches made by the package's Python reader, or over
  nvCOMP's Python package on the GPU, for machines where the native library cannot run.
  The default `backend='auto'` warns when it falls back to Python.
- `backend='triton'` for `mode='gpu'`: batches decoded by a Triton kernel from bit-packed tiles, with no nvCOMP and
  no native GPU library. `backend='auto'` tries it in `mode='gpu'` where the native library cannot run, and
  `loader.backend` tells which backend runs.
- The loader's `reader` option, `'auto'`, `'native'`, or `'zstandard'`, which `backend='triton'` reads the stores
  through. The other backends read through their own, so another explicit reader raises, and `loader.reader` tells
  which reader runs.
- `tools/build_wheels.sh` builds Linux wheels with the native libraries for x86_64 and aarch64
  (manylinux_2_28, CUDA 12.8). Pass `--all` to also build the pure-Python wheel and source distribution.
- The `anntile[torch]` extra, which installs torch and, on Linux, nvCOMP for the loader.
- Native libraries for the loader (a CPU library, and a GPU library built when CUDA and nvCOMP are found), called
  through a C interface, so one wheel serves every Python version and torch build.
