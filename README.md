# anntile

Tiled storage of an AnnData's raw count matrix, for fast reads of any cells and genes and for training on data that
does not fit in memory.

To train with the loader, install anntile with its `torch` extra:

```sh
uv pip install "anntile[torch]"
```

Without the extra, `uv pip install anntile` installs everything needed to write and read stores, and no torch. With
pip, the same commands work as `pip install "anntile[torch]"` and `pip install anntile`.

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

## Observation graphs

`anntile.write(adata, path)` preserves pairwise observation matrices in
`adata.obsp`, such as neighbor distances and connectivities. Open stores
expose them as `tiles.obsp` in the original cell order. Selecting cells
selects both axes of each graph, including repeated cells. Gene-only views
share the graphs. `tiles.to_anndata()` returns independent copies.

Graphs live in host RAM even when counts are backed or on the GPU. Prefer
sparse neighbor graphs because dense pairwise matrices grow quadratically
with the number of cells. Changes made after opening a store stay in memory.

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
`AnnTileLoader` accepts views that select genes and leave the cell axis intact. Use `X.read` for cell subsets.

## Training from a store

**For GPU training, open with `mode="backed"` or pass a path.** The native GPU
loader builds a Bitcomp representation for fast block decoding. Opening with
`mode="gpu"` first keeps a separate copy of the Zstandard frames on the GPU
for arbitrary access. Both allocations then occupy GPU memory.

For repeated CPU training or analysis, use `anntile.open(path, mode="cpu")`
to keep compressed frames in host RAM. Native CPU loaders can borrow compatible
frames. A GPU loader still builds its own representation on the device.

To keep the store backed between training runs, open it with `mode="backed"`.
A native CPU loader with `mode="cpu"` loads the chunks it needs into RAM for
its own use. It leaves the original store backed. Use `tiles = tiles.to_memory()`
if you want a CPU copy for later analysis.

Pass all options after the store by keyword. The loader requires `batch_size=`.
This example uses a store written with the default 32 cells per block.

```python
tiles = anntile.open(path, mode="backed")
with anntile.AnnTileLoader(tiles, mode="gpu", batch_size=512, shuffle=True) as loader:
    for counts, covariates in loader:
        train_step(counts, covariates)
```

Each loop over the loader starts a new epoch. Choose a batch size that is a
multiple of the block size. The last batch can be short. Clone a batch if you
need it after the next step, because the loader reuses its buffers.
Take and use CUDA batches on a single stream by default.

| Goal | What to use |
| --- | --- |
| Read specific cells in a particular order | `tiles[cells, genes].X.read()` |
| Train on the same genes across stores | `AnnTileLoader(stores, genes=names, batch_size=512, shuffle=True)` |
| Reuse loaded counts across loaders | `AnnTileDataset(tiles)` |
| Train on the GPU with counts held in host RAM | `mode='cpu'` with the default CUDA device |
| Train on the CPU from disk | `mode='backed', device='cpu'` |

Leave `backend` and `reader` on `'auto'` for ordinary training. The mode selects
where counts are held for block reads. The device selects where batches arrive.
Standalone loaders and datasets default to `mode="gpu"` and `device="cuda"`.
These defaults do not check whether your data and model fit together in GPU memory.
For CPU-only training, pass `mode="cpu", device="cpu"`.
By default, `shuffle=False` preserves source order and can require indexed
reads when cells were shuffled at write time.

## Training on a shared panel

For stores with different gene orders, pass the names in the order the network expects.
A gene-only view uses the same mapping. Neither form rewrites the store.

```python
genes = first_store.var_names.intersection(second_store.var_names, sort=False)
stores = [first_store, second_store]
with anntile.AnnTileLoader(stores, genes=genes, batch_size=512, shuffle=True) as loader:
    counts, covariates = next(iter(loader))
    train_step(counts, covariates)

views = [store[:, genes] for store in stores]
with anntile.AnnTileLoader(views, batch_size=512, shuffle=True) as loader:
    counts, covariates = next(iter(loader))
    train_step(counts, covariates)
```

Use `genes=` with a name, list, mask, or slice, or pass `n_genes=` for the first genes in the input's public order.
Omitting both uses every column. Training requires distinct physical columns and matching gene names in
the same order across stores. Use positions when labels repeat. Use a unique index for name lookup.

For block loading with `backend='auto'`, all three modes prefer native panel reads.
GPU mode reads through the last requested physical gene block and packs only the selected
genes on the device. CPU and backed modes request chunks that overlap selected tiles.
A shared chunk can include other genes. CPU mode reuses resident storage when available
or caches the requested chunks in RAM. Backed mode reads them per batch.

For non-prefix panels without native support, or with `reader='zstandard'`, GPU mode
uses Triton and the host modes use Python. Python caches selected sparse counts in CPU
mode and reads selected tiles on demand in backed mode.

## Reusing loaded counts

Pass a store directly to `AnnTileLoader` for a single training run. The loader owns the storage
and releases it when you close the loader. To try several batch sizes without loading the counts
again, create one `AnnTileDataset` and pass it to each loader in turn.

```python
with anntile.AnnTileDataset(tiles, mode='cpu', device='cpu') as dataset:
    for size in (256, 512):
        with anntile.AnnTileLoader(dataset, batch_size=size, shuffle=True) as loader:
            for counts, covariates in loader:
                train_step(counts, covariates)
```

Choose the genes, covariates, storage mode, and output device on the dataset. Each loader has
its own batch buffers and epoch counter. Close it before opening another loader on the same
dataset or closing the dataset. This also applies when you stop an epoch early.

## Training on the first genes

Keep the original files available and unchanged for backed and GPU training.
With the current native CPU library, CPU training can use a CPU-resident
store or gene view directly, even after the files move.

`AnnTileLoader` gives batches of float32 counts for training, on the GPU or the CPU. It reads one store or
several stores as one AnnData. An unshuffled loader that needs to restore source order reads
from the opened store. A directly constructed loader skips preloading those stores.
A supplied dataset keeps its existing storage.

For block reads, there are three modes. In `mode='gpu'` the compressed tiles are held on the GPU and
each batch is decoded there, which is the fastest mode when the tiles fit in GPU memory. In `mode='cpu'` the
compressed chunks are held in host RAM. In `mode='backed'` each batch is read from the store's files, so only the
indexes are held. The example below needs a store of at least 2000 genes.

```python
import torch
import anntile

tiles = anntile.open('cells.anntile', mode='backed')
codes = torch.as_tensor(tiles.obs['batch'].astype('category').cat.codes.to_numpy(), dtype=torch.long)
covariates = torch.nn.functional.one_hot(codes).float()
model = torch.nn.Linear(2000 + covariates.shape[1], 10).cuda()
optimizer = torch.optim.Adam(model.parameters())

with anntile.AnnTileLoader(tiles, n_genes=2000, batch_size=1024, mode='gpu', covariates=covariates,
                           shuffle=True, output='joined') as loader:
    for epoch in range(10):
        for batch in loader:  # Each loop over the loader is the next epoch, in a new order
            loss = model(torch.log1p(batch)).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
```

A few rules keep the loader fast:

- A batch is valid only until the next one is taken, because its buffer is then reused. Use it in one training step,
  or `.clone()` it to keep it.
- Take and use CUDA batches on the same stream. If another stream consumes a batch, make it wait for
  the stream that took the batch before reading it. Synchronize the other stream before advancing or closing the loader.
- Set `batch_size` to a positive multiple of the store's cells per block.
- By default, each epoch returns every cell in source order across stores, including the final incomplete batch.
  The writer usually shuffles cells before storing them. Pass `shuffle=True` to shuffle blocks each epoch and
  `drop_last=True` to skip the final incomplete batch across all stores.
- Covariates have one row per cell, in the order of `tiles.obs`, as in the example.
- Each loop over the loader starts the next epoch. To resume after a restart, call `loader.set_epoch(e)` with the
  epoch to resume at before the next loop.

### How partial blocks become minibatches

With 32 cells per storage block, a batch of 512 cells uses 16 blocks. Only the last batch can be short.
The loader combines stores before applying `drop_last`, so stores with 513 and 511 cells give two full
batches. With `shuffle=False`, the loader keeps source order across that boundary.

The loader reads each store's partial final block once with the Python reader. It caches the selected
counts and covariates on the output device. With `shuffle=True`, each epoch shuffles whole blocks,
including blocks assembled from cached rows. Cells in a block usually stay together.

For example, 827 cells give 25 full blocks and 27 leftover rows. The loader can swap the 27 cached
rows with 27 cells from a randomly chosen block. The block still holds 32 cells, including five of
its original cells. The displaced rows finish the epoch. The two batch sizes stay at 512 and 315
(nine blocks plus 27 rows). The random draw can also leave the cached rows at the end. Every cell
has the same chance of being skipped if you set `drop_last=True`.

The swap happens in memory. To fill a fixed-size read request, the native reader may read extra
blocks for a short request. The loader discards those extra rows before returning the batch.

## Platforms

The wheels for Linux x86_64 and aarch64 include anntile's native libraries, which make the batches. Other platforms
get a pure-Python wheel. `mode='gpu'` needs an NVIDIA GPU of compute capability 8.0 or newer. Every mode that delivers
batches to a GPU needs a CUDA 12 driver, version 525.60 or newer. The native GPU backend in the CUDA 12.8 wheels
compiles code at first use on GPUs newer than compute capability 9.0. Those GPUs need driver 570.26 or newer
for that backend. On aarch64, such as Grace Hopper, the loader needs torch 2.6 or newer. Elsewhere it needs
torch 2.3 or newer.

The native and Python backends in GPU mode use NVIDIA's nvCOMP library. The Linux `[torch]` extra installs
nvCOMP separately from NVIDIA's packages under NVIDIA's license.

In `mode='gpu'`, `backend='triton'` makes the batches with Triton, which comes with torch on Linux. It needs torch 2.3
or newer on x86_64 and torch 2.7 or newer on aarch64. It holds the tiles in a bit-packed format of its own, which
takes less GPU memory than the native library's and needs neither nvCOMP nor the native GPU library. Triton builds a
small launcher with the host's C compiler at first use, so it also needs a C compiler and Python's headers. Where
anntile's native CPU library is installed, it still reads the stores through it, which is faster. The `reader`
option applies to `backend='triton'`: with `reader='zstandard'` it reads the stores with the package's own reader
instead. For whole blocks, the other backends use their own reader. Check `loader.reader` for the whole-block reader.

A physical prefix contains the first genes on disk in their stored order in every store.
The first genes in public order can instead form a scattered panel when the writer
packed another panel first.

For physical prefixes, `backend='auto'` tries native first. GPU mode falls back to Triton and then
Python. Backed mode falls back to Python. CPU mode requires native support. The loader
warns when automatic selection falls back to Python for a physical prefix.

For other panels, the fallback is Triton on GPU and Python in CPU and backed modes.
`loader.backend` reports the configured block backend. Indexed reads that restore source
order bypass that backend and issue a separate warning.

## Licence

anntile is free software, licensed under the GNU Lesser General Public License, version 3 or (at your option) any
later version (LGPL-3.0-or-later). The LGPL builds on the GNU General Public License, version 3; [LICENSE](LICENSE)
holds both texts. The Linux wheels include the zstd library under its BSD licence and NVIDIA's CUDA runtime under
NVIDIA's licence. Both licences ship in the wheel next to the native libraries.

## Developer reference for custom loaders and model integrations

Use these methods to coordinate several readers or place predictions in source order.

### Selecting rows for prediction

`tiles.X.preferred_read_order(rows)` returns a permutation of request positions.
Read `rows[order]` in batches and place each prediction at its corresponding
position in `order`. Repeated requests occupy separate positions. Skip reordering
when the computation depends on input order.

For full inputs, `AnnTile.inference_loader_for_stores` accepts one or more
stores, the model's gene names, encoded covariates, batch size, storage mode,
and output device. It returns a context manager or `None` when indexed reads
are needed. The caller owns the prediction function.

### Restoring results to source order

For independent per-cell calculations, `map_batches` places predictions directly
into one result in source order. The loader can read whole blocks even when the
store was shuffled during writing.

```python
with anntile.AnnTileLoader(tiles, mode='backed', device='cpu', batch_size=512) as loader:
    totals = loader.map_batches(lambda counts, covariates: counts.sum(dim=1))
```

Use the defaults `shuffle=False` and `drop_last=False`. The callback runs without
gradients and returns a NumPy array or torch tensor with one row per cell.
The loader infers the result shape, dtype, and device from the first prediction.
With `output='joined'` or `output='dict'`, the callback takes a single batch.

Use ordinary iteration when results depend on batch membership or processing order.
Finish mapping before iterating over the same loader again or closing it.

### Reading a planned block order

Use `tiles.block_size(shuffle=True)` to ask whether the reader can shuffle whole blocks.
It returns a width for randomly packed stores and their gene-only views. It returns
`None` for cell subsets or potentially correlated orders. With `shuffle=False`, a
width means that sequential blocks already follow public row order. Otherwise,
unshuffled loading uses indexed reads to restore that order.

For a single store, use `dataset.iter_blocks([2, 0, 1], blocks_per_read=2)` to read
three physical blocks in that order. Block IDs are zero-based and must be distinct.
Each result holds counts and optional covariates for one block, including only real
cells in a short final block. You can keep these tensors after advancing the iterator.
Pass `output='joined'` to receive one owned tensor per block with covariates after counts.
The read width controls prefetch grouping, independent of training batch size.
Exhaust the iterator or call its `close()` method before reusing the dataset.
For arbitrary cell indices or repeats, use `tiles.X.read()`.
