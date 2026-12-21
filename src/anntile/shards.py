"""
Read inner chunks of a store's sharded X arrays straight from their shard files.

Going through zarr-python reopens a shard file and rereads its index on every read, which costs a file-system round
trip each time. This reader reads each shard index once, coalesces chunks stored next to each other into one read,
and decompresses each read's chunks in one zstandard batch call, which runs outside the GIL so reads on several
threads decompress in parallel. It reads the layout docs/format.md specifies (and spec.validate_format checks):
the shard index at the end of each shard file as little-endian (offset, nbytes) uint64 pairs then a crc32c checksum,
and inner chunks stored as little-endian bytes then zstd.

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
import threading
from contextlib import nullcontext

import numpy as np
import zstandard

MISSING = np.iinfo(np.uint64).max  # Offset and length in a shard index of a chunk that is not stored (all zeros)
INDEX_CHECKSUM_BYTES = 4  # The crc32c after a shard index
INDEX_ENTRY_BYTES = 16  # One (offset, nbytes) uint64 pair per inner chunk
# zstandard builds linked to a system libzstd lack the batch call the reader decompresses with
HAS_BATCH_DECODE = hasattr(zstandard.ZstdDecompressor, 'multi_decompress_to_buffer')

class ShardReader:
    """Read inner chunks of one sharded X array of a store, by their coordinates in the array's chunk grid."""

    def __init__(self, array):
        meta = array.metadata.to_dict()
        conf = meta['codecs'][0]['configuration']
        self.dtype = np.dtype(array.dtype).newbyteorder('<')  # Chunks are stored little-endian
        # Zarr calls both shapes chunk_shape. The codec describes one compressed chunk,
        # while the outer grid describes one shard file. Both shapes count array elements.
        self.chunk_shape = tuple(conf['chunk_shape'])
        shard_shape = tuple(meta['chunk_grid']['configuration']['chunk_shape'])
        # Divide along each axis to get the grid of chunk slots in one shard.
        # For example, a (4, 128) shard of (1, 32) chunks has (4, 4) slots.
        self.chunks_per_shard = tuple(s // c for s, c in zip(shard_shape, self.chunk_shape))
        # Count shard files along each axis, rounding up with -(-n // size) so a partial
        # edge shard has a coordinate even when only a few of its slots are used.
        self.grid = tuple(-(-n // size) for n, size in zip(array.shape, shard_shape))
        self._payloads = None
        self.path = os.path.join(array.store.root, array.path)
        check_zstandard()
        self._indexes = {}
        self._lock = threading.Lock()

    def to_memory(self, mode, coords=None):
        """Keep compressed frames on the requested device and their indexes in RAM."""
        if mode == 'gpu':
            import torch

        result = copy.copy(self)
        result._payloads = {}
        result._indexes = {}
        if coords is None:
            shards = ((shard, None) for shard in np.ndindex(self.grid))
        else:
            shards = self._requests_by_shard(coords).items()
        for shard, items in shards:
            index = self._shard_index(shard)
            if index is None:
                continue
            if items is None:
                ids = np.flatnonzero(index[:, 0] != MISSING)
            else:
                ids = np.unique([i for i, _ in items])
                ids = ids[index[ids, 0] != MISSING]
            if not len(ids):
                continue
            payload, packed = self._load_frames(shard, index, ids, whole=items is None)
            result._indexes[shard] = packed
            result._payloads[shard] = torch.from_numpy(payload).cuda() if mode == 'gpu' else payload
        return result

    def _load_frames(self, shard, index, ids, *, whole):
        """Reuse file offsets when reading the whole payload costs no extra space."""
        if whole and self._payloads is None:
            offsets, sizes = index[ids].T
            end = int((offsets + sizes).max())
            if end == sizes.sum():
                with self._open_shard(shard) as source:
                    payload = np.fromfile(source, dtype=np.uint8, count=end)
                if len(payload) != end:
                    raise_damaged_shard(self.shard_file(shard))
                return payload, index

        # Repack only the requested frames, in file order, without decoding.
        ids = ids[np.argsort(index[ids, 0])]
        offsets, sizes = index[ids].T
        starts = np.r_[0, np.flatnonzero(offsets[1:] != offsets[:-1] + sizes[:-1]) + 1]
        payload = np.empty(int(sizes.sum()), dtype=np.uint8)
        packed = np.full_like(index, MISSING)
        packed[ids, 0] = np.cumsum(sizes) - sizes
        packed[ids, 1] = sizes
        with self._open_shard(shard) as source:
            for i, j in zip(starts, [*starts[1:], len(ids)]):
                start = int(offsets[i])
                length = int(offsets[j - 1] + sizes[j - 1]) - start
                dest = int(packed[ids[i], 0])
                raw = self._read_bytes(source, start, length)
                payload[dest:dest + length] = np.frombuffer(raw, dtype=np.uint8)
        return payload, packed

    def _open_shard(self, shard):
        if self._payloads is None:
            return open(self.shard_file(shard), 'rb')
        return nullcontext(self._payloads[shard])

    def _read_bytes(self, source, start, length):
        if self._payloads is None:
            raw = os.pread(source.fileno(), length, start)
        else:
            raw = source[start:start + length]
            if not isinstance(raw, np.ndarray):
                raw = raw.cpu().numpy()
        if len(raw) != length:
            raise_damaged_shard(self.path)
        return raw

    def read_chunks(self, coords):
        """
        Return the decoded items of the inner chunks at these chunk-grid coordinates, flat, in the order asked.

        A chunk that is not stored comes back as None (all zeros). Chunks stored next to each other in a shard file
        are read with one read call.
        """
        out = [None] * len(coords)
        runs, positions = [], []
        for shard, items in self._requests_by_shard(coords).items():
            index = self._shard_index(shard)
            if index is None:
                continue
            stored = sorted((int(index[i, 0]), int(index[i, 1]), n) for i, n in items if index[i, 0] != MISSING)
            with self._open_shard(shard) as source:
                for run in contiguous_runs(stored):
                    runs.append(self._read_run(source, run))
                    positions.extend(n for _, _, n in run)
        for n, values in zip(positions, self._decode(runs, len(positions))):
            out[n] = values
        return out

    def _decode(self, runs, n_chunks):
        """Return the decoded items of every chunk of these runs, in order."""
        if not runs:
            return []
        # A decompressor serves one thread at a time, so each call makes its own
        decompressor = zstandard.ZstdDecompressor()
        # One batch call for the whole read, outside the GIL. It sizes each output from its frame's header, which the
        # writer's frames record. (A damaged header recording size 0 can abort the process here; stores the writer
        # makes never hold one, since every inner chunk is stored whole.)
        try:
            decoded = decompressor.multi_decompress_to_buffer(zstandard.BufferWithSegmentsCollection(*runs), threads=1)
        except ValueError as error:
            if 'decompressed size' not in str(error):
                raise
            raise ValueError(f"a chunk under {self.path} does not record its decompressed size: the store is damaged "
                             f"or was not written by anntile.write ({error}); write it again with anntile.write"
                             ) from error
        return [np.frombuffer(decoded[i], dtype=self.dtype) for i in range(n_chunks)]

    def _requests_by_shard(self, coords):
        """Group the requested chunks by shard, as (index of the chunk in its shard, position in the request)."""
        requests = {}
        for n, coord in enumerate(coords):
            # Coordinates here count chunks. Division locates the shard and the remainder
            # locates the chunk inside it. Flatten the local coordinates in row-major order
            # to find the corresponding (offset, length) pair in the shard index.
            shard = tuple(int(c) // k for c, k in zip(coord, self.chunks_per_shard))
            inner = int(np.ravel_multi_index(tuple(int(c) % k for c, k in zip(coord, self.chunks_per_shard)),
                                             self.chunks_per_shard))
            requests.setdefault(shard, []).append((inner, n))
        return requests

    def shard_file(self, shard):
        """Return the path of a shard's file, from its coordinates in the shard grid."""
        return os.path.join(self.path, 'c', *map(str, shard))

    def _shard_index(self, shard):
        """Return a shard's (offset, nbytes) per inner chunk, read once; None if the shard file is missing."""
        if self._payloads is not None:
            return self._indexes.get(shard)
        with self._lock:
            if shard in self._indexes:
                return self._indexes[shard]
        path = self.shard_file(shard)
        index = None
        if os.path.exists(path):
            # Even an edge shard reserves an index entry for every slot. The index ends
            # just before the checksum, so its starting byte depends only on the file size
            # and the number of slots, regardless of how well the chunks compressed.
            n_inner = int(np.prod(self.chunks_per_shard))
            index_bytes = n_inner * INDEX_ENTRY_BYTES
            with open(path, 'rb') as f:
                size = os.fstat(f.fileno()).st_size
                if size < index_bytes + INDEX_CHECKSUM_BYTES:
                    raise_damaged_shard(path)
                raw = os.pread(f.fileno(), index_bytes, size - index_bytes - INDEX_CHECKSUM_BYTES)
            if len(raw) != index_bytes:
                raise_damaged_shard(path)
            index = np.frombuffer(raw, dtype='<u8').reshape(n_inner, 2)
            limit = size - index_bytes - INDEX_CHECKSUM_BYTES
            offsets, lengths = index[index[:, 0] != MISSING].T
            if np.any(offsets > limit) or np.any(lengths > limit - offsets):
                raise_damaged_shard(path)
        with self._lock:
            self._indexes[shard] = index
        return index

    def _read_run(self, source, run):
        """Read a run of adjacent stored chunks with one read; return its compressed frames, unsplit."""
        start = run[0][0]
        length = run[-1][0] + run[-1][1] - start
        raw = self._read_bytes(source, start, length)
        # Each frame's (offset in the read, size), as the batch call takes them
        segments = np.array([(offset - start, nbytes) for offset, nbytes, _ in run], dtype='<u8')
        return zstandard.BufferWithSegments(raw, segments.tobytes())

def check_zstandard():
    """Raise ImportError, naming the fix, unless the installed zstandard has the batch call the reader uses."""
    if not HAS_BATCH_DECODE:
        raise ImportError("the installed zstandard has no batch API (ZstdDecompressor.multi_decompress_to_buffer), "
                          "which anntile needs to read stores; install zstandard's PyPI wheel, for example with "
                          "'uv pip install --force-reinstall zstandard' or 'pip install --force-reinstall zstandard'")

def contiguous_runs(stored):
    """Split (offset, nbytes, request position) triples, sorted by offset, into runs adjacent in the file."""
    runs = []
    for item in stored:
        if runs and runs[-1][-1][0] + runs[-1][-1][1] == item[0]:
            runs[-1].append(item)
        else:
            runs.append([item])
    return runs

def raise_damaged_shard(path):
    """Raise the ValueError for a shard file shorter than its index says (a damaged or truncated store)."""
    raise ValueError(f"a shard file under {path} is shorter than its index says: the store is damaged; write it "
                     "again with anntile.write")
