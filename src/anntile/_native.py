"""
Load anntile's native library and call its C interface (csrc/anntile_native.h) through ctypes.

The library links neither Python nor torch: Python hands it plain pointers to buffers it owns. ctypes releases the
GIL for every call, so native work never blocks other Python threads. Every function returns a status code, turned
into an exception here with the message the library kept for the calling thread.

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

import ctypes
import functools
import importlib
from pathlib import Path

# Where the build installs the libraries (CMakeLists.txt)
LIB_DIR = Path(__file__).resolve().parent / '_lib'
CPU_LIBRARY = 'libanntile_cpu.so'
GPU_LIBRARY = 'libanntile_gpu.so'

# Status codes of anntile_native.h and the exception each becomes: arguments and damaged stores are bad input,
# unreadable files, CUDA errors, and other failures happen during a run
OK, BAD_ARGUMENT, DAMAGED_STORE, IO, INTERNAL, CUDA_ERROR = range(6)
ERROR_TYPES = {BAD_ARGUMENT: ValueError, DAMAGED_STORE: ValueError, IO: RuntimeError, INTERNAL: RuntimeError,
               CUDA_ERROR: RuntimeError}

# The store arrays, numbered as in anntile_native.h
ARRAYS = dict(indices=0, data=1, nnz=2)

class NativeLibraryMissing(RuntimeError):
    """anntile's native library is not installed or cannot be loaded on this machine."""

class ArrayDesc(ctypes.Structure):
    """anntile_array_desc: one sharded X array's chunk grid and shard files."""
    _fields_ = [('ndim', ctypes.c_int32), ('chunks_per_shard', ctypes.c_int64 * 2),
                ('shard_grid', ctypes.c_int64 * 2), ('chunk_bytes', ctypes.c_int64),
                ('shard_paths', ctypes.POINTER(ctypes.c_char_p))]

class ResidentShard(ctypes.Structure):
    """Compressed bytes and a packed index with one offset and size per chunk."""
    _fields_ = [('payload', ctypes.c_void_p), ('size', ctypes.c_uint64),
                ('index', ctypes.c_void_p), ('entries', ctypes.c_uint64)]

class StoreDesc(ctypes.Structure):
    """anntile_store_desc: a store's sharded X arrays, its tile offsets, and the blocks the library reads."""
    _fields_ = [('arrays', ArrayDesc * 3), ('tile_offsets', ctypes.POINTER(ctypes.c_int64)),
                ('n_cell_blocks', ctypes.c_int64), ('n_gene_blocks', ctypes.c_int64), ('cell_block', ctypes.c_int64),
                ('gene_block', ctypes.c_int64), ('chunk_entries', ctypes.c_int64), ('n_genes', ctypes.c_int64),
                ('blocks_read', ctypes.c_int64), ('gene_blocks_read', ctypes.c_int64)]

class CpuProducerDesc(ctypes.Structure):
    """anntile_cpu_producer_desc: the stores, batches, covariates, threads, and ring (host or device) of a producer."""
    _fields_ = [('n_stores', ctypes.c_int64), ('stores', ctypes.POINTER(ctypes.c_void_p)), ('n_genes', ctypes.c_int64),
                ('blocks_per_batch', ctypes.c_int64), ('n_batches', ctypes.c_int64),
                ('block_ids', ctypes.POINTER(ctypes.c_int64)), ('covariates', ctypes.POINTER(ctypes.c_float)),
                ('n_covariates', ctypes.c_int64), ('threads', ctypes.c_int64), ('n_slots', ctypes.c_int64),
                ('host_slots', ctypes.POINTER(ctypes.c_void_p)), ('device', ctypes.c_int32),
                ('device_slots', ctypes.POINTER(ctypes.c_void_p))]

class ProducerStats(ctypes.Structure):
    """anntile_producer_stats: a producer's counters since its start."""
    _fields_ = [('batches', ctypes.c_int64), ('consumer_waits', ctypes.c_int64), ('bytes_read', ctypes.c_int64),
                ('preads', ctypes.c_int64), ('consumer_wait_s', ctypes.c_double), ('cpu_s', ctypes.c_double)]

class GpuTilesDesc(ctypes.Structure):
    """anntile_gpu_tiles_desc: the stores, genes, device, and load threads of GPU tiles."""
    _fields_ = [('n_stores', ctypes.c_int64), ('stores', ctypes.POINTER(ctypes.c_void_p)), ('n_genes', ctypes.c_int64),
                ('device', ctypes.c_int32), ('threads', ctypes.c_int64)]

class GpuTilesSizes(ctypes.Structure):
    """anntile_gpu_tiles_sizes: read blocks, each kind's chunk bytes, and the per-gene count bytes of GPU tiles."""
    _fields_ = [('n_blocks', ctypes.c_int64), ('chunk_bytes', ctypes.c_int64 * 2), ('nnz_bytes', ctypes.c_int64)]

class GpuProducerDesc(ctypes.Structure):
    """anntile_gpu_producer_desc: the tiles, batches, covariates, decode groups, and device ring of a GPU producer."""
    _fields_ = [('tiles', ctypes.c_void_p), ('nnz', ctypes.c_void_p), ('blocks_per_batch', ctypes.c_int64),
                ('n_batches', ctypes.c_int64), ('block_ids', ctypes.POINTER(ctypes.c_int64)),
                ('covariates', ctypes.c_void_p), ('n_covariates', ctypes.c_int64), ('decode_batches', ctypes.c_int64),
                ('n_slots', ctypes.c_int64), ('slots', ctypes.POINTER(ctypes.c_void_p))]

# anntile_alloc_fn: (context, bytes, pinned, keep) -> address
ALLOC_FN = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32)

# Result and argument types of the libraries' functions: both have the store's, each its own
_i64, _ptr = ctypes.c_int64, ctypes.c_void_p
STORE_FUNCTIONS = dict(
    anntile_last_error=(ctypes.c_char_p, []),
    anntile_build_id=(ctypes.c_char_p, []),
    anntile_store_open=(ctypes.c_int, [ctypes.POINTER(StoreDesc), _i64, ctypes.POINTER(_ptr)]),
    anntile_store_open_panel=(ctypes.c_int, [ctypes.POINTER(StoreDesc), _i64, _ptr, _i64, ctypes.POINTER(_ptr)]),
    anntile_store_open_resident=(ctypes.c_int, [ctypes.POINTER(StoreDesc), ctypes.POINTER(ResidentShard),
                                               _i64, _ptr, _i64, ctypes.POINTER(_ptr)]),
    anntile_store_free=(None, [_ptr]),
    anntile_store_plan_cpu_hold=(ctypes.c_int, [_ptr, ctypes.POINTER(_i64)]),
    anntile_store_plan_hold=(ctypes.c_int, [_ptr, ctypes.POINTER(_i64)]),
    anntile_store_hold=(ctypes.c_int, [_ptr, _i64]),
    anntile_store_sizes=(ctypes.c_int, [_ptr, ctypes.POINTER(_i64), ctypes.POINTER(_i64)]),
    anntile_store_read_chunks=(ctypes.c_int, [_ptr, ctypes.c_int32, _i64, _ptr, _ptr, _i64]),
)
CPU_FUNCTIONS = dict(
    anntile_cpu_producer_start=(ctypes.c_int, [ctypes.POINTER(CpuProducerDesc), ctypes.POINTER(_ptr)]),
    anntile_cpu_producer_next=(ctypes.c_int, [_ptr, _ptr, ctypes.POINTER(_i64)]),
    anntile_has_cuda=(ctypes.c_int, []),
    anntile_cpu_producer_stats=(ctypes.c_int, [_ptr, ctypes.POINTER(ProducerStats)]),
    anntile_cpu_producer_free=(None, [_ptr]),
)
GPU_FUNCTIONS = dict(
    anntile_gpu_tiles_open=(ctypes.c_int, [ctypes.POINTER(GpuTilesDesc), ctypes.POINTER(_ptr),
                                           ctypes.POINTER(GpuTilesSizes)]),
    anntile_gpu_tiles_lengths=(ctypes.c_int, [_ptr, _ptr]),
    anntile_gpu_tiles_load=(ctypes.c_int, [_ptr, _ptr, _ptr, ALLOC_FN, _ptr]),
    anntile_gpu_tiles_held_bytes=(ctypes.c_int, [_ptr, ctypes.POINTER(_i64)]),
    anntile_gpu_tiles_decode=(ctypes.c_int, [_ptr, _i64, _ptr, _ptr, _ptr, _ptr, ALLOC_FN, _ptr]),
    anntile_gpu_tiles_free=(None, [_ptr]),
    anntile_gpu_producer_start=(ctypes.c_int, [ctypes.POINTER(GpuProducerDesc), ctypes.POINTER(_ptr), ALLOC_FN, _ptr]),
    anntile_gpu_producer_next=(ctypes.c_int, [_ptr, _ptr, ctypes.POINTER(_i64)]),
    anntile_gpu_producer_stats=(ctypes.c_int, [_ptr, ctypes.POINTER(ProducerStats)]),
    anntile_gpu_producer_free=(None, [_ptr]),
)

@functools.cache
def cpu_library():
    """
    Return the CPU library, loaded once, with its functions' types declared.

    :raises NativeLibraryMissing: naming the fix, if the library is not installed or cannot be loaded.
    """
    try:
        lib = ctypes.CDLL(str(LIB_DIR / CPU_LIBRARY))
    except OSError as err:
        raise NativeLibraryMissing(
            f"anntile's native library could not be loaded ({err}): install anntile's wheel for Linux x86_64 or "
            "aarch64, or build anntile from source with a C++17 compiler") from None
    return declared(lib, STORE_FUNCTIONS | CPU_FUNCTIONS)

@functools.cache
def gpu_library():
    """
    Return the GPU library, loaded once after nvCOMP (NVIDIA's loader, from the nvidia-libnvcomp-cu12 wheel).

    :raises NativeLibraryMissing: naming the fix, if nvCOMP or the library is not installed or cannot be loaded.
    """
    try:
        libnvcomp = importlib.import_module('nvidia.libnvcomp')
        libnvcomp.load_library()
    except (ImportError, OSError) as err:
        raise NativeLibraryMissing(f"GPU tiles need nvCOMP, which could not be loaded ({err}): uv pip install "
                                   '"anntile[torch]"') from None
    try:
        lib = ctypes.CDLL(str(LIB_DIR / GPU_LIBRARY))
    except OSError as err:
        raise NativeLibraryMissing(
            f"anntile's GPU library could not be loaded ({err}): install anntile's wheel for Linux x86_64 or aarch64, "
            "or build anntile from source with a CUDA toolkit and nvidia-libnvcomp-cu12 installed") from None
    return declared(lib, STORE_FUNCTIONS | GPU_FUNCTIONS)

def declared(lib, functions):
    """Return lib with these functions' result and argument types declared."""
    for name, (result, arguments) in functions.items():
        if name in ("anntile_store_open_panel", "anntile_store_plan_cpu_hold", "anntile_store_open_resident") and not hasattr(lib, name):
            continue  # Older libraries support prefixes or full panel holds.
        function = getattr(lib, name)
        function.restype, function.argtypes = result, arguments
    return lib

def call(lib, name, *arguments):
    """Call a library function; raise the exception its status code stands for, with the library's message."""
    status = getattr(lib, name)(*arguments)
    if status != OK:
        raise ERROR_TYPES.get(status, RuntimeError)(lib.anntile_last_error().decode())

def build_id(lib=None):
    """Return the hash of the native sources a library (the CPU library if None) was built from (CMakeLists.txt)."""
    return (lib if lib is not None else cpu_library()).anntile_build_id().decode()
