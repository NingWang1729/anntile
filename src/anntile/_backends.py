"""Select a block backend and its storage reader before loading counts.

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

import warnings

import torch

from anntile import _native

MODES = ('gpu', 'cpu', 'backed')
# Non-prefix panels have one alternative to native per mode. Unlike prefixes,
# they support Python on CPU but require Triton for a portable GPU decoder.
PANEL_FALLBACK = {'gpu': 'triton', 'cpu': 'python', 'backed': 'python'}

def check_device(device, mode):
    """Return device as a torch device, raising for devices the mode cannot deliver batches to."""
    if torch.version.hip is not None:
        raise NotImplementedError("AnnTileLoader runs on CUDA; ROCm builds of torch are not supported")
    try:
        device = torch.device(device)
    except (RuntimeError, TypeError):
        raise ValueError(f"device must be a torch device such as 'cuda' or 'cpu', got {device!r}") from None
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            fix = "" if mode == 'gpu' else f"; mode='{mode}' can deliver batches with device='cpu'"
            raise ValueError(f"device {str(device)!r} needs a CUDA device and torch with CUDA{fix}")
        index = device.index if device.index is not None else torch.cuda.current_device()
        if index >= torch.cuda.device_count():
            raise ValueError(f"device {str(device)!r} is not one of this machine's {torch.cuda.device_count()} GPUs")
        return torch.device('cuda', index)
    if device.type != 'cpu' or mode == 'gpu':
        raise ValueError(f"mode='{mode}' delivers batches to a CUDA device{'' if mode == 'gpu' else ' or the CPU'}, "
                         f"got device {str(device)!r}")
    return device

def select_backend(requested, mode, device, reader, *, panel):
    """Return the block backend and its reader. Triton resolves its reader when loading."""
    if panel:
        backend = panel_backend(requested, mode, device, reader)
    else:
        backend = choose_backend(requested, mode, device)
        warn_if_python_chosen(requested, backend, mode)
    check_reader(reader, backend, mode, panel=panel)
    return backend, BACKEND_READERS.get(backend)

def panel_backend(requested, mode, device, reader):
    """Prefer native panel support unless the caller explicitly asks for the Python reader."""
    fallback = PANEL_FALLBACK[mode]
    if requested == 'native' or (requested == 'auto' and reader != 'zstandard'):
        try:
            check_native(mode, device, panel=True)
            return 'native'
        except _native.NativeLibraryMissing:
            if requested == 'native':
                raise
    if requested not in ('auto', fallback):
        raise ValueError(f"non-prefix genes in mode={mode!r} require backend='native', {fallback!r}, or 'auto'")
    if fallback == "triton":
        from anntile._triton_source import KernelUnavailable

        try:
            check_triton(mode, device)
        except (ImportError, KernelUnavailable) as error:
            if requested != "auto":
                raise
            raise BackendUnavailable(str(error)) from error
    return fallback

class BackendUnavailable(RuntimeError):
    """No backend can serve this mode with the installed dependencies."""

def choose_backend(requested, mode, device):
    """
    Return the backend that makes the batches: the requested one, or with 'auto' the first that works here, in the
    order of BACKEND_CHECKS. A requested backend that cannot run raises its reason, naming the fix.
    """
    if requested != 'auto':
        BACKEND_CHECKS[requested](mode, device)
        return requested

    from anntile._triton_source import KernelUnavailable

    errors = []
    for name, check in BACKEND_CHECKS.items():
        try:
            check(mode, device)
            return name
        except (_native.NativeLibraryMissing, KernelUnavailable, ImportError, NotImplementedError) as err:
            errors.append(f"{name}: {err}")
    raise BackendUnavailable(f"no backend can make mode='{mode}' batches here ({'; '.join(errors)})")

def check_native(mode, device, *, panel=False):
    """
    Raise NativeLibraryMissing, naming the fixes (the other backends among them where they run), unless the native
    library this mode needs loads.
    """
    others = {'gpu': "; or pass backend='triton', or backend='python' (slow)",
              'backed': "; or pass backend='python' (slow)"}
    if panel:
        alternative = PANEL_FALLBACK[mode]
        others[mode] = f"; or pass backend={alternative!r}" + (" (slow)" if alternative == 'python' else "")
    try:
        lib = _native.gpu_library() if mode == 'gpu' else _native.cpu_library()
        if panel and not hasattr(lib, 'anntile_store_open_panel'):
            raise _native.NativeLibraryMissing("install a newer anntile library for gene panels")
        if mode != 'gpu' and device.type == 'cuda' and not lib.anntile_has_cuda():
            raise _native.NativeLibraryMissing(
                "this anntile library was built without CUDA, so batches cannot be copied to a GPU: install "
                "anntile's wheel for Linux x86_64 or aarch64, build anntile with a CUDA toolkit, or pass device='cpu'")
    except _native.NativeLibraryMissing as err:
        raise _native.NativeLibraryMissing(f"{err}{others.get(mode, '')}") from None

def check_python(mode, device):
    """
    Raise, naming the fix, unless the python backend makes this mode's batches here: NotImplementedError for a mode
    it does not make, ImportError for mode='gpu' without nvCOMP's Python package.
    """
    if mode not in PYTHON_MODES:
        raise NotImplementedError(f"backend='python' makes batches in mode {' and '.join(PYTHON_MODES)} only, got "
                                  f"mode='{mode}': pass mode='backed', or mode='gpu' on a CUDA device")
    if mode == 'gpu':
        from anntile._python_gpu import nvcomp_module

        nvcomp_module()

def check_triton(mode, device):
    """
    Raise, naming the fix, unless the triton backend makes this mode's batches here: NotImplementedError for a mode
    it does not make, ImportError without a usable Triton, RuntimeError if Triton cannot build its kernel.
    """
    if mode != 'gpu':
        raise NotImplementedError(f"backend='triton' makes batches in mode gpu only, got mode='{mode}': pass "
                                  "backend='native' (or backend='python' in mode='backed')")
    from anntile._triton_source import check_kernel_build, check_triton_imports

    check_triton_imports()
    check_kernel_build(device)

# The modes the python backend makes batches in
PYTHON_MODES = ('gpu', 'backed')

# Each backend's check that it can run here, in the order 'auto' tries them: native first, as it made training steps
# faster than triton on an A100 GPU; then triton, the portable choice where anntile's native libraries cannot run
BACKEND_CHECKS = {'native': check_native, 'triton': check_triton, 'python': check_python}
BACKENDS = ('auto', *BACKEND_CHECKS)

READERS = ('auto', 'native', 'zstandard')
# The reader each backend but triton reads the stores through (triton reads through any)
BACKEND_READERS = {'native': 'native', 'python': 'zstandard'}
# The modes each backend makes batches in
BACKEND_MODES = {'triton': ('gpu',), 'native': MODES, 'python': PYTHON_MODES}

def check_reader(reader, backend, mode, *, panel=False):
    """
    Raise, naming the fix, unless this backend reads the stores through this reader here: ValueError for a reader the
    backend does not read through, NativeLibraryMissing for the triton backend's native reader without the library.
    """
    if backend == 'triton':
        if reader == 'native':
            from anntile._triton_tiles import check_native_reader

            check_native_reader()
        return
    own = BACKEND_READERS[backend]
    if reader not in ('auto', own):
        others = [f"backend='{name}'" for name in backends_reading(reader, mode, panel)]
        raise ValueError(f"backend='{backend}' reads the stores with reader='{own}', got reader='{reader}': pass "
                         f"reader='auto'" + (f", or {' or '.join(others)}" if others else ""))

def backends_reading(reader, mode, panel=False):
    """Return the backends that make this mode's batches reading the stores through this reader."""
    if panel and reader == 'zstandard':
        return [PANEL_FALLBACK[mode]]
    # Triton has no reader of its own: it reads through any
    return [name for name, modes in BACKEND_MODES.items()
            if mode in modes and (name not in BACKEND_READERS or BACKEND_READERS[name] == reader)]

def warn_if_python_chosen(requested, backend, mode):
    """Warn that 'auto' fell back to the slow python backend, naming the fix."""
    if requested == 'auto' and backend == 'python':
        if mode == 'gpu':
            why = ("neither the native library nor Triton can run here (pass backend='native' or backend='triton' to "
                   "see why); install anntile's wheel for Linux x86_64 or aarch64, torch with Triton on Linux, or "
                   "build anntile from source")
        else:
            why = ("the native library cannot run here (pass backend='native' to see why); install anntile's wheel "
                   "for Linux x86_64 or aarch64, or build anntile from source")
        warnings.warn(f"backend='auto' chose the slow pure-Python backend: {why}", stacklevel=4)

def warn_if_threads_unused(threads, mode, backend):
    """Warn that threads given in mode='gpu' or to the python backend have no effect."""
    if threads is not None and (mode == 'gpu' or backend == 'python'):
        where = "with backend='python'" if backend == 'python' else "in mode='gpu'"
        warnings.warn(f"threads has no effect {where}: one thread makes the batches", stacklevel=3)
