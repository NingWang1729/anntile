"""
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

# Tests of what only the triton GPU source does (test_gpu_producer.py runs it through every source test): batches stay
# right when an epoch brings another ring or batch size, which its CUDA graphs were not captured for; and each check
# it runs names the fix: Triton that does not import, a torch or Triton too old for it, and a C compiler Triton cannot
# build its launcher with, or another failure of Triton or of a command it runs at that first launch (any other
# error, such as CUDA's, passes unchanged). A reload drops the graphs of the old held arrays, and closing the source
# closes its last epoch. The module imports without Triton. None of them needs the native library.

import subprocess
import sys

import numpy as np
import pytest
from conftest import SMALL, needs_triton, source_adata

import anntile
from anntile import _triton_source
from anntile._cpu_producer import DeviceRing
from anntile._triton_source import TritonGpuSource

try:
    import torch
except ImportError:
    torch = None
needs_gpu = pytest.mark.skipif(torch is None or not torch.cuda.is_available(), reason='needs torch with a CUDA GPU')

def test_the_module_imports_without_triton():
    code = "import sys; sys.modules['triton'] = None; import anntile._triton_source; print('ok')"
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True).stdout
    assert out.split() == ['ok']

@pytest.mark.parametrize('torch_version, triton_version, machine, match', [
    ('2.6.0+cu126', '3.2.0', 'aarch64', r'torch 2\.7 or later on aarch64'),
    ('2.2.2+cu121', '2.2.0', 'x86_64', r'torch 2\.3 or later on x86_64'),
    ('2.3.1+cu121', '2.2.0', 'x86_64', r'Triton 2\.3 or later'),
])
def test_a_torch_or_triton_too_old_names_the_upgrade(torch_version, triton_version, machine, match):
    with pytest.raises(ImportError, match=match + r".*backend='native'"):
        _triton_source.check_versions(torch_version, triton_version, machine)

@pytest.mark.parametrize('torch_version, triton_version, machine', [
    ('2.7.1+cu128', '3.3.1', 'aarch64'), ('2.3.1+cu121', '2.3.1', 'x86_64'), ('2.16.0', '3.9.0', 'x86_64'),
    ('2.7.0a0+git1234', '3.0.0.post1', 'aarch64')])
def test_supported_torch_and_triton_pass(torch_version, triton_version, machine):
    _triton_source.check_versions(torch_version, triton_version, machine)

def write_small(path):
    anntile.write(source_adata(), path, **SMALL)
    return anntile.open(path).X._matrix

def expected(matrix, ids, n_genes):
    """Return the reader's rows of each batch's blocks."""
    C = matrix.cell_block
    return [matrix.read((np.asarray(b)[:, None] * C + np.arange(C)).ravel(), np.arange(n_genes)).toarray()
            for b in ids]

@needs_triton
@needs_gpu
def test_an_epoch_on_another_ring_or_batch_size_gives_its_batches(tmp_path):
    matrix = write_small(tmp_path / 's')
    source = TritonGpuSource([matrix], 37, 'cuda')
    source.load()
    for k, n_slots in ((2, 3), (2, 2), (3, 2)):
        ids = np.random.default_rng(k + n_slots).integers(0, 18, (7, k))
        ring = DeviceRing(n_slots, k * matrix.cell_block, 37, 'cuda', staged=False)
        got = [b.cpu().numpy().copy() for b in source.start_epoch(ids, ring)]
        for g, e in zip(got, expected(matrix, ids, 37), strict=True):
            np.testing.assert_array_equal(g, e)
    source.close()

@needs_triton
@needs_gpu
def test_a_reload_gives_the_same_batches_on_the_same_ring(tmp_path):
    matrix = write_small(tmp_path / 's')
    source = TritonGpuSource([matrix], 37, 'cuda')
    ring = DeviceRing(3, 2 * matrix.cell_block, 37, 'cuda', staged=False)
    ids = np.random.default_rng(0).integers(0, 18, (5, 2))
    for _ in range(2):
        source.load()  # The second load replaces the held arrays the first epoch's graphs read
        got = [b.cpu().numpy().copy() for b in source.start_epoch(ids, ring)]
        for g, e in zip(got, expected(matrix, ids, 37), strict=True):
            np.testing.assert_array_equal(g, e)
    source.close()

@needs_triton
@needs_gpu
def test_without_triton_the_source_names_the_fix(tmp_path, monkeypatch):
    matrix = write_small(tmp_path / 's')
    monkeypatch.setitem(sys.modules, 'triton', None)  # As when Triton is not installed
    with pytest.raises(ImportError, match=r"needs Triton.*torch 2\.3 or later.*2\.7 on aarch64.*backend='native'"):
        TritonGpuSource([matrix], 37, 'cuda')

@needs_triton
@needs_gpu
@pytest.mark.parametrize('failure', [
    RuntimeError("Failed to find C compiler. Please specify via CC environment variable."),
    subprocess.CalledProcessError(1, ['/usr/bin/gcc', 'main.c', '-shared', '-o', 'launcher.so'])])
def test_a_launcher_build_failure_names_a_c_compiler(tmp_path, monkeypatch, failure):
    _triton_source.check_kernel_build('cuda')  # The real first launch builds here

    def failed_build(device):
        raise failure

    monkeypatch.setattr('anntile._triton_tiles.launch_dummy', failed_build)
    with pytest.raises(RuntimeError, match=r"could not build its kernel launcher.*C compiler.*backend='native'"):
        _triton_source.check_kernel_build('cuda')
    # The source runs the check at creation, before loading anything
    with pytest.raises(RuntimeError, match=r"could not build its kernel launcher"):
        TritonGpuSource([write_small(tmp_path / 's')], 37, 'cuda')

@needs_triton
@needs_gpu
def test_other_errors_of_the_first_launch_pass_unchanged(monkeypatch):
    def out_of_memory(device):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr('anntile._triton_tiles.launch_dummy', out_of_memory)
    with pytest.raises(torch.cuda.OutOfMemoryError, match='CUDA out of memory'):
        _triton_source.check_kernel_build('cuda')


@needs_triton
@needs_gpu
def test_a_triton_error_of_the_first_launch_names_backend_native(monkeypatch):
    class PTXASError(Exception):  # As Triton raises when its ptxas cannot compile for this GPU
        __module__ = 'triton.runtime.errors'

    def failed_ptxas(device):
        raise PTXASError('ptxas fatal: Value sm_200 is not defined for option gpu-name')

    monkeypatch.setattr('anntile._triton_tiles.launch_dummy', failed_ptxas)
    with pytest.raises(RuntimeError, match=r"cannot compile or run its kernel here \(PTXASError.*backend='native'"):
        _triton_source.check_kernel_build('cuda')

    # A failing command other than the launcher's build is not the C compiler's failure, but Triton's
    def failed_ldconfig(device):
        raise subprocess.CalledProcessError(1, ['/sbin/ldconfig', '-p'])

    monkeypatch.setattr('anntile._triton_tiles.launch_dummy', failed_ldconfig)
    with pytest.raises(RuntimeError, match=r"cannot compile or run its kernel here \(CalledProcessError.*'native'"):
        _triton_source.check_kernel_build('cuda')

@needs_triton
@needs_gpu
def test_closing_the_source_closes_its_open_epoch(tmp_path):
    matrix = write_small(tmp_path / 's')
    source = TritonGpuSource([matrix], 37, 'cuda')
    source.load()
    ids = np.arange(12).reshape(6, 2)
    epoch = source.start_epoch(ids, DeviceRing(3, 2 * matrix.cell_block, 37, 'cuda', staged=False))
    np.testing.assert_array_equal(next(epoch).cpu().numpy(), expected(matrix, ids[:1], 37)[0])
    source.close()
    # Its graphs would read the freed held arrays: the epoch raises instead
    with pytest.raises(ValueError, match='closed'):
        next(epoch)
