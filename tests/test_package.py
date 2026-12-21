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

# Tests of the package as installed: its version, the core package without torch, the [torch] extra's markers, and,
# in a pure-Python build, the loader's python backend and the native backend's error naming the fixes.

import importlib.metadata
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from conftest import IS_NATIVE_BUILD, SMALL, source_adata
from packaging.requirements import Requirement

import anntile

def test_version_is_the_installed_version():
    assert anntile.__version__ == importlib.metadata.version("anntile")

@pytest.mark.parametrize('name', ['AnnTileLoader', 'AnnTileDataset'])
def test_the_core_package_imports_without_torch(name):
    # None in sys.modules makes importing torch fail, as when it is not installed
    code = ("import sys; sys.modules['torch'] = None; import anntile; print(anntile.__version__ != '')\n"
            f"try:\n    anntile.{name}\nexcept ImportError as err:\n    print(err)")
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True).stdout.splitlines()
    assert out == ['True', 'AnnTileLoader needs torch: uv pip install "anntile[torch]"']

@pytest.mark.parametrize('platform, machine, python, n_nvcomp, n_setuptools', [
    ('linux', 'x86_64', '3.12', 2, 1), ('linux', 'aarch64', '3.12', 2, 1), ('darwin', 'arm64', '3.12', 0, 1),
    ('win32', 'AMD64', '3.12', 0, 1), ('linux', 'x86_64', '3.11', 2, 0)])
def test_the_torch_extra_gives_one_torch_line_per_platform(platform, machine, python, n_nvcomp, n_setuptools):
    pyproject = tomllib.loads((Path(__file__).resolve().parents[1] / 'pyproject.toml').read_text())
    environment = dict(sys_platform=platform, platform_machine=machine, python_version=python, extra='torch')
    chosen = [Requirement(line) for line in pyproject['project']['optional-dependencies']['torch']]
    chosen = [r for r in chosen if r.marker is None or r.marker.evaluate(environment)]
    torch_lines = [r for r in chosen if r.name == 'torch']
    assert len(torch_lines) == 1
    assert str(torch_lines[0].specifier) == ('>=2.6' if (platform, machine) == ('linux', 'aarch64') else '>=2.3')
    assert len([r for r in chosen if r.name.startswith('nvidia-')]) == n_nvcomp
    assert len([r for r in chosen if r.name == 'setuptools']) == n_setuptools

@pytest.mark.skipif(IS_NATIVE_BUILD, reason='a native build has the library')
def test_a_pure_python_build_loads_backed_batches_with_the_python_backend(tmp_path):
    pytest.importorskip('torch')
    anntile.write(source_adata(), tmp_path / 'store', **SMALL)
    settings = dict(tiles=tmp_path / 'store', n_genes=10, batch_size=2 * SMALL['cell_block'], device='cpu')
    with pytest.raises(RuntimeError, match="wheel for Linux.*backend='python'"):
        anntile.AnnTileLoader(**settings, mode='backed', backend='native')
    with pytest.warns(UserWarning, match="backend='auto' chose the slow pure-Python backend"):
        loader = anntile.AnnTileLoader(**settings, mode='backed')
    with loader:
        assert loader.backend == 'python' and sum(1 for _ in loader) == len(loader)
