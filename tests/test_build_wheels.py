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

# Tests of tools/build_wheels.sh's checks, which run before anything is built: the output folder, a Python, a CUDA
# 12.8 toolkit, auditwheel, and readelf are required, optional folders must exist, the output folder must lie outside
# the source tree, and anything else names the usage. The builds themselves run in the release containers.

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / 'tools' / 'build_wheels.sh'
SETTINGS = ('CUDA_HOME', 'PYTHON', 'WHEELHOUSE', 'ZSTD_SOURCE_DIR')
BASH = shutil.which('bash')  # Found here: the tests give the script a PATH without it
PYTHON = dict(PYTHON=sys.executable)

def run(*arguments, **environment):
    """Return the script's exit code and error output, with its settings only as given."""
    env = {k: v for k, v in os.environ.items() if k not in SETTINGS} | environment
    done = subprocess.run([BASH, str(SCRIPT), *arguments], capture_output=True, text=True, env=env)
    return done.returncode, done.stderr

def write_executable(path, text):
    """Write an executable shell script at path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'#!/bin/sh\n{text}\n')
    path.chmod(0o755)

def fake_toolkit(folder, release):
    """Return a folder whose bin/nvcc reports this CUDA release."""
    write_executable(folder / 'bin' / 'nvcc', f'echo "Cuda compilation tools, release {release}, V{release}.0"')
    return str(folder)

def tool_path(folder, tools=('auditwheel', 'readelf', 'cmake')):
    """
    Return a PATH of only folder, holding failing stand-ins for these build tools and links to the system's realpath,
    mktemp, dirname, and ls.
    """
    folder.mkdir(parents=True)
    for tool in tools:
        write_executable(folder / tool, 'exit 1')
    # The commands the checks call besides bash's builtins
    for command in ('realpath', 'mktemp', 'dirname', 'ls'):
        os.symlink(shutil.which(command), folder / command)
    return str(folder)

@pytest.mark.parametrize('arguments, environment, message', [
    ((), {}, 'usage: tools/build_wheels.sh <output folder>'),
    (('out', '--all', 'extra'), {}, 'usage: tools/build_wheels.sh <output folder>'),
    (('--all',), {}, 'the output folder comes first'),
    (('out', '--everything'), {}, 'unknown option --everything'),
    (('out',), {'PYTHON': '/nonexistent/python'}, 'run inside a manylinux_2_28 image, or set PYTHON'),
    (('out',), PYTHON, 'set CUDA_HOME to a CUDA 12.8 toolkit'),
    (('out',), PYTHON | {'CUDA_HOME': '/nonexistent/cuda'}, 'set CUDA_HOME to a CUDA 12.8 toolkit'),
    (('out',), PYTHON | {'CUDA_HOME': '12.9'}, 'set CUDA_HOME to a CUDA 12.8 toolkit'),
    (('out',), PYTHON | {'CUDA_HOME': '12.8', 'PATH': ()}, 'no auditwheel: run inside a manylinux_2_28 image'),
    (('out',), PYTHON | {'CUDA_HOME': '12.8', 'PATH': ('auditwheel',)}, 'no readelf: run inside'),
    (('out',), PYTHON | {'CUDA_HOME': '12.8', 'PATH': ('auditwheel', 'readelf')}, 'no cmake: run inside'),
    (('out',), PYTHON | {'CUDA_HOME': '12.8', 'ZSTD_SOURCE_DIR': '/nonexistent/zstd'}, 'ZSTD_SOURCE_DIR /nonexistent'),
    (('out',), PYTHON | {'CUDA_HOME': '12.8', 'WHEELHOUSE': '/nonexistent/wheels'}, 'WHEELHOUSE /nonexistent'),
])
def test_bad_settings_fail_before_building(tmp_path, arguments, environment, message):
    # A CUDA release stands for a fake toolkit of it, and a tuple of tools for a PATH with only those of the build's;
    # the build's tools otherwise come as failing stand-ins, so the checks pass outside the image
    environment = dict(environment)
    if environment.get('CUDA_HOME', '').startswith('12.'):
        environment['CUDA_HOME'] = fake_toolkit(tmp_path / 'cuda', environment['CUDA_HOME'])
    environment['PATH'] = tool_path(tmp_path / 'bin', environment.get('PATH', ('auditwheel', 'readelf', 'cmake')))
    arguments = tuple(str(tmp_path / a) if a == 'out' else a for a in arguments)
    code, error = run(*arguments, **environment)
    assert code != 0 and message in error
    assert not (tmp_path / 'out').exists()  # Nothing was made

def test_output_inside_the_source_tree_fails(tmp_path):
    environment = PYTHON | {'CUDA_HOME': fake_toolkit(tmp_path / 'cuda', '12.8'), 'PATH': tool_path(tmp_path / 'bin')}
    code, error = run(str(REPO / 'wheels_out'), **environment)
    assert code != 0 and 'put the output folder outside the source tree' in error
    assert not (REPO / 'wheels_out').exists()

def test_a_used_output_folder_fails(tmp_path):
    (tmp_path / 'out').mkdir()
    (tmp_path / 'out' / 'anntile-0.0.1-py3-none-any.whl').write_text('')  # An earlier build's file
    environment = PYTHON | {'CUDA_HOME': fake_toolkit(tmp_path / 'cuda', '12.8'), 'PATH': tool_path(tmp_path / 'bin')}
    code, error = run(str(tmp_path / 'out'), **environment)
    assert code != 0 and 'is not empty' in error

def test_an_output_file_fails(tmp_path):
    (tmp_path / 'out').write_text('')
    environment = PYTHON | {'CUDA_HOME': fake_toolkit(tmp_path / 'cuda', '12.8'), 'PATH': tool_path(tmp_path / 'bin')}
    code, error = run(str(tmp_path / 'out'), **environment)
    assert code != 0 and 'is not a folder' in error

def test_pure_python_configure_needs_no_compiler(tmp_path, monkeypatch):
    cmake = shutil.which('cmake')
    if not cmake:
        pytest.skip('CMake is unavailable')
    version = subprocess.check_output([cmake, '--version'], text=True).split()[2]
    if tuple(map(int, version.split('.')[:2])) < (3, 26):
        pytest.skip('AnnTile requires CMake 3.26 or later')
    monkeypatch.setenv('CC', str(tmp_path / 'missing-cc'))
    monkeypatch.setenv('CXX', str(tmp_path / 'missing-cxx'))
    subprocess.run([cmake, '-S', REPO, '-B', tmp_path / 'build', '-DANNTILE_NATIVE=OFF'], check=True)
