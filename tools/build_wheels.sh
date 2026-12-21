#!/bin/bash
# anntile: tiled storage of AnnData counts. Copyright (C) 2026 Ning Wang. Licensed under the GNU Lesser General Public
# License, version 3 or (at your option) any later version; see LICENSE.
#
# Build anntile's release files for this machine's architecture, inside a manylinux_2_28 container
# (quay.io/pypa/manylinux_2_28_x86_64 or _aarch64) with a CUDA 12.8 toolkit: the native wheel, holding the CPU and GPU
# libraries, and with --all also the pure-Python wheel and the sdist. Build each architecture natively: no emulation.
#
# Usage: tools/build_wheels.sh <output folder> [--all]
#
# Run it in a clean export of the release commit (git archive): the sdist holds every file of the tree that .gitignore
# does not exclude.
#
# Environment:
#   CUDA_HOME        the CUDA 12.8 toolkit (required): its nvcc takes the image's gcc 14, and the README's driver floor
#                    for GPUs newer than compute capability 9.0 is CUDA 12.8's
#   PYTHON           the Python that builds (default: the image's CPython 3.12)
#   WHEELHOUSE       a folder of wheels to install the build requirements from, without internet (default: the index);
#                    it then also needs their dependencies (packaging, pyproject_hooks, and pathspec), and it is what
#                    pins their versions; a release builds against nvCOMP's oldest supported wheel (6.1)
#   ZSTD_SOURCE_DIR  an unpacked zstd source release, without internet (default: CMake downloads and checks it)
#
# The build runs without isolation, so it uses the image's own cmake (3.26 or newer) and ninja. It installs with the
# venv's own pip, which works offline in any image.
set -euo pipefail

USAGE="usage: tools/build_wheels.sh <output folder> [--all]"
fail() {
    echo "Error: $1" >&2
    exit 2
}

# Print the one file in folder $1 matching pattern $2 (a release file with the expected tag), or fail
one() {
    local found=("$1"/$2)
    [ ${#found[@]} -eq 1 ] && [ -f "${found[0]}" ] || fail "expected one $2 in $1, found: ${found[*]}"
    echo "${found[0]}"
}

# Check every argument and tool before anything is made
[ $# -ge 1 ] && [ $# -le 2 ] || fail "$USAGE"
case $1 in -*) fail "the output folder comes first; $USAGE" ;; esac
ALL=${2:-}
[ -z "$ALL" ] || [ "$ALL" = --all ] || fail "unknown option $ALL; $USAGE"
PYTHON=${PYTHON:-/opt/python/cp312-cp312/bin/python}
[ -x "$PYTHON" ] || fail "no Python at $PYTHON: run inside a manylinux_2_28 image, or set PYTHON"
[ -n "${CUDA_HOME:-}" ] || fail "set CUDA_HOME to a CUDA 12.8 toolkit"
CUDA_HOME=$(realpath -m "$CUDA_HOME")
NVCC_VERSION=$("$CUDA_HOME/bin/nvcc" --version 2>/dev/null || true)
[[ $NVCC_VERSION == *"release 12.8,"* ]] ||
    fail "set CUDA_HOME to a CUDA 12.8 toolkit (no nvcc of release 12.8 in $CUDA_HOME)"
for tool in auditwheel readelf cmake; do
    command -v "$tool" >/dev/null || fail "no $tool: run inside a manylinux_2_28 image"
done
# Absolute paths: CMake resolves paths from its own build folder
for name in ZSTD_SOURCE_DIR WHEELHOUSE; do
    if [ -n "${!name:-}" ]; then
        [ -d "${!name}" ] || fail "$name ${!name} is not a folder"
        printf -v "$name" '%s' "$(realpath "${!name}")"
    fi
done
OUT=$(realpath -m "$1")
[ ! -e "$OUT" ] || [ -d "$OUT" ] || fail "the output folder $OUT is not a folder"
# An empty output folder holds only this build's files, so all of it can be uploaded
[ -z "$(ls -A "$OUT" 2>/dev/null)" ] || fail "the output folder $OUT is not empty"
REPO=$(realpath "$(dirname "$0")/..")
case $OUT/ in "$REPO"/*) fail "put the output folder outside the source tree, which the sdist holds" ;; esac
if [ -e "$REPO/.git" ]; then
    echo "Warning: $REPO is a git checkout: untracked files not in .gitignore enter the sdist" >&2
fi
ARCH=$(uname -m)
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

# The build requirements, nvCOMP's wheel among them: CMake finds nvCOMP in the building Python's site-packages
"$PYTHON" -m venv "$WORK/venv"
PIP=("$WORK/venv/bin/python" -m pip install -q)
if [ -n "${WHEELHOUSE:-}" ]; then
    PIP+=(--no-index --find-links "$WHEELHOUSE")
fi
"${PIP[@]}" "scikit-build-core>=0.11" "nvidia-libnvcomp-cu12>=6.1,<7" build
BUILD=("$WORK/venv/bin/python" -m pip wheel -q --no-build-isolation --no-deps)
if [ -n "${ZSTD_SOURCE_DIR:-}" ]; then
    BUILD+=(-C "cmake.define.ZSTD_SOURCE_DIR=$ZSTD_SOURCE_DIR")
fi

# The native wheel: ANNTILE_CUDA=ON fails the build unless both libraries are built
export CUDACXX="$CUDA_HOME/bin/nvcc" PATH="$CUDA_HOME/bin:$PATH"
ANNTILE_NATIVE=ON ANNTILE_CUDA=ON "${BUILD[@]}" -w "$WORK/raw" "$REPO"

# auditwheel gives the manylinux tag; nvCOMP comes from NVIDIA's wheel and the driver from the system, so neither is
# bundled
auditwheel repair --plat "manylinux_2_28_$ARCH" --exclude libnvcomp.so.6 --exclude libcuda.so.1 \
    -w "$WORK/repaired" "$WORK/raw"/anntile-*.whl
WHEEL=$(one "$WORK/repaired" "anntile-*-py3-none-*manylinux_2_28_$ARCH.whl")

# The wheel must hold both libraries and the notices of what they link statically, and no nvCOMP, driver, or other
# library auditwheel copied in; the GPU library must still find nvCOMP's wheel through its RPATH
"$WORK/venv/bin/python" - "$WHEEL" "$WORK/check" <<'PY'
import subprocess, sys, zipfile
wheel, folder = sys.argv[1:]
names = zipfile.ZipFile(wheel).namelist()
for name in ('anntile/_lib/libanntile_cpu.so', 'anntile/_lib/libanntile_gpu.so', 'anntile/_lib/LICENSE.zstd',
             'anntile/_lib/LICENSE.cudart'):
    if name not in names:
        sys.exit(f"{wheel} lacks {name}")
if any('libnvcomp' in n or 'libcuda.so' in n or n.startswith('anntile.libs/') for n in names):
    sys.exit(f"{wheel} bundles nvCOMP, the CUDA driver, or another shared library")
zipfile.ZipFile(wheel).extract('anntile/_lib/libanntile_gpu.so', folder)
dynamic = subprocess.run(['readelf', '-d', f'{folder}/anntile/_lib/libanntile_gpu.so'], capture_output=True,
                         text=True, check=True).stdout
if '$ORIGIN/../../nvidia/libnvcomp/lib64' not in dynamic:
    sys.exit(f"{wheel}'s GPU library lost its RPATH to nvCOMP's wheel")
PY
FILES=("$WHEEL")

# The pure-Python wheel, for other platforms, and the sdist, for building from source
if [ "$ALL" = --all ]; then
    ANNTILE_NATIVE=OFF "${BUILD[@]}" -w "$WORK/any" "$REPO"
    ANY=$(one "$WORK/any" "anntile-*-py3-none-any.whl")
    "$WORK/venv/bin/python" -c "import sys, zipfile
if any(n.endswith('.so') for n in zipfile.ZipFile(sys.argv[1]).namelist()):
    sys.exit(sys.argv[1] + ' holds a shared library')" "$ANY"
    "$WORK/venv/bin/python" -m build -q --sdist --no-isolation -o "$WORK/sdist" "$REPO"
    SDIST=$(one "$WORK/sdist" "anntile-*.tar.gz")
    FILES+=("$ANY" "$SDIST")
fi
mkdir -p "$OUT"
cp "${FILES[@]}" "$OUT/"
for f in "${FILES[@]}"; do
    echo "built $(basename "$f")"
done
