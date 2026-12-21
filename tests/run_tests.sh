#!/bin/bash
# anntile: tiled storage of AnnData counts. Copyright (C) 2026 Ning Wang. Licensed under the GNU Lesser General Public
# License, version 3 or (at your option) any later version; see LICENSE.
#
# Run the unit tests in the active Python environment. Install this tree first, not in editable mode, so that the
# native library is rebuilt from its sources: uv pip install '.[test]'. The tests stop at once if the installed library
# was built from other sources. ANNTILE_NATIVE=OFF tests a pure-Python install (built with the same setting).
#
# Usage: bash tests/run_tests.sh [extra pytest arguments]
set -euo pipefail

# Fail early with install instructions if the active environment has no pytest
if ! python -c "import pytest" 2>/dev/null; then
    echo "Error: pytest is not installed for $(command -v python). Install this tree with the test extra: uv pip install '.[test]'" >&2
    exit 1
fi

# No core dumps from crashes in native code (numba); they can fill a disk
ulimit -c 0

# Run from the repository root
cd "$(dirname "$(realpath "$0")")/.."
python -m pytest tests/ "$@"
