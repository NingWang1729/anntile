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

from importlib.metadata import version

from anntile.store import AnnTile, open
from anntile.writer import write

__version__ = version("anntile")

def __getattr__(name):
    # Import torch only when a training class is requested.
    if name in ('AnnTileDataset', 'AnnTileLoader'):
        from anntile import loader

        return getattr(loader, name)
    raise AttributeError(f"module 'anntile' has no attribute {name!r}")

def __dir__():
    # dir(anntile) and tab completion list the lazy exports too
    return sorted(list(globals()) + ['AnnTileDataset', 'AnnTileLoader'])
