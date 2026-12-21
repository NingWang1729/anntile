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

# Tests of the format check: a store this anntile reads passes; anything else raises a ValueError that names the fix

import json

import numpy as np
import pytest
import zarr
from zarr.codecs import BytesCodec, ZstdCodec

from anntile import spec

def description(**changes):
    """Return a valid store description with some entries changed."""
    attrs = spec.store_attrs(shape=(10, 5), cell_block=4, gene_block=2, shard_cells=8, chunk_entries=16, nnz=3,
                             cell_order={'kind': 'file'}, gene_order={'kind': 'file'}, covariates=['batch'])
    attrs.update(changes)
    return attrs

def make_group(path, attrs, skip=(), dtypes=None, sharded=True):
    """
    Return a zarr group holding attrs and the X arrays of description(), all zeros, as the format lays them out.

    skip leaves arrays out; dtypes changes their dtypes; sharded=False writes the streams unsharded.
    """
    group = zarr.open_group(path, mode='w')
    if attrs is not None:
        group.attrs[spec.ATTRS_KEY] = attrs
    dtypes = {**spec.X_ARRAY_DTYPES, **(dtypes or {})}
    codecs = dict(serializer=BytesCodec(endian='little'), compressors=[ZstdCodec(level=3, checksum=False)])

    # 10 cells x 5 genes in tiles of 4 x 2: 3 cell blocks and 3 gene blocks; one chunk of 16 entries per block
    layouts = dict(indices=((48,), (16,), (32,)), data=((48,), (16,), (32,)), nnz=((3, 5), (1, 2), (2, 6)))
    for name, (shape, chunks, shards) in layouts.items():
        if name not in skip:
            group.create_array(f'X/{name}', shape=shape, dtype=dtypes[name], chunks=chunks,
                               shards=shards if sharded or name == 'nnz' else None, **codecs)
    if 'tile_offsets' not in skip:
        group.create_array('X/tile_offsets', shape=(3, 4), dtype=dtypes['tile_offsets'])
    return zarr.open_group(path, mode='r')

def test_a_complete_store_passes(tmp_path):
    spec.validate_format(make_group(tmp_path / 's', description()))

def test_a_newer_minor_version_passes(tmp_path):
    # Minor versions only add entries an older reader ignores
    spec.validate_format(make_group(tmp_path / 's', description(format_version=[1, 7], added_later=True)))

def test_a_group_without_the_description_is_not_a_store(tmp_path):
    with pytest.raises(ValueError, match='from the source'):
        spec.validate_format(make_group(tmp_path / 's', None))

@pytest.mark.parametrize('version,fix', [([2, 0], r'upgrade anntile \(uv pip install -U anntile\)'),
                                         ([0, 3], 'write it again'), ('1.0', 'write it again'),
                                         (None, 'write it again'), ([True, 0], 'write it again'),
                                         ([1, -1], 'write it again')])
def test_an_unreadable_version_names_the_fix(tmp_path, version, fix):
    with pytest.raises(ValueError, match=fix):
        spec.validate_format(make_group(tmp_path / 's', description(format_version=version)))

def test_a_missing_description_entry_names_it(tmp_path):
    attrs = description()
    del attrs['chunk_entries']
    with pytest.raises(ValueError, match='chunk_entries'):
        spec.validate_format(make_group(tmp_path / 's', attrs))

def test_another_tile_layout_is_refused(tmp_path):
    with pytest.raises(ValueError, match='write it again'):
        spec.validate_format(make_group(tmp_path / 's', description(encoding='csr')))

@pytest.mark.parametrize('name', sorted(spec.X_ARRAY_DTYPES))
def test_a_missing_x_array_names_it(tmp_path, name):
    with pytest.raises(ValueError, match=f'X/{name}'):
        spec.validate_format(make_group(tmp_path / 's', description(), skip=[name]))

def test_an_x_array_of_another_dtype_names_it(tmp_path):
    with pytest.raises(ValueError, match='X/nnz'):
        spec.validate_format(make_group(tmp_path / 's', description(), dtypes=dict(nnz='uint16')))

def test_the_description_survives_the_round_trip_through_zarr(tmp_path):
    # Sizes often come from numpy; the description must still be plain JSON
    attrs = spec.store_attrs(shape=(np.int64(10), np.int64(5)), cell_block=4, gene_block=2, shard_cells=8,
                             chunk_entries=16, nnz=np.int64(3), cell_order={'kind': 'file'},
                             gene_order={'kind': 'file'}, covariates=('batch',))
    stored = make_group(tmp_path / 's', attrs).attrs[spec.ATTRS_KEY]
    assert stored['format_version'] == list(spec.FORMAT_VERSION)
    assert stored['shape'] == [10, 5] and stored['nnz'] == 3 and stored['covariates'] == ['batch']
    assert stored['written_by'].startswith('anntile ')

def test_a_description_that_is_not_a_mapping_is_damaged(tmp_path):
    with pytest.raises(ValueError, match='write it again'):
        spec.validate_format(make_group(tmp_path / 's', 'csc'))

@pytest.mark.parametrize('changes', [dict(cell_block=256), dict(cell_block=0),
                                       dict(gene_block=True), dict(shard_cells=6)], ids=str)
def test_impossible_tile_settings_are_damaged(tmp_path, changes):
    with pytest.raises(ValueError, match='tile settings'):
        spec.validate_format(make_group(tmp_path / 's', description(**changes)))

def test_an_x_array_that_does_not_fit_the_shape_is_damaged(tmp_path):
    with pytest.raises(ValueError, match='X/nnz'):
        spec.validate_format(make_group(tmp_path / 's', description(shape=[20, 5])))

def test_an_x_group_in_place_of_an_array_is_damaged(tmp_path):
    group = make_group(tmp_path / 't', description(), skip=['data'])
    zarr.open_group(tmp_path / 't', mode='a').create_group('X/data')
    with pytest.raises(ValueError, match='X/data'):
        spec.validate_format(group)

def test_unsharded_streams_are_refused(tmp_path):
    # Native readers parse shard files directly, so a stream without the sharding codec cannot be read
    with pytest.raises(ValueError, match='X/indices'):
        spec.validate_format(make_group(tmp_path / 's', description(), sharded=False))

@pytest.mark.parametrize('shape', [None, [10], [True, 5], [10.0, 5], [10, 0], [10, 1.5]])
def test_invalid_shape_names_the_field(tmp_path, shape):
    with pytest.raises(ValueError, match='invalid shape'):
        spec.validate_format(make_group(tmp_path / 's', description(shape=shape)))

@pytest.mark.parametrize('name, change', [('indices', 'separator'), ('indices', 'encoding'),
                                           ('data', 'index endian'),
                                           ('nnz', 'shard shape'), ('data', 'fill value')])
def test_layouts_incompatible_with_direct_reads_are_rejected(tmp_path, name, change):
    path = tmp_path / 's'
    make_group(path, description())
    # Change only the on-disk metadata. Each variant is valid Zarr but breaks a direct reader assumption.
    metadata = path / 'X' / name / 'zarr.json'
    layout = json.loads(metadata.read_text())
    if change == 'separator':
        layout['chunk_key_encoding']['configuration']['separator'] = '.'
    elif change == 'encoding':
        layout['chunk_key_encoding'] = dict(name='v2', configuration=dict(separator='/'))
    elif change == 'index endian':
        layout['codecs'][0]['configuration']['index_codecs'][0]['configuration']['endian'] = 'big'
    elif change == 'shard shape':
        layout['chunk_grid']['configuration']['chunk_shape'] = [1, 6]
    else:
        layout['fill_value'] = 1
    metadata.write_text(json.dumps(layout))
    with pytest.raises(ValueError, match=f'X/{name}'):
        spec.validate_format(zarr.open_group(path, mode='r'))

@pytest.mark.parametrize('indices, data', [(48, 32), (47, 47)])
def test_streams_must_have_equal_lengths_in_whole_chunks(tmp_path, indices, data):
    path = tmp_path / 's'
    make_group(path, description())
    group = zarr.open_group(path, mode='a')
    group['X/indices'].resize((indices,))
    group['X/data'].resize((data,))
    with pytest.raises(ValueError, match='stream'):
        spec.validate_format(group)
