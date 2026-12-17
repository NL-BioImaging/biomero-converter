"""Incucyte archives (synthetic) with channels of different data types: 8-bit phase contrast, 16-bit fluorescence."""
import numpy as np
from pathlib import Path
import pytest
import tifffile

from biomero_converter.converter import convert
from biomero_converter.helper import create_source

SHAPE = (64, 80)
PIXELS = {
    'C2': np.linspace(0, 793, 64 * 80).reshape(SHAPE).astype('uint16'),
    'Ph': np.linspace(0, 255, 64 * 80).reshape(SHAPE).astype('uint8'),
}


def _create_archive(folder, pixels_per_time):
    for time, pixels in pixels_per_time.items():
        plate_folder = folder / 'EssenFiles' / 'ScanData' / '2601' / '05' / time / '1234'
        plate_folder.mkdir(parents=True)
        for channel, data in pixels.items():
            tifffile.imwrite(plate_folder / f'A1-1-{channel}.tif', data)
    filename = folder / 'test.icarch'
    filename.write_text('')
    return str(filename)


@pytest.fixture(params=[False, True], ids=['sorted', 'reversed'])
def file_order(request, monkeypatch):
    # the order in which files are listed depends on the file system: fixed here, both ways
    glob = Path.glob
    monkeypatch.setattr(Path, 'glob', lambda self, *args, **kwargs: iter(
        sorted(glob(self, *args, **kwargs), reverse=request.param)))


def _check(source):
    assert source.get_dtype() == np.uint16
    assert source.get_significant_bits() == 16
    data = source.get_data('tczyx', well_id='A1', field_id=source.get_fields()[0])
    assert data.dtype == np.uint16
    return data


def test_data_type_holds_all_channels(tmp_path, file_order):
    source = create_source(_create_archive(tmp_path / 'archive', {'0000': PIXELS}))
    source.init_metadata()
    data = _check(source)
    np.testing.assert_array_equal(data[0, 0, 0], PIXELS['C2'])
    np.testing.assert_array_equal(data[0, 1, 0], PIXELS['Ph'])


def test_channel_missing_at_first_time_point(tmp_path, file_order):
    source = create_source(_create_archive(tmp_path / 'archive', {'0000': {'Ph': PIXELS['Ph']}, '0400': PIXELS}))
    source.init_metadata()
    data = _check(source)
    assert not data[0, 0].any()
    np.testing.assert_array_equal(data[1, 0, 0], PIXELS['C2'])


def test_image_not_fitting_the_data_type_is_refused(tmp_path):
    # an image of a wider type than the others of its channel: an error, never wrapped values
    pixels = {'0000': {'C2': PIXELS['Ph']}, '0400': {'C2': PIXELS['C2']}}
    source = create_source(_create_archive(tmp_path / 'archive', pixels))
    source.init_metadata()
    with pytest.raises(ValueError, match='uint16'):
        source.get_data('tczyx', well_id='A1', field_id=source.get_fields()[0])


def test_convert_to_ome_tiff(tmp_path, file_order):
    convert(_create_archive(tmp_path / 'archive', {'0000': PIXELS}), str(tmp_path / 'out'),
            output_format='ometiff', max_attempts=1)
    filename, = (tmp_path / 'out').rglob('*.ome.tiff')
    with tifffile.TiffFile(filename) as tif:
        for page, data in zip(tif.pages, PIXELS.values(), strict=True):
            np.testing.assert_array_equal(page.asarray(), data)
