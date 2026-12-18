import glob
import json
import logging
import numpy as np
import os
import pytest
import sys
import tempfile


from biomero_converter.converter import init_logging, _convert, get_leica_selections
from biomero_converter.helper import LEICA_EXTENSIONS, create_source, get_incucyte_plates
from biomero_converter.Timer import Timer
from biomero_converter.util import print_dict, print_hbytes


# converts real files from C:/Project/slides: slow, so only run on request (pytest -m integration)
@pytest.mark.integration
@pytest.mark.timeout(600)
class TestConvert:
    filenames = ['DB/CellsSmall/experiment.db',
                 'isyntax/small.isyntax',
                 '3DHistech/sample4.mrxs',
                 'tiff/EM04573_01small.ome.tif',
                 'incucyte/20251111_morphology_XW_small/20251111_morphology_XW_small.icarch',
                 'Leica/lif/3dtiny.lif']
    # small files only: whole-slide images (iSyntax, MIRAX) take 5-40+ min per format
    filenames = ['DB/CellsSmall/experiment.db',
                 'incucyte/20251111_morphology_XW_small/20251111_morphology_XW_small.icarch',
                 'tiff/EM04573_01small.ome.tif',
                 'dicom/MRBRAIN.DCM',
                 'Leica/lif/3dtiny.lif',
                 # ImageXpress HCS.ai (https://zenodo.org/records/19694932, hcs-ai_minimal): wells, fields, z, t;
                 # Z stacks with and without projections; a montage acquisition (its single fields by default)
                 'imagexpress/hcs-ai_minimal/2w4s3t2c4z_binning4x4/test_data_20260302_143452',
                 'imagexpress/hcs-ai_minimal/1w1s1t2c4z_binning4x4_stack-and-MIP/test_data_20260302_141751/'
                 'test_data.mxprotocol',
                 'imagexpress/hcs-ai_minimal/1w1s1t2c4z_binning4x4_MIP-only/test_data_20260302_141908',
                 'imagexpress/hcs-ai_minimal/1w4s1t1c4z_binning4x4_tiled-L_montage-stitch-zstack/'
                 'test_data_20260316_145602',
                 # an experiment by its .jdce file: the montage
                 'imagexpress/hcs-ai_minimal/1w4s1t1c4z_binning4x4_tiled-L_montage-stitch-zstack/'
                 'test_data_20260316_145602/experiment_montage/'
                 '1w4s1t1c4z_binning4x4_tiled-L_montage-stitch-zstack_montage.jdce',
                 # the other cases of its hcs-ai_all-datasets: images that are not square, a channel of the first time
                 # point only, a cancelled acquisition, wells of unequal fields, and montages of different sizes
                 'imagexpress/hcs-ai_all-datasets/02_montage/1w4s1t1c1z_binning4x4_tiled-L_FOV576x288/'
                 'test_data_20260302_140409',
                 'imagexpress/hcs-ai_all-datasets/04_time/1w1s3t2c1z_binning4x4_mix_ever-timepoint_1st-timepoint/'
                 'test_data_20260302_143109',
                 'imagexpress/hcs-ai_all-datasets/04_time/2w4s3t2c4z_binning4x4_cancelled-acq/'
                 'test_data_20260302_143646',
                 'imagexpress/hcs-ai_all-datasets/05_regions/2wXs1t1c1z_binning4x4_different-rgns-per-well/'
                 'test_data_20260302_150526',
                 'imagexpress/hcs-ai_all-datasets/05_regions/1wXs1t1c1z_binning4x4_2regions-stitch/'
                 'test_data_20260302_150736/experiment_montage',
                 # single experiment folders (https://github.com/bioio-devs/bioio-imagexpress, its test resources)
                 'imagexpress/bioio/experiment_minimal',
                 'imagexpress/bioio/experiment_z_stack',
                 # plates converted from an IN Cell Analyzer, the Bio-Formats examples
                 # (https://downloads.openmicroscopy.org/images/JDCE/molecular-devices/Converted)
                 'imagexpress/ome/mini-actin_confocal_CDE',
                 'imagexpress/ome/5z5t_multiwell']

    # the test data folder: C:/Project/slides, or another (e.g. on Linux) by BIOMERO_TEST_SLIDES
    input_filenames = [os.environ.get('BIOMERO_TEST_SLIDES', 'C:/Project/slides') + '/' + filename
                       for filename in filenames]

    output_formats = ['omezarr06', 'omezarr05', 'omezarr04', 'ometiff']

    # source parameters per input file (by end of path)
    source_kwargs = {'Leica/lif/TestTileScan16bit.lif': {'position': 0}}   # tile scan with gaps: separate positions

    def get_source_kwargs(self, input_filename):
        return next((kwargs for end, kwargs in self.source_kwargs.items()
                     if input_filename.replace('\\', '/').endswith(end)), {})

    @pytest.mark.parametrize("input_filename", input_filenames)
    def test_source(self, input_filename, verbose=False, **kwargs):
        if not os.path.exists(input_filename):
            pytest.skip(f'test data not available: {input_filename}')
        init_logging('log/biomero_converter.log', verbose=True)
        source = create_source(input_filename, **self.get_source_kwargs(input_filename))
        metadata = source.init_metadata()
        if verbose:
            print('SOURCE METADATA')
            print(print_dict(metadata))
            print()
            if source.is_screen():
                print(source.print_well_matrix())
                print(source.print_timepoint_well_matrix())
            print(f'Total data size:    {print_hbytes(source.get_total_data_size())}')
        print(input_filename, 'ok')

    @pytest.mark.parametrize("input_filename", input_filenames)
    @pytest.mark.parametrize("output_format", output_formats)
    def test_convert(self, tmp_path, input_filename, output_format, alt_output_folder=None, show_progess=False, verbose=False, **kwargs):
        if not os.path.exists(input_filename):
            pytest.skip(f'test data not available: {input_filename}')
        init_logging('log/biomero_converter.log', verbose=True)
        source_kwargs = self.get_source_kwargs(input_filename)
        with Timer(f'convert {input_filename} to {output_format}'):
            output = _convert(input_filename, tmp_path, alt_output_folder=alt_output_folder, output_format=output_format,
                             show_progress=show_progess, verbose=verbose, **source_kwargs, **kwargs)

        # every output (e.g. each Leica image or Incucyte plate) against its source image
        results = json.loads(output)
        output_source_kwargs = self.get_output_source_kwargs(input_filename, source_kwargs, len(results))
        assert len(results) == len(output_source_kwargs)
        for result, output_kwargs in zip(results, output_source_kwargs):
            source = create_source(input_filename, **output_kwargs)
            metadata = source.init_metadata()
            if verbose:
                print('SOURCE METADATA')
                print(print_dict(metadata))
                print()
                if source.is_screen():
                    print(source.print_well_matrix())
                    print(source.print_timepoint_well_matrix())
                print(f'Total data size:    {print_hbytes(source.get_total_data_size())}')

            target = create_source(result['full_path'])
            metadata = target.init_metadata()
            if verbose:
                print('CONVERTED METADATA')
                print(print_dict(metadata))

            self.assert_same_image(source, target, wells=kwargs.get('wells'), verbose=verbose)
            source.close()
            target.close()

    @staticmethod
    def get_output_source_kwargs(input_filename, source_kwargs, noutputs):
        # source parameters of each output, as converter.py converts each Leica image (and position) / Incucyte plate
        input_ext = os.path.splitext(input_filename)[1].lower()
        if input_ext in LEICA_EXTENSIONS:
            return get_leica_selections(input_filename, source_kwargs)
        if input_ext == '.icarch' and source_kwargs.get('plate_id') is None:
            return [{**source_kwargs, 'plate_id': plate_id} for plate_id in get_incucyte_plates(input_filename)]
        return [source_kwargs]

    def test_convert_leica_positions(self, tmp_path):
        # a tile scan with gaps between its tiles, no position given: each position converted
        input_filename = 'C:/Project/slides/Leica/lif/TestTileScan16bit.lif'
        if not os.path.exists(input_filename):
            pytest.skip(f'test data not available: {input_filename}')
        results = json.loads(_convert(input_filename, tmp_path, output_format='omezarr05'))
        assert [result['name'][-5:] for result in results] == ['_pos0', '_pos1', '_pos2']
        for position, result in enumerate(results):
            source = create_source(input_filename, position=position)
            source.init_metadata()
            target = create_source(result['full_path'])
            target.init_metadata()
            self.assert_same_image(source, target)
            source.close()
            target.close()

    @staticmethod
    def assert_same_image(source, target, wells=None, verbose=False):
        source_pixel_size = source.get_pixel_size_um()
        pixel_size = target.get_pixel_size_um()
        if verbose:
            print(f'Source    pixel size: {source_pixel_size}')
            print(f'Converted pixel size: {pixel_size}')
        assert pixel_size.get('x') == source_pixel_size.get('x')
        assert pixel_size.get('y') == source_pixel_size.get('y')

        if source.is_screen():
            source_wells = wells if wells is not None else source.get_wells()
            assert list(target.get_wells()) == list(source_wells)
            for well_id in source_wells:
                for field_id in source.get_fields():
                    source_data = np.asarray(source.get_data('tczyx', well_id=well_id, field_id=field_id))
                    data = np.asarray(target.get_data('tczyx', well_id=well_id, field_id=field_id))
                    assert data.shape == source_data.shape, f'well {well_id} field {field_id}'
                    assert np.array_equal(data, source_data), f'well {well_id} field {field_id}'
        else:
            source_data = np.asarray(source.get_data('tczyx'))
            data = np.asarray(target.get_data('tczyx'))
            assert data.shape == source_data.shape
            assert np.array_equal(data, source_data)

            source_position = source.get_position_um() or {}
            position = target.get_position_um() or {}
            for dim, value in source_position.items():
                assert position.get(dim) == pytest.approx(value), f'position {dim}'


if __name__ == '__main__':
    # Emulate pytest / fixtures
    from pathlib import Path

    logging.basicConfig(stream=sys.stdout, level=logging.DEBUG)
    for module in ['ome_zarr', 'zarr', 'numcodecs', 'asyncio']:
        logging.getLogger(module).setLevel(logging.WARNING)

    test = TestConvert()
    for filename in test.input_filenames:
        for output_format in test.output_formats:
            try:
                #test.test_source(filename)
                test.test_convert(Path(tempfile.TemporaryDirectory().name), filename, output_format, show_progess=True)
            except Exception as e:
                print(f'Error converting {filename} to {output_format}: {e}')
                logging.exception(e)


def test_convert_retry_reports_first_error(monkeypatch, caplog):
    # A retry can fail differently as a side effect of the first failure; the first error must not be lost
    from biomero_converter import converter
    errors = iter([FileNotFoundError('schema.yaml'), ImportError('circular import'), ImportError('circular import')])

    def failing_convert(*args, **kwargs):
        raise next(errors)

    monkeypatch.setattr(converter, '_convert', failing_convert)
    with caplog.at_level(logging.ERROR), pytest.raises(Exception) as exc_info:
        converter.convert('input.lof', 'output', max_attempts=3)
    assert isinstance(exc_info.value.__cause__, FileNotFoundError)
    assert 'schema.yaml' in str(exc_info.value)
    attempt_logs = [record for record in caplog.records if 'Conversion attempt' in record.getMessage()]
    assert len(attempt_logs) == 3
    assert attempt_logs[0].exc_info is not None


def test_convert_retry_succeeds(monkeypatch):
    from biomero_converter import converter
    results = iter([RuntimeError('transient'), '[{"name": "ok"}]'])

    def flaky_convert(*args, **kwargs):
        result = next(results)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(converter, '_convert', flaky_convert)
    assert converter.convert('input.tif', 'output', max_attempts=3) == '[{"name": "ok"}]'


def test_default_output_format(tmp_path):
    # Without an explicit format, convert() writes DEFAULT_OUTPUT_FORMAT (OME-Zarr 0.5)
    import tifffile
    from biomero_converter.converter import convert
    from biomero_converter.parameters import DEFAULT_OUTPUT_FORMAT
    assert DEFAULT_OUTPUT_FORMAT == 'omezarr05'
    input_filename = str(tmp_path / 'input.tif')
    tifffile.imwrite(input_filename, np.zeros((32, 32), dtype=np.uint8))
    result = json.loads(convert(input_filename, str(tmp_path / 'output')))
    with open(os.path.join(result[0]['full_path'], 'zarr.json')) as file:
        zarr_metadata = json.load(file)
    assert zarr_metadata['attributes']['ome']['version'] == '0.5'


def test_cli_default_output_format(monkeypatch):
    # The command line default is the same constant
    from biomero_converter import main
    from biomero_converter.parameters import DEFAULT_OUTPUT_FORMAT
    captured = {}
    monkeypatch.setattr(main, 'convert', lambda *args, **kwargs: captured.update(kwargs) or '[{}]')
    monkeypatch.setattr(main, 'init_logging', lambda *args, **kwargs: None)
    monkeypatch.setattr(sys, 'argv', ['biomero-converter', '--inputfile', 'in.tif', '--outputfolder', 'out'])
    with pytest.raises(SystemExit):
        main.main()
    assert captured['output_format'] == DEFAULT_OUTPUT_FORMAT
    assert 'progress' not in captured      # the command line reports no progress


def test_selections_without_parts(tmp_path):
    # a single image (TIFF) has no parts to choose from
    import tifffile
    from biomero_converter.helper import get_selections
    input_filename = str(tmp_path / 'input.tif')
    tifffile.imwrite(input_filename, np.zeros((32, 32), dtype=np.uint8))
    assert get_selections(input_filename) == []


@pytest.mark.integration
@pytest.mark.parametrize('filename, expected', [
    ('Leica/RGB.lif', [('LargeImage [710afbc4]', {'image_uuid': '710afbc4-24d7-11f0-bebf-80e82ce1e716'}),
                       ('SmallImage [b98ee309]', {'image_uuid': 'b98ee309-6d42-11f0-bed3-80e82ce1e716'})]),
    ('Leica/LMD7-Test.lif', None),          # no image UUIDs: selected by index
    ('dicom/2_skull_ct', None),             # DICOM series
])
def test_selections_with_parts(filename, expected):
    from biomero_converter.helper import get_selections
    input_filename = 'C:/Project/slides/' + filename
    if not os.path.exists(input_filename):
        pytest.skip(f'test data not available: {input_filename}')
    selections = get_selections(input_filename)
    if expected is not None:
        assert selections == expected
    assert len(selections) > 1
    assert len({label for label, _ in selections}) == len(selections)      # labels are unique
    if filename.endswith('LMD7-Test.lif'):
        assert selections[0] == ('LMDPic__wil_7 [#0]', {'image_index': 0})
    if filename.startswith('dicom'):
        assert all(set(kwargs) == {'image_uuid'} for _, kwargs in selections)


@pytest.mark.integration
def test_selection_names_match_output_names():
    # the dropdown shows the name the source gives the converted part (shared naming code)
    from biomero_converter.DicomSource import DicomSource
    input_filename = 'C:/Project/slides/dicom/2_skull_ct'
    if not os.path.exists(input_filename):
        pytest.skip(f'test data not available: {input_filename}')
    names = DicomSource.get_series_names(input_filename)
    series_uid, (name, nslices) = min(names.items(), key=lambda item: item[1][1])     # smallest series
    source = DicomSource(input_filename, image_uuid=series_uid)
    source.init_metadata()
    assert source.get_name() == name


@pytest.mark.integration
def test_selections_incucyte_plates():
    # an Incucyte archive lists its plates, selected by plate_id
    from biomero_converter.helper import get_incucyte_plates, get_selections
    input_filename = 'C:/Project/slides/incucyte/251125_morphology_XW_2/20251125_morphology_XW2.icarch'
    if not os.path.exists(input_filename):
        pytest.skip(f'test data not available: {input_filename}')
    selections = get_selections(input_filename)
    assert selections == [(f'Plate {plate_id}', {'plate_id': plate_id})
                          for plate_id in get_incucyte_plates(input_filename)]
    assert selections == [('Plate 1450', {'plate_id': '1450'})]


def test_progress_parts(monkeypatch):
    from biomero_converter import progress as progress_module
    from biomero_converter.progress import Progress
    monkeypatch.setattr(progress_module, 'REPORT_INTERVAL', 0)
    reports = []
    progress = Progress(reports.append)
    first, second = progress.part(0, 0.5), progress.part(0.5, 1)
    first.report(0.5)
    first.report(0.2)                       # never goes back
    second.report(0.5)
    assert reports == [0.25, 0.25, 0.75]
    assert all(type(fraction) is float for fraction in reports)
    assert list(progress.items(iter('abcd'), 4, 0.75, 1)) == list('abcd')
    assert reports[-1] == 1.0
    silent = Progress()                     # no callback (e.g. command line): nothing tracked
    assert not silent.active
    with silent.step(0, 1) as part:
        part.report(0.5)


@pytest.mark.parametrize('output_format', ['omezarr05', 'ometiff'])
def test_convert_progress(tmp_path, monkeypatch, output_format):
    import tifffile
    from biomero_converter import progress as progress_module
    from biomero_converter.converter import convert
    monkeypatch.setattr(progress_module, 'REPORT_INTERVAL', 0)
    input_filename = str(tmp_path / 'input.tif')
    tifffile.imwrite(input_filename, np.zeros((2048, 2048), dtype=np.uint8))
    reports = []
    convert(input_filename, str(tmp_path / 'output'), output_format=output_format, progress=reports.append)
    assert len(reports) > 2
    assert all(later >= earlier for earlier, later in zip(reports, reports[1:]))
    assert reports[-1] == 1.0 and all(type(fraction) is float for fraction in reports)


def test_rotation_transform_as_napari_rotates():
    # napari's rotate=30 is [[cos, -sin], [sin, cos]] on (y, x); other axes stay
    from biomero_converter.ome_zarr_util import create_rotation_transform
    matrix = create_rotation_transform(['c', 'y', 'x'], 30)['rotation']
    assert np.allclose(matrix, [[1, 0, 0], [0, 0.8660254, -0.5], [0, 0.5, 0.8660254]])


def test_v06_rotation_between_scale_and_translation():
    from biomero_converter.ome_zarr_util import convert_multiscales_to_v06
    multiscales = [{'axes': [{'name': 'y'}, {'name': 'x'}], 'datasets': [{'path': '0', 'coordinateTransformations': [
        {'type': 'scale', 'scale': [2, 2]}, {'type': 'translation', 'translation': [5, 6]}]}]}]
    transform = convert_multiscales_to_v06(multiscales, rotation_deg=30)[0]['datasets'][0]['coordinateTransformations'][0]
    assert [step['type'] for step in transform['transformations']] == ['scale', 'rotation', 'translation']


def test_v06_without_rotation():
    from biomero_converter.ome_zarr_util import convert_multiscales_to_v06
    multiscales = [{'axes': [{'name': 'y'}, {'name': 'x'}],
                    'datasets': [{'path': '0', 'coordinateTransformations': [{'type': 'scale', 'scale': [2, 2]}]}]}]
    transform = convert_multiscales_to_v06(multiscales)[0]['datasets'][0]['coordinateTransformations'][0]
    assert transform['type'] == 'scale'


def test_convert_rotation_to_v06(tmp_path):
    # a scan rotation in the vendor header (Ciqtek, in the FEI tag) is written to OME-Zarr 0.6, and read back
    import tifffile
    from biomero_converter.converter import convert
    from biomero_converter.OmeZarrSource import OmeZarrSource
    input_filename = str(tmp_path / 'input.tif')
    tifffile.imwrite(input_filename, np.zeros((32, 32), dtype=np.uint8),
                     extratags=[(34682, 's', 0, '[Beam]\r\nElectricRotate=-30\r\n', True)])
    output = json.loads(convert(input_filename, str(tmp_path / 'output'), output_format='omezarr06'))[0]['full_path']
    source = OmeZarrSource(output)
    source.init_metadata()
    assert source.get_rotation() == pytest.approx(-30)


def test_check_output_path(tmp_path):
    from biomero_converter.converter import OutputPathError, check_output_path
    check_output_path(str(tmp_path / 'a.tif'), str(tmp_path / 'converted' / 'a.ome.zarr'))
    check_output_path(str(tmp_path / 'a.ome.zarr'), str(tmp_path / 'a.ome.tiff'))      # same folder, other name
    for output_path in (tmp_path / 'a.ome.zarr',                     # the input itself
                        tmp_path / 'a.ome.zarr' / 'converted' / 'a.ome.tiff',   # inside a folder input
                        tmp_path):                                   # a folder containing the input
        with pytest.raises(OutputPathError):
            check_output_path(str(tmp_path / 'a.ome.zarr'), str(output_path))


def _tiny_tiff(tmp_path):
    import tifffile
    input_filename = str(tmp_path / 'input.tif')
    tifffile.imwrite(input_filename, np.zeros((32, 32), dtype=np.uint8))
    return input_filename


def test_convert_skips_existing_output(tmp_path):
    from biomero_converter.converter import convert
    input_filename = _tiny_tiff(tmp_path)
    output_folder = str(tmp_path / 'output')
    first = json.loads(convert(input_filename, output_folder, output_format='ometiff', overwrite=False))
    assert 'skipped' not in first[0]
    written = os.path.getmtime(first[0]['full_path'])
    second = json.loads(convert(input_filename, output_folder, output_format='ometiff', overwrite=False))
    assert second[0]['skipped'] and second[0]['full_path'] == first[0]['full_path']
    assert os.path.getmtime(first[0]['full_path']) == written


def test_convert_overwrites_by_default(tmp_path):
    from biomero_converter.converter import convert
    input_filename = _tiny_tiff(tmp_path)
    output_folder = str(tmp_path / 'output')
    convert(input_filename, output_folder, output_format='ometiff')
    again = json.loads(convert(input_filename, output_folder, output_format='ometiff'))
    assert 'skipped' not in again[0]


def test_convert_refuses_replacing_input(tmp_path):
    # OME-Zarr to OME-Zarr in its own folder: refused at once (not retried), the input is kept
    from biomero_converter.converter import OutputPathError, convert
    zarr_path = json.loads(convert(_tiny_tiff(tmp_path), str(tmp_path), output_format='omezarr05'))[0]['full_path']
    contents = sorted(os.listdir(zarr_path))
    with pytest.raises(OutputPathError):
        convert(zarr_path, str(tmp_path), output_format='omezarr05')
    assert sorted(os.listdir(zarr_path)) == contents


@pytest.mark.integration
def test_convert_progress_plate(tmp_path, monkeypatch):
    # a plate reports progress per well/field
    from biomero_converter import progress as progress_module
    from biomero_converter.converter import convert
    input_filename = 'C:/Project/slides/DB/CellsSmall/experiment.db'
    if not os.path.exists(input_filename):
        pytest.skip(f'test data not available: {input_filename}')
    monkeypatch.setattr(progress_module, 'REPORT_INTERVAL', 0)
    reports = []
    convert(input_filename, str(tmp_path / 'output'), output_format='omezarr05', progress=reports.append)
    assert len(reports) > 10
    assert all(later >= earlier for earlier, later in zip(reports, reports[1:]))
    assert reports[-1] == 1.0


def test_imagexpress_experiment_folder(tmp_path):
    # an ImageXpress HCS.ai acquisition: its .mxprotocol file or folder; the Z stacks before the projections
    from biomero_converter.helper import is_imagexpress
    from biomero_converter.ImageXpressSource import ImageXpressSource
    (tmp_path / 'test_data.mxprotocol').write_text('{}')
    (tmp_path / 'experiment').mkdir()
    assert is_imagexpress(str(tmp_path))
    assert is_imagexpress(str(tmp_path / 'test_data.mxprotocol'))
    assert not is_imagexpress(str(tmp_path / 'experiment'))
    source = ImageXpressSource(str(tmp_path / 'test_data.mxprotocol'))
    assert source._get_experiment_folder() == str(tmp_path / 'experiment')
    (tmp_path / 'experiment_z_stack').mkdir()
    source = ImageXpressSource(str(tmp_path))
    assert source._get_experiment_folder() == str(tmp_path / 'experiment_z_stack')
    with pytest.raises(ValueError):
        ImageXpressSource(str(tmp_path), experiment='experiment_montage')._get_experiment_folder()


def test_imagexpress_record_position():
    # a field's absolute stage position, else its offset in the well
    from biomero_converter.ImageXpressSource import get_record_position
    record = {'PositionXUm': '50027.34', 'PositionYUm': '28554.66', 'PositionZUm': '18443.08',
              'FieldOffsetPointX': '-372.67', 'FieldOffsetPointY': '-745.34'}
    assert get_record_position(record) == {'x': 50027.34, 'y': 28554.66, 'z': 18443.08}
    record = {'PositionXUm': '', 'PositionYUm': '', 'FieldOffsetPointX': '-372.67', 'FieldOffsetPointY': '-745.34'}
    assert get_record_position(record) == {'x': -372.67, 'y': -745.34}


def create_imagexpress(folder):
    # a small acquisition: 2 wells (the second without its last plane), 1 field, 2 channels, 2 z
    import csv
    import tifffile
    experiment = folder / 'experiment_z_stack'
    experiment.mkdir(parents=True)
    records = []
    for well, column in enumerate((5, 6)):
        for c, (name, exposure) in enumerate((('DAPI', 10.2), ('FITC', 4.9))):
            for z in range(2):
                if (well, c, z) == (1, 1, 1):
                    continue
                filename = f'C0{column}_w{c}_z{z}.tif'
                description = (f'<MetaData><PlaneInfo><custom-prop id="Exposure Time" type="string" '
                               f'value="{exposure} ms"/><custom-prop id="HCS.ai Tube Lens" type="string" value="1X"/>'
                               f'</PlaneInfo></MetaData>')
                tifffile.imwrite(experiment / filename, np.full((16, 16), 1 + z + 10 * c, dtype=np.uint16),
                                 description=description, software='MetaSeries', metadata=None)
                records.append({'Row': 3, 'Column': column, 'Field': 0, 'Wavelength': c, 'Timepoint': 0, 'ZIndex': z,
                                'ImageSizeXPx': 16, 'ImageSizeYPx': 16, 'ImageSubFolderPath': '',
                                'ImageFileName': filename, 'TimeStampSec': 1000 + len(records),
                                'ExposureTimeMs': int(exposure), 'PositionXUm': 100 * column, 'PositionYUm': 50,
                                'PositionZUm': 7 + 4 * z, 'TemperatureC': 23 + z, 'CO2': 5, 'O2Level': 20})
    with open(experiment / 'image_metadata_1.csv', 'w', newline='') as file:
        writer = csv.DictWriter(file, records[0])
        writer.writeheader()
        writer.writerows(records)

    def wavelength(index, name, value):
        optical_filter = {'Name': name, 'Wavelength': value, 'Unit': 'nm'}
        return {'Index': index, 'EmissionFilter': optical_filter, 'ExcitationFilter': optical_filter}

    jdce = {'ImageStack': {
        'Creation': {'Date': '2026-03-02', 'Time': '14:34:58'},
        'AutoLeadAcquisitionProtocol': {
            'ObjectiveCalibration': {'ObjectiveName': '20X', 'PixelWidth': 1.5, 'PixelHeight': 1.5},
            'Plate': {'Rows': 8, 'Columns': 12},
            'PlateMap': {'ZDimensionParameters': {'Step': 4.0}},
            'Wavelengths': [wavelength(0, 'DAPI', 440), wavelength(1, 'FITC', 520)]}}}
    protocol = {'uiModel': {
        'objective': {'name': '20X', 'magnification': 20.0, 'numericalAperture': 0.8},
        'lightPathModeInfo': {'mode': 'confocal1', 'name': '60 um Pinhole'},
        'settingsList': [{'channelName': 'DAPI', 'displayColorHex': '#0000ff', 'powerPercentage': 85},
                         {'channelName': 'FITC', 'displayColorHex': '#00ff00'}]}}
    (experiment / 'plate_z_stack.jdce').write_text(json.dumps(jdce))
    (folder / 'plate.mxprotocol').write_text(json.dumps(protocol))
    return experiment / 'plate_z_stack.jdce'


def test_imagexpress_metadata(tmp_path, caplog):
    jdce_filename = create_imagexpress(tmp_path / 'acquisition')
    source = create_source(str(jdce_filename))
    with caplog.at_level(logging.WARNING):
        source.init_metadata()
    assert '1 field(s) have fewer than 4 planes' in caplog.text
    assert source.experiment == 'experiment_z_stack'
    assert source.get_name() == 'acquisition'
    assert source.get_wells() == ['C5', 'C6']
    assert (len(source.get_rows()), len(source.get_columns())) == (8, 12)
    assert not source.get_data('tczyx', well_id='C6', field_id=0)[0, 1, 1].any()

    channel = source.get_channels()[0]
    assert channel['color'] == [0, 0, 1, 1]
    assert channel['pinhole_size'] == 60
    assert 'excitation_wavelength' not in channel       # the .jdce only repeats the emission wavelength
    plane = source.get_plane_metadata('C5', 0)[0, 1, 1]
    # the exact exposure time of the TIFF tags, which the CSV rounds down
    assert plane == {'exposure_time': 0.0049, 'delta_t': 3, 'position': {'x': 500, 'y': 50, 'z': 11}}
    assert (source.get_acquisition_end_datetime() - source.get_acquisition_datetime()).total_seconds() == 6
    assert source.get_model_metadata()['Objective']['LensNA'] == 0.8


def test_imagexpress_metadata_in_ome_xml(tmp_path):
    from ome_types import from_xml
    jdce_filename = create_imagexpress(tmp_path / 'acquisition')
    _convert(str(jdce_filename), tmp_path / 'output', output_format='ometiff')
    ome = from_xml(next((tmp_path / 'output').glob('*.companion.ome')))
    plate = ome.plates[0]
    assert (plate.rows, plate.columns) == (8, 12)
    assert [len(image.pixels.planes) for image in ome.images] == [4, 3]
    assert ome.images[1].pixels.planes[0].exposure_time == 0.0102
    assert ome.images[1].pixels.planes[0].position_x == 600
    objective = ome.instruments[0].objectives[0]
    assert (objective.model, objective.nominal_magnification, objective.lens_na) == ('20X', 20, 0.8)
    # all settings as key-value pairs, linked to the plate
    annotation = ome.structured_annotations[0]
    assert [ref.id for ref in plate.annotation_refs] == [annotation.id]
    values = {item.k: item.value for item in annotation.value.ms}
    assert values['Protocol:settingsList:0:powerPercentage'] == '85'
    assert values['Environment:Temperature (C):max'] == '24.0'
    assert values['ChannelImageTags:DAPI:PlaneInfo:HCS.ai Tube Lens'] == '1X'


def test_imagexpress_single_folder(tmp_path):
    # a plate converted from an IN Cell Analyzer: one folder, no .mxprotocol, other file names, no image sizes in the
    # CSV and wavelengths as text (as https://downloads.openmicroscopy.org/images/JDCE/molecular-devices/Converted)
    from biomero_converter.helper import is_imagexpress
    jdce_filename = create_imagexpress(tmp_path / 'acquisition')
    folder = jdce_filename.parent.rename(tmp_path / 'mini-actin')
    jdce = json.loads((folder / jdce_filename.name).read_text())
    (folder / jdce_filename.name).unlink()
    jdce['ImageStack'].update(Application={'Name': 'IN Cell Analyzer 6500'}, ImageMetadataFiles=['ImageMetadata_1.csv'])
    for wavelength in jdce['ImageStack']['AutoLeadAcquisitionProtocol']['Wavelengths']:
        wavelength['ExcitationFilter'] = {'Name': '405', 'Wavelength': '405', 'Unit': 'nm'}
        wavelength['EmissionFilter'] = {'Name': 'Blue', 'Wavelength': '455', 'Unit': 'nm'}
    (folder / 'mini-actin.JDCE').write_text(json.dumps(jdce))
    csv_text = (folder / 'image_metadata_1.csv').read_text()
    (folder / 'image_metadata_1.csv').unlink()
    (folder / 'ImageMetadata_1.csv').write_text(csv_text.replace(',16,16,', ',0,0,'))
    for path in folder.glob('*.tif'):
        data = np.full((16, 16), 5, dtype=np.uint16)
        import tifffile
        tifffile.imwrite(path, data, metadata=None)

    for uri in (folder, folder / 'mini-actin.JDCE'):
        assert is_imagexpress(str(uri))
        source = create_source(str(uri))
        source.init_metadata()
        assert source.get_name() == 'mini-actin'
        assert source.get_shape() == (1, 2, 2, 16, 16)
        assert (source.get_data('tczyx', well_id='C5', field_id=0) == 5).all()
        channel = source.get_channels()[0]
        assert (channel['excitation_wavelength'], channel['emission_wavelength']) == (405, 455)
        assert source.get_acquisition_metadata()['manufacturer'] == 'GE Healthcare'
        assert source.get_acquisition_metadata()['model'] == 'IN Cell Analyzer 6500'


def test_imagexpress_experiment_folder_as_input(tmp_path):
    jdce_filename = create_imagexpress(tmp_path / 'acquisition')
    source = create_source(str(jdce_filename.parent))
    source.init_metadata()
    assert (source.get_name(), source.experiment) == ('acquisition', 'experiment_z_stack')
    assert source.protocol


def test_imagexpress_images_of_different_sizes(tmp_path, caplog):
    # stitched montages differ in size by well: the smaller ones filled up with zeros
    import tifffile
    jdce_filename = create_imagexpress(tmp_path / 'acquisition')
    folder = jdce_filename.parent
    lines = (folder / 'image_metadata_1.csv').read_text().splitlines()
    (folder / 'image_metadata_1.csv').write_text(
        '\n'.join(line.replace(',16,16,', ',14,12,') if ',C06_' in line else line for line in lines))
    for path in folder.glob('C06_*.tif'):
        tifffile.imwrite(path, np.full((12, 14), 9, dtype=np.uint16), metadata=None)
    source = create_source(str(jdce_filename))
    with caplog.at_level(logging.WARNING):
        source.init_metadata()
    assert 'different sizes' in caplog.text
    assert source.get_shape()[-2:] == (16, 16)
    plane = source.get_data('tczyx', well_id='C6', field_id=0)[0, 0, 0]
    assert (plane[:12, :14] == 9).all() and plane.sum() == 9 * 12 * 14
