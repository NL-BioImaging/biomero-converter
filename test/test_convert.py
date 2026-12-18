import glob
import json
import logging
import numpy as np
import os
import pytest
import sys
import tempfile


from biomero_converter.converter import init_logging, _convert, get_leica_selections, get_nd2_selections
from biomero_converter.helper import LEICA_EXTENSIONS, create_source, get_incucyte_plates, is_nd2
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
                 # Nikon JOBS plates (https://zenodo.org/records/15411420): a folder of one file per well (also with
                 # z / t / 6 fields), one file per point, and a single well's file
                 'nd2/WellPlate_Jobs_3w2p2c0z0t',
                 'nd2/WellPlate_Jobs_3w2p2c3z0t',
                 'nd2/WellPlate_Jobs_3w2p2c0z6t',
                 'nd2/WellPlate_Jobs_3w6p2c0z0t_overlap',
                 'nd2/WellPlate_Jobs_3w2p2c0z0t_splitP',
                 'nd2/WellPlate_Jobs_3w2p2c0z0t/WellPlate_Jobs_3w2p2c0z0t/20250506_123408_112/'
                 'WellB02_ChannelSD DAPI- EM,SD GFP - EM_Seq0000.nd2',
                 # a whole plate in one file (24 wells, points named A10_0000, ...; not public)
                 'nd2/Seq0000.nd2',
                 # Bio-Formats example files (https://zenodo.org/communities/bio-formats), the small ones:
                 # z stacks of 2 channels (24363428), RGB (23529989), RGB z stack (15493140)
                 'nd2/bioformats/CZ.nd2',
                 'nd2/bioformats/ZC.nd2',
                 'nd2/bioformats/Captured.nd2',
                 'nd2/bioformats/169_Cropped.nd2',
                 # plates in one file: wells with unequal fields (E8.1), time loop around the points, JOBS (21162526)
                 'nd2/bioformats/NDacquisition.nd2',
                 'nd2/bioformats/nested_loop.nd2',
                 'nd2/bioformats/nd2jobs.nd2',
                 # float SIM, 10 positions that are not wells (N1A, N1B, ...; 14893791, file name shortened)
                 'nd2/bioformats/2DSIM_Reconstructed.nd2']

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
        if is_nd2(input_filename):
            return get_nd2_selections(input_filename, source_kwargs)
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


def nd2_positions(names, filename='plate.nd2'):
    return [{'filename': filename, 'index': index, 'name': name} for index, name in enumerate(names)]


def nd2_plate(positions):
    from biomero_converter.Nd2Source import Nd2Source
    source = Nd2Source('plate.nd2')
    source.positions = positions
    source._assign_wells()
    if source.is_plate:
        source._init_plate()
    return source


def test_nd2_whole_plate_in_one_file():
    # NIS-Elements multipoint / JOBS: all wells in one file, its points named after their wells
    source = nd2_plate(nd2_positions(['A01_0000', 'A01_0001', 'B12_0000', 'b12_0001']))
    assert source.is_screen()
    assert source.get_wells() == ['A1', 'B12']
    assert source.get_rows() == ['A', 'B']
    assert source.get_columns() == ['1', '12']
    assert source.get_fields() == [0, 1]
    assert source._get_position('B12', 1)['index'] == 3


def test_nd2_unnamed_points_belong_to_the_well_before():
    # as nd2_converter guesses missing position names
    source = nd2_plate(nd2_positions(['A01_0000', None, 'C3', '']))
    assert source.is_screen()
    assert {well: [position['index'] for position in fields] for well, fields in source.wells.items()} == \
        {'A1': [0, 1], 'C3': [2, 3]}


def test_nd2_well_from_filename():
    # JOBS acquisition split per point: the points have no name
    positions = (nd2_positions([None], 'WellB02_PointB02_0000_Seq0000.nd2')
                 + nd2_positions([None], 'WellB02_PointB02_0001_Seq0001.nd2')
                 + nd2_positions([None], 'WellC02_PointC02_0000_Seq0002.nd2'))
    source = nd2_plate(positions)
    assert source.get_wells() == ['B2', 'C2']
    assert source.get_fields() == [0, 1]


def test_nd2_positions_not_wells():
    # point names that are not wells (or a first point without one): separate positions, not a plate
    assert not nd2_plate(nd2_positions(['Pos1', 'Pos2'])).is_screen()
    assert not nd2_plate(nd2_positions([None, 'A01_0001'])).is_screen()
    assert not nd2_plate(nd2_positions(['A01_0000', 'Region 2'])).is_screen()
    # cells, not wells: a letter right after the number (N1A, N1B: neuron 1, ...; zenodo.org/records/14893791)
    assert not nd2_plate(nd2_positions(['N1A', 'N1B', 'N2A', 'N5'])).is_screen()


def test_nd2_well_name_with_suffix():
    # names as NIS-Elements writes them: a field number (JOBS _0000, ND acquisition .1) or a condition
    source = nd2_plate(nd2_positions(['B02_0000', 'E8.1', 'E8.2', 'A3[H2Ax_KRT19]', 'D5']))
    assert source.is_screen()
    assert source.get_wells() == ['A3', 'B2', 'D5', 'E8']


def test_nd2_channel_color():
    # NIS-Elements stores channel colors as 0x00BBGGRR
    from biomero_converter.Nd2Source import bgr_to_rgba
    assert bgr_to_rgba(0xFF0000) == [0, 0, 1, 1]
    assert bgr_to_rgba(0x00FF00) == [0, 1, 0, 1]


def single_channel_ome_xml():
    return ('<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06"><Image ID="Image:0">'
            '<Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16" SizeX="32" SizeY="32" SizeZ="1" SizeC="1" SizeT="1">'
            '<Channel ID="Channel:0" Name="SIM3_488" SamplesPerPixel="1" EmissionWavelength="520" EmissionWavelengthUnit="nm"/>'
            '<TiffData/></Pixels></Image></OME>')


def test_single_channel_ome_metadata():
    # the metadata model maps wavelengths onto a list of channels: a single channel has to be one too
    from imaging_metadata_converter import convert_metadata
    from biomero_converter.ome_tiff_util import metadata_to_dict
    from biomero_converter.util import list_ome_channels
    model = convert_metadata(list_ome_channels(metadata_to_dict(single_channel_ome_xml())))
    assert model['Pixels']['Channel'][0]['Fluorophore']['EmissionWavelength'] == 520


def test_convert_single_channel_ome_tiff(tmp_path):
    import tifffile
    filename = str(tmp_path / 'single.ome.tiff')
    data = np.arange(32 * 32, dtype=np.uint16).reshape(32, 32)
    tifffile.imwrite(filename, data, description=single_channel_ome_xml(), metadata=None)
    result = json.loads(_convert(filename, tmp_path / 'out', output_format='omezarr05'))[0]
    target = create_source(result['full_path'])
    target.init_metadata()
    assert np.array_equal(np.asarray(target.get_data('yx')), data)
