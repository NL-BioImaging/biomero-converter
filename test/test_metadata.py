"""The metadata a conversion writes, read from the sources without their pixel data, so it runs in seconds.

For each local example: the source metadata passed to the imaging metadata converter (all of it, but what only
lays out the pixel data), the model metadata it becomes, the OME-XML of the output and the RO-Crate's YAML.

Also converts the tiff examples to OME-Zarr v3 with its RO-Crate, and copies each acquisition metadata YAML
into metadata_output/ in this repo, to compare and review.
"""

from datetime import datetime
import glob
import json
import os
import re
import shutil

from imaging_metadata_converter import convert_metadata
import pytest
import yaml


from biomero_converter.converter import _convert
from biomero_converter.DicomSource import DicomSource
from biomero_converter.helper import create_source
from biomero_converter.ome_tiff_util import create_metadata
from biomero_converter.rocrate_utils import ACQUISITION_METADATA_FILENAME, create_ro_crate
from biomero_converter.util import to_plain_types


SLIDES = 'C:/Project/slides/'
METADATA_OUTPUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'metadata_output')
# smallest first; the OME-XML examples have no pixel data to convert
CONVERT_FILENAMES = sorted(glob.glob(SLIDES + 'tiff/*.tif*'), key=os.path.getsize)

# what only lays out or encodes the pixel data, and the path on this disk: never in the source metadata
LAYOUT_KEYS = {'filepath', 'BytesInc', 'BitInc', 'StripOffsets', 'StripByteCounts', 'TileOffsets', 'TileByteCounts',
               'JPEGTables', 'RowsPerStrip', 'Compression', 'TiffData', 'BinData', 'BigEndian', 'PixelData'}


def axial_ct_series():
    # 2_skull_ct opens its scout by default; its 67-slice axial stack is the one with a slice spacing
    series = DicomSource.get_series(SLIDES + 'dicom/2_skull_ct') if os.path.exists(SLIDES + 'dicom/2_skull_ct') else {}
    return next((uid for uid, filenames in series.items() if len(filenames) == 67), None)


# per example: its source arguments, model metadata values (dotted paths) and OME-XML fragments
EXAMPLES = {
    'Leica/RGB.lif': ({}, {
        'Instrument.Model': 'MICA', 'Objective.Magnification': 10, 'Objective.ImmersionType': 'Air',
        'Objective.LensNA': 0.32, 'GenericExcitationSource': [{'ID': 'LightSource:0', 'Role': ['Transmitted']}]},
        ['Immersion="Air" LensNA="0.32" NominalMagnification="10.0"']),
    'Leica/TileScan.lof': ({}, {
        'Instrument.Model': 'TCS SP8', 'InvertedMicroscopeStand[0].Model': 'DMI6000B-CS',
        'Objective.ImmersionType': 'Oil', 'Objective.LensNA': 1.3,
        'Pixels.Channel[0].Name': 'Leica/ALEXA 488', 'Pixels.Channel[1].Name': 'Leica/mCherry',
        'Pixels.Channel[2].Name': 'Leica/Cerulean', 'Pixels.Channel[0].Fluorophore.ExcitationWavelength': 488,
        'Laser[3].Role': ['Fluorescence']},
        ['Name="ALEXA 488"', 'Name="mCherry"', 'Name="Cerulean"', 'Immersion="Oil" LensNA="1.3"']),
    'Leica/SP5-3D-Confocal_Timeseries.lif': ({}, {
        'Instrument.Model': 'TCS SP5', 'Objective.Magnification': 63.0, 'Objective.ImmersionType': 'Water',
        'Objective.LensNA': 0.9, 'Pixels.SizeZ': 32, 'Pixels.SizeT': 61, 'Pixels.PhysicalSizeZ': 2.964e-07},
        ['Immersion="Water" LensNA="0.9" NominalMagnification="63.0"']),
    'Leica/LMD7-Test.lif': ({}, {
        'Laser.Model': 'Explorer', 'Laser.Role': ['Microdissection'], 'Plane.ExposureTime': 0.083,
        'AcquisitionSoftware.Version': '8.5.9136', 'Image.AcquisitionDate': '2025-07-10T14:07:11.516173'}, []),
    'tiff/EMSIS Xarosa.tif': ({}, {
        'GenericDetector.Manufacturer': 'EMSIS', 'Plane.ExposureTime': 0.0082, 'Plane.ExposureTimeUnit': 's',
        'Image.AcquisitionDate': '2025-05-28 10:54:00', 'XResolution': 72.0}, []),
    'tiff/Cikteq SEM4000x Normal.tiff': ({}, {
        'Plane.PixelDwellTime': 5.0, 'Plane.PixelDwellTimeUnit': 'µs', 'Image.BeamScanSettings.FrameTime': 149,
        'Image.BeamScanSettings.FrameTimeUnit': 's'}, []),
    'tiff/TFS Phenom Pharos.tiff': ({}, {
        'Instrument.Model': 'Phenom Pharos G2', 'Instrument.CatalogNumber': 'MVE084613-20046-F'}, []),
    'tiff/DNAcropSmall.ome.tiff': ({}, {
        'Objective.ImmersionType': 'Oil', 'Objective.LensNA': 1.4, 'Objective.Magnification': 100.0},
        ['Immersion="Oil" LensNA="1.4" NominalMagnification="100.0"']),
    'dicom/2_skull_ct': ({'image_uuid': axial_ct_series()}, {
        'Instrument.Manufacturer': 'GE MEDICAL SYSTEMS', 'Pixels.PhysicalSizeZ': 2.5, 'Pixels.PhysicalSizeZUnit': 'mm',
        'Plane.ExposureTime': 800, 'Plane.ExposureTimeUnit': 'ms'}, []),
    'dicom/MRBRAIN.DCM': ({}, {
        'Instrument.Manufacturer': 'Philips', 'Pixels.PhysicalSizeZ': 7.5, 'Pixels.PhysicalSizeZUnit': 'mm'}, []),
}


def value_at(metadata, path):
    """The value at a dotted path, list items as "[i]", or a KeyError naming what is missing."""
    node = metadata
    for key in path.split('.'):
        match = re.fullmatch(r'(.+?)((?:\[\d+\])*)', key)
        node = node[match.group(1)]
        for index in re.findall(r'\[(\d+)\]', match.group(2)):
            node = node[int(index)]
    return node


def keys_anywhere(node):
    if isinstance(node, dict):
        for key, value in node.items():
            yield key
            yield from keys_anywhere(value)
    elif isinstance(node, list):
        for item in node:
            yield from keys_anywhere(item)


@pytest.mark.integration
@pytest.mark.parametrize('name', EXAMPLES)
def test_metadata(tmp_path, name):
    path = SLIDES + name
    if not os.path.exists(path):
        pytest.skip(f'{path} is not here')
    source_kwargs, expected, ome_fragments = EXAMPLES[name]
    source = create_source(path, **source_kwargs)
    source.init_metadata()

    source_metadata = to_plain_types(source.get_source_metadata())
    assert not LAYOUT_KEYS & set(keys_anywhere(source_metadata))

    # the converter reads the source as it reads its JSON example: the rules are written against those
    model = source.get_model_metadata()
    assert model == convert_metadata(json.loads(json.dumps(source_metadata, default=str)))
    for model_path, value in expected.items():
        assert value_at(model, model_path) == value, model_path

    xml = create_metadata(source, metadata_only=True)
    xml = xml[0] if isinstance(xml, tuple) else xml
    for fragment in ome_fragments:
        assert fragment in xml

    create_ro_crate(source, str(tmp_path))
    with open(tmp_path / ACQUISITION_METADATA_FILENAME, encoding='utf-8') as file:
        crate_metadata = yaml.load(file, Loader=getattr(yaml, 'CSafeLoader', yaml.SafeLoader))
    assert 'SourceMap' not in crate_metadata
    for model_path, value in expected.items():
        assert value_at(crate_metadata, model_path) == value, model_path


@pytest.mark.integration
@pytest.mark.timeout(600)
@pytest.mark.parametrize('input_filename', CONVERT_FILENAMES, ids=os.path.basename)
def test_converted_metadata(tmp_path, input_filename):
    output = json.loads(_convert(input_filename, str(tmp_path), output_format='omezarr05'))
    yaml_filename = os.path.join(output[0]['full_path'], ACQUISITION_METADATA_FILENAME)
    with open(yaml_filename, encoding='utf-8') as file:
        crate_metadata = yaml.load(file, Loader=getattr(yaml, 'CSafeLoader', yaml.SafeLoader))
    assert crate_metadata
    assert 'SourceMap' not in crate_metadata

    os.makedirs(METADATA_OUTPUT, exist_ok=True)
    shutil.copy2(yaml_filename, os.path.join(METADATA_OUTPUT, os.path.basename(input_filename) + '.yaml'))


class StubSource:
    uri = 'C:/data/tile 1.tif'

    def __init__(self, metadata, uri=None):
        self.metadata = metadata
        if uri is not None:
            self.uri = uri

    def get_name(self):
        return 'tile 1'

    def get_model_metadata(self):
        return {}

    def get_metadata(self):
        return self.metadata

    def get_acquisition_metadata(self):
        return {}

    def get_acquisition_datetime(self):
        return '2026-01-02T03:04:05'

    def get_acquisition_end_datetime(self):
        return None


def read_crate_graph(crate_dir):
    with open(os.path.join(crate_dir, 'ro-crate-metadata.json'), encoding='utf-8') as file:
        return {entity['@id']: entity for entity in json.load(file)['@graph']}


def test_ro_crate_provenance(tmp_path):
    # a source path that is absolute on every OS, next to the crate's folder
    crate_dir = tmp_path / 'tile 1.ome.zarr'
    crate_dir.mkdir()
    source_path = str(tmp_path / 'data' / 'tile 1.tif')
    create_ro_crate(StubSource({'Make': 'FEI', 'Model': 'Helios', 'SerialNumber': 12}, source_path), str(crate_dir))
    graph = read_crate_graph(crate_dir)

    # the source is deliberately not in the crate: a local id, with where it is relative to the crate
    source = {'@id': '#tile%201.tif'}
    root = graph['./']
    assert root['name'] == 'tile 1'
    assert root['description'] == 'OME-Zarr image converted by biomero-converter from tile 1.tif'
    assert root['datePublished'] == graph['#derivation']['endTime']
    assert root['isBasedOn'] == source
    assert root['mentions'] == [{'@id': '#acquisition'}, {'@id': '#derivation'}]
    assert graph[source['@id']]['@type'] == 'File'
    assert graph[source['@id']]['name'] == 'tile 1.tif'
    assert graph[source['@id']]['localPath'] == '../data/tile 1.tif'
    capture = graph['#acquisition']
    assert capture['instrument'] == {'@id': '#instrument-fei-helios-12'}
    assert capture['result'] == source
    assert capture['startTime'] == '2026-01-02T03:04:05'
    assert graph['#instrument-fei-helios-12'] == {'@id': '#instrument-fei-helios-12', '@type': 'IndividualProduct',
                                                  'manufacturer': 'FEI', 'name': 'Helios', 'serialNumber': '12'}
    conversion = graph['#derivation']
    assert conversion['instrument'] == {'@id': 'https://github.com/NL-BioImaging/biomero-converter'}
    assert conversion['object'] == source
    assert conversion['result'] == {'@id': './'}
    assert conversion['description'] == 'Image tile 1 converted from tile 1.tif'
    metadata = graph[ACQUISITION_METADATA_FILENAME]
    assert metadata['name'] == 'Acquisition metadata'
    assert metadata['conformsTo']['@id'].endswith('.yaml')


def test_ro_crate_license(tmp_path):
    create_ro_crate(StubSource({}), str(tmp_path))
    assert read_crate_graph(tmp_path)['./']['license'] == {'@id': 'https://creativecommons.org/licenses/by/4.0/'}
    create_ro_crate(StubSource({}), str(tmp_path), license='https://creativecommons.org/publicdomain/zero/1.0/')
    graph = read_crate_graph(tmp_path)
    assert graph['./']['license'] == {'@id': 'https://creativecommons.org/publicdomain/zero/1.0/'}
    assert graph['https://creativecommons.org/publicdomain/zero/1.0/']['name'] == 'CC0 1.0'


def test_ro_crate_without_instrument_metadata(tmp_path):
    create_ro_crate(StubSource({}), str(tmp_path))
    graph = read_crate_graph(tmp_path)

    assert 'instrument' not in graph['#acquisition']
    assert not [entity for entity in graph.values() if entity.get('@type') == 'IndividualProduct']


def test_ro_crate_instrument_only_from_instrument_keys(tmp_path):
    # a name, or a key only containing a label, does not name the instrument (OME annotation namespace, TIFF page name)
    create_ro_crate(StubSource({'StructuredAnnotations': {'Namespace': 'openmicroscopy.org/PyramidResolution'},
                                'PageName': '000_000_0.tiff', 'MakerNote': 'x'}), str(tmp_path))
    graph = read_crate_graph(tmp_path)
    assert 'instrument' not in graph['#acquisition']

    # but a name under the instrument does
    create_ro_crate(StubSource({'Instrument': {'Name': 'Helios'}}), str(tmp_path))
    graph = read_crate_graph(tmp_path)
    assert graph['#acquisition']['instrument'] == {'@id': '#instrument-helios'}


def tiny_tiff(path, header=None):
    # a 32x32 TIFF, with a vendor header in the FEI tag as Ciqtek writes it
    import numpy as np
    import tifffile
    from biomero_converter.TiffSource import TiffSource
    extratags = [(34682, 's', 0, header, True)] if header else []
    tifffile.imwrite(path, np.zeros((32, 32), np.uint8), extratags=extratags)
    source = TiffSource(str(path))
    source.init_metadata()
    source.close()
    return source


def test_tiff_scan_rotation(tmp_path):
    source = tiny_tiff(tmp_path / 'a.tif', '[Beam]\r\nElectricRotate=-30\r\n')
    assert source.get_rotation() == -30.0


def test_tiff_stage_position(tmp_path):
    source = tiny_tiff(tmp_path / 'a.tif', '[Stage]\r\nStagePosX=12.5\r\n')
    assert source.get_position_um() == {'x': 12500.0}


def test_tiff_pixel_size_from_field_width(tmp_path):
    source = tiny_tiff(tmp_path / 'a.tif', '[Beam]\r\nHFW=64um\r\n')
    assert source.get_pixel_size_um() == {'x': 2.0, 'y': 2.0}


def test_tiff_without_spatial_metadata(tmp_path):
    source = tiny_tiff(tmp_path / 'a.tif')
    assert (source.get_rotation(), source.get_position_um()) == (None, {})



def test_metadata_file_yaml(tmp_path):
    # a separate metadata file is mapped as the source's own metadata would be: here the scan rotation
    path = tmp_path / 'a.tif'
    tiny_tiff(path)
    metadata_file = tmp_path / 'acquisition.yaml'
    metadata_file.write_text('FEI_HELIOS:\n  Beam:\n    ElectricRotate: -30\n')
    source = create_source(str(path), metadata_file=str(metadata_file))
    source.init_metadata()
    assert source.get_rotation() == -30.0
    assert source.metadata_file == str(metadata_file)
    source.close()


def test_metadata_file_wins_where_both_give_a_value(tmp_path):
    path = tmp_path / 'a.tif'
    tiny_tiff(path, '[Beam]\r\nElectricRotate=-30\r\nHFW=64um\r\n')
    metadata_file = tmp_path / 'acquisition.json'
    metadata_file.write_text(json.dumps({'FEI_HELIOS': {'Beam': {'ElectricRotate': 15}}}))
    source = create_source(str(path), metadata_file=str(metadata_file))
    source.init_metadata()
    assert source.get_rotation() == 15.0                         # the file's
    assert source.get_pixel_size_um() == {'x': 2.0, 'y': 2.0}    # the source's own, which the file does not give
    source.close()


def test_metadata_file_xml_under_its_root_element(tmp_path):
    from biomero_converter.metadata_view import read_metadata
    path = tmp_path / 'a.tif'
    tiny_tiff(path)
    metadata_file = tmp_path / 'export.xml'
    metadata_file.write_text('<?xml version="1.0"?><Fibics version="1.0"><Scan><Ux>0.5</Ux></Scan></Fibics>')
    source = read_metadata(str(path), ('source',), metadata_file=str(metadata_file))['source']
    assert source['Fibics']['Scan']['Ux'] == 0.5


def test_metadata_file_not_metadata(tmp_path):
    path = tmp_path / 'a.tif'
    tiny_tiff(path)
    metadata_file = tmp_path / 'list.yaml'
    metadata_file.write_text('- a\n- b\n')
    with pytest.raises(ValueError):
        create_source(str(path), metadata_file=str(metadata_file))


def test_ro_crate_isa_record(tmp_path):
    record = 'https://seek.famenl.org/assays/46'
    create_ro_crate(StubSource({}), str(tmp_path), part_of=record)
    assert read_crate_graph(tmp_path)['./']['isPartOf'] == {'@id': record}


CIQTEK_HEADER = '[Beam]\r\nElectricRotate=-30\r\n'


def test_read_metadata_spatial(tmp_path):
    from biomero_converter.metadata_view import read_metadata
    tiny_tiff(tmp_path / 'a.tif', CIQTEK_HEADER)
    assert read_metadata(str(tmp_path / 'a.tif'), ('spatial',))['spatial']['rotation'] == -30.0


def test_read_metadata_source(tmp_path):
    from biomero_converter.metadata_view import read_metadata
    tiny_tiff(tmp_path / 'a.tif', CIQTEK_HEADER)
    source = read_metadata(str(tmp_path / 'a.tif'), ('source',))['source']
    assert source['FEI_HELIOS']['Beam']['ElectricRotate'] == -30


def test_read_metadata_model(tmp_path):
    from biomero_converter.metadata_view import read_metadata
    tiny_tiff(tmp_path / 'a.tif', CIQTEK_HEADER)
    model = read_metadata(str(tmp_path / 'a.tif'), ('model',))['model']
    assert model['Image']['BeamScanSettings']['Rotation'] == -30


def test_format_metadata_as_yaml():
    from biomero_converter.metadata_view import format_metadata
    assert format_metadata({'rotation': -30.0, 'position': {'x': 1.5}}) == 'rotation: -30.0\nposition:\n  x: 1.5\n'


def test_cli_prints_metadata(tmp_path, monkeypatch, capsys):
    from biomero_converter.main import main
    tiny_tiff(tmp_path / 'a.tif', CIQTEK_HEADER)
    monkeypatch.chdir(tmp_path)     # its log file
    monkeypatch.setattr('sys.argv', ['biomero-converter', '--inputfile', str(tmp_path / 'a.tif'),
                                     '--metadata', 'spatial'])
    with pytest.raises(SystemExit) as stop:
        main()
    assert stop.value.code == 0
    assert 'rotation: -30.0' in capsys.readouterr().out


def test_cli_needs_output_folder_to_convert(tmp_path, monkeypatch):
    from biomero_converter.main import main
    monkeypatch.setattr('sys.argv', ['biomero-converter', '--inputfile', str(tmp_path / 'a.tif')])
    with pytest.raises(SystemExit) as stop:
        main()
    assert stop.value.code == 2


@pytest.mark.integration
def test_tiff_acquisition_datetime():
    # the vendor's acquisition date, not the file's time; none if the metadata has none
    path = SLIDES + 'tiff/TFS Phenom Pharos.tiff'
    if not os.path.exists(path):
        pytest.skip(f'{path} is not here')
    source = create_source(path)
    source.init_metadata()
    assert source.get_acquisition_datetime() == datetime(2024, 2, 6, 13, 21, 5)

    path = SLIDES + 'tiff/Zeiss Supra55 Fibics ATLAS.tif'
    if os.path.exists(path):
        source = create_source(path)
        source.init_metadata()
        assert source.get_acquisition_datetime() is None
