# Molecular Devices ImageXpress HCS.ai acquisitions (MetaXpress Acquire): a .jdce (JSON) file and a CSV of the image
# files per experiment folder. Layout as read by fractal-uzh-converters (BSD-3-Clause,
# https://github.com/fractal-analytics-platform/fractal-uzh-converters/tree/main/src/fractal_uzh_converters/imagexpress_hcs)

import csv
import glob
import json
import logging
import os.path

import numpy as np
from tifffile import TiffFile, imread

from biomero_converter.ImageSource import ImageSource
from biomero_converter.util import parse_datetime, redimension_data


PROTOCOL_EXTENSION = '.mxprotocol'
# the experiment folders MetaXpress writes, the first present used by default: the Z stacks, else the images (or their
# projections, where it also wrote the Z stacks); montages (stitched fields) only when selected
EXPERIMENT_FOLDERS = ('experiment_z_stack', 'experiment', 'experiment_montage')


class ImageXpressSource(ImageSource):
    """
    Loads image and metadata from a Molecular Devices ImageXpress HCS.ai acquisition: a folder holding a
    .mxprotocol file and its experiment folders, each with a .jdce file (the acquisition settings), a CSV of its
    image files (well, field, channel, z, time point, stage position) and the TIFF files themselves.
    """
    def __init__(self, uri, metadata={}, experiment=None):
        """
        Initialize ImageXpressSource.

        Args:
            uri (str): Path to the acquisition folder or its .mxprotocol file.
            metadata (dict): Optional metadata dictionary.
            experiment (str, optional): The experiment folder to read: 'experiment_z_stack' (Z stacks),
                'experiment' (single planes, or the projections of the Z stacks) or 'experiment_montage' (stitched
                fields). Default: experiment_z_stack if present, else experiment.
        """
        super().__init__(uri, metadata)
        if uri.lower().endswith(PROTOCOL_EXTENSION):
            uri = os.path.dirname(uri)
        self.folder = uri
        self.experiment = experiment
        self.dim_order = 'tczyx'

    @staticmethod
    def is_imagexpress(uri):
        """
        Check if the input is an ImageXpress HCS.ai acquisition: a .mxprotocol file or a folder holding one.
        """
        if uri.lower().endswith(PROTOCOL_EXTENSION):
            return True
        return os.path.isdir(uri) and len(glob.glob(os.path.join(glob.escape(uri), '*' + PROTOCOL_EXTENSION))) > 0

    def init_metadata(self):
        self.experiment_folder = self._get_experiment_folder()
        jdce_filenames = glob.glob(os.path.join(glob.escape(self.experiment_folder), '*.jdce'))
        if not jdce_filenames:
            raise ValueError(f'No .jdce file found in {self.experiment_folder}')
        with open(jdce_filenames[0], encoding='utf-8-sig') as file:
            self.jdce = json.load(file)
        csv_filenames = sorted(glob.glob(os.path.join(glob.escape(self.experiment_folder), 'image_metadata_*.csv')))
        if not csv_filenames:
            raise ValueError(f'No image_metadata CSV file found in {self.experiment_folder}')
        records = []
        for csv_filename in csv_filenames:
            with open(csv_filename, newline='', encoding='utf-8-sig') as file:
                records.extend(csv.DictReader(file))
        if not records:
            raise ValueError(f'No images listed in {csv_filenames}')
        self._init_records(records)
        self._init_image_metadata()
        return self.metadata

    def _get_experiment_folder(self):
        if self.experiment:
            folder = os.path.join(self.folder, self.experiment)
            if not os.path.isdir(folder):
                raise ValueError(f'Experiment folder {self.experiment} not found in {self.folder}')
            return folder
        for experiment in EXPERIMENT_FOLDERS[:2]:
            folder = os.path.join(self.folder, experiment)
            if os.path.isdir(folder):
                self.experiment = experiment
                return folder
        raise ValueError(f'No experiment folder ({", ".join(EXPERIMENT_FOLDERS[:2])}) found in {self.folder}')

    def _init_records(self, records):
        """
        Index the image files by well, field and (t, c, z), and keep the stage position of each field.
        """
        self.images = {}       # well_id: {field: {(t, c, z): filename}}
        self.field_positions = {}   # well_id: {field: {'x', 'y', 'z'} µm}
        well_rows_cols = {}
        time_points, channels, zs = set(), set(), set()
        sizes = set()
        for record in records:
            row_index, col = int(record['Row']), int(record['Column'])
            row = chr(ord('A') + row_index - 1)
            well_id = f'{row}{col}'
            well_rows_cols[well_id] = (row, col)
            field = int(record['Field'])
            t, c, z = int(record['Timepoint']), int(record['Wavelength']), int(record['ZIndex'])
            time_points.add(t)
            channels.add(c)
            zs.add(z)
            sizes.add((int(record['ImageSizeYPx']), int(record['ImageSizeXPx'])))
            filename = os.path.join(self.experiment_folder, record['ImageSubFolderPath'], record['ImageFileName'])
            self.images.setdefault(well_id, {}).setdefault(field, {})[(t, c, z)] = filename
            positions = self.field_positions.setdefault(well_id, {})
            if field not in positions:
                positions[field] = get_record_position(record)
        if len(sizes) > 1:
            raise ValueError(f'Images of different sizes in {self.experiment_folder}: {sorted(sizes)}')

        self.wells = sorted(self.images, key=lambda well_id: (well_rows_cols[well_id][0], well_rows_cols[well_id][1]))
        self.rows = sorted({row for row, _ in well_rows_cols.values()})
        self.columns = [str(col) for col in sorted({col for _, col in well_rows_cols.values()})]
        self.fields = sorted({field for fields in self.images.values() for field in fields})
        self.time_points = sorted(time_points)
        self.channel_indices = sorted(channels)
        self.zs = sorted(zs)
        height, width = sizes.pop()
        self.shape = (len(self.time_points), len(self.channel_indices), len(self.zs), height, width)
        self.shapes = [self.shape]
        self.scales = [1]
        self.nchannels = len(self.channel_indices)
        missing = [well_id for well_id, fields in self.images.items() if len(fields) < len(self.fields)]
        if missing:
            logging.warning(f'Wells {missing} have fewer than {len(self.fields)} fields: their missing fields are empty')
        first_filename = next(iter(next(iter(self.images[self.wells[0]].values())).values()))
        with TiffFile(first_filename) as tiff:
            page = tiff.pages.first
            self.dtype = page.dtype
            self.bits_per_pixel = page.bitspersample

    def _init_image_metadata(self):
        image_stack = self.jdce.get('ImageStack', {})
        protocol = image_stack.get('AutoLeadAcquisitionProtocol', {})
        calibration = protocol.get('ObjectiveCalibration', {})
        self.pixel_size = {}
        if calibration.get('PixelWidth'):
            self.pixel_size['x'] = calibration['PixelWidth']
            self.pixel_size['y'] = calibration.get('PixelHeight') or calibration['PixelWidth']
        if len(self.zs) > 1:
            z_step = protocol.get('PlateMap', {}).get('ZDimensionParameters', {}).get('Step')
            if not z_step:
                z_steps = [wavelength.get('ZStep') for wavelength in protocol.get('Wavelengths', [])]
                z_step = next((step for step in z_steps if step), None)
            if z_step:
                self.pixel_size['z'] = z_step

        wavelengths = {wavelength.get('Index'): wavelength for wavelength in protocol.get('Wavelengths', [])}
        self.channels = []
        for index in self.channel_indices:
            wavelength = wavelengths.get(index, {})
            emission = wavelength.get('EmissionFilter', {})
            excitation = wavelength.get('ExcitationFilter', {})
            channel = {}
            if emission.get('Name'):
                channel['label'] = emission['Name']
            if emission.get('Wavelength'):
                channel['emission_wavelength'] = emission['Wavelength']
                channel['emission_wavelength_unit'] = emission.get('Unit', 'nm')
            if excitation.get('Wavelength'):
                channel['excitation_wavelength'] = excitation['Wavelength']
                channel['excitation_wavelength_unit'] = excitation.get('Unit', 'nm')
            self.channels.append(channel)

        creation = image_stack.get('Creation', {})
        self.acquisition_datetime = None
        if creation.get('Date'):
            self.acquisition_datetime = parse_datetime(f"{creation['Date']} {creation.get('Time', '')}".strip())

        application = image_stack.get('Application', {})
        self.acquisition_metadata = {'manufacturer': 'Molecular Devices'}
        if calibration.get('ObjectiveName'):
            self.acquisition_metadata['Instrument'] = {'Objective': {'Model': calibration['ObjectiveName']}}
        if application.get('Name'):
            self.acquisition_metadata['AcquisitionSoftware'] = {'Name': application['Name'],
                                                                'Version': application.get('SoftwareLabel')}
        # all of the acquisition settings, but the list of its metadata files
        self.source_metadata = {**self.acquisition_metadata,
                                'ImageStack': {key: value for key, value in image_stack.items()
                                               if key != 'ImageMetadataFiles'}}

    def is_screen(self):
        return True

    def get_data(self, dim_order, level=0, well_id=None, field_id=None, **kwargs):
        well_id = well_id if well_id is not None else self.wells[0]
        field = int(field_id) if field_id is not None else self.fields[0]
        filenames = self.images[well_id].get(field, {})
        data = np.zeros(self.shape, dtype=self.dtype)
        for (t, c, z), filename in filenames.items():
            data[self.time_points.index(t), self.channel_indices.index(c), self.zs.index(z)] = imread(filename)
        return redimension_data(data, self.dim_order, dim_order)

    def get_name(self):
        return os.path.basename(os.path.normpath(self.folder))

    def get_pixel_size_um(self):
        return self.pixel_size

    def get_position_um(self, well_id=None):
        return self.get_field_position_um(well_id if well_id is not None else self.wells[0], self.fields[0])

    def get_field_position_um(self, well_id, field_id):
        return self.field_positions.get(well_id, {}).get(int(field_id), {})

    def get_channels(self):
        return self.channels

    def is_rgb(self):
        return False

    def get_rows(self):
        return self.rows

    def get_columns(self):
        return self.columns

    def get_wells(self):
        return self.wells

    def get_time_points(self):
        return self.time_points

    def get_fields(self):
        return self.fields

    def get_acquisitions(self):
        if self.acquisition_datetime is None:
            return []
        date = self.acquisition_datetime.isoformat()
        plate_id = self.jdce.get('ImageStack', {}).get('PlateId') or self.get_name()
        return [{'id': 0, 'name': plate_id, 'description': f'ImageXpress {self.experiment}',
                 'date_created': date, 'date_modified': date}]

    def get_acquisition_datetime(self):
        return self.acquisition_datetime

    def get_acquisition_metadata(self):
        return self.acquisition_metadata

    def get_source_metadata(self):
        return self.source_metadata


def get_record_position(record):
    """
    Get the stage position (µm) of an image record: its absolute position, else its offset in the well.
    """
    position = {}
    for dim in 'xyz':
        value = record.get(f'Position{dim.upper()}Um')
        if value in (None, '') and dim != 'z':
            value = record.get(f'FieldOffsetPoint{dim.upper()}')
        if value not in (None, ''):
            position[dim] = float(value)
    return position
