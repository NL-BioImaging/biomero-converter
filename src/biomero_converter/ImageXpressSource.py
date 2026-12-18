# Molecular Devices ImageXpress HCS.ai acquisitions (MetaXpress Acquire): a .jdce (JSON) file and a CSV of the image
# files per experiment folder. Layout as read by fractal-uzh-converters (BSD-3-Clause,
# https://github.com/fractal-analytics-platform/fractal-uzh-converters/tree/main/src/fractal_uzh_converters/imagexpress_hcs)

import csv
from datetime import timedelta
import json
import logging
import os.path
import re

import numpy as np
from tifffile import TiffFile, imread

from biomero_converter.color_conversion import hexrgb_to_rgba
from biomero_converter.ImageSource import ImageSource
from biomero_converter.util import parse_datetime, redimension_data


PROTOCOL_EXTENSION = '.mxprotocol'
JDCE_EXTENSION = '.jdce'
# the experiment folders MetaXpress writes, the first present used by default: the Z stacks, else the images (or their
# projections, where it also wrote the Z stacks); montages (stitched fields) only when selected
EXPERIMENT_FOLDERS = ('experiment_z_stack', 'experiment', 'experiment_montage')
# protocol settings left out of the metadata: the map of selectable wells and sites (the images have their position)
PROTOCOL_LAYOUT_KEYS = ('wellsSitesData',)
# environment columns of the image CSV, as named in the metadata
ENVIRONMENT_COLUMNS = {'TemperatureC': 'Temperature (C)', 'CO2': 'CO2 (%)', 'O2Level': 'O2 (%)'}


class ImageXpressSource(ImageSource):
    """
    Loads image and metadata from a Molecular Devices ImageXpress HCS.ai acquisition: a folder holding a
    .mxprotocol file and its experiment folders, each with a .jdce file (the acquisition settings), a CSV of its
    image files (well, field, channel, z, time point, stage position) and the TIFF files themselves.
    Also a single folder holding these without a .mxprotocol file, as IN Cell Analyzer plates are converted to.
    """
    def __init__(self, uri, metadata={}, experiment=None):
        """
        Initialize ImageXpressSource.

        Args:
            uri (str): Path to the acquisition folder, its .mxprotocol file, or one of its experiment folders or
                the .jdce file in it (then that experiment is read).
            metadata (dict): Optional metadata dictionary.
            experiment (str, optional): The experiment folder to read: 'experiment_z_stack' (Z stacks),
                'experiment' (single planes, or the projections of the Z stacks) or 'experiment_montage' (stitched
                fields). Default: experiment_z_stack if present, else experiment.
        """
        super().__init__(uri, metadata)
        if uri.lower().endswith(PROTOCOL_EXTENSION):
            uri = os.path.dirname(os.path.abspath(uri))
        elif uri.lower().endswith(JDCE_EXTENSION):
            uri = os.path.dirname(os.path.abspath(uri))
        if find_files(uri, JDCE_EXTENSION):
            # the folder of a .jdce file: an experiment folder of an acquisition, else all there is
            parent, name = os.path.split(os.path.abspath(uri))
            if name in EXPERIMENT_FOLDERS:
                uri = parent
                experiment = experiment or name
        self.folder = uri
        self.experiment = experiment
        self.dim_order = 'tczyx'

    @staticmethod
    def is_imagexpress(uri):
        """
        Check if the input is an ImageXpress HCS.ai acquisition: a .mxprotocol or .jdce file, or a folder holding
        one, or experiment folders with a .jdce file.
        """
        if uri.lower().endswith((PROTOCOL_EXTENSION, JDCE_EXTENSION)):
            return True
        if not os.path.isdir(uri):
            return False
        return (len(find_files(uri, PROTOCOL_EXTENSION)) > 0 or len(find_files(uri, JDCE_EXTENSION)) > 0
                or any(find_files(os.path.join(uri, experiment), JDCE_EXTENSION)
                       for experiment in EXPERIMENT_FOLDERS))

    def init_metadata(self):
        self.experiment_folder = self._get_experiment_folder()
        jdce_filenames = find_files(self.experiment_folder, JDCE_EXTENSION)
        if not jdce_filenames:
            raise ValueError(f'No .jdce file found in {self.experiment_folder}')
        with open(jdce_filenames[0], encoding='utf-8-sig') as file:
            self.jdce = json.load(file)
        # the .jdce names them: image_metadata_1.csv, or ImageMetadata_1.csv
        csv_filenames = [os.path.join(self.experiment_folder, os.path.basename(filename))
                         for filename in self.jdce.get('ImageStack', {}).get('ImageMetadataFiles') or []]
        if not csv_filenames or not all(os.path.isfile(filename) for filename in csv_filenames):
            csv_filenames = [filename for filename in find_files(self.experiment_folder, '.csv')
                             if os.path.basename(filename).lower().replace('_', '').startswith('imagemetadata')]
        if not csv_filenames:
            raise ValueError(f'No image metadata CSV file found in {self.experiment_folder}')
        records = []
        for csv_filename in csv_filenames:
            with open(csv_filename, newline='', encoding='utf-8-sig') as file:
                records.extend(csv.DictReader(file))
        if not records:
            raise ValueError(f'No images listed in {csv_filenames}')
        self.protocol = self._read_protocol()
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
        if find_files(self.folder, JDCE_EXTENSION):
            return self.folder
        raise ValueError(f'No experiment folder ({", ".join(EXPERIMENT_FOLDERS[:2])}) found in {self.folder}')

    def _read_protocol(self):
        """
        Read the acquisition settings of the .mxprotocol file ({} without one).
        """
        filenames = find_files(self.folder, PROTOCOL_EXTENSION)
        if not filenames:
            logging.warning(f'No {PROTOCOL_EXTENSION} file found in {self.folder}: its metadata is left out')
            return {}
        with open(filenames[0], encoding='utf-8-sig') as file:
            # its other part, acquisitionEngineProtocol, is the same settings as commands for the instrument
            return json.load(file).get('uiModel') or {}

    def _init_records(self, records):
        """
        Index the image files by well, field and (t, c, z), and keep the stage position of each field.
        """
        self.images = {}       # well_id: {field: {(t, c, z): filename}}
        self.records = {}      # well_id: {field: {(t, c, z): CSV record}}
        well_rows_cols = {}
        time_points, channels, zs = set(), set(), set()
        sizes = set()
        for record in records:
            row_index, col = int(record['Row']), int(record['Column'])
            if row_index > 26:
                raise ValueError(f'{self.experiment_folder}: plates of more than 26 rows are not supported')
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
            self.records.setdefault(well_id, {}).setdefault(field, {})[(t, c, z)] = record

        self.wells = sorted(self.images, key=lambda well_id: (well_rows_cols[well_id][0], well_rows_cols[well_id][1]))
        self.rows = sorted({row for row, _ in well_rows_cols.values()})
        self.columns = [str(col) for col in sorted({col for _, col in well_rows_cols.values()})]
        self.fields = sorted({field for fields in self.images.values() for field in fields})
        self.time_points = sorted(time_points)
        self.channel_indices = sorted(channels)
        self.zs = sorted(zs)
        height, width = self._get_image_size(sizes)
        self.shape = (len(self.time_points), len(self.channel_indices), len(self.zs), height, width)
        self.shapes = [self.shape]
        self.scales = [1]
        self.nchannels = len(self.channel_indices)
        missing = [well_id for well_id, fields in self.images.items() if len(fields) < len(self.fields)]
        if missing:
            logging.warning(f'Wells {missing} have fewer than {len(self.fields)} fields: their missing fields are empty')
        nplanes = int(np.prod(self.shape[:3]))
        npartial = sum(len(planes) < nplanes for fields in self.images.values() for planes in fields.values())
        if npartial:
            logging.warning(f'{npartial} field(s) have fewer than {nplanes} planes (t, c, z): '
                            f'their missing planes are empty')

        # the tags of each channel's first image: they hold the instrument's state, per channel
        self.image_tags = {}    # channel: MetaSeries metadata
        for well_id in self.wells:
            for field in sorted(self.images[well_id]):
                for (t, c, z), filename in sorted(self.images[well_id][field].items()):
                    if c not in self.image_tags:
                        with TiffFile(filename) as tiff:
                            self.image_tags[c] = tiff.metaseries_metadata or {}
                            if len(self.image_tags) == 1:
                                self.dtype = tiff.pages.first.dtype
                                self.bits_per_pixel = tiff.pages.first.bitspersample
            if len(self.image_tags) == self.nchannels:
                break

        all_records = [record for fields in self.records.values() for planes in fields.values()
                       for record in planes.values()]
        self.environment = {}
        for column, name in ENVIRONMENT_COLUMNS.items():
            values = [float(record[column]) for record in all_records if record.get(column)]
            if values:
                self.environment[name] = {'min': min(values), 'max': max(values),
                                          'mean': round(sum(values) / len(values), 3)}
        times = [float(record['TimeStampSec']) for record in all_records if record.get('TimeStampSec')]
        self.start_time, self.end_time = (min(times), max(times)) if times else (None, None)

    def _get_image_size(self, sizes):
        """
        Get the size (height, width) of the images from those the CSV gives: the largest, as montages differ in size
        (smaller ones are filled up with zeros). Where the CSV gives one size (or none: 0), that of the first image
        file is leading.
        """
        if len(sizes) == 1:
            fields = self.images[self.wells[0]]
            planes = fields[min(fields)]
            with TiffFile(planes[min(planes)]) as tiff:
                return tiff.pages.first.shape[:2]
        size = tuple(max(lengths) for lengths in zip(*sizes))
        logging.warning(f'Images of different sizes in {self.experiment_folder}: {sorted(sizes)} (height, width): '
                        f'the smaller ones are filled up with zeros (right, bottom) to {size}')
        return size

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
        # the protocol's settings per channel, by name (the filter name in the .jdce)
        channel_settings = {settings.get('channelName'): settings
                            for settings in self.protocol.get('settingsList') or []}
        light_path = self.protocol.get('lightPathModeInfo') or {}
        self.channels = []
        self.exposure_times = {}    # channel: exact exposure time (ms)
        for index in self.channel_indices:
            wavelength = wavelengths.get(index, {})
            emission = get_filter(wavelength.get('EmissionFilter'))
            excitation = get_filter(wavelength.get('ExcitationFilter'))
            channel = {}
            if emission.get('Name'):
                channel['label'] = emission['Name']
            if emission.get('Wavelength'):
                channel['emission_wavelength'] = emission['Wavelength']
                channel['emission_wavelength_unit'] = emission.get('Unit', 'nm')
            # MetaXpress writes the emission wavelength for both: then it says nothing about the excitation
            if excitation.get('Wavelength') and excitation['Wavelength'] != emission.get('Wavelength'):
                channel['excitation_wavelength'] = excitation['Wavelength']
                channel['excitation_wavelength_unit'] = excitation.get('Unit', 'nm')
            settings = channel_settings.get(channel.get('label'), {})
            if settings.get('displayColorHex'):
                channel['color'] = hexrgb_to_rgba(settings['displayColorHex'])
            mode = light_path.get('mode', '').lower()
            if mode.startswith('confocal'):
                # the confocal option (IXConfocal) is a spinning disk of pinholes
                channel['acquisition_mode'] = 'SpinningDiskConfocal'
                pinhole = re.search(r'([\d.]+)\s*[uµμ]m', light_path.get('name') or '')
                if pinhole:
                    channel['pinhole_size'] = float(pinhole.group(1))
                    channel['pinhole_size_unit'] = 'µm'
            elif mode.startswith('widefield'):
                channel['acquisition_mode'] = 'WideField'
            self.channels.append(channel)
            exposure = re.match(r'([\d.]+)\s*ms', str(self.image_tags.get(index, {}).get('PlaneInfo', {})
                                                      .get('Exposure Time', '')))
            self.exposure_times[index] = float(exposure.group(1)) if exposure else settings.get('exposureTimeMs')

        creation = image_stack.get('Creation', {})
        self.acquisition_datetime = None
        if creation.get('Date'):
            self.acquisition_datetime = parse_datetime(f"{creation['Date']} {creation.get('Time', '')}".strip())

        # the whole plate, not only the rows and columns imaged
        plate = protocol.get('Plate', {})
        nrows, ncolumns = plate.get('Rows') or 0, plate.get('Columns') or 0
        if nrows >= ord(self.rows[-1]) - ord('A') + 1 and ncolumns >= int(self.columns[-1]):
            self.rows = [chr(ord('A') + index) for index in range(nrows)]
            self.columns = [str(index + 1) for index in range(ncolumns)]

        application = image_stack.get('Application', {})
        objective = {'Model': calibration.get('ObjectiveName')}
        protocol_objective = self.protocol.get('objective') or {}
        if protocol_objective.get('name') in (None, objective['Model']):
            objective['NominalMagnification'] = protocol_objective.get('magnification')
            objective['LensNA'] = protocol_objective.get('numericalAperture')
        instrument = {'Objective': {key: value for key, value in objective.items() if value is not None}}
        detector = {}
        if self.protocol.get('cameraName'):
            detector['Model'] = self.protocol['cameraName']
        if self.protocol.get('cameraBinningCount'):
            detector['Binning'] = f"{self.protocol['cameraBinningCount']}x{self.protocol['cameraBinningCount']}"
        if detector:
            instrument['Detector'] = detector

        self.acquisition_metadata = {'manufacturer': 'Molecular Devices'}
        serial_number = (self.protocol.get('labwareDefinition') or {}).get('instrumentSerialNumber')
        if serial_number:
            self.acquisition_metadata['serial_number'] = serial_number
        if any(key.startswith('HCS.ai') for tags in self.image_tags.values() for key in tags.get('PlaneInfo', {})):
            self.acquisition_metadata['model'] = 'ImageXpress HCS.ai'
        elif (application.get('Name') or '').startswith('IN Cell Analyzer'):
            # a converted acquisition of another instrument, which is named as the application
            self.acquisition_metadata['manufacturer'] = 'GE Healthcare'
            self.acquisition_metadata['model'] = application['Name']
        self.acquisition_metadata['Instrument'] = instrument
        if application.get('Name'):
            self.acquisition_metadata['AcquisitionSoftware'] = {'Name': application['Name'],
                                                                'Version': application.get('SoftwareLabel')}
        # all of the metadata as the files give it, but the list of metadata files and the per-plane values
        self.acquisition_metadata['ImageStack'] = {key: value for key, value in image_stack.items()
                                                   if key != 'ImageMetadataFiles'}
        self.acquisition_metadata['Protocol'] = {key: value for key, value in self.protocol.items()
                                                 if key not in PROTOCOL_LAYOUT_KEYS}
        self.acquisition_metadata['Environment'] = self.environment
        self.acquisition_metadata['ChannelImageTags'] = {
            channel.get('label', str(index)): self.image_tags.get(index, {})
            for index, channel in zip(self.channel_indices, self.channels)}

        # and, for the metadata model, the image in the OME layout it maps
        image = {'Pixels': {'Channel': [get_ome_channel(channel) for channel in self.channels]}}
        for axis, size in self.pixel_size.items():
            image['Pixels'][f'PhysicalSize{axis.upper()}'] = size
            image['Pixels'][f'PhysicalSize{axis.upper()}Unit'] = 'µm'
        if self.acquisition_datetime is not None:
            image['AcquisitionDate'] = self.acquisition_datetime.isoformat()
        if self.protocol.get('description'):
            image['Description'] = self.protocol['description']
        imaging_environment = {}
        if 'Temperature (C)' in self.environment:
            imaging_environment['Temperature'] = self.environment['Temperature (C)']['mean']
            imaging_environment['TemperatureUnit'] = '°C'
        if 'CO2 (%)' in self.environment:
            imaging_environment['CO2Percent'] = round(self.environment['CO2 (%)']['mean'] / 100, 6)    # a fraction
        if imaging_environment:
            image['ImagingEnvironment'] = imaging_environment
        self.source_metadata = {**self.acquisition_metadata, 'Image': image}

    def is_screen(self):
        return True

    def get_data(self, dim_order, level=0, well_id=None, field_id=None, **kwargs):
        well_id = well_id if well_id is not None else self.wells[0]
        field = int(field_id) if field_id is not None else self.fields[0]
        filenames = self.images[well_id].get(field, {})
        data = np.zeros(self.shape, dtype=self.dtype)
        for (t, c, z), filename in filenames.items():
            image = imread(filename)
            height, width = image.shape
            if height > self.shape[-2] or width > self.shape[-1]:
                raise ValueError(f'{filename}: image size {image.shape} is larger than {self.shape[-2:]}')
            data[self.time_points.index(t), self.channel_indices.index(c), self.zs.index(z), :height, :width] = image
        return redimension_data(data, self.dim_order, dim_order)

    def get_name(self):
        return os.path.basename(os.path.normpath(self.folder))

    def get_pixel_size_um(self):
        return self.pixel_size

    def get_position_um(self, well_id=None):
        return self.get_field_position_um(well_id if well_id is not None else self.wells[0], self.fields[0])

    def get_field_position_um(self, well_id, field_id):
        planes = self.records.get(well_id, {}).get(int(field_id), {})
        # that of its first plane: the bottom of a Z stack
        return get_record_position(planes[min(planes)]) if planes else {}

    def get_plane_metadata(self, well_id=None, field_id=None):
        well_id = well_id if well_id is not None else self.wells[0]
        field = int(field_id) if field_id is not None else self.fields[0]
        planes = {}
        for (t, c, z), record in self.records.get(well_id, {}).get(field, {}).items():
            plane = {'position': get_record_position(record)}
            if record.get('ExposureTimeMs'):
                exposure = float(record['ExposureTimeMs'])
                exact = self.exposure_times.get(c)
                # the CSV gives whole milliseconds, rounded down: the exact time where it is the same
                if exact is not None and int(exact) == exposure:
                    exposure = exact
                plane['exposure_time'] = round(exposure / 1000, 9)
            if record.get('TimeStampSec'):
                plane['delta_t'] = round(float(record['TimeStampSec']) - self.start_time, 3)
            planes[self.time_points.index(t), self.channel_indices.index(c), self.zs.index(z)] = plane
        return planes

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
        instrument = self.acquisition_metadata.get('model', 'ImageXpress')
        return [{'id': 0, 'name': plate_id,
                 'description': f'ImageXpress {self.experiment}' if self.experiment else instrument,
                 'date_created': date, 'date_modified': date}]

    def get_acquisition_datetime(self):
        return self.acquisition_datetime

    def get_acquisition_end_datetime(self):
        if self.acquisition_datetime is None or self.start_time is None:
            return None
        return self.acquisition_datetime + timedelta(seconds=self.end_time - self.start_time)

    def get_acquisition_metadata(self):
        return self.acquisition_metadata

    def get_source_metadata(self):
        return self.source_metadata


def find_files(folder, extension):
    """
    Get the files in a folder with an extension (in lower or upper case), sorted.
    """
    if not os.path.isdir(folder):
        return []
    return [os.path.join(folder, filename) for filename in sorted(os.listdir(folder))
            if filename.lower().endswith(extension)]


def get_filter(optical_filter):
    """
    Get a filter of the .jdce with its wavelength as a number (some give it as text), left out if it is none.
    """
    optical_filter = dict(optical_filter or {})
    try:
        wavelength = float(optical_filter.get('Wavelength'))
        optical_filter['Wavelength'] = int(wavelength) if wavelength.is_integer() else wavelength
    except (TypeError, ValueError):
        optical_filter.pop('Wavelength', None)
    return optical_filter


def get_ome_channel(channel):
    """
    Get a channel (as get_channels() gives it) with the attribute names of OME-XML.
    """
    names = {'label': 'Name', 'emission_wavelength': 'EmissionWavelength',
             'excitation_wavelength': 'ExcitationWavelength', 'acquisition_mode': 'AcquisitionMode',
             'pinhole_size': 'PinholeSize'}
    ome_channel = {}
    for key, name in names.items():
        if key in channel:
            ome_channel[name] = channel[key]
            if f'{key}_unit' in channel:
                ome_channel[f'{name}Unit'] = channel[f'{key}_unit']
    return ome_channel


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
