# Nikon NIS-Elements .nd2 files, read with nd2 (https://github.com/tlambert03/nd2)
# Well assignment from point names follows nd2_converter
# (https://github.com/Leiden-Cell-Observatory/OMERO_scripts/tree/main/python/nd2_converter)

from collections import OrderedDict
import logging
import os.path
import re

import dask.array as da
import dateutil.parser
import nd2
import numpy as np

from biomero_converter.color_conversion import int_to_rgba
from biomero_converter.ImageSource import ImageSource
from biomero_converter.ome_tiff_util import metadata_to_dict
from biomero_converter.util import ensure_list, get_filetitle, parse_datetime, redimension_data, without_keys


# a point named after its well: row letter and column number, then optionally a separator and more (B02_0000, E8.1);
# a letter right after the number is another kind of name (N1A, N1B: cells)
POINT_WELL_PATTERN = re.compile(r'^([A-Za-z])(\d{1,3})(?:[^0-9A-Za-z].*)?$')
# a file named after its well, as written by a NIS-Elements JOBS plate acquisition (WellB02_..., WellB02_PointB02_0001_...)
FILENAME_WELL_PATTERN = re.compile(r'Well([A-Za-z])(\d{1,3})(?!\d)')
# what only lays out the pixel data, and the per-frame records
OME_LAYOUT_KEYS = ('TiffData', 'BinData', 'BigEndian', 'Interleaved', 'Plane', 'MetadataOnly')
# number of files kept open while reading a plate of many files
MAX_OPEN_FILES = 8


class Nd2Source(ImageSource):
    """
    Loads image and metadata from Nikon NIS-Elements .nd2 files.

    The input is a single .nd2 file or a folder holding .nd2 files (searched recursively), all of the same
    acquisition. If every position (XY point) can be assigned to a well, the input is a plate: a whole plate in a
    single file (its points named after their wells, e.g. B02_0000), or a JOBS plate acquisition of one file per
    well (WellB02_...nd2) or per point (WellB02_PointB02_0001_...nd2). A well's positions are its fields, in file
    and point order. Otherwise each position is a separate image, selected by its index (position).
    """
    def __init__(self, uri, metadata={}, position=None):
        """
        Initialize Nd2Source.

        Args:
            uri (str): Path to the .nd2 file or a folder of .nd2 files.
            metadata (dict): Optional metadata dictionary.
            position (int, optional): Index of the position to read when the input is not a plate (default: 0).
        """
        super().__init__(uri, metadata)
        self.position_index = position
        self.files = OrderedDict()   # open ND2File per path, the last read last
        self.dim_order = 'tczyx'

    @staticmethod
    def get_filenames(uri):
        """
        Get the .nd2 files of the input: the file itself, or those in the folder (recursively), in natural order.
        """
        if os.path.isdir(uri):
            filenames = [os.path.join(root, filename)
                         for root, _, filenames in os.walk(uri)
                         for filename in filenames if filename.lower().endswith('.nd2')]
            if not filenames:
                raise ValueError(f'No .nd2 files found in {uri}')
            return sorted(filenames, key=natural_sort_key)
        return [uri]

    @staticmethod
    def is_nd2_folder(uri):
        """
        Check if the input is a folder holding .nd2 files.
        """
        if not os.path.isdir(uri):
            return False
        return any(filename.lower().endswith('.nd2') for _, _, filenames in os.walk(uri) for filename in filenames)

    @staticmethod
    def get_position_count(uri):
        """
        Get the number of positions to convert separately: those of an input that is not a plate (0 for a plate).
        """
        source = Nd2Source(uri)
        try:
            source.init_metadata()
            return 0 if source.is_screen() else len(source.positions)
        finally:
            source.close()

    def init_metadata(self):
        self.filenames = self.get_filenames(self.uri)
        self.positions = []
        sizes0 = None
        for filename in self.filenames:
            nd2file = self._open(filename)
            sizes = {axis: size for axis, size in nd2file.sizes.items() if axis != 'P'}
            if sizes0 is None:
                sizes0 = sizes
                self._init_image_metadata(nd2file)
            elif sizes != sizes0:
                raise ValueError(f'{filename} has dimensions {sizes}, different from those of '
                                 f'{self.filenames[0]}: {sizes0}')
            self.positions.extend(self._read_positions(filename, nd2file))

        self._assign_wells()
        if self.is_plate:
            self._init_plate()
        else:
            if self.position_index is None:
                if len(self.positions) > 1:
                    logging.warning(f'{self.uri} holds {len(self.positions)} positions that are not wells of a '
                                    f'plate; reading position 0 (select one by its index: position)')
                self.position_index = 0
            if not 0 <= self.position_index < len(self.positions):
                raise ValueError(f'Invalid position {self.position_index}: {self.uri} has '
                                 f'{len(self.positions)} positions')
            self.position = self.positions[self.position_index]
        return self.metadata

    def _open(self, filename):
        nd2file = self.files.pop(filename, None)
        if nd2file is None:
            nd2file = nd2.ND2File(filename)
            while len(self.files) >= MAX_OPEN_FILES:
                _, oldest = self.files.popitem(last=False)
                oldest.close()
        self.files[filename] = nd2file
        return nd2file

    def _init_image_metadata(self, nd2file):
        sizes = nd2file.sizes
        if 'S' in sizes and 'C' in sizes and sizes['C'] > 1:
            raise ValueError(f'{nd2file.path}: images of several channels of RGB samples are not supported')
        self.is_rgb_channels = 'S' in sizes
        self.dtype = np.dtype(nd2file.dtype)
        self.bits_per_pixel = nd2file.attributes.bitsPerComponentSignificant

        nt = sizes.get('T', 1)
        nc = sizes.get('S', 1) if self.is_rgb_channels else sizes.get('C', 1)
        nz = sizes.get('Z', 1)
        self.shape = (nt, nc, nz, sizes['Y'], sizes['X'])
        self.shapes = [self.shape]
        self.scales = [1]
        self.nchannels = nc

        voxel_size = nd2file.voxel_size()
        self.pixel_size = {'x': voxel_size.x, 'y': voxel_size.y}
        if nz > 1:
            self.pixel_size['z'] = voxel_size.z

        self.channels = []
        if not self.is_rgb_channels:
            for channel_meta in (nd2file.metadata.channels or []):
                channel0 = channel_meta.channel
                channel = {'label': channel0.name}
                if channel0.colorRGBA is not None:
                    channel['color'] = bgr_to_rgba(channel0.colorRGBA)
                if channel0.emissionLambdaNm:
                    channel['emission_wavelength'] = channel0.emissionLambdaNm
                    channel['emission_wavelength_unit'] = 'nm'
                if channel0.excitationLambdaNm:
                    channel['excitation_wavelength'] = channel0.excitationLambdaNm
                    channel['excitation_wavelength_unit'] = 'nm'
                self.channels.append(channel)

        self.source_metadata = {'manufacturer': 'Nikon'}
        self.acquisition_datetime = None
        try:
            ome_metadata = metadata_to_dict(nd2file.ome_metadata().to_xml())
        except Exception as error:
            logging.warning(f'{nd2file.path}: could not read its OME metadata: {error}')
            ome_metadata = {}
        if ome_metadata.get('Instrument'):
            self.source_metadata['Instrument'] = ome_metadata['Instrument']
        else:
            self.source_metadata['Instrument'] = get_instrument_metadata(nd2file)
        images = ensure_list(ome_metadata.get('Image') or [])
        if images:
            # the first image (position): the others have the same settings
            image = images[0]
            self.acquisition_datetime = parse_datetime(image.get('AcquisitionDate'))
            image = without_keys(image, OME_LAYOUT_KEYS)
            if isinstance(image.get('Pixels'), dict):
                image['Pixels'] = without_keys(image['Pixels'], OME_LAYOUT_KEYS)
            self.source_metadata['Image'] = image
        if self.acquisition_datetime is None:
            self.acquisition_datetime = parse_text_date(nd2file.text_info.get('date'))
        self.acquisition_metadata = {key: value for key, value in self.source_metadata.items() if key != 'Image'}

    @staticmethod
    def _read_positions(filename, nd2file):
        """
        Read the positions (XY points) of a file: their name and stage position (µm).
        """
        points = []
        for loop in nd2file.experiment:
            if isinstance(loop, nd2.structures.XYPosLoop):
                points = loop.parameters.points
        npositions = nd2file.sizes.get('P', 1)
        # an acquisition stopped early holds fewer frames than its loops give: nd2 reads the others as zeros
        nrecorded = nd2file.attributes.sequenceCount
        frame_positions = [loop_index.get('P', 0) for loop_index in nd2file.loop_indices]
        positions = []
        for index in range(npositions):
            frames = [frame for frame, position in enumerate(frame_positions) if position == index]
            if frames and min(frames) >= nrecorded:
                logging.warning(f'{filename}: position {index} was not recorded (the acquisition holds '
                                f'{nrecorded} of {len(frame_positions)} frames): left out')
                continue
            if frames and max(frames) >= nrecorded:
                logging.warning(f'{filename}: position {index} was partly recorded (the acquisition holds '
                                f'{nrecorded} of {len(frame_positions)} frames): its missing frames are empty')
            name, stage_position = None, None
            if index < len(points):
                name = points[index].name
                stage_position = points[index].stagePositionUm
            if stage_position is None or name is None:
                frame_position = _frame_position(nd2file, index)
                if frame_position is not None:
                    name = name or frame_position.name
                    stage_position = stage_position or frame_position.stagePositionUm
            position = {'filename': filename, 'index': index, 'name': name or None}
            if stage_position is not None:
                position['position'] = {'x': stage_position.x, 'y': stage_position.y, 'z': stage_position.z}
            positions.append(position)
        return positions

    def _assign_wells(self):
        """
        Assign each position to a well: by its point name (B02_0000), else by its file name (WellB02_...), else
        (only an unnamed point) that of the position before it in the same file. The input is a plate
        if every position has a well.
        """
        previous = None
        for position in self.positions:
            well = None
            match = POINT_WELL_PATTERN.match(position['name'] or '')
            if not match:
                match = FILENAME_WELL_PATTERN.search(os.path.basename(position['filename']))
            if match:
                well = match.group(1).upper(), str(int(match.group(2)))
            elif not position['name'] and previous is not None and previous['filename'] == position['filename']:
                well = previous.get('well')
            if well is not None:
                position['well'] = well
            previous = position
        self.is_plate = len(self.positions) > 0 and all('well' in position for position in self.positions)

    def _init_plate(self):
        wells = {}
        for position in self.positions:
            row, col = position['well']
            wells.setdefault(f'{row}{col}', []).append(position)
        self.wells = dict(sorted(wells.items(), key=lambda item: (item[1][0]['well'][0], int(item[1][0]['well'][1]))))
        self.rows = sorted({position['well'][0] for position in self.positions})
        self.columns = sorted({position['well'][1] for position in self.positions}, key=int)
        nfields = max(len(fields) for fields in self.wells.values())
        self.fields = list(range(nfields))
        incomplete = [well_id for well_id, fields in self.wells.items() if len(fields) < nfields]
        if incomplete:
            logging.warning(f'Wells {incomplete} have fewer than {nfields} fields: their missing fields are empty')

    def _get_position(self, well_id=None, field_id=None):
        if well_id is None:
            return self.position
        fields = self.wells[well_id]
        field_index = int(field_id or 0)
        return fields[field_index] if field_index < len(fields) else None

    def is_screen(self):
        return self.is_plate

    def get_data(self, dim_order, level=0, well_id=None, field_id=None, **kwargs):
        position = self._get_position(well_id, field_id)
        if position is None:
            # a field missing in this well
            return redimension_data(np.zeros(self.shape, dtype=self.dtype), self.dim_order, dim_order)
        data = self._read(position)
        return redimension_data(np.asarray(data), self.dim_order, dim_order)

    def get_data_as_dask(self, dim_order, level=0, well_id=None, field_id=None, **kwargs):
        position = self._get_position(well_id, field_id)
        if position is None:
            return redimension_data(da.zeros(self.shape, dtype=self.dtype), self.dim_order, dim_order)
        return redimension_data(self._read(position), self.dim_order, dim_order)

    def _read(self, position):
        """
        Get the lazy (dask) data of a position, in tczyx order.
        """
        nd2file = self._open(position['filename'])
        data = nd2file.to_dask()
        order = ''
        for axis, size in nd2file.sizes.items():
            if axis == 'P':
                data = data[(slice(None),) * len(order) + (position['index'],)]
                continue
            dim = {'T': 't', 'C': 'c', 'S': 'c', 'Z': 'z', 'Y': 'y', 'X': 'x'}.get(axis)
            if dim is None or dim in order:
                # another dimension (or a single channel next to RGB samples): its first index
                data = data[(slice(None),) * len(order) + (0,)]
                continue
            order += dim
        return redimension_data(data, order, self.dim_order)

    def get_name(self):
        if os.path.isdir(self.uri):
            name = os.path.basename(os.path.normpath(self.uri))
        else:
            name = get_filetitle(self.uri)
        if not self.is_plate and len(self.positions) > 1:
            name += f'_pos{self.position_index}'
        return name

    def get_pixel_size_um(self):
        return self.pixel_size

    def get_position_um(self, well_id=None):
        position = self._get_position(well_id, 0)
        return position.get('position', {}) if position is not None else {}

    def get_field_position_um(self, well_id, field_id):
        position = self._get_position(well_id, field_id)
        return position.get('position', {}) if position is not None else {}

    def get_channels(self):
        return self.channels

    def is_rgb(self):
        return self.is_rgb_channels

    def get_rows(self):
        return self.rows

    def get_columns(self):
        return self.columns

    def get_wells(self):
        return list(self.wells)

    def get_time_points(self):
        return list(range(self.shape[0]))

    def get_fields(self):
        return self.fields

    def get_acquisitions(self):
        if self.acquisition_datetime is None:
            return []
        date = self.acquisition_datetime.isoformat()
        return [{'id': 0, 'name': self.get_name(), 'description': f'Nikon acquisition {self.get_name()}',
                 'date_created': date, 'date_modified': date}]

    def get_acquisition_datetime(self):
        return self.acquisition_datetime

    def get_acquisition_metadata(self):
        return self.acquisition_metadata

    def get_source_metadata(self):
        return self.source_metadata

    def close(self):
        for nd2file in self.files.values():
            nd2file.close()
        self.files.clear()


def _frame_position(nd2file, position_index):
    """
    Get the position (name, stage position) the first frame of a position was recorded at, or None.
    """
    for frame_index, loop_index in enumerate(nd2file.loop_indices):
        if loop_index.get('P', 0) == position_index:
            try:
                return nd2file.frame_metadata(frame_index).channels[0].position
            except (AttributeError, IndexError):
                return None
    return None


def get_instrument_metadata(nd2file):
    """
    Get the objective from the native metadata, in the OME layout ome_metadata() gives (where that fails).
    """
    channels = nd2file.metadata.channels or []
    microscope = channels[0].microscope if channels else None
    if microscope is None:
        return {}
    objective = {'Model': microscope.objectiveName, 'LensNA': microscope.objectiveNumericalAperture,
                 'NominalMagnification': microscope.objectiveMagnification}
    objective = {key: value for key, value in objective.items() if value is not None}
    return {'Objective': objective} if objective else {}


def parse_text_date(value):
    """
    Parse the acquisition date NIS-Elements writes in its text info, in the format of the computer's locale (day
    first, as 30-1-2026 15:38:41, 06.05.2025 13:24:15 or 17/12/2025 13:47:51), or None.
    """
    if not value:
        return None
    try:
        return dateutil.parser.parse(' '.join(value.split()), dayfirst=True)
    except (ValueError, OverflowError):
        return None


def bgr_to_rgba(color):
    """
    Convert a Windows COLORREF value (0x00BBGGRR), as NIS-Elements stores channel colors, to RGBA (0-1).
    """
    red, green, blue = color & 0xFF, (color >> 8) & 0xFF, (color >> 16) & 0xFF
    return int_to_rgba((red << 24) | (green << 16) | (blue << 8) | 0xFF)


def natural_sort_key(text):
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r'(\d+)', text)]
