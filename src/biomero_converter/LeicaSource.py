# https://github.com/cgohlke/liffile
# Image selection & tile scan stitching follow https://github.com/NL-BioImaging/ConvertLeica-Docker

import dask.array as da
import logging
from liffile import LifFile
from tifffile import xml2dict
from xml.etree import ElementTree
import numpy as np

from biomero_converter.ImageSource import ImageSource
from biomero_converter.parameters import TILE_SIZE
from biomero_converter.util import get_filetitle, redimension_data, remove_key_prefix, without_keys


LUT_COLORS = {
    'red': [1, 0, 0, 1],
    'green': [0, 1, 0, 1],
    'blue': [0, 0, 1, 1],
    'cyan': [0, 1, 1, 1],
    'magenta': [1, 0, 1, 1],
    'yellow': [1, 1, 0, 1],
    'gray': [1, 1, 1, 1],
    'grey': [1, 1, 1, 1],
}



def sequential_channel_names(xml_element, nchannels):
    """The channel names of a sequential confocal scan, or None where it is none.

    Channel k is the k-th active detector, taken sequence by sequence, and its
    name the dye of that detector's spectral band. The bands are numbered by
    detector and stated once, not per sequence, so liffile, which names the
    channels after the bands in band order, misnames them wherever the
    sequences do not run in detector order (TileScan.lof: detectors 4, 5, 1).
    """
    hardware_setting = xml_element.find('./Data/Image/Attachment[@Name="HardwareSetting"]')
    settings = hardware_setting.find('ATLConfocalSettingDefinition') if hardware_setting is not None else None
    if settings is None:
        return None
    dyes = {band.attrib.get('Channel'): band.attrib.get('DyeName', '').removeprefix('Leica/')
            for band in settings.iter('MultiBand')}
    detectors = [detector.attrib.get('Channel') for sequences in hardware_setting.iter('LDM_Block_Sequential_List')
                 for sequence in sequences for detector in sequence.iter('Detector')
                 if detector.attrib.get('IsActive') == '1']
    if len(detectors) != nchannels:
        return None
    return [dyes.get(detector) or f'Ch{index}' for index, detector in enumerate(detectors)]


# where a channel's or dimension's values lie in the file's pixel data, meaningless once the pixels are converted
LAYOUT_KEYS = ('BytesInc', 'BitInc')


def key_setting_records(hardware_setting):
    """LAS AF's hardware settings with each record keyed by its own name, so a value has a path of its own.

    LAS AF lists its settings as records, a scanner setting named by its
    Identifier (dblZoom) and a filter setting by its ObjectName and Attribute
    (DM6000 Turret, NumericalAperture), the value in Variant. Each record is
    kept whole under its name, without the fields that name it; the few
    attributes an object repeats (an AOBS's intensity per line, a
    spectrophotometer mirror's left and right wavelength) keep their records
    as a list, as written.
    """
    keyed = {key: value for key, value in hardware_setting.items()
             if key not in ('ScannerSetting', 'FilterSetting', 'Name')}
    scanner = (hardware_setting.get('ScannerSetting') or {}).get('ScannerSettingRecord', [])
    keyed['ScannerSetting'] = {record['Identifier']: {key: value for key, value in record.items() if key != 'Identifier'}
                               for record in (scanner if isinstance(scanner, list) else [scanner])}
    filters = (hardware_setting.get('FilterSetting') or {}).get('FilterSettingRecord', [])
    keyed['FilterSetting'] = {}
    for record in filters if isinstance(filters, list) else [filters]:
        attributes = keyed['FilterSetting'].setdefault(record['ObjectName'], {})
        entry = {key: value for key, value in record.items() if key not in ('ObjectName', 'Attribute')}
        written = attributes.get(record['Attribute'])
        attributes[record['Attribute']] = entry if written is None else \
            (written + [entry] if isinstance(written, list) else [written, entry])
    return keyed


class SeparatePositionsError(ValueError):
    """A tile scan with gaps between its tiles holds separate positions: one is selected by position index."""
    def __init__(self, message, positions):
        super().__init__(message)
        self.positions = positions


class LeicaSource(ImageSource):
    """
    Loads image and metadata from Leica LIF, LOF or XLEF files.
    A file can contain multiple images; a single image is selected by UUID or index (default: first image).
    Tile scans (mosaic) are stitched using the tile field positions; a tile scan with gaps between its tiles holds
    separate positions instead, one selected by position index (the converter converts each position when none is
    given).
    """
    def __init__(self, uri, metadata={}, image_uuid=None, image_index=None, position=None, **kwargs):
        """
        Initialize LeicaSource.

        Args:
            uri (str): Path to the Leica file.
            metadata (dict): Optional metadata dictionary.
            image_uuid (str, optional): UUID of the image to read.
            image_index (int, optional): Index of the image to read (e.g. for older files without UUIDs).
            position (int, optional): Index of the position to read, for a tile scan with gaps between its tiles.
        """
        super().__init__(uri, metadata)
        self.position_index = int(position) if position is not None else None
        self.lif = LifFile(uri)
        if image_uuid:
            images = [image for image in self.lif.images if image.uuid == image_uuid]
            if not images:
                raise ValueError(f'Image UUID {image_uuid} not found in {uri}')
            self.image = images[0]
        elif image_index is not None:
            self.image = self.lif.images[int(image_index)]
        else:
            if not self.lif.images:
                raise ValueError(f'No images found in {uri}')
            self.image = self.lif.images[0]

    @staticmethod
    def get_image_count(uri):
        """
        Get the number of images in a Leica file.

        Args:
            uri (str): Path to the Leica file.

        Returns:
            int: Number of images.
        """
        return len(LeicaSource.get_images(uri))

    @staticmethod
    def get_images(uri):
        """
        Get the images in a Leica file, e.g. to choose one to convert.

        Args:
            uri (str): Path to the Leica file.

        Returns:
            list: (name, source kwargs) per image, in file order. The name is the image's path in the file (which
            the output name is based on); the source kwargs select the image: its UUID, or its index for older
            files without UUIDs.
        """
        with LifFile(uri) as lif:
            return [(image.path, {'image_uuid': image.uuid} if image.uuid else {'image_index': index})
                    for index, image in enumerate(lif.images)]

    @staticmethod
    def get_position_count(uri, **image_kwargs):
        """
        Get the number of separate positions of a Leica image: a tile scan with gaps between its tiles.

        Args:
            uri (str): Path to the Leica file.
            **image_kwargs: Selection of the image (image_uuid or image_index; default: the first image).

        Returns:
            int: Number of separate positions, or 0 if the image is not a tile scan with gaps between its tiles.
        """
        source = LeicaSource(uri, **image_kwargs)
        try:
            source.init_metadata()
        except SeparatePositionsError as error:
            return len(error.positions)
        finally:
            source.close()
        return 0

    def init_metadata(self):
        image = self.image
        self.metadata = image.attrs
        sizes = image.sizes
        coords = image.coords

        # map source dimensions to tczyx; RGB samples (S) as channels; other dimensions use index 0
        self.source_dims = image.dims
        self.is_rgb_channels = 'S' in sizes
        unsupported_dims = [dim for dim in self.source_dims if dim not in 'TCZYXSM']
        if unsupported_dims:
            logging.warning(f'Leica image {image.name}: unsupported dimension(s) {unsupported_dims}, using first index')

        self.dim_order = 'tczyx'
        self.tile_size = sizes['Y'], sizes['X']
        self.tile_flip = False, False, False
        self.tile_index = 0
        self.tile_position = None
        self.tile_grid = self._get_tile_grid(sizes.get('M', 1))
        if self.tile_grid is not None:
            ny, nx = len(self.tile_grid), len(self.tile_grid[0])
            height = (ny - 1) * self.tile_step[0] + self.tile_size[0]
            width = (nx - 1) * self.tile_step[1] + self.tile_size[1]
        else:
            height, width = self.tile_size
        nchannels = sizes.get('C', 1) * sizes.get('S', 1)
        self.shape = (sizes.get('T', 1), nchannels, sizes.get('Z', 1), height, width)
        self.shapes = [self.shape]
        self.scales = [1]
        self.nchannels = nchannels
        self.dtype = image.dtype

        self.pixel_size = {}
        self.position = {}
        for dim in 'xyz':
            coord = coords.get(dim.upper())
            if coord is not None and len(coord) > 0:
                self.position[dim] = float(coord[0]) * 1e6
                if len(coord) > 1:
                    self.pixel_size[dim] = abs(float(coord[1] - coord[0])) * 1e6
        if self.tile_position is not None:
            self.position = self.tile_position

        channel_elements = sorted(
            image.xml_element.findall('./Data/Image/ImageDescription/Channels/ChannelDescription'),
            key=lambda element: int(element.attrib.get('BytesInc', 0)))
        self.bits_per_pixel = max([int(element.attrib.get('Resolution', 0)) for element in channel_elements],
                                  default=self.dtype.itemsize * 8)
        self.channels = []
        if self.is_rgb_channels:
            for label, color in zip(['Red', 'Green', 'Blue'], [[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1]]):
                self.channels.append({'label': label, 'color': color})
        else:
            labels = (sequential_channel_names(image.xml_element, nchannels)
                      or coords.get('C', [f'Ch{index}' for index in range(nchannels)]))
            # widefield channel names & emission, if matching channels
            widefield_infos = list(image.xml_element.iter('WideFieldChannelInfo'))
            if len(widefield_infos) != len(channel_elements):
                widefield_infos = [None] * len(channel_elements)
            for label, element, widefield_info in zip(labels, channel_elements, widefield_infos):
                channel = {'label': str(label)}
                color = LUT_COLORS.get(element.attrib.get('LUTName', '').lower())
                if color:
                    channel['color'] = color
                if widefield_info is not None:
                    if widefield_info.attrib.get('UserDefName'):
                        channel['label'] = widefield_info.attrib['UserDefName']
                    emission = float(widefield_info.attrib.get('EmissionWavelength', 0))
                    if emission > 0:
                        channel['emission_wavelength'] = emission
                        channel['emission_wavelength_unit'] = 'nm'
                self.channels.append(channel)

        timestamps = image.timestamps
        if timestamps is not None and len(timestamps) > 0:
            self.acquisition_datetime = timestamps[0].astype('datetime64[us]').item()
            self.acquisition_end_datetime = timestamps[-1].astype('datetime64[us]').item()
        else:
            self.acquisition_datetime = None
            self.acquisition_end_datetime = None

        self.acquisition_metadata = self._get_acquisition_metadata()
        filetitle = get_filetitle(self.uri)
        image_name = image.path.replace('/', '_')
        self.name = filetitle if image_name == filetitle else f'{filetitle}_{image_name}'
        if self.tile_position is not None:
            self.name += f'_pos{self.tile_index}'
        elif self.position_index is not None:
            logging.warning(f'Leica image {image.name}: not a tile scan with separate positions, position ignored')
        return self.metadata

    def _get_tile_grid(self, ntiles):
        """
        Create grid of mosaic tile indices from the tile scan field positions.

        Returns:
            list: Nested list [y][x] of mosaic (M) index (or None for empty positions), or None if not a tile scan.
        """
        tilescan = self.image.tilescan
        if ntiles <= 1:
            return None
        if tilescan is None:
            logging.warning(f'Leica image {self.image.name}: mosaic without tile scan info, using first tile')
            return None
        # tiles are flipped / transposed before placing on the grid
        self.tile_flip = tilescan.flip_y, tilescan.flip_x, tilescan.swap_xy
        if tilescan.swap_xy:
            self.tile_size = self.tile_size[::-1]

        # mosaic coordinates index into the tile scan (e.g. for cropped tile scans)
        tile_indices = self.image.coords.get('M', range(ntiles))
        if len(tile_indices) != ntiles or max(tile_indices) >= len(tilescan):
            tile_indices = range(ntiles)
        tiles = [tilescan[int(index)] for index in tile_indices]
        field_xs = [int(tile['field_x']) for tile in tiles]
        field_ys = [int(tile['field_y']) for tile in tiles]
        min_x, min_y = min(field_xs), min(field_ys)
        nx, ny = max(field_xs) - min_x + 1, max(field_ys) - min_y + 1

        # step size (overlap) from stage positions of adjacent tiles
        pixel_size_m = [abs(float(np.diff(self.image.coords[dim][:2])[0])) for dim in 'YX']
        tile_positions = {(field_y, field_x): tile for field_x, field_y, tile in zip(field_xs, field_ys, tiles)}
        step = list(self.tile_size)
        for axis, (offset, pos_key) in enumerate([((1, 0), 'pos_y'), ((0, 1), 'pos_x')]):
            deltas = [abs(float(tile_positions[neighbour][pos_key] - tile[pos_key]))
                      for (field_y, field_x), tile in tile_positions.items()
                      if (neighbour := (field_y + offset[0], field_x + offset[1])) in tile_positions]
            deltas = [delta for delta in deltas if delta > 0]
            if deltas and pixel_size_m[axis] > 0:
                step[axis] = int(round(min(deltas) / pixel_size_m[axis]))
        if step[0] > self.tile_size[0] or step[1] > self.tile_size[1]:
            # gaps between the tiles (negative overlap): separate positions, one selected by index
            self._select_position(tiles)
            return None
        self.tile_step = [min(max(step[axis], 1), self.tile_size[axis]) for axis in range(2)]

        grid = [[None] * nx for _ in range(ny)]
        for m_index, (field_x, field_y) in enumerate(zip(field_xs, field_ys)):
            grid[field_y - min_y][field_x - min_x] = m_index
        return grid

    def _get_acquisition_metadata(self):
        acquisition_metadata = {'manufacturer': 'Leica Microsystems'}
        hardware_setting = self.metadata.get('HardwareSetting', {})
        if not isinstance(hardware_setting, dict):
            hardware_setting = {}
        # keep hierarchy, without ATL prefix, and of the Block settings only the sequences of a sequential scan,
        # each holding what differs for one of them (its active detectors and laser lines); the others, such as
        # the sequential master, mostly repeat the main settings
        sequences = hardware_setting.get('LDM_Block_Sequential', {})
        sequences = sequences.get('LDM_Block_Sequential_List') if isinstance(sequences, dict) else None
        hardware_setting = {key: value for key, value in hardware_setting.items()
                            if key != 'Name' and 'Block' not in key}
        if sequences:
            hardware_setting['LDM_Block_Sequential'] = {'LDM_Block_Sequential_List': sequences}
        hardware_setting = remove_key_prefix(hardware_setting, 'ATL')
        # the microscope and objective are read from these settings by the imaging metadata converter
        if hardware_setting:
            acquisition_metadata['HardwareSetting'] = hardware_setting
        # LAS AF (as on an SP5) writes its settings as lists of records instead
        setting_list = self.metadata.get('HardwareSettingList', {})
        records = setting_list.get('HardwareSetting') if isinstance(setting_list, dict) else None
        if isinstance(records, dict) and records:
            acquisition_metadata['HardwareSettingList'] = {
                **key_setting_records(records),
                **{key: value for key, value in setting_list.items() if key not in ('HardwareSetting', 'Name')}}
        # the acquisition software, its user and the acquisition time, where it writes them (LMD7)
        custom_data = self.metadata.get('CustomData')
        if isinstance(custom_data, dict):
            custom_data = {key: value for key, value in custom_data.items() if key != 'Name'}
            if any(isinstance(value, dict) for value in custom_data.values()):
                acquisition_metadata['CustomData'] = custom_data
        return acquisition_metadata

    def get_source_metadata(self):
        """
        All of the image's metadata, for the imaging metadata converter, but its path on this disk and what
        only lays out the pixel data in the file (a channel's or dimension's byte and bit increments): its
        attachments whole (the hardware settings without their ATL prefix, LAS AF's records keyed by their
        names), the channel and dimension descriptions, and the time stamps of its frames.
        """
        metadata = {'manufacturer': 'Leica Microsystems'}
        metadata |= {key: value for key, value in self.metadata.items() if key != 'filepath'}
        if isinstance(metadata.get('HardwareSetting'), dict):
            metadata['HardwareSetting'] = remove_key_prefix(metadata['HardwareSetting'], 'ATL')
        setting_list = metadata.get('HardwareSettingList')
        records = setting_list.get('HardwareSetting') if isinstance(setting_list, dict) else None
        if isinstance(records, dict) and records:
            metadata['HardwareSettingList'] = {
                **key_setting_records(records),
                **{key: value for key, value in setting_list.items() if key != 'HardwareSetting'}}
        description = self.image.xml_element.find('./Data/Image/ImageDescription')
        if description is not None:
            metadata['ImageDescription'] = without_keys(
                xml2dict(ElementTree.tostring(description, encoding='unicode'))['ImageDescription'], LAYOUT_KEYS)
        timestamps = self.image.timestamps
        if timestamps is not None and len(timestamps) > 0:
            metadata['timestamps'] = [str(timestamp) for timestamp in timestamps]
        return metadata

    def _select_position(self, tiles):
        positions = [{dim: float(tile[f'pos_{dim}']) * 1e6 for dim in 'xyz' if f'pos_{dim}' in tile.dtype.names}
                     for tile in tiles]
        if self.position_index is None:
            listing = '; '.join(f'{index}: ' + ', '.join(f'{dim}={value / 1e3:.3f} mm' for dim, value in position.items())
                                for index, position in enumerate(positions))
            raise SeparatePositionsError(f'Leica image {self.image.name}: tile scan with gaps between its tiles holds '
                                         f'{len(positions)} separate positions, select one by position index '
                                         f'({listing})', positions)
        if not 0 <= self.position_index < len(positions):
            raise ValueError(f'Leica image {self.image.name}: position {self.position_index} out of range '
                             f'(0-{len(positions) - 1})')
        self.tile_index = self.position_index
        self.tile_position = positions[self.position_index]

    def _get_source_data(self):
        """
        Get image data as dask array in tczyx order (with mosaic tiles stitched).
        """
        data = self.image.asarray(out='memmap')
        dims = ''.join(self.source_dims)
        # select first index of unsupported dimensions
        data = data[tuple(0 if dim not in 'TCZYXSM' else slice(None) for dim in dims)]
        dims = ''.join(dim for dim in dims if dim in 'TCZYXSM')
        data = da.from_array(data, chunks=tuple(TILE_SIZE if dim in 'YX' else 1 for dim in dims))
        if 'S' in dims:
            # RGB samples as channels
            if 'C' in dims:
                # move samples next to channels and merge
                new_dims = dims.replace('S', '').replace('C', 'CS')
                data = redimension_data(data, dims.lower(), new_dims.lower())
                c_index = new_dims.index('C')
                data = data.reshape(data.shape[:c_index] + (-1,) + data.shape[c_index + 2:])
                dims = new_dims.replace('S', '')
            else:
                dims = dims.replace('S', 'C')
        order = 'm' + self.dim_order if 'M' in dims else self.dim_order
        data = redimension_data(data, dims.lower(), order)
        if 'M' in dims:
            data = self._stitch_tiles(data)
        return data

    def _stitch_tiles(self, data):
        """
        Stitch mosaic tiles (first axis) along the last two (yx) axes.
        """
        if self.tile_grid is None:
            return self._transform_tile(data[self.tile_index])
        ny, nx = len(self.tile_grid), len(self.tile_grid[0])
        rows = []
        for y, grid_row in enumerate(self.tile_grid):
            row = []
            for x, m_index in enumerate(grid_row):
                # crop overlap, except for last row/column
                height = self.tile_step[0] if y < ny - 1 else self.tile_size[0]
                width = self.tile_step[1] if x < nx - 1 else self.tile_size[1]
                if m_index is not None:
                    tile = self._transform_tile(data[m_index])[..., :height, :width]
                else:
                    tile = da.zeros(data.shape[1:-2] + (height, width), dtype=data.dtype)
                row.append(tile)
            rows.append(row)
        return da.block(rows)

    def _transform_tile(self, tile):
        # tiles are flipped / transposed as placed in the tile scan
        flip_y, flip_x, swap_xy = self.tile_flip
        if flip_y:
            tile = tile[..., ::-1, :]
        if flip_x:
            tile = tile[..., ::-1]
        if swap_xy:
            tile = da.swapaxes(tile, -1, -2)
        return tile

    def get_data_as_dask(self, dim_order, level=0, **kwargs):
        data = self._get_source_data()
        return redimension_data(data, self.dim_order, dim_order)

    def get_pixel_size_um(self):
        if self.pixel_size:
            return self.pixel_size
        else:
            return {'x': 1, 'y': 1}

    def get_position_um(self, well_id=None):
        return self.position

    def get_channels(self):
        return self.channels

    def is_rgb(self):
        return self.is_rgb_channels

    def get_time_points(self):
        return list(range(self.shape[0]))

    def get_acquisition_end_datetime(self):
        return self.acquisition_end_datetime

    def get_acquisition_metadata(self):
        return self.acquisition_metadata

    def close(self):
        self.lif.close()
