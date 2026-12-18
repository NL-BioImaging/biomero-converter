# https://ome-zarr.readthedocs.io/en/stable/python.html#writing-hcs-datasets-to-ome-ngff


#import ngff_zarr
#from ngff_zarr import Multiscales
#from ngff_zarr.v05.zarr_metadata import Axis, Transform, Metadata
#from ome_zarr_models.v05 import Image
#from ome_zarr_models.v05.multiscales import Dataset

import dask
import dask.array as da
from ome_zarr import dask_utils
#from ome_zarr.io import parse_url
from ome_zarr.scale import Scaler
from ome_zarr.writer import write_image, write_plate_metadata, write_well_metadata, write_multiscale
import os.path
from skimage.transform import resize
import zarr

from biomero_converter.OmeWriter import OmeWriter
from biomero_converter.ome_tiff_util import create_metadata, reset_ome_ids
from biomero_converter.ome_zarr_util import *
from biomero_converter.parameters import *
from biomero_converter.progress import Progress
from biomero_converter.rocrate_utils import create_ro_crate
from biomero_converter.util import split_well_name, print_hbytes, get_level_from_scale, get_pyramid_levels, get_available_memory
from biomero_converter.util import fits_in_memory
from biomero_converter.WindowScanner import WindowScanner

# estimated share of reading the image data in the progress of writing an image (the rest: writing it)
READ_PROGRESS = 0.3


patch_zarr_windows_network_move()


class OmeZarrWriter(OmeWriter):
    """
    Writer for exporting image or screen data to OME-Zarr format.
    Supports both single images and high-content screening (HCS) plates.
    """

    def __init__(self, ome_version='0.4', verbose=False):
        """
        Initialize the OmeZarrWriter.

        Args:
            ome_version (str): OME-Zarr metadata version ('0.4', '0.5' or '0.6').
            verbose (bool): If True, print additional information.
        """
        super().__init__()
        self.ome_version = ome_version
        if ome_version == '0.4':
            from ome_zarr.format import FormatV04
            self.zarr_format = 2
            self.ome_format = FormatV04()
        elif ome_version in ('0.5', '0.6'):
            # ome-zarr-py does not support 0.6 (yet): write 0.5, then convert the metadata to 0.6
            self.zarr_format = 3
            from ome_zarr.format import FormatV05
            self.ome_format = FormatV05()
        else:
            self.ome_format = None
        self.verbose = verbose
        self.dim_order = 'tczyx'

    def write(self, filepath, source, write_xml=True, write_rocrate=True, progress=None, license=None, part_of=None,
              **kwargs):
        """
        Write the provided source data to an OME-Zarr file.

        Args:
            filepath (str): Output path for the Zarr file.
            source: source reader supporting required interface.
            progress (Progress, optional): Progress of writing the data.
            license (str, optional): URL of the license stated in the RO-Crate (default: CC BY 4.0).
            part_of (str, optional): URL of the ISA record (e.g. a FAME / SEEK assay) the data belongs to, stated in
                the RO-Crate. A fame.json or seek.json next to the source is packaged in it either way.
            **kwargs: Additional arguments (e.g. wells selection).

        Returns:
            dict: Containing output_path: str Output file path.
        """
        progress = progress or Progress()
        if source.is_screen():
            zarr_root, total_size = self._write_screen(filepath, source, progress, **kwargs)
        else:
            zarr_root, total_size = self._write_image(filepath, source, progress, **kwargs)

        if self.ome_version == '0.6':
            # only 0.6 can turn an image: a screen's fields have no single rotation
            self._convert_to_v06(zarr_root, None if source.is_screen() else source.get_rotation())
        zarr_root.attrs['_creator'] = {'name': 'nl.biomero.OmeZarrWriter', 'version': VERSION}

        if write_xml:
            self._write_ome_xml(filepath, source, **kwargs)

        if write_rocrate:
            self._write_ro_crate(filepath, source, license=license, part_of=part_of, **kwargs)

        if self.verbose:
            print(f'Total data written: {print_hbytes(total_size)}')

        return {'output_path': filepath}

    def _write_screen(self, filepath, source, progress, **kwargs):
        """
        Write a high-content screening (HCS) plate to OME-Zarr.

        Args:
            filepath (str): Output path for the Zarr file.
            source: source reader supporting required interface.
            **kwargs: Additional arguments (e.g., wells).

        Returns:
            tuple: (zarr_root, total_size) where zarr_root is the root group and total_size is bytes written.
        """
        #zarr_location = parse_url(filename, mode='w', fmt=self.ome_format)
        zarr_location = filepath
        zarr_root = zarr.open_group(zarr_location, mode='w', zarr_format=self.zarr_format)

        row_names = [chr(ord('A') + index) for index
                     in range(max([ord(row_name.upper()) - ord('A') for row_name in source.get_rows()]) + 1)]
        col_names = [str(index) for index
                     in range(1, max([int(col) for col in source.get_columns()]) + 1)]
        wells = kwargs.get('wells', source.get_wells())
        well_paths = ['/'.join(split_well_name(well)) for well in wells]
        fields = list(map(str, source.get_fields()))

        acquisitions = source.get_acquisitions()
        name = source.get_name()
        write_plate_metadata(zarr_root, row_names, col_names, well_paths,
                             name=name, field_count=len(fields), acquisitions=acquisitions,
                             fmt=self.ome_format)
        total_size = 0
        nimages = len(wells) * len(fields)
        index = 0
        for well_id in wells:
            row, col = split_well_name(well_id)
            row_group = zarr_root.require_group(str(row))
            well_group = row_group.require_group(str(col))
            write_well_metadata(well_group, fields, fmt=self.ome_format)
            for field_id in fields:
                with progress.step(index / nimages, (index + 1) / nimages):
                    position = source.get_field_position_um(well_id, field_id)
                    image_group = well_group.require_group(field_id)
                    data = source.get_data(self.dim_order, well_id=well_id, field_id=field_id)
                    window_scanner = WindowScanner()
                    window = source.get_image_window(window_scanner, well_id=well_id, field_id=field_id, data=data)
                    size = self._write_data(image_group, data, source, window, position=position)
                    total_size += size
                index += 1

        return zarr_root, total_size

    def _write_image(self, filepath, source, progress, **kwargs):
        """
        Write a single image to OME-Zarr.

        Args:
            filepath (str): Output path for the Zarr file.
            source: source reader for image data.
            **kwargs: Additional arguments.

        Returns:
            tuple: (zarr_root, size) where zarr_root is the root group and size is bytes written.
        """
        #zarr_location = parse_url(filename, mode='w', fmt=self.ome_format)
        zarr_location = filepath
        zarr_root = zarr.open_group(zarr_location, mode='w', zarr_format=self.zarr_format)

        nlevels = len(source.get_scales())
        # else (larger than memory) read lazily, written per chunk by dask
        in_memory = not source.is_lazy() or fits_in_memory(source.get_shape(), source.get_dtype())

        def get_data(level=0):
            if in_memory:
                return np.asarray(source.get_data(self.dim_order, level=level))
            return source.get_data_as_dask(self.dim_order, level=level)

        with progress.step(0, READ_PROGRESS):
            pyramid_data = []
            scale = 1
            last_level = None
            if nlevels > 1:
                # load best matching levels for pyramid
                pyramid_levels = get_pyramid_levels(source.get_shape(), source.get_dim_order(),
                                                    PYRAMID_LEVELS, PYRAMID_DOWNSCALE)
                for index in range(pyramid_levels + 1):
                    level, rescale = get_level_from_scale(source.get_scales(), scale)
                    if level != last_level:
                        data = get_data(level)
                        last_level = level
                    if index == 0:
                        shape0 = data.shape
                    if rescale != 1:
                        shape = list(shape0)
                        shape[-2:] = np.multiply(shape0[-2:], scale).astype(int)
                        if isinstance(data, da.Array):
                            data = dask_utils.resize(data, shape)
                        else:
                            data = resize(data, shape, preserve_range=True).astype(data.dtype)
                    pyramid_data.append(data)
                    scale /= PYRAMID_DOWNSCALE
            else:
                # no source pyramids sizes available
                pyramid_data = get_data()

            window_scanner = WindowScanner()
            window = source.get_image_window(window_scanner)
        with progress.step(READ_PROGRESS, 1):
            size = self._write_data(zarr_root, pyramid_data, source, window, position=source.get_position_um())
        return zarr_root, size

    def _write_data(self, group, data, source, window, position=None):
        """
        Write image data and metadata to a Zarr group.

        Args:
            group: Zarr group to write into.
            data: Image data array.
            source: source reader.
            window: Image window information.
            position: Optional position information.

        Returns:
            int: Number of bytes written.
        """
        dim_order = self.dim_order
        dtype = source.get_dtype()
        channels = source.get_channels()
        nchannels = source.get_nchannels()
        is_rgb = source.is_rgb()

        axes = create_axes_metadata(dim_order)
        pixel_size_scales, scaler = self._create_scale_metadata(source, dim_order, position)
        metadata = {'method': scaler.method}
        if channels or is_rgb:
            metadata['omero'] = create_channel_metadata(dtype, channels, nchannels, is_rgb, window, self.ome_version)

        is_pyramid = isinstance(data, list)
        if is_pyramid:
            data0 = data[0]
        else:
            data0 = data
        # else the zarr chunks would be the dask chunks (e.g. automatic: 5792x5792 pixels, of in-memory data)
        storage_options = {'chunks': [ZARR_CHUNK_SIZE if dim in 'xy' else 1 for dim in dim_order]}
        fill_value = source.get_fill_value()
        if fill_value is not None:
            # chunks of only this value (e.g. a slide's empty background) are not written
            storage_options['fill_value'] = fill_value
        if float(self.ome_version) >= 0.5:
            shard_size = ZARR_CHUNK_SIZE * self._get_shard_multiplier(data0.dtype)
            storage_options['shards'] = [shard_size if dim in 'xy' else 1 for dim in dim_order]

        size = data0.size * data0.itemsize
        if is_pyramid:
            #images = [Image.fromarray(data1) for data1 in data]
            #ngff_zarr.from_ngff_zarr() # use this to see construction
            #axes1 = [Axis()]
            #datasets1 = [Dataset()]
            #coordinateTransformations1 = Transform()
            #metadata = Metadata(axes1, datasets1, coordinateTransformations1)
            #multiscales = Multiscales(images, metadata)
            #ngff_zarr.to_ngff_zarr(group, multiscales=multiscales)

            write_multiscale(pyramid=data, group=group, axes=axes, coordinate_transformations=pixel_size_scales,
                            fmt=self.ome_format, storage_options=storage_options,
                            name=source.get_name(), metadata=metadata)
        else:
            write_image(image=data, group=group, axes=axes, coordinate_transformations=pixel_size_scales,
                        scaler=scaler, fmt=self.ome_format, storage_options=storage_options,
                        name=source.get_name(), metadata=metadata)
        return size

    @staticmethod
    def _get_shard_multiplier(dtype):
        """
        Shard size in chunks (per x and y): each shard is a dask task, held in memory (with the data it is made of:
        twice) by each dask thread at once, so limited by the available memory.
        """
        chunk_size = ZARR_CHUNK_SIZE ** 2 * np.dtype(dtype).itemsize
        nthreads = dask.config.get('num_workers', None) or dask.system.CPU_COUNT
        multiplier = int(np.sqrt(get_available_memory() / (2 * nthreads * chunk_size)))
        return max(min(multiplier, ZARR_SHARD_MULTIPLIER), 1)

    def _create_scale_metadata(self, source, dim_order, translation=None, scaler=None):
        """
        Create coordinate transformation metadata for multiscale images.

        Args:
            source: source reader.
            dim_order (str): Dimension order string.
            translation: Translation or position information.
            scaler: Optional Scaler object.

        Returns:
            tuple: (pixel_size_scales, scaler)
        """
        if scaler is None:
            pyramid_levels = get_pyramid_levels(source.get_shape(), source.get_dim_order(),
                                                PYRAMID_LEVELS, PYRAMID_DOWNSCALE)
            scaler = Scaler(downscale=PYRAMID_DOWNSCALE, max_layer=pyramid_levels)
        pixel_size_scales = []
        factor = 1
        for i in range(scaler.max_layer + 1):
            pixel_size_scales.append(
                create_transformation_metadata(dim_order, source.get_pixel_size_um(),
                                               factor, translation))
            factor *= scaler.downscale
        return pixel_size_scales, scaler

    def _convert_to_v06(self, group, rotation_deg=None):
        """
        Convert the OME-Zarr 0.5 metadata of a group and its sub-groups to 0.6.

        Args:
            group: Zarr group to convert.
            rotation_deg (float, optional): Rotation of the image in degrees.
        """
        ome = group.attrs.get('ome')
        if ome is not None:
            ome = dict(ome)
            ome['version'] = self.ome_version
            if 'multiscales' in ome:
                ome['multiscales'] = convert_multiscales_to_v06(ome['multiscales'], rotation_deg=rotation_deg)
            group.attrs['ome'] = ome
        for _, subgroup in group.groups():
            self._convert_to_v06(subgroup, rotation_deg)

    def _write_ome_xml(self, filepath, source, wells=None, **kwargs):
        """
        Write ome xml metadata to a Zarr file.

        Args:
            filepath: output file path.
            source: source reader.
            wells: Optional list of well names.
            **kwargs:
        """
        reset_ome_ids()
        path = os.path.join(filepath, OME_DIR)
        if not os.path.exists(path):
            os.makedirs(path)
        ome_xml_filename = os.path.join(path, OME_FILE)
        xml_metadata = create_metadata(source, wells=wells, metadata_only=True)
        with open(ome_xml_filename, 'wb') as file:
            file.write(xml_metadata.encode())

    def _write_ro_crate(self, filepath, source, wells=None, license=None, part_of=None, **kwargs):
        """
        Write RO-Crate metadata to a Zarr file.

        Args:
            filepath: output file path.
            source: source reader.
            wells: Optional list of well names.
            license: URL of the license of the data (default: CC BY 4.0).
            part_of: URL of the ISA record the data belongs to (default: from a file next to the source, if any).
            **kwargs:
        """
        create_ro_crate(source=source, dest_path=filepath, license=license, part_of=part_of)
