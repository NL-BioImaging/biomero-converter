# Uses https://github.com/anibali/pyisyntax
# which is based on https://github.com/amspath/libisyntax

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from isyntax import ISyntax
import threading
from xml.etree import ElementTree

from biomero_converter.TiledSource import TiledSource
from biomero_converter.parameters import *
from biomero_converter.util import get_filetitle, xml_content_to_dict, get_bits_type


# libisyntax works only on the thread that first opened a file (any file) in the process: on another thread, reading
# crashes (segmentation fault). So in this process all its calls go to one thread; worker processes read on their own.
_libisyntax_thread = None
_libisyntax_thread_lock = threading.Lock()


def on_libisyntax_thread(function, *args):
    global _libisyntax_thread
    with _libisyntax_thread_lock:
        if _libisyntax_thread is None:
            _libisyntax_thread = ThreadPoolExecutor(1, thread_name_prefix='libisyntax')
    return _libisyntax_thread.submit(function, *args).result()


def _open_with_properties(uri):
    # the reader's properties call libisyntax too: read them here, on the libisyntax thread
    reader = ISyntax.open(uri)
    properties = {name: getattr(reader, name) for name in
                  ('level_dimensions', 'level_downsamples', 'mpp_x', 'mpp_y', 'offset_x', 'offset_y')}
    return reader, properties


class ISyntaxSource(TiledSource):
    """
    Loads image and metadata from ISyntax format files.
    """

    # libisyntax reads on one thread only (on_libisyntax_thread): read in worker processes, each with its own
    process_reads = True

    def init_metadata(self):
        # read XML metadata header
        data = b''
        block_size = 1024 * 1024
        end_char = b'\x04'   # EOT character
        with open(self.uri, mode='rb') as file:
            done = False
            while not done:
                data_block = file.read(block_size)
                if end_char in data_block:
                    index = data_block.index(end_char)
                    data_block = data_block[:index]
                    done = True
                data += data_block

        self.metadata = xml_content_to_dict(ElementTree.XML(data.decode()))
        if 'DPUfsImport' in self.metadata:
            self.metadata = self.metadata['DPUfsImport']

        image = None
        image_type = ''
        for image0 in self.metadata.get('PIM_DP_SCANNED_IMAGES', []):
            image = image0.get('DPScannedImage', {})
            image_type = image.get('PIM_DP_IMAGE_TYPE').lower()
            if image_type in ['wsi']:
                break

        if image is not None:
            self.image_type = image_type
            nbits = image.get('UFS_IMAGE_BLOCK_HEADER_TEMPLATES', [{}])[0].get('UFSImageBlockHeaderTemplate', {}).get('DICOM_BITS_STORED', 16)
        else:
            self.image_type = ''
            nbits = 16

        self.is_plate = 'screen' in self.image_type or 'plate' in self.image_type or 'wells' in self.image_type

        self.isyntax, self.properties = on_libisyntax_thread(_open_with_properties, self.uri)
        self.dimensions = self.properties['level_dimensions']
        self.widths = [width for width, height in self.dimensions]
        self.heights = [height for width, height in self.dimensions]
        self.scales = [1 / downsample for downsample in self.properties['level_downsamples']]

        # original color channels get converted in pyisyntax package to 8-bit RGBA; convert to RGB
        nbits = 8
        self.nchannels = 3
        self.shapes = [(height, width, self.nchannels) for (width, height) in self.dimensions]
        self.shape = self.shapes[0]
        self.dim_order = 'yxc'
        self.is_rgb_channels = True
        self.dtype = get_bits_type(nbits)
        self.pixel_size = {'x': self.properties['mpp_x'], 'y': self.properties['mpp_y']}
        self.bits_per_pixel = nbits

        self.name = get_filetitle(self.uri)
        self.acquisition_datetime = datetime.strptime(str(self.metadata.get('DICOM_ACQUISITION_DATETIME')),'%Y%m%d%H%M%S.%f')
        return self.metadata

    def is_screen(self):
        return self.is_plate

    @staticmethod
    def open_reader(uri):
        return ISyntax.open(uri)

    @staticmethod
    def read_rgba_from(reader, x, y, width, height, level=0):
        return reader.read_region(x, y, width, height, level)

    def read_rgba(self, x, y, width, height, level=0):
        return on_libisyntax_thread(self.read_rgba_from, self.isyntax, x, y, width, height, level)

    def get_position_um(self, well_id=None):
        return {'x': self.properties['offset_x'], 'y': self.properties['offset_y']}

    def close(self):
        on_libisyntax_thread(self.isyntax.close)
        super().close()
