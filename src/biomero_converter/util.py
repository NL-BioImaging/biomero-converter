from datetime import datetime, timedelta
import dateutil.parser
import numpy as np
import os.path
from collections.abc import Sequence
from decimal import Decimal
from enum import Enum
from imaging_metadata_converter.units import normalise
import numbers
import re


def ensure_list(item):
    if not isinstance(item, (list, tuple)):
        item = [item]
    return item


def redimension_data(data, old_order, new_order, **indices):
    # able to provide optional dimension values e.g. t=0, z=0
    if new_order == old_order:
        return data

    new_data = data
    order = old_order
    # remove
    for o in old_order:
        if o not in new_order:
            index = order.index(o)
            dim_value = indices.get(o, 0)
            new_data = np.take(new_data, indices=dim_value, axis=index)
            order = order[:index] + order[index + 1:]
    # add
    for o in new_order:
        if o not in order:
            new_data = np.expand_dims(new_data, 0)
            order = o + order
    # move
    old_indices = [order.index(o) for o in new_order]
    new_indices = list(range(len(new_order)))
    new_data = np.moveaxis(new_data, old_indices, new_indices)
    return new_data


def get_numpy_data(data, dim_order, t, c, z, y, x, y_size, x_size):
    x_index = dim_order.index('x')
    y_index = dim_order.index('y')
    slices = [slice(None)] * len(dim_order)
    if 't' in dim_order:
        slices[dim_order.index('t')] = t
    if 'c' in dim_order and c is not None:  # None: all channels
        slices[dim_order.index('c')] = c
    if 'z' in dim_order:
        slices[dim_order.index('z')] = z
    slices[y_index] = slice(y, y + y_size)
    slices[x_index] = slice(x, x + x_size)
    return data[tuple(slices)]


def get_pyramid_levels(shape, dim_order, max_levels, downscale, min_level_size=1):
    # limit number of pyramid levels, keeping the smallest level at least min_level_size pixels
    min_size = min(shape[dim_order.index('x')], shape[dim_order.index('y')])
    levels = 0
    while levels < max_levels and min_size / downscale ** (levels + 1) >= min_level_size:
        levels += 1
    return levels


def get_level_from_scale(source_scales, target_scale=1):
    best_level_scale = 0, target_scale
    for level, scale in enumerate(source_scales):
        if np.isclose(scale, target_scale, rtol=1e-4):
            return level, 1
        if scale <= target_scale:
            best_level_scale = level, target_scale / scale
    return best_level_scale


def get_bits_type(nbits):
    if nbits <= 8:
        dtype = np.uint8
    elif nbits <= 16:
        dtype = np.uint16
    elif nbits <= 32:
        dtype = np.uint32
    else:
        dtype = np.uint64
    return np.dtype(dtype)


def validate_filename(filename):
    return re.sub(r'[^\w_.)(-]', '_', filename)


def get_filetitle(filename):
    return os.path.basename(os.path.splitext(filename)[0])


def splitall(path):
    allparts = []
    while True:
        parts = os.path.split(path)
        if parts[0] == path:  # sentinel for absolute paths
            allparts.insert(0, parts[0])
            break
        elif parts[1] == path: # sentinel for relative paths
            allparts.insert(0, parts[1])
            break
        else:
            path = parts[0]
            allparts.insert(0, parts[1])
    return allparts


def split_well_name(well_name, remove_leading_zeros=True, col_as_int=False):
    matches = re.findall(r'(\D+)(\d+)', well_name)
    if len(matches) > 0:
        row, col = matches[0]
        if col_as_int or remove_leading_zeros:
            try:
                col = int(col)
            except ValueError:
                pass
        if not col_as_int:
            col = str(col)
        return row, col
    else:
        raise ValueError(f"Invalid well name format: {well_name}. Expected format like 'A1', 'B2', etc.")


def pad_leading_zero(input_string, num_digits=2):
    output = str(input_string)
    is_well = not output[0].isdigit()
    if is_well:
        row, col = split_well_name(output, remove_leading_zeros=True)
        output = str(col)
    while len(output) < num_digits:
        output = '0' + output
    if is_well:
        output = row + output
    return output


def strip_leading_zeros(well_name):
    row, col = split_well_name(well_name, remove_leading_zeros=True)
    return f'{row}{col}'


def get_rows_cols_plate(nwells):
    nrows_cols = {
        6: (2, 3),
        12: (3, 4),
        24: (4, 6),
        48: (6, 8),
        96: (8, 12),
        384: (16, 24)
    }
    nrows, ncols = nrows_cols[nwells]
    rows = [chr(ord('A') + i) for i in range(nrows)]
    cols = [str(i + 1) for i in range(ncols)]
    return rows, cols


def parse_datetime(value):
    """A datetime from an ISO 8601 or other common date text, or None if it is none."""
    if not value or isinstance(value, datetime):
        return value or None
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        try:
            return dateutil.parser.parse(str(value))
        except (ValueError, OverflowError):
            return None


def convert_dotnet_ticks_to_datetime(net_ticks):
    return datetime(1, 1, 1) + timedelta(microseconds=net_ticks // 10)


def xml_content_to_dict(element):
    key = element.tag
    children = list(element)
    if key == 'Array':
        res = [xml_content_to_dict(child) for child in children]
        return res
    if len(children) > 0:
        if children[0].tag == 'Array':
            value = []
        else:
            value = {}
        for child in children:
            child_value = xml_content_to_dict(child)
            if isinstance(child_value, list):
                value.extend(child_value)
            else:
                value |= child_value
    else:
        value = element.text
        if value is not None:
            if '"' in value:
                value = value.replace('"', '')
            else:
                for t in (float, int, bool):
                    try:
                        if t == bool:
                            if value.lower() == 'true':
                                value = True
                            if value.lower() == 'false':
                                value = False
                        else:
                            value = t(value)
                        break
                    except (TypeError, ValueError):
                        pass

    if key == 'DataObject':
        key = element.attrib['ObjectType']
    if key == 'Attribute':
        key = element.attrib['Name']
    return {key: value}


def dicom_to_dict(obj):
    # Recursively convert a pydicom Dataset (or element value) to plain python types, using duck typing:
    # Dataset -> dict, Sequence / MultiValue -> list, DS / IS -> float / int, PersonName / UID -> str
    if hasattr(obj, 'iterall'):
        # Dataset: iterating yields its (top-level) data elements
        return {elem.keyword: dicom_to_dict(elem.value) for elem in obj
                if elem.keyword and elem.keyword != 'PixelData'}
    if obj is None or isinstance(obj, (bool, bytes)):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, (float, Decimal)):
        return float(obj)
    if isinstance(obj, str):
        return str(obj)
    if isinstance(obj, Sequence):
        return [dicom_to_dict(item) for item in obj]
    return str(obj)


def to_plain_types(obj):
    # Recursively convert metadata to plain python types (e.g. for yaml): tuple -> list, numpy -> python,
    # bytes -> str, Enum -> name; datetime is kept, anything else unknown becomes str
    if isinstance(obj, dict):
        return {str(key): to_plain_types(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_plain_types(item) for item in obj]
    if isinstance(obj, np.ndarray):
        return to_plain_types(obj.tolist())
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, bytes):
        return obj.decode('utf-8', errors='replace')
    if isinstance(obj, Enum):
        return obj.name
    if obj is None or isinstance(obj, (bool, int, float, str, datetime)):
        return obj
    if isinstance(obj, numbers.Real):
        # e.g. a rational (Pillow's Exif IFDRational)
        return float(obj)
    return str(obj)


def without_keys(value, keys):
    # recursively drop the entries named by keys
    if isinstance(value, dict):
        return {key: without_keys(item, keys) for key, item in value.items() if key not in keys}
    if isinstance(value, (list, tuple)):
        return [without_keys(item, keys) for item in value]
    return value


def remove_key_prefix(obj, prefix):
    # recursively remove prefix from dict keys
    if isinstance(obj, dict):
        return {(key[len(prefix):] if key.startswith(prefix) and len(key) > len(prefix) else key):
                remove_key_prefix(value, prefix) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [remove_key_prefix(item, prefix) for item in obj]
    return obj


def flatten_dict(dct, prefix=''):
    flat_dct = {}
    for key, value in dct.items():
        full_key = prefix + ':' + key if prefix else key
        if isinstance(value, dict):
            flat_dct.update(flatten_dict(value, full_key))
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                flat_dct.update(flatten_dict({str(index): item}, full_key))
        else:
            flat_dct[full_key] = value
    return flat_dct


def camel_to_snake_keys_dict(dct):
    if isinstance(dct, dict):
        result = {camel_to_snake(key): camel_to_snake_keys_dict(value) for key, value in dct.items()}
    else:
        result = dct
    return result


def camel_to_snake(name):
    name = re.sub('(.)([A-Z][a-z]+)', r'\1_\2', name)
    return re.sub('([a-z0-9])([A-Z])', r'\1_\2', name).lower()


def convert_to_um(value, unit):
    """A length in µm, by the imaging metadata converter's units; without a unit it knows, the value as it is."""
    converted = normalise(value, unit, 'µm') if unit else None
    return value if converted is None else converted


def convert_to_s(value, unit):
    conversions = {
        'ns': 1e-9, 'µs': 1e-6, 'us': 1e-6, 'ms': 1e-3,
        's': 1, 'min': 60, 'h': 3600, 'd': 86400
    }
    return value * conversions.get(unit, 1)


def print_dict(value, tab=0, max_len=250, bullet=False):
    s = ''
    if isinstance(value, dict):
        for key, subvalue in value.items():
            s += '\n'
            if bullet:
                s += '-'
                bullet = False
            s += '\t' * tab + str(key) + ': '
            if isinstance(subvalue, dict):
                s += print_dict(subvalue, tab+1)
            elif isinstance(subvalue, list):
                for v in subvalue:
                    s += print_dict(v, tab+1, bullet=True)
            else:
                subvalue = str(subvalue)
                if len(subvalue) > max_len:
                    subvalue = subvalue[:max_len] + '...'
                s += subvalue
    else:
        s += str(value) + ' '
    return s


def print_hbytes(nbytes):
    exps = ['', 'K', 'M', 'G', 'T', 'P', 'E']
    div = 1024
    exp = 0
    while nbytes > div:
        nbytes /= div
        exp += 1
    if exp < len(exps):
        e = exps[exp]
    else:
        e = f'e{exp * 3}'
    return f'{nbytes:.1f}{e}B'


def fix_bad_micro_value(value):
    if isinstance(value, str) and '\xa6\xcc' in value:
        value = value.replace('\xa6\xcc', '\xb5')
    return value


def get_available_memory(cgroup_root='/sys/fs/cgroup', proc_cgroup='/proc/self/cgroup', environ=None):
    """
    Memory (bytes) this process can still use: the free system memory, limited by the memory limit of its (Slurm job)
    cgroup, else of the Slurm job (SLURM_MEM_PER_NODE / SLURM_MEM_PER_CPU) - these see the whole node's memory.
    """
    import psutil
    environ = os.environ if environ is None else environ
    available = psutil.virtual_memory().available
    cgroup_available = _get_cgroup_available_memory(cgroup_root, proc_cgroup)
    if cgroup_available is not None:
        return min(available, cgroup_available)
    # no cgroup (limit): Slurm job memory (MB), less what this process uses
    mem_mb = environ.get('SLURM_MEM_PER_NODE')
    if not mem_mb and environ.get('SLURM_MEM_PER_CPU'):
        ncpus = environ.get('SLURM_CPUS_ON_NODE') or environ.get('SLURM_CPUS_PER_TASK') or 1
        mem_mb = int(environ['SLURM_MEM_PER_CPU']) * int(ncpus)
    if mem_mb:
        limit = int(mem_mb) * 1024 * 1024
        available = min(available, max(limit - psutil.Process().memory_info().rss, 0))
    return available


def _get_cgroup_available_memory(cgroup_root, proc_cgroup):
    # smallest (limit - usage) of this process's memory cgroup and its parents (e.g. the Slurm job above its step)
    try:
        with open(proc_cgroup) as file:
            lines = file.read().splitlines()
    except OSError:
        return None
    candidates = []
    for line in lines:
        _, controllers, path = line.split(':', 2)
        if controllers == '':
            # cgroup v2 (unified)
            base, limit_file, usage_file = cgroup_root, 'memory.max', 'memory.current'
        elif 'memory' in controllers.split(','):
            base, limit_file, usage_file = os.path.join(cgroup_root, 'memory'), 'memory.limit_in_bytes', \
                'memory.usage_in_bytes'
        else:
            continue
        parts = [part for part in path.split('/') if part]
        for depth in range(len(parts), -1, -1):
            folder = os.path.join(base, *parts[:depth])
            try:
                with open(os.path.join(folder, limit_file)) as file:
                    limit = file.read().strip()
                with open(os.path.join(folder, usage_file)) as file:
                    usage = int(file.read().strip())
            except (OSError, ValueError):
                continue
            # no limit: 'max' (v2) or a huge number (v1)
            if limit.isdigit() and int(limit) < 2 ** 60:
                candidates.append(max(int(limit) - usage, 0))
    return min(candidates) if candidates else None


def fits_in_memory(shape, dtype, available=None):
    """
    Check if image data fits in memory to convert it there: the data and its pyramid (+1/3), and the float64 copy
    (with its resized output) skimage resize makes of a level. Else it is converted lazily (dask / tiles).
    """
    npixels = float(np.prod(shape))
    needed = npixels * np.dtype(dtype).itemsize * 4 / 3 + npixels * 8 * 1.25
    if available is None:
        available = get_available_memory()
    return needed < available


def list_ome_channels(metadata):
    """
    Give the channels of OME metadata (Image.Pixels.Channel) as a list, also a single one, which XML read into a
    dict gives as a dict: the imaging metadata converter maps channels as list items, and fails on one in no list.
    """
    if isinstance(metadata, list):
        return [list_ome_channels(item) for item in metadata]
    if not isinstance(metadata, dict):
        return metadata
    metadata = {key: list_ome_channels(value) if key in ('OME', 'Image', 'Pixels') else value
                for key, value in metadata.items()}
    if isinstance(metadata.get('Pixels'), dict) and isinstance(metadata['Pixels'].get('Channel'), dict):
        metadata['Pixels']['Channel'] = [metadata['Pixels']['Channel']]
    return metadata
