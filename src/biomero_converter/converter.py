import json
import logging
import numpy as np
import os.path
import shutil

from biomero_converter.helper import create_source, create_writer
from biomero_converter.parameters import DEFAULT_OUTPUT_FORMAT, RETRY_ATTEMPTS
from biomero_converter.progress import Progress
from biomero_converter.util import validate_filename


def init_logging(log_filename, verbose=False):
    """
    Initialize logging to file and optionally to console.

    Args:
        log_filename (str): Path to the log file.
        verbose (bool): If True, also log to console.
    """
    basepath = os.path.dirname(log_filename)
    if basepath and not os.path.exists(basepath):
        os.makedirs(basepath)
    handlers = [logging.FileHandler(log_filename, encoding='utf-8')]
    if verbose:
        handlers += [logging.StreamHandler()]
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s',
                        handlers=handlers,
                        encoding='utf-8')

    logging.getLogger('ome_zarr').setLevel(logging.WARNING)     # mute verbose ome_zarr logging


def convert(input_filename, output_folder, alt_output_folder=None,
            output_format=None, show_progress=False, verbose=False, max_attempts=RETRY_ATTEMPTS, progress=None,
            overwrite=True, **kwargs):
    """
    Convert an input file to OME format (retrying a failed conversion); see _convert().

    Args:
        progress (callable, optional): Called with the progress of the conversion as a fraction (0 to 1), e.g.
            for a progress bar in an application; a retry starts again from 0.
        overwrite (bool): If False, outputs that already exist are skipped (see _convert_single()).
            An output that would replace or modify the input is always refused (OutputPathError).
    """
    max_attempts = max(max_attempts, 1)
    first_error = None
    for attempt in range(1, max_attempts + 1):
        try:
            return _convert(input_filename, output_folder, alt_output_folder=alt_output_folder,
                            output_format=output_format, show_progress=show_progress, verbose=verbose,
                            progress=Progress(progress), overwrite=overwrite, **kwargs)
        except OutputPathError:
            raise       # a retry would refuse again
        except Exception as e:
            # Log every attempt (with the traceback of the first): a retry can fail differently as a
            # side effect of the first failure (e.g. a half-imported module), hiding the real cause.
            logging.error(f'Conversion attempt {attempt}/{max_attempts} failed: {e!r}',
                          exc_info=(attempt == 1))
            if first_error is None:
                first_error = e
    raise Exception(f'Conversion failed after {max_attempts} attempts: {input_filename} '
                    f'(first error: {first_error!r})') from first_error


def _convert(input_filename, output_folder, alt_output_folder=None,
             output_format=None, show_progress=False, verbose=False, progress=None, overwrite=True, **kwargs):
    """
    Convert an input file to OME format and write to output folder(s).

    Args:
        input_filename (str): Path to the input file.
        output_folder (str): Output folder path.
        alt_output_folder (str, optional): Alternative output folder path.
        output_format (str, optional): Output format string.
        show_progress (bool): If True, print progress.
        verbose (bool): If True, enable verbose logging.
        progress (Progress, optional): Progress of the conversion.

    Returns:
        str: JSON string with conversion result info array.
    """
    progress = progress or Progress()

    # Check if input is an Incucyte archive and handle multiple plates
    input_ext = os.path.splitext(input_filename)[1].lower()
    if input_ext == '.icarch':
        from biomero_converter.helper import get_incucyte_plates

        available_plates = get_incucyte_plates(input_filename)

        # If plate_id not specified, process all plates
        if 'plate_id' not in kwargs or kwargs['plate_id'] is None:
            plate_list = '", "'.join(available_plates)
            logging.info(f'Processing {len(available_plates)} '
                         f'plate(s): "{plate_list}"')
            results = []
            for index, plate_id in enumerate(available_plates):
                logging.info(f'Processing plate {plate_id}')
                plate_kwargs = kwargs.copy()
                plate_kwargs['plate_id'] = plate_id
                result = _convert_single(
                    input_filename, output_folder,
                    alt_output_folder=alt_output_folder,
                    output_format=output_format,
                    show_progress=show_progress,
                    verbose=verbose,
                    progress=progress.part(index / len(available_plates), (index + 1) / len(available_plates)),
                    overwrite=overwrite,
                    **plate_kwargs)
                results.extend(json.loads(result))
            return json.dumps(results)

    # Leica file: each image (if not specified) and each position of a tile scan with gaps (if not specified);
    # ND2 file or folder that is not a plate: each position (if not specified)
    from biomero_converter.helper import LEICA_EXTENSIONS, is_nd2
    selections = None
    if input_ext in LEICA_EXTENSIONS:
        selections = get_leica_selections(input_filename, kwargs)
    elif is_nd2(input_filename):
        selections = get_nd2_selections(input_filename, kwargs)
    if selections is not None:
        logging.info(f'Processing {len(selections)} image(s)')
        results = []
        for index, selection_kwargs in enumerate(selections):
            result = _convert_single(
                input_filename, output_folder,
                alt_output_folder=alt_output_folder,
                output_format=output_format,
                show_progress=show_progress,
                verbose=verbose,
                progress=progress.part(index / len(selections), (index + 1) / len(selections)),
                overwrite=overwrite,
                **selection_kwargs)
            results.extend(json.loads(result))
        return json.dumps(results)

    # Single source conversion
    return _convert_single(
        input_filename, output_folder,
        alt_output_folder=alt_output_folder,
        output_format=output_format,
        show_progress=show_progress,
        verbose=verbose,
        progress=progress,
        overwrite=overwrite,
        **kwargs)


def get_leica_selections(input_filename, kwargs):
    """
    Get the source kwargs of each output of a Leica file: every image if none is selected (image_uuid /
    image_index), and every position of a tile scan with gaps between its tiles if no position is given.

    Returns:
        list: Source kwargs per output, in file order.
    """
    from biomero_converter.LeicaSource import LeicaSource

    if kwargs.get('image_uuid') or kwargs.get('image_index') is not None:
        selections = [kwargs]
    else:
        selections = [{**kwargs, 'image_index': index}
                      for index in range(LeicaSource.get_image_count(input_filename))]
    if kwargs.get('position') is not None:
        return selections
    expanded = []
    for selection in selections:
        image_kwargs = {key: value for key, value in selection.items() if key in ('image_uuid', 'image_index')}
        position_count = LeicaSource.get_position_count(input_filename, **image_kwargs)
        if position_count:
            logging.info(f'Leica image {image_kwargs}: tile scan with gaps, converting its {position_count} positions')
            expanded.extend({**selection, 'position': position} for position in range(position_count))
        else:
            expanded.append(selection)
    return expanded


def get_nd2_selections(input_filename, kwargs):
    """
    Get the source kwargs of each output of an ND2 file or folder: every position if it is not a plate and no
    position is given, else the input as a whole.

    Returns:
        list: Source kwargs per output, in file order.
    """
    from biomero_converter.Nd2Source import Nd2Source

    if kwargs.get('position') is not None:
        return [kwargs]
    position_count = Nd2Source.get_position_count(input_filename)
    if position_count > 1:
        logging.info(f'{input_filename}: positions that are not wells of a plate, converting its {position_count} positions')
        return [{**kwargs, 'position': position} for position in range(position_count)]
    return [kwargs]


class OutputPathError(ValueError):
    """The output would replace the input, or be written inside it (e.g. inside an OME-Zarr input folder)."""


def check_output_path(input_path, output_path):
    """Raise OutputPathError if writing output_path would replace or modify input_path."""
    paths = [os.path.normcase(os.path.abspath(path)) for path in (input_path, output_path)]
    if os.path.commonpath(paths) in paths:
        raise OutputPathError(f'The output {output_path} would replace or modify the input {input_path}; '
                              f'choose another output folder')


def _convert_single(input_filename, output_folder, alt_output_folder=None,
                    output_format=None, show_progress=False,
                    verbose=False, progress=None, overwrite=True, license=None, part_of=None, metadata_file=None,
                    **kwargs):
    """
    Convert a single source to OME format.

    Args:
        input_filename (str): Path to the input file.
        output_folder (str): Output folder path.
        alt_output_folder (str, optional): Alternative output folder path.
        output_format (str, optional): Output format string (default: DEFAULT_OUTPUT_FORMAT,
            or 'ometiff' for OME-Zarr input).
        show_progress (bool): If True, print progress.
        verbose (bool): If True, enable verbose logging.
        progress (Progress, optional): Progress of the conversion.
        overwrite (bool): If False, an output that already exists is not written again: it is skipped, and its
            result has 'skipped': True.
        license (str, optional): URL of the license of the output, stated in its RO-Crate (OME-Zarr only;
            default: fair-metadata-integration's, CC BY 4.0).
        part_of (str, optional): URL of the ISA record (e.g. an assay in FAME / SEEK) the output belongs to, stated
            in its RO-Crate (OME-Zarr only). A fame.json or seek.json next to the input is packaged in the RO-Crate
            as it is, either way.
        metadata_file (str, optional): A separate file of acquisition metadata (e.g. XML exported by the
            microscope software), used as well as the input's own: where both give a value, the file's.
        **kwargs: Source-specific parameters (e.g., plate_id for Incucyte).

    Returns:
        str: JSON string with conversion result info array.
    """

    if output_format is None:
        # default output format (OME-Zarr), unless the input is OME-Zarr
        input_ext = os.path.splitext(input_filename)[1].lower()
        if 'zar' in input_ext:
            output_format = 'ometiff'
        else:
            output_format = DEFAULT_OUTPUT_FORMAT

    logging.info(f'Importing {input_filename}')
    source = create_source(input_filename, metadata_file=metadata_file, **kwargs)
    writer, output_ext = create_writer(output_format, verbose=verbose)
    
    source.init_metadata()
    name = source.get_name()

    # For Incucyte sources with plates, organize output in subfolders
    if os.path.splitext(input_filename)[1].lower() == '.icarch' and source.plate_id:
        # Create plate-specific subfolder
        plate_folder = f"plate_{source.plate_id}"
        output_folder = os.path.join(output_folder, plate_folder)
        if alt_output_folder:
            alt_output_folder = os.path.join(alt_output_folder, plate_folder)

    output_path = os.path.join(output_folder, validate_filename(name) + output_ext)

    progress = progress or Progress()
    try:
        check_output_path(input_filename, output_path)
        if not overwrite and os.path.exists(output_path):
            logging.info(f'Skipped    {output_path}: it already exists')
            return json.dumps([{'name': name, 'full_path': output_path, 'skipped': True}])
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)
        output = writer.write(output_path, source, progress=progress, license=license, part_of=part_of, **kwargs)
    finally:
        source.close()

    if show_progress:
        print(f'Converting {input_filename} to {output_path}')

    result = {'name': name}
    full_output_path = output.pop('output_path')
    if isinstance(full_output_path, list):
        full_path = full_output_path[0]
    else:
        full_path = full_output_path
    result['full_path'] = full_path
    message = f'Exported   {full_path}'

    if alt_output_folder:
        if not os.path.exists(alt_output_folder):
            os.makedirs(alt_output_folder)

        alt_output_path = os.path.join(alt_output_folder, os.path.basename(full_path))
        if isinstance(full_output_path, list):
            for path in full_output_path:
                alt_path = os.path.join(alt_output_folder, os.path.basename(path))
                shutil.copy2(path, alt_path)
        elif os.path.isdir(full_output_path):
            shutil.copytree(full_output_path, alt_output_path, dirs_exist_ok=True)
        else:
            shutil.copy2(full_output_path, alt_output_path)

        result['alt_path'] = alt_output_path
        message += f' and {alt_output_path}'

    if 'window' in output:
        window = np.array(output.pop('window')).tolist()
        if len(window) == 2:  # empty when the source has no value range (e.g. OME-Zarr without omero)
            output['channel_mins'] = window[0]
            output['channel_maxs'] = window[1]

    if output:
        result['keyvalues'] = [output]

    logging.info(message)
    if show_progress:
        print(message)

    progress.report(1, force=True)
    return json.dumps([result])
