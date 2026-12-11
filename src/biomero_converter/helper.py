import os.path


LEICA_EXTENSIONS = ['.lif', '.lof', '.lifext', '.xlif', '.xlcf', '.xlef']
WHOLE_SLIDE_EXTENSIONS = ['.mrxs', '.isyntax']     # TiledSource: option crop_to_scan


def create_source(filename, **kwargs):
    """
    Create an image source object based on the input file extension.

    Args:
        filename (str): Path to the input file or Incucyte .icarch file.
        **kwargs: Source-specific parameters (e.g., plate_id for Incucyte), and metadata_file: a separate file of
            acquisition metadata (e.g. XML exported by the microscope software) to use as well (see
            ImageSource.set_metadata_file()).

    Returns:
        ImageSource: Source object for the input file.

    Raises:
        ValueError: If the file format is unsupported.
    """
    metadata_file = kwargs.pop('metadata_file', None)
    source = _create_source(filename, **kwargs)
    if metadata_file:
        source.set_metadata_file(metadata_file)
    return source


def _create_source(filename, **kwargs):
    input_ext = os.path.splitext(filename)[1].lower()
    if input_ext not in WHOLE_SLIDE_EXTENSIONS:
        kwargs.pop('crop_to_scan', None)

    if input_ext in LEICA_EXTENSIONS:
        from biomero_converter.LeicaSource import LeicaSource
        source = LeicaSource(filename, **kwargs)
    elif input_ext == '.db':
        from biomero_converter.ImageDbSource import ImageDbSource
        source = ImageDbSource(filename)
    elif input_ext == '.icarch':
        # Incucyte archive file - use parent folder for source
        if not os.path.isfile(filename):
            raise ValueError(
                f'Incucyte archive file not found: {filename}'
            )
        archive_folder = os.path.dirname(filename)
        # Verify EssenFiles folder exists
        essen_path = os.path.join(archive_folder, 'EssenFiles')
        if not os.path.isdir(essen_path):
            raise ValueError(
                f'EssenFiles folder not found in: {archive_folder}. '
                f'Expected Incucyte archive structure.'
            )
        from biomero_converter.IncucyteSource import IncucyteSource
        # Pass kwargs to IncucyteSource (e.g., plate_id)
        source = IncucyteSource(archive_folder, **kwargs)
    elif input_ext == '.isyntax':
        from biomero_converter.ISyntaxSource import ISyntaxSource
        source = ISyntaxSource(filename, **kwargs)
    elif input_ext == '.mrxs':
        from biomero_converter.MiraxSource import MiraxSource
        source = MiraxSource(filename, **kwargs)
    elif '.zar' in input_ext:
        from biomero_converter.OmeZarrSource import OmeZarrSource
        source = OmeZarrSource(filename, **kwargs)
    elif '.tif' in input_ext or input_ext in ('.ome', '.xml'):
        from biomero_converter.TiffSource import TiffSource
        source = TiffSource(filename, **kwargs)
    elif is_nd2(filename):
        from biomero_converter.Nd2Source import Nd2Source
        source = Nd2Source(filename, **kwargs)
    elif is_dicom(filename):
        from biomero_converter.DicomSource import DicomSource
        source = DicomSource(filename, **kwargs)
    else:
        from biomero_converter.GenericSource import GenericSource
        source = GenericSource(filename, **kwargs)
    return source


def is_nd2(filename):
    """
    Check if the input is a Nikon .nd2 file or a folder holding .nd2 files (e.g. a JOBS plate acquisition).
    """
    if os.path.splitext(filename)[1].lower() == '.nd2':
        return True
    from biomero_converter.Nd2Source import Nd2Source
    return Nd2Source.is_nd2_folder(filename)


def is_dicom(filename):
    """
    Check if the input is a DICOM file (by extension or content), a DICOMDIR or a folder holding DICOM files.
    """
    if os.path.splitext(filename)[1].lower() in ['.dcm', '.dicom']:
        return True
    from pydicom.misc import is_dicom as is_dicom_file
    if os.path.isdir(filename):
        for root, _, filenames in os.walk(filename):
            for name in filenames:
                if is_dicom_file(os.path.join(root, name)):
                    return True
        return False
    return os.path.isfile(filename) and is_dicom_file(filename)


def get_incucyte_plates(filename):
    """
    Get all available plate IDs from an Incucyte archive.
    
    Args:
        filename (str): Path to the Incucyte archive folder or .icarch file.
        
    Returns:
        list: List of plate IDs (strings) found in the archive.
        
    Raises:
        ValueError: If the path is not a valid Incucyte archive.
    """
    # If it's an .icarch file, use its parent folder
    if os.path.isfile(filename) and filename.lower().endswith('.icarch'):
        archive_folder = os.path.dirname(filename)
    elif os.path.isdir(filename):
        archive_folder = filename
    else:
        raise ValueError(
            f'Invalid Incucyte archive path. Expected folder or .icarch '
            f'file: {filename}'
        )
    
    from biomero_converter.IncucyteSource import IncucyteSource
    return IncucyteSource.get_available_plates(archive_folder)


def get_selections(filename):
    """
    Get the parts of an input that can be converted on their own, for a user to choose from.

    Args:
        filename (str): Path to the input file or folder.

    Returns:
        list: (label, source kwargs) per Leica image, Incucyte plate, DICOM series or ND2 position (not of a plate),
        in file order; passing the
        source kwargs to convert() converts only that part. Empty when the input has no separate parts.
    """
    input_ext = os.path.splitext(filename)[1].lower()
    if input_ext in LEICA_EXTENSIONS:
        from biomero_converter.LeicaSource import LeicaSource
        # label: the image name with the start of its UUID (older files without UUIDs: its index)
        return [(f"{name} [{kwargs['image_uuid'][:8]}]" if 'image_uuid' in kwargs
                 else f"{name} [#{kwargs['image_index']}]", kwargs)
                for name, kwargs in LeicaSource.get_images(filename)]
    if input_ext == '.icarch':
        return [(f'Plate {plate_id}', {'plate_id': plate_id}) for plate_id in get_incucyte_plates(filename)]
    if input_ext in ('.db', '.isyntax', '.mrxs') or '.zar' in input_ext or '.tif' in input_ext             or input_ext in ('.ome', '.xml'):
        # single image or plate (same order as create_source, so OME-Zarr folders are not searched for DICOM)
        return []
    if is_nd2(filename):
        from biomero_converter.Nd2Source import Nd2Source
        # positions that are not wells of a plate, converted separately
        return [(f'Position {position}', {'position': position})
                for position in range(Nd2Source.get_position_count(filename))]
    if is_dicom(filename):
        from biomero_converter.DicomSource import DicomSource
        # label: the series name (as used for the output), its number of slices and the end of its UID
        return [(f"{' '.join(name.split())} ({nslices} {'slice' if nslices == 1 else 'slices'}) "
                 f"[...{series_uid[-8:]}]", {'image_uuid': series_uid})
                for series_uid, (name, nslices) in DicomSource.get_series_names(filename).items()]
    return []


def create_incucyte_source(filename, plate_id=None):
    """
    Create an IncucyteSource object for a specific plate.
    
    Args:
        filename (str): Path to the Incucyte archive folder or .icarch file.
        plate_id (str, optional): Specific plate ID to process. If None,
                                 uses the first available plate if multiple
                                 plates exist.
        
    Returns:
        IncucyteSource: Source object for the specified plate.
        
    Raises:
        ValueError: If the path is not a valid Incucyte archive.
    """
    # If it's an .icarch file, use its parent folder
    if os.path.isfile(filename) and filename.lower().endswith('.icarch'):
        archive_folder = os.path.dirname(filename)
    elif os.path.isdir(filename):
        archive_folder = filename
    else:
        raise ValueError(
            f'Invalid Incucyte archive path. Expected folder or .icarch '
            f'file: {filename}'
        )
    
    from biomero_converter.IncucyteSource import IncucyteSource
    return IncucyteSource(archive_folder, plate_id=plate_id)


def create_writer(output_format, verbose=False):
    """
    Create a writer object and output extension based on the output format.

    Args:
        output_format (str): Output format string: 'omezarr04', 'omezarr05', 'omezarr06' (OME-Zarr version) or 'ometiff'.
            The legacy names 'omezarr2' and 'omezarr3' (Zarr version) are still accepted.
        verbose (bool): If True, enables verbose output.

    Returns:
        tuple: (writer object, output file extension)

    Raises:
        ValueError: If the output format is unsupported.
    """
    if 'zar' in output_format:
        version = ''.join(c for c in output_format if c.isdigit())
        if version in ('04', '4', '2'):
            ome_version = '0.4'
        elif version in ('05', '5', '3'):
            ome_version = '0.5'
        elif version in ('06', '6'):
            ome_version = '0.6'
        else:
            raise ValueError(f'Unsupported output format: {output_format}')
        from biomero_converter.OmeZarrWriter import OmeZarrWriter
        writer = OmeZarrWriter(ome_version=ome_version, verbose=verbose)
        ext = '.ome.zarr'
    elif 'tif' in output_format:
        from biomero_converter.OmeTiffWriter import OmeTiffWriter
        writer = OmeTiffWriter(verbose=verbose)
        ext = '.ome.tiff'
    else:
        raise ValueError(f'Unsupported output format: {output_format}')
    return writer, ext
