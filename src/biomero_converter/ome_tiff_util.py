from datetime import datetime, timedelta
import numpy as np
from ome_types._mixins._ids import ID_COUNTER
from ome_types.model import *
from ome_types import to_xml
from tifffile import xml2dict
import re
import uuid

from biomero_converter.color_conversion import rgba_to_int, int_to_rgba
from biomero_converter.parameters import VERSION
from biomero_converter.util import *


INVALID_XML_CHARS = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f]')


def metadata_to_dict(xml_metadata):
    metadata = xml2dict(xml_metadata)
    if 'OME' in metadata:
        metadata = metadata['OME']
    return metadata


def remove_invalid_xml_chars(value):
    # control characters (e.g. a \x01 user name in Ciqtek metadata) are not allowed in XML 1.0
    return INVALID_XML_CHARS.sub('', str(value))


def create_uuid():
    return f'urn:uuid:{uuid.uuid4()}'


def reset_ome_ids():
    ID_COUNTER.clear()   # this will reset all reference/ids


def read_ome_xml_metadata(metadata):
    pixel_size = {}
    position = {}
    channels = []
    rows = set()
    columns = set()
    fields = set()
    wells = {}
    image_refs = {}
    acquisition_metadata = {}

    image0 = ensure_list(metadata.get('Image', []))[0]
    is_plate = 'Plate' in metadata
    if is_plate:
        for plate in ensure_list(metadata['Plate']):
            name = plate.get('Name')
            row_naming_convention = plate.get('RowNamingConvention', NamingConvention.LETTER.name)
            column_naming_convention = plate.get('ColumnNamingConvention', NamingConvention.NUMBER.name)
            for well in ensure_list(plate.get('Well', [])):
                row = create_row_col_label(well['Row'], row_naming_convention)
                column = create_row_col_label(well['Column'], column_naming_convention)
                rows.add(row)
                columns.add(column)
                label = f'{row}{column}'
                wells[label] = well['ID']
                image_refs[label] = {}
                for sample in ensure_list(well.get('WellSample', [])):
                    sample_id_parts = sample['ID'].split(':')
                    field_id = sample_id_parts[-1]
                    fields.add(int(field_id))
                    image_refs[label][int(field_id)] = sample['ImageRef']['ID']
            if 'Rows' in plate:
                rows = [create_row_col_label(row, row_naming_convention) for row in range(plate['Rows'])]
            else:
                rows = sorted(rows)
            if 'Columns' in plate:
                columns = [create_row_col_label(col, column_naming_convention) for col in range(plate['Columns'])]
            else:
                columns = sorted(columns, key=int)
        wells = list(wells.keys())
        fields = sorted(fields)
    else:
        name = image0.get('Name')
    acquisition_datetime = image0.get('AcquisitionDate')
    pixels = image0.get('Pixels', {})
    dtype0 = pixels['Type'].lower()
    if dtype0 in ['float', 'double']:
        dtype0 = 'float64' if dtype0 == 'double' else 'float32'
    dtype = np.dtype(dtype0)
    if 'PhysicalSizeX' in pixels:
        pixel_size['x'] = convert_to_um(float(pixels.get('PhysicalSizeX')), pixels.get('PhysicalSizeXUnit'))
    if 'PhysicalSizeY' in pixels:
        pixel_size['y'] = convert_to_um(float(pixels.get('PhysicalSizeY')), pixels.get('PhysicalSizeYUnit'))
    if 'PhysicalSizeZ' in pixels:
        pixel_size['z'] = convert_to_um(float(pixels.get('PhysicalSizeZ')), pixels.get('PhysicalSizeZUnit'))
    plane = ensure_list(pixels.get('Plane', []))[0] if pixels.get('Plane') else None
    if plane:
        if 'PositionX' in plane:
            position['x'] = convert_to_um(float(plane.get('PositionX')), plane.get('PositionXUnit'))
        if 'PositionY' in plane:
            position['y'] = convert_to_um(float(plane.get('PositionY')), plane.get('PositionYUnit'))
        if 'PositionZ' in plane:
            position['z'] = convert_to_um(float(plane.get('PositionZ')), plane.get('PositionZUnit'))
    for channel0 in ensure_list(pixels.get('Channel', [])):
        channel = {}
        if 'Name' in channel0:
            channel['label'] = channel0['Name']
        if 'Color' in channel0:
            channel['color'] = int_to_rgba(channel0['Color'])
        # all additional channel metadata
        for key, value in channel0.items():
            if key not in ['Name', 'Color'] and value is not None:
                channel[camel_to_snake(key)] = value
        channels.append(channel)
    if 'SignificantBits' in pixels:
        bits_per_pixel = int(pixels['SignificantBits'])
    else:
        bits_per_pixel = dtype.itemsize * 8

    # all additional metadata
    acquisition_metadata.update(camel_to_snake_keys_dict(metadata.get('Instrument', {})))
    acquisition_metadata.update(camel_to_snake_keys_dict(image0.get('ObjectiveSettings', {})))

    # empty element gives None
    for annotations_type, annotations in (metadata.get('StructuredAnnotations') or {}).items():
        for annotation in ensure_list(annotations):
            key, value = annotation.get('ID'), annotation.get('Value')
            if 'Namespace' in annotation:
                key = annotation['Namespace']
            if 'pyramidresolution' not in key.lower():
                if isinstance(value, dict) and 'M' in value:
                    value = {item.get('K'): item.get('value') for item in ensure_list(value['M'])}
                acquisition_metadata[key] = value

    return (name, is_plate, pixel_size, position, dtype, bits_per_pixel, channels, acquisition_metadata, acquisition_datetime,
            wells, list(rows), list(columns), list(fields), image_refs)


def read_ome_acquisition_end_datetime(metadata):
    # the acquisition date plus the time of its last plane
    image0 = ensure_list(metadata.get('Image', []))[0]
    acquisition_datetime = image0.get('AcquisitionDate')
    planes = ensure_list(image0.get('Pixels', {}).get('Plane', []))
    delta_ts = [convert_to_s(float(plane['DeltaT']), plane.get('DeltaTUnit', 's'))
                for plane in planes if plane.get('DeltaT') is not None]
    if not acquisition_datetime or not delta_ts:
        return None
    if isinstance(acquisition_datetime, str):
        acquisition_datetime = datetime.fromisoformat(acquisition_datetime)
    return acquisition_datetime + timedelta(seconds=max(delta_ts))


def create_metadata(source, dim_order='tczyx', uuid=None, image_uuids=None, image_filenames=None, wells=None,
                    metadata_only=False):
    ome = OME()
    if uuid is None:
        uuid = create_uuid()
    ome.uuid = uuid
    ome.creator = f'nl.biomero.OmeTiffWriter {VERSION}'

    acquisition_metadata = source.get_acquisition_metadata().copy()
    model_metadata = source.get_model_metadata()
    model_instrument = model_metadata.get('Instrument', {})
    model_objective = model_metadata.get('Objective', {})
    instrument_id = None
    objective_id = None
    detector_id = None
    if acquisition_metadata:
        microscope = Microscope()
        has_microscope = False
        manufacturer = acquisition_metadata.pop('manufacturer', model_instrument.get('Manufacturer'))
        if manufacturer is not None:
            microscope.manufacturer = manufacturer
            has_microscope = True
        model = acquisition_metadata.pop('model', model_instrument.get('Model', model_instrument.get('Name')))
        if model is not None:
            microscope.model = model
            has_microscope = True
        serial_number = acquisition_metadata.pop('serial_number', None)
        if serial_number is not None:
            microscope.serial_number = serial_number
            has_microscope = True

        objective = Objective()
        has_objective = False
        magnification = acquisition_metadata.pop('magnification',
                                            acquisition_metadata.pop('nominal_magnification',
                                                                acquisition_metadata.pop('NominalMagnification',
                                                                                         model_objective.get('Magnification'))))
        if magnification is not None:
            objective.nominal_magnification = magnification
            has_objective = True
        lens_na = acquisition_metadata.pop('n_a', acquisition_metadata.pop('lens_na', model_objective.get('LensNA')))
        if lens_na is not None:
            objective.lens_na = lens_na
            has_objective = True
        working_distance = acquisition_metadata.pop('working_distance', None)
        if working_distance is not None:
            objective.working_distance = working_distance
            objective.working_distance_unit = acquisition_metadata.pop('working_distance_unit', UnitsLength.MICROMETER)
            has_objective = True
        immersion = acquisition_metadata.pop('immersion', model_objective.get('ImmersionType'))
        # the model's immersions include LiMi's, such as Mineral Oil, that OME's enumeration does not
        if immersion in {member.value for member in Objective_Immersion}:
            ome_immersion = Objective_Immersion(immersion)
            objective.immersion = ome_immersion

        if model_objective.get('Model'):
            objective.model = str(model_objective['Model'])
            has_objective = True

        detector = create_detector(model_instrument.get('Detector'))

        if has_microscope or has_objective or detector is not None:
            instrument = Instrument()
            instrument_id = instrument.id
            if detector is not None:
                detector_id = detector.id
                instrument.detectors.append(detector)
            if has_microscope:
                instrument.microscope = microscope
            if has_objective:
                objective_id = objective.id
                instrument.objectives.append(objective)
            ome.instruments = [instrument]

    if source.is_screen():
        if wells is None:
            wells = source.get_wells()

        nrows, row_type = get_row_col_len_type(source.get_rows())
        ncols, col_type = get_row_col_len_type(source.get_columns())

        plate = Plate()
        plate.name = source.get_name()
        plate.rows = nrows
        plate.columns = ncols
        plate.row_naming_convention = row_type
        plate.column_naming_convention = col_type

        image_index = 0
        for well_id in wells:
            row, col = split_well_name(well_id)
            row_index = get_row_col_index(row)
            col_index = get_row_col_index(col)
            well = Well(row=row_index, column=col_index)
            well.id = f'Well:{row_index}:{col_index}'
            for field in source.get_fields():
                sample = WellSample(index=image_index)
                sample.id = f'WellSample:{row_index}:{col_index}:{field}'
                position = source.get_field_position_um(well_id, field)
                if 'x' in position:
                    sample.position_x = position['x']
                    sample.position_x_unit = UnitsLength.MICROMETER
                if 'y' in position:
                    sample.position_y = position['y']
                    sample.position_y_unit = UnitsLength.MICROMETER

                image_name = f'Well {well_id}, Field #{int(field) + 1}'
                image_uuid = image_uuids[image_index] if image_uuids is not None else None
                image_filename = image_filenames[image_index] if image_filenames is not None else None
                image = create_image_metadata(source,
                                              image_name,
                                              dim_order,
                                              image_uuid,
                                              image_filename,
                                              instrument_id=instrument_id,
                                              objective_id=objective_id, detector_id=detector_id,
                                              metadata_only=metadata_only,
                                              plane_metadata=source.get_plane_metadata(well_id, field))
                ome.images.append(image)

                image_ref = ImageRef(id=image.id)   # assign id at instantiation to avoid auto sequence increment
                sample.image_ref = image_ref
                well.well_samples.append(sample)

                image_index += 1

            plate.wells.append(well)

        ome.plates = [plate]
    else:
        image_filename0 = image_filenames[0] if image_filenames is not None else None
        ome.images = [
            create_image_metadata(source, source.get_name(), dim_order, ome.uuid, image_filename0,
                                  instrument_id=instrument_id, objective_id=objective_id, detector_id=detector_id,
                                  metadata_only=metadata_only, position=source.get_position_um(),
                                  plane_metadata=source.get_plane_metadata())
        ]

    map_dict = {}
    for acq_key, acq_value in acquisition_metadata.items():
        if acq_key == 'XMLAnnotation':
            # cls = getattr(sys.modules[__name__], 'XMLAnnotation')
            # annotation = cls(acquisition_element)
            # TODO: fix this; does value need converting to XML?
            annotation = XMLAnnotation(value=acq_value)
            ome.structured_annotations.append(annotation)
        elif 'map' in acq_key.lower():
            map_dict.update(acq_value)
        elif isinstance(acq_value, (dict, list, tuple)):
            map_dict.update(flatten_dict({acq_key: acq_value}))
        else:
            map_dict[acq_key] = acq_value

    if map_dict:
        annotation = MapAnnotation(value=Map(ms=[Map.M(k=remove_invalid_xml_chars(key), value=remove_invalid_xml_chars(value))
                                                 for key, value in map_dict.items()]))
        ome.structured_annotations.append(annotation)
        # linked to what it describes: readers (e.g. OMERO) do not show an annotation nothing refers to
        for described in (ome.plates or ome.images):
            described.annotation_refs.append(AnnotationRef(id=annotation.id))

    return to_xml(ome)


def create_image_metadata(source, image_name, dim_order='tczyx', image_uuid=None, image_filename=None,
                          instrument_id=None, objective_id=None, detector_id=None, metadata_only=False, position=None,
                          plane_metadata=None):
    t, c, z, y, x = [source.get_shape()[source.dim_order.index(dim)] if dim in source.get_dim_order() else 1
                     for dim in 'tczyx']
    pixel_size = source.get_pixel_size_um()
    channels = source.get_channels()
    if source.is_rgb():
        ome_channels = [Channel(name='rgb', samples_per_pixel=3)]
    elif len(channels) < c:
        ome_channels = [Channel(name=f'{channeli}', samples_per_pixel=1) for channeli in range(c)]
    else:
        ome_channels = []
        for channeli, channel in enumerate(channels):
            ome_channel = Channel()
            ome_channel.name = channel.get('label', channel.get('Name', f'{channeli}'))
            ome_channel.samples_per_pixel = 1

            color = channel.get('color', channel.get('Color'))
            if color is not None:
                ome_channel.color = Color(rgba_to_int(color))
            acquisition_mode = channel.get('acquisition_mode', channel.get('AcquisitionMode'))
            if acquisition_mode:
                ome_channel.acquisition_mode = acquisition_mode
            emission_wavelength = channel.get('emission_wavelength', channel.get('EmissionWavelength'))
            if emission_wavelength is not None:
                ome_channel.emission_wavelength = emission_wavelength
                ome_channel.emission_wavelength_unit = channel.get('emission_wavelength_unit', UnitsLength.NANOMETER)
            excitation_wavelength = channel.get('excitation_wavelength', channel.get('ExcitationWavelength'))
            if excitation_wavelength is not None:
                ome_channel.excitation_wavelength = excitation_wavelength
                ome_channel.excitation_wavelength_unit = channel.get('excitation_wavelength_unit', UnitsLength.NANOMETER)
            pinhole_size = channel.get('pinhole_size', channel.get('PinholeSize'))
            if pinhole_size is not None:
                ome_channel.pinhole_size = pinhole_size
                pinhole_size_unit = channel.get('pinhole_size_unit', channel.get('PinholeSizeUnit'))
                if pinhole_size_unit:
                    ome_channel.pinhole_size_unit = pinhole_size_unit

            ome_channels.append(ome_channel)

    pixel_type = str(source.get_dtype())
    if pixel_type.startswith('float'):
        pixel_type = PixelType.DOUBLE if '64' in pixel_type else PixelType.FLOAT
    pixels = Pixels(
        dimension_order=Pixels_DimensionOrder(dim_order[::-1].upper()),
        type=PixelType(pixel_type),
        channels=ome_channels,
        size_t=t, size_c=c, size_z=z, size_y=y, size_x=x,
    )
    if metadata_only:
        pixels.metadata_only = MetadataOnly()
    elif image_uuid:
        tiff_data = TiffData()
        tiff_data.uuid = TiffData.UUID(value=image_uuid, file_name=image_filename)
        pixels.tiff_data_blocks=[tiff_data]

    if 'x' in pixel_size:
        pixels.physical_size_x = pixel_size['x']
        pixels.physical_size_x_unit = UnitsLength.MICROMETER
    if 'y' in pixel_size:
        pixels.physical_size_y = pixel_size['y']
        pixels.physical_size_y_unit = UnitsLength.MICROMETER
    if 'z' in pixel_size:
        pixels.physical_size_z = pixel_size['z']
        pixels.physical_size_z_unit = UnitsLength.MICROMETER
    significant_bits = source.get_significant_bits()
    if significant_bits:
        pixels.significant_bits = significant_bits
    if plane_metadata:
        pixels.planes = create_metadata_planes(plane_metadata)
    elif position:
        pixels.planes = create_planes(position, pixel_size, t, 1 if source.is_rgb() else c, z)

    image = Image(name=image_name, pixels=pixels)
    acquisition_datetime = source.get_acquisition_datetime()
    if acquisition_datetime:
        image.acquisition_date = acquisition_datetime
    index = pixels.id.split(':')[1]
    for channeli, channel in enumerate(pixels.channels):
        channel.id = f'Channel:{index}:{channeli}'
    if instrument_id is not None:
        image.instrument_ref = InstrumentRef(id=instrument_id)
    model_metadata = source.get_model_metadata()
    if detector_id is not None:
        binning = get_ome_binning((model_metadata.get('Instrument', {}).get('Detector') or {}).get('Binning'))
        for channel in pixels.channels:
            channel.detector_settings = DetectorSettings(id=detector_id, binning=binning)
    environment = create_imaging_environment((model_metadata.get('Image') or {}).get('ImagingEnvironment'))
    if environment is not None:
        image.imaging_environment = environment
    if objective_id is not None:
        objective_settings = ObjectiveSettings(id=objective_id)
        info = source.get_acquisition_metadata()
        refractive_index = info.get('refractive_index',
                                    source.get_model_metadata().get('ImmersionLiquid', {}).get('RefractiveIndex'))
        if refractive_index is not None:
            objective_settings.refractive_index = refractive_index
        image.objective_settings = objective_settings
    return image


def create_planes(position_um, pixel_size_um, nt, nc, nz):
    # a plane per t, c, z at the image position, z planes stepping by the z pixel size
    planes = []
    for t in range(nt):
        for c in range(nc):
            for z in range(nz):
                plane = Plane(the_t=t, the_c=c, the_z=z)
                if 'x' in position_um:
                    plane.position_x = position_um['x']
                    plane.position_x_unit = UnitsLength.MICROMETER
                if 'y' in position_um:
                    plane.position_y = position_um['y']
                    plane.position_y_unit = UnitsLength.MICROMETER
                if 'z' in position_um:
                    plane.position_z = position_um['z'] + z * pixel_size_um.get('z', 0)
                    plane.position_z_unit = UnitsLength.MICROMETER
                planes.append(plane)
    return planes


def create_metadata_planes(plane_metadata):
    # the planes the source has metadata of (ImageSource.get_plane_metadata())
    planes = []
    for (t, c, z), values in sorted(plane_metadata.items()):
        plane = Plane(the_t=t, the_c=c, the_z=z)
        if values.get('exposure_time') is not None:
            plane.exposure_time = values['exposure_time']
            plane.exposure_time_unit = UnitsTime.SECOND
        if values.get('delta_t') is not None:
            plane.delta_t = values['delta_t']
            plane.delta_t_unit = UnitsTime.SECOND
        for dim, value in values.get('position', {}).items():
            setattr(plane, f'position_{dim}', value)
            setattr(plane, f'position_{dim}_unit', UnitsLength.MICROMETER)
        planes.append(plane)
    return planes


def create_binaryonly_metadata(metadata_filename, companion_uuid):
    ome = OME()
    ome.uuid = create_uuid()
    ome.creator = f'nl.biomero.OmeTiffWriter {VERSION}'
    ome.binary_only = OME.BinaryOnly(metadata_file=metadata_filename, uuid=companion_uuid)
    return to_xml(ome), ome.uuid


def get_row_col_len_type(labels):
    max_index = max(get_row_col_index(label) for label in labels)
    nlen = max_index + 1
    is_digits = [label.isdigit() for label in labels]
    if np.all(is_digits):
        naming_convention = NamingConvention.NUMBER
    else:
        naming_convention = NamingConvention.LETTER
    return nlen, naming_convention


def get_row_col_index(label):
    if label.isdigit():
        index = int(label) - 1
    else:
        index = ord(label.upper()) - ord('A')
    return index


def create_row_col_label(index, naming_convention):
    if naming_convention.lower() == NamingConvention.LETTER.name.lower():
        label = chr(ord('A') + index)
    else:
        label = index + 1
    return str(label)


def create_resolution_metadata(source):
    pixel_size_um = source.get_pixel_size_um()
    resolution_unit = 'CENTIMETER'
    resolution = [1e4 / pixel_size_um[dim] for dim in 'xy']
    return resolution, resolution_unit


def create_detector(model_detector):
    """The OME Detector of the model's detector (Model, SerialNumber, Manufacturer), or None if it has none."""
    detector = Detector()
    has_detector = False
    for key, attribute in (('Model', 'model'), ('SerialNumber', 'serial_number'), ('Manufacturer', 'manufacturer')):
        value = (model_detector or {}).get(key)
        if value is not None:
            setattr(detector, attribute, str(value))
            has_detector = True
    return detector if has_detector else None


def get_ome_binning(binning):
    """The OME Binning of a binning such as 4, '4x4' or '4 X 4' (the same in x and y), or None."""
    if binning is None:
        return None
    match = re.fullmatch(r'\s*(\d+)\s*(?:[xX]\s*(\d+))?\s*', str(binning))
    if not match or match.group(2) not in (None, match.group(1)):
        return Binning.OTHER
    value = f'{match.group(1)}x{match.group(1)}'
    return Binning(value) if value in {member.value for member in Binning} else Binning.OTHER


def create_imaging_environment(model_environment):
    """The OME ImagingEnvironment of the model's one (Temperature, TemperatureUnit, AirPressure, Humidity,
    CO2Percent, the last two as fractions), or None if it has none."""
    environment = ImagingEnvironment()
    has_environment = False
    for key, attribute in (('Temperature', 'temperature'), ('AirPressure', 'air_pressure'),
                           ('Humidity', 'humidity'), ('CO2Percent', 'co2_percent')):
        value = (model_environment or {}).get(key)
        if value is not None:
            setattr(environment, attribute, value)
            has_environment = True
    if environment.temperature is not None and (model_environment or {}).get('TemperatureUnit'):
        environment.temperature_unit = (model_environment or {})['TemperatureUnit']
    return environment if has_environment else None
