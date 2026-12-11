# The crate is written by fair-metadata-integration (https://github.com/NL-BioImaging/fair-metadata-integration):
# this module gathers what the converter knows about the source and its conversion.

from datetime import datetime
import os.path
import re
import yaml
from fair_metadata_integration import create_zarr_ro_crate
from imaging_metadata_converter import SOURCE_MAP_KEY
from imaging_metadata_converter import DEFAULT_MODEL_FILE

from biomero_converter.util import to_plain_types
from biomero_converter.version import get_version


ACQUISITION_METADATA_FILENAME = 'acquisition-metadata.yaml'
MODEL_SCHEMA_URL = ('https://github.com/NL-BioImaging/imaging-metadata-converter/blob/{release}/src/'
                    'imaging_metadata_converter/models/' + os.path.basename(DEFAULT_MODEL_FILE))
CONVERTER_URL = 'https://github.com/NL-BioImaging/biomero-converter'


def create_ro_crate(source, dest_path, license=None, part_of=None):
    """Write the RO-Crate of the OME-Zarr store *dest_path*, converted from *source*, into the store; return it.
    *license* is the URL of the data's license (default: fair-metadata-integration's, CC BY 4.0). *part_of* is the
    URL of the ISA record (e.g. an assay in FAME / SEEK) the data belongs to, stated as such. A fame.json or seek.json
    next to the source is packaged in the RO-Crate as it is, by fair-metadata-integration, either way."""
    source_name = os.path.basename(os.path.normpath(source.uri))
    # the crate is published as the conversion ends
    conversion_time = datetime.now().astimezone()

    # acquisition metadata on the common imaging metadata model, written to a yaml file in the store
    model_metadata = {key: value for key, value in source.get_model_metadata().items() if key != SOURCE_MAP_KEY}
    metadata_filename = os.path.join(dest_path, ACQUISITION_METADATA_FILENAME)
    # LF on every platform, as ro-crate-py wrote it before
    with open(metadata_filename, 'w', encoding='utf-8', newline='\n') as file:
        # libyaml's dumper where installed: a Leica tile scan's metadata is tens of thousands of values
        yaml.dump(to_plain_types(model_metadata), file, Dumper=getattr(yaml, 'CSafeDumper', yaml.SafeDumper),
                  sort_keys=False, allow_unicode=True)

    # the model's release is tagged with its version
    schema_version = get_model_schema_version()
    schema = {'url': MODEL_SCHEMA_URL.format(release=f'v{schema_version}' if schema_version else 'main'),
              'name': 'Imaging metadata model (LinkML schema)', 'version': schema_version}

    crate = create_zarr_ro_crate(
        dest_path,
        metadata_paths=[metadata_filename],
        metadata_conforms_to=schema,
        description=f'OME-Zarr image converted by biomero-converter from {source_name}',
        license=license,
        part_of=part_of or None,
        source_paths=[source.uri],
        acquisition_metadata=acquisition_metadata(source, model_metadata.get('Instrument', {})),
        derivation={'name': 'Conversion to OME-Zarr', 'end_time': conversion_time,
                    'software': {'name': 'biomero-converter', 'url': CONVERTER_URL, 'version': get_version()}},
    )

    # what only the converter knows: which image of the source this is (a Leica file holds several)
    crate.root_dataset['name'] = source.get_name()
    crate.get('#derivation')['description'] = f'Image {source.get_name()} converted from {source_name}'
    metadata_entity = crate.get(ACQUISITION_METADATA_FILENAME)
    metadata_entity['name'] = 'Acquisition metadata'
    metadata_entity['description'] = ('Image acquisition metadata converted to the imaging metadata model '
                                      '(https://github.com/NL-BioImaging/imaging-metadata-converter)')
    crate.write(dest_path)
    return crate


def acquisition_metadata(source, model_instrument):
    """The source's acquisition, as fair-metadata-integration reads it: the instrument found in the metadata, and the
    acquisition start and end time; one mapping per time."""
    instrument = find_instrument(source, model_instrument)
    try:
        start_time = source.get_acquisition_datetime()
    except NotImplementedError:
        start_time = None
    end_time = source.get_acquisition_end_datetime()
    # given as they are: fair-metadata-integration writes a datetime with its UTC offset
    metadatas = [{'Instrument': instrument, 'AcquisitionDate': start_time}]
    if end_time:
        metadatas.append({'AcquisitionDate': end_time})
    return metadatas


def find_instrument(source, model_instrument):
    """The instrument named in the metadata, by what names it: its Manufacturer, Model and SerialNumber found."""
    instrument = {}

    metadata = source.get_metadata()
    # fallback: search the decoded acquisition metadata first, then the source metadata
    searchable = {'acquisition': source.get_acquisition_metadata(), 'source': metadata}

    if model_instrument.get('Manufacturer'):
        manufacturer = model_instrument['Manufacturer']
    elif 'manufacturer' in metadata and metadata['manufacturer']:
        manufacturer = metadata['manufacturer']
    else:
        manufacturer = search_metadata_fully(searchable, ['manufacturer', 'make'],
                                             contexts=['instrument', 'microscope', 'device', 'system', ''])
    if manufacturer:
        instrument['Manufacturer'] = str(manufacturer)

    if model_instrument.get('Model') or model_instrument.get('Name'):
        model = model_instrument.get('Model') or model_instrument['Name']
    elif 'model' in metadata and metadata['model']:
        model = metadata['model']
    else:
        # a name, product or identifier only names the instrument within its context
        model = search_metadata_fully(searchable, ['model', 'name', 'product', 'productname', 'identifier'],
                                      contexts=['instrument', 'microscope', 'device', 'system'])
        if model is None:
            model = search_metadata_fully(searchable, ['model'], contexts=[''])
    if model:
        instrument['Model'] = str(model)

    if 'serial' in metadata and metadata['serial']:
        serial = metadata['serial']
    else:
        serial = search_metadata_fully(searchable, ['serialnumber', 'serial'],
                                       contexts=['instrument', 'microscope', 'device', 'system', ''])
    if serial:
        instrument['SerialNumber'] = str(serial)
    return instrument


def get_model_schema_version():
    # the version is in the schema's header: read up to it rather than loading the whole (large) schema
    with open(DEFAULT_MODEL_FILE, encoding='utf-8') as file:
        for line in file:
            match = re.match(r'version:\s*(\S+)', line)
            if match:
                return match.group(1).strip('\'"')
    return None


def search_metadata_fully(metadata, labels, contexts=None):
    for context in contexts:
        for label in labels:
            value = search_metadata(metadata, label, context)
            if value is not None:
                return value
    return None


def search_metadata(metadata, label, context='', path=()):
    """The first value whose key contains the label, below or at a key containing the context; without a context,
    whose key is the label (EXIF Make, Model)."""
    for key, value in metadata.items():
        key1 = normalise_key(key)
        if isinstance(value, dict):
            match = search_metadata(value, label, context, path + (key1,))
            if match is not None:
                return match
        elif context:
            if label in key1 and any(context in part for part in path + (key1,)):
                return value
        elif key1 == label:
            return value
    return None


def normalise_key(key):
    return re.sub(r'[^a-z0-9]', '', str(key).lower())
