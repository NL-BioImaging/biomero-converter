# Known issues and TODO

## Known issues

### Writing OME-Zarr to a Windows network share (#10, fixed in v0.1.31)

On some SMB shares, renaming onto an existing file raises `PermissionError [WinError 5]` instead of
`FileExistsError`, which zarr's `LocalStore.set_if_not_exists` does not handle (still so in zarr 3.4.0).
`patch_zarr_windows_network_move()` in `src/biomero_converter/ome_zarr_util.py` replaces zarr's private
`zarr.storage._local._safe_move` - a zarr update could silently stop it applying.
Only simulated locally; not yet confirmed on the reporter's `L:` share.

### Leica

- Tile scans with gaps between their tiles (negative overlap, e.g. `NegOverlapTilescan-2t-3pos`,
  `TestTileScan16bit`) are separate positions, not stitched: one is selected by `position` index (`--position`),
  else each position is converted as a separate image (`_pos<index>`). Its stage position is the image position (OME-Zarr translation). ConvertLeica returns
  a single-image `.lif` for these instead. `FieldX`/`FieldY` can be a running index (all `FieldY` 0) rather than a grid.
- Unsupported dimensions (wavelength, rotation, loop, ...) use only their first index.
- Tile flip/swap (`FlipX`/`FlipY`/`SwapXY`) follows ConvertLeica, but has not been compared against a
  LAS X merged image of the same tile scan.

### DICOM

- A folder or DICOMDIR is searched recursively; each series is an image, selected by its SeriesInstanceUID
  (`image_uuid`, default the first series). A series with slices of several orientations (e.g. a reformat with its
  reference image) keeps only its largest group of one orientation and size, with a warning.
- Compressed pixel data pydicom has no plugin for (no gdcm / pylibjpeg installed) is decoded with imagecodecs
  (JPEG Lossless, JPEG-LS, JPEG 2000); other compressions still fail.
- Multi-frame frames are time points only if `FrameIncrementPointer` names FrameTime(Vector), else slices; the
  frame time is not written as a t scale. Without PixelSpacing (e.g. ultrasound) the pixel size defaults to 1 mm.

### Acquisition metadata

Mapping onto the imaging metadata model is done (and tracked) in imaging-metadata-converter.

- TIFF vendor metadata: `src/biomero_converter/metadata.py` reads a TIFF into a dict (and ImageJ / resolution pixel
  sizes); pixel size, position and rotation the metadata states come from imaging-metadata-converter
  (`spatial_metadata`, `ImageSource.get_spatial_metadata`), shared with napari-meta-tiff. A vendor whose values are
  missing needs a rule there, not code here.
- Zeiss Fibics (800 MB) round-trip not checked after the change (ran out of memory).

### Conversion

- `convert()` retries every exception `max_attempts` times, also deterministic ones.
- OME-Zarr has no RGB flag: 8-bit 3/4-channel images are taken as RGB(A) (`OmeZarrSource.is_rgb`), others as
  separate channels (fixed in v0.2.1: before, any 3/4-channel OME-Zarr failed to convert to OME-TIFF).
- MIRAX / iSyntax (`TiledSource`) read multi-threaded; iSyntax in worker processes (libisyntax reads only on the
  thread that opened the file), so a script converting it needs `if __name__ == '__main__':`. sample4.mrxs to
  OME-Zarr 0.4: 6.4 min (was 40+), 2.6 min cropped to the scanned region (default, `crop_to_scan`); iSyntax ~70 s
  (was ~9 min). iSyntax has no scanned bounds, so is not cropped.
- Memory limits (cgroup v1/v2, Slurm env) decide in-memory vs lazy (per tile) conversion and the number of iSyntax
  worker processes; only tested with simulated cgroup files, not on a real Slurm node.
- NumPy 2.5 deprecates setting an array's shape, which tifffile still does when reading (DeprecationWarning).

### ome-zarr-py >= 0.18 (pinned `<0.18` in pyproject.toml)

ome-zarr-py 0.18 introduced a class-based API (`OMEZarrImage` / `OMEZarrMultiscale`, 0.6 from 0.19), and
`write_image` / `write_multiscale` now go through it. Checked with 0.21.0, our writer then loses metadata for
all OME-Zarr versions (pixel data is fine):
- `coordinate_transformations` (deprecated) is ignored by `write_image`: pixel size written as 1, no units.
- No translation per dataset any more: image / well positions are lost.
- `metadata=` kwarg no longer reaches the omero metadata (it now reads `omero` from `**metadata`): no channels.
- Dataset paths are `s0`, `s1`, ... instead of `0`, `1`, ...
The class API writes 0.6 for single images, but builds the pyramid itself (we pass source pyramid levels to
`write_multiscale`), has no per-level translation, and plate/well and `Reader` have no 0.6. Until then OME-Zarr
0.6 is written as 0.5 and converted (`convert_multiscales_to_v06`), and read back via
`convert_multiscales_from_v06` in `OmeZarrSource`.

### Tests

- `test_convert` checks every output (each Leica image / Incucyte plate) against its source image: pixel size
  (exact float equality), pixel data (level 0; per well and field for screens), wells, and position (single images).
- `EM04573_01small.ome.tif` from the default test list is missing locally.
- tifffile < 2026.9.20 reports squeezed shape/axes for 'shaped' series (our OME-TIFF output) but returns
  unsqueezed data, so reading back our OME-TIFF gave a wrong shape; fixed by tifffile 2026.9.20 (pinned as minimum).

### GUI tests

GUI tests do not run the Tk event loop: `update()` hangs on headless macOS CI runners. They wait for the
conversion thread and call the message handler directly.

## In progress

### OMERO import check of ND2 / ImageXpress output (branch `feature/imagexpress-jdce-source`)

Goal: confirm OMERO accepts the converted plates. Throwaway OMERO in `test/omero/docker-compose.yml` (adapted from
`omero_annotate_ai/tests`; project `bc-omero`, server 6063/6064, web http://localhost:5080, root/omero).
Plan: 1. start stack; 2. convert small ND2 + .jdce plate to OME-TIFF, `omero import`, read back (pixel size, wells,
pixels); 3. OME-Zarr via omero-zarr-pixel-buffer (needs custom omero-server image, see NL-BIOMERO/server);
4. turn into a `-m omero` pytest suite. Not started coding the suite yet.

Findings so far (OMERO 5.6.18, 2026-12-17):
- OME-TIFF (jdce 2x4 fields, ND2 JOBS 3 wells): plain `omero import` of the companion works, 0 errors.
- OME-Zarr: direct `omero import` fails (old Bio-Formats jzarr, no zstd). Works through BIOMERO `register.py` + zarr pixel buffer.
- Writer gap (all sources): OME-XML has no Detector/Light source/Filters/ImagingEnvironment; uncommitted jdce changes add
  Detector, DetectorSettings binning, ImagingEnvironment, serial number (additive, changes default output; gate or keep: undecided).
- Original metadata (Bio-Formats form = XMLAnnotation ns `openmicroscopy.org/OriginalMetadata`) is file-level; our vendor
  key-values are a plain MapAnnotation and do not show as original metadata. ND2 kvp XML has no AnnotationRef so OMERO drops it.
- Full NL-BIOMERO stack (private copy `~/Documents/tmp/nlb`, project `nlb`, web :14080): importer ran the converter image in
  Podman for a `.mxprotocol` order and registered the Zarr plate (8 images, 2 wells). OMERO got only the `biomero.import`
  provenance MapAnnotation: no instrument/objective/planes/environment, no vendor kvp (importer never reads METADATA.ome.xml for plates).
- Merge order: #52 (jdce) first, then rebase #51 (ND2) onto main. #52 also changes the shared writer; both share 3 commits.
- Not done: `-m omero` pytest suite; ND2 side (PR #51: objective model, planes, 488 nm on DAPI check).

### ImageXpress HCS.ai plates (`ImageXpressSource`, branch `feature/imagexpress-jdce-source`)

Goal: convert Molecular Devices ImageXpress HCS.ai (MetaXpress Acquire) acquisitions to OME-Zarr / OME-TIFF plates.
The layout follows fractal-uzh-converters (`imagexpress_hcs`, BSD-3); its code is not a dependency (private module,
and it brings ngio / Fractal and a second Zarr stack).

Done (on the branch):
- `src/biomero_converter/ImageXpressSource.py`: input the acquisition folder or its `.mxprotocol`. Reads one experiment
  folder: `experiment_z_stack` if present, else `experiment` (planes, or the projections of the Z stacks); or the one
  given by `experiment` (CLI `--experiment`), incl. `experiment_montage` (stitched fields). `.jdce`: channels, pixel
  size, Z step, objective, software, date; `image_metadata_*.csv`: one TIFF per well / field / t / c / z, and each
  field's stage position (`PositionX/YUm`, else `FieldOffsetPoint`).
- Shares with the ND2 branch: per-field stage positions (`get_field_position_um`), OME-Zarr plates without
  acquisitions, `BIOMERO_TEST_SLIDES`.
- Tests: Zenodo 19694932 (`hcs-ai_minimal`): 2 wells x 4 fields x 4 t x 2 c x 4 z, stack + MIP, MIP only, and a
  montage acquisition round-trip in all four output formats; `experiment_montage` round-trips by hand.

- All metadata: `.mxprotocol` settings (objective NA / magnification, light path, channel colours,
  exposures), the TIFF tags of each channel's first image, per-plane exposure / time / stage position (OME-XML `Plane`)
  and the environment (temperature, CO2, O2) from the CSV; a `.jdce` file as input.
  Left out: `acquisitionEngineProtocol` (the same settings as instrument commands), the well / site selection map,
  the CSV's intensity statistics and UUIDs, `autofocus/` logs. The CSV rounds exposures down to whole ms: the exact
  ones come from the TIFF tags. The `.jdce` gives the emission wavelength as excitation too: not written as such.
- The OME-XML map annotation is linked to its plate / image (all sources; before, nothing referred to it).
- More example files (in `test_convert.py`, under `imagexpress/` in the test data): all 30 acquisitions of
  `hcs-ai_all-datasets`, the Bio-Formats "Converted" plates (https://downloads.openmicroscopy.org/images/JDCE/, from
  an IN Cell Analyzer: one folder, no `.mxprotocol`, `ImageMetadata_1.csv`, image sizes 0) and the bioio-imagexpress
  test resources (their TIFFs are cropped, but the CSV gives the full size: the TIFF's is used). Montages of different
  sizes are filled up with zeros to the largest. Not tested: the Bio-Formats "Acquisition" plate (13 GB).

Still to do:
- Classic ImageXpress / MetaXpress exports (`.HTD` + `*_A01_s1_w1.TIF`) are a different layout, not covered.
- Merging with the ND2 branch: both add a source to `helper.py` (create_source, get_selections), `README.md` and the
  docs; expect small conflicts there.

## TODO

- Report the SMB `PermissionError` case upstream to zarr-python (`set_if_not_exists`).
- Don't retry deterministic errors in `convert()`.
- Port `OmeZarrWriter` to ome-zarr-py >= 0.18 (pass `scale`, `axes_units`, `scale_factors`, `omero=`; find a
  way to keep positions and source pyramid levels), then use its native 0.6 support and drop our 0.6 conversion
  and the `<0.18` pin. Consider reporting upstream that `write_image` silently ignores `coordinate_transformations`.
