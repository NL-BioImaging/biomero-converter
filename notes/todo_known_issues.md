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

### ND2 multi-well plates (`Nd2Source`, branch `feature/nd2-plate-source`)

Goal: Nikon plate acquisitions import into OMERO as a Plate (today they arrive as loose images).
`fractal-nd2-converters` only reads the well from the file name (one file per well); our own `nd2_converter`
(Leiden-Cell-Observatory/OMERO_scripts, `python/nd2_converter`) reads it from point names but writes one OME-TIFF per
position, with no plate. `Nd2Source` does both, through the writers' existing plate path.

Done (on the branch):
- `src/biomero_converter/Nd2Source.py` (via `nd2`): a `.nd2` file or a folder of them (recursive). Well per position:
  point name (`B02_0000`) -> file name (`WellB02_...`) -> (unnamed point only) the point before it in the same file.
  All positions with a well: a plate, a well's positions its fields (file and point order). Otherwise separate
  positions (`position`, default each as `<name>_pos<index>`, as Leica tile scans with gaps).
- Per-field stage positions: `ImageSource.get_field_position_um(well_id, field_id)` (default: the well's), used by
  `OmeZarrWriter` (translation per field) and the OME-XML (`WellSample` PositionX/Y).
- `OmeZarrSource` reads a plate without acquisitions (it failed on `acquisitions[0]`).
- Tests: the Zenodo JOBS plates (https://zenodo.org/records/15411420: per well, per point, z, t, 6 fields, one
  well's file) in `test_convert.py`, all 4 output formats round-trip; unit tests of the well assignment.
  Test data folder overridable with `BIOMERO_TEST_SLIDES` (on Linux: `~/Documents/tmp/slides`).

- Real whole-plate files (not public; `~/Downloads/nd2` on the Linux laptop): `Seq0000.nd2` (24 wells, in
  `test_convert.py` as `nd2/Seq0000.nd2`) and `Seq0000(1).nd2` (54 wells x 4 fields) round-trip pixel-identical.
  Point names with a condition (`A3[H2Ax_KRT19]`, one stitched mosaic per well) give their well.
- Acquisitions stopped early (the Mosaic files: 1-2 of 36 frames): positions without a recorded frame are left out,
  partly recorded ones warned about (nd2 reads missing frames as zeros). Where nd2's `ome_metadata()` fails on
  them, the objective comes from the native metadata and the date from the text info (day first).
- Bio-Formats example files (https://zenodo.org/communities/bio-formats; `nd2/bioformats/` in the test data, in
  `test_convert.py`), those under 200 MB: CZ / ZC (24363428), Captured (23529989), 169_Cropped (15493140),
  NDacquisition / nested_loop / nd2jobs (21162526), 2DSIM_Reconstructed (14893791, name shortened). They showed:
  - points named as cells (`N1A`, `N1B`, ...) were taken for wells: a letter right after the number is no well now;
  - a single channel with wavelengths failed to convert, also from OME-TIFF (`list_ome_channels`).
  Skipped as too large (0.3-6.5 GB): 18390774 (SIM time lapses), 16921650 (B08, z + time + 2 positions), 16628927,
  15493140 (the others), 15579371.

Still to do:
- `test2.nd2` (7.8 GB, 6 wells, complete) not converted yet: slow, run on request.
- The condition in a point name (`[H2Ax_KRT19]`) is dropped; could become a well annotation.
- Import a converted plate into OMERO (OME-Zarr HCS through the BIOMERO importer first) and check it shows as a
  Plate with its wells and fields.
- Two-letter rows (1536-well plates, `AA01`) are not recognised as wells: the writers assume single-letter rows.

## TODO

- Report the SMB `PermissionError` case upstream to zarr-python (`set_if_not_exists`).
- Don't retry deterministic errors in `convert()`.
- Port `OmeZarrWriter` to ome-zarr-py >= 0.18 (pass `scale`, `axes_units`, `scale_factors`, `omero=`; find a
  way to keep positions and source pyramid levels), then use its native 0.6 support and drop our 0.6 conversion
  and the `<0.18` pin. Consider reporting upstream that `write_image` silently ignores `coordinate_transformations`.
