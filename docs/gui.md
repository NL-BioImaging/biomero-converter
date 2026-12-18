# Desktop GUI

biomero-converter includes an optional desktop application for converting files without the command line.
It runs on Windows, macOS and Linux.

![biomero-converter desktop GUI](images/gui.png)

## Install and start

```sh
pip install "biomero-converter[gui]"
biomero-converter-gui
```

The `[gui]` extra installs [customtkinter](https://github.com/TomSchimansky/CustomTkinter), and
[tkinterdnd2](https://github.com/Eliav2/tkinterdnd2) for drag and drop (optional: without it the GUI works, but
inputs can only be added with the buttons). The command line,
Docker image and Python API do not need it.

Tk must be available in the Python installation:

- Windows: included with the python.org and conda installers.
- macOS: use Python from python.org or conda (Tk 8.6).
- Linux: install your distribution's Tk package, e.g. `sudo apt install python3-tk`, or use conda.

## Use

1. **Add files** or **Add folder** (folder inputs such as OME-Zarr, DICOM or Nikon JOBS plate folders), or drag files and folders
   from the file explorer onto the input list; several inputs can be queued. (On Windows, drag and drop does not
   work into an application running as administrator.)
2. Next to each input, choose **what to convert**. When an input is added, its contents are read and listed:
    - Leica files: their images, by name (with the start of the image UUID, or `#index` for older files);
    - Incucyte archives: their plates (`Plate <id>`);
    - DICOM files and folders: their series, by the name the converted series gets, with the number of slices;
    - Nikon `.nd2` files and folders that are not a plate: their positions (`Position <index>`). A plate (wells
      from the point or file names) is converted as a whole.

    The default **All ...** converts every image, plate or series separately. Other inputs (e.g. TIFF, OME-Zarr,
    image `.db`) are converted as a whole.

    **Metadata** shows what is read from an input (the part chosen, or the first for **All ...**), without
    converting it: **Spatial** (the pixel size, position and rotation the conversion writes), **Source** (the
    vendor metadata as read) and **Model** (mapped onto the imaging metadata model). **Copy** copies the tab shown.
    Its **Settings** tab sets, for that input, what the output's RO-Crate states: the **License**, the **ISA
    record** it belongs to (the URL of e.g. an assay in FAME / SEEK; a `fame.json` or `seek.json` next to the input
    is packaged in the RO-Crate either way), and an **Acquisition metadata file** used as well as the input's own
    metadata (where both give a value, the file's).
3. Choose the **output folder** (default: `converted`, next to each input): **Browse** to a folder, or type a
   **relative path** (e.g. `converted`, or `.`) to
   write each input's output next to it: `C:\Data\Leica\a.lif` with `converted` is written to
   `C:\Data\Leica\converted`. For folder inputs (DICOM, OME-Zarr) the relative path starts from the folder that
   contains them, so output is never written inside them.
4. Choose the **output format** (default: OME-Zarr 0.5, see `DEFAULT_OUTPUT_FORMAT` in [Convert](convert.md)).
   Outputs that already exist are skipped (listed in the log) unless **Overwrite existing output** is checked.
   An output that would replace the input itself, or be written inside it (e.g. an OME-Zarr folder converted to
   OME-Zarr in its own folder), is always refused.
5. **Convert.** Everything is converted one after the other; the log shows each output path. If a conversion fails,
   the error is logged and the next one continues. **Stop after current** stops after the conversion in progress.
   One progress bar covers all conversions, including the progress within each one; the text next to it shows
   which conversion is running and how far it is (e.g. `Converting 2/5: 40%`).

Closing the window during a conversion stops after the current conversion and then closes.

The lists come from `biomero_converter.helper.get_selections()`, which other tools can also use.

## Use in another application

The interface is also available as widgets, so other customtkinter/tkinter applications can host it:

```python
from biomero_converter.gui import ConverterFrame, ConverterWindow

ConverterWindow(master)             # the interface in its own child window
frame = ConverterFrame(parent)      # or as a widget inside an existing window
frame.add_inputs(['path/to/file.lif'])
frame.set_output_folder('path/to/output')
```

Drag and drop also works there: the frame loads tkdnd into its window itself, so the host application does not
need a drag-and-drop enabled root window, only `tkinterdnd2` installed.

For applications frozen with PyInstaller, biomero-converter provides a PyInstaller hook (registered automatically)
that bundles the data files and libraries it needs at runtime; tkinterdnd2 registers its own hook for its tkdnd
binaries.

A frozen application should call `freeze_support()` first in its entry script, before anything else:

```python
if __name__ == '__main__':
    from biomero_converter import freeze_support
    freeze_support()
    ...  # start the application
```

Whole-slide iSyntax files are read in worker processes, and in a frozen application each worker starts the
application's executable again: this call makes it do the work instead of starting the application. Without it,
biomero-converter reads them in the application's own process instead, which is slower.

## Acknowledgements

The desktop GUI started as the biomero-converter module of the
[UMIC Toolkit](https://github.com/BHPD/UMIC_Toolkit) by Peter Duinkerken, a GUI toolkit for UMIC microscopy
workflows, and was moved into biomero-converter so it can be used on its own. The UMIC Toolkit opens this GUI
as one of its modules.
