import json
import logging
import os.path
import queue
import sys
import threading
import tkinter
from tkinter import filedialog

import customtkinter
from fair_metadata_integration import COMMON_LICENSES, DEFAULT_LICENSE

try:    # optional: dropping files and folders from the file explorer onto the input list
    from tkinterdnd2 import DND_FILES, TkinterDnD
except ImportError:
    TkinterDnD = None

from biomero_converter.converter import convert
from biomero_converter.frozen import freeze_support
from biomero_converter.helper import LEICA_EXTENSIONS, WHOLE_SLIDE_EXTENSIONS, get_selections
from biomero_converter.metadata_view import format_metadata, read_metadata
from biomero_converter.parameters import DEFAULT_OUTPUT_FORMAT, VERSION

OUTPUT_FORMATS = {
    'OME-Zarr v0.4': 'omezarr04',
    'OME-Zarr v0.5': 'omezarr05',
    'OME-Zarr v0.6': 'omezarr06',
    'OME-TIFF': 'ometiff',
}
DEFAULT_FORMAT_LABEL = next(label for label, output_format in OUTPUT_FORMATS.items()
                            if output_format == DEFAULT_OUTPUT_FORMAT)

# file dialog filters: tuples of patterns work on Windows, macOS and Linux
INPUT_FILETYPES = [
    ('Supported files', ('*.lif', '*.lof', '*.lifext', '*.xlif', '*.xlcf', '*.xlef', '*.icarch', '*.isyntax',
                         '*.mrxs', '*.db', '*.dcm', '*.dicom', '*.tif', '*.tiff', '*.ome', '*.xml')),
    ('Leica', ('*.lif', '*.lof', '*.lifext', '*.xlif', '*.xlcf', '*.xlef')),
    ('Incucyte archive', ('*.icarch',)),
    ('Whole slide (iSyntax, MIRAX)', ('*.isyntax', '*.mrxs')),
    ('Image database', ('*.db',)),
    ('DICOM', ('*.dcm', '*.dicom')),
    ('TIFF / OME-TIFF', ('*.tif', '*.tiff')),
    ('All files', '*'),
]

# license dropdown: the license each output's RO-Crate states, by its short name
LICENSES = {license['name']: license['url'] for license in COMMON_LICENSES}
DEFAULT_LICENSE_NAME = DEFAULT_LICENSE['name']

# selection dropdown entries without parts to choose from
WHOLE_FILE = 'Whole file'
READING = 'Reading contents...'

TITLE = f'biomero-converter {VERSION}'
POLL_INTERVAL_MS = 100
MAX_PATH_CHARS = 60       # longer input paths are shortened from the left, keeping the file name visible
# relative: a folder next to each input, so output is kept apart from the inputs and never replaces one
DEFAULT_OUTPUT_FOLDER = 'converted'


def _short_path(path, max_chars=MAX_PATH_CHARS):
    if len(path) <= max_chars:
        return path
    tail = path[-(max_chars - 1):]
    # start at a folder boundary when possible
    separator = min((index for index in (tail.find(os.sep), tail.find('/')) if index >= 0), default=-1)
    return '…' + (tail[separator:] if separator >= 0 else tail)


def resolve_output_folder(output_folder, input_path):
    """The output folder for an input: an absolute folder as is; a relative path from the folder that contains the
    input (also for folder inputs, so output is not written inside e.g. an OME-Zarr or DICOM folder)."""
    output_folder = os.path.expanduser(output_folder)
    if os.path.isabs(output_folder):
        return os.path.normpath(output_folder)
    return os.path.normpath(os.path.join(os.path.dirname(os.path.normpath(input_path)), output_folder))


def _part_kind(input_path, selections):
    # what the parts of an input are called in the "All ..." entry
    if 'plate_id' in selections[0][1]:
        return 'plates'
    if os.path.splitext(input_path)[1].lower() in LEICA_EXTENSIONS:
        return 'images'
    return 'series'


class _QueueLogHandler(logging.Handler):
    """Forwards log records from the conversion thread to the GUI thread."""

    def __init__(self, messages):
        super().__init__(level=logging.INFO)
        self.messages = messages
        self.setFormatter(logging.Formatter('%(asctime)s %(levelname)s: %(message)s', '%H:%M:%S'))

    def filter(self, record):
        # INFO from biomero-converter itself (it logs to the root logger),
        # only warnings and errors from its dependencies (linkml, ome_zarr, ...)
        return (record.levelno >= logging.WARNING
                or record.name == 'root' or record.name.startswith('biomero_converter'))

    def emit(self, record):
        try:
            self.messages.put(('log', self.format(record)))
        except Exception:
            self.handleError(record)


class _InputRow:
    """One input in the input list: its path, a dropdown to choose which part of it to convert, a button to show
    its metadata and a dropdown with the license of its output."""

    def __init__(self, master, row, path, show_metadata):
        self.path = path
        self.selections = []            # (label, source kwargs) per part; empty: the whole file
        self.all_label = None           # dropdown entry that converts every part
        self.label = customtkinter.CTkLabel(master, text=_short_path(path), anchor='w')
        self.label.grid(row=row, column=0, sticky='ew', pady=2, padx=5)
        self.menu = customtkinter.CTkOptionMenu(master, values=[READING], width=300, dynamic_resizing=False)
        self.menu.grid(row=row, column=1, sticky='e', pady=2, padx=5)
        self.menu.configure(state='disabled')
        self.metadata_button = customtkinter.CTkButton(master, text='Metadata', width=80,
                                                       command=lambda: show_metadata(self))
        self.metadata_button.grid(row=row, column=2, sticky='e', pady=2, padx=5)
        # the license the output's RO-Crate states
        self.license_menu = customtkinter.CTkOptionMenu(master, values=list(LICENSES), width=130,
                                                        dynamic_resizing=False)
        self.license_menu.set(DEFAULT_LICENSE_NAME)
        self.license_menu.grid(row=row, column=3, sticky='e', pady=2, padx=5)
        self.ready = False

    def set_selections(self, selections):
        self.selections = selections
        if selections:
            self.all_label = f'All {_part_kind(self.path, selections)} ({len(selections)})'
            self.menu.configure(values=[self.all_label] + [label for label, _ in selections], state='normal')
            self.menu.set(self.all_label)
        else:
            self.menu.configure(values=[WHOLE_FILE])
            self.menu.set(WHOLE_FILE)
        self.ready = True

    def set_state(self, state):
        # only inputs with parts to choose from have an enabled dropdown
        self.menu.configure(state=state if self.selections else 'disabled')
        self.license_menu.configure(state=state)

    @property
    def license(self):
        """The URL of the license chosen."""
        return LICENSES[self.license_menu.get()]

    def get_parts(self):
        """The (label, source kwargs) to convert for the current choice."""
        choice = self.menu.get()
        if not self.ready or not self.selections:
            return [(None, {})]
        if choice == self.all_label:
            return list(self.selections)
        return [(label, kwargs) for label, kwargs in self.selections if label == choice]

    def destroy(self):
        self.label.destroy()
        self.menu.destroy()
        self.metadata_button.destroy()
        self.license_menu.destroy()


class MetadataWindow(customtkinter.CTkToplevel):
    """The metadata of one input (or one part of it), read in the background: the spatial metadata the conversion
    writes, the source (vendor) metadata as read, and the model metadata it maps to, each in a tab."""

    TABS = {'Spatial': 'spatial', 'Source': 'source', 'Model': 'model'}

    def __init__(self, master, path, part_label=None, source_kwargs=None):
        super().__init__(master)
        name = os.path.basename(os.path.normpath(path)) + (f' ({part_label})' if part_label else '')
        self.title(f'Metadata: {name}')
        self.geometry('720x560')
        self.transient(master.winfo_toplevel())
        self.results = queue.Queue()
        self.tabs = customtkinter.CTkTabview(self)
        self.tabs.pack(fill='both', expand=True, padx=10, pady=(5, 0))
        self.boxes = {}
        for tab in self.TABS:
            box = customtkinter.CTkTextbox(self.tabs.add(tab), wrap='none', font=('Courier New', 12))
            box.pack(fill='both', expand=True)
            self.boxes[tab] = box
            self._set_text(tab, 'Reading...')
        customtkinter.CTkButton(self, text='Copy', width=80, command=self.copy).pack(anchor='e', padx=10, pady=10)
        self.thread = threading.Thread(target=self._read, args=(path, source_kwargs or {}), daemon=True)
        self.thread.start()
        self.after(POLL_INTERVAL_MS, self._poll)

    def _read(self, path, source_kwargs):
        # runs in a reading thread: only communicates with the GUI through self.results
        try:
            metadata = read_metadata(path, tuple(self.TABS.values()), **source_kwargs)
            self.results.put({tab: format_metadata(metadata[view]) for tab, view in self.TABS.items()})
        except Exception as error:
            self.results.put({tab: f'Could not read the metadata: {error}' for tab in self.TABS})

    def _poll(self):
        try:
            for tab, text in self.results.get_nowait().items():
                self._set_text(tab, text)
        except queue.Empty:
            if self.winfo_exists():
                self.after(POLL_INTERVAL_MS, self._poll)

    def _set_text(self, tab, text):
        box = self.boxes[tab]
        box.configure(state='normal')
        box.delete('0.0', 'end')
        box.insert('0.0', text)
        box.configure(state='disabled')

    def text(self, tab):
        return self.boxes[tab].get('0.0', 'end').rstrip('\n')

    def copy(self):
        """Copy the metadata of the tab shown."""
        self.clipboard_clear()
        self.clipboard_append(self.text(self.tabs.get()))


class ConverterFrame(customtkinter.CTkFrame):
    """The converter interface: inputs (with which part of each to convert), output folder, format, log and
    progress.

    The contents of each input (Leica images, Incucyte plates, DICOM series) are read in the background when it
    is added, to fill its dropdown. Conversions run in a background thread, one after the other; a failed
    conversion is logged and the others continue.
    """

    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self.rows = {}                      # input path -> _InputRow
        self.messages = queue.Queue()       # conversion thread -> GUI thread
        self.worker = None
        self.stop_requested = threading.Event()
        self.close_when_done = False
        self.scan_results = queue.Queue()   # content reading threads -> GUI thread
        self.scan_threads = []

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        self.grid_rowconfigure(4, weight=1)

        customtkinter.CTkLabel(
            self,
            text='Convert microscopy files to OME-Zarr or OME-TIFF.\n'
                 'Supports Leica, Incucyte, iSyntax, MIRAX, DICOM, image .db, (OME-)TIFF and OME-Zarr.',
            anchor='center').grid(row=0, column=0, sticky='new', pady=5, padx=10)

        # inputs, each with a dropdown to choose what to convert
        input_frame = customtkinter.CTkFrame(self)
        input_frame.grid(row=1, column=0, sticky='nsew', pady=5, padx=10)
        input_frame.grid_columnconfigure(0, weight=1)
        input_frame.grid_rowconfigure(1, weight=1)
        customtkinter.CTkLabel(input_frame, text='Input files / folders', anchor='w').grid(
            row=0, column=0, sticky='w', pady=(5, 0), padx=5)
        customtkinter.CTkLabel(input_frame, text='Convert (image / plate / series)', anchor='e').grid(
            row=0, column=0, sticky='e', pady=(5, 0), padx=5)
        self.input_list = customtkinter.CTkScrollableFrame(input_frame, height=120)
        self.input_list.grid(row=1, column=0, rowspan=4, sticky='nsew', pady=5, padx=5)
        self.empty_hint = customtkinter.CTkLabel(
            self.input_list, text_color='gray', justify='left', anchor='w',
            text='No inputs yet: Add files or Add folder, or drop them here.\n'
                 'Each input gets a Metadata button, to check what is read from it before converting,\n'
                 'and the license its output is shared under (stated in its RO-Crate).')
        self.empty_hint.grid(row=0, column=0, columnspan=4, sticky='w', pady=10, padx=5)
        self.input_list.grid_columnconfigure(0, weight=1)
        self.add_files_button = customtkinter.CTkButton(input_frame, text='Add files', command=self.browse_files)
        self.add_files_button.grid(row=1, column=1, sticky='ew', pady=5, padx=5)
        self.add_folder_button = customtkinter.CTkButton(input_frame, text='Add folder', command=self.browse_folder)
        self.add_folder_button.grid(row=2, column=1, sticky='ew', pady=5, padx=5)
        self.clear_button = customtkinter.CTkButton(input_frame, text='Clear', command=self.clear_inputs)
        self.clear_button.grid(row=3, column=1, sticky='ew', pady=5, padx=5)

        # output folder
        output_frame = customtkinter.CTkFrame(self)
        output_frame.grid(row=2, column=0, sticky='ew', pady=5, padx=10)
        output_frame.grid_columnconfigure(1, weight=1)
        customtkinter.CTkLabel(output_frame, text='Output folder:', anchor='w').grid(
            row=0, column=0, sticky='w', pady=5, padx=5)
        # an absolute folder, or a relative path (e.g. "converted") used next to each input
        self.output_entry = customtkinter.CTkEntry(
            output_frame, placeholder_text='a folder, or a relative path (e.g. converted) next to each input')
        self.output_entry.insert(0, DEFAULT_OUTPUT_FOLDER)
        self.output_entry.grid(row=0, column=1, sticky='ew', pady=5, padx=5)
        self.output_button = customtkinter.CTkButton(output_frame, text='Browse', command=self.browse_output)
        self.output_button.grid(row=0, column=2, sticky='ew', pady=5, padx=5)

        # output format
        options = customtkinter.CTkFrame(self)
        options.grid(row=3, column=0, sticky='ew', pady=5, padx=10)
        customtkinter.CTkLabel(options, text='Output format:', anchor='w').grid(
            row=0, column=0, sticky='w', pady=5, padx=5)
        self.format_menu = customtkinter.CTkOptionMenu(options, values=list(OUTPUT_FORMATS))
        self.format_menu.set(DEFAULT_FORMAT_LABEL)
        self.format_menu.grid(row=0, column=1, sticky='w', pady=5, padx=5)
        # whole-slide images (MIRAX): leave out the unscanned background area around the scanned region
        self.crop_checkbox = customtkinter.CTkCheckBox(options, text='Crop slides to the scanned region')
        self.crop_checkbox.select()
        self.crop_checkbox.grid(row=0, column=2, sticky='w', pady=5, padx=15)
        # off: outputs that already exist are skipped, not replaced
        self.overwrite_checkbox = customtkinter.CTkCheckBox(options, text='Overwrite existing output')
        self.overwrite_checkbox.grid(row=0, column=3, sticky='w', pady=5, padx=15)

        # log
        self.log_box = customtkinter.CTkTextbox(self, wrap='word')
        self.log_box.grid(row=4, column=0, sticky='nsew', pady=5, padx=10)
        self.log_box.configure(state='disabled')

        # status, progress (one bar for all conversions, including progress within each), stop and convert
        run_frame = customtkinter.CTkFrame(self, fg_color='transparent')
        run_frame.grid(row=5, column=0, sticky='ew', pady=(5, 10), padx=10)
        run_frame.grid_columnconfigure(1, weight=1)
        self.status_label = customtkinter.CTkLabel(run_frame, text='', width=150, anchor='w')
        self.status_label.grid(row=0, column=0, sticky='w', pady=5, padx=5)
        self.progress = customtkinter.CTkProgressBar(run_frame)
        self.progress.set(0)
        self.progress.grid(row=0, column=1, sticky='ew', pady=5, padx=5)
        self.stop_button = customtkinter.CTkButton(
            run_frame, text='Stop after current', state='disabled', command=self.request_stop)
        self.stop_button.grid(row=0, column=2, sticky='e', pady=5, padx=5)
        self.convert_button = customtkinter.CTkButton(run_frame, text='Convert', command=self.start_conversion)
        self.convert_button.grid(row=0, column=3, sticky='e', pady=5, padx=5)

        self.drop_enabled = self._enable_drop()
        if self.drop_enabled:
            self.log('Drop files or folders onto the input list to add them.')

    def _enable_drop(self):
        """Accept files and folders dropped onto the input list (with tkinterdnd2 installed).

        tkdnd is loaded into the Tcl interpreter of whatever window this frame is in, so this also works when an
        application (e.g. the UMIC Toolkit) places the frame in its own window, without a DnD-enabled root.
        """
        if TkinterDnD is None:
            return False
        try:
            TkinterDnD._require(self.winfo_toplevel())   # loads tkdnd once per interpreter; repeating is harmless
        except RuntimeError as error:
            logging.warning(f'Drag and drop not available: {error}')
            return False
        # a CTkScrollableFrame is an outer frame with a canvas (and scrollbar) holding the frame the rows go in:
        # register from the outer frame, so drops land anywhere on the list
        self._register_drop(self.input_list._parent_frame)
        return True

    def _register_drop(self, widget):
        # a drop is delivered to the widget under the cursor, so register the widget and all its children
        widgets = [widget]
        while widgets:
            current = widgets.pop()
            current.drop_target_register(DND_FILES)
            current.dnd_bind('<<Drop>>', self._on_drop)
            widgets.extend(current.winfo_children())

    def _on_drop(self, event):
        # dropped paths come as a Tcl list: paths with spaces are wrapped in braces
        if not self.busy:
            self.add_inputs(self.tk.splitlist(event.data))
        return event.action

    @property
    def inputs(self):
        return list(self.rows)

    @property
    def output_folder(self):
        """As entered: an absolute folder, or a relative path used next to each input (see resolve_output_folder)."""
        return self.output_entry.get().strip()

    @property
    def busy(self):
        return self.worker is not None and self.worker.is_alive()

    # inputs and output

    def browse_files(self):
        self.add_inputs(filedialog.askopenfilenames(parent=self, title='Select input files',
                                                    filetypes=INPUT_FILETYPES))

    def browse_folder(self):
        # folder-based inputs, e.g. OME-Zarr (.zarr directories) or DICOM folders
        path = filedialog.askdirectory(parent=self, title='Select input folder (OME-Zarr, DICOM, ...)')
        if path:
            self.add_inputs([path])

    def add_inputs(self, paths):
        """Add inputs; their contents are read in the background to fill their dropdowns."""
        for path in paths:
            path = os.path.normpath(path)
            if path in self.rows:
                continue
            self.empty_hint.grid_remove()
            row = _InputRow(self.input_list, len(self.rows), path, self.show_metadata)
            self.rows[path] = row
            if self.drop_enabled:
                self._register_drop(row.label)
                self._register_drop(row.menu)
                self._register_drop(row.metadata_button)
                self._register_drop(row.license_menu)
            thread = threading.Thread(target=self._read_contents, args=(path,), daemon=True)
            self.scan_threads.append(thread)
            thread.start()
        self.after(POLL_INTERVAL_MS, self._poll_scans)

    def _read_contents(self, path):
        # runs in a reading thread: only communicates with the GUI through self.scan_results
        try:
            self.scan_results.put((path, get_selections(path), None))
        except Exception as error:
            self.scan_results.put((path, [], error))

    def _poll_scans(self):
        try:
            while True:
                path, selections, error = self.scan_results.get_nowait()
                row = self.rows.get(path)
                if row is None:         # removed (Clear) while reading
                    continue
                if error is not None:
                    self.log(f'Could not read the contents of {path} ({error}); it is converted as a whole.')
                row.set_selections(selections)
                row.set_state('disabled' if self.busy else 'normal')
        except queue.Empty:
            pass
        self.scan_threads = [thread for thread in self.scan_threads if thread.is_alive()]
        if (self.scan_threads or not self.scan_results.empty()) and self.winfo_exists():
            self.after(POLL_INTERVAL_MS, self._poll_scans)

    def clear_inputs(self):
        for row in self.rows.values():
            row.destroy()
        self.rows = {}
        self.empty_hint.grid()

    def show_metadata(self, row):
        """Open a window with the metadata of an input: of the part chosen, the first one for "All"."""
        label, source_kwargs = row.get_parts()[0]
        return MetadataWindow(self, row.path, label, self._source_options(row.path, source_kwargs))

    def browse_output(self):
        path = filedialog.askdirectory(parent=self, title='Select output folder')
        if path:
            self.set_output_folder(path)

    def set_output_folder(self, path):
        self.output_entry.delete(0, 'end')
        self.output_entry.insert(0, os.path.normpath(path))

    def log(self, text):
        self.log_box.configure(state='normal')
        self.log_box.insert('end', text + '\n')
        self.log_box.see('end')
        self.log_box.configure(state='disabled')

    # conversion

    def start_conversion(self):
        if self.busy:
            return
        if not self.rows:
            self.log('Please add at least one input file or folder.')
            return
        if not self.output_folder:
            self.log('Please choose an output folder, or enter a relative path to use next to each input.')
            return

        # one conversion per chosen part ("All": each part; no parts: the whole input)
        conversions = [(path, label, {**self._source_options(path, source_kwargs), 'license': row.license},
                        resolve_output_folder(self.output_folder, path))
                       for path, row in self.rows.items()
                       for label, source_kwargs in row.get_parts()]

        self.stop_requested.clear()
        self._set_running(True)
        self.progress.set(0)
        self.status_label.configure(text='Starting...')
        self.worker = threading.Thread(
            target=self._convert_all,
            args=(conversions, OUTPUT_FORMATS[self.format_menu.get()], bool(self.overwrite_checkbox.get())),
            daemon=True)
        self.worker.start()
        self.after(POLL_INTERVAL_MS, self._poll_messages)

    def _source_options(self, path, source_kwargs):
        """The source kwargs of a part, with the options for its format."""
        if os.path.splitext(path)[1].lower() in WHOLE_SLIDE_EXTENSIONS:
            return {**source_kwargs, 'crop_to_scan': bool(self.crop_checkbox.get())}
        return source_kwargs

    def request_stop(self):
        self.stop_requested.set()
        self.stop_button.configure(state='disabled')
        self.log('Stop requested: finishing the current conversion, then stopping.')

    def _convert_all(self, conversions, output_format, overwrite=False):
        # runs in the conversion thread: only communicates with the GUI through self.messages
        messages = self.messages
        handler = _QueueLogHandler(messages)
        root_logger = logging.getLogger()
        old_level = root_logger.level
        root_logger.addHandler(handler)
        root_logger.setLevel(logging.INFO)
        logging.getLogger('ome_zarr').setLevel(logging.WARNING)

        nconversions = len(conversions)
        nconverted = 0
        nskipped = 0        # outputs that already existed
        try:
            for index, (input_path, label, source_kwargs, output_folder) in enumerate(conversions):
                if self.stop_requested.is_set():
                    messages.put(('log', 'Stopped by user.'))
                    break
                part = f' ({label})' if label else ''
                messages.put(('log', f'[{index + 1}/{nconversions}] Converting {input_path}{part}'))

                def report(fraction, index=index):
                    # progress of this conversion (0-1, see convert()): one bar for all conversions
                    messages.put(('progress', ((index + fraction) / nconversions,
                                               f'{index + 1}/{nconversions}: {fraction:.0%}')))

                report(0)
                try:
                    result = convert(input_path, output_folder, output_format=output_format, progress=report,
                                     overwrite=overwrite, **source_kwargs)
                    for output in json.loads(result or '[]'):
                        skipped = isinstance(output, dict) and output.get('skipped')
                        nskipped += bool(skipped)
                        messages.put(('log', f"    -> {output.get('full_path', output)}"
                                             + (' (already exists: skipped)' if skipped else '')))
                    nconverted += 1
                except Exception as error:
                    # the cause is logged by convert() above
                    messages.put(('log', f'    FAILED: {error}'))
                messages.put(('progress', ((index + 1) / nconversions, f'{index + 1}/{nconversions}: done')))
        finally:
            root_logger.removeHandler(handler)
            root_logger.setLevel(old_level)
            if nskipped:
                messages.put(('log', f'{nskipped} existing output(s) skipped; '
                                     f'check "Overwrite existing output" to replace them.'))
            messages.put(('done', f'Finished: {nconverted}/{nconversions} converted successfully.'))

    def _poll_messages(self):
        done = False
        try:
            while True:
                kind, content = self.messages.get_nowait()
                if kind == 'log':
                    self.log(content)
                elif kind == 'progress':
                    fraction, status = content
                    self.progress.set(fraction)
                    self.status_label.configure(text=f'Converting {status}')
                elif kind == 'done':
                    self.log(content)
                    self.status_label.configure(text='Finished')
                    done = True
        except queue.Empty:
            pass
        if done:
            self._set_running(False)
            if self.close_when_done:
                self.winfo_toplevel().destroy()
        elif self.winfo_exists():
            self.after(POLL_INTERVAL_MS, self._poll_messages)

    def _set_running(self, running):
        state = 'disabled' if running else 'normal'
        for widget in (self.convert_button, self.add_files_button, self.add_folder_button, self.clear_button,
                       self.output_entry, self.output_button, self.format_menu, self.crop_checkbox,
                       self.overwrite_checkbox):
            widget.configure(state=state)
        for row in self.rows.values():
            row.set_state(state)
        self.stop_button.configure(state='normal' if running else 'disabled')

    def close(self):
        """Close the window holding this frame; while converting, close after the current conversion."""
        if self.busy:
            self.close_when_done = True
            self.request_stop()
            self.log('The window closes when the current conversion is finished.')
        else:
            self.winfo_toplevel().destroy()


ICON_DIR = os.path.dirname(os.path.abspath(__file__))


def set_window_icon(window):
    """Show the project logo as the window icon (instead of CustomTkinter's default)."""
    if sys.platform == 'win32':
        # also stops CTk/CTkToplevel replacing the icon with its own default shortly after opening
        window.iconbitmap(os.path.join(ICON_DIR, 'logo.ico'))
    else:
        window.icon_image = tkinter.PhotoImage(master=window, file=os.path.join(ICON_DIR, 'logo.png'))
        window.iconphoto(False, window.icon_image)    # keep a reference: Tk shows nothing once it is collected


class ConverterWindow(customtkinter.CTkToplevel):
    """The converter interface in its own window, as a child of an application window."""

    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self.title(TITLE)
        set_window_icon(self)
        self.geometry('960x640')
        self.transient(master)
        self.frame = ConverterFrame(self, fg_color='transparent')
        self.frame.pack(fill='both', expand=True)
        self.protocol('WM_DELETE_WINDOW', self.frame.close)
        self.lift()
        self.focus_force()


def main():
    """Standalone application: ``biomero-converter-gui``."""
    freeze_support()   # worker processes (e.g. iSyntax reads) in a frozen (PyInstaller) app
    customtkinter.set_appearance_mode('system')
    app = customtkinter.CTk()
    app.title(TITLE)
    set_window_icon(app)
    app.geometry('960x640')
    frame = ConverterFrame(app, fg_color='transparent')
    frame.pack(fill='both', expand=True)
    app.protocol('WM_DELETE_WINDOW', frame.close)
    app.mainloop()


if __name__ == '__main__':
    main()
