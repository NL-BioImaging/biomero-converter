import gc
import json
import os
import tkinter

import numpy as np
import pytest

customtkinter = pytest.importorskip('customtkinter')
tifffile = pytest.importorskip('tifffile')


@pytest.fixture(scope='module')
def tk_root():
    # one Tk application for all tests: initialising Tk repeatedly in one process can fail on Windows
    # (TclError: invalid command name "tcl_findLibrary")
    try:
        root = customtkinter.CTk()
    except tkinter.TclError as error:     # no display (e.g. headless Linux without xvfb)
        pytest.skip(f'no display for the GUI: {error}')
    root.withdraw()
    yield root
    root.destroy()
    _collect_tk_garbage()


def _collect_tk_garbage():
    # Free unreferenced Tk objects (e.g. CTkFont) now, on the main thread. Otherwise a later garbage collection
    # can run their __del__ in a converter (dask) worker thread: its Tcl call waits for the main thread, which
    # waits for the conversion - a deadlock that hangs the next test that converts.
    gc.collect()


@pytest.fixture
def app(tk_root):
    yield tk_root
    for child in tk_root.winfo_children():     # remove this test's frames and windows
        child.destroy()
    _collect_tk_garbage()


# Deterministic, without running the Tk event loop (update() hangs on headless macOS CI):
# wait for the background threads, then let the GUI handle their results as its timers would.

def wait_until_read(frame, timeout=60):
    for thread in frame.scan_threads:
        thread.join(timeout)
    frame._poll_scans()


def wait_until_done(frame, timeout=180):
    frame.worker.join(timeout)
    assert not frame.busy, 'conversion did not finish in time'
    frame._poll_messages()


def log_text(frame):
    return frame.log_box.get('0.0', 'end')


def test_gui_defaults(app):
    from biomero_converter.gui import ConverterFrame
    from biomero_converter.gui.app import OUTPUT_FORMATS
    from biomero_converter.parameters import DEFAULT_OUTPUT_FORMAT
    frame = ConverterFrame(app)
    assert OUTPUT_FORMATS[frame.format_menu.get()] == DEFAULT_OUTPUT_FORMAT
    assert frame.crop_checkbox.get() == 1
    assert frame.convert_button.cget('state') == 'normal'
    frame.start_conversion()        # nothing selected: asks for inputs, does not start
    assert not frame.busy
    assert 'Please add at least one input' in log_text(frame)


def test_gui_default_output_folder(app, tmp_path):
    # by default, output goes to a "converted" folder next to each input
    from biomero_converter.gui import ConverterFrame
    from biomero_converter.gui.app import resolve_output_folder
    frame = ConverterFrame(app)
    assert frame.output_folder == 'converted'
    input_path = str(tmp_path / 'a.lif')
    assert resolve_output_folder(frame.output_folder, input_path) == os.path.normpath(str(tmp_path / 'converted'))


def test_gui_converts_and_continues_after_failure(app, tmp_path):
    from biomero_converter.gui import ConverterFrame
    from biomero_converter.gui.app import WHOLE_FILE
    input_folder = tmp_path / 'input'
    input_folder.mkdir()
    good = input_folder / 'good.tif'
    tifffile.imwrite(good, np.zeros((32, 32), dtype=np.uint8))
    bad = input_folder / 'bad.tif'
    bad.write_text('not a tiff')

    frame = ConverterFrame(app)
    frame.add_inputs([str(bad), str(good)])
    wait_until_read(frame)
    row = frame.rows[os.path.normpath(str(good))]
    assert row.menu.get() == WHOLE_FILE                               # a TIFF has no parts to choose from
    assert row.menu.cget('state') == 'disabled'
    frame.set_output_folder(str(tmp_path / 'output'))
    frame.format_menu.set('OME-Zarr v0.4')
    frame.start_conversion()
    assert frame.busy
    assert frame.convert_button.cget('state') == 'disabled'
    wait_until_done(frame)

    text = log_text(frame)
    assert 'FAILED' in text                                           # the bad input is reported...
    assert 'Finished: 1/2 converted successfully.' in text            # ...and the next one still converts
    output = tmp_path / 'output' / 'good.ome.zarr'
    assert (output / '.zattrs').exists()                              # OME-Zarr 0.4 (Zarr v2)
    assert frame.progress.get() == 1
    assert frame.convert_button.cget('state') == 'normal'


def test_gui_selection_dropdown(app, tmp_path, monkeypatch):
    # an input with parts: the dropdown lists them, and the choice decides what is converted
    from biomero_converter.gui import ConverterFrame
    from biomero_converter.gui import app as gui_app
    parts = [('First [aaaaaaaa]', {'image_uuid': 'aaaaaaaa-1'}), ('Second [#1]', {'image_index': 1})]
    monkeypatch.setattr(gui_app, 'get_selections', lambda path: parts if path.endswith('.lif') else [])
    calls = []

    def fake_convert(input_path, output_folder, output_format=None, progress=None, overwrite=True, **source_kwargs):
        calls.append(source_kwargs)
        return json.dumps([{'name': 'out', 'full_path': os.path.join(output_folder, 'out.ome.zarr')}])

    monkeypatch.setattr(gui_app, 'convert', fake_convert)
    input_path = str(tmp_path / 'experiment.lif')
    frame = ConverterFrame(app)
    frame.add_inputs([input_path])
    wait_until_read(frame)
    row = frame.rows[os.path.normpath(input_path)]
    assert row.menu.cget('values') == ['All images (2)', 'First [aaaaaaaa]', 'Second [#1]']
    assert row.menu.get() == 'All images (2)'
    assert row.menu.cget('state') == 'normal'
    frame.set_output_folder(str(tmp_path / 'output'))

    frame.start_conversion()                    # "All": each part
    wait_until_done(frame)
    cc_by = 'https://creativecommons.org/licenses/by/4.0/'
    assert calls == [{'image_uuid': 'aaaaaaaa-1', 'license': cc_by}, {'image_index': 1, 'license': cc_by}]
    assert 'Converting' in log_text(frame) and '(Second [#1])' in log_text(frame)

    calls.clear()
    row.menu.set('Second [#1]')                 # one part
    frame.start_conversion()
    assert row.menu.cget('state') == 'disabled'  # no changes while converting
    wait_until_done(frame)
    assert calls == [{'image_index': 1, 'license': cc_by}]
    assert row.menu.cget('state') == 'normal'


def test_gui_window_closes_after_current_conversion(app, tmp_path):
    from biomero_converter.gui import ConverterWindow
    images = []
    for name in ('first.tif', 'second.tif'):
        images.append(str(tmp_path / name))
        tifffile.imwrite(images[-1], np.zeros((32, 32), dtype=np.uint8))
    window = ConverterWindow(app)
    frame = window.frame
    frame.add_inputs(images)
    wait_until_read(frame)
    frame.set_output_folder(str(tmp_path / 'output'))
    frame.start_conversion()
    frame.close()                   # while converting: stop after the current conversion, then close
    assert window.winfo_exists()
    wait_until_done(frame)
    assert not window.winfo_exists()
    # the stop can come before the first conversion starts: at most that one ran, never the second
    output_folder = tmp_path / 'output'
    assert len(os.listdir(output_folder)) <= 1 if output_folder.exists() else True


def test_resolve_output_folder(tmp_path):
    from biomero_converter.gui.app import resolve_output_folder
    data = tmp_path / 'data'
    absolute = str(tmp_path / 'converted')
    assert resolve_output_folder(absolute, str(data / 'a.lif')) == os.path.normpath(absolute)
    assert resolve_output_folder('converted', str(data / 'a.lif')) == os.path.normpath(str(data / 'converted'))
    assert resolve_output_folder('.', str(data / 'a.lif')) == os.path.normpath(str(data))
    # a folder input (e.g. DICOM or OME-Zarr): next to it, not inside it
    assert resolve_output_folder('converted', str(data / 'scan.ome.zarr')) == \
        os.path.normpath(str(data / 'converted'))
    assert resolve_output_folder('converted', str(data / 'dicom_folder') + os.sep) == \
        os.path.normpath(str(data / 'converted'))


def test_gui_relative_output_folder(app, tmp_path, monkeypatch):
    # a relative output path is used next to each input
    from biomero_converter.gui import ConverterFrame
    from biomero_converter.gui import app as gui_app
    monkeypatch.setattr(gui_app, 'get_selections', lambda path: [])
    output_folders = []

    def fake_convert(input_path, output_folder, output_format=None, progress=None, overwrite=True, **source_kwargs):
        output_folders.append(output_folder)
        return json.dumps([{'name': 'out', 'full_path': os.path.join(output_folder, 'out.ome.zarr')}])

    monkeypatch.setattr(gui_app, 'convert', fake_convert)
    inputs = [str(tmp_path / 'first' / 'a.tif'), str(tmp_path / 'second' / 'b.tif')]
    frame = ConverterFrame(app)
    frame.add_inputs(inputs)
    wait_until_read(frame)
    frame.set_output_folder('converted')
    frame.start_conversion()
    wait_until_done(frame)
    assert output_folders == [os.path.normpath(str(tmp_path / 'first' / 'converted')),
                              os.path.normpath(str(tmp_path / 'second' / 'converted'))]


def test_gui_progress_bar(app, tmp_path, monkeypatch):
    # one bar for all conversions, including the progress within each conversion
    from biomero_converter.gui import ConverterFrame
    from biomero_converter.gui import app as gui_app
    monkeypatch.setattr(gui_app, 'get_selections', lambda path: [])

    def fake_convert(input_path, output_folder, output_format=None, progress=None, overwrite=True, **source_kwargs):
        progress(0.5)
        progress(1.0)
        return json.dumps([{'name': 'out', 'full_path': os.path.join(output_folder, 'out.ome.zarr')}])

    monkeypatch.setattr(gui_app, 'convert', fake_convert)
    frame = ConverterFrame(app)
    frame.add_inputs([str(tmp_path / 'a.tif'), str(tmp_path / 'b.tif')])
    wait_until_read(frame)
    frame.set_output_folder(str(tmp_path / 'output'))
    frame.start_conversion()
    assert frame.status_label.cget('text') == 'Starting...'
    frame.worker.join(60)
    messages = list(frame.messages.queue)
    bar = [content[0] for kind, content in messages if kind == 'progress']
    assert bar == [0, 0.25, 0.5, 0.5, 0.5, 0.75, 1.0, 1.0]     # (index + fraction) / number of conversions
    assert ('progress', (0.75, '2/2: 50%')) in messages
    frame._poll_messages()
    assert frame.progress.get() == 1
    assert frame.status_label.cget('text') == 'Finished'


def _drop_bound(widget):
    return bool(widget.tk.call('bind', widget._w, '<<Drop>>'))


def test_gui_drop_adds_inputs(app, tmp_path, monkeypatch):
    # dropped paths (a Tcl list: paths with spaces in braces) are added; new rows accept drops too
    pytest.importorskip('tkinterdnd2')
    from types import SimpleNamespace
    from biomero_converter.gui import ConverterFrame
    from biomero_converter.gui import app as gui_app
    monkeypatch.setattr(gui_app, 'get_selections', lambda path: [])
    frame = ConverterFrame(app)
    assert frame.drop_enabled
    assert _drop_bound(frame.input_list)
    first, second = tmp_path / 'with space' / 'a.lif', tmp_path / 'b.tif'
    data = f'{{{first.as_posix()}}} {second.as_posix()}'
    assert frame._on_drop(SimpleNamespace(data=data, action='copy')) == 'copy'
    wait_until_read(frame)
    assert frame.inputs == [os.path.normpath(str(first)), os.path.normpath(str(second))]
    assert _drop_bound(frame.rows[frame.inputs[0]].label)


def test_gui_drop_in_child_window(app):
    # as hosted by another application (e.g. the UMIC Toolkit): a child window of a plain, non-DnD root
    pytest.importorskip('tkinterdnd2')
    from biomero_converter.gui import ConverterWindow
    window = ConverterWindow(app)
    assert window.frame.drop_enabled
    assert _drop_bound(window.frame.input_list)


def test_gui_drop_ignored_while_converting(app, tmp_path, monkeypatch):
    pytest.importorskip('tkinterdnd2')
    from types import SimpleNamespace
    from biomero_converter.gui import ConverterFrame
    frame = ConverterFrame(app)
    monkeypatch.setattr(ConverterFrame, 'busy', property(lambda self: True))
    frame._on_drop(SimpleNamespace(data=(tmp_path / 'a.tif').as_posix(), action='copy'))
    assert frame.inputs == []


def test_gui_without_drag_and_drop(app, monkeypatch):
    # tkinterdnd2 is optional: without it the GUI works, inputs are added with the buttons
    from biomero_converter.gui import ConverterFrame
    from biomero_converter.gui import app as gui_app
    monkeypatch.setattr(gui_app, 'TkinterDnD', None)
    frame = ConverterFrame(app)
    assert not frame.drop_enabled
    assert 'Drop files' not in log_text(frame)


def test_gui_overwrite_option(app, tmp_path, monkeypatch):
    # off by default: existing outputs are skipped (reported in the log); on: passed on to convert
    from biomero_converter.gui import ConverterFrame
    from biomero_converter.gui import app as gui_app
    monkeypatch.setattr(gui_app, 'get_selections', lambda path: [])
    calls = []

    def fake_convert(input_path, output_folder, output_format=None, progress=None, overwrite=True, **source_kwargs):
        calls.append(overwrite)
        return json.dumps([{'name': 'a', 'full_path': os.path.join(output_folder, 'a.ome.zarr'),
                            **({} if overwrite else {'skipped': True})}])

    monkeypatch.setattr(gui_app, 'convert', fake_convert)
    frame = ConverterFrame(app)
    frame.add_inputs([str(tmp_path / 'a.tif')])
    wait_until_read(frame)
    frame.start_conversion()
    wait_until_done(frame)
    assert calls == [False]
    assert 'already exists: skipped' in log_text(frame) and '1 existing output(s) skipped' in log_text(frame)

    frame.overwrite_checkbox.select()
    frame.start_conversion()
    wait_until_done(frame)
    assert calls == [False, True]


def test_gui_row_has_metadata_button(app, tmp_path, monkeypatch):
    from biomero_converter.gui import ConverterFrame
    from biomero_converter.gui import app as gui_app
    monkeypatch.setattr(gui_app, 'get_selections', lambda path: [])
    frame = ConverterFrame(app)
    frame.add_inputs([str(tmp_path / 'a.tif')])
    assert frame.rows[frame.inputs[0]].metadata_button.cget('text') == 'Metadata'


def test_gui_row_settings(app, tmp_path, monkeypatch):
    # each input's Metadata window sets its license (CC BY 4.0 unless chosen), the ISA record it belongs to and a
    # separate metadata file; the conversion is given them, the record and file only when set
    from biomero_converter.gui import ConverterFrame
    from biomero_converter.gui import app as gui_app
    monkeypatch.setattr(gui_app, 'get_selections', lambda path: [])
    calls = []

    def fake_convert(input_path, output_folder, output_format=None, progress=None, overwrite=True, **source_kwargs):
        calls.append((os.path.basename(input_path), source_kwargs))
        return json.dumps([{'name': 'out', 'full_path': os.path.join(output_folder, 'out.ome.zarr')}])

    monkeypatch.setattr(gui_app, 'convert', fake_convert)
    frame = ConverterFrame(app)
    frame.add_inputs([str(tmp_path / 'a.tif'), str(tmp_path / 'b.tif')])
    wait_until_read(frame)
    first, second = (frame.rows[path] for path in frame.inputs)
    assert first.license == 'https://creativecommons.org/licenses/by/4.0/'

    window = frame.show_metadata(second)
    assert window.tabs.get() == 'Settings'
    assert window.license_menu.get() == 'CC BY 4.0' and 'CC0 1.0' in window.license_menu.cget('values')
    second.set_setting('license', 'CC0 1.0')
    record = 'https://seek.famenl.org/assays/46'
    window.record_entry.insert(0, record)
    window.entry_changed(window.record_entry, 'record')
    assert second.metadata_button.cget('text') != first.metadata_button.cget('text') == 'Metadata'

    frame.set_output_folder(str(tmp_path / 'output'))
    frame.start_conversion()
    wait_until_done(frame)
    assert calls == [('a.tif', {'license': 'https://creativecommons.org/licenses/by/4.0/'}),
                     ('b.tif', {'license': 'https://creativecommons.org/publicdomain/zero/1.0/', 'part_of': record})]

    frame.apply_settings_to_all(second)
    assert first.settings == second.settings
    window.destroy()


def test_gui_empty_list_hint(app, tmp_path, monkeypatch):
    # shown while there are no inputs: how to add them, and that each gets a Metadata button
    from biomero_converter.gui import ConverterFrame
    from biomero_converter.gui import app as gui_app
    monkeypatch.setattr(gui_app, 'get_selections', lambda path: [])
    frame = ConverterFrame(app)
    assert frame.empty_hint.winfo_manager() == 'grid' and 'Metadata' in frame.empty_hint.cget('text')
    frame.add_inputs([str(tmp_path / 'a.tif')])
    assert frame.empty_hint.winfo_manager() == ''
    frame.clear_inputs()
    assert frame.empty_hint.winfo_manager() == 'grid'


def test_gui_metadata_window(app, tmp_path):
    # the metadata is read in the background, then shown in its tabs
    from biomero_converter.gui.app import MetadataWindow
    path = str(tmp_path / 'a.tif')
    tifffile.imwrite(path, np.zeros((32, 32), dtype=np.uint8),
                     extratags=[(34682, 's', 0, '[Beam]\r\nElectricRotate=-30\r\n', True)])
    window = MetadataWindow(app, path)
    window.thread.join(60)
    window._poll()
    assert 'rotation: -30.0' in window.text('Spatial')
    assert 'ElectricRotate: -30' in window.text('Source')


def test_gui_metadata_window_unreadable(app, tmp_path):
    from biomero_converter.gui.app import MetadataWindow
    window = MetadataWindow(app, str(tmp_path / 'missing.tif'))
    window.thread.join(60)
    window._poll()
    assert window.text('Model').startswith('Could not read the metadata')


def test_gui_crop_option_for_slides(app, tmp_path, monkeypatch):
    # the crop checkbox goes to whole-slide inputs only
    from biomero_converter.gui import ConverterFrame
    from biomero_converter.gui import app as gui_app
    monkeypatch.setattr(gui_app, 'get_selections', lambda path: [])
    calls = []

    def fake_convert(input_path, output_folder, output_format=None, progress=None, overwrite=True, **source_kwargs):
        calls.append((os.path.basename(input_path), source_kwargs))
        return json.dumps([])

    monkeypatch.setattr(gui_app, 'convert', fake_convert)
    frame = ConverterFrame(app)
    frame.add_inputs([str(tmp_path / 'slide.mrxs'), str(tmp_path / 'image.tif')])
    wait_until_read(frame)
    frame.set_output_folder(str(tmp_path / 'output'))
    frame.start_conversion()
    wait_until_done(frame)
    cc_by = {'license': 'https://creativecommons.org/licenses/by/4.0/'}
    assert calls == [('slide.mrxs', {'crop_to_scan': True, **cc_by}), ('image.tif', cc_by)]

    calls.clear()
    frame.crop_checkbox.deselect()
    frame.start_conversion()
    wait_until_done(frame)
    assert calls[0] == ('slide.mrxs', {'crop_to_scan': False, **cc_by})


def test_gui_window_uses_project_logo(app):
    # the project logo, not CustomTkinter's default icon (which CTk sets itself unless iconbitmap was called)
    from biomero_converter.gui import ConverterWindow
    window = ConverterWindow(app)
    assert window._iconbitmap_method_called or window.icon_image is not None
    window.destroy()


def test_gui_icon_files_ship_with_package():
    from biomero_converter.gui.app import ICON_DIR
    assert os.path.isfile(os.path.join(ICON_DIR, 'logo.ico'))
    assert os.path.isfile(os.path.join(ICON_DIR, 'logo.png'))


def test_gui_metadata_window_reads_metadata_file(app, tmp_path):
    # a metadata file chosen in the Settings tab is read with the input's own metadata
    from biomero_converter.gui.app import MetadataWindow, _InputRow
    path = str(tmp_path / 'a.tif')
    tifffile.imwrite(path, np.zeros((32, 32), dtype=np.uint8))
    metadata_file = tmp_path / 'acquisition.yaml'
    metadata_file.write_text('FEI_HELIOS:\n  Beam:\n    ElectricRotate: -30\n')
    frame = customtkinter.CTkFrame(app)
    row = _InputRow(frame, 0, path, lambda row: None)
    window = MetadataWindow(app, path, row=row)
    window.thread.join(60)
    window.set_metadata_file(str(metadata_file))
    assert row.metadata_file == os.path.normpath(str(metadata_file))
    window.thread.join(60)
    while not window.results.empty():
        window._poll()
    assert 'rotation: -30.0' in window.text('Spatial')
    window.destroy()
