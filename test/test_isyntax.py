"""ISyntaxSource: every libisyntax call in this process on one thread (else libisyntax crashes), with a fake reader."""
import threading

import numpy as np

import biomero_converter.ISyntaxSource as isyntax_module
from biomero_converter.ISyntaxSource import ISyntaxSource

HEADER = (b'<DataObject ObjectType="DPUfsImport"><Attribute Name="DICOM_ACQUISITION_DATETIME">20240102030405.000000'
          b'</Attribute></DataObject>\x04')


class ThreadBoundISyntax:
    """Like libisyntax: works only on the thread that first opened a file in the process."""
    thread = None

    def __init__(self):
        if ThreadBoundISyntax.thread is None:
            ThreadBoundISyntax.thread = threading.get_ident()
        self.check()
        self.closed = False

    @classmethod
    def open(cls, uri):
        return cls()

    def check(self):
        assert threading.get_ident() == ThreadBoundISyntax.thread, 'libisyntax called on another thread'

    def __getattribute__(self, name):
        if name in ('level_dimensions', 'level_downsamples', 'mpp_x', 'mpp_y', 'offset_x', 'offset_y'):
            self.check()
            return {'level_dimensions': [(64, 32)], 'level_downsamples': [1], 'mpp_x': 0.25, 'mpp_y': 0.25,
                    'offset_x': 0, 'offset_y': 0}[name]
        return object.__getattribute__(self, name)

    def read_region(self, x, y, width, height, level=0):
        self.check()
        return np.full((height, width, 4), 255, dtype=np.uint8)

    def close(self):
        self.check()
        self.closed = True


def test_libisyntax_calls_on_one_thread(tmp_path, monkeypatch):
    monkeypatch.setattr(isyntax_module, 'ISyntax', ThreadBoundISyntax)
    monkeypatch.setattr(ThreadBoundISyntax, 'thread', None)
    path = tmp_path / 'slide.isyntax'
    path.write_bytes(HEADER)

    def open_and_read():
        source = ISyntaxSource(str(path))
        source.init_metadata()
        data = source.read_array(0, 0, 16, 8)
        source.close()
        return data

    # several sources, each opened and read on another thread (e.g. the GUI's metadata view, then a conversion)
    for _ in range(2):
        results = []
        thread = threading.Thread(target=lambda: results.append(open_and_read()))
        thread.start()
        thread.join()
        assert results and results[0].shape == (8, 16, 3)
