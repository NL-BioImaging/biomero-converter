"""Worker processes in frozen (PyInstaller) applications: allowed only after freeze_support()."""
import sys

import biomero_converter.frozen as frozen
from biomero_converter import freeze_support


def test_not_frozen_allows_worker_processes(monkeypatch):
    monkeypatch.delattr(sys, 'frozen', raising=False)
    monkeypatch.setattr(frozen, '_freeze_support_called', False)
    assert frozen.worker_processes_allowed()


def test_frozen_without_freeze_support_disallows_worker_processes(monkeypatch):
    monkeypatch.setattr(sys, 'frozen', True, raising=False)
    monkeypatch.setattr(frozen, '_freeze_support_called', False)
    assert not frozen.worker_processes_allowed()


def test_frozen_after_freeze_support_allows_worker_processes(monkeypatch):
    monkeypatch.setattr(sys, 'frozen', True, raising=False)
    monkeypatch.setattr(frozen, '_freeze_support_called', False)
    monkeypatch.setattr(frozen.multiprocessing, 'freeze_support', lambda: None)   # not a worker process
    freeze_support()
    assert frozen.worker_processes_allowed()
