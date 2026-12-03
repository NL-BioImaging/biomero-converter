"""Worker processes in frozen (PyInstaller) applications.

A worker process of a frozen application starts the application's executable again. Unless the application's
entry script first calls ``multiprocessing.freeze_support()``, the worker runs the whole application (e.g. opens
another window) instead of the work. Only the entry script can do this, so biomero-converter uses worker processes
in a frozen application only after it called ``freeze_support()`` below; otherwise it reads on a single thread.
"""
import multiprocessing
import sys

_freeze_support_called = False


def freeze_support():
    """
    Call this first in the entry script of an application that may be frozen (PyInstaller), before it does
    anything else::

        if __name__ == '__main__':
            from biomero_converter import freeze_support
            freeze_support()
            ...

    In a worker process it runs the work and exits; else it enables worker processes (e.g. for iSyntax reads).
    Harmless when not frozen.
    """
    global _freeze_support_called
    multiprocessing.freeze_support()
    _freeze_support_called = True


def worker_processes_allowed():
    """
    Whether worker processes can be started: always when not frozen, else only after freeze_support().
    """
    return not getattr(sys, 'frozen', False) or _freeze_support_called
