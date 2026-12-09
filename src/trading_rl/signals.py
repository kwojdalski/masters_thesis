"""Ctrl-C handling for long computations."""

from __future__ import annotations

import contextlib
import signal
import threading

from logger import get_logger

logger = get_logger(__name__)


@contextlib.contextmanager
def sigint_as_keyboard_interrupt():
    """Install a clean SIGINT handler and restore the original on exit.

    Python only allows that in the main thread. Jobs started by the MCP server
    run in a worker thread, where Ctrl-C is not delivered anyway.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    original = signal.getsignal(signal.SIGINT)

    def _handler(sig, frame):
        logger.info("sigint received raising KeyboardInterrupt")
        signal.signal(signal.SIGINT, original)
        raise KeyboardInterrupt()

    signal.signal(signal.SIGINT, _handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, original)
