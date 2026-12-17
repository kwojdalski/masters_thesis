"""Ctrl-C handling for long computations."""

from __future__ import annotations

import contextlib
import signal
import threading
from collections.abc import Iterator

from logger import get_logger

logger = get_logger(__name__)

# Set by a host process (the MCP server) that is shutting down. Its jobs run in
# worker threads, where no Ctrl-C arrives, so the training loop polls this at
# batch boundaries and stops the way a Ctrl-C would (#1984).
_STOP_REQUESTED = threading.Event()


def request_stop() -> None:
    """Ask running training loops to stop at their next batch boundary."""
    _STOP_REQUESTED.set()


def clear_stop() -> None:
    """Withdraw a stop request made with :func:`request_stop`."""
    _STOP_REQUESTED.clear()


def stop_requested() -> bool:
    """Whether :func:`request_stop` has been called and not cleared."""
    return _STOP_REQUESTED.is_set()


class SigintGuard:
    """Lets a caller postpone the ``KeyboardInterrupt`` of a Ctrl-C.

    A ``KeyboardInterrupt`` raised inside library context managers can be
    replaced by an error from their cleanup. tensordict's ``to_module`` turns
    it into ``RuntimeError: Converting a tensordict to boolean value is not
    permitted``, which skips the interrupt checkpoint (#1848). Code run under
    :meth:`deferred` therefore finishes first, and the interrupt is raised
    once it returns.
    """

    def __init__(self) -> None:
        self._defer_depth = 0
        self._pending = False

    @property
    def deferring(self) -> bool:
        """Whether a Ctrl-C would currently be postponed."""
        return self._defer_depth > 0

    def mark_pending(self) -> None:
        """Record a Ctrl-C received while deferring."""
        self._pending = True

    @contextlib.contextmanager
    def deferred(self) -> Iterator[None]:
        """Postpone a Ctrl-C until the body returns, then raise it."""
        self._defer_depth += 1
        try:
            yield
        finally:
            self._defer_depth -= 1
        if self._pending and self._defer_depth == 0:
            self._pending = False
            raise KeyboardInterrupt()


@contextlib.contextmanager
def sigint_as_keyboard_interrupt() -> Iterator[SigintGuard]:
    """Install a clean SIGINT handler and restore the original on exit.

    Python only allows that in the main thread. Jobs started by the MCP server
    run in a worker thread, where Ctrl-C is not delivered anyway.

    Yields
    ------
    SigintGuard
        Guard whose :meth:`SigintGuard.deferred` postpones the interrupt.
    """
    guard = SigintGuard()
    if threading.current_thread() is not threading.main_thread():
        yield guard
        return

    original = signal.getsignal(signal.SIGINT)

    def _handler(sig, frame):
        # Restored first so that a second Ctrl-C always aborts at once.
        signal.signal(signal.SIGINT, original)
        if guard.deferring:
            logger.info("sigint received raising KeyboardInterrupt after this step")
            guard.mark_pending()
            return
        logger.info("sigint received raising KeyboardInterrupt")
        raise KeyboardInterrupt()

    signal.signal(signal.SIGINT, _handler)
    try:
        yield guard
    finally:
        signal.signal(signal.SIGINT, original)
