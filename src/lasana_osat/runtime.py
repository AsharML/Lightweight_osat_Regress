"""Shared runtime code used by the LASANA trainers."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Optional


_WATCHDOG_HEARTBEAT_PATH: Optional[Path] = None
_WATCHDOG_LAST_TOUCH = 0.0


def _watchdog_touch(force: bool = False) -> None:
    """Refresh the supervisor heartbeat after genuine forward progress."""
    global _WATCHDOG_LAST_TOUCH
    path = _WATCHDOG_HEARTBEAT_PATH
    if path is None:
        return
    now = time.monotonic()
    if not force and now - _WATCHDOG_LAST_TOUCH < 5.0:
        return
    try:
        path.touch(exist_ok=True)
        _WATCHDOG_LAST_TOUCH = now
    except OSError:
        # A heartbeat-file failure must never alter model training.
        pass


def _set_watchdog_heartbeat(heartbeat_path) -> None:
    """Point the heartbeat at this child process's file and reset its timer."""
    global _WATCHDOG_HEARTBEAT_PATH, _WATCHDOG_LAST_TOUCH
    _WATCHDOG_HEARTBEAT_PATH = Path(heartbeat_path)
    _WATCHDOG_LAST_TOUCH = 0.0


def _forward_watchdog_child_output(stream) -> None:
    """Relay child output to notebook and IDE consoles through the parent."""
    if stream is None:
        return
    try:
        while True:
            character = stream.read(1)
            if character == "":
                break
            sys.stdout.write(character)
            sys.stdout.flush()
    finally:
        stream.close()
