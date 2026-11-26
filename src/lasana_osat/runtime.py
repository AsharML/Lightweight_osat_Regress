"""Shared runtime code used by the LASANA trainers."""

from __future__ import annotations

import sys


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
