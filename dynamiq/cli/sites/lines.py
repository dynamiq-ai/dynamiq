"""Tells whether a file still has the lines that a pull brought into it.

A checkout of another branch can turn a file into one that nobody here has seen before, such as an
older one or one with other line endings. What it then lacks is what the pull brought.
"""

import hashlib
from pathlib import Path

# A sample of a file's new lines is enough to tell, and keeps the state small.
SAMPLE = 64

# Starts the mark of a line that a pull took out. Such lines count only when it brought no new ones.
REMOVED = "-"


def marks(path: Path) -> set[str]:
    """A short hash of each line, without the space around it: a tool that formats the code, or git on
    Windows, changes that everywhere."""
    lines = {line.strip() for line in path.read_bytes().split(b"\n")}
    return {hashlib.blake2b(line, digest_size=6).hexdigest() for line in lines if line}


def brought(before: set[str], after: set[str]) -> list[str]:
    """What tells a file with the lines `after` from the one that it replaced."""
    if new := after - before:
        return sorted(new)[:SAMPLE]
    return [REMOVED + mark for mark in sorted(before - after)[:SAMPLE]]


def still(change: list[str], now: set[str]) -> list[str]:
    """The part of the change that a file with the lines `now` has."""
    return [m for m in change if (m.removeprefix(REMOVED) in now) != m.startswith(REMOVED)]


def is_gone(change: list[str], now: set[str]) -> bool:
    """Reports whether most of the change is gone. Somebody who goes on with a file usually keeps more
    of it than that."""
    return 2 * len(still(change, now)) < len(change)
