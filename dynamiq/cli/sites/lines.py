"""Tells whether a file still has the lines that a pull brought into it.

A checkout of another branch can turn a file into one that nobody here has seen before, such as an
older one or one with other line endings. What it then lacks is what the pull brought.
"""

import hashlib
from collections import Counter
from pathlib import Path

# A sample of a file's new lines is enough to tell, and keeps the state small.
SAMPLE = 64

# Starts the mark of a line that a pull took out. Such lines count only when it brought no new ones.
REMOVED = "-"


def count(path: Path) -> Counter[str]:
    """How often the file has each line, by a short hash. The space around a line doesn't count: a tool
    that formats the code, or git on Windows, changes that everywhere."""
    lines = Counter(line.strip() for line in path.read_bytes().split(b"\n"))
    return Counter({hashlib.blake2b(line, digest_size=6).hexdigest(): n for line, n in lines.items() if line})


def brought(before: Counter[str], after: Counter[str]) -> list[str]:
    """The marks that tell a file with the lines `after` from the one that it replaced. A mark is a line
    and the number of times that the file now has it at least, since code repeats lines."""
    if new := _more(after, before):
        return new[:SAMPLE]
    return [REMOVED + mark for mark in _more(before, after)[:SAMPLE]]


def _more(some: Counter[str], than: Counter[str]) -> list[str]:
    return [f"{line}*{n}" for line in sorted(some - than) for n in range(than[line] + 1, some[line] + 1)]


def still(change: list[str], now: Counter[str]) -> list[str]:
    """The part of the change that a file with the lines `now` has."""
    return [mark for mark in change if _has(now, mark.removeprefix(REMOVED)) != mark.startswith(REMOVED)]


def _has(now: Counter[str], mark: str) -> bool:
    line, _, number = mark.partition("*")
    return now[line] >= int(number)


def is_gone(change: list[str], now: Counter[str]) -> bool:
    """Reports whether most of the change is gone. Somebody who goes on with a file usually keeps more
    of it than that."""
    return 2 * len(still(change, now)) < len(change)
