"""What this folder holds of a site's code: which version, the files of that version, and what pulls
changed.

This is about one copy of the code, so it is kept in `.dynamiq/local`, which git ignores.
"""

import contextlib
import json
import os
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path

from dynamiq.cli.sites.link import LINK_FILE
from dynamiq.cli.sites.source import same_file

LOCAL_FOLDER = LINK_FILE.with_name("local")
VERSION_FILE = LOCAL_FOLDER / "version.json"

# The digests of files by name. A file that isn't there has none.
Digests = dict[str, str]

# The digests that files had before pulls changed them, with None for a file that wasn't there.
Replaced = dict[str, list[str | None]]

# Marks of the lines that pulls brought into files, a list for each pull. See dynamiq.cli.sites.lines.
Brought = dict[str, list[list[str]]]


@dataclass
class Held:
    """The version of one site that the folder's code was made from."""

    version_id: str
    version: int
    files: Digests = field(default_factory=dict)

    # A file that has one of these again lost what a pull brought, for example to a git checkout.
    replaced: Replaced = field(default_factory=dict)

    # So did a file that has most of these lines no more, whatever else it holds now.
    brought: Brought = field(default_factory=dict)


@dataclass
class Pull:
    """A pull that started to change files. It stays until every file is changed."""

    site_id: str
    version_id: str
    version: int
    replaced: Replaced = field(default_factory=dict)
    brought: Brought = field(default_factory=dict)


@dataclass
class State:
    sites: dict[str, Held] = field(default_factory=dict)
    pull: Pull | None = None


class Busy(Exception):
    pass


def read_state(root: Path) -> State:
    """What the folder holds. A file that can't be read counts as none, so a push asks first."""
    try:
        data = json.loads((root / VERSION_FILE).read_text(encoding="utf-8"))
        return State(
            sites={site_id: Held(**held) for site_id, held in data["sites"].items()},
            pull=Pull(**data["pull"]) if data["pull"] else None,
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return State()


def write_state(root: Path, state: State) -> None:
    path = local_folder(root) / VERSION_FILE.name
    written = path.with_suffix(".tmp")
    written.write_text(json.dumps(asdict(state), indent=2) + "\n", encoding="utf-8")
    os.replace(written, path)


def local_folder(root: Path) -> Path:
    folder = root / LOCAL_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    (folder / ".gitignore").write_text("*\n", encoding="utf-8")
    return folder


@contextlib.contextmanager
def locked(root: Path) -> Iterator[None]:
    """Keeps other commands from changing the folder's code or its state meanwhile. Raises Busy when
    another one does already."""
    with open(local_folder(root) / "lock", "a+", encoding="utf-8") as file:
        _lock(file.fileno())
        yield


def _lock(descriptor: int) -> None:
    """Locks the file until it is closed, or the process ends."""
    if os.name == "nt":
        import msvcrt

        try:
            msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise Busy from exc
        return

    import fcntl

    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise Busy from exc
    except OSError:
        # Some network disks have no locks. Two commands at once are rare enough to go on.
        return


def add_replaced(*several: Replaced, now: Mapping[str, str]) -> Replaced:
    """Joins them, without the content that each file has now, which is not a loss."""
    result: Replaced = {}
    for replaced in several:
        for name, before in replaced.items():
            known = result.setdefault(name, [])
            for digest in before:
                if digest not in known and not same_file(digest, now.get(name)):
                    known.append(digest)
    return {name: before for name, before in result.items() if before}
