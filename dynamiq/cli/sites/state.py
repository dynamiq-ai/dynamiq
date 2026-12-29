"""Which version of a site this folder's code was made from, and what pulls changed in it.

This is about one copy of the code, so it is kept in `.dynamiq/version.json`, which git ignores.
"""

import json
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path

from dynamiq.cli.sites.link import LINK_FILE

VERSION_FILE = LINK_FILE.with_name("version.json")
PULL_PREFIX = "pull-"

# The digests of a file by its name. A file that isn't there has none.
Digests = dict[str, str]

# What pulls replaced: the digests that a file had before, with None for a file that wasn't there.
Replaced = dict[str, list[str | None]]


@dataclass
class Held:
    """What the folder holds of one site."""

    version_id: str

    # A file that has one of these again lost what a pull brought, for example to a git checkout.
    replaced: Replaced = field(default_factory=dict)


@dataclass
class Pull:
    """A pull that started to change files. It stays until every file is changed."""

    site_id: str
    version_id: str
    version: int
    replaced: Replaced = field(default_factory=dict)


@dataclass
class State:
    sites: dict[str, Held] = field(default_factory=dict)
    pull: Pull | None = None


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
    path = state_folder(root) / VERSION_FILE.name
    written = path.with_suffix(".tmp")
    written.write_text(json.dumps(asdict(state), indent=2) + "\n", encoding="utf-8")
    os.replace(written, path)


def state_folder(root: Path) -> Path:
    """The folder `.dynamiq`, in which git ignores everything about this copy of the code."""
    folder = root / VERSION_FILE.parent
    folder.mkdir(parents=True, exist_ok=True)
    ignore = folder / ".gitignore"
    text = ignore.read_text(encoding="utf-8") if ignore.exists() else ""
    rules = (VERSION_FILE.name, f"{VERSION_FILE.stem}.tmp", f"{PULL_PREFIX}*/")
    missing = [rule for rule in rules if rule not in text.splitlines()]
    if missing:
        start = f"{text}\n" if text and not text.endswith("\n") else text
        ignore.write_text(start + "\n".join(missing) + "\n", encoding="utf-8")
    return folder


def without(replaced: Replaced, now: Mapping[str, str]) -> Replaced:
    """Leaves out the content that each file has now, which is not a loss."""
    left = {name: [digest for digest in before if digest != now.get(name)] for name, before in replaced.items()}
    return {name: before for name, before in left.items() if before}
