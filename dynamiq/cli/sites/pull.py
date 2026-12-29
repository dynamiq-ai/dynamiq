"""The code of a version, brought into the folder by `dynamiq site pull`.

A file that changed only in the version is taken from it, and one that changed only in the folder is
kept. A file that changed in both is a conflict, which stops the pull before it writes anything.
"""

import hashlib
import os
import shutil
import tarfile
import zlib
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from dynamiq.cli.sites.link import LINK_FILE
from dynamiq.cli.sites.source import through_link

_REFUSED_FOLDERS = {".git", LINK_FILE.parts[0]}


class PullError(Exception):
    pass


@dataclass
class Plan:
    write: list[str] = field(default_factory=list)
    delete: list[str] = field(default_factory=list)

    # Files that only the folder changed.
    kept: list[str] = field(default_factory=list)

    # Files that the folder and the version changed, each in its own way.
    conflicts: list[str] = field(default_factory=list)


def unpack(archive: Path, target: Path) -> None:
    """Unpacks the code of a version into the folder `target`."""
    try:
        with tarfile.open(archive, mode="r:gz") as tar:
            for member in tar:
                if member.isfile():
                    _extract(tar, member, target)
    except (tarfile.TarError, EOFError, zlib.error) as exc:
        raise PullError(f"its code arrived damaged ({exc}). Try again.") from exc


def _extract(tar: tarfile.TarFile, member: tarfile.TarInfo, target: Path) -> None:
    name = PurePosixPath(member.name)
    # A macOS or Windows disk takes ".GIT" for ".git", whose hooks would run on this computer.
    refused = any(part.lower() in _REFUSED_FOLDERS for part in name.parts)
    if refused or name.is_absolute() or ".." in name.parts or "\\" in member.name:
        raise PullError(f'it holds "{member.name}", which is not written to this computer.')
    path = target / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with tar.extractfile(member) as source, open(path, "wb") as out:
        shutil.copyfileobj(source, out)
    if member.mode & 0o100:
        path.chmod(0o755)


def plan(root: Path, base: Path | None, target: Path) -> Plan:
    """Compares the folder `root` with the code it was made from and the code to bring in, both
    unpacked. Without a `base` every file that differs from the version is a conflict."""
    result = Plan()
    before, new = _digests(base) if base else {}, _digests(target)
    here = _digests_here(root, before.keys() | new.keys())
    for name in sorted(before.keys() | new.keys()):
        if here.get(name) == new.get(name):
            continue
        if new.get(name) == before.get(name):
            result.kept.append(name)
        elif here.get(name) != before.get(name):
            result.conflicts.append(name)
        elif name in new:
            result.write.append(name)
        else:
            result.delete.append(name)
    return result


def take_conflicts(result: Plan, target: Path) -> None:
    """Settles every conflict of the plan for the version."""
    for name in result.conflicts:
        (result.write if (target / name).exists() else result.delete).append(name)
    result.conflicts = []


def apply(result: Plan, root: Path, target: Path) -> None:
    # Files are deleted first: on a disk that ignores case, a file that got another case would
    # otherwise be deleted right after it was written.
    for name in result.delete:
        (root / name).unlink(missing_ok=True)
        for folder in PurePosixPath(name).parents[:-1]:
            if not (root / folder).is_dir() or any((root / folder).iterdir()):
                break
            (root / folder).rmdir()
    for name in result.write:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(target / name, root / name)


def _digests(folder: Path) -> dict[str, str]:
    return {p.relative_to(folder).as_posix(): _digest(p) for p in folder.rglob("*") if p.is_file()}


def _digests_here(root: Path, names: Iterable[str]) -> dict[str, str]:
    """The digests of those files that the folder has under exactly this name: a disk that ignores
    case finds "App.tsx" under "app.tsx" too."""
    listed: dict[Path, set[str]] = {}
    digests = {}
    for name in names:
        path = root / name
        if through_link(root, name) or path.is_dir():
            raise PullError(f"{name} is a file there, and a folder or a symbolic link here. Move that away first.")
        if not path.exists():
            continue
        exact = True
        for part in (path, *path.parents):
            if part == root:
                break
            if part.parent not in listed:
                listed[part.parent] = set(os.listdir(part.parent))
            exact = exact and part.name in listed[part.parent]
        if exact:
            digests[name] = _digest(path)
    return digests


def _digest(path: Path) -> str:
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
