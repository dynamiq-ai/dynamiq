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
from dynamiq.cli.sites.source import Spelling, through_link
from dynamiq.cli.sites.state import Digests, Replaced, without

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

    # The files of the folder when the plan was made, and those of the version.
    here: Digests = field(default_factory=dict)
    version: Digests = field(default_factory=dict)

    # Files that the folder has with other capital letters, on a disk that takes both for the same.
    spelled: dict[str, str] = field(default_factory=dict)

    def replaced(self, before: Replaced) -> Replaced:
        """Adds what this plan replaces to what earlier pulls did."""
        result = {name: list(digests) for name, digests in before.items()}
        for name in (*self.write, *self.delete):
            if self.here.get(name) not in result.setdefault(name, []):
                result[name].append(self.here.get(name))
        return without(result, self.version)


def unpack(archive: Path, target: Path) -> None:
    """Unpacks the code of a version into the empty folder `target`."""
    names = set()
    try:
        with tarfile.open(archive, mode="r:gz") as tar:
            for member in tar:
                if member.isfile():
                    names.add(_extract(tar, member, target))
    except (tarfile.TarError, EOFError, zlib.error) as exc:
        raise PullError(f"its code arrived damaged ({exc}). Try again.") from exc
    if lost := names - _digests(target).keys():
        raise PullError(
            f"it holds files whose names differ only in capital letters, such as {min(lost)}. "
            "The disk of this computer can't keep them apart."
        )


def _extract(tar: tarfile.TarFile, member: tarfile.TarInfo, target: Path) -> str:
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
    return name.as_posix()


def plan(root: Path, base: Path | None, target: Path, replaced: Replaced | None = None) -> Plan:
    """Compares the folder `root` with the code it was made from and the code to bring in, both
    unpacked. Without a `base` every file that differs from the version is a conflict.

    A file that is again as it was before an earlier pull, by what was `replaced` then, counts as
    one that the folder didn't change.
    """
    replaced = replaced or {}
    before, new = _digests(base) if base else {}, _digests(target)
    names = sorted(before.keys() | new.keys() | replaced.keys())
    here, spelled = _digests_here(root, names)
    result = Plan(here=here, version=new, spelled=spelled)
    for name in names:
        now = here.get(name)
        if now == new.get(name):
            continue
        if now == before.get(name) or now in replaced.get(name, ()):
            (result.write if name in new else result.delete).append(name)
        elif new.get(name) == before.get(name):
            result.kept.append(name)
        else:
            result.conflicts.append(name)

    # Writing "app.tsx" over an "App.tsx" that stays would lose the latter.
    lost = [name for name in result.write if name in spelled and spelled[name] not in result.delete]
    result.write = [name for name in result.write if name not in lost]
    result.conflicts = sorted(result.conflicts + lost)
    _check_folders(result, root)
    return result


def _check_folders(result: Plan, root: Path) -> None:
    for name in (*result.write, *result.conflicts):
        for folder in PurePosixPath(name).parents[:-1]:
            path = root / folder
            if path.exists() and not path.is_dir() and folder.as_posix() not in result.delete:
                raise PullError(f"{folder} is a folder there, and a file here. Move that away first.")


def take_conflicts(result: Plan) -> None:
    """Settles every conflict of the plan for the version."""
    for name in result.conflicts:
        if name not in result.version:
            result.delete.append(name)
            continue
        result.write.append(name)
        other = result.spelled.get(name)
        if other and other not in result.delete:
            result.delete.append(other)
    result.conflicts = []


def apply(result: Plan, root: Path, target: Path) -> None:
    """Changes the folder as planned, and moves the files to write out of `target`. When it stops
    half way, a new plan with the same base does the rest."""
    # Files are deleted first: on a disk that ignores case, a file that got another case would
    # otherwise be deleted right after it was written.
    for name in result.delete:
        _check_unchanged(result, root, name)
        (root / name).unlink(missing_ok=True)
        for folder in PurePosixPath(name).parents[:-1]:
            if not (root / folder).is_dir() or any((root / folder).iterdir()):
                break
            (root / folder).rmdir()
    for name in result.write:
        _check_unchanged(result, root, name)
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        os.replace(target / name, root / name)


def _check_unchanged(result: Plan, root: Path, name: str) -> None:
    if _digest_of(root / name) != result.here.get(name):
        raise PullError(f"{name} changed while the pull went on. Run it again.")


def undone(root: Path, replaced: Replaced) -> list[str]:
    """The files that are again as they were before a pull changed them."""
    here = held(root, replaced)
    return sorted(name for name, before in replaced.items() if here.get(name) in before)


def held(root: Path, names: Iterable[str]) -> Digests:
    """The digests of those files that the folder has under exactly this name."""
    spelling = Spelling(root)
    there = (name for name in names if not through_link(root, name) and spelling.of(name) == name)
    return {name: _digest(root / name) for name in there if (root / name).is_file()}


def _digests(folder: Path) -> Digests:
    return {p.relative_to(folder).as_posix(): _digest(p) for p in folder.rglob("*") if p.is_file()}


def _digests_here(root: Path, names: Iterable[str]) -> tuple[Digests, dict[str, str]]:
    """The digests of those files that the folder has under exactly this name, and the names of
    those that it has with other capital letters. The latter's digests are under their own names."""
    digests, spelled = {}, {}
    spelling = Spelling(root)
    for name in names:
        path = root / name
        if through_link(root, name) or path.is_dir():
            raise PullError(f"{name} is a file there, and a folder or a symbolic link here. Move that away first.")
        actual = spelling.of(name)
        if actual is None:
            continue
        if actual != name:
            spelled[name] = actual
        digests[actual] = _digest(path)
    return digests, spelled


def _digest_of(path: Path) -> str | None:
    return _digest(path) if path.is_file() else None


def _digest(path: Path) -> str:
    """The digest of what a push would upload of the file: its content, and whether it can be run."""
    with open(path, "rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    return f"{digest}+x" if os.access(path, os.X_OK) else digest
