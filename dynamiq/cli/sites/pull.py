"""The code of a version, brought into the folder by `dynamiq site pull`.

A file that changed only in the version is taken from it, and one that changed only in the folder is
kept. A file that changed in both is a conflict, which stops the pull before it writes anything.
"""

import os
import shutil
import tarfile
import zlib
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from dynamiq.cli.sites.link import LINK_FILE
from dynamiq.cli.sites.source import Spelling, file_digest, through_link
from dynamiq.cli.sites.state import Digests, Replaced, add_replaced

_REFUSED_FOLDERS = {".git", LINK_FILE.parts[0]}


class PullError(Exception):
    pass


@dataclass
class Plan:
    write: list[str] = field(default_factory=list)
    delete: list[str] = field(default_factory=list)

    # Files that only the folder changed.
    kept: list[str] = field(default_factory=list)

    # Those of them that are again as they were before an earlier pull changed them.
    undone: list[str] = field(default_factory=list)

    # Files that the folder and the version changed, each in its own way.
    conflicts: list[str] = field(default_factory=list)

    # The files of the folder when the plan was made, and those of the version.
    here: Digests = field(default_factory=dict)
    version: Digests = field(default_factory=dict)

    # Files that the folder has with other capital letters, on a disk that takes both for the same.
    spelled: dict[str, str] = field(default_factory=dict)

    # The files that differ between the version that the folder was made from and this one, as the
    # former has them.
    changed: Replaced = field(default_factory=dict)

    def replaced(self) -> Replaced:
        """What a git checkout could bring back of the files that this pull changes: their content
        in the earlier version, and in the folder."""
        here = {name: [self.here.get(name)] for name in (*self.write, *self.delete)}
        return add_replaced(self.changed, here, now=self.version)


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
    if lost := names - digests(target).keys():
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


def plan(root: Path, base: Digests | None, version: Digests, replaced: Replaced | None = None) -> Plan:
    """Compares the folder `root` with the version it was made from and the one to bring in. Without
    a `base` every file that differs from the version is a conflict. `replaced` is what earlier pulls
    replaced."""
    replaced = replaced or {}
    before = base or {}
    names = sorted(before.keys() | version.keys() | replaced.keys())
    here, spelled = _digests_here(root, names)
    result = Plan(here=here, version=version, spelled=spelled)
    for name in names:
        if base is not None and before.get(name) != version.get(name):
            result.changed[name] = [before.get(name)]
        now = here.get(name)
        if now == version.get(name):
            continue
        if now == before.get(name):
            (result.write if name in version else result.delete).append(name)
        elif version.get(name) != before.get(name):
            result.conflicts.append(name)
        else:
            result.kept.append(name)
            if now in replaced.get(name, ()):
                result.undone.append(name)

    # Writing "app.tsx" over an "App.tsx" that stays would lose the latter.
    lost = [name for name in result.write if name in spelled and spelled[name] not in result.delete]
    result.write = [name for name in result.write if name not in lost]
    result.conflicts = sorted(result.conflicts + lost)
    return result


def take_version(result: Plan) -> list[str]:
    """Settles the conflicts and the undone files of the plan for the version, and returns the files
    of the folder that this replaces."""
    settled = result.conflicts + result.undone
    write = [name for name in settled if name in result.version]
    others = [result.spelled[name] for name in write if name in result.spelled]
    delete = [name for name in settled if name not in result.version]
    result.write += write
    result.delete = list(dict.fromkeys(result.delete + delete + others))
    result.kept = [name for name in result.kept if name not in result.undone]
    result.conflicts, result.undone = [], []
    return sorted(name for name in {*settled, *others} if name in result.here)


def check_folders(result: Plan, root: Path) -> None:
    """Raises PullError when a file is in the way of a folder to make, or the other way round."""
    deleted = set(result.delete)
    for name in result.write:
        for folder in PurePosixPath(name).parents[:-1]:
            path = root / folder
            if path.exists() and not path.is_dir() and folder.as_posix() not in deleted:
                raise PullError(f"{folder} is a folder there, and a file here. Move that away first.")
        if (root / name).is_dir():
            inside = (
                p.relative_to(root).as_posix() for p in (root / name).rglob("*") if p.is_symlink() or not p.is_dir()
            )
            if left := sorted(set(inside) - deleted):
                raise PullError(f"{name} is a file there, and a folder with {left[0]} here. Move that away first.")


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
    made: set[PurePosixPath] = set()
    for name in result.write:
        _make_folders(root, PurePosixPath(name), made)
        _check_unchanged(result, root, name)
        if (root / name).is_dir():
            _remove_empty(root / name)
        os.replace(target / name, root / name)


def _make_folders(root: Path, name: PurePosixPath, made: set[PurePosixPath]) -> None:
    """Makes the folders on the way to the file, and gives one that is there with other capital
    letters the version's name."""
    for folder in reversed(name.parents[:-1]):
        if folder in made:
            continue
        actual = Spelling(root).of(folder.as_posix())
        if actual is None:
            (root / folder).mkdir()
        elif actual != folder.as_posix():
            (root / actual).rename(root / folder)
        made.add(folder)


def _remove_empty(folder: Path) -> None:
    for path in sorted((p for p in folder.rglob("*") if p.is_dir()), reverse=True):
        path.rmdir()
    folder.rmdir()


def _check_unchanged(result: Plan, root: Path, name: str) -> None:
    path = root / name
    if (file_digest(path) if path.is_file() else None) != result.here.get(name):
        raise PullError(f"{name} changed while the pull went on. Run it again.")


def undone(files: Digests, replaced: Replaced) -> list[str]:
    """Those of the files that are again as they were before a pull changed them."""
    return sorted(name for name, before in replaced.items() if files.get(name) in before)


def digests(folder: Path) -> Digests:
    return {p.relative_to(folder).as_posix(): file_digest(p) for p in folder.rglob("*") if p.is_file()}


def _digests_here(root: Path, names: Iterable[str]) -> tuple[Digests, dict[str, str]]:
    """The digests of those files that the folder has under exactly this name, and the names of
    those that it has with other capital letters. The latter's digests are under their own names."""
    here, spelled = {}, {}
    spelling = Spelling(root)
    for name in names:
        if through_link(root, name):
            raise PullError(f"{name} is a symbolic link here, or in a folder that is one. Move that away first.")
        actual = spelling.of(name)
        if actual is None or not (root / name).is_file():
            continue
        if actual != name:
            spelled[name] = actual
        here[actual] = file_digest(root / name)
    return here, spelled
