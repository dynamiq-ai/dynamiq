"""The code of a version, brought into the folder by `dynamiq site pull`.

A file that changed only in the version is taken from it, and one that changed only in the folder is
kept. A file that changed in both is a conflict, which stops the pull before it writes anything.
"""

import os
import shutil
import stat
import tarfile
import zlib
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path, PurePosixPath

from dynamiq.cli.sites import lines
from dynamiq.cli.sites.link import LINK_FILE
from dynamiq.cli.sites.source import (
    EXECUTABLE,
    SourceError,
    Spelling,
    file_digest,
    folded,
    list_files,
    same_file,
    through_link,
)
from dynamiq.cli.sites.state import Brought, Digests, Held, Replaced, add_replaced

_REFUSED_FOLDERS = {".git", LINK_FILE.parts[0]}


class PullError(Exception):
    pass


@dataclass
class Plan:
    write: list[str] = field(default_factory=list)
    delete: list[str] = field(default_factory=list)

    # Files that only the folder changed.
    kept: list[str] = field(default_factory=list)

    # Those of them that lost what an earlier pull brought.
    undone: list[str] = field(default_factory=list)

    # Files that the folder and the version changed, each in its own way.
    conflicts: list[str] = field(default_factory=list)

    # The files of the folder when the plan was made, and those of the version.
    here: Digests = field(default_factory=dict)
    version: Digests = field(default_factory=dict)

    # Files that the folder has with other capital letters, on a disk that takes both for the same.
    spelled: dict[str, str] = field(default_factory=dict)

    # Folders of the version that the folder has with other capital letters, which it chose itself.
    renamed: dict[str, str] = field(default_factory=dict)

    # The files that differ between the version that the folder was made from and this one, as the
    # former has them.
    changed: Replaced = field(default_factory=dict)

    def replaced(self) -> Replaced:
        """What a git checkout could bring back of the files that this pull changes: their content
        in the earlier version, and in the folder."""
        here = {name: [self.here.get(name)] for name in (*self.write, *self.delete)}
        return add_replaced(self.changed, here, now=self.version)


def unpack(archive: Path, target: Path) -> Digests:
    """Unpacks the code of a version into the empty folder `target`, and returns its files."""
    modes = {}
    try:
        with tarfile.open(archive, mode="r:gz") as tar:
            for member in tar:
                if member.isfile():
                    modes[_extract(tar, member, target)] = EXECUTABLE if member.mode & 0o100 else ""
    except (tarfile.TarError, EOFError, zlib.error) as exc:
        raise PullError(f"its code arrived damaged ({exc}). Try again.") from exc
    files = digests(target, modes)
    if lost := modes.keys() - files.keys():
        raise PullError(
            f"it holds files whose names differ only in capital letters, such as {min(lost)}. "
            "The disk of this computer can't keep them apart."
        )
    return files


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


def plan(root: Path, held: Held | None, version: Digests) -> Plan:
    """Compares the folder `root` with the version it was made from and the one to bring in. Without
    the former, every file that differs from the version is a conflict."""
    before = held.files if held else {}
    replaced = held.replaced if held else {}
    names = sorted(before.keys() | version.keys() | replaced.keys())
    here, spelled = _digests_here(root, names, before)
    result = Plan(here=here, version=version, spelled=spelled)
    pulled = _Pulled(root, here, held) if held else None
    for name in names:
        # Without a version to compare with, all of this one counts as new.
        if before.get(name) != version.get(name):
            result.changed[name] = [before.get(name)]
        now = here.get(name)
        same_there = same_file(version.get(name), before.get(name))
        if same_file(now, version.get(name)) and name not in spelled:
            continue
        if same_there and pulled and pulled.is_undone(name, spelled.get(name, name)):
            result.kept.append(name)
            result.undone.append(name)
        elif same_file(now, version.get(name)):
            continue
        elif same_file(now, before.get(name)):
            (result.write if name in version else result.delete).append(name)
        else:
            (result.kept if same_there else result.conflicts).append(name)

    # Writing "app.tsx" over an "App.tsx" that stays would lose the latter.
    lost = [name for name in result.write if name in spelled and spelled[name] not in result.delete]
    # Writing into "web" where the folder calls it "Web" would undo that name, unless the folder has it
    # from the earlier version.
    spelling = Spelling(root)
    theirs = {folder for name in before for folder in _folders(name)}
    for name in result.write:
        named = {f: spelling.of(f) for f in _folders(name) if (root / f).is_dir()}
        own = {f: actual for f, actual in named.items() if actual not in (None, f, *theirs)}
        result.renamed |= own
        if own and name not in lost:
            lost.append(name)
    result.write = [name for name in result.write if name not in lost]
    result.conflicts = sorted(result.conflicts + lost)
    return result


def _folders(name: str) -> list[str]:
    """The folders on the way to the file, the innermost first."""
    return [folder.as_posix() for folder in PurePosixPath(name).parents[:-1]]


def take_version(result: Plan) -> list[str]:
    """Settles the conflicts and the undone files of the plan for the version, and returns the files
    of the folder that this replaces."""
    spelled, settled = result.spelled, {*result.conflicts, *result.undone}
    replaced = {spelled.get(name, name) for name in settled}
    # The version's file also comes when only the disk takes the two names for one.
    settled |= {name for name in result.version if spelled.get(name, name) in replaced}
    write = settled & result.version.keys()
    result.write += sorted(write)
    result.delete = list(dict.fromkeys(result.delete + sorted(replaced - write)))
    result.kept = [name for name in result.kept if name not in settled]
    result.conflicts, result.undone = [], []
    return sorted(name for name in settled | replaced if name in result.here)


def check_folders(result: Plan, root: Path) -> None:
    """Raises PullError when a file is in the way of a folder to make, or the other way round."""
    deleted = set(result.delete)
    spelling = Spelling(root)
    for name in result.write:
        for folder in _folders(name):
            path = root / folder
            if path.exists() and not path.is_dir() and spelling.of(folder) not in deleted:
                raise PullError(f"{folder} is a folder there, and a file here. Move that away first.")
        if (root / name).is_dir():
            files = (p for p in (root / name).rglob("*") if p.is_symlink() or not p.is_dir())
            inside = {spelling.of(p.relative_to(root).as_posix()) for p in files}
            if left := sorted(inside - deleted):
                raise PullError(f"{name} is a file there, and a folder with {left[0]} here. Move that away first.")


def apply(result: Plan, root: Path, target: Path) -> None:
    """Changes the folder as planned, and moves the files to write out of `target`. When it stops
    half way, a new plan with the same base does the rest."""
    # Files are deleted first: on a disk that ignores case, a file that got another case would
    # otherwise be deleted right after it was written.
    for name in result.delete:
        _check_unchanged(result, root, name)
        (root / name).unlink(missing_ok=True)
        for folder in _folders(name):
            if not (root / folder).is_dir() or any((root / folder).iterdir()):
                break
            (root / folder).rmdir()
    made: set[str] = set()
    for name in result.write:
        _make_folders(root, name, made)
        _check_unchanged(result, root, name)
        if (root / name).is_dir():
            _remove_empty(root / name)
        os.replace(target / name, root / name)


def _make_folders(root: Path, name: str, made: set[str]) -> None:
    """Makes the folders on the way to the file, and gives one that is there with other capital
    letters the version's name."""
    for folder in reversed(_folders(name)):
        if folder in made:
            continue
        actual = Spelling(root).of(folder)
        if actual is None:
            (root / folder).mkdir()
        elif actual != folder:
            (root / actual).rename(root / folder)
        made.add(folder)


def _remove_empty(folder: Path) -> None:
    for path in sorted((p for p in folder.rglob("*") if p.is_dir()), reverse=True):
        path.rmdir()
    folder.rmdir()


def _check_unchanged(result: Plan, root: Path, name: str) -> None:
    path = root / name
    now = result.here.get(name)
    found = _identity(path)
    # An editor may put a new file in place of this one while it is read.
    if (file_digest(path, now) if found else None) != now or _identity(path) != found:
        raise PullError(f"{name} changed while the pull went on. Run it again.")


def _identity(path: Path) -> tuple[int, ...] | None:
    """What tells the file at this path from any other that takes its place, and from itself once
    somebody writes to it."""
    try:
        found = path.stat()
    except OSError:
        return None
    if not stat.S_ISREG(found.st_mode):
        return None
    return found.st_dev, found.st_ino, found.st_size, found.st_mtime_ns, found.st_ctime_ns


def undone(files: Digests, held: Held, root: Path) -> list[str]:
    """Those of the files to push that lost what a pull brought, and those that a pull deleted and that
    are here again."""
    spelling = Spelling(root)
    pulled = _Pulled(root, files, held, code=files)
    return sorted(n for n in held.replaced if pulled.is_undone(n, spelling.of(n) or n))


class _Pulled:
    """Finds out whether the folder still has what pulls brought into it. `files` are those of the
    folder, and `held` is the version that it holds. What moved is looked for in the files that `code`
    names, or in all that the folder has now."""

    def __init__(self, root: Path, files: Digests, held: Held, code: Iterable[str] | None = None) -> None:
        self._root = root
        self._files = files
        self._held = held
        self._code = code

    def is_undone(self, name: str, actual: str) -> bool:
        """Reports whether what pulls did to the file is gone. A git checkout may also give back the
        capital letters of then, so `actual` is how the disk spells it."""
        if name not in self._held.replaced:
            return False
        version = self._held.files.get(name)
        if name not in self._files and actual not in self._files:
            missing = version is not None and not (self._root / name).is_file()
            return missing and not self._was_moved(name, version)
        found = name if name in self._files else actual
        now = self._files[found]
        if found == name and version is None:  # A pull deleted it.
            return True
        same = {n for n, digest in self._held.files.items() if same_file(digest, now)}
        if folded(found) in map(folded, same):  # At most its capital letters differ from the version.
            return False
        before = self._held.replaced[name]
        return any(same_file(now, earlier) for earlier in before) or self._lost_lines(name, self._root / found)

    def _lost_lines(self, name: str, path: Path) -> bool:
        changes = self._held.brought.get(name, ())
        here = lines.count(path) if changes else Counter()
        # The second look is slower, and only needed for code that moved to a new file.
        return any(lines.is_gone(c, here) and lines.is_gone(c, here | self._new_lines) for c in changes)

    def _was_moved(self, name: str, version: str) -> bool:
        if any(same_file(file_digest(path, version), version) for path in self._new_files):
            return True
        # Lines that a pull took out are missing in every other file too.
        changes = [c for c in self._held.brought.get(name, ()) if not c[0].startswith(lines.REMOVED)]
        return bool(changes) and not any(lines.is_gone(c, self._new_lines) for c in changes)

    @cached_property
    def _new_files(self) -> list[Path]:
        """Files of the folder that the version doesn't have."""
        try:
            names = list_files(self._root) if self._code is None else self._code
        except SourceError:
            return []
        paths = (self._root / name for name in names if name not in self._held.files)
        return [path for path in paths if path.is_file() and not path.is_symlink()]

    @cached_property
    def _new_lines(self) -> Counter[str]:
        found: Counter[str] = Counter()
        for path in self._new_files:
            found |= lines.count(path)
        return found


def brought(result: Plan, held: Held | None, root: Path, target: Path, base: Path | None) -> Brought:
    """The lines that the pull brings, together with those of earlier ones that the version still has.
    `base` has the files of the version that the folder was made from, unless `root` still has them."""
    kept = {name: changes for name, changes in (held.brought if held else {}).items() if name in result.version}
    for name in result.changed.keys() & result.version.keys():
        # The folder's own file stands in for one of an unknown version, unless it is the same already.
        own = not held and name in result.here and not same_file(result.here[name], result.version[name])
        was_there = own or result.changed[name] != [None]
        after = lines.count(target / name)
        change = lines.brought(lines.count((base or root) / name) if was_there else Counter(), after)
        changes = [*(lines.still(c, after) for c in kept.get(name, ())), change]
        kept[name] = [c for c in changes if c]
    return kept


def needs_base(result: Plan) -> bool:
    """Reports whether the folder has other files than the version it was made from where the pull
    changes them, so that only that version can tell what is new."""
    return any(
        name in result.version and before is not None and not same_file(result.here.get(name), before)
        for name, (before,) in result.changed.items()
    )


def after_push(held: Held, files: Digests, dropped: Iterable[str], root: Path) -> tuple[Replaced, Brought]:
    """What stays of the pulls' changes to look for once the files are pushed. `dropped` are those that
    somebody chose to push without them."""
    dropped = set(dropped)
    replaced = add_replaced({n: b for n, b in held.replaced.items() if n not in dropped}, now=files)
    brought: Brought = {}
    new = [name for name in files if name not in held.files]
    for name in sorted(held.replaced.keys() - dropped):
        version = held.files.get(name)
        if name in files and same_file(files[name], version):
            brought[name] = held.brought.get(name, [])
            continue
        here = lines.count(root / name) if name in files else Counter()
        for change in held.brought.get(name, []):
            # Lines that somebody went on to change here are not looked for in the next push.
            brought.setdefault(name, []).append(lines.still(change, here))
            if not lines.is_gone(change, here):
                continue
            for other in new:  # The code may have moved there.
                there = lines.count(root / other)
                if not lines.is_gone(change, there):
                    brought.setdefault(other, []).append(lines.still(change, there))
                    replaced.setdefault(other, [None])
        if version and name not in files:
            replaced |= {other: [None] for other in new if same_file(files[other], version)}
    return replaced, {name: kept for name, changes in brought.items() if (kept := [c for c in changes if c])}


def changed_since(files: Digests, root: Path) -> list[str]:
    """Those of the packed files that the folder no longer has like this."""
    return sorted(n for n, d in files.items() if not (root / n).is_file() or file_digest(root / n, d) != d)


def left_out(files: Digests, held: Digests, root: Path) -> list[str]:
    """Files of the version `held` that are there but not among those to push, such as ones that git
    ignores here. One that is pushed with other capital letters was renamed."""
    spelling = Spelling(root)
    return sorted(n for n in held.keys() - files.keys() if (root / n).is_file() and spelling.of(n) not in files)


def digests(folder: Path, held: Mapping[str, str] | None = None) -> Digests:
    names = (p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
    return {name: file_digest(folder / name, (held or {}).get(name)) for name in names}


def _digests_here(root: Path, names: Iterable[str], held: Mapping[str, str]) -> tuple[Digests, dict[str, str]]:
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
        here[actual] = file_digest(root / name, held.get(actual))
    return here, spelled
