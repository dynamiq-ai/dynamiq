"""The code of a site, packed for `dynamiq site push`.

What goes in is what git would commit, so `.gitignore` decides. Whatever it says, the archive never
holds what the server refuses: `.git` and `node_modules` folders and `.env` files other than
examples. The server also looks for keys in the code and names the file and line of each, so this
module doesn't repeat that.
"""

import gzip
import hashlib
import os
import shutil
import subprocess  # nosec B404
import tarfile
import tempfile
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import BinaryIO

from dynamiq.cli.sites.link import LINK_FILE

# The server's limits on an upload, so a push that would be refused stops before it starts. The
# server's 100 MiB counts the whole request, so the archive leaves room for the multipart framing.
MAX_ARCHIVE_BYTES = (100 << 20) - (64 << 10)
MAX_UNPACKED_BYTES = 1 << 30
MAX_FILES = 20_000

_SKIPPED_FOLDERS = {".git", "node_modules", LINK_FILE.parts[0]}
_ENV_EXAMPLES = {"example", "sample", "template"}


@dataclass
class Source:
    path: Path
    size: int

    # The digest of each file by name, as `file_digest` gives it.
    files: dict[str, str]

    # Symbolic links, and paths under one, are left out, as the server ignores them.
    links: list[str] = field(default_factory=list)

    # Git submodules are left out: their code is not part of this repository's files.
    submodules: list[str] = field(default_factory=list)


class SourceError(Exception):
    pass


def is_skipped(name: str) -> bool:
    """Reports whether the path, relative to the code's folder, stays out of the archive."""
    parts = PurePosixPath(name).parts
    if any(part in _SKIPPED_FOLDERS for part in parts):
        return True
    base = parts[-1]
    if base == ".env":
        return True
    return base.startswith(".env.") and base.removeprefix(".env.") not in _ENV_EXAMPLES


def list_files(root: Path) -> list[str]:
    """The paths to upload, relative to `root`, sorted: what git would commit, or every file
    when the folder is not in a git repository."""
    names = _git_files(root)
    if names is None:
        names = _walk(root)
    return sorted({name for name in names if not is_skipped(name)})


def _walk(root: Path) -> list[str]:
    names = []
    for folder, folders, files in os.walk(root):
        folders[:] = [f for f in folders if f not in _SKIPPED_FOLDERS]
        names.extend(Path(folder, name).relative_to(root).as_posix() for name in files)
    return names


def _in_git_repository(root: Path) -> bool:
    if os.environ.get("GIT_DIR"):
        return True
    return any((folder / ".git").exists() for folder in (root, *root.parents))


def _git_files(root: Path) -> list[str] | None:
    """The files git would commit, or None when `root` is in no git repository. Inside one, any
    failure of git stops the push: walking the folder instead would upload what .gitignore leaves
    out."""
    if not _in_git_repository(root):
        return None
    git = shutil.which("git")
    if git is None:
        raise SourceError("The code is in a git repository, but git is not installed to list its files.")
    try:
        result = subprocess.run(  # nosec B603
            [git, "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=root,
            capture_output=True,
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        error = exc.stderr.decode(errors="replace").strip()
        raise SourceError(f"git could not list the files to push: {error}") from exc
    # A file that git still tracks but that was deleted from the folder is gone from the code. On a
    # disk that ignores case, git also keeps the old name of a file that only got another case.
    spelling = Spelling(root)
    names = (spelling.of(n) for n in result.stdout.decode().split("\0") if n)
    return [n for n in names if n is not None]


class Spelling:
    """How the disk spells the paths under `root`: one that ignores case finds "App.tsx" under
    "app.tsx" too, but the server builds the code on a disk that doesn't."""

    def __init__(self, root: Path) -> None:
        self._root = root
        self._names: dict[Path, dict[str, str]] = {}

    def of(self, name: str) -> str | None:
        """The path as the disk spells it, or None when nothing is there."""
        folder = self._root
        for part in PurePosixPath(name).parts:
            if not os.path.lexists(folder / part):
                return None
            if folder not in self._names:
                self._names[folder] = {_composed(n): n for n in os.listdir(folder)}
            names = self._names[folder]
            # macOS may store "é" as two characters. That is the same name, as git takes it too.
            if _composed(part) not in names:
                other = (n for composed, n in names.items() if composed.casefold() == _composed(part).casefold())
                part = next(other, part)
            folder = folder / part
        return folder.relative_to(self._root).as_posix()


def _composed(name: str) -> str:
    return unicodedata.normalize("NFC", name)


def pack(root: Path) -> Source:
    """Packs the code into a .tar.gz in a temporary file, which the caller removes.

    Raises SourceError when the code is empty or over the server's limits.
    """
    names = list_files(root)
    links = [n for n in names if through_link(root, n)]
    kept = [n for n in names if n not in set(links)]
    submodules = [n for n in kept if (root / n).is_dir()]
    files = [n for n in kept if (root / n).is_file()]
    if not files:
        raise SourceError(f"There is no code to push in {root}.")
    if len(files) > MAX_FILES:
        raise SourceError(f"The code has {len(files)} files, more than {MAX_FILES}. Leave out what the build makes.")
    unpacked = sum((root / n).stat().st_size for n in files)
    if unpacked > MAX_UNPACKED_BYTES:
        raise SourceError(
            f"The code is {unpacked >> 20} MB, more than {MAX_UNPACKED_BYTES >> 20} MB. "
            "Leave out what the build installs or makes, with .gitignore."
        )

    handle, name = tempfile.mkstemp(prefix="dynamiq-site-", suffix=".tar.gz")
    os.close(handle)
    path = Path(name)
    try:
        # A fixed time in the gzip header and the entries makes the same code pack the same.
        with open(path, "wb") as out, gzip.GzipFile(filename="", fileobj=out, mode="wb", mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
                total, packed = 0, {}
                for file in files:
                    try:
                        size, packed[file] = _add(tar, root / file, file)
                        total += size
                    except OSError as exc:
                        raise SourceError(f"Could not read {file}: {exc}. Push again once it stops changing.") from exc
                    if total > MAX_UNPACKED_BYTES:
                        raise SourceError(
                            f"The code is over {MAX_UNPACKED_BYTES >> 20} MB. "
                            "Leave out what the build installs or makes, with .gitignore."
                        )
        size = path.stat().st_size
        if size > MAX_ARCHIVE_BYTES:
            raise SourceError(
                f"The code is {size >> 20} MB packed, more than {MAX_ARCHIVE_BYTES >> 20} MB. "
                "Leave out what the build installs or makes, with .gitignore."
            )
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return Source(path=path, size=size, files=packed, links=links, submodules=submodules)


def through_link(root: Path, name: str) -> bool:
    """Reports whether the path or a folder on the way to it is a symbolic link, which could point
    outside the code."""
    path = root
    for part in PurePosixPath(name).parts:
        path = path / part
        if path.is_symlink():
            return True
    return False


class _Hashed:
    """Hashes a file while it is read."""

    def __init__(self, handle: BinaryIO) -> None:
        self._handle = handle
        self.digest = hashlib.sha256()

    def read(self, size: int = -1) -> bytes:
        data = self._handle.read(size)
        self.digest.update(data)
        return data


def _add(tar: tarfile.TarFile, path: Path, name: str) -> tuple[int, str]:
    """Adds the file and returns its size and digest. Raises OSError when the file shrinks while it
    is read."""
    with open(path, "rb") as handle:
        info = tarfile.TarInfo(name)
        info.size = os.fstat(handle.fileno()).st_size
        executable = os.access(path, os.X_OK)
        info.mode = 0o755 if executable else 0o644
        info.mtime = 0
        hashed = _Hashed(handle)
        tar.addfile(info, hashed)
    return info.size, _named(hashed.digest.hexdigest(), executable)


def file_digest(path: Path) -> str:
    """The digest of what a push uploads of the file: its content, and whether it can be run."""
    with open(path, "rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    return _named(digest, os.access(path, os.X_OK))


def _named(digest: str, executable: bool) -> str:
    return f"{digest}+x" if executable else digest
