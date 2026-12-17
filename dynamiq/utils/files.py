"""Files on the local disk that a node hands over in its ``files`` output."""

import atexit
import mimetypes
import os
import shutil
import tempfile
import threading
import weakref
from contextlib import suppress
from typing import Any, BinaryIO, NoReturn

from pydantic import BaseModel, ConfigDict, PrivateAttr, model_serializer, model_validator

DEFAULT_CONTENT_TYPE = "application/octet-stream"
# The most files of one tool's result that are read and kept: the MCP tool decodes and names no more, and an agent
# saves no more of any tool's. Each costs a decode or a lookup and a save, and a name in what the model reads, and a
# server can send many thousands of small ones in one answer. One number for both, so they cannot drift apart.
MAX_TOOL_RESULT_FILES = 100

_folder_lock = threading.Lock()
_folder: str | None = None


def _temporary_folder() -> str:
    """The folder ``DiskFile.temporary`` makes its files in: one a process, made when first asked for, named by its
    real path, and removed with whatever is left in it as the process exits."""
    global _folder
    with _folder_lock:
        if _folder is None:
            _folder = os.path.realpath(tempfile.mkdtemp(prefix="dynamiq-files-"))
            atexit.register(_remove_folder, _folder, os.getpid())
        return _folder


def _remove_folder(folder: str, pid: int) -> None:
    # A forked process inherits the hook, and leaves its parent's folder alone.
    if os.getpid() == pid:
        shutil.rmtree(folder, ignore_errors=True)


def _delete(path: str) -> None:
    """Delete a file ``DiskFile.temporary`` made. Any other path, one that only leads through its folder included, is
    left as it is."""
    real = os.path.realpath(path)
    if _folder is not None and os.path.dirname(real) == _folder:
        with suppress(OSError):
            os.unlink(real)


class _File:
    """A file on disk that a DiskFile and its copies share. It closes when one of them closes it, or once none of them
    is left, and is deleted then if ``DiskFile.temporary`` made it."""

    def __init__(self, path: str):
        self.path = path
        self.size = os.path.getsize(path)
        self.finalizer = weakref.finalize(self, _delete, path)

    @property
    def closed(self) -> bool:
        return not self.finalizer.alive

    def read_size(self) -> int:
        """Its size as it is on disk while it is open, else as it was when it closed."""
        if not self.closed:
            with suppress(OSError):
                self.size = os.path.getsize(self.path)
        return self.size

    def close(self) -> None:
        self.read_size()
        self.finalizer()


class DiskFile(BaseModel):
    """A file a node wrote to the local disk and hands over in its ``files`` output.

    Its bytes stay on disk and are read from ``path`` when needed, so a large file is never held in memory. A node
    makes one with :meth:`temporary` and writes to its ``path``. Such a file is the DiskFile's: ``close()`` deletes it,
    and so does garbage collection once neither the DiskFile nor a copy of it is left, so a run that saves it nowhere
    leaves nothing behind. A file anywhere else is never deleted, whoever names it, so a DiskFile made from what a
    caller or a model sent deletes nothing of the host's. Handing one to an agent hands the file over: the agent
    streams it into its workspace, closes it, and from then on ``path`` is where the workspace keeps it.

    A copy is the same file: it stays while any of them is left, and closing one closes them all. A DiskFile is not
    pickled, as a copy in another process could neither keep its file nor tell that it was gone.

    Wherever it is serialized (events, traces, results, checkpoints) it is its metadata, never its bytes. Once it is
    closed without being kept anywhere, its metadata names no path: the one it had on disk is gone.

    Attributes:
        path: Where the file is.
        name: The name to save it under; the path's last part when not given.
        content_type: Its MIME type; guessed from the name when not given.
        size: Its size in bytes, as it is on disk while it is open, else as it was when it closed.
        overwrite_allowed: Whoever called the node chose the name (the model, say), so a file of that name is
            replaced. Otherwise a file of that name is kept and this one is saved beside it.
    """

    # What it serializes to (``size`` and ``mime_type``) is refused, so a copy of its metadata never becomes a
    # second owner of the file.
    model_config = ConfigDict(extra="forbid")

    path: str
    name: str
    content_type: str
    overwrite_allowed: bool = False

    _file: _File = PrivateAttr()
    _disk_path: str = PrivateAttr(default="")

    @classmethod
    def temporary(cls, name: str, content_type: str | None = None, overwrite_allowed: bool = False) -> "DiskFile":
        """An empty file for a node to write its output to at ``path``, then hand over. It is made in a folder of the
        framework's own, under a name of the framework's choosing, whatever ``name`` holds.

        Args:
            name: The name to save it under.
            content_type: Its MIME type; guessed from the name when not given.
            overwrite_allowed: Whoever called the node chose the name, so a file of that name is replaced.
        """
        descriptor, path = tempfile.mkstemp(dir=_temporary_folder())
        os.close(descriptor)
        return cls(path=path, name=name, content_type=content_type, overwrite_allowed=overwrite_allowed)

    @model_validator(mode="before")
    @classmethod
    def _describe_from_disk(cls, data: Any) -> Any:
        if not isinstance(data, dict) or not data.get("path"):
            return data
        data = dict(data)
        data["path"] = os.fspath(data["path"])
        data["name"] = data.get("name") or os.path.basename(data["path"])
        if not data.get("content_type"):
            data["content_type"] = mimetypes.guess_type(data["name"])[0] or DEFAULT_CONTENT_TYPE
        return data

    def model_post_init(self, context: Any, /) -> None:
        self._disk_path = self.path
        self._file = _File(self.path)

    def __deepcopy__(self, memo: dict | None = None) -> "DiskFile":
        # A copy of a result that holds the file holds the same file: two owners would delete it twice.
        return self

    def __reduce__(self) -> NoReturn:
        raise TypeError(f"A DiskFile is not pickled: {self.name!r} is a file of this process alone.")

    @property
    def size(self) -> int:
        return self._file.read_size()

    @property
    def closed(self) -> bool:
        return self._file.closed

    def open(self) -> BinaryIO:
        """The file, opened for reading. The caller closes what this returns."""
        if self.closed:
            raise ValueError(f"File {self.name!r} is closed.")
        return open(self.path, "rb")

    def close(self) -> None:
        """Close the file, and delete it from disk if :meth:`temporary` made it. Calling it again does nothing."""
        self._file.close()

    @model_serializer
    def _metadata(self) -> dict[str, Any]:
        path = "" if self.closed and self.path == self._disk_path else self.path
        return {"name": self.name, "path": path, "size": self.size, "mime_type": self.content_type}

    def to_dict(self, **kwargs: Any) -> dict[str, Any]:
        """The file's metadata: ``name``, ``path``, ``size`` and ``mime_type``."""
        return self.model_dump()
