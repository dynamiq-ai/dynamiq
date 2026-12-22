import io
import json
import mimetypes
import os
import re
import unicodedata
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import filetype
import requests

from dynamiq.nodes.agents.exceptions import ToolExecutionException

# A file name longer than this is cut, keeping its extension.
_MAX_FILENAME_CHARS = 120
# So is one whose UTF-8 bytes pass this: most file systems refuse a name past 255 bytes, and a name may still take a
# suffix such as "-2" where it is saved.
_MAX_FILENAME_BYTES = 200
# The longest extension a cut name keeps: past it, the dot is part of a long name.
_MAX_EXTENSION_CHARS = 16


def join_base_url(base_url: str, endpoint: str) -> str:
    """Append ``endpoint`` to the configured base URL without losing the base's path.

    ``urljoin(base, "search")`` treats the last segment of ``base`` as a file name and
    replaces it, so a gateway or a self-hosted deployment configured as
    ``https://gw.example.com/firecrawl/v2`` posted to ``.../firecrawl/search``. Keeping
    the base as a directory makes the endpoint land under it, with or without the
    trailing slash an operator happens to write.
    """
    return urljoin(base_url.rstrip("/") + "/", endpoint.lstrip("/"))


def find_positions(content: str, needle: str) -> list[int]:
    """Offsets of every position ``needle`` occurs at, overlapping ones included.

    "aa" in "aaa" reports two candidate positions where ``str.count`` sees one. Either
    could be the site the caller meant, which is what makes such a find string
    ambiguous; how many a replacement would actually consume is a separate question,
    answered by ``str.count``.

    Shared by every find/replace tool: each one that reimplements the uniqueness check
    with ``str.count`` silently applies ambiguous edits instead of refusing them.
    """
    if not needle:
        return []
    positions = []
    start = 0
    while (index := content.find(needle, start)) != -1:
        positions.append(index)
        start = index + 1
    return positions


def http_error_detail(exc: Exception, limit: int = 500) -> str:
    """Describe a failed request with the body of the response, where providers say why they refused it."""
    detail = str(exc).rstrip(".")
    try:
        body = exc.response.text
    except Exception:  # Not an HTTP error, or a streamed response whose body was never read.
        return detail
    if isinstance(body, str) and body.strip():
        detail = f"{detail}: {body.strip()[:limit]}"
    return detail


def _shows(character: str) -> bool:
    """Whether a character shows as itself: not a control, format, surrogate, private-use or unassigned one, whose
    categories start with C, nor a line or paragraph separator. Any of those can hide or reorder part of a name."""
    category = unicodedata.category(character)
    return not (category.startswith("C") or category in ("Zl", "Zp"))


def sanitize_filename(filename: str | None, default: str | None = None) -> str:
    """
    Sanitize a filename to prevent path traversal attacks.

    First drops every character that does not show as itself (controls, format characters such as bidirectional
    overrides and zero-width spaces, private-use and unassigned code points, line and paragraph separators), so that
    none can stand before a dot. Then keeps the last path component, strips the leading dots and whitespace that
    would make it a hidden file, and cuts a name longer than 120 characters or 200 bytes in UTF-8, keeping its
    extension and cutting whole characters.

    Args:
        filename: The raw filename to sanitize.
        default: Optional default value to return if filename is empty after sanitization.
            If None, returns empty string for empty input.

    Returns:
        A safe filename string without path components or dangerous characters.
    """
    if not filename:
        return default if default is not None else ""

    filename = "".join(character for character in filename if _shows(character))
    filename = os.path.basename(filename)
    filename = re.sub(r"[/\\]", "_", filename)
    filename = re.sub(r"^[\s.]+", "", filename).rstrip()
    if len(filename) > _MAX_FILENAME_CHARS or len(filename.encode()) > _MAX_FILENAME_BYTES:
        stem, extension = os.path.splitext(filename)
        if len(extension) > _MAX_EXTENSION_CHARS:
            stem, extension = filename, ""
        stem = stem[: _MAX_FILENAME_CHARS - len(extension)]
        # A character the byte cut splits is dropped whole.
        stem = stem.encode()[: _MAX_FILENAME_BYTES - len(extension.encode())].decode(errors="ignore")
        filename = stem + extension

    if not filename and default is not None:
        return default

    return filename


def refuse_missing_files(value: Any) -> Any:
    """The value of a stored-file field, refusing each name no stored file has.

    The agent puts each stored file the model names in place of its name, so a name still there is one it found no
    file for. The model is told which, to name files that exist.
    """
    values = value if isinstance(value, (list, tuple)) else [value]
    names = [name for name in values if isinstance(name, str)]
    if names:
        raise ToolExecutionException(
            f"Found no stored file named {', '.join(repr(name) for name in names)}. "
            "Name files that exist and call the tool again.",
            recoverable=True,
        )
    return value


def guess_mime_type_from_bytes(data: bytes, filename: str = None) -> str:
    """
    Automatically detect MIME type from bytes data using multiple methods.

    Args:
        data: The file content as bytes
        filename: Optional filename to help with MIME type detection

    Returns:
        str: The detected MIME type, defaults to 'application/octet-stream' if unknown
    """
    if filename:
        mime_type, _ = mimetypes.guess_type(filename)
        if mime_type:
            return mime_type

    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    elif data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    elif data.startswith(b"GIF87a") or data.startswith(b"GIF89a"):
        return "image/gif"
    elif data.startswith(b"%PDF-"):
        return "application/pdf"
    elif data.startswith(b"PK\x03\x04") or data.startswith(b"\x50\x4b\x03\x04"):
        return "application/zip"
    elif data.startswith(b"<!DOCTYPE html") or data.startswith(b"<html"):
        return "text/html"
    elif data.startswith(b"<?xml"):
        return "application/xml"
    elif data.startswith(b"{") or data.startswith(b"["):
        try:
            json.loads(data.decode("utf-8"))
        except UnicodeDecodeError:
            return "application/octet-stream"
        except json.JSONDecodeError:
            pass
        else:
            return "application/json"
    if data.startswith(b"Name,") or b"," in data[:100] and b"\n" in data[:100]:
        return "text/csv"
    elif data.startswith(b"#") or (b" " in data and b"\n" in data and len(data.split(b"\n")) > 1):
        return "text/plain"

    return "application/octet-stream"


def create_file_from_url(
    file_url: str,
    original_name: str | None = None,
    timeout: float | None = None,
) -> io.BytesIO:
    """Create a properly configured BytesIO file from image bytes.

    Args:
        file_url: Signed download URL.
        original_name: Optional original filename to base the new name on.
                       If provided, preserves the original extension when available.
                       If None, will use generic names like "file.png" or "file".
        timeout: Optional timeout for file download.

    Returns:
        BytesIO object with name and content_type attributes.
    """
    file_bytes, content_type_header = download_file_from_url(file_url, timeout)
    file = io.BytesIO(file_bytes)

    ext = ""
    if original_name:
        original_path = Path(original_name)
        if original_path.suffix:
            ext = original_path.suffix
    content_type = content_type_header

    if not ext or not content_type:
        kind = filetype.guess(file_bytes)
        if kind:
            ext = ext or f".{kind.extension}"
            content_type = content_type or kind.mime

    if original_name:
        base_name = Path(original_name).stem
        file.name = f"{base_name}{ext}"
    else:
        file.name = f"file{ext}"

    file.content_type = content_type
    return file


def download_file_from_url(url: str, timeout: float = 60) -> tuple[bytes, str | None]:
    """Download file from URL and return bytes with content type.

    Args:
        url: Presigned url to download.
        timeout: Optional timeout for file download.

    Returns:
        Tuple of (file bytes, content-type header value or None).
    """
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    content_type = response.headers.get("content-type")
    return response.content, content_type
