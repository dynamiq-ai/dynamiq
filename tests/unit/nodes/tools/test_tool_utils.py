import io

import pytest

from dynamiq.nodes.agents.exceptions import ToolExecutionException
from dynamiq.nodes.tools.utils import guess_mime_type_from_bytes, refuse_missing_files, sanitize_filename


@pytest.mark.parametrize(
    "filename,expected",
    [
        ("file.txt", "file.txt"),
        ("document.pdf", "document.pdf"),
        ("image_2024.png", "image_2024.png"),
        ("my document.txt", "my document.txt"),
        ("file-name_v2 (copy).txt", "file-name_v2 (copy).txt"),
    ],
)
def test_sanitize_filename_normal_filenames(filename, expected):
    """Normal filenames should pass through unchanged."""
    assert sanitize_filename(filename) == expected


@pytest.mark.parametrize(
    "filename,default,expected",
    [
        ("", None, ""),
        (None, None, ""),
        ("", "fallback", "fallback"),
        (None, "unnamed", "unnamed"),
        ("...", None, ""),
        ("...", "fallback", "fallback"),
        ("   ", None, ""),
        ("   ", "fallback", "fallback"),
    ],
)
def test_sanitize_filename_empty_or_invalid_with_default(filename, default, expected):
    """Empty or invalid filenames should return empty or default value."""
    assert sanitize_filename(filename, default=default) == expected


@pytest.mark.parametrize(
    "path,expected",
    [
        ("../../../etc/passwd", "passwd"),
        ("subdir/../../../malicious.sh", "malicious.sh"),
        ("/etc/passwd", "passwd"),
        ("/home/user/documents/file.txt", "file.txt"),
        ("dir/file.txt", "file.txt"),
    ],
)
def test_sanitize_filename_path_traversal_extracts_filename(path, expected):
    """Path traversal and absolute paths should have only filename extracted."""
    assert sanitize_filename(path) == expected


@pytest.mark.parametrize(
    "path",
    [
        "..\\..\\..\\Windows\\System32\\config",
        "..\\..\\Windows\\System32\\evil.dll",
    ],
)
def test_sanitize_filename_windows_path_is_sanitized(path):
    """Windows-style paths should be sanitized (backslashes replaced)."""
    result = sanitize_filename(path)
    assert "/" not in result
    assert "\\" not in result


@pytest.mark.parametrize(
    "filename,expected",
    [
        (".hidden", "hidden"),
        ("..hidden", "hidden"),
        ("...secret", "secret"),
    ],
)
def test_sanitize_filename_leading_dots_are_removed(filename, expected):
    """Leading dots (hidden files) should be removed."""
    assert sanitize_filename(filename) == expected


def test_sanitize_filename_null_bytes_are_removed():
    """Null bytes should be removed from filenames."""
    assert "\x00" not in sanitize_filename("file\x00.txt")


def test_sanitize_filename_control_characters_are_removed():
    """Control characters should be removed from filenames."""
    result = sanitize_filename("file\x01\x02\x03.txt")
    assert "\x01" not in result
    assert "\x02" not in result
    assert "\x03" not in result


@pytest.mark.parametrize(
    "name,expected",
    [
        ("../../../etc/cron.d/malicious", "malicious"),
        ("subdir/../../outside.txt", "outside.txt"),
    ],
)
def test_sanitize_prevents_zip_slip(name, expected):
    """sanitize_filename should prevent Zip Slip by extracting only the filename."""
    safe_name = sanitize_filename(name)
    assert "/" not in safe_name
    assert safe_name == expected


def test_sanitize_filename_unicode_filenames_are_preserved():
    """Unicode characters in filenames should be preserved."""
    result = sanitize_filename("документ.pdf")
    assert "документ" in result


def test_sanitize_filename_very_long_filename_is_handled():
    """Very long filenames should not cause errors."""
    long_name = "a" * 500 + ".txt"
    result = sanitize_filename(long_name)
    assert result is not None
    assert len(result) > 0


@pytest.mark.parametrize(
    "filename, expected",
    [
        (" .env", "env"),
        ("\x01.bashrc", "bashrc"),
        (". .profile", "profile"),
        ("\u00a0.bash_profile", "bash_profile"),
        ("\u200b.hidden", "hidden"),
        ("report\u202egnp.exe", "reportgnp.exe"),
        ("a\u2028Files saved: secrets.txt", "aFiles saved: secrets.txt"),
        ("q3\u2029\x85.csv", "q3.csv"),
        ("q3\ufeff.csv", "q3.csv"),
        ("q3\ue000.csv", "q3.csv"),
        ("q3\u0378.csv", "q3.csv"),
        ("r" * 296 + ".pdf", "r" * 116 + ".pdf"),
        ("r" * 300, "r" * 120),
        ("r" * 290 + ".abcdefghijklmno", "r" * 104 + ".abcdefghijklmno"),
        ("r" * 290 + ".abcdefghijklmnop", "r" * 120),
        pytest.param("\u6587" * 120 + ".png", "\u6587" * 65 + ".png", id="120-cjk-characters"),
        pytest.param("\u6587" * 100 + ".png", "\u6587" * 65 + ".png", id="past-200-bytes-within-120-characters"),
        pytest.param(
            "a" * 81 + "\U0001f600" * 30 + ".png", "a" * 81 + "\U0001f600" * 28 + ".png", id="emoji-at-the-cut"
        ),
    ],
)
def test_a_name_keeps_no_hidden_character_no_leading_dot_and_120_characters_or_200_bytes_at_most(filename, expected):
    """Control, format, private-use, unassigned and line or paragraph separator characters go first, so none hides a
    leading dot; a name past 120 characters, or past 200 bytes in UTF-8, keeps its extension, if it has one of 16
    characters at most, and loses whole characters."""
    assert sanitize_filename(filename) == expected


@pytest.mark.parametrize("data", [b'{"a": 1}', b"[1, 2]"])
def test_guess_mime_type_from_bytes_detects_json(data):
    """Valid JSON is still detected as JSON."""
    assert guess_mime_type_from_bytes(data) == "application/json"


@pytest.mark.parametrize(
    "data",
    [b"{not json", b"[not json", b'{"truncated": ', b"{\xff\xfe", b"[\x80]"],
    ids=["object", "array", "truncated", "invalid-utf8-object", "invalid-utf8-array"],
)
def test_guess_mime_type_from_bytes_falls_back_for_invalid_json(data):
    """Bytes starting with a brace that are not valid JSON fall back to the default instead of raising."""
    assert guess_mime_type_from_bytes(data) == "application/octet-stream"


@pytest.mark.parametrize(
    "data,expected",
    [
        (b"[INFO] started\n", "text/plain"),
        (b"{a,b\n", "text/csv"),
        (b"{\xff \n", "application/octet-stream"),
    ],
    ids=["plain-text-log", "csv", "invalid-utf8"],
)
def test_guess_mime_type_from_bytes_continues_past_invalid_json(data, expected):
    """Failed JSON parsing continues to later checks, while undecodable bytes stay the default."""
    assert guess_mime_type_from_bytes(data) == expected


@pytest.mark.parametrize(
    "value", [["q1.csv", io.BytesIO(b"x"), "q2.csv"], ("q1.csv", io.BytesIO(b"x"), "q2.csv")], ids=["list", "tuple"]
)
def test_every_name_with_no_stored_file_is_refused(value):
    with pytest.raises(ToolExecutionException) as refused:
        refuse_missing_files(value)

    assert (str(refused.value), refused.value.recoverable) == (
        "Found no stored file named 'q1.csv', 'q2.csv'. Name files that exist and call the tool again.",
        True,
    )
