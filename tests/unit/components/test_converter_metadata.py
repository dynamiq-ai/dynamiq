from io import BytesIO

import pytest

from dynamiq.components.converters.html import HTMLConverter
from dynamiq.components.converters.pypdf import PyPDFFileConverter
from dynamiq.components.converters.utils import build_source_metadata


def test_build_source_metadata_prefers_explicit_source_without_mutating_input():
    original = {"file_path": "stored/item.md", "source": "e73554d0-d0e8-4b17-8512-a466f1e549a4"}

    result = build_source_metadata(original, "upload.md")

    assert result == original
    assert result is not original


def test_build_source_metadata_preserves_provider_url_without_creating_source():
    result = build_source_metadata(
        {
            "source": "",
            "dynamiq_item_source_provider_url": "https://source.example/article",
            "url": "https://fallback.example/article",
        },
        "upload.md",
    )

    assert result["file_path"] == "upload.md"
    assert "source" not in result
    assert result["dynamiq_item_source_provider_url"] == "https://source.example/article"
    assert result["url"] == "https://fallback.example/article"


def test_build_source_metadata_adds_only_file_path_for_missing_values():
    result = build_source_metadata({"file_path": None, "source": None}, "private-upload.txt")

    assert result["file_path"] == "private-upload.txt"
    assert "source" not in result


def test_build_source_metadata_does_not_add_source_when_absent():
    result = build_source_metadata({}, "private-upload.txt")

    assert result == {"file_path": "private-upload.txt"}


def build_text_pdf() -> BytesIO:
    canvas = pytest.importorskip("reportlab.pdfgen.canvas")
    output = BytesIO()
    pdf = canvas.Canvas(output)
    pdf.drawString(72, 720, "Annual report")
    pdf.save()
    output.seek(0)
    output.name = "upload-7f3a.pdf"
    return output


def build_html() -> BytesIO:
    output = BytesIO(b"<html><body><p>Leave policy</p></body></html>")
    output.name = "upload-7f3a.html"
    return output


@pytest.mark.parametrize(
    ("converter_class", "build_file"), [(PyPDFFileConverter, build_text_pdf), (HTMLConverter, build_html)]
)
def test_converters_keep_the_callers_file_path_and_drop_an_empty_source(converter_class, build_file):
    metadata = {"file_path": "s3://records/2024/report", "source": "", "tenant": "acme"}

    documents = converter_class().run(files=[build_file()], metadata=metadata)["documents"]

    assert documents[0].metadata["file_path"] == "s3://records/2024/report"
    assert documents[0].metadata["tenant"] == "acme"
    assert "source" not in documents[0].metadata
    assert metadata == {"file_path": "s3://records/2024/report", "source": "", "tenant": "acme"}
