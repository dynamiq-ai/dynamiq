import json
from io import BytesIO

import pytest
from PIL import Image
from pypdf import PdfReader, PdfWriter

from dynamiq.components.converters.pypdf import PyPDFFileConverter
from dynamiq.types import DocumentCreationMode


def build_pdf(*page_texts: str | None, name: str = "pages.pdf") -> BytesIO:
    """Build a PDF with one page per text; a None page holds only an image, as a scanned page does."""
    canvas = pytest.importorskip("reportlab.pdfgen.canvas")
    image_reader = pytest.importorskip("reportlab.lib.utils").ImageReader
    output = BytesIO()
    pdf = canvas.Canvas(output)
    for text in page_texts:
        if text is None:
            pdf.drawImage(image_reader(Image.new("RGB", (64, 64), "gray")), 72, 72, 200, 200)
        else:
            pdf.drawString(72, 720, text)
        pdf.showPage()
    pdf.save()
    output.seek(0)
    output.name = name
    return output


def build_pdf_with_metadata() -> BytesIO:
    writer = PdfWriter(clone_from=PdfReader(build_pdf("Page one", "Page two")))
    writer.add_metadata(
        {
            "/Producer": "Prince 16",
            "/CreationDate": "D:20260721120000+02'00'",
            "/Custom Field": "custom value",
        }
    )
    output = BytesIO()
    writer.write(output)
    output.seek(0)
    output.name = "metadata.pdf"
    return output


@pytest.mark.parametrize(
    ("document_creation_mode", "expected_document_count"),
    [
        (DocumentCreationMode.ONE_DOC_PER_FILE, 1),
        (DocumentCreationMode.ONE_DOC_PER_PAGE, 2),
    ],
)
def test_pdf_metadata_is_normalized_in_all_document_creation_modes(
    document_creation_mode: DocumentCreationMode,
    expected_document_count: int,
):
    converter = PyPDFFileConverter(document_creation_mode=document_creation_mode)

    documents = converter.run(
        files=[build_pdf_with_metadata()],
        metadata={"request_id": "request-1"},
    )["documents"]

    assert len(documents) == expected_document_count
    for document in documents:
        assert document.metadata["request_id"] == "request-1"
        assert document.metadata["file_path"] == "metadata.pdf"
        assert document.metadata["pdf_producer"] == "Prince 16"
        assert document.metadata["pdf_creation_date"] == "D:20260721120000+02'00'"
        assert document.metadata["pdf_custom_field"] == "custom value"
        assert "/Producer" not in document.metadata


def test_pdf_metadata_normalization_disambiguates_colliding_keys():
    normalized = PyPDFFileConverter._normalize_pdf_metadata(
        {
            "/Custom Field": "first",
            "/Custom-Field": "second",
        }
    )

    assert normalized == {
        "pdf_custom_field": "first",
        "pdf_custom_field_2": "second",
    }


@pytest.mark.parametrize("extraction_mode", ["plain", "layout"])
def test_pdf_pages_are_separated_in_one_document(extraction_mode):
    canvas = pytest.importorskip("reportlab.pdfgen.canvas")
    output = BytesIO()
    pdf = canvas.Canvas(output)
    for text in ("Filter QF-03", "Page two"):
        pdf.drawString(72, 720, text)
        pdf.showPage()
    pdf.save()
    output.seek(0)
    output.name = "two_pages.pdf"

    documents = PyPDFFileConverter(extraction_mode=extraction_mode).run(files=[output])["documents"]

    assert "QF-03Page" not in documents[0].content
    assert documents[0].content.split() == ["Filter", "QF-03", "Page", "two"]


def test_unreadable_pdf_is_skipped(tmp_path):
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"not a pdf")
    valid = tmp_path / "valid.pdf"
    valid.write_bytes(build_pdf_with_metadata().getvalue())

    documents = PyPDFFileConverter().run(file_paths=[str(broken), str(valid)])["documents"]

    assert [document.metadata["file_path"] for document in documents] == [str(valid)]


def test_only_unreadable_pdfs_raise_naming_the_file():
    broken = BytesIO(b"not a pdf")
    broken.name = "broken.pdf"

    with pytest.raises(ValueError, match="No documents were created.*'broken.pdf' could not be read"):
        PyPDFFileConverter().run(files=[broken])


@pytest.mark.parametrize(
    "document_creation_mode", [DocumentCreationMode.ONE_DOC_PER_FILE, DocumentCreationMode.ONE_DOC_PER_PAGE]
)
def test_pdf_without_text_raises_naming_the_file(document_creation_mode):
    scanned = build_pdf(None, None, name="scanned.pdf")

    with pytest.raises(ValueError, match="'scanned.pdf' contains no extractable text"):
        PyPDFFileConverter(document_creation_mode=document_creation_mode).run(files=[scanned])


def test_pdf_without_text_is_skipped_in_a_batch_like_an_unreadable_pdf():
    scanned = build_pdf(None, name="scanned.pdf")
    readable = build_pdf("Readable text", name="readable.pdf")

    documents = PyPDFFileConverter().run(files=[scanned, readable])["documents"]

    assert [(document.metadata["file_path"], document.content.strip()) for document in documents] == [
        ("readable.pdf", "Readable text")
    ]


def test_pages_without_text_are_skipped_in_one_doc_per_page_mode():
    pdf = build_pdf("First page", None, "Third page")

    documents = PyPDFFileConverter(document_creation_mode=DocumentCreationMode.ONE_DOC_PER_PAGE).run(files=[pdf])[
        "documents"
    ]

    assert [(document.metadata["page_number"], document.content.strip()) for document in documents] == [
        (1, "First page"),
        (3, "Third page"),
    ]


def build_pdf_with_glyph_mapped_to_nul() -> BytesIO:
    """Build a PDF whose font maps a glyph to U+0000, as SEC filings do for their "fi" ligature."""
    cmap = (
        b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n"
        b"/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
        b"/CMapName /Adobe-Identity-UCS def /CMapType 2 def\n"
        b"1 begincodespacerange <00> <FF> endcodespacerange\n"
        b"1 beginbfchar <01> <0000> endbfchar\n"
        b"1 beginbfrange <20> <7E> <0020> endbfrange\n"
        b"endcmap CMapName currentdict /CMap defineresource pop end end"
    )
    content = b"BT /F1 12 Tf 20 100 Td (Results for the \x01rst quarter) Tj ET"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Resources << /Font << /F1 4 0 R >> >> "
        b"/Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode 6 0 R >>",
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
        b"<< /Length %d >>\nstream\n" % len(cmap) + cmap + b"\nendstream",
    ]
    return serialize_pdf(objects, "filing.pdf")


def serialize_pdf(objects: list[bytes], name: str, info_object_number: int | None = None) -> BytesIO:
    """Write PDF objects, numbered from 1 with the catalog first, and their cross-reference table."""
    info = b" /Info %d 0 R" % info_object_number if info_object_number else b""
    output = BytesIO()
    output.write(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(output.tell())
        output.write(b"%d 0 obj\n" % number + body + b"\nendobj\n")
    xref_offset = output.tell()
    output.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1))
    output.write(b"".join(b"%010d 00000 n \n" % offset for offset in offsets))
    output.write(b"trailer\n<< /Size %d /Root 1 0 R%s >>\n" % (len(objects) + 1, info))
    output.write(b"startxref\n%d\n%%%%EOF\n" % xref_offset)
    output.seek(0)
    output.name = name
    return output


@pytest.mark.parametrize("extraction_mode", ["plain", "layout"])
@pytest.mark.parametrize(
    "document_creation_mode", [DocumentCreationMode.ONE_DOC_PER_FILE, DocumentCreationMode.ONE_DOC_PER_PAGE]
)
def test_pdf_text_holds_no_nul_characters(document_creation_mode, extraction_mode):
    converter = PyPDFFileConverter(document_creation_mode=document_creation_mode, extraction_mode=extraction_mode)

    documents = converter.run(files=[build_pdf_with_glyph_mapped_to_nul()])["documents"]

    assert [document.content.strip() for document in documents] == ["Results for the rst quarter"]


def build_pdf_with_unreadable_pages(*page_texts: str | None) -> BytesIO:
    """Build a PDF with one page per text; pypdf cannot extract a None page, whose content array is too long."""
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b"", b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for text in page_texts:
        content = b"BT /F1 12 Tf 20 100 Td (%s) Tj ET" % (text or "").encode()
        objects.append(b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream")
        content_reference = b"%d 0 R" % len(objects)
        contents = content_reference if text is not None else b"[" + b" ".join([content_reference] * 10_001) + b"]"
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Resources << /Font << /F1 3 0 R >> >> "
            b"/Contents " + contents + b" >>"
        )
        kids.append(b"%d 0 R" % len(objects))
    objects[1] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (b" ".join(kids), len(kids))
    return serialize_pdf(objects, "report.pdf")


def test_unreadable_page_is_skipped_in_one_doc_per_page_mode():
    pdf = build_pdf_with_unreadable_pages("First page", None, "Third page")

    documents = PyPDFFileConverter(document_creation_mode=DocumentCreationMode.ONE_DOC_PER_PAGE).run(files=[pdf])[
        "documents"
    ]

    assert [(document.metadata["page_number"], document.content.strip()) for document in documents] == [
        (1, "First page"),
        (3, "Third page"),
    ]


def test_unreadable_page_is_left_out_in_one_doc_per_file_mode():
    pdf = build_pdf_with_unreadable_pages("First page", None, "Third page")

    documents = PyPDFFileConverter().run(files=[pdf])["documents"]

    assert [document.content.split() for document in documents] == [["First", "page", "Third", "page"]]


@pytest.mark.parametrize(
    "document_creation_mode", [DocumentCreationMode.ONE_DOC_PER_FILE, DocumentCreationMode.ONE_DOC_PER_PAGE]
)
def test_pdf_whose_pages_are_all_unreadable_raises_naming_the_file(document_creation_mode):
    pdf = build_pdf_with_unreadable_pages(None, None)

    with pytest.raises(ValueError, match=r"'report.pdf' contains no extractable text.*could not read pages 1, 2"):
        PyPDFFileConverter(document_creation_mode=document_creation_mode).run(files=[pdf])


def test_pdf_info_metadata_is_stored_as_serializable_text():
    content = b"BT /F1 12 Tf 20 100 Td (Annual report) Tj ET"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Resources << /Font << /F1 5 0 R >> >> "
        b"/Contents 4 0 R >>",
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Title 7 0 R /Author (Records Office\\000) /Custom <9F7FAD> /Revision 3 >>",
        b"(Indirect title)",
    ]
    pdf = serialize_pdf(objects, "info.pdf", info_object_number=6)

    document = PyPDFFileConverter().run(files=[pdf])["documents"][0]

    assert {key: value for key, value in document.metadata.items() if key.startswith("pdf_")} == {
        "pdf_title": "Indirect title",
        "pdf_author": "Records Office",
        "pdf_custom": "9f7fad",
        "pdf_revision": "3",
    }
    assert json.loads(json.dumps(document.model_dump(mode="json")))["metadata"]["pdf_title"] == "Indirect title"


def build_pdf_with_damaged_second_page(stream_dictionary: bytes, stream: bytes, name: str) -> BytesIO:
    """Build a three-page PDF whose second page has a content stream pypdf cannot decode."""
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b"", b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for text in ("First page", None, "Third page"):
        content = b"BT /F1 12 Tf 20 100 Td (%s) Tj ET" % text.encode() if text else stream
        extra = b"" if text else b" " + stream_dictionary
        objects.append(b"<< /Length %d%s >>\nstream\n" % (len(content), extra) + content + b"\nendstream")
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Resources << /Font << /F1 3 0 R >> >> "
            b"/Contents %d 0 R >>" % len(objects)
        )
        kids.append(b"%d 0 R" % len(objects))
    objects[1] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (b" ".join(kids), len(kids))
    return serialize_pdf(objects, name)


DAMAGED_PAGE_STREAMS = {
    # pypdf raises ValueError for a digit outside the ASCII85 alphabet.
    "ascii85": (b"/Filter /ASCII85Decode", b"vwxyz{|}~~>"),
    # pypdf raises DependencyError, which is not one of its PyPdfError subclasses, for a filter it cannot decode.
    "jbig2": (b"/Filter /JBIG2Decode", b"BT ET"),
}


@pytest.mark.parametrize("damage", DAMAGED_PAGE_STREAMS)
def test_page_whose_stream_cannot_be_decoded_is_left_out(damage):
    pdf = build_pdf_with_damaged_second_page(*DAMAGED_PAGE_STREAMS[damage], name="report.pdf")

    documents = PyPDFFileConverter(document_creation_mode=DocumentCreationMode.ONE_DOC_PER_PAGE).run(files=[pdf])[
        "documents"
    ]

    assert [(document.metadata["page_number"], document.content.strip()) for document in documents] == [
        (1, "First page"),
        (3, "Third page"),
    ]


def build_pdf_with_broken_page_tree() -> BytesIO:
    # pypdf opens the file but cannot list its pages, as /Kids is not an array.
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids 3 0 R /Count 1 >>", b"<< /Foo 1 >>"]
    return serialize_pdf(objects, "tree.pdf")


def build_password_protected_pdf() -> BytesIO:
    writer = PdfWriter(clone_from=PdfReader(build_pdf("Salary review")))
    writer.encrypt("secret")
    output = BytesIO()
    writer.write(output)
    output.seek(0)
    output.name = "locked.pdf"
    return output


@pytest.mark.parametrize(
    ("build", "reason"),
    [
        (build_pdf_with_broken_page_tree, "'tree.pdf' could not be read"),
        (build_password_protected_pdf, "'locked.pdf' is encrypted"),
    ],
    ids=["broken-page-tree", "password-protected"],
)
def test_pdf_that_cannot_be_read_is_skipped_in_a_batch_and_named_alone(build, reason):
    readable = build_pdf("Readable text", name="readable.pdf")

    documents = PyPDFFileConverter().run(files=[build(), readable])["documents"]

    assert [document.metadata["file_path"] for document in documents] == ["readable.pdf"]
    with pytest.raises(ValueError, match=reason):
        PyPDFFileConverter().run(files=[build()])
