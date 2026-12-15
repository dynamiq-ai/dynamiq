from io import BytesIO

import pytest
from docx import Document as DocxDocument
from docx.enum.section import WD_SECTION
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

from dynamiq import Workflow
from dynamiq.components.converters.docx import DOCXConverter
from dynamiq.components.splitters.markdown_header import MarkdownHeaderSplitterComponent
from dynamiq.flows import Flow
from dynamiq.nodes.converters.docx import DOCXFileConverter, DOCXFileConverterInputSchema
from dynamiq.runnables import RunnableResult, RunnableStatus
from dynamiq.types import Document


def add_hyperlink(paragraph, text: str, url: str) -> None:
    relationship_id = paragraph.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), relationship_id)
    run = OxmlElement("w:r")
    text_element = OxmlElement("w:t")
    text_element.text = text
    run.append(text_element)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


def wrap_in_content_control(*elements) -> None:
    """Move block elements into one block-level content control (w:sdt) at the position of the first."""
    content_control = parse_xml(f"<w:sdt {nsdecls('w')}><w:sdtPr/><w:sdtContent/></w:sdt>")
    elements[0].addprevious(content_control)
    content_control.find(qn("w:sdtContent")).extend(elements)


def convert(doc, document_creation_mode: str = "one-doc-per-file") -> list[str]:
    file = BytesIO()
    doc.save(file)
    file.name = "document.docx"
    documents = DOCXConverter(document_creation_mode=document_creation_mode).run(files=[file])["documents"]
    return [document.content for document in documents]


def test_workflow_with_docx_converter():
    content = "Hello, World!"

    doc = DocxDocument()
    doc.add_paragraph(content)

    docx_converter = DOCXFileConverter()
    wf_docx = Workflow(flow=Flow(nodes=[docx_converter]))
    file = BytesIO()
    doc.save(file)
    file.name = "mock.docx"
    input_data = {"files": [file]}

    response = wf_docx.run(input_data=input_data)
    document_id = response.output[next(iter(response.output))]["output"]["documents"][0]["id"]
    docx_converter_expected_result = RunnableResult(
        status=RunnableStatus.SUCCESS,
        input=dict(DOCXFileConverterInputSchema(**input_data)),
        output={
            "documents": [Document(id=document_id, content=content, metadata={"file_path": file.name})]
        },
    ).to_dict(skip_format_types={BytesIO, bytes})

    expected_output = {docx_converter.id: docx_converter_expected_result}
    assert response == RunnableResult(status=RunnableStatus.SUCCESS, input=input_data, output=expected_output)


def test_docx_converter_preserves_run_spacing_hyperlinks_and_table_cells():
    doc = DocxDocument()
    paragraph = doc.add_paragraph()
    paragraph.add_run("Read ")
    add_hyperlink(paragraph, "the docs", "https://example.com/docs")
    paragraph.add_run(" now.")
    formatted_paragraph = doc.add_paragraph()
    formatted_run = formatted_paragraph.add_run(" important ")
    formatted_run.bold = True
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Feature"
    table.cell(0, 1).text = "Value"
    table.cell(1, 0).text = "A | B"
    table.cell(1, 1).text = "Line 1\nLine 2"
    file = BytesIO()
    doc.save(file)
    file.name = "guide.docx"

    converter = DOCXFileConverter()
    converter.init_components()
    result = converter.run(input_data={"files": [file]})

    assert result.status == RunnableStatus.SUCCESS
    content = result.output["documents"][0].content
    assert "Read [the docs](https://example.com/docs) now." in content
    assert " **important** " in content
    assert "| A \\| B | Line 1<br>Line 2 |" in content


def test_docx_legacy_page_mode_reports_real_section_numbers():
    doc = DocxDocument()
    doc.add_paragraph("First section")
    doc.add_section(WD_SECTION.NEW_PAGE)
    doc.add_paragraph("Second section")
    file = BytesIO()
    doc.save(file)
    file.name = "sections.docx"

    converter = DOCXFileConverter(document_creation_mode="one-doc-per-page")
    converter.init_components()
    result = converter.run(input_data={"files": [file]})

    assert result.status == RunnableStatus.SUCCESS
    documents = result.output["documents"]
    assert [document.content for document in documents] == ["First section", "Second section"]
    assert [document.metadata["page_number"] for document in documents] == [1, 2]
    assert [document.metadata["section_number"] for document in documents] == [1, 2]


def test_docx_section_mode_rejects_document_without_extractable_content():
    doc = DocxDocument()
    file = BytesIO()
    doc.save(file)
    file.name = "empty.docx"

    converter = DOCXConverter(document_creation_mode="one-doc-per-page")

    with pytest.raises(ValueError, match="contains no extractable content"):
        converter.run(files=[file])


@pytest.mark.parametrize("document_creation_mode", ["one-doc-per-file", "one-doc-per-page"])
def test_docx_without_text_is_skipped_without_losing_the_other_files(document_creation_mode):
    files = []
    for name, text in [("a.docx", "Travel policy"), ("empty.docx", None), ("b.docx", "Expense policy")]:
        doc = DocxDocument()
        if text:
            doc.add_paragraph(text)
        file = BytesIO()
        doc.save(file)
        file.name = name
        files.append(file)

    documents = DOCXConverter(document_creation_mode=document_creation_mode).run(files=files)["documents"]

    assert [(document.metadata["file_path"], document.content) for document in documents] == [
        ("a.docx", "Travel policy"),
        ("b.docx", "Expense policy"),
    ]


@pytest.mark.parametrize("document_creation_mode", ["one-doc-per-file", "one-doc-per-page"])
def test_docx_converter_reads_block_content_controls_in_body_order(document_creation_mode):
    doc = DocxDocument()
    doc.add_paragraph("Before the control.")
    approval = doc.add_paragraph("Approved by Dr. Jane Roe")
    table = doc.add_table(rows=2, cols=2)
    for cell, value in zip(table._cells, ["Drug", "Dose", "Vancomycin", "15 mg/kg"]):
        cell.text = value
    doc.add_paragraph("After the control.")
    wrap_in_content_control(approval._p, table._tbl)

    assert convert(doc, document_creation_mode) == [
        "Before the control.\n\n"
        "Approved by Dr. Jane Roe\n\n"
        "| Drug | Dose |\n| --- | --- |\n| Vancomycin | 15 mg/kg |\n\n"
        "After the control."
    ]


@pytest.mark.parametrize("document_creation_mode", ["one-doc-per-file", "one-doc-per-page"])
def test_docx_converter_reads_body_held_in_one_content_control(document_creation_mode):
    doc = DocxDocument()
    first = doc.add_paragraph("Section 1. Eligibility criteria apply to all applicants.")
    second = doc.add_paragraph("Section 2. Applications close on 30 June.")
    wrap_in_content_control(first._p, second._p)

    assert convert(doc, document_creation_mode) == [
        "Section 1. Eligibility criteria apply to all applicants.\n\nSection 2. Applications close on 30 June."
    ]


def append_markup(paragraph, markup: str) -> None:
    """Append raw WordprocessingML inline markup to a paragraph."""
    wrapper = parse_xml(f"<w:p {nsdecls('w')}>{markup}</w:p>")
    paragraph._p.extend(list(wrapper))


@pytest.mark.parametrize(
    ("markup", "expected"),
    [
        pytest.param(
            '<w:ins w:id="1" w:author="Reviewer"><w:r><w:rPr><w:b/></w:rPr><w:t>4 g/day</w:t></w:r></w:ins>',
            "**4 g/day**",
            id="tracked-insertion",
        ),
        pytest.param(
            '<w:del w:id="2" w:author="Reviewer"><w:r><w:delText>2 g/day</w:delText></w:r></w:del>'
            '<w:ins w:id="3" w:author="Reviewer"><w:r><w:t>4 g/day</w:t></w:r></w:ins>',
            "4 g/day",
            id="tracked-deletion-skipped",
        ),
        pytest.param(
            '<w:moveFrom w:id="4" w:author="Reviewer"><w:r><w:t>4 g/day</w:t></w:r></w:moveFrom>'
            '<w:moveTo w:id="5" w:author="Reviewer"><w:r><w:t>4 g/day</w:t></w:r></w:moveTo>',
            "4 g/day",
            id="tracked-move",
        ),
        pytest.param(
            "<w:sdt><w:sdtPr/><w:sdtContent><w:r><w:t>MRN-00123</w:t></w:r></w:sdtContent></w:sdt>",
            "MRN-00123",
            id="inline-content-control",
        ),
        pytest.param(
            '<w:fldSimple w:instr="DOCPROPERTY Owner"><w:r><w:t>Pharmacy</w:t></w:r></w:fldSimple>',
            "Pharmacy",
            id="simple-field",
        ),
        pytest.param(
            '<w:smartTag w:element="place"><w:r><w:t>Riverside</w:t></w:r></w:smartTag>',
            "Riverside",
            id="smart-tag",
        ),
        pytest.param(
            '<w:customXml w:element="ward"><w:r><w:t>Ward 4B</w:t></w:r></w:customXml>',
            "Ward 4B",
            id="custom-xml",
        ),
        pytest.param(
            '<w:dir w:val="rtl"><w:r><w:t>Ward 4B</w:t></w:r></w:dir>',
            "Ward 4B",
            id="bidirectional-embedding",
        ),
    ],
)
def test_docx_converter_keeps_text_inside_inline_markup(markup, expected):
    doc = DocxDocument()
    append_markup(doc.add_paragraph(), markup)

    assert convert(doc) == [expected]


def test_docx_converter_keeps_paragraphs_inside_block_custom_xml():
    doc = DocxDocument()
    doc.add_paragraph("Applicants must reside in the county.")
    custom_xml = parse_xml(f"<w:customXml {nsdecls('w')} w:element='eligibility'/>")
    doc.paragraphs[0]._p.addprevious(custom_xml)
    custom_xml.append(doc.paragraphs[0]._p)

    assert convert(doc) == ["Applicants must reside in the county."]


TEXT_BOX_NAMESPACES = (
    'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
    'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
    'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
    'xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape" '
    'xmlns:v="urn:schemas-microsoft-com:vml"'
)


def text_box_content(text: str) -> str:
    return f"<w:txbxContent><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:txbxContent>"


def test_docx_converter_reads_text_boxes_once():
    doc = DocxDocument()
    # Word writes a DrawingML text box and repeats its text in a VML fallback for older readers.
    doc.add_paragraph("Callout anchor.")._p.append(
        parse_xml(
            f"<w:r {TEXT_BOX_NAMESPACES}><mc:AlternateContent>"
            '<mc:Choice Requires="wps"><w:drawing><wp:anchor><a:graphic><a:graphicData>'
            f"<wps:wsp><wps:txbx>{text_box_content('WARNING: check renal function')}</wps:txbx></wps:wsp>"
            "</a:graphicData></a:graphic></wp:anchor></w:drawing></mc:Choice>"
            f"<mc:Fallback><w:pict><v:shape><v:textbox>{text_box_content('WARNING: check renal function')}"
            "</v:textbox></v:shape></w:pict></mc:Fallback>"
            "</mc:AlternateContent></w:r>"
        )
    )
    doc.add_paragraph("Legacy anchor.")._p.append(
        parse_xml(
            f"<w:r {TEXT_BOX_NAMESPACES}><w:pict><v:shape><v:textbox>{text_box_content('Legacy callout')}"
            "</v:textbox></v:shape></w:pict></w:r>"
        )
    )

    assert convert(doc) == ["Callout anchor.\n\nWARNING: check renal function\n\nLegacy anchor.\n\nLegacy callout"]


def test_docx_converter_keeps_nested_tables_and_content_controls_in_cells():
    doc = DocxDocument()
    table = doc.add_table(rows=3, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Drug", "Renal dosing"
    table.cell(1, 0).text = "Vancomycin"
    nested = table.cell(1, 1).add_table(rows=2, cols=2)
    for cell, value in zip(nested._cells, ["CrCl > 50", "15 mg/kg q12h", "CrCl < 50", "15 mg/kg q24h"]):
        cell.text = value
    table.cell(2, 0).text = "Prescriber"
    table.cell(2, 1).text = "Dr. Jane Roe"
    wrap_in_content_control(table.cell(2, 1).paragraphs[0]._p)

    assert convert(doc) == [
        "| Drug | Renal dosing |\n"
        "| --- | --- |\n"
        "| Vancomycin | CrCl > 50 \\| 15 mg/kg q12h<br>CrCl < 50 \\| 15 mg/kg q24h |\n"
        "| Prescriber | Dr. Jane Roe |"
    ]


def test_docx_converter_keeps_table_columns_aligned_across_merged_cells():
    doc = DocxDocument()
    table = doc.add_table(rows=4, cols=3)
    for cell, value in zip(table.rows[0].cells, ["Measure", "Group", "Threshold"]):
        cell.text = value
    table.cell(1, 0).merge(table.cell(2, 0)).text = "Heart rate"
    table.cell(1, 1).text, table.cell(1, 2).text = "Adult", ">100"
    table.cell(2, 1).text, table.cell(2, 2).text = "Child", ">140"
    table.cell(3, 0).merge(table.cell(3, 1)).text = "Respiratory rate"
    table.cell(3, 2).text = ">22"

    assert convert(doc) == [
        "| Measure | Group | Threshold |\n"
        "| --- | --- | --- |\n"
        "| Heart rate | Adult | >100 |\n"
        "| Heart rate | Child | >140 |\n"
        "| Respiratory rate |  | >22 |"
    ]


def test_docx_converter_merges_neighbouring_runs_with_the_same_formatting():
    doc = DocxDocument()
    paragraph = doc.add_paragraph()
    # Word splits a word into runs after an edit inside it, keeping the formatting of each piece.
    paragraph.add_run("Contra").bold = True
    paragraph.add_run("indications").bold = True
    paragraph.add_run(": severe ")
    paragraph.add_run("renal").italic = True
    paragraph.add_run(" impairment. See the ")
    add_hyperlink(paragraph, "dosing ", "https://example.com/dosing")
    add_hyperlink(paragraph, "table", "https://example.com/dosing")
    paragraph.add_run(".")

    assert convert(doc) == [
        "**Contraindications**: severe *renal* impairment. See the [dosing table](https://example.com/dosing)."
    ]


def test_docx_converter_does_not_number_a_paragraph_for_a_list_inside_its_text_box():
    doc = DocxDocument()
    numbered_box_paragraph = (
        "<w:txbxContent><w:p><w:pPr><w:numPr><w:ilvl w:val='0'/><w:numId w:val='1'/></w:numPr></w:pPr>"
        "<w:r><w:t>Check renal function</w:t></w:r></w:p></w:txbxContent>"
    )
    doc.add_paragraph("Callout anchor.")._p.append(
        parse_xml(
            f"<w:r {TEXT_BOX_NAMESPACES}><w:pict><v:shape><v:textbox>{numbered_box_paragraph}"
            "</v:textbox></v:shape></w:pict></w:r>"
        )
    )

    [content] = convert(doc)

    assert content.startswith("Callout anchor.")
    assert "• Check renal function" in content


def test_docx_converter_escapes_a_body_paragraph_that_starts_with_a_hash():
    doc = DocxDocument()
    doc.add_heading("Licensing", level=1)
    doc.add_paragraph("# of seats is counted monthly.")
    doc.add_paragraph("#1 priority is uptime.")

    [content] = convert(doc)
    chunks = MarkdownHeaderSplitterComponent().run(documents=[Document(content=content)])["documents"]

    assert content == "# Licensing\n\n\\# of seats is counted monthly.\n\n#1 priority is uptime."
    assert [chunk.metadata.get("h1") for chunk in chunks] == ["Licensing"]


def test_docx_converter_escapes_a_hash_after_a_soft_line_break():
    doc = DocxDocument()
    paragraph = doc.add_paragraph("Seats")
    paragraph.add_run().add_break()
    paragraph.add_run("# of seats is counted monthly.")

    [content] = convert(doc)

    assert content == "Seats\n\\# of seats is counted monthly."


def test_docx_converter_escapes_a_hash_in_a_single_cell_table():
    doc = DocxDocument()
    doc.add_table(rows=1, cols=1).cell(0, 0).text = "# of seats is counted monthly."

    [content] = convert(doc)

    assert content == "\\# of seats is counted monthly."
