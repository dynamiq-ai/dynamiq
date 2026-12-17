from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image as PILImage
from pptx import Presentation
from pptx.util import Inches

from dynamiq import Workflow
from dynamiq.flows import Flow
from dynamiq.nodes.converters.pptx import PPTXFileConverter, PPTXFileConverterInputSchema
from dynamiq.nodes.node import NodeDependency
from dynamiq.nodes.utils import Output
from dynamiq.runnables import RunnableResult, RunnableStatus
from dynamiq.types import Document, DocumentCreationMode


def write_presentation_to_path(path: Path, presentation: Presentation) -> str:
    presentation.save(path)
    return str(path)


def write_presentation_to_bytesio(presentation: Presentation, filename: str = "file.pptx") -> BytesIO:
    buffer = BytesIO()
    presentation.save(buffer)
    buffer.seek(0)
    buffer.name = filename
    return buffer


def create_pptx_with_content(content: str) -> tuple[Presentation, str]:
    prs = Presentation()
    title_slide_layout = prs.slide_layouts[0]
    slide = prs.slides.add_slide(title_slide_layout)
    title = slide.shapes.title
    title.text = content
    return prs, content


def create_empty_pptx() -> Presentation:
    return Presentation()


@pytest.fixture
def pptx_converter():
    return PPTXFileConverter(
        id="pptx_converter",
        name="Test PPTX Converter",
    )


@pytest.fixture
def output_node(pptx_converter):
    return Output(id="output_node", depends=[NodeDependency(pptx_converter)])


@pytest.fixture
def workflow_with_pptx_converter_and_output(pptx_converter, output_node):
    return Workflow(
        id="test_workflow",
        flow=Flow(
            nodes=[pptx_converter, output_node],
        ),
        version="1",
    )


@pytest.fixture
def valid_pptx_content():
    return "Hello, World!"


@pytest.fixture
def valid_pptx_presentation(valid_pptx_content):
    return create_pptx_with_content(valid_pptx_content)


@pytest.fixture
def valid_pptx_file_path(tmp_path, valid_pptx_presentation):
    prs, content = valid_pptx_presentation
    file_path = tmp_path / "valid.pptx"
    return write_presentation_to_path(file_path, prs), content


@pytest.fixture
def valid_pptx_bytesio(valid_pptx_presentation):
    prs, content = valid_pptx_presentation
    file = write_presentation_to_bytesio(prs, "valid.pptx")
    return file, content


@pytest.fixture
def empty_pptx_presentation_obj():
    return create_empty_pptx()


@pytest.fixture
def empty_pptx_presentation_file_path(tmp_path, empty_pptx_presentation_obj):
    file_path = tmp_path / "empty_presentation.pptx"
    return write_presentation_to_path(file_path, empty_pptx_presentation_obj)


@pytest.fixture
def empty_pptx_presentation_bytesio(empty_pptx_presentation_obj):
    return write_presentation_to_bytesio(empty_pptx_presentation_obj, "empty_presentation.pptx")


@pytest.fixture
def empty_pptx_file(tmp_path):
    empty_file_path = tmp_path / "empty.pptx"
    empty_file_path.touch()
    return str(empty_file_path)


@pytest.fixture
def invalid_pptx_content():
    return b"This is not a valid PPTX file content"


@pytest.fixture
def invalid_pptx_file_path(tmp_path, invalid_pptx_content):
    invalid_file = tmp_path / "invalid.pptx"
    invalid_file.write_bytes(invalid_pptx_content)
    return str(invalid_file)


@pytest.fixture
def invalid_pptx_bytesio(invalid_pptx_content):
    file = BytesIO(invalid_pptx_content)
    file.name = "invalid.pptx"
    return file


@pytest.fixture
def unsupported_content():
    return b"This is not a PPTX file, just plain text"


@pytest.fixture
def unsupported_file_path(tmp_path, unsupported_content):
    text_file = tmp_path / "text.txt"
    text_file.write_bytes(unsupported_content)
    return str(text_file)


@pytest.fixture
def unsupported_bytesio(unsupported_content):
    wrong_file = BytesIO(unsupported_content)
    wrong_file.name = "text.txt"
    return wrong_file


@pytest.fixture
def non_existent_pptx_file(tmp_path):
    return str(tmp_path / "non_existent_file.pptx")


@pytest.mark.parametrize(
    "input_type,input_fixture",
    [
        ("file_paths", "valid_pptx_file_path"),
        ("files", "valid_pptx_bytesio"),
    ],
)
def test_workflow_with_pptx_converter(request, input_type, input_fixture):
    file_or_path, content = request.getfixturevalue(input_fixture)
    pptx_converter = PPTXFileConverter()
    wf_pptx = Workflow(flow=Flow(nodes=[pptx_converter]))
    input_data = {input_type: [file_or_path]}

    response = wf_pptx.run(input_data=input_data)
    document_id = response.output[next(iter(response.output))]["output"]["documents"][0]["id"]

    expected_file_path = file_or_path if input_type == "file_paths" else file_or_path.name

    pptx_converter_expected_result = RunnableResult(
        status=RunnableStatus.SUCCESS,
        input=dict(PPTXFileConverterInputSchema(**input_data)),
        output={
            "documents": [
                Document(
                    id=document_id,
                    content=content,
                    metadata={"file_path": expected_file_path},
                )
            ]
        },
    ).to_dict(skip_format_types={BytesIO, bytes})

    expected_output = {pptx_converter.id: pptx_converter_expected_result}
    assert response == RunnableResult(status=RunnableStatus.SUCCESS, input=input_data, output=expected_output)


def test_pptx_one_doc_per_page_adds_page_number_metadata():
    presentation, _ = create_pptx_with_content("First slide")
    slide = presentation.slides.add_slide(presentation.slide_layouts[0])
    slide.shapes.title.text = "Second slide"
    file = write_presentation_to_bytesio(presentation, "slides.pptx")
    converter = PPTXFileConverter(document_creation_mode=DocumentCreationMode.ONE_DOC_PER_PAGE)
    converter.init_components()

    result = converter.run(input_data={"files": [file]})

    assert result.status == RunnableStatus.SUCCESS
    documents = result.output["documents"]
    assert [document.metadata["page_number"] for document in documents] == [1, 2]
    assert all(document.metadata["file_path"] == "slides.pptx" for document in documents)
    assert all("source" not in document.metadata for document in documents)


def test_pptx_includes_tables_and_grouped_shapes():
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    table = slide.shapes.add_table(2, 2, Inches(1), Inches(1), Inches(4), Inches(1)).table
    for row, values in zip(table.rows, [["City", "Bags sold"], ["Lima", "4,210"]]):
        for cell, value in zip(row.cells, values):
            cell.text = value
    group = slide.shapes.add_group_shape()
    group.shapes.add_textbox(Inches(1), Inches(3), Inches(4), Inches(1)).text_frame.text = "Grouped note"
    converter = PPTXFileConverter()
    converter.init_components()

    result = converter.run(input_data={"files": [write_presentation_to_bytesio(presentation)]})

    assert result.status == RunnableStatus.SUCCESS
    assert (
        result.output["documents"][0].content == "| City | Bags sold |\n| --- | --- |\n| Lima | 4,210 |\nGrouped note"
    )


@pytest.mark.parametrize(
    "input_type,input_fixture",
    [
        ("file_paths", "invalid_pptx_file_path"),
        ("files", "invalid_pptx_bytesio"),
    ],
)
def test_workflow_with_pptx_converter_parsing_error(
    request, workflow_with_pptx_converter_and_output, pptx_converter, output_node, input_type, input_fixture
):
    invalid_input = request.getfixturevalue(input_fixture)
    input_data = {input_type: [invalid_input]}

    response = workflow_with_pptx_converter_and_output.run(input_data=input_data)

    assert response.status == RunnableStatus.FAILURE
    assert response.output[pptx_converter.id]["status"] == RunnableStatus.FAILURE.value
    assert "error" in response.output[pptx_converter.id]
    assert response.output[output_node.id]["status"] == RunnableStatus.SKIP.value


def test_workflow_with_pptx_converter_file_not_found(
    workflow_with_pptx_converter_and_output, pptx_converter, output_node, non_existent_pptx_file
):
    input_data = {"file_paths": [non_existent_pptx_file]}

    response = workflow_with_pptx_converter_and_output.run(input_data=input_data)

    assert response.status == RunnableStatus.FAILURE
    assert response.output[pptx_converter.id]["status"] == RunnableStatus.FAILURE.value
    assert "No files found in the provided paths" in response.output[pptx_converter.id]["error"]["message"]
    assert response.output[output_node.id]["status"] == RunnableStatus.SKIP.value


def test_workflow_with_pptx_converter_empty_file(
    workflow_with_pptx_converter_and_output, pptx_converter, output_node, empty_pptx_file
):
    input_data = {"file_paths": [empty_pptx_file]}

    response = workflow_with_pptx_converter_and_output.run(input_data=input_data)

    assert response.status == RunnableStatus.FAILURE
    assert response.output[pptx_converter.id]["status"] == RunnableStatus.FAILURE.value
    assert "error" in response.output[pptx_converter.id]
    assert response.output[output_node.id]["status"] == RunnableStatus.SKIP.value


@pytest.mark.parametrize(
    "input_type,input_fixture",
    [
        ("file_paths", "empty_pptx_presentation_file_path"),
        ("files", "empty_pptx_presentation_bytesio"),
    ],
)
def test_workflow_with_pptx_converter_empty_presentation(
    request, workflow_with_pptx_converter_and_output, pptx_converter, output_node, input_type, input_fixture
):
    empty_pptx = request.getfixturevalue(input_fixture)
    input_data = {input_type: [empty_pptx]}
    response = workflow_with_pptx_converter_and_output.run(input_data=input_data)

    assert response.status == RunnableStatus.FAILURE
    assert response.output[pptx_converter.id]["status"] == RunnableStatus.FAILURE.value
    assert "empty_presentation.pptx' contains no extractable text" in (
        response.output[pptx_converter.id]["error"]["message"]
    )
    assert response.output[output_node.id]["status"] == RunnableStatus.SKIP.value


def create_picture_slide(presentation: Presentation) -> None:
    image = BytesIO()
    PILImage.new("RGB", (64, 64), "gray").save(image, format="PNG")
    image.seek(0)
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    slide.shapes.add_picture(image, Inches(1), Inches(1))


@pytest.mark.parametrize(
    "document_creation_mode", [DocumentCreationMode.ONE_DOC_PER_FILE, DocumentCreationMode.ONE_DOC_PER_PAGE]
)
def test_pptx_with_only_pictures_fails_naming_the_file(document_creation_mode):
    presentation = Presentation()
    create_picture_slide(presentation)
    converter = PPTXFileConverter(document_creation_mode=document_creation_mode)
    converter.init_components()

    result = converter.run(input_data={"files": [write_presentation_to_bytesio(presentation, "scanned_deck.pptx")]})

    assert result.status == RunnableStatus.FAILURE
    assert "'scanned_deck.pptx' contains no extractable text" in result.error.message


@pytest.mark.parametrize(
    "document_creation_mode", [DocumentCreationMode.ONE_DOC_PER_FILE, DocumentCreationMode.ONE_DOC_PER_PAGE]
)
def test_pptx_with_only_pictures_is_skipped_without_losing_the_other_files(document_creation_mode):
    pictures_only = Presentation()
    create_picture_slide(pictures_only)
    files = [
        write_presentation_to_bytesio(create_pptx_with_content("Quarterly revenue")[0], "a.pptx"),
        write_presentation_to_bytesio(pictures_only, "photos_only.pptx"),
        write_presentation_to_bytesio(create_pptx_with_content("Hiring plan")[0], "b.pptx"),
    ]
    converter = PPTXFileConverter(document_creation_mode=document_creation_mode)
    converter.init_components()

    result = converter.run(input_data={"files": files})

    assert result.status == RunnableStatus.SUCCESS
    assert [(document.metadata["file_path"], document.content) for document in result.output["documents"]] == [
        ("a.pptx", "Quarterly revenue"),
        ("b.pptx", "Hiring plan"),
    ]


def test_pptx_one_doc_per_page_skips_slides_without_text():
    presentation, _ = create_pptx_with_content("First slide")
    create_picture_slide(presentation)
    slide = presentation.slides.add_slide(presentation.slide_layouts[0])
    slide.shapes.title.text = "Third slide"
    converter = PPTXFileConverter(document_creation_mode=DocumentCreationMode.ONE_DOC_PER_PAGE)
    converter.init_components()

    result = converter.run(input_data={"files": [write_presentation_to_bytesio(presentation, "slides.pptx")]})

    assert result.status == RunnableStatus.SUCCESS
    assert [(document.metadata["page_number"], document.content) for document in result.output["documents"]] == [
        (1, "First slide"),
        (3, "Third slide"),
    ]


@pytest.mark.parametrize(
    "input_type,input_fixture",
    [
        ("file_paths", "unsupported_file_path"),
        ("files", "unsupported_bytesio"),
    ],
)
def test_workflow_with_pptx_converter_unsupported_file(
    request, workflow_with_pptx_converter_and_output, pptx_converter, output_node, input_type, input_fixture
):
    unsupported = request.getfixturevalue(input_fixture)
    input_data = {input_type: [unsupported]}

    response = workflow_with_pptx_converter_and_output.run(input_data=input_data)

    assert response.status == RunnableStatus.FAILURE
    assert response.output[pptx_converter.id]["status"] == RunnableStatus.FAILURE.value
    assert "error" in response.output[pptx_converter.id]
    assert response.output[output_node.id]["status"] == RunnableStatus.SKIP.value
