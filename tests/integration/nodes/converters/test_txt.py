from io import BytesIO
from pathlib import Path

import pytest

from dynamiq import Workflow
from dynamiq.flows import Flow
from dynamiq.nodes.converters.text import TextFileConverter
from dynamiq.nodes.node import NodeDependency
from dynamiq.nodes.utils import Output
from dynamiq.runnables import RunnableStatus


def write_txt_to_path(path: Path, content: str) -> str:
    path.write_text(content)
    return str(path)


def write_txt_to_bytesio(content: str, filename: str = "file.txt") -> BytesIO:
    txt_buffer = BytesIO(content.encode("utf-8"))
    txt_buffer.name = filename
    return txt_buffer


@pytest.fixture
def txt_node():
    return TextFileConverter(
        id="txt_converter",
        name="Test TXT Converter",
    )


@pytest.fixture
def output_node(txt_node):
    return Output(id="output_node", depends=[NodeDependency(txt_node)])


@pytest.fixture
def workflow(txt_node, output_node):
    return Workflow(
        id="test_workflow",
        flow=Flow(
            nodes=[txt_node, output_node],
        ),
        version="1",
    )


@pytest.fixture
def basic_txt_content():
    return """
    Hello, World!
    This is a test paragraph for the TextFileConverter.
    Item 1
    Item 2
    Item 3
    """


@pytest.fixture
def basic_txt_file_path(tmp_path, basic_txt_content):
    test_file = tmp_path / "test.txt"
    return write_txt_to_path(test_file, basic_txt_content)


@pytest.fixture
def basic_txt_bytesio(basic_txt_content):
    return write_txt_to_bytesio(basic_txt_content, "test.txt")


@pytest.fixture
def non_existent_txt_file(tmp_path):
    return str(tmp_path / "non_existent_file.txt")


@pytest.mark.parametrize(
    "input_type,input_fixture",
    [
        ("file_paths", "basic_txt_file_path"),
        ("files", "basic_txt_bytesio"),
    ],
)
def test_workflow_with_txt_converter(request, input_type, input_fixture):
    txt_input = request.getfixturevalue(input_fixture)
    wf_txt = Workflow(
        flow=Flow(nodes=[TextFileConverter()]),
    )

    input_data = {input_type: [txt_input]}
    response = wf_txt.run(input_data=input_data)

    assert response.status == RunnableStatus.SUCCESS

    node_id = wf_txt.flow.nodes[0].id
    assert "documents" in response.output[node_id]["output"]
    assert len(response.output[node_id]["output"]["documents"]) == 1

    document = response.output[node_id]["output"]["documents"][0]
    assert "Hello, World!" in document["content"]
    assert "This is a test paragraph for the TextFileConverter" in document["content"]
    assert "Item 1" in document["content"]
    assert "Item 2" in document["content"]
    assert "Item 3" in document["content"]

    expected_source = txt_input if input_type == "file_paths" else txt_input.name
    assert document["metadata"]["file_path"] == expected_source


def test_workflow_with_txt_node_file_not_found(workflow, txt_node, output_node, non_existent_txt_file):
    input_data = {"file_paths": [non_existent_txt_file]}

    result = workflow.run(input_data=input_data)

    assert result.status == RunnableStatus.FAILURE

    txt_result = result.output[txt_node.id]
    assert txt_result["status"] == RunnableStatus.FAILURE.value
    assert "No files found in the provided paths" in txt_result["error"]["message"]

    output_result = result.output[output_node.id]
    assert output_result["status"] == RunnableStatus.SKIP.value


def test_workflow_with_txt_converter_keeps_metadata_aligned_with_files(tmp_path):
    letters = "abcdefgh"
    paths = [write_txt_to_path(tmp_path / f"{letter}.txt", f"content-{letter}") for letter in letters]
    wf_txt = Workflow(flow=Flow(nodes=[TextFileConverter()]))

    response = wf_txt.run(input_data={"file_paths": paths, "metadata": [{"i": letter} for letter in letters]})

    assert response.status == RunnableStatus.SUCCESS
    documents = response.output[wf_txt.flow.nodes[0].id]["output"]["documents"]
    assert [(doc["content"], doc["metadata"]["i"]) for doc in documents] == [
        (f"content-{letter}", letter) for letter in letters
    ]


def test_workflow_with_txt_converter_dedups_repeated_paths(tmp_path):
    path_a = write_txt_to_path(tmp_path / "a.txt", "content-a")
    path_b = write_txt_to_path(tmp_path / "b.txt", "content-b")
    wf_txt = Workflow(flow=Flow(nodes=[TextFileConverter()]))

    response = wf_txt.run(input_data={"file_paths": [path_b, path_a, path_b], "metadata": {"tag": "x"}})

    assert response.status == RunnableStatus.SUCCESS
    documents = response.output[wf_txt.flow.nodes[0].id]["output"]["documents"]
    assert [doc["content"] for doc in documents] == ["content-b", "content-a"]


def _convert_text(content: bytes, name: str) -> str:
    text_buffer = BytesIO(content)
    text_buffer.name = name
    converter = TextFileConverter()
    converter.init_components()
    result = converter.run(input_data={"files": [text_buffer]})
    assert result.status == RunnableStatus.SUCCESS
    return result.output["documents"][0].content


@pytest.mark.parametrize(
    "text",
    [
        "Objet : réunion du comité. Le directeur général a présenté les résultats de l'exercice. "
        "Les dépenses ont augmenté de 3 % ; la trésorerie reste élevée. Prochaine réunion à Besançon.\n" * 5,
        "Asunto: revisión del presupuesto. La señora Núñez aprobó la ampliación del año fiscal.\n" * 5,
        "Name,City\nJosé Núñez,Zürich\n",
    ],
)
def test_txt_converter_decodes_windows_1252_text(text):
    assert _convert_text(text.encode("cp1252"), "memo.txt") == text.strip()


def test_txt_converter_decodes_windows_1252_text_that_ends_in_its_only_accent():
    # A last byte such as 0xE9 also starts a UTF-8 character, but a whole file cannot end inside one.
    assert _convert_text("Rendez-vous au café".encode("cp1252"), "memo.txt") == "Rendez-vous au café"


@pytest.mark.parametrize(
    ("encoding", "text"),
    [
        ("cp1254", "Bir gün İstanbul'da, ağır yağmur yağıyordu ve şehir ışıklarla doluydu."),
        ("cp1257", "Įmonės pajamos per metus padidėjo dvylika procentų, o išlaidos sumažėjo."),
    ],
    ids=["turkish", "lithuanian"],
)
def test_txt_converter_keeps_the_code_page_detected_from_the_texts_language(encoding, text):
    assert _convert_text(text.encode(encoding), "memo.txt") == text


def test_txt_converter_decodes_utf8_that_charset_detection_misreads():
    assert _convert_text("© 2024 Acme™".encode(), "notice.txt") == "© 2024 Acme™"


def test_txt_converter_drops_the_utf8_byte_order_mark():
    content = _convert_text(b"\xef\xbb\xbf# Discharge Summary\n\nPatient stable.", "summary.md")

    assert content == "# Discharge Summary\n\nPatient stable."


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("Name,City\nAnna,Oslo\nBjorn,Bergen".encode("utf-16-le"), "Name,City\nAnna,Oslo\nBjorn,Bergen"),
        ("Name,City\nAnna,Oslo\nBjørn,Bergen".encode("utf-16-be"), "Name,City\nAnna,Oslo\nBjørn,Bergen"),
        ("Name,City\nAnna,\x00Oslo\nBjørn,Bergen".encode(), "Name,City\nAnna,Oslo\nBjørn,Bergen"),
    ],
    ids=["ascii-utf-16-le-without-bom", "utf-16-be-without-bom", "utf-8-with-nul"],
)
def test_txt_converter_emits_no_nul_characters(content, expected):
    assert _convert_text(content, "people.txt") == expected


def test_txt_without_text_is_skipped_without_losing_the_other_files():
    files = [
        write_txt_to_bytesio("Travel policy", "a.txt"),
        write_txt_to_bytesio(" \n\t\n", "blank.txt"),
        write_txt_to_bytesio("Expense policy", "b.txt"),
    ]
    converter = TextFileConverter()
    converter.init_components()

    result = converter.run(input_data={"files": files})

    assert result.status == RunnableStatus.SUCCESS
    assert [(document.metadata["file_path"], document.content) for document in result.output["documents"]] == [
        ("a.txt", "Travel policy"),
        ("b.txt", "Expense policy"),
    ]
