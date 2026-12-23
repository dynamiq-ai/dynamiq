from io import BytesIO
from pathlib import Path

import pytest

from dynamiq import Workflow
from dynamiq.flows import Flow
from dynamiq.nodes.converters.html import HTMLConverter
from dynamiq.nodes.node import NodeDependency
from dynamiq.nodes.utils import Output
from dynamiq.runnables import RunnableStatus


def write_html_to_path(path: Path, content: str) -> str:
    path.write_text(content)
    return str(path)


def write_html_to_bytesio(content: str, filename: str = "file.html") -> BytesIO:
    html_buffer = BytesIO(content.encode("utf-8"))
    html_buffer.name = filename
    return html_buffer


@pytest.fixture
def html_node():
    return HTMLConverter(
        id="html_converter",
        name="Test HTML Converter",
    )


@pytest.fixture
def output_node(html_node):
    return Output(id="output_node", depends=[NodeDependency(html_node)])


@pytest.fixture
def workflow(html_node, output_node):
    return Workflow(
        id="test_workflow",
        flow=Flow(
            nodes=[html_node, output_node],
        ),
        version="1",
    )


@pytest.fixture
def basic_html_content():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Test HTML Document</title>
    </head>
    <body>
        <h1>Hello, World!</h1>
        <p>This is a test paragraph for the HTML converter.</p>
        <ul>
            <li>Item 1</li>
            <li>Item 2</li>
            <li>Item 3</li>
        </ul>
    </body>
    </html>
    """


@pytest.fixture
def basic_html_file_path(tmp_path, basic_html_content):
    test_file = tmp_path / "test.html"
    return write_html_to_path(test_file, basic_html_content)


@pytest.fixture
def basic_html_bytesio(basic_html_content):
    return write_html_to_bytesio(basic_html_content, "test.html")


@pytest.fixture
def complex_html_content():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Complex HTML Document</title>
    </head>
    <body>
        <h1>Complex HTML Test</h1>
        <p>This is a <strong>bold text</strong> and <em>italic text</em> in a paragraph.</p>

        <h2>Code Example</h2>
        <pre><code>def hello_world():
    print("Hello, World!")
        </code></pre>

        <h2>Table Example</h2>
        <table>
            <tr>
                <th>Header 1</th>
                <th>Header 2</th>
            </tr>
            <tr>
                <td>Cell 1</td>
                <td>Cell 2</td>
            </tr>
            <tr>
                <td>Cell 3</td>
                <td>Cell 4</td>
            </tr>
        </table>

        <h2>Link Example</h2>
        <p>Visit <a href="https://example.com">Example Website</a> for more information.</p>

        <blockquote>
            This is a blockquote with some text.
        </blockquote>
    </body>
    </html>
    """


@pytest.fixture
def complex_html_file_path(tmp_path, complex_html_content):
    test_file = tmp_path / "complex.html"
    return write_html_to_path(test_file, complex_html_content)


@pytest.fixture
def complex_html_bytesio(complex_html_content):
    return write_html_to_bytesio(complex_html_content, "complex.html")


@pytest.fixture
def invalid_html_content():
    return b"\x00\x01\x02\x03\x04This is not valid HTML content\xff\xfe"


@pytest.fixture
def invalid_html_file_path(tmp_path, invalid_html_content):
    test_file = tmp_path / "test_file.html"
    test_file.write_bytes(invalid_html_content)
    return str(test_file)


@pytest.fixture
def invalid_html_bytesio(invalid_html_content):
    invalid_buffer = BytesIO(invalid_html_content)
    invalid_buffer.name = "invalid.html"
    return invalid_buffer


@pytest.fixture
def empty_html_file_path(tmp_path):
    empty_file = tmp_path / "empty_file.html"
    empty_file.touch()
    return str(empty_file)


@pytest.fixture
def empty_html_bytesio():
    empty_buffer = BytesIO()
    empty_buffer.name = "empty.html"
    return empty_buffer


@pytest.fixture
def non_existent_html_file(tmp_path):
    return str(tmp_path / "non_existent_file.html")


@pytest.mark.parametrize(
    "input_type,input_fixture",
    [
        ("file_paths", "basic_html_file_path"),
        ("files", "basic_html_bytesio"),
    ],
)
def test_workflow_with_html_converter(request, input_type, input_fixture):
    html_input = request.getfixturevalue(input_fixture)
    wf_html = Workflow(
        flow=Flow(nodes=[HTMLConverter()]),
    )

    input_data = {input_type: [html_input]}
    response = wf_html.run(input_data=input_data)

    assert response.status == RunnableStatus.SUCCESS

    node_id = wf_html.flow.nodes[0].id
    assert "documents" in response.output[node_id]["output"]
    assert len(response.output[node_id]["output"]["documents"]) == 1

    document = response.output[node_id]["output"]["documents"][0]
    assert "Hello, World!" in document["content"]
    assert "This is a test paragraph for the HTML converter" in document["content"]
    assert "Item 1" in document["content"]
    assert "Item 2" in document["content"]
    assert "Item 3" in document["content"]

    expected_source = html_input if input_type == "file_paths" else html_input.name
    assert document["metadata"]["file_path"] == expected_source


@pytest.mark.parametrize(
    "input_type,input_fixture",
    [
        ("file_paths", "complex_html_file_path"),
        ("files", "complex_html_bytesio"),
    ],
)
def test_html_converter_with_complex_content(request, input_type, input_fixture):
    html_input = request.getfixturevalue(input_fixture)
    wf_html = Workflow(
        flow=Flow(nodes=[HTMLConverter()]),
    )

    input_data = {input_type: [html_input]}
    response = wf_html.run(input_data=input_data)

    assert response.status == RunnableStatus.SUCCESS

    node_id = wf_html.flow.nodes[0].id
    assert "documents" in response.output[node_id]["output"]
    assert len(response.output[node_id]["output"]["documents"]) == 1

    document = response.output[node_id]["output"]["documents"][0]
    content = document["content"]
    assert "Complex HTML Test" in content
    assert "bold text" in content
    assert "italic text" in content
    assert "Code Example" in content
    assert "def hello_world()" in content
    assert "Table Example" in content
    assert "Header 1" in content
    assert "Header 2" in content
    assert "Example Website" in content
    assert "https://example.com" in content
    assert "blockquote" in content

    expected_source = html_input if input_type == "file_paths" else html_input.name
    assert document["metadata"]["file_path"] == expected_source


def test_html_converter_with_xml_declaration():
    content = b'<?xml version="1.0" encoding="UTF-8"?><html><body><p>Declared page</p></body></html>'
    html_buffer = BytesIO(content)
    html_buffer.name = "declared.html"

    wf_html = Workflow(flow=Flow(nodes=[HTMLConverter()]))
    response = wf_html.run(input_data={"files": [html_buffer]})

    assert response.status == RunnableStatus.SUCCESS
    node_id = wf_html.flow.nodes[0].id
    document = response.output[node_id]["output"]["documents"][0]
    assert "Declared page" in document["content"]


def test_html_converter_keeps_table_rows_with_th_cells():
    content = (
        b"<html><body><table>"
        b"<tr><th>R1</th><td>1</td></tr><tr><th>R2</th><td>2</td></tr><tr><th>R3</th><td>3</td></tr>"
        b"</table></body></html>"
    )
    html_buffer = BytesIO(content)
    html_buffer.name = "th_rows.html"

    wf_html = Workflow(flow=Flow(nodes=[HTMLConverter()]))
    response = wf_html.run(input_data={"files": [html_buffer]})

    assert response.status == RunnableStatus.SUCCESS
    node_id = wf_html.flow.nodes[0].id
    document = response.output[node_id]["output"]["documents"][0]
    assert "| R1 | 1 |\n| --- | --- |\n| R2 | 2 |\n| R3 | 3 |" in document["content"]


def test_html_converter_header_row_of_th_cells_only():
    content = b"<table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table>"
    html_buffer = BytesIO(content)
    html_buffer.name = "header.html"

    wf_html = Workflow(flow=Flow(nodes=[HTMLConverter()]))
    response = wf_html.run(input_data={"files": [html_buffer]})

    assert response.status == RunnableStatus.SUCCESS
    node_id = wf_html.flow.nodes[0].id
    document = response.output[node_id]["output"]["documents"][0]
    assert "| A | B |\n| --- | --- |\n| 1 | 2 |" in document["content"]


def test_html_converter_header_row_of_th_cells_after_leading_rows():
    content = (
        b"<table><tr></tr><tr><td>Title</td><td></td></tr>"
        b"<tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table>"
    )
    html_buffer = BytesIO(content)
    html_buffer.name = "leading.html"

    wf_html = Workflow(flow=Flow(nodes=[HTMLConverter()]))
    response = wf_html.run(input_data={"files": [html_buffer]})

    assert response.status == RunnableStatus.SUCCESS
    node_id = wf_html.flow.nodes[0].id
    document = response.output[node_id]["output"]["documents"][0]
    assert "| A | B |\n| --- | --- |" in document["content"]
    assert "| Title |  |" in document["content"]
    assert "| 1 | 2 |" in document["content"]


def _convert_html(content: bytes, name: str) -> str:
    html_buffer = BytesIO(content)
    html_buffer.name = name
    wf_html = Workflow(flow=Flow(nodes=[HTMLConverter()]))
    response = wf_html.run(input_data={"files": [html_buffer]})
    assert response.status == RunnableStatus.SUCCESS
    return response.output[wf_html.flow.nodes[0].id]["output"]["documents"][0]["content"]


def test_html_converter_pads_narrow_colspan_header_row():
    content = b"<table><tr><th colspan='2'>Title</th></tr><tr><td>a</td><td>b</td><td>c</td></tr></table>"
    assert "| Title |  |  |\n| --- | --- | --- |\n| a | b | c |" in _convert_html(content, "colspan.html")


def test_html_converter_keeps_the_table_width_when_a_cell_spans_all_columns():
    # colspan="100" is a common way to write "span every column".
    content = (
        b"<table><tr><th>Part</th><th>Qty</th><th>Price</th></tr>"
        b"<tr><td colspan='100'>Fasteners</td></tr><tr><td>Bolt</td><td>4</td><td>0.10</td></tr></table>"
    )

    assert _convert_html(content, "parts.html") == (
        "| Part | Qty | Price |\n| --- | --- | --- |\n| Fasteners |  |  |\n| Bolt | 4 | 0.10 |"
    )


def test_html_converter_drops_a_table_with_only_empty_header_cells():
    content = b"<p>Before</p><table><tr><th></th><th> </th></tr></table><p>After</p>"
    assert _convert_html(content, "empty_table.html") == "Before\n\nAfter"


def test_html_converter_skips_leading_empty_row():
    content = b"<table><tr></tr><tr><td>A</td><td>B</td></tr><tr><td>1</td><td>2</td></tr></table>"
    assert "| A | B |\n| --- | --- |\n| 1 | 2 |" in _convert_html(content, "empty_row.html")


def test_html_converter_with_non_utf8_charset():
    content = '<html><head><meta charset="iso-8859-1"></head><body><p>café</p></body></html>'.encode("iso-8859-1")
    html_buffer = BytesIO(content)
    html_buffer.name = "latin1.html"

    wf_html = Workflow(flow=Flow(nodes=[HTMLConverter()]))
    response = wf_html.run(input_data={"files": [html_buffer]})

    assert response.status == RunnableStatus.SUCCESS
    node_id = wf_html.flow.nodes[0].id
    document = response.output[node_id]["output"]["documents"][0]
    assert "café" in document["content"]


def test_html_converter_with_utf16_charset():
    content = "<html><body><p>UTF-16 page</p></body></html>".encode("utf-16")
    html_buffer = BytesIO(content)
    html_buffer.name = "utf16.html"

    wf_html = Workflow(flow=Flow(nodes=[HTMLConverter()]))
    response = wf_html.run(input_data={"files": [html_buffer]})

    assert response.status == RunnableStatus.SUCCESS
    node_id = wf_html.flow.nodes[0].id
    document = response.output[node_id]["output"]["documents"][0]
    assert "UTF-16 page" in document["content"]


@pytest.mark.parametrize(
    "input_type,input_fixture",
    [
        ("file_paths", "invalid_html_file_path"),
        ("files", "invalid_html_bytesio"),
    ],
)
def test_workflow_with_html_node_failure(request, workflow, html_node, output_node, input_type, input_fixture):
    html_input = request.getfixturevalue(input_fixture)
    input_data = {input_type: [html_input]}

    result = workflow.run(input_data=input_data)

    assert result.status == RunnableStatus.FAILURE

    html_result = result.output[html_node.id]
    assert html_result["status"] == RunnableStatus.FAILURE.value
    assert "error" in html_result

    output_result = result.output[output_node.id]
    assert output_result["status"] == RunnableStatus.SKIP.value


def test_workflow_with_html_node_file_not_found(workflow, html_node, output_node, non_existent_html_file):
    input_data = {"file_paths": [non_existent_html_file]}

    result = workflow.run(input_data=input_data)

    assert result.status == RunnableStatus.FAILURE

    html_result = result.output[html_node.id]
    assert html_result["status"] == RunnableStatus.FAILURE.value
    assert "No files found in the provided paths" in html_result["error"]["message"]

    output_result = result.output[output_node.id]
    assert output_result["status"] == RunnableStatus.SKIP.value


@pytest.mark.parametrize(
    "input_type,input_fixture",
    [
        ("file_paths", "empty_html_file_path"),
        ("files", "empty_html_bytesio"),
    ],
)
def test_workflow_with_html_node_empty_file(request, workflow, html_node, output_node, input_type, input_fixture):
    html_input = request.getfixturevalue(input_fixture)
    input_data = {input_type: [html_input]}

    result = workflow.run(input_data=input_data)

    assert result.status == RunnableStatus.FAILURE

    html_result = result.output[html_node.id]
    assert html_result["status"] == RunnableStatus.FAILURE.value
    assert "error" in html_result
    assert "contains no extractable content" in html_result["error"]["message"]

    output_result = result.output[output_node.id]
    assert output_result["status"] == RunnableStatus.SKIP.value


def test_html_without_text_fails_naming_the_file():
    html_buffer = BytesIO(b'<html><body><div id="root"></div><script>render()</script></body></html>')
    html_buffer.name = "app.html"

    wf_html = Workflow(flow=Flow(nodes=[HTMLConverter()]))
    response = wf_html.run(input_data={"files": [html_buffer]})

    assert response.status == RunnableStatus.FAILURE
    error = response.output[wf_html.flow.nodes[0].id]["error"]["message"]
    assert "'app.html' contains no extractable content" in error


@pytest.mark.parametrize("empty_page", [b"", b"  \n\t ", b"<!-- generated page -->"], ids=["empty", "blank", "comment"])
def test_empty_html_is_skipped_without_losing_the_other_files(empty_page):
    files = []
    for name, body in [
        ("a.html", b"<p>Travel policy</p>"),
        ("empty.html", empty_page),
        ("b.html", b"<p>Expense policy</p>"),
    ]:
        buffer = BytesIO(body)
        buffer.name = name
        files.append(buffer)
    converter = HTMLConverter()
    converter.init_components()

    result = converter.run(input_data={"files": files})

    assert result.status == RunnableStatus.SUCCESS
    assert [document.content for document in result.output["documents"]] == ["Travel policy", "Expense policy"]


def test_html_without_text_is_skipped_without_losing_the_other_files():
    files = []
    for name, body in [
        ("a.html", b"<html><body><p>Travel policy</p></body></html>"),
        ("app.html", b'<html><body><div id="root"></div><script>render()</script></body></html>'),
        ("b.html", b"<html><body><p>Expense policy</p></body></html>"),
    ]:
        buffer = BytesIO(body)
        buffer.name = name
        files.append(buffer)
    converter = HTMLConverter()
    converter.init_components()

    result = converter.run(input_data={"files": files})

    assert result.status == RunnableStatus.SUCCESS
    assert [(document.metadata["file_path"], document.content) for document in result.output["documents"]] == [
        ("a.html", "Travel policy"),
        ("b.html", "Expense policy"),
    ]


@pytest.mark.parametrize(
    ("encoding", "text"),
    [("utf-8", "Policy — the state’s café, ¥1,200 or €9"), ("cp1252", "Politique — l’état du café, €9")],
)
def test_html_without_charset_declaration_keeps_non_ascii_text(encoding, text):
    content = f"<html><head><title>T</title></head><body><p>{text}</p></body></html>".encode(encoding)

    assert text in _convert_html(content, "undeclared.html")


@pytest.mark.parametrize(
    "markup",
    [
        '<script>var tag = "<meta charset";</script>',
        "<!-- <meta charset=utf-8> -->",
        "</head><body><pre>&lt;meta charset</pre><code><meta charset</code>",
    ],
    ids=["script", "comment", "body"],
)
def test_html_charset_text_outside_the_head_markup_is_not_a_declaration(markup):
    content = f"<html><head><title>T</title>{markup}</head><body><p>café</p></body></html>".encode()

    assert "café" in _convert_html(content, "undeclared.html")


def test_html_charset_declared_late_in_the_head_is_honoured():
    head = "<style>" + "p { margin: 0 }\n" * 100 + "</style>"
    content = f'<html><head>{head}<meta charset="iso-8859-1"></head><body><p>café</p></body></html>'.encode(
        "iso-8859-1"
    )

    assert "café" in _convert_html(content, "late_charset.html")


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (
            b"<div><span>Effective</span> <span>2024-05-01</span> <strong>Policy</strong> <em>HR-12</em></div>",
            "Effective 2024-05-01 **Policy** *HR-12*",
        ),
        (b"<div><span>Deductible</span>\n  <span>$500</span></div>", "Deductible $500"),
        (b"<div>Line one<br>Line two</div>", "Line one\nLine two"),
        (b"<div>Mc<b>Donald</b> farm</div>", "Mc**Donald** farm"),
        (b"<dl><dt>Deductible</dt><dd>$500</dd><dt>Copay</dt><dd>$20</dd></dl>", "Deductible\n\n$500\n\nCopay\n\n$20"),
        (b"<section>Members</section><article>keep rates</article>", "Members\n\nkeep rates"),
    ],
)
def test_html_converter_keeps_word_boundaries_between_elements(content, expected):
    assert _convert_html(content, "words.html") == expected


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (b"<menu><li>Copy</li><li>Paste</li></menu>", "* Copy\n* Paste"),
        (b"<nav><li>Home</li><li>About</li></nav>", "* Home\n\n* About"),
        (b"<div><li>Plans<ul><li>Gold</li></ul></li>Contact us</div>", "* Plans\n  * Gold\n\nContact us"),
        (b"<ol><li>Open<menu><li>File</li></menu></li><li>Save</li></ol>", "1. Open\n  * File\n\n2. Save"),
    ],
    ids=["menu", "nav", "nested", "menu_in_ol"],
)
def test_html_converter_converts_list_items_outside_ul_and_ol(content, expected):
    assert _convert_html(content, "items.html") == expected


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (b"<p>Hello<!-- draft --> world<script>track('x')</script><style>p {}</style></p>", "Hello world"),
        (b"<ul><li>Gold<!-- draft --> plan<script>track('x')</script></li></ul>", "* Gold plan"),
    ],
    ids=["paragraph", "list_item"],
)
def test_html_converter_drops_comments_scripts_and_styles_inside_text(content, expected):
    assert _convert_html(content, "hidden.html") == expected


def test_html_converter_keeps_table_cell_boundaries_and_columns():
    content = (
        b"<table><tr><th>Plan</th><th>Coverage</th><th>Notes</th></tr>"
        b"<tr><td>Gold</td><td>90%</td><td>In network<br>Out of network</td></tr>"
        b"<tr><td>Silver | Basic</td><td>70%</td><td><p>Para A.</p><p>Para B.</p></td></tr>"
        b"<tr><td colspan='2'>Bronze</td><td>Mc<b>Donald</b> plan</td></tr></table>"
    )

    assert _convert_html(content, "table.html") == (
        "| Plan | Coverage | Notes |\n"
        "| --- | --- | --- |\n"
        "| Gold | 90% | In network Out of network |\n"
        "| Silver \\| Basic | 70% | Para A. Para B. |\n"
        "| Bronze |  | McDonald plan |"
    )
