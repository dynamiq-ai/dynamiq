from dynamiq.components.splitters.markdown_header import MarkdownHeaderSplitterComponent
from dynamiq.nodes.splitters.markdown_header import MarkdownHeaderSplitter
from dynamiq.types import Document


def test_markdown_header_splitter_carries_header_path():
    splitter = MarkdownHeaderSplitter()
    splitter.init_components()
    text = "# Title\nIntro line.\n## Subtitle\nBody A.\n## Other\nBody B."
    chunks = splitter.execute(splitter.input_schema(documents=[Document(content=text)]))["documents"]
    assert len(chunks) == 3
    assert chunks[0].metadata["h1"] == "Title"
    assert chunks[1].metadata["h2"] == "Subtitle"
    assert chunks[2].metadata["h2"] == "Other"


def test_markdown_header_splitter_keeps_headers_when_requested():
    splitter = MarkdownHeaderSplitter(strip_headers=False)
    splitter.init_components()
    chunks = splitter.execute(splitter.input_schema(documents=[Document(content="# Title\nbody")]))["documents"]
    assert any("# Title" in chunk.content for chunk in chunks)


def test_markdown_header_splitter_ignores_headers_inside_code_fence():
    splitter = MarkdownHeaderSplitter()
    splitter.init_components()
    text = "# Real\nbefore\n```\n# Fake\n```\nafter"
    chunks = splitter.execute(splitter.input_schema(documents=[Document(content=text)]))["documents"]
    assert len(chunks) == 1
    assert chunks[0].metadata["h1"] == "Real"
    assert "# Fake" in chunks[0].content


def test_markdown_header_splitter_does_not_close_fences_with_info_strings():
    splitter = MarkdownHeaderSplitter()
    splitter.init_components()
    text = "# Real\nbefore\n````markdown\n```python\n# Fake A\n```\n````python\n# Fake B\n````\nafter"

    chunks = splitter.execute(splitter.input_schema(documents=[Document(content=text)]))["documents"]

    assert len(chunks) == 1
    assert chunks[0].metadata["h1"] == "Real"
    assert "# Fake B" in chunks[0].content


def test_markdown_header_splitter_ignores_headers_inside_indented_code_block():
    splitter = MarkdownHeaderSplitter()
    splitter.init_components()
    text = (
        "# Setup\nInstall it:\n\n"
        "    pip install tool\n    # then check the version\n    tool --version\n"
        "## Usage\nRun it."
    )

    chunks = splitter.execute(splitter.input_schema(documents=[Document(content=text)]))["documents"]

    assert len(chunks) == 2
    assert chunks[0].metadata["h1"] == "Setup"
    assert "    # then check the version\n    tool --version" in chunks[0].content
    assert chunks[1].metadata == {"source_id": chunks[1].metadata["source_id"], "h1": "Setup", "h2": "Usage"}


def test_markdown_header_splitter_allows_up_to_three_spaces_before_a_header():
    splitter = MarkdownHeaderSplitter(strip_headers=True)
    splitter.init_components()
    text = "   # Title\nbody"

    chunks = splitter.execute(splitter.input_schema(documents=[Document(content=text)]))["documents"]

    assert len(chunks) == 1
    assert chunks[0].metadata["h1"] == "Title"
    assert chunks[0].content == "body"


def test_markdown_header_splitter_drops_closing_hashes_from_header_text():
    splitter = MarkdownHeaderSplitter(strip_headers=True)
    splitter.init_components()
    text = "# Guide #\nintro\n## Usage ##   \nRun it.\n### C# ###\nnotes\n#### Tips#\nmore"

    chunks = splitter.execute(splitter.input_schema(documents=[Document(content=text)]))["documents"]

    assert [chunk.content for chunk in chunks] == ["intro", "Run it.", "notes", "more"]
    assert chunks[1].metadata["h2"] == "Usage"
    assert chunks[2].metadata["h3"] == "C#"
    assert chunks[3].metadata["h1"] == "Guide"
    assert chunks[3].metadata["h4"] == "Tips#"


def test_markdown_header_splitter_header_of_only_closing_hashes_is_empty():
    splitter = MarkdownHeaderSplitter(strip_headers=True)
    splitter.init_components()
    text = "# Guide\nintro\n### ###\nnotes\n##\tUsage\t##\nRun it."

    chunks = splitter.execute(splitter.input_schema(documents=[Document(content=text)]))["documents"]

    assert [chunk.content for chunk in chunks] == ["intro", "notes", "Run it."]
    assert chunks[1].metadata["h3"] == ""
    assert chunks[2].metadata["h2"] == "Usage"


def test_markdown_header_splitter_accepts_tab_after_header_marker():
    splitter = MarkdownHeaderSplitter(strip_headers=True)
    splitter.init_components()
    text = "# Guide\nintro\n##\tUsage\nRun it."

    chunks = splitter.execute(splitter.input_schema(documents=[Document(content=text)]))["documents"]

    assert [chunk.content for chunk in chunks] == ["intro", "Run it."]
    assert chunks[1].metadata["h1"] == "Guide"
    assert chunks[1].metadata["h2"] == "Usage"


def test_markdown_header_splitter_uses_component_default_headers():
    splitter = MarkdownHeaderSplitter()

    assert splitter.headers_to_split_on == MarkdownHeaderSplitterComponent.DEFAULT_HEADERS_TO_SPLIT_ON


def test_markdown_header_splitter_keeps_headings_in_chunks_by_default():
    # Two sections with the same body differ only by their headings, so the headings must reach the embedded text.
    text = "# Reset password\nOpen Settings and choose Security.\n# Delete account\nOpen Settings and choose Security."
    splitter = MarkdownHeaderSplitter()
    splitter.init_components()

    chunks = splitter.execute(splitter.input_schema(documents=[Document(content=text)]))["documents"]

    assert [chunk.content for chunk in chunks] == [
        "# Reset password\nOpen Settings and choose Security.",
        "# Delete account\nOpen Settings and choose Security.",
    ]
    assert [chunk.metadata["h1"] for chunk in chunks] == ["Reset password", "Delete account"]


def test_markdown_header_splitter_keeps_each_line_in_document_order():
    splitter = MarkdownHeaderSplitter(return_each_line=True)
    splitter.init_components()
    text = "intro\n# H1\nl1\nl2\n## H2\nl3"

    chunks = splitter.execute(splitter.input_schema(documents=[Document(content=text)]))["documents"]

    assert [chunk.content for chunk in chunks] == ["intro", "# H1", "l1", "l2", "## H2", "l3"]
    assert chunks[5].metadata["h2"] == "H2"


def test_markdown_header_splitter_keeps_blank_lines_inside_a_code_fence():
    splitter = MarkdownHeaderSplitter()
    splitter.init_components()
    text = "# Title\n\n```python\ndef f():\n\n    return 1\n```\n"

    chunks = splitter.execute(splitter.input_schema(documents=[Document(content=text)]))["documents"]

    assert len(chunks) == 1
    assert "def f():\n\n    return 1" in chunks[0].content


def test_markdown_header_splitter_keeps_blank_lines_in_an_indented_block_inside_a_fence():
    splitter = MarkdownHeaderSplitter()
    splitter.init_components()
    text = "# Title\n\n~~~\nline one\n\n\nline two\n~~~\nafter\n"

    chunks = splitter.execute(splitter.input_schema(documents=[Document(content=text)]))["documents"]

    assert len(chunks) == 1
    assert "line one\n\n\nline two" in chunks[0].content
    # A blank line outside the fence still separates nothing: prose lines stay joined as before.
    assert chunks[0].content.endswith("~~~\nafter")
