import json

import pytest

from dynamiq import Workflow
from dynamiq.components.splitters.auto import (
    AutoSplitterRule,
    AutoSplitterStrategy,
    _default_rules,
    _repair_flattened_markdown,
)
from dynamiq.flows import Flow
from dynamiq.nodes.converters import TextFileConverter
from dynamiq.nodes.node import NodeDependency
from dynamiq.nodes.splitters import AutoSplitter
from dynamiq.runnables import RunnableStatus
from dynamiq.types import Document


def test_auto_splitter_routes_markdown_by_extension():
    splitter = AutoSplitter()
    splitter.init_components()
    document = Document(
        content="# Title\nIntro\n## Details\nBody",
        metadata={"file_path": "notes.md"},
    )

    chunks = splitter.execute(splitter.input_schema(documents=[document]))["documents"]

    assert len(chunks) == 2
    assert chunks[0].metadata["h1"] == "Title"
    assert chunks[1].metadata["h2"] == "Details"
    assert all(chunk.metadata["source_id"] == document.id for chunk in chunks)
    assert all(chunk.metadata["splitter_strategy"] == "markdown_header" for chunk in chunks)


def test_auto_splitter_repairs_flattened_markdown_headings_before_splitting():
    content = "Navigation text # Article title Answer text ## Details More information"
    splitter = AutoSplitter(markdown_strip_headers=False)
    splitter.init_components()
    document = Document(content=content, metadata={"file_path": "article.md"})

    chunks = splitter.execute(splitter.input_schema(documents=[document]))["documents"]

    assert [chunk.content for chunk in chunks] == [
        "Navigation text",
        "# Article title Answer text",
        "## Details More information",
    ]
    assert chunks[1].metadata["h1"] == "Article title Answer text"
    assert chunks[2].metadata["h2"] == "Details More information"
    assert all(chunk.metadata["content_normalization"] == "flattened_markdown" for chunk in chunks)
    assert all(chunk.metadata["content_normalization_length_preserving"] is True for chunk in chunks)


def test_flattened_markdown_repair_is_length_preserving_and_skips_structured_documents():
    flattened = "Introduction #### Section Body ##### Feature detail"
    repaired = _repair_flattened_markdown(flattened)

    assert repaired == "Introduction\n#### Section Body ##### Feature detail"
    assert len(repaired) == len(flattened)

    structured = "# First\nBody\nInline text ## not a heading"
    assert _repair_flattened_markdown(structured) == structured


def test_auto_splitter_infers_flattened_markdown_without_file_metadata():
    splitter = AutoSplitter(markdown_strip_headers=False)
    splitter.init_components()
    document = Document(content="Preamble ## First section Body ### Second section More")

    chunks = splitter.execute(splitter.input_schema(documents=[document]))["documents"]

    assert len(chunks) == 3
    assert all(chunk.metadata["splitter_strategy"] == "markdown_header" for chunk in chunks)
    assert all(chunk.metadata["content_normalization"] == "flattened_markdown" for chunk in chunks)


def test_auto_splitter_routes_from_converter_file_type_without_filename_or_content_inference():
    splitter = AutoSplitter(infer_from_content=False)
    splitter.init_components()
    document = Document(
        content="# Title\nIntro\n## Details\nBody",
        metadata={"file_type": "markdown", "source": "item-id-without-extension"},
    )

    chunks = splitter.execute(splitter.input_schema(documents=[document]))["documents"]

    assert len(chunks) == 2
    assert all(chunk.metadata["splitter_strategy"] == "markdown_header" for chunk in chunks)


def test_auto_splitter_does_not_infer_markdown_for_stamped_csv_content():
    content = "Plan: Basic # Features support ## Pricing free"
    splitter = AutoSplitter(markdown_strip_headers=False)
    splitter.init_components()
    document = Document(content=content, metadata={"file_type": "csv", "source": "upload-id"})

    chunks = splitter.execute(splitter.input_schema(documents=[document]))["documents"]

    assert [chunk.content for chunk in chunks] == [content]
    assert all(chunk.metadata["splitter_strategy"] == "recursive_character" for chunk in chunks)
    assert all("content_normalization" not in chunk.metadata for chunk in chunks)


def test_auto_splitter_allows_explicit_rules_for_stamped_plain_content():
    splitter = AutoSplitter(rules=[AutoSplitterRule(strategy=AutoSplitterStrategy.MARKDOWN_HEADER, file_types=["csv"])])
    splitter.init_components()
    document = Document(content="# Title\nBody", metadata={"file_type": "csv"})

    chunks = splitter.execute(splitter.input_schema(documents=[document]))["documents"]

    assert chunks[0].metadata["splitter_strategy"] == "markdown_header"


def test_auto_splitter_refines_oversized_markdown_sections_and_preserves_source_metadata():
    splitter = AutoSplitter(chunk_size=45, chunk_overlap=0)
    splitter.init_components()
    document = Document(
        content="# Pricing\n" + " ".join(["enterprise-plan"] * 12),
        metadata={
            "file_path": "pricing.md",
            "dynamiq_item_source_provider_url": "https://example.com/pricing",
        },
    )

    chunks = splitter.execute(splitter.input_schema(documents=[document]))["documents"]

    assert len(chunks) > 1
    assert all(len(chunk.content) <= 45 for chunk in chunks)
    assert all(chunk.metadata["h1"] == "Pricing" for chunk in chunks)
    assert all(chunk.metadata["source_id"] == document.id for chunk in chunks)
    assert all(chunk.metadata["dynamiq_item_source_provider_url"] == "https://example.com/pricing" for chunk in chunks)
    assert [chunk.metadata["chunk_index"] for chunk in chunks] == list(range(len(chunks)))


def test_auto_splitter_maps_repeated_structured_sections_to_monotonic_source_offsets():
    repeated_body = " ".join(["same-section-content"] * 8)
    source_text = f"# First\n{repeated_body}\n# Second\n{repeated_body}"
    splitter = AutoSplitter(chunk_size=45, chunk_overlap=0, markdown_strip_headers=True)
    splitter.init_components()

    chunks = splitter.execute(
        splitter.input_schema(documents=[Document(content=source_text, metadata={"file_type": "markdown"})])
    )["documents"]

    first_offsets = [chunk.metadata["start_index"] for chunk in chunks if chunk.metadata.get("h1") == "First"]
    second_offsets = [chunk.metadata["start_index"] for chunk in chunks if chunk.metadata.get("h1") == "Second"]
    assert first_offsets and second_offsets
    assert max(first_offsets) < min(second_offsets)
    assert min(second_offsets) >= source_text.index(repeated_body, source_text.index("# Second"))


def test_auto_splitter_maps_multi_paragraph_markdown_chunks_to_source_offsets():
    first_body = " ".join(f"first-{index}" for index in range(16))
    first_tail = " ".join(f"first-tail-{index}" for index in range(10))
    second_body = " ".join(f"second-{index}" for index in range(16))
    second_tail = " ".join(f"second-tail-{index}" for index in range(10))
    source_text = "\n".join(
        [
            f"# First\n{first_body}\n\n{first_tail}",
            f"# Second\n{second_body}\n\n{second_tail}",
        ]
    )
    splitter = AutoSplitter(chunk_size=45, chunk_overlap=0)
    splitter.init_components()

    chunks = splitter.execute(
        splitter.input_schema(documents=[Document(content=source_text, metadata={"file_type": "markdown"})])
    )["documents"]

    assert len(chunks) > 2
    assert {chunk.metadata.get("h1") for chunk in chunks} == {"First", "Second"}
    assert all(chunk.metadata["start_index"] == source_text.index(chunk.content) for chunk in chunks)


@pytest.mark.timeout(10)
def test_auto_splitter_splits_markdown_with_long_runs_of_whitespace_only_lines():
    source_text = "# Title\n\nIntro\n" + " \n" * 70 + "End"
    splitter = AutoSplitter(markdown_strip_headers=False)
    splitter.init_components()

    chunks = splitter.execute(
        splitter.input_schema(documents=[Document(content=source_text, metadata={"file_path": "page.md"})])
    )["documents"]

    assert [chunk.content for chunk in chunks] == [source_text.replace("\n\n", "\n")]


@pytest.mark.timeout(10)
def test_auto_splitter_maps_oversized_sections_with_whitespace_only_lines_to_source_offsets():
    paragraphs = [f"paragraph-{index} " + " ".join(["filler"] * 4) for index in range(6)]
    source_text = "# Title\n\n" + ("\n\n" + " \n" * 40).join(paragraphs)
    splitter = AutoSplitter(chunk_size=45, chunk_overlap=0, markdown_strip_headers=True)
    splitter.init_components()

    chunks = splitter.execute(
        splitter.input_schema(documents=[Document(content=source_text, metadata={"file_type": "markdown"})])
    )["documents"]

    assert [chunk.content for chunk in chunks] == paragraphs
    assert [chunk.metadata["start_index"] for chunk in chunks] == [source_text.index(p) for p in paragraphs]


def test_auto_splitter_routes_json_by_extension():
    splitter = AutoSplitter(json_max_chunk_size=50)
    splitter.init_components()
    payload = {f"key_{i}": "x" * 10 for i in range(8)}
    document = Document(content=json.dumps(payload), metadata={"file_path": "payload.json"})

    chunks = splitter.execute(splitter.input_schema(documents=[document]))["documents"]

    assert len(chunks) > 1
    assert all(chunk.metadata["splitter_strategy"] == "json" for chunk in chunks)
    for chunk in chunks:
        json.loads(chunk.content)


def test_auto_splitter_keeps_parent_keys_in_json_chunks():
    environments = {
        name: {f"option_{i}": f"{name} value {i}" for i in range(80)} for name in ("development", "production")
    }
    splitter = AutoSplitter()
    splitter.init_components()
    document = Document(content=json.dumps({"environments": environments}), metadata={"file_path": "settings.json"})

    chunks = splitter.execute(splitter.input_schema(documents=[document]))["documents"]

    merged = {"development": {}, "production": {}}
    for chunk in chunks:
        assert len(chunk.content) <= 2000
        [(name, options)] = json.loads(chunk.content)["environments"].items()
        merged[name].update(options)
    assert merged == environments


def test_auto_splitter_routes_code_by_extension_and_infers_language():
    splitter = AutoSplitter(chunk_size=80, chunk_overlap=0)
    splitter.init_components()
    document = Document(
        content=(
            "def foo():\n    return 1\n\n"
            "def bar():\n    return 2\n\n"
            "class Baz:\n    def method(self):\n        return 3\n"
        ),
        metadata={"file_path": "module.py"},
    )

    chunks = splitter.execute(splitter.input_schema(documents=[document]))["documents"]

    assert len(chunks) >= 2
    assert any("def foo" in chunk.content for chunk in chunks)
    assert any(chunk.metadata["splitter_strategy"] == "code" for chunk in chunks)


def test_auto_splitter_falls_back_to_recursive_for_plain_text():
    splitter = AutoSplitter(chunk_size=25, chunk_overlap=0)
    splitter.init_components()
    document = Document(
        content="alpha beta gamma delta epsilon zeta eta theta",
        metadata={"file_path": "notes.txt"},
    )

    chunks = splitter.execute(splitter.input_schema(documents=[document]))["documents"]

    assert len(chunks) > 1
    assert all(chunk.metadata["splitter_strategy"] == "recursive_character" for chunk in chunks)
    assert all("chunk_index" in chunk.metadata for chunk in chunks)


def test_auto_splitter_explicit_metadata_strategy_wins():
    splitter = AutoSplitter(chunk_size=20, chunk_overlap=0)
    splitter.init_components()
    document = Document(
        content="# Not a header route\nalpha beta gamma delta epsilon",
        metadata={"file_path": "notes.md", "splitter_strategy": "recursive_character"},
    )

    chunks = splitter.execute(splitter.input_schema(documents=[document]))["documents"]

    assert len(chunks) > 1
    assert all(chunk.metadata["splitter_strategy"] == "recursive_character" for chunk in chunks)


def test_auto_splitter_combined_rule_requires_matching_metadata():
    splitter = AutoSplitter(
        chunk_size=20,
        chunk_overlap=0,
        infer_from_content=False,
        rules=[
            AutoSplitterRule(
                strategy=AutoSplitterStrategy.CODE,
                file_types=["python"],
                metadata={"category": "tests"},
            )
        ],
    )
    splitter.init_components()
    document = Document(
        content="alpha beta gamma delta epsilon zeta eta theta",
        metadata={"file_type": "python", "category": "docs"},
    )

    chunks = splitter.execute(splitter.input_schema(documents=[document]))["documents"]

    assert len(chunks) > 1
    assert all(chunk.metadata["splitter_strategy"] == "recursive_character" for chunk in chunks)


def test_auto_splitter_combined_rule_matches_when_metadata_matches():
    splitter = AutoSplitter(
        rules=[
            AutoSplitterRule(
                strategy=AutoSplitterStrategy.CODE,
                file_types=["python"],
                metadata={"category": "tests"},
            )
        ],
    )
    splitter.init_components()
    document = Document(
        content="def test_example():\n    assert True\n",
        metadata={"file_type": "python", "category": "tests"},
    )

    chunks = splitter.execute(splitter.input_schema(documents=[document]))["documents"]

    assert chunks
    assert all(chunk.metadata["splitter_strategy"] == "code" for chunk in chunks)


def test_auto_splitter_serialization_excludes_runtime_splitter():
    splitter = AutoSplitter(chunk_size=50, chunk_overlap=5)
    splitter.init_components()

    serialized = splitter.to_dict()

    assert "splitter" not in serialized
    assert serialized["chunk_size"] == 50
    assert serialized["rules"]


def test_auto_splitter_uses_component_default_rules():
    splitter = AutoSplitter()

    assert splitter.rules == _default_rules()


def test_auto_splitter_yaml_roundtrip(tmp_path):
    workflow = Workflow(flow=Flow(nodes=[AutoSplitter(id="auto_splitter", chunk_size=100, chunk_overlap=0)]))
    yaml_path = tmp_path / "auto_splitter.yaml"

    workflow.to_yaml_file(yaml_path)
    loaded = Workflow.from_yaml_file(str(yaml_path), init_components=True)

    loaded_node = loaded.flow.nodes[0]
    assert isinstance(loaded_node, AutoSplitter)
    assert loaded_node.chunk_size == 100
    assert loaded_node.splitter is not None


def test_text_converter_to_auto_splitter_workflow_pipeline(tmp_path):
    source = tmp_path / "guide.md"
    source.write_text("# Title\nIntro\n## Details\nBody", encoding="utf-8")

    converter = TextFileConverter(id="converter")
    splitter = AutoSplitter(
        id="auto_splitter",
        depends=[NodeDependency(converter)],
        input_mapping={"documents": converter.outputs.documents},
    )
    workflow = Workflow(flow=Flow(nodes=[converter, splitter]))

    result = workflow.run_sync({"file_paths": [str(source)]})

    assert result.status == RunnableStatus.SUCCESS
    split_output = result.output["auto_splitter"]["output"]
    documents = split_output["documents"]
    assert len(documents) == 2
    assert documents[0]["metadata"]["splitter_strategy"] == "markdown_header"
    assert documents[0]["metadata"]["file_path"] == str(source)


def _split_with_auto_splitter(content, metadata=None, **splitter_kwargs):
    splitter = AutoSplitter(**splitter_kwargs)
    splitter.init_components()
    document = Document(content=content, metadata=metadata)
    return splitter.execute(splitter.input_schema(documents=[document]))["documents"]


PROSE_WITH_ANGLE_BRACKETS = (
    "Release notes. The <div> wrapper was removed from the widget.\n"
    "Configure the path as <install_dir>/bin and set <user> to your login.\n"
    "Results: effect was significant (0.01 < p < 0.05) for x<y and y>z cases."
)


@pytest.mark.parametrize(
    "metadata",
    [
        {"file_path": "/data/notes.pdf"},
        {"file_path": "/data/deck.pptx"},
        {"file_path": "/data/terms.docx"},
        {"file_path": "/data/rates.xlsx"},
        {"filename": "notes.pdf", "extension": "pdf", "source_file_type": "pdf"},
        None,
    ],
)
def test_auto_splitter_keeps_angle_bracketed_prose(metadata):
    chunks = _split_with_auto_splitter(PROSE_WITH_ANGLE_BRACKETS, metadata)

    joined = " ".join(chunk.content for chunk in chunks)
    assert set(PROSE_WITH_ANGLE_BRACKETS.split()) <= set(joined.split())
    assert all(chunk.metadata["splitter_strategy"] != "html_section" for chunk in chunks)


def test_auto_splitter_keeps_placeholders_in_text_with_html_blocks():
    content = (
        "<p>Open the console.</p>\n"
        "<p>Run login as <user> in <install_dir>.</p>\n"
        "<div>Then check that x<y and y>z.</div>"
    )

    chunks = _split_with_auto_splitter(content)

    joined = " ".join(chunk.content for chunk in chunks)
    assert all(token in joined for token in ("<user>", "<install_dir>", "x<y", "y>z"))


@pytest.mark.parametrize("file_path", ["/data/terms.pdf", "/data/deck.pptx"])
def test_auto_splitter_keeps_hash_lines_of_plain_text_sources_in_content(file_path):
    content = "Licensing terms\n\nPlans are priced per seat.\n\n# of seats is counted monthly.\n\nRefunds are prorated."

    chunks = _split_with_auto_splitter(content, {"file_path": file_path})

    assert any("# of seats is counted monthly." in chunk.content for chunk in chunks)
    assert all(chunk.metadata["splitter_strategy"] == "recursive_character" for chunk in chunks)


def test_auto_splitter_does_not_parse_html_snippets_of_office_documents():
    content = (
        '# Templates\n\nWrap the page in <div class="page">...</div>, the title in <h1>...</h1> and each '
        "paragraph in <p>...</p>, then list items as <ul><li>one</li><li>two</li></ul>."
    )

    chunks = _split_with_auto_splitter(content, {"file_path": "/data/style_guide.docx"})

    assert all(chunk.metadata["splitter_strategy"] == "markdown_header" for chunk in chunks)
    assert '<div class="page">...</div>' in " ".join(chunk.content for chunk in chunks)


@pytest.mark.parametrize(
    "content",
    [
        "<!DOCTYPE html><html><body><h1>Billing</h1><p>Refunds are issued within 14 days.</p></body></html>",
        "<h1>Billing</h1><p>Refunds are issued within 14 days.</p><p>Invoices are monthly.</p>",
    ],
)
def test_auto_splitter_still_routes_html_documents_to_the_html_splitter(content):
    chunks = _split_with_auto_splitter(content)

    assert chunks
    assert all(chunk.metadata["splitter_strategy"] == "html_section" for chunk in chunks)
    assert chunks[0].metadata["h1"] == "Billing"
    assert "Refunds are issued within 14 days." in chunks[0].content


@pytest.mark.parametrize(
    "content",
    [
        "# Appendix",
        "# Overview\n\n# Pricing\n\nPlans are priced per seat.",
        "Intro text.\n\n## Empty section\n\n# Next part\n\nBody text.",
    ],
)
def test_auto_splitter_does_not_drop_markdown_headings_it_cannot_place(content):
    chunks = _split_with_auto_splitter(content, {"file_path": "/data/notes.md"})

    placed = " ".join(
        [chunk.content for chunk in chunks]
        + [str(value) for chunk in chunks for key, value in chunk.metadata.items() if key in {"h1", "h2"}]
    )
    assert set(content.replace("#", " ").split()) <= set(placed.split())


@pytest.mark.parametrize(
    "metadata,expected_strategy",
    [
        # As MultiFileTypeConverter stamps the output of each converter.
        (
            {"file_path": "a.pdf", "extension": "pdf", "file_type": "text", "source_file_type": "pdf"},
            "recursive_character",
        ),
        (
            {"file_path": "a.pptx", "extension": "pptx", "file_type": "text", "source_file_type": "presentation"},
            "recursive_character",
        ),
        (
            {"file_path": "a.docx", "extension": "docx", "file_type": "markdown", "source_file_type": "document"},
            "markdown_header",
        ),
        (
            {"file_path": "a.xlsx", "extension": "xlsx", "file_type": "markdown", "source_file_type": "spreadsheet"},
            "markdown_header",
        ),
        (
            {"file_path": "a.md", "extension": "md", "file_type": "markdown", "source_file_type": "markdown"},
            "markdown_header",
        ),
        (
            {"file_path": "a.html", "extension": "html", "file_type": "markdown", "source_file_type": "html"},
            "markdown_header",
        ),
        # As the individual converters stamp it: only the file path. Textract, Unstructured and the LLM converters
        # write PDF and slide text as Markdown, so headings in it still split the text.
        ({"file_path": "a.pdf"}, "markdown_header"),
        ({"file_path": "a.pptx"}, "markdown_header"),
        ({"file_path": "a.docx"}, "markdown_header"),
        ({"file_path": "a.xlsx"}, "markdown_header"),
        ({"file_path": "a.md"}, "markdown_header"),
        ({"file_path": "a.html"}, "markdown_header"),
    ],
)
def test_auto_splitter_routes_converter_output_by_source_metadata(metadata, expected_strategy):
    content = "## Summary\n\nThe <div> wrapper and <user> placeholder stay.\n\n## Details\n\nRefunds take 14 days."

    chunks = _split_with_auto_splitter(content, metadata)

    assert {chunk.metadata["splitter_strategy"] for chunk in chunks} == {expected_strategy}
    joined = " ".join(chunk.content for chunk in chunks)
    assert "<div>" in joined and "<user>" in joined


def test_auto_splitter_keeps_markdown_structure_when_a_stripped_section_is_empty():
    content = "# Title\n\n## A\n\nalpha\n\n## B\n\n## C\n\ngamma\n\n## References\n"

    chunks = _split_with_auto_splitter(content, {"file_path": "/data/notes.md"}, markdown_strip_headers=True)

    assert {chunk.metadata["splitter_strategy"] for chunk in chunks} == {"markdown_header"}
    assert [(chunk.content, chunk.metadata.get("h2")) for chunk in chunks] == [("alpha", "A"), ("gamma", "C")]


def test_auto_splitter_routes_an_html_page_holding_an_unknown_tag_to_the_html_splitter():
    page = (
        "<!DOCTYPE html><html><head><title>Guide</title></head><body><h1>Generics</h1>"
        "<p>Return a List<String> of names.</p><h2>Contact</h2><p>Write to support.</p></body></html>"
    )

    chunks = _split_with_auto_splitter(page)

    assert {chunk.metadata["splitter_strategy"] for chunk in chunks} == {"html_section"}
    assert not any("<p>" in chunk.content for chunk in chunks)


def test_auto_splitter_keeps_prose_that_mentions_html_tags_as_text():
    text = "In HTML, the <body> tag holds the content and <p> marks a paragraph. Close every <p> you open."

    chunks = _split_with_auto_splitter(text)

    assert [chunk.metadata["splitter_strategy"] for chunk in chunks] == ["recursive_character"]
    assert chunks[0].content == text
