import pytest

from dynamiq.components.splitters.base import LengthUnit
from dynamiq.components.splitters.language import Language
from dynamiq.nodes.splitters.recursive_character import RecursiveCharacterSplitter
from dynamiq.nodes.splitters.token import TokenSplitter
from dynamiq.types import Document


def test_recursive_character_basic_split():
    splitter = RecursiveCharacterSplitter(chunk_size=30, chunk_overlap=5)
    splitter.init_components()
    text = "Sentence one. Sentence two. Sentence three.\n\nNext paragraph here for splitting."
    output = splitter.execute(splitter.input_schema(documents=[Document(content=text)]))
    chunks = output["documents"]
    assert len(chunks) > 1
    assert all(len(chunk.content) <= 60 for chunk in chunks)
    assert all("source_id" in chunk.metadata for chunk in chunks)
    assert chunks[0].metadata["chunk_index"] == 0


def test_recursive_character_metadata_propagation():
    splitter = RecursiveCharacterSplitter(chunk_size=20, chunk_overlap=0)
    splitter.init_components()
    document = Document(content="alpha beta gamma delta epsilon zeta", metadata={"origin": "unit-test"})
    chunks = splitter.execute(splitter.input_schema(documents=[document]))["documents"]
    assert all(chunk.metadata["origin"] == "unit-test" for chunk in chunks)
    assert all(chunk.metadata["source_id"] == document.id for chunk in chunks)


def test_recursive_character_honors_token_length_unit():
    tiktoken = pytest.importorskip("tiktoken")
    splitter = RecursiveCharacterSplitter(
        chunk_size=6,
        chunk_overlap=0,
        length_unit=LengthUnit.TOKENS,
    )
    splitter.init_components()

    chunks = splitter.execute(
        splitter.input_schema(documents=[Document(content="alpha beta gamma delta epsilon zeta eta theta")])
    )["documents"]

    encoding = tiktoken.get_encoding("cl100k_base")
    assert len(chunks) > 1
    assert all(len(encoding.encode(chunk.content)) <= 6 for chunk in chunks)


def test_recursive_character_can_disable_short_chunk_merging():
    splitter = RecursiveCharacterSplitter(
        chunk_size=100,
        chunk_overlap=0,
        separators=[" "],
        merge_short_chunks=False,
    )
    splitter.init_components()

    chunks = splitter.execute(splitter.input_schema(documents=[Document(content="alpha beta gamma")]))["documents"]

    assert [chunk.content for chunk in chunks] == ["alpha", "beta", "gamma"]


def test_recursive_character_language_preset_replaces_separators():
    splitter = RecursiveCharacterSplitter(chunk_size=80, chunk_overlap=0, language=Language.PYTHON)
    splitter.init_components()
    code = "def foo():\n    return 1\n\ndef bar():\n    return 2"
    chunks = splitter.execute(splitter.input_schema(documents=[Document(content=code)]))["documents"]
    assert len(chunks) >= 1
    assert any("def foo" in chunk.content for chunk in chunks)


def test_recursive_character_to_dict_excludes_runtime_splitter():
    splitter = RecursiveCharacterSplitter(chunk_size=50, chunk_overlap=5)
    splitter.init_components()
    assert "splitter" in splitter.to_dict_exclude_params
    serialized = splitter.model_dump(exclude={"splitter"})
    assert serialized["chunk_size"] == 50


def test_recursive_character_parent_chunks_are_positionally_matched():
    splitter = RecursiveCharacterSplitter(
        chunk_size=24,
        chunk_overlap=0,
        parent_chunk_size=80,
        parent_chunk_overlap=0,
        separators=[" ", ""],
    )
    splitter.init_components()
    text = " ".join(f"token_{index:02d}" for index in range(30))

    chunks = splitter.execute(splitter.input_schema(documents=[Document(content=text)]))["documents"]

    parent_chunks = [chunk for chunk in chunks if chunk.metadata.get("is_parent")]
    child_chunks = [chunk for chunk in chunks if not chunk.metadata.get("is_parent")]
    assert parent_chunks
    assert all("start_index" in chunk.metadata for chunk in parent_chunks)
    assert all("parent_chunk_id" in chunk.metadata for chunk in child_chunks)

    parents_by_id = {chunk.id: chunk for chunk in parent_chunks}
    for child in child_chunks:
        parent = parents_by_id[child.metadata["parent_chunk_id"]]
        child_start = child.metadata["start_index"]
        parent_start = parent.metadata["start_index"]
        assert parent_start <= child_start < parent_start + len(parent.content)


def test_recursive_character_start_index_and_parent_with_runs_of_blank_lines():
    # Paragraphs set apart by several blank lines are merged back with one, so a chunk is not a substring of the text.
    text = (
        "Alpha one.\n\n\n\nBeta two.\n\nGamma three.\n\n\n\nDelta four.\n\n"
        "Epsilon five.\n\n\n\nZeta six.\n\nEta seven."
    )
    splitter = RecursiveCharacterSplitter(chunk_size=25, chunk_overlap=0, parent_chunk_size=60, parent_chunk_overlap=0)
    splitter.init_components()

    chunks = splitter.execute(splitter.input_schema(documents=[Document(content=text)]))["documents"]

    parents_by_id = {chunk.id: chunk for chunk in chunks if chunk.metadata.get("is_parent")}
    child_chunks = [chunk for chunk in chunks if not chunk.metadata.get("is_parent")]
    assert [chunk.content for chunk in child_chunks] == [
        "Alpha one.\n\nBeta two.",
        "Gamma three.\n\nDelta four.",
        "Epsilon five.\n\nZeta six.",
        "Eta seven.",
    ]
    assert [chunk.metadata["start_index"] for chunk in child_chunks] == [
        text.index("Alpha"),
        text.index("Gamma"),
        text.index("Epsilon"),
        text.index("Eta"),
    ]
    assert [chunk.metadata["start_index"] for chunk in parents_by_id.values()] == [0, text.index("Epsilon")]
    for child in child_chunks:
        assert child.content in parents_by_id[child.metadata["parent_chunk_id"]].content


def test_regex_separator_is_not_joined_literally():
    splitter = RecursiveCharacterSplitter(
        chunk_size=40,
        chunk_overlap=0,
        separators=[r"\n+"],
        is_separator_regex=True,
        add_start_index=False,
    )
    splitter.init_components()

    chunks = splitter.execute(splitter.input_schema(documents=[Document(content="alpha\n\nbeta\ngamma")]))["documents"]

    assert len(chunks) == 1
    assert "\n+" not in chunks[0].content
    assert chunks[0].content.split() == ["alpha", "beta", "gamma"]


def test_markdown_language_preset_keeps_headings_clean_when_merging():
    splitter = RecursiveCharacterSplitter(chunk_size=200, chunk_overlap=0, language=Language.MARKDOWN)
    splitter.init_components()
    text = "# Title\n\nIntro text.\n\n## Section\n\nBody text."

    chunks = splitter.execute(splitter.input_schema(documents=[Document(content=text)]))["documents"]

    assert chunks
    for chunk in chunks:
        assert "\\" not in chunk.content
        assert "{1,6}" not in chunk.content


def test_zero_width_regex_separator_merges_without_extra_text():
    splitter = RecursiveCharacterSplitter(
        chunk_size=20,
        chunk_overlap=0,
        separators=[r"(?=\d)"],
        is_separator_regex=True,
        add_start_index=False,
    )
    splitter.init_components()

    chunks = splitter.execute(splitter.input_schema(documents=[Document(content="a1b2c3")]))["documents"]

    assert [chunk.content for chunk in chunks] == ["a1b2c3"]


def test_markdown_language_preset_keeps_each_heading_level():
    splitter = RecursiveCharacterSplitter(chunk_size=200, chunk_overlap=0, language=Language.MARKDOWN)
    splitter.init_components()
    text = "# Title\n\nIntro.\n\n## Section\n\nBody.\n\n### Sub\n\nMore."

    chunks = splitter.execute(splitter.input_schema(documents=[Document(content=text)]))["documents"]

    assert [chunk.content for chunk in chunks] == [text]


def test_regex_separator_rejoins_each_piece_with_its_own_match():
    splitter = RecursiveCharacterSplitter(
        chunk_size=8,
        chunk_overlap=0,
        separators=[r"\n+"],
        is_separator_regex=True,
        add_start_index=False,
    )
    splitter.init_components()

    chunks = splitter.execute(splitter.input_schema(documents=[Document(content="aa\nbb\n\ncc\ndd\n\n\nee")]))[
        "documents"
    ]

    assert [chunk.content for chunk in chunks] == ["aa\nbb", "cc\ndd", "ee"]


def test_literal_separator_still_rejoins_with_the_separator():
    splitter = RecursiveCharacterSplitter(chunk_size=8, chunk_overlap=0, separators=["\n"], add_start_index=False)
    splitter.init_components()

    chunks = splitter.execute(splitter.input_schema(documents=[Document(content="aa\nbb\n\ncc\ndd")]))["documents"]

    assert [chunk.content for chunk in chunks] == ["aa\nbb\ncc", "dd"]


SHORT_POLICY = "Refunds are issued within 14 days. "


@pytest.mark.parametrize("splitter_class", [RecursiveCharacterSplitter, TokenSplitter])
@pytest.mark.parametrize("content", [SHORT_POLICY, SHORT_POLICY * 40], ids=["short", "long"])
def test_parent_chunks_carry_source_metadata(splitter_class, content):
    if splitter_class is TokenSplitter:
        pytest.importorskip("tiktoken")
    source_metadata = {"file_path": "policy.pdf", "file_id": "file-1", "tenant_id": "acme", "tags": ["billing"]}
    splitter = splitter_class(chunk_size=100, chunk_overlap=0, parent_chunk_size=400)
    splitter.init_components()
    document = Document(id="doc-1", content=content, metadata=source_metadata)

    chunks = splitter.execute(splitter.input_schema(documents=[document]))["documents"]
    parent_chunks = [chunk for chunk in chunks if chunk.metadata.get("is_parent")]

    assert parent_chunks
    for parent in parent_chunks:
        assert {key: parent.metadata[key] for key in source_metadata} == source_metadata
        assert parent.metadata["source_id"] == "doc-1"
    parent_chunks[0].metadata["tags"].append("mutated")
    assert document.metadata["tags"] == ["billing"]
    assert all(chunk.metadata["tags"] == ["billing"] for chunk in chunks if chunk is not parent_chunks[0])


@pytest.mark.parametrize("splitter_class", [RecursiveCharacterSplitter, TokenSplitter])
@pytest.mark.parametrize("id_strategy", ["deterministic", "uuid"])
@pytest.mark.parametrize("content", [SHORT_POLICY, SHORT_POLICY * 40], ids=["short", "long"])
def test_parent_and_child_chunk_ids_are_distinct(splitter_class, id_strategy, content):
    if splitter_class is TokenSplitter:
        pytest.importorskip("tiktoken")
    splitter = splitter_class(chunk_size=100, chunk_overlap=0, parent_chunk_size=400, id_strategy=id_strategy)
    splitter.init_components()

    chunks = splitter.execute(splitter.input_schema(documents=[Document(id="doc-1", content=content)]))["documents"]
    parent_ids = {chunk.id for chunk in chunks if chunk.metadata.get("is_parent")}
    child_chunks = [chunk for chunk in chunks if not chunk.metadata.get("is_parent")]

    assert len({chunk.id for chunk in chunks}) == len(chunks)
    assert all(child.metadata["parent_chunk_id"] in parent_ids for child in child_chunks)
