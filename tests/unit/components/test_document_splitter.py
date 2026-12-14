import pytest

from dynamiq.components.splitters.document import DocumentSplitter
from dynamiq.types import Document


def test_split_by_title_preserves_text():
    content = "intro\n# A\nbody\n# B\nx"
    splitter = DocumentSplitter(split_by="title", split_length=1)
    chunks = splitter.run([Document(id="d", content=content)])["documents"]

    assert [chunk.content for chunk in chunks] == ["intro", "\n# A\nbody", "\n# B\nx"]
    assert "".join(chunk.content for chunk in chunks) == content


def test_split_by_passage_preserves_text():
    content = "one\n\ntwo\n\nthree"
    splitter = DocumentSplitter(split_by="passage", split_length=1)
    chunks = splitter.run([Document(id="d", content=content)])["documents"]

    assert "".join(chunk.content for chunk in chunks) == content


@pytest.mark.parametrize(
    "content,split_length,split_overlap",
    [
        ("\n# A\nx", 1, 0),
        ("# T\nx\n## S\ny", 1, 0),
        ("no headings", 1, 0),
        ("\n# A\nbody\n# B\nx", 2, 0),
    ],
)
def test_split_by_title_lossless_edge_cases(content, split_length, split_overlap):
    splitter = DocumentSplitter(split_by="title", split_length=split_length, split_overlap=split_overlap)
    chunks = splitter.run([Document(id="d", content=content)])["documents"]

    assert "".join(chunk.content for chunk in chunks) == content


def test_split_by_sentence_skips_chunks_of_only_whitespace():
    splitter = DocumentSplitter(split_by="sentence", split_length=1)
    chunks = splitter.run([Document(id="d", content="Wire transfers need a second review.\n")])["documents"]

    assert [chunk.content for chunk in chunks] == ["Wire transfers need a second review."]


def test_split_chunks_do_not_share_nested_metadata():
    source = Document(id="d", content="one\n\ntwo\n\nthree", metadata={"tags": ["x"], "file_path": "f.pdf"})

    chunks = DocumentSplitter(split_by="passage", split_length=1).run([source])["documents"]
    chunks[0].metadata["tags"].append("mutated")

    assert len(chunks) == 3
    assert all(chunk.metadata["tags"] == ["x"] for chunk in chunks[1:])
    assert source.metadata == {"tags": ["x"], "file_path": "f.pdf"}


def test_split_leaves_input_document_unchanged():
    source = Document(id="d", content="one\n\ntwo", metadata=None)

    chunks = DocumentSplitter(split_by="passage", split_length=1).run([source])["documents"]

    assert source.metadata is None
    assert all(chunk.metadata == {"source_id": "d"} for chunk in chunks)


@pytest.mark.parametrize("split_overlap", [3, 5])
def test_split_overlap_must_be_smaller_than_split_length(split_overlap):
    with pytest.raises(ValueError, match="split_overlap"):
        DocumentSplitter(split_by="word", split_length=3, split_overlap=split_overlap)
