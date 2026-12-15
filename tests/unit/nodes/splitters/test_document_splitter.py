import pytest

from dynamiq.nodes.splitters import DocumentSplitter
from dynamiq.types import Document


@pytest.mark.parametrize("split_overlap", [3, 5])
def test_document_splitter_rejects_overlap_not_smaller_than_length(split_overlap):
    with pytest.raises(ValueError, match="split_overlap"):
        DocumentSplitter(split_by="word", split_length=3, split_overlap=split_overlap)


def test_document_splitter_splits_with_overlap():
    splitter = DocumentSplitter(split_by="word", split_length=3, split_overlap=1)
    splitter.init_components()

    chunks = splitter.execute(splitter.input_schema(documents=[Document(content="a b c d e")]))["documents"]

    assert [chunk.content for chunk in chunks] == ["a b c ", "c d e"]
