import enum
from copy import deepcopy

from more_itertools import windowed
from pydantic import BaseModel, ConfigDict, Field, model_validator

from dynamiq.types import Document


class DocumentSplitBy(str, enum.Enum):
    """Enum class for document splitting methods."""

    WORD = "word"
    SENTENCE = "sentence"
    PAGE = "page"
    PASSAGE = "passage"
    TITLE = "title"
    CHARACTER = "character"


SPLIT_STR_BY_SPLIT_TYPE = {
    DocumentSplitBy.PAGE: "\f",
    DocumentSplitBy.PASSAGE: "\n\n",
    DocumentSplitBy.SENTENCE: ".",
    DocumentSplitBy.WORD: " ",
    DocumentSplitBy.TITLE: "\n#",
    DocumentSplitBy.CHARACTER: "",
}


def validate_split_overlap(split_length: int, split_overlap: int) -> None:
    """Reject an overlap that would keep consecutive splits from advancing through the units."""
    if split_overlap >= split_length:
        raise ValueError(f"split_overlap ({split_overlap}) must be smaller than split_length ({split_length}).")


class DocumentSplitter(BaseModel):
    """
    Splits a list of text documents into a list of text documents with shorter texts.

    Splitting documents with long texts is a common preprocessing step during indexing.
    This allows Embedders to create significant semantic representations
    and avoids exceeding the maximum context length of language models.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    split_by: DocumentSplitBy = DocumentSplitBy.PASSAGE
    split_length: int = Field(default=10, gt=0)
    split_overlap: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def check_split_overlap(self) -> "DocumentSplitter":
        validate_split_overlap(self.split_length, self.split_overlap)
        return self

    def run(self, documents: list[Document]) -> dict:
        """
        Splits the provided documents into smaller parts based on the specified configuration.

        Args:
            documents (list[Document]): The list of documents to be split.

        Returns:
            dict: A dictionary containing one key, 'documents', which is a list of the split Documents.

        Raises:
            TypeError: If the input is not a list of Document instances.
            ValueError: If the content of any document is None.
        """
        if not isinstance(documents, list) or (
            documents and not isinstance(documents[0], Document)
        ):
            raise TypeError("DocumentSplitter expects a List of Documents as input.")

        split_docs = []
        for doc in documents:
            if doc.content is None:
                raise ValueError(
                    f"DocumentSplitter only works with text documents but document.content for document "
                    f"ID {doc.id} is None."
                )
            units = self._split_into_units(doc.content, self.split_by)
            text_splits = self._concatenate_units(
                units, self.split_length, self.split_overlap
            )
            metadata = deepcopy(doc.metadata) if doc.metadata else {}
            metadata["source_id"] = doc.id
            split_docs += [Document(content=txt, metadata=deepcopy(metadata)) for txt in text_splits]
        return {"documents": split_docs}

    def _split_into_units(self, text: str, split_by: DocumentSplitBy) -> list[str]:
        """
        Splits the input text into units based on the specified split_by method.

        Args:
            text (str): The input text to be split.
            split_by (DocumentSplitBy): The method to use for splitting the text.

        Returns:
            list[str]: A list of text units after splitting.
        """
        split_at = SPLIT_STR_BY_SPLIT_TYPE[split_by]
        if split_by == DocumentSplitBy.CHARACTER:
            return [char for char in text]
        else:
            units = text.split(split_at)
        if split_by == DocumentSplitBy.TITLE:
            # Restore the heading marker in front of every unit except the first one
            return units[:1] + [split_at + unit for unit in units[1:]]
        for i in range(len(units) - 1):
            units[i] += split_at
        return units

    def _concatenate_units(
        self, elements: list[str], split_length: int, split_overlap: int
    ) -> list[str]:
        """
        Concatenates the elements into parts of split_length units.

        Args:
            elements (list[str]): The list of text units to be concatenated.
            split_length (int): The maximum number of units in each split.
            split_overlap (int): The number of overlapping units between splits.

        Returns:
            list[str]: A list of concatenated text splits.
        """
        text_splits = []
        segments = windowed(elements, n=split_length, step=split_length - split_overlap)
        for seg in segments:
            current_units = [unit for unit in seg if unit is not None]
            txt = "".join(current_units)
            # A chunk of only whitespace, such as the newline after a PDF's last sentence, has no text to embed.
            if txt.strip():
                text_splits.append(txt)
        return text_splits
