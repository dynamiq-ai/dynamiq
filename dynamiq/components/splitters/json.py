import json
from copy import deepcopy
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from dynamiq.types import Document
from dynamiq.utils.logger import logger

# Stands for the list around an item in the path to a value, where a dict has a key.
_LIST_ITEM = object()


class RecursiveJsonSplitterComponent(BaseModel):
    """Recursively splits JSON-like structures so each chunk's serialized size <= ``max_chunk_size``.

    A part of a nested value keeps the keys that lead to it, e.g. ``{"employees": {"Alice": {"salary": 5200}}}``.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    max_chunk_size: int = Field(default=2000, gt=0)
    min_chunk_size: int | None = None
    convert_lists: bool = False

    @model_validator(mode="after")
    def set_default_min_chunk_size(self) -> "RecursiveJsonSplitterComponent":
        if self.min_chunk_size is None:
            self.min_chunk_size = max(self.max_chunk_size - 200, 50)
        return self

    def run(self, documents: list[Document]) -> dict[str, list[Document]]:
        if not isinstance(documents, list):
            raise TypeError("RecursiveJsonSplitter expects a list of Documents as input.")
        results: list[Document] = []
        for doc in documents:
            if doc.content is None:
                raise ValueError(f"RecursiveJsonSplitter requires text content; document ID {doc.id} has none.")
            try:
                parsed = json.loads(doc.content)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Document {doc.id} is not valid JSON: {exc}") from exc
            for index, chunk in enumerate(self.split_text(parsed)):
                metadata = deepcopy(doc.metadata) if doc.metadata else {}
                metadata["source_id"] = doc.id
                metadata["chunk_index"] = index
                results.append(Document(content=chunk, metadata=metadata))
        logger.debug(f"RecursiveJsonSplitter: split {len(documents)} documents into {len(results)} chunks.")
        return {"documents": results}

    def split_json(self, data: Any) -> list[Any]:
        if self.convert_lists:
            data = self._list_to_dict_preprocessing(data)
        return self._split(data, [])

    def split_text(self, data: Any) -> list[str]:
        return [json.dumps(chunk, ensure_ascii=False) for chunk in self.split_json(data)]

    def _split(self, data: Any, path: list[Any]) -> list[Any]:
        """Split ``data`` into chunks, each wrapped in the keys of ``path``, which leads to ``data``."""
        path = self._path_that_fits(data, path)
        limit = self.max_chunk_size - self._path_size(path)
        if self._json_size(data) <= limit:
            return [self._wrap(data, path)]
        chunks: list[Any] = []
        if isinstance(data, dict):
            partial: dict[str, Any] = {}
            for key, value in data.items():
                if partial and self._json_size({**partial, key: value}) > limit:
                    chunks.append(self._wrap(partial, path))
                    partial = {}
                if self._json_size({key: value}) > limit:
                    chunks.extend(self._split(value, [*path, key]))
                else:
                    partial[key] = value
            if partial:
                chunks.append(self._wrap(partial, path))
        elif isinstance(data, list):
            partial: list[Any] = []
            for item in data:
                if partial and self._json_size(partial + [item]) > limit:
                    chunks.append(self._wrap(partial, path))
                    partial = []
                if self._json_size([item]) > limit:
                    chunks.extend(self._split(item, [*path, _LIST_ITEM]))
                else:
                    partial.append(item)
            if partial:
                chunks.append(self._wrap(partial, path))
        elif isinstance(data, str):
            chunks.extend(self._wrap(piece, path) for piece in self._split_string(data, limit))
        else:
            chunks.append(self._wrap(data, path))
        return chunks

    def _path_that_fits(self, data: Any, path: list[Any]) -> list[Any]:
        """Drop the outermost keys of ``path`` until ``data``, or a part of it that is worth a chunk, fits below them.

        The keys may take half of ``max_chunk_size``. Only the key of a string may take more, as long as some text fits.
        """
        size = self._json_size(data)
        while path:
            if isinstance(data, str) and len(path) == 1:
                room = min(size, self._json_size("") + 1)
            elif isinstance(data, (dict, list, str)):
                room = min(size, self.max_chunk_size // 2)
            else:
                room = size
            # Without a key above it, a list around a single part says nothing.
            if path[0] is not _LIST_ITEM and self._path_size(path) + room <= self.max_chunk_size:
                break
            path = path[1:]
        return path

    def _path_size(self, path: list[Any]) -> int:
        return self._json_size(self._wrap("", path)) - self._json_size("")

    @staticmethod
    def _wrap(data: Any, path: list[Any]) -> Any:
        for key in reversed(path):
            data = [data] if key is _LIST_ITEM else {key: data}
        return data

    def _split_string(self, data: str, limit: int) -> list[str]:
        budget = limit - self._json_size("")
        if not data or budget <= 0:
            return [data]
        encoded = json.dumps(data, ensure_ascii=False)[1:-1]
        pieces: list[str] = []
        start = 0
        orig_pos = 0
        used = 0
        pos = 0
        length = len(encoded)
        while pos < length:
            escape = encoded.find("\\", pos)
            run_end = length if escape == -1 else escape
            run_len = run_end - pos
            while run_len > 0:
                space = budget - used
                if space <= 0:
                    pieces.append(data[start:orig_pos])
                    start = orig_pos
                    used = 0
                    space = budget
                take = min(run_len, space)
                run_len -= take
                orig_pos += take
                used += take
            if escape == -1:
                break
            escape_len = 6 if escape + 1 < length and encoded[escape + 1] == "u" else 2
            if used and used + escape_len > budget:
                pieces.append(data[start:orig_pos])
                start = orig_pos
                used = 0
            orig_pos += 1
            used += escape_len
            pos = escape + escape_len
        if orig_pos > start:
            pieces.append(data[start:orig_pos])
        return pieces

    @staticmethod
    def _json_size(data: Any) -> int:
        return len(json.dumps(data, ensure_ascii=False))

    def _list_to_dict_preprocessing(self, data: Any) -> Any:
        if isinstance(data, list):
            return {str(index): self._list_to_dict_preprocessing(item) for index, item in enumerate(data)}
        if isinstance(data, dict):
            return {key: self._list_to_dict_preprocessing(value) for key, value in data.items()}
        return data
