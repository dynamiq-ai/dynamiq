import json

from dynamiq.nodes.splitters.json import RecursiveJsonSplitter
from dynamiq.types import Document


def test_recursive_json_splitter_respects_max_chunk_size():
    splitter = RecursiveJsonSplitter(max_chunk_size=50)
    splitter.init_components()
    payload = {f"key_{i}": "x" * 10 for i in range(10)}
    document = Document(content=json.dumps(payload))
    chunks = splitter.execute(splitter.input_schema(documents=[document]))["documents"]
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.content) <= 60  # small slack for JSON braces


def test_recursive_json_splitter_handles_nested_lists():
    splitter = RecursiveJsonSplitter(max_chunk_size=80, convert_lists=True)
    splitter.init_components()
    payload = {"items": [{"name": "a" * 30}, {"name": "b" * 30}, {"name": "c" * 30}]}
    document = Document(content=json.dumps(payload))
    chunks = splitter.execute(splitter.input_schema(documents=[document]))["documents"]
    assert len(chunks) > 1
    for chunk in chunks:
        json.loads(chunk.content)


def test_recursive_json_splitter_splits_long_string_value():
    splitter = RecursiveJsonSplitter(max_chunk_size=40)
    splitter.init_components()
    long_text = 'é"\\\n\t\x00🙂' * 20
    document = Document(content=json.dumps({"text": long_text}, ensure_ascii=True))
    chunks = splitter.execute(splitter.input_schema(documents=[document]))["documents"]
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.content) <= 40
        assert set(json.loads(chunk.content)) == {"text"}
    assert "".join(json.loads(chunk.content)["text"] for chunk in chunks) == long_text


def test_recursive_json_splitter_splits_top_level_long_string():
    splitter = RecursiveJsonSplitter(max_chunk_size=24)
    splitter.init_components()
    long_text = 'aé"\\\n🙂' * 10
    document = Document(content=json.dumps(long_text, ensure_ascii=False))
    chunks = splitter.execute(splitter.input_schema(documents=[document]))["documents"]
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.content) <= 24
    assert "".join(json.loads(chunk.content) for chunk in chunks) == long_text


def test_recursive_json_splitter_handles_tiny_max_chunk_size():
    splitter = RecursiveJsonSplitter(max_chunk_size=2)
    splitter.init_components()
    long_text = 'a"\\\n🙂' * 5
    for payload in (long_text, {"text": long_text}):
        document = Document(content=json.dumps(payload, ensure_ascii=False))
        chunks = splitter.execute(splitter.input_schema(documents=[document]))["documents"]
        assert chunks
        for chunk in chunks:
            json.loads(chunk.content)
