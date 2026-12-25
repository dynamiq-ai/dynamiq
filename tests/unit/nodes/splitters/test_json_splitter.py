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


def split(payload, **params):
    splitter = RecursiveJsonSplitter(**params)
    splitter.init_components()
    document = Document(content=json.dumps(payload, ensure_ascii=False))
    chunks = splitter.execute(splitter.input_schema(documents=[document]))["documents"]
    assert all(len(chunk.content) <= splitter.max_chunk_size for chunk in chunks)
    return [json.loads(chunk.content) for chunk in chunks]


def test_recursive_json_splitter_keeps_parent_keys_of_nested_dicts():
    payload = {
        "employees": {
            "Alice": {"salary": 5200, "address": {"city": "Paris", "street": "12 Rue de Rivoli, 75001 Paris, France"}},
            "Bob": {"salary": 4100, "bio": "x" * 100},
        }
    }
    assert split(payload, max_chunk_size=100) == [
        {"employees": {"Alice": {"salary": 5200}}},
        {"employees": {"Alice": {"address": {"city": "Paris"}}}},
        {"employees": {"Alice": {"address": {"street": "12 Rue de Rivoli, 75001 Paris, France"}}}},
        {"employees": {"Bob": {"salary": 4100}}},
        {"employees": {"Bob": {"bio": "x" * 65}}},
        {"employees": {"Bob": {"bio": "x" * 35}}},
    ]


def test_recursive_json_splitter_keeps_the_key_of_a_split_list():
    payload = {
        "tags": ["alpha", "beta", "gamma", "delta", "epsilon"],
        "items": [{"id": 1, "note": "x" * 60}, {"id": 2}],
    }
    assert split(payload, max_chunk_size=50) == [
        {"tags": ["alpha", "beta", "gamma", "delta"]},
        {"tags": ["epsilon"]},
        {"items": [{"id": 1}]},
        {"items": [{"note": "x" * 25}]},
        {"items": [{"note": "x" * 25}]},
        {"items": [{"note": "x" * 10}]},
        {"items": [{"id": 2}]},
    ]


def test_recursive_json_splitter_keeps_the_index_of_converted_list_items():
    payload = {"items": [{"name": "a" * 20}, {"name": "b" * 20}]}
    assert split(payload, max_chunk_size=50, convert_lists=True) == [
        {"items": {"0": {"name": "a" * 20}}},
        {"items": {"1": {"name": "b" * 20}}},
    ]


def test_recursive_json_splitter_does_not_wrap_parts_of_a_top_level_list():
    payload = [{"id": 1, "name": "x" * 20}, {"id": 2}, 3]
    assert split(payload, max_chunk_size=35) == [{"id": 1}, {"name": "x" * 20}, [{"id": 2}, 3]]


def test_recursive_json_splitter_drops_the_outermost_keys_when_they_leave_no_room():
    payload = {"outer" * 4: {"inner": {"a": "x" * 15, "b": "y" * 15}}}
    assert split(payload, max_chunk_size=40) == [{"inner": {"a": "x" * 15}}, {"inner": {"b": "y" * 15}}]
