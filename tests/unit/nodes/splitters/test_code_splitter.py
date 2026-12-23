import logging
import sys
from types import SimpleNamespace

import pytest

from dynamiq.components.splitters.code import CodeParser, CodeSplitterComponent
from dynamiq.components.splitters.language import Language
from dynamiq.nodes.splitters.code import CodeSplitter
from dynamiq.types import Document


def test_code_splitter_python_breaks_on_def():
    splitter = CodeSplitter(language=Language.PYTHON, chunk_size=80, chunk_overlap=0)
    splitter.init_components()
    code = (
        "def foo():\n    return 1\n\n"
        "def bar():\n    return 2\n\n"
        "class Baz:\n    def method(self):\n        return 3\n"
    )
    chunks = splitter.execute(splitter.input_schema(documents=[Document(content=code)]))["documents"]
    assert len(chunks) >= 2
    assert any("def foo" in chunk.content for chunk in chunks)
    assert any("class Baz" in chunk.content for chunk in chunks)


def test_code_splitter_excludes_runtime_splitter_from_serialization():
    splitter = CodeSplitter(language=Language.JS, chunk_size=100, chunk_overlap=10)
    splitter.init_components()
    assert "splitter" in splitter.to_dict_exclude_params
    serialized = splitter.model_dump(exclude={"splitter"})
    assert serialized["language"] == Language.JS
    assert serialized["chunk_size"] == 100


def test_code_parent_splitter_preserves_language_and_parser_settings():
    splitter = CodeSplitterComponent(
        language=Language.JS,
        parser=CodeParser.TREE_SITTER,
        chunk_size=40,
        chunk_overlap=0,
        parent_chunk_size=120,
    )

    parent_kwargs = splitter._parent_splitter_kwargs()

    assert parent_kwargs["language"] == Language.JS
    assert parent_kwargs["parser"] == CodeParser.TREE_SITTER
    assert parent_kwargs["separators"][0] == "\nfunction "
    assert parent_kwargs["is_separator_regex"] is True
    assert parent_kwargs["add_start_index"] is True


GRAMMARS = {"python", "javascript", "typescript", "c_sharp"}


def _node(source, node_type, text, *children):
    start = source.index(text)
    return SimpleNamespace(type=node_type, start_byte=start, end_byte=start + len(text), children=list(children))


def _install_tree_sitter(monkeypatch, source, *nodes):
    """Stand in for the optional tree-sitter-languages package, with ``nodes`` as the tree of ``source``."""
    root = _node(source, "module", source, *nodes)
    root.walk = lambda: SimpleNamespace(node=root)

    def get_parser(grammar):
        if grammar not in GRAMMARS:
            raise AttributeError(f"undefined symbol: tree_sitter_{grammar}")
        return SimpleNamespace(parse=lambda _: SimpleNamespace(root_node=root))

    monkeypatch.setitem(sys.modules, "tree_sitter_languages", SimpleNamespace(get_parser=get_parser))


def _split(code, language, parser=CodeParser.TREE_SITTER, chunk_size=400):
    splitter = CodeSplitter(language=language, parser=parser, chunk_size=chunk_size, chunk_overlap=0)
    splitter.init_components()
    documents = splitter.execute(splitter.input_schema(documents=[Document(content=code)]))["documents"]
    return [document.content for document in documents]


def test_tree_sitter_does_not_repeat_nested_definitions(monkeypatch):
    deposit = "def deposit(self):\n        return 1"
    withdraw = "def withdraw(self):\n        return 2"
    account = f"class Account:\n    {deposit}\n\n    {withdraw}"
    decorated = f"@dataclass\n{account}"
    main = "def main():\n    return 3"
    code = f"{decorated}\n\n{main}\n"
    methods = [_node(code, "function_definition", deposit), _node(code, "function_definition", withdraw)]
    _install_tree_sitter(
        monkeypatch,
        code,
        _node(code, "decorated_definition", decorated, _node(code, "class_definition", account, *methods)),
        _node(code, "function_definition", main),
    )

    assert _split(code, Language.PYTHON) == [decorated, main]


@pytest.mark.parametrize("language", [Language.JS, Language.TS, Language.CSHARP])
def test_tree_sitter_loads_grammars_named_differently(monkeypatch, language):
    method = "run() { return 1; }"
    first, second = f"class First {{ {method} }}", "class Second { }"
    code = f"{first}\n{second}\n"
    _install_tree_sitter(
        monkeypatch,
        code,
        _node(code, "class_declaration", first, _node(code, "method_definition", method)),
        _node(code, "class_declaration", second),
    )

    assert _split(code, language) == [first, second]


def test_tree_sitter_keeps_export_with_its_declaration(monkeypatch):
    first, second = "function first() { }", "export function second() { }"
    code = f"{first}\n{second}\n"
    declaration = _node(code, "function_declaration", "function second() { }")
    _install_tree_sitter(
        monkeypatch,
        code,
        _node(code, "function_declaration", first),
        _node(code, "export_statement", second, declaration),
    )

    assert _split(code, Language.TS) == [first, second]


def _incompatible_get_parser(grammar):
    raise TypeError("__init__() takes exactly 1 argument (2 given)")


@pytest.mark.parametrize(
    ("package", "language", "reason"),
    [
        (None, Language.PYTHON, "cannot be imported"),
        (SimpleNamespace(get_parser=_incompatible_get_parser), Language.PYTHON, "tree-sitter<0.22"),
        ("without_grammar", Language.PROTO, "no 'proto' grammar"),
    ],
)
def test_tree_sitter_uses_regex_separators_when_parser_cannot_load(monkeypatch, caplog, package, language, reason):
    code = "def foo():\n    return 1\n\ndef bar():\n    return 2\n"
    if package == "without_grammar":
        _install_tree_sitter(monkeypatch, code)
    else:
        monkeypatch.setitem(sys.modules, "tree_sitter_languages", package)

    with caplog.at_level(logging.WARNING, logger="dynamiq.utils.logger"):
        chunks = _split(code, language, chunk_size=30)

    assert chunks == _split(code, language, parser=CodeParser.REGEX, chunk_size=30)
    assert len(chunks) > 1
    assert reason in caplog.text
