import pytest

from dynamiq.nodes.node import InputTransformer, OutputTransformer
from dynamiq.nodes.operators import Pass
from dynamiq.runnables import RunnableStatus
from dynamiq.utils.jsonpath import filter, filter_all, mapper

DATA = {"question": "hi", "a": {"b": 1}}

# Text that jsonpath-ng cannot even split into tokens.
UNLEXABLE_LITERALS = [
    "user's question",
    'say "hi',
    "openai/gpt-4o",
    "N/A",
    "cost > 5",
    "{{ template }}",
    "¿Qué tal?",
    "@bob's",
    "it's a || b",
]


@pytest.mark.parametrize("literal", UNLEXABLE_LITERALS)
def test_mapper_keeps_a_literal_that_cannot_be_lexed(literal):
    assert mapper(DATA, {"text": literal, "value": "$.a.b"}) == {"text": literal, "value": 1}


@pytest.mark.parametrize("path", ["$.a/b", "$.a.'b", "@.it's"])
def test_mapper_refuses_a_mistyped_path(path):
    """The text of a path never becomes the value of the field."""
    with pytest.raises(ValueError, match="Error in jsonpath during parsing"):
        mapper(DATA, {"value": path})


@pytest.mark.parametrize("select", [filter, filter_all])
def test_filters_refuse_an_expression_that_cannot_be_lexed(select):
    with pytest.raises(ValueError, match="must be a jsonpath"):
        select(DATA, "$.a/b")


def test_node_runs_with_literals_in_its_transformers():
    node = Pass(
        input_transformer=InputTransformer(selector={"query": "What's new?", "question": "$.question"}),
        output_transformer=OutputTransformer(selector={"query": "$.query", "model": "openai/gpt-4o"}),
    )

    result = node.run(input_data=DATA)

    assert result.status == RunnableStatus.SUCCESS
    assert result.output == {"query": "What's new?", "model": "openai/gpt-4o"}
