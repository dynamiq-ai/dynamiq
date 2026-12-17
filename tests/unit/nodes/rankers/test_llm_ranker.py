from unittest.mock import patch

import pytest
from litellm import ModelResponse

from dynamiq import connections
from dynamiq.nodes.llms import OpenAI
from dynamiq.nodes.llms.base import BaseLLM
from dynamiq.nodes.rankers import LLMDocumentRanker
from dynamiq.runnables import RunnableConfig, RunnableResult, RunnableStatus
from dynamiq.runnables.base import RunnableResultError
from dynamiq.types import Document
from dynamiq.types.cancellation import CanceledException


def _ranker(top_k: int) -> LLMDocumentRanker:
    llm = OpenAI(model="gpt-4o-mini", connection=connections.OpenAI(api_key="test-key"))
    return LLMDocumentRanker(llm=llm, top_k=top_k)


def test_llm_ranker_respects_top_k():
    documents = [Document(content=f"doc {i}") for i in range(6)]
    ranker = _ranker(top_k=2)

    with patch.object(LLMDocumentRanker, "call_llm", return_value="Yes"):
        result = ranker.perform_llm_ranking("query", documents, RunnableConfig())

    assert [d.content for d in result] == ["doc 0", "doc 1"]


def test_llm_ranker_returns_fewer_than_top_k_when_few_selected():
    documents = [Document(content=f"doc {i}") for i in range(4)]
    ranker = _ranker(top_k=3)

    # call_llm runs in a thread pool, so answer by passage rather than by call order.
    def answer(input_data, *args, **kwargs):
        return "Yes" if input_data["passage"] == "doc 1" else "No"

    with patch.object(LLMDocumentRanker, "call_llm", side_effect=answer):
        result = ranker.perform_llm_ranking("query", documents, RunnableConfig())

    assert [d.content for d in result] == ["doc 1"]


def _replying(reply_for_passage):
    def completion(*args, **kwargs):
        prompt = kwargs["messages"][-1]["content"]
        passage = next(f"doc {i}" for i in range(10) if f"doc {i}" in prompt)
        response = ModelResponse()
        response["choices"][0]["message"]["content"] = reply_for_passage(passage)
        return response

    return completion


def _rank(reply_for_passage, count: int = 3):
    documents = [Document(content=f"doc {i}") for i in range(count)]
    with patch.object(BaseLLM, "_completion", side_effect=_replying(reply_for_passage)):
        return _ranker(top_k=count).run(input_data={"query": "query", "documents": documents})


@pytest.mark.parametrize(
    "reply",
    [
        "Yes",
        "Yes.",
        "yes",
        "'Yes'",
        "Answer: Yes",
        "Final answer: 'Yes'",
        "Yes\n",
        "**Yes**",
        "The passage names the policy.\nFinal answer: Yes",
        "The answer is Yes",
        "The final answer is: Yes.",
        '{"prediction": "Yes"}',
        ["Yes"],
        [{"type": "text", "text": "Yes"}],
    ],
)
def test_llm_ranker_keeps_documents_for_any_spelling_of_yes(reply):
    result = _rank(lambda passage: reply)

    assert result.status == RunnableStatus.SUCCESS
    assert [d.content for d in result.output["documents"]] == ["doc 0", "doc 1", "doc 2"]


@pytest.mark.parametrize(
    "reply",
    [
        "No",
        "no.",
        "Answer: No",
        "Yesterday",
        "I cannot tell",
        "",
        "Yes or No? No.",
        "Final answer: 'Yes' or 'No' -> No",
        "yes/no",
        "The passage mentions yes votes.\nFinal answer: No",
        "The answer is No",
        "Yes or No: No",
        "Yes\nFinal answer: No",
        "Yes, but not relevant.\nFinal answer: No",
        "No. Yes is wrong",
    ],
)
def test_llm_ranker_drops_documents_without_a_yes(reply):
    result = _rank(lambda passage: reply)

    assert result.status == RunnableStatus.SUCCESS
    assert result.output["documents"] == []


def test_llm_ranker_drops_only_the_document_whose_llm_call_failed():
    def reply(passage):
        if passage == "doc 1":
            raise RuntimeError("rate limited")
        return "Yes"

    result = _rank(reply)

    assert result.status == RunnableStatus.SUCCESS
    assert [d.content for d in result.output["documents"]] == ["doc 0", "doc 2"]


def test_llm_ranker_fails_when_every_llm_call_fails():
    def reply(passage):
        raise RuntimeError("invalid key")

    result = _rank(reply)

    assert result.status == RunnableStatus.FAILURE


def test_llm_ranker_is_canceled_when_its_llm_run_is_canceled():
    canceled = RunnableResult(
        status=RunnableStatus.CANCELED,
        input={},
        output=None,
        error=RunnableResultError(type=CanceledException, message="canceled"),
    )
    documents = [Document(content=f"doc {i}") for i in range(2)]

    with patch.object(OpenAI, "run", return_value=canceled):
        result = _ranker(top_k=2).run(input_data={"query": "query", "documents": documents})

    assert result.status == RunnableStatus.CANCELED
