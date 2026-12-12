import uuid
from unittest.mock import MagicMock, patch

import pytest

from dynamiq import connections
from dynamiq.checkpoints.types import RunPausedException
from dynamiq.nodes.agents.exceptions import ToolExecutionException
from dynamiq.nodes.embedders import OpenAITextEmbedder
from dynamiq.nodes.retrievers import WeaviateDocumentRetriever
from dynamiq.nodes.retrievers.retriever import VectorStoreRetriever, VectorStoreRetrieverInputSchema
from dynamiq.runnables import RunnableConfig, RunnableResult, RunnableStatus
from dynamiq.runnables.base import RunnableResultError
from dynamiq.storages.vector import WeaviateVectorStore
from dynamiq.types import Document
from dynamiq.types.cancellation import CanceledException, CancellationConfig, CancellationToken


def _retriever(**kwargs) -> VectorStoreRetriever:
    defaults = {
        "skip_empty_metadata": True,
        "is_optimized_for_agents": False,
    }
    return VectorStoreRetriever.model_construct(**(defaults | kwargs))


def test_format_content_skips_empty_metadata_and_rounds_score():
    retriever = _retriever()
    document = Document(
        content="Relevant chunk text.",
        score=0.756173968315,
        metadata={
            "doi": None,
            "file_path": "kb-uae-adgm-payroll-and-taxation.pdf",
            "title": "Payroll and Taxation",
            "city": "",
            "property": "Payroll",
        },
    )

    content = retriever.format_content([document])

    assert "Score: 0.756" in content
    assert "Doi:" not in content
    assert "City:" not in content
    assert content.index("File Path:") < content.index("Property:")


def test_format_content_metadata_fields_are_an_allowlist():
    retriever = _retriever()
    document = Document(
        content="Relevant chunk text.",
        score=0.9,
        metadata={
            "file_path": "source.pdf",
            "title": "Allowed title",
            "property": "Hidden property",
        },
    )

    content = retriever.format_content([document], metadata_fields=["title"])

    assert "Title: Allowed title" in content
    assert "File Path:" not in content
    assert "Property:" not in content
    assert "Score:" not in content


def test_format_content_empty_metadata_fields_does_not_fallback_to_all_metadata():
    retriever = _retriever()
    document = Document(
        content="Relevant chunk text.",
        score=0.9,
        metadata={
            "title": "Hidden title",
            "property": "Hidden property",
        },
    )

    content = retriever.format_content([document], metadata_fields=["", "missing"])

    assert "No metadata available." in content
    assert "Score:" not in content
    assert "Hidden title" not in content
    assert "Hidden property" not in content


def test_format_content_uses_retrieved_source_delimiters():
    retriever = _retriever(is_optimized_for_agents=True)
    document = Document(
        content="Agent-visible chunk.",
        score=0.91234,
        metadata={
            "file_path": "source.pdf",
            "title": None,
            "property": "Hidden property",
        },
    )

    content = retriever.format_content(
        [document],
        metadata_fields=["score", "file_path"],
    )

    assert content.startswith("--- Retrieved Source 1 ---\n")
    assert "Metadata:\nScore: 0.912" in content
    assert "\n\nContent:\nAgent-visible chunk." in content
    assert content.endswith("--- End Source 1 ---")
    assert "Score: 0.912" in content
    assert "File Path: source.pdf" in content
    assert "Hidden property" not in content
    assert "==" not in content


def test_agent_metadata_defaults_exclude_file_paths_and_ignore_missing_fields():
    retriever = _retriever(is_optimized_for_agents=True)
    document = Document(
        content="Agent-visible chunk.",
        score=0.91,
        metadata={
            "title": "Source Title",
            "file_path": "internal/path/source.pdf",
            "url": "https://example.com/source",
        },
    )

    content = retriever.format_content(
        [document],
        metadata_fields=retriever._resolve_formatted_metadata_fields(),
    )

    assert "Title: Source Title" in content
    assert "Url: https://example.com/source" in content
    assert "File Path:" not in content
    assert "Source Url:" not in content


def test_metadata_fields_named_explicitly_are_shown_even_ids():
    retriever = _retriever(is_optimized_for_agents=True, agent_metadata_fields=["title", "doc_id"])
    document = Document(content="Chunk.", metadata={"title": "Plan", "doc_id": "dsid_1", "chunk_id": "c-7"})

    content = retriever.format_content([document], metadata_fields=retriever._resolve_formatted_metadata_fields())

    # An agent that cites documents, or searches within one by its id, needs the id it was configured to see.
    assert "Doc Id: dsid_1" in content
    assert "c-7" not in content


def test_all_metadata_leaves_out_ids_and_access_control_lists():
    retriever = _retriever(is_optimized_for_agents=True, agent_metadata_fields=None)
    document = Document(
        content="Chunk.",
        metadata={"title": "Plan", "file_id": "f-1", "dynamiq_item_acl": ["external_user:bob@acme.com"]},
    )

    content = retriever.format_content([document], metadata_fields=retriever._resolve_formatted_metadata_fields())

    assert "Title: Plan" in content
    assert "f-1" not in content
    assert "bob@acme.com" not in content


def test_format_content_strips_outer_content_whitespace_only():
    retriever = _retriever(is_optimized_for_agents=True)
    document = Document(
        content="\n\nFirst paragraph.\n\nSecond paragraph.\n\n",
        score=0.5,
        metadata={"title": "Whitespace Example"},
    )

    content = retriever.format_content(
        [document],
        metadata_fields=retriever._resolve_formatted_metadata_fields(),
    )

    assert "Content:\nFirst paragraph.\n\nSecond paragraph.\n--- End Source 1 ---" in content


def _wired_retriever(**kwargs) -> VectorStoreRetriever:
    store = MagicMock(spec=WeaviateVectorStore)
    store.client = MagicMock()
    return VectorStoreRetriever(
        text_embedder=OpenAITextEmbedder(connection=connections.OpenAI(id=str(uuid.uuid4()), api_key="key")),
        document_retriever=WeaviateDocumentRetriever(vector_store=store, index_name="idx"),
        **kwargs,
    )


def _success(output: dict) -> RunnableResult:
    return RunnableResult(status=RunnableStatus.SUCCESS, input={}, output=output)


def test_cancel_during_embedding_ends_the_run_canceled():
    token = CancellationToken()

    def embed_and_cancel(self, input_data, **kwargs):
        token.cancel()
        return _success({"embedding": [0.1]})

    retriever_run = MagicMock(return_value=_success({"documents": []}))
    with (
        patch.object(OpenAITextEmbedder, "run", embed_and_cancel),
        patch.object(WeaviateDocumentRetriever, "run", retriever_run),
    ):
        result = _wired_retriever().run(
            input_data={"query": "q"}, config=RunnableConfig(cancellation=CancellationConfig(token=token))
        )

    assert result.status == RunnableStatus.CANCELED
    assert result.error.type is CanceledException
    retriever_run.assert_not_called()


def test_canceled_child_run_ends_the_run_canceled():
    canceled = RunnableResult(
        status=RunnableStatus.CANCELED,
        input={},
        output=None,
        error=RunnableResultError(type=CanceledException, message="canceled"),
    )
    with (
        patch.object(OpenAITextEmbedder, "run", return_value=_success({"embedding": [0.1]})),
        patch.object(WeaviateDocumentRetriever, "run", return_value=canceled),
    ):
        result = _wired_retriever().run(input_data={"query": "q"})

    assert result.status == RunnableStatus.CANCELED
    assert result.error.type is CanceledException


def test_pause_of_a_child_node_is_not_turned_into_a_tool_error():
    # Node.run reports a pause raised in a child's execute as a failed result, not as the exception.
    with patch.object(OpenAITextEmbedder, "execute", side_effect=RunPausedException("waiting for input")):
        result = _wired_retriever().run(input_data={"query": "q"})

    assert result.status == RunnableStatus.FAILURE
    assert result.error.type is RunPausedException
    assert result.error.recoverable is False


def test_filters_the_tool_cannot_combine_come_back_as_a_recoverable_tool_error():
    # An agent's LLM often writes filters in a store's native syntax; it gets the error back to correct them.
    result = _wired_retriever(filters={"tenant": "acme"}).run(
        input_data={"query": "q", "filters": {"year": {"$gte": 2020}}}
    )

    assert result.status == RunnableStatus.FAILURE
    assert result.error.recoverable is True
    assert "Cannot combine filters" in result.error.message


def test_child_failure_stays_a_recoverable_tool_error_with_its_cause():
    failed = RunnableResult(
        status=RunnableStatus.FAILURE,
        input={},
        output=None,
        error=RunnableResultError(type=ValueError, message="index missing"),
    )
    with (
        patch.object(OpenAITextEmbedder, "run", return_value=_success({"embedding": [0.1]})),
        patch.object(WeaviateDocumentRetriever, "run", return_value=failed),
    ):
        with pytest.raises(ToolExecutionException) as error:
            _wired_retriever().execute(VectorStoreRetrieverInputSchema(query="q"), config=RunnableConfig())

    assert error.value.recoverable is True
    assert "index missing" in str(error.value)
    assert error.value.__cause__ is not None
    assert "index missing" in str(error.value.__cause__)


def _hybrid_alpha_reaching_the_store(retriever_kwargs: dict, tool_kwargs: dict, input_data: dict) -> float:
    store = MagicMock(spec=WeaviateVectorStore)
    store.client = MagicMock()
    store._hybrid_retrieval.return_value = []
    tool = VectorStoreRetriever(
        text_embedder=OpenAITextEmbedder(connection=connections.OpenAI(id=str(uuid.uuid4()), api_key="key")),
        document_retriever=WeaviateDocumentRetriever(vector_store=store, index_name="idx", **retriever_kwargs),
        **tool_kwargs,
    )
    with patch.object(OpenAITextEmbedder, "run", return_value=_success({"embedding": [0.1]})):
        result = tool.run(input_data={"query": "q"} | input_data)

    assert result.status == RunnableStatus.SUCCESS
    return store._hybrid_retrieval.call_args.kwargs["alpha"]


@pytest.mark.parametrize(
    "retriever_kwargs, tool_kwargs, input_data, expected",
    [
        ({"alpha": 1.0}, {}, {}, 1.0),
        ({}, {}, {}, 0.5),
        ({"alpha": 1.0}, {"alpha": 0.2}, {}, 0.2),
        ({"alpha": 1.0}, {"alpha": 0.2}, {"alpha": 0.0}, 0.0),
    ],
    ids=["store-retriever-alpha", "default", "tool-alpha", "input-alpha"],
)
def test_alpha_applies_the_most_specific_setting(retriever_kwargs, tool_kwargs, input_data, expected):
    assert _hybrid_alpha_reaching_the_store(retriever_kwargs, tool_kwargs, input_data) == expected


def test_input_filters_narrow_the_tool_filters_instead_of_replacing_them():
    retriever_run = MagicMock(return_value=_success({"documents": []}))
    with (
        patch.object(OpenAITextEmbedder, "run", return_value=_success({"embedding": [0.1]})),
        patch.object(WeaviateDocumentRetriever, "run", retriever_run),
    ):
        result = _wired_retriever(filters={"tenant": "acme"}).run(
            input_data={"query": "q", "filters": {"source": "wiki"}}
        )

    assert result.status == RunnableStatus.SUCCESS
    assert retriever_run.call_args.kwargs["input_data"]["filters"] == {
        "operator": "AND",
        "conditions": [
            {"field": "tenant", "operator": "==", "value": "acme"},
            {"field": "source", "operator": "==", "value": "wiki"},
        ],
    }


def test_unset_alpha_is_left_out_of_the_saved_node_for_earlier_versions_to_load():
    # Earlier versions type alpha as a number and fail to load a workflow that saved it as null.
    assert "alpha" not in _wired_retriever().to_dict()
    assert _wired_retriever(alpha=0.3).to_dict()["alpha"] == 0.3
