import json
import uuid

import requests_mock

from dynamiq import Workflow, connections
from dynamiq.flows import Flow
from dynamiq.nodes.rankers import AssetFeedReranker
from dynamiq.runnables import RunnableStatus
from dynamiq.types import Document

URL = "https://api.assetfeed.com/api/v1/models/rerank"


def _workflow(**node_kwargs):
    connection = connections.AssetFeed(id=str(uuid.uuid4()), api_key="test-key")
    return Workflow(id=str(uuid.uuid4()), flow=Flow(nodes=[AssetFeedReranker(connection=connection, **node_kwargs)]))


def test_assetfeed_reranker_orders_documents_and_sends_request():
    documents = [Document(content="Hamburgers are fast food"), Document(content="Pizza is an Italian dish")]
    wf = _workflow(top_k=2)

    with requests_mock.Mocker() as m:
        m.post(URL, json={"results": [{"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.2}]})
        response = wf.run(input_data={"query": "pizza", "documents": documents})

        request = m.request_history[0]
        assert request.headers["Authorization"] == "Bearer test-key"
        assert json.loads(request.body) == {
            "model": "assetfeed/assetfeed-rerank-v1",
            "query": "pizza",
            "documents": [d.content for d in documents],
            "top_n": 2,
        }

    assert response.status == RunnableStatus.SUCCESS
    output = response.output[wf.flow.nodes[0].id]["output"]["documents"]
    assert [(d["content"], d["score"]) for d in output] == [
        ("Pizza is an Italian dish", 0.9),
        ("Hamburgers are fast food", 0.2),
    ]


def test_assetfeed_reranker_sends_at_most_100_documents():
    documents = [Document(content=f"doc {i}") for i in range(120)]
    wf = _workflow(top_k=150)

    with requests_mock.Mocker() as m:
        m.post(URL, json={"results": [{"index": 0, "relevance_score": 0.5}]})
        wf.run(input_data={"query": "q", "documents": documents})
        body = json.loads(m.request_history[0].body)

    assert len(body["documents"]) == 100
    assert body["top_n"] == 100


def test_assetfeed_reranker_empty_documents_makes_no_request():
    wf = _workflow()

    with requests_mock.Mocker() as m:
        response = wf.run(input_data={"query": "q", "documents": []})
        assert m.call_count == 0

    assert response.output[wf.flow.nodes[0].id]["output"] == {"documents": []}


def test_assetfeed_reranker_http_error_fails_node():
    wf = _workflow()

    with requests_mock.Mocker() as m:
        m.post(URL, status_code=402, json={"message": "no credits"})
        response = wf.run(input_data={"query": "q", "documents": [Document(content="a")]})

    assert response.output[wf.flow.nodes[0].id]["status"] == RunnableStatus.FAILURE.value
