from unittest.mock import Mock

from dynamiq import connections
from dynamiq.nodes.rankers import CohereReranker
from dynamiq.runnables import RunnableStatus
from dynamiq.types import Document


def test_reranking_leaves_the_input_documents_scores_unchanged():
    ranker = CohereReranker(connection=connections.Cohere(api_key="key"), top_k=2)
    ranker._rerank = Mock(
        return_value=Mock(results=[{"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.4}])
    )
    documents = [Document(content="Hamburgers", score=0.7), Document(content="Pizza", score=0.6)]

    result = ranker.run(input_data={"query": "pizza", "documents": documents})

    assert result.status == RunnableStatus.SUCCESS
    assert [(doc.content, doc.score) for doc in result.output["documents"]] == [("Pizza", 0.9), ("Hamburgers", 0.4)]
    assert [doc.score for doc in documents] == [0.7, 0.6]
