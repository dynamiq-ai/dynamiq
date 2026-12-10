from typing import Any, ClassVar, Literal

from pydantic import BaseModel, Field

from dynamiq.connections import AssetFeed as AssetFeedConnection
from dynamiq.nodes.node import ConnectionNode, NodeGroup, ensure_config
from dynamiq.runnables import RunnableConfig
from dynamiq.types import Document
from dynamiq.types.cancellation import check_cancellation
from dynamiq.utils.logger import logger
from dynamiq.utils.user_agent import USER_AGENT

MAX_DOCUMENTS = 100
REQUEST_TIMEOUT_SECONDS = 60


class AssetFeedRerankerInputSchema(BaseModel):
    query: str = Field(..., description="Parameter to provide query for ranking.")
    documents: list[Document] = Field(..., description="Parameter to provide list of documents.")


class AssetFeedReranker(ConnectionNode):
    """
    Reranks documents by relevance to a query with the AssetFeed rerank model.

    Attributes:
        group (Literal[NodeGroup.RANKERS]): The group the node belongs to.
        name (str): The name of the node.
        top_k (int): The number of top documents to return.
        model (str): The AssetFeed rerank model.
        threshold (float): Documents with a relevance score at or below this value are dropped.
        connection (AssetFeedConnection): The AssetFeed connection.

    The API accepts up to 100 documents per request, so only the first 100 are scored.
    """

    group: Literal[NodeGroup.RANKERS] = NodeGroup.RANKERS
    name: str = "assetfeed-reranker"
    top_k: int = 5
    model: str = "assetfeed/assetfeed-rerank-v1"
    threshold: float = 0
    connection: AssetFeedConnection
    input_schema: ClassVar[type[AssetFeedRerankerInputSchema]] = AssetFeedRerankerInputSchema

    def execute(
        self, input_data: AssetFeedRerankerInputSchema, config: RunnableConfig = None, **kwargs
    ) -> dict[str, Any]:
        config = ensure_config(config)
        check_cancellation(config)
        self.run_on_node_execute_run(config.callbacks, **kwargs)

        documents = input_data.documents[:MAX_DOCUMENTS]
        if len(input_data.documents) > MAX_DOCUMENTS:
            logger.warning(
                f"Node {self.name} - {self.id}: Only the first {MAX_DOCUMENTS} of "
                f"{len(input_data.documents)} documents are reranked"
            )
        if not documents:
            logger.warning(f"Node {self.name} - {self.id}: No documents provided for reranking")
            return {"documents": []}

        response = self.client.post(
            f"{self.connection.url.rstrip('/')}/rerank",
            headers={**self.connection.headers, "User-Agent": USER_AGENT},
            json={
                "model": self.model,
                "query": input_data.query,
                "documents": [doc.content for doc in documents],
                "top_n": min(self.top_k, len(documents)),
            },
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()

        reranked_documents = []
        for result in response.json()["results"]:
            doc = documents[result["index"]]
            doc.score = result["relevance_score"]
            if doc.score > self.threshold:
                reranked_documents.append(doc)

        logger.debug(f"Node {self.name} - {self.id}: Successfully reranked {len(reranked_documents)} documents")
        return {"documents": reranked_documents[: self.top_k]}
