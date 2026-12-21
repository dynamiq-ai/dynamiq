"""
Retrieval-augmented answers over Elasticsearch.

Indexing converts an HTML article, splits it, embeds the chunks with OpenAI and writes them to Elasticsearch.
Retrieval embeds the question, finds the closest chunks and has an LLM answer from them.

Set OPENAI_API_KEY, and ELASTICSEARCH_URL with ELASTICSEARCH_API_KEY or ELASTICSEARCH_USERNAME and
ELASTICSEARCH_PASSWORD (or ELASTICSEARCH_CLOUD_ID for Elastic Cloud).
"""

from io import BytesIO
from pathlib import Path

from dynamiq import Workflow
from dynamiq.connections import Elasticsearch as ElasticsearchConnection
from dynamiq.connections import OpenAI as OpenAIConnection
from dynamiq.nodes.converters import HTMLConverter
from dynamiq.nodes.embedders import OpenAIDocumentEmbedder, OpenAITextEmbedder
from dynamiq.nodes.llms import OpenAI
from dynamiq.nodes.retrievers import ElasticsearchDocumentRetriever
from dynamiq.nodes.splitters.document import DocumentSplitter
from dynamiq.nodes.writers import ElasticsearchDocumentWriter
from dynamiq.prompts import Message, Prompt

ARTICLE = Path(__file__).resolve().parents[2] / "tools" / "extra_data" / "file.html"
INDEX_NAME = "support-articles"

es_connection = ElasticsearchConnection()
openai_connection = OpenAIConnection()

PROMPT = """Answer the question from the context only. If the context does not answer it, say so.

Question: {{ query }}

Context:
{% for document in documents %}
- {{ document.content }}
{% endfor %}
"""


def index(path: Path) -> int:
    """Convert, split, embed and write one file; return how many chunks were written."""
    workflow = Workflow()
    converter = HTMLConverter()
    splitter = DocumentSplitter(split_by="passage", split_length=2).inputs(documents=converter.outputs.documents)
    splitter.depends_on(converter)
    embedder = OpenAIDocumentEmbedder(connection=openai_connection, model="text-embedding-3-small")
    embedder.inputs(documents=splitter.outputs.documents).depends_on(splitter)
    writer = ElasticsearchDocumentWriter(
        connection=es_connection, index_name=INDEX_NAME, dimension=1536, create_if_not_exist=True
    )
    writer.inputs(documents=embedder.outputs.documents).depends_on(embedder)
    workflow.flow.add_nodes([converter, splitter, embedder, writer])

    file = BytesIO(path.read_bytes())
    file.name = path.name
    result = workflow.run(input_data={"files": [file], "metadata": [{"filename": path.name}]})
    if result.status.value != "success":
        raise RuntimeError(f"Indexing failed: {result.output}")
    return result.output[writer.id]["output"]["upserted_count"]


def answer(question: str) -> str:
    """Retrieve the closest chunks and answer the question from them."""
    workflow = Workflow()
    embedder = OpenAITextEmbedder(connection=openai_connection, model="text-embedding-3-small")
    retriever = ElasticsearchDocumentRetriever(connection=es_connection, index_name=INDEX_NAME, top_k=3)
    retriever.inputs(query_embedding=embedder.outputs.embedding).depends_on(embedder)
    llm = OpenAI(
        connection=openai_connection,
        model="gpt-6.1-sol",
        prompt=Prompt(messages=[Message(content=PROMPT, role="user")]),
    )
    llm.inputs(documents=retriever.outputs.documents, query=embedder.outputs.query).depends_on([retriever, embedder])
    workflow.flow.add_nodes([embedder, retriever, llm])

    result = workflow.run(input_data={"query": question})
    if result.status.value != "success":
        raise RuntimeError(f"Retrieval failed: {result.output}")
    return result.output[llm.id]["output"]["content"]


def main():
    print(f"Indexed {index(ARTICLE)} chunks of {ARTICLE.name}")
    for question in (
        "Can a customer add an item to an order that is already in transit?",
        "Which members get free shipping on a separate order?",
    ):
        print(f"\nQuestion: {question}\nAnswer: {answer(question)}")


if __name__ == "__main__":
    main()
