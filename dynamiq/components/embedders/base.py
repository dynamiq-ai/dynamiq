import asyncio
from typing import Any, Callable

from pydantic import BaseModel, Field, PrivateAttr

from dynamiq.connections import BaseConnection
from dynamiq.types import Document
from dynamiq.utils import TruncationMethod, truncate_text_for_embedding
from dynamiq.utils.litellm import get_litellm
from dynamiq.utils.logger import logger
from dynamiq.utils.utils import EMBEDDING_MAX_INPUT_TOKENS, fits_without_tokenizing


class InvalidEmbeddingError(ValueError):
    """Error raised when an embedding is invalid, including empty, null, or malformed embeddings."""

    pass


class DocumentEmbeddingValidationError(ValueError):
    """Error raised when document embeddings validation fails."""

    pass


class BaseEmbedder(BaseModel):
    """
    Initializes the Embedder component with given configuration.

    Attributes:
        connection (Optional[BaseConnection]): The connection to the  API. A new connection
            is created if none is provided.
        model (str): The model name to use for embedding.
        prefix (str): A prefix string to prepend to each document text before embedding.
        suffix (str): A suffix string to append to each document text after embedding.
        batch_size (int): The number of documents to encode in a single batch.
        meta_fields_to_embed (Optional[list[str]]): A list of document meta fields to embed alongside
            the document text.
        embedding_separator (str): The separator string used to join document text with meta fields
            for embedding.
        truncate(str): truncate embeddings that are too long from start or end, ("NONE"|"START"|"END").
            Passing "START" will discard the start of the input. "END" will discard the end of the input. In both
            cases, input is discarded until the remaining input is exactly the maximum input token length
            for the model. If "NONE" is selected, when the input exceeds the maximum input token length
            an error will be returned.
        input_type(str):specifies the type of input you're giving to the model. Supported values are
            "search_document", "search_query", "classification" and "clustering".
        dimensions(int):he number of dimensions the resulting output embeddings should have.
            Only supported in OpenAI/Azure text-embedding-3 and later models.
        truncation_enabled(bool): Whether to enable automatic text truncation for long inputs that exceed
            the embedding model's token limits. Defaults to True.
        max_input_tokens(int): Maximum number of tokens allowed for input text, counted with cl100k_base. If text
            exceeds this limit and truncation_enabled is True, the text will be truncated. Defaults to 8191, the input
            limit of OpenAI's embedding models.
        truncation_method(TruncationMethod): Method to use for truncation when text exceeds max_input_tokens.
            Options: TruncationMethod.START, TruncationMethod.END, TruncationMethod.MIDDLE.
            Defaults to TruncationMethod.MIDDLE.

    """

    @staticmethod
    def validate_embedding(embedding: Any) -> None:
        """
        Validates that an embedding is valid.

        Args:
            embedding: The embedding vector to validate

        Raises:
            InvalidEmbeddingError: If the embedding is None, empty, or malformed
        """
        try:
            if embedding is None:
                raise InvalidEmbeddingError("Embedding is None")

            if len(embedding) == 0:
                raise InvalidEmbeddingError("Embedding is empty (zero length)")
        except (TypeError, AttributeError):
            raise InvalidEmbeddingError("Embedding has no length attribute or is not iterable")

    @staticmethod
    def validate_document_embeddings(documents: Any) -> None:
        """
        Validates embeddings for a list of documents.

        Args:
            documents: List of documents with embeddings

        Raises:
            DocumentEmbeddingValidationError: If any document embedding is invalid
        """
        if not documents:
            return

        try:
            for i, doc in enumerate(documents):
                if not hasattr(doc, "embedding") or doc.embedding is None:
                    raise DocumentEmbeddingValidationError(f"Document at index {i} has no embedding")

                try:
                    BaseEmbedder.validate_embedding(doc.embedding)
                except InvalidEmbeddingError as e:
                    raise DocumentEmbeddingValidationError(f"Document at index {i}: {str(e)}")
        except (TypeError, AttributeError):
            raise DocumentEmbeddingValidationError("Documents is not iterable or has incorrect structure")
    model: str
    connection: BaseConnection
    prefix: str = ""
    suffix: str = ""
    batch_size: int = Field(default=32, gt=0)
    meta_fields_to_embed: list[str] | None = Field(default_factory=list)
    embedding_separator: str = "\n"
    truncate: str | None = None
    input_type: str | None = None
    dimensions: int | None = None
    truncation_enabled: bool = True
    max_input_tokens: int = EMBEDDING_MAX_INPUT_TOKENS
    truncation_method: TruncationMethod = TruncationMethod.MIDDLE
    client: Any | None = None

    _embedding: Callable = PrivateAttr()
    _aembedding: Callable = PrivateAttr()

    def __init__(self, *args, **kwargs):
        super().__init__(**kwargs)
        litellm = get_litellm()
        self._embedding = litellm.embedding
        self._aembedding = litellm.aembedding

    @property
    def embed_params(self) -> dict:
        if self.client is not None:
            return {"client": self.client}
        return self.connection.conn_params

    @property
    def embed_params_async(self) -> dict:
        """Params for the async embedding call."""
        params = dict(self.embed_params)

        client = params.pop("client", None)

        if self.client is not None and client is self.client and self.connection is not None:
            params.update(self.connection.conn_params)

        return params

    def _apply_text_truncation(self, text: str) -> str:
        """
        Apply text truncation if enabled and text exceeds max_input_tokens.

        Args:
            text: The text to potentially truncate

        Returns:
            Original or truncated text
        """
        if not self.truncation_enabled or not text:
            return text

        return truncate_text_for_embedding(
            text=text, max_tokens=self.max_input_tokens, truncation_method=self.truncation_method
        )

    async def _apply_text_truncation_async(self, texts: list[str]) -> list[str]:
        """Truncate the texts, tokenizing long ones in a thread, as their CPU time would hold up the event loop.

        Most texts are short enough to need no tokenizer, and stay on the loop: the default thread pool also runs
        synchronous nodes, so waiting for one of its threads can take longer than the work itself.
        """
        if not self.truncation_enabled or all(fits_without_tokenizing(text, self.max_input_tokens) for text in texts):
            return [self._apply_text_truncation(text) for text in texts]
        return await asyncio.to_thread(lambda: [self._apply_text_truncation(text) for text in texts])

    def embed_text(self, text: str) -> dict:
        """
        Embeds a single string using the Embedder model specified during the initialization of the component.

        Args:
            text (str): The text string to be embedded.

        Returns:
            dict: A dictionary containing:
                - 'embedding': A list representing the embedding vector of the input text.
                - 'meta': A dictionary with metadata information about the model usage.

        Raises:
            TypeError: If input is not a string
            ValueError: If the embedding response is invalid
        """
        if not isinstance(text, str):
            msg = (
                "TextEmbedder expects a string as input."
                "In case you want to embed a list of Documents, please use the DocumentEmbedder."
            )
            raise TypeError(msg)
        if not text.strip():
            raise ValueError("TextEmbedder requires non-empty text.")

        text_to_embed = self.prefix + text + self.suffix
        text_to_embed = text_to_embed.replace("\n", " ")
        text_to_embed = self._apply_text_truncation(text_to_embed)

        response = self._embedding(model=self.model, input=[text_to_embed], **self.embed_params)

        meta = {"model": response.model, "usage": dict(response.usage)}
        embedding = response.data[0]["embedding"]

        try:
            self.validate_embedding(embedding)
        except InvalidEmbeddingError as e:
            logger.error(f"Invalid embedding returned by model {self.model}: {str(e)}")
            raise ValueError(f"Invalid embedding returned by the model: {str(e)}")

        return {"embedding": embedding, "meta": meta}

    async def embed_text_async(self, text: str) -> dict:
        """Async mirror of :meth:`embed_text`. Uses ``litellm.aembedding``.

        Args:
            text (str): The text string to be embedded.

        Returns:
            dict: Same shape as :meth:`embed_text`.

        Raises:
            TypeError: If input is not a string.
            ValueError: If the embedding response is invalid.
        """
        if not isinstance(text, str):
            msg = (
                "TextEmbedder expects a string as input."
                "In case you want to embed a list of Documents, please use the DocumentEmbedder."
            )
            raise TypeError(msg)
        if not text.strip():
            raise ValueError("TextEmbedder requires non-empty text.")

        text_to_embed = self.prefix + text + self.suffix
        text_to_embed = text_to_embed.replace("\n", " ")
        [text_to_embed] = await self._apply_text_truncation_async([text_to_embed])

        response = await self._aembedding(model=self.model, input=[text_to_embed], **self.embed_params_async)

        meta = {"model": response.model, "usage": dict(response.usage)}
        embedding = response.data[0]["embedding"]

        try:
            self.validate_embedding(embedding)
        except InvalidEmbeddingError as e:
            logger.error(f"Invalid embedding returned by model {self.model}: {str(e)}")
            raise ValueError(f"Invalid embedding returned by the model: {str(e)}")

        return {"embedding": embedding, "meta": meta}

    @staticmethod
    def _is_embeddable(value: Any) -> bool:
        # A missing or empty value would only add a stray separator to the text.
        if value is None:
            return False
        if isinstance(value, str):
            return bool(value.strip())
        if isinstance(value, (list, tuple, set, dict)):
            return bool(value)
        return True

    def _prepare_documents_to_embed(self, documents: list[Document]) -> list[str]:
        """
        Prepare the texts to embed by concatenating the Document text with the metadata fields to embed.

        Args:
            documents (list[Document]): A list of Document objects to prepare for embedding.

        Returns:
            list[str]: A list of concatenated strings ready for embedding.
        """
        return [self._apply_text_truncation(text) for text in self._document_texts(documents)]

    def _document_texts(self, documents: list[Document]) -> list[str]:
        """The text to embed for each document, before truncation: its embedded metadata values, then its content."""
        texts: list[str] = []
        for doc in documents:
            metadata = doc.metadata or {}
            meta_values_to_embed = [
                str(metadata[key]) for key in self.meta_fields_to_embed or [] if self._is_embeddable(metadata.get(key))
            ]
            document_text = self.prefix + doc.content + self.suffix
            texts.append(self.embedding_separator.join(meta_values_to_embed + [document_text]))
        return texts

    def _embed_texts_batch(
        self, texts_to_embed: list[str], batch_size: int
    ) -> tuple[list[list[float]], dict[str, Any]]:
        """
        Embed a list of texts in batches.
        """
        all_embeddings = []
        meta: dict[str, Any] = {}
        embed_params = self.embed_params
        for i in range(0, len(texts_to_embed), batch_size):
            batch = texts_to_embed[i : i + batch_size]
            response = self._embedding(model=self.model, input=batch, **embed_params)
            embeddings = [el["embedding"] for el in response.data]
            all_embeddings.extend(embeddings)

            if "model" not in meta:
                meta["model"] = response.model
            if "usage" not in meta:
                meta["usage"] = dict(response.usage)
            else:
                meta["usage"]["prompt_tokens"] += response.usage.prompt_tokens
                meta["usage"]["total_tokens"] += response.usage.total_tokens

        return all_embeddings, meta

    async def _embed_texts_batch_async(
        self, texts_to_embed: list[str], batch_size: int
    ) -> tuple[list[list[float]], dict[str, Any]]:
        """Async mirror of :meth:`_embed_texts_batch`."""
        all_embeddings: list[list[float]] = []
        meta: dict[str, Any] = {}
        embed_params = self.embed_params_async
        for i in range(0, len(texts_to_embed), batch_size):
            batch = texts_to_embed[i : i + batch_size]
            response = await self._aembedding(model=self.model, input=batch, **embed_params)
            embeddings = [el["embedding"] for el in response.data]
            all_embeddings.extend(embeddings)

            if "model" not in meta:
                meta["model"] = response.model
            if "usage" not in meta:
                meta["usage"] = dict(response.usage)
            else:
                meta["usage"]["prompt_tokens"] += response.usage.prompt_tokens
                meta["usage"]["total_tokens"] += response.usage.total_tokens

        return all_embeddings, meta

    def embed_documents(self, documents: list[Document]) -> dict:
        """
        Embeds a list of documents and returns the embedded documents along with meta information.

        Args:
            documents (list[Document]): The documents to be embedded.

        Returns:
            dict: A dictionary containing:
                - 'documents' (list[Document]): Copies of the input documents with their embeddings populated.
                - 'meta' (dict): Metadata information about the embedding process.

        Raises:
            TypeError: If input is not a list of Documents
            ValueError: If the embedding response is invalid
        """
        if not isinstance(documents, list) or any(not isinstance(document, Document) for document in documents):
            msg = (
                "DocumentEmbedder expects a list of Documents as input."
                "In case you want to embed a string, please use the embed_text."
            )
            raise TypeError(msg)

        if not documents:
            return {"documents": [], "meta": {}}

        empty_index = next((index for index, document in enumerate(documents) if not document.content.strip()), None)
        if empty_index is not None:
            raise ValueError(f"DocumentEmbedder requires non-empty content at index {empty_index}.")

        texts_to_embed = self._prepare_documents_to_embed(documents=documents)

        embeddings, meta = self._embed_texts_batch(
            texts_to_embed=texts_to_embed, batch_size=self.batch_size
        )

        self._validate_embedding_batch(embeddings, expected_count=len(documents))

        # Copies, not the caller's documents: embedders fed the same documents would overwrite each other's vectors.
        # model_copy is shallow, so the metadata dict is copied too.
        embedded_documents = [
            doc.model_copy(update={"embedding": emb, "metadata": None if doc.metadata is None else dict(doc.metadata)})
            for doc, emb in zip(documents, embeddings)
        ]

        try:
            self.validate_document_embeddings(embedded_documents)
        except DocumentEmbeddingValidationError as e:
            logger.error(f"Invalid document embeddings returned by model {self.model}: {str(e)}")
            raise ValueError(f"Invalid document embeddings: {str(e)}")

        return {"documents": embedded_documents, "meta": meta}

    async def embed_documents_async(self, documents: list[Document]) -> dict:
        """Async mirror of :meth:`embed_documents`.

        Args:
            documents (list[Document]): The documents to be embedded.

        Returns:
            dict: Same shape as :meth:`embed_documents`.

        Raises:
            TypeError: If input is not a list of Documents.
            ValueError: If the embedding response is invalid.
        """
        if not isinstance(documents, list) or any(not isinstance(document, Document) for document in documents):
            msg = (
                "DocumentEmbedder expects a list of Documents as input."
                "In case you want to embed a string, please use the embed_text."
            )
            raise TypeError(msg)

        if not documents:
            return {"documents": [], "meta": {}}

        empty_index = next((index for index, document in enumerate(documents) if not document.content.strip()), None)
        if empty_index is not None:
            raise ValueError(f"DocumentEmbedder requires non-empty content at index {empty_index}.")

        texts_to_embed = await self._apply_text_truncation_async(self._document_texts(documents))

        embeddings, meta = await self._embed_texts_batch_async(
            texts_to_embed=texts_to_embed, batch_size=self.batch_size
        )

        self._validate_embedding_batch(embeddings, expected_count=len(documents))

        # Copies, not the caller's documents: embedders fed the same documents would overwrite each other's vectors.
        # model_copy is shallow, so the metadata dict is copied too.
        embedded_documents = [
            doc.model_copy(update={"embedding": emb, "metadata": None if doc.metadata is None else dict(doc.metadata)})
            for doc, emb in zip(documents, embeddings)
        ]

        try:
            self.validate_document_embeddings(embedded_documents)
        except DocumentEmbeddingValidationError as e:
            logger.error(f"Invalid document embeddings returned by model {self.model}: {str(e)}")
            raise ValueError(f"Invalid document embeddings: {str(e)}")

        return {"documents": embedded_documents, "meta": meta}

    def _validate_embedding_batch(self, embeddings: list[Any], expected_count: int) -> None:
        if len(embeddings) != expected_count:
            raise ValueError(f"Embedding provider returned {len(embeddings)} embeddings for {expected_count} inputs.")
        for index, embedding in enumerate(embeddings):
            if embedding is None:
                raise ValueError(f"Document at index {index} has no embedding")
            try:
                self.validate_embedding(embedding)
            except InvalidEmbeddingError as exc:
                raise ValueError(f"Invalid embedding at index {index}: {exc}") from exc
