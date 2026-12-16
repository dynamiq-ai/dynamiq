import sys
from typing import Any, Literal

from dynamiq.components.embedders.base import BaseEmbedder
from dynamiq.connections import Cohere as CohereConnection
from dynamiq.utils.litellm import on_litellm_import


class _PlainTextEncoding:
    """A tiktoken encoding that counts text spelling a special token, such as "<|endoftext|>", as plain text."""

    def __init__(self, encoding: Any):
        self._encoding = encoding

    def encode(self, text: str, *args: Any, **kwargs: Any) -> list[int]:
        kwargs.setdefault("disallowed_special", ())
        return self._encoding.encode(text, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._encoding, name)


def _count_special_token_text_as_plain_text() -> None:
    """Make LiteLLM count the tokens of an input that spells a special token.

    LiteLLM counts a Cohere embedding's input tokens with tiktoken's default, which raises on text such as
    "<|endoftext|>", so a document that mentions one failed its whole batch after Cohere had embedded it.

    ``litellm.encoding`` is process-global, so this changes every litellm token count, not only Cohere's. That is
    safe: the wrapper only stops ``encode`` from raising on such text and counts it as the plain text it is, and a
    caller that passes its own ``disallowed_special`` still gets it.
    """
    litellm = sys.modules["litellm"]
    if not isinstance(litellm.encoding, _PlainTextEncoding):
        litellm.encoding = _PlainTextEncoding(litellm.encoding)


on_litellm_import(_count_special_token_text_as_plain_text)


class CohereEmbedder(BaseEmbedder):
    """
    Initializes the CohereEmbedder component with given configuration.

    Attributes:
        connection (CohereConnection): The connection to the  Cohere API. A new connection
            is created if none is provided.
        model (str): The model name to use for embedding. Defaults to "cohere/embed-v4.0".
        input_type (str): Specifies the type of input you're giving to the model. Defaults to "search_query"
    """
    connection: CohereConnection
    model: str = "cohere/embed-v4.0"
    input_type: str = "search_query"
    truncate: Literal["NONE", "START", "END"] = "NONE"
    truncation_enabled: bool = False

    def __init__(self, **kwargs):
        if kwargs.get("client") is None and kwargs.get("connection") is None:
            kwargs["connection"] = CohereConnection()
        super().__init__(**kwargs)

    @property
    def embed_params(self) -> dict:
        params = super().embed_params
        params["input_type"] = self.input_type
        if self.truncate:
            params["truncate"] = self.truncate
        if self.dimensions:
            params["dimensions"] = self.dimensions

        return params
