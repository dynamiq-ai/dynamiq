from typing import TYPE_CHECKING, ClassVar

from pydantic import field_validator

from dynamiq.connections import Ollama as OllamaConnection
from dynamiq.nodes.llms.base import BaseLLM, BaseLLMUsageData

if TYPE_CHECKING:
    from litellm import ModelResponse


class Ollama(BaseLLM):
    """Ollama LLM node.

    This class provides an implementation for the Ollama Language Model node.
    It supports both chat and completion endpoints through model prefixes.

    Attributes:
        MODEL_PREFIX (ClassVar[str | None]): Default model prefix applied when neither ollama/ nor ollama_chat/ is set.
        VALID_MODEL_PREFIXES (ClassVar[tuple[str, ...]]): Accepted Ollama model prefixes.
        connection (OllamaConnection | None): The connection to use for the Ollama LLM.
    """

    MODEL_PREFIX: ClassVar[str | None] = "ollama/"
    VALID_MODEL_PREFIXES: ClassVar[tuple[str, ...]] = ("ollama/", "ollama_chat/")
    connection: OllamaConnection | None = None

    @field_validator("model")
    @classmethod
    def set_model(cls, value: str | None) -> str:
        """Set the model with the default prefix unless an Ollama prefix is already present.

        Args:
            value (str | None): The model value.

        Returns:
            str: The model value with an Ollama prefix.
        """
        if cls.MODEL_PREFIX is not None and not value.startswith(cls.VALID_MODEL_PREFIXES):
            value = f"{cls.MODEL_PREFIX}{value}"
        return value

    def __init__(self, **kwargs):
        """Initialize the Ollama LLM node.

        Args:
            **kwargs: Additional keyword arguments.
        """
        if kwargs.get("client") is None and kwargs.get("connection") is None:
            kwargs["connection"] = OllamaConnection()

        super().__init__(**kwargs)

    @classmethod
    def get_usage_data(cls, model: str, completion: "ModelResponse") -> "BaseLLMUsageData":
        """Get usage data for the Ollama LLM.

        Args:
            model (str): The model used for generation.
            completion (ModelResponse): The completion response from the LLM.

        Returns:
            BaseLLMUsageData: A model containing the usage data for the LLM.
        """
        usage = cls._extract_usage(completion=completion)
        prompt_tokens = cls._usage_value(usage, "prompt_eval_count", cls._usage_value(usage, "prompt_tokens", 0)) or 0
        completion_tokens = cls._usage_value(usage, "eval_count", cls._usage_value(usage, "completion_tokens", 0)) or 0
        total_tokens = (
            cls._usage_value(usage, "total_tokens", prompt_tokens + completion_tokens)
            or prompt_tokens + completion_tokens
        )

        return BaseLLMUsageData(
            prompt_tokens=prompt_tokens,
            prompt_tokens_cost_usd=None,
            completion_tokens=completion_tokens,
            completion_tokens_cost_usd=None,
            total_tokens=total_tokens,
            total_tokens_cost_usd=None,
        )
