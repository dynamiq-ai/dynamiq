import json

import pytest
import tiktoken

from dynamiq import connections
from dynamiq.components.embedders.openai import OpenAIEmbedder
from dynamiq.utils import TruncationMethod, truncate_text_for_embedding


def test_truncation_with_different_methods_integration():
    """Test different truncation methods work in integration."""
    long_text = "X" * 200

    result_start = truncate_text_for_embedding(long_text, max_tokens=20, truncation_method=TruncationMethod.START)
    assert result_start.startswith("...[truncated for embedding]...")
    assert result_start.endswith("X")

    result_end = truncate_text_for_embedding(long_text, max_tokens=20, truncation_method=TruncationMethod.END)
    assert result_end.startswith("X")
    assert result_end.endswith("...[truncated for embedding]...")

    result_middle = truncate_text_for_embedding(long_text, max_tokens=20, truncation_method=TruncationMethod.MIDDLE)
    assert result_middle.startswith("X")
    assert result_middle.endswith("X")
    assert "...[truncated for embedding]..." in result_middle


def test_embedder_has_truncation_configuration():
    """Test that BaseEmbedder has the expected truncation configuration."""
    from dynamiq.components.embedders.base import BaseEmbedder

    model_fields = BaseEmbedder.model_fields
    assert "truncation_enabled" in model_fields
    assert "max_input_tokens" in model_fields
    assert "truncation_method" in model_fields

    assert model_fields["truncation_enabled"].default is True
    assert model_fields["max_input_tokens"].default == 8191
    assert model_fields["truncation_method"].default == TruncationMethod.MIDDLE


SAMPLES = {
    "english": "The committee reviews the quarterly report while the fox jumps over the dog. " * 2000,
    "chinese": "机器学习是人工智能的一个分支，它使计算机能够从数据中学习。" * 3000,
    "numbers": json.dumps([{"id": i, "value": i * 0.123456789, "sku": f"SKU-{i:08X}"} for i in range(4000)]),
    "code": "def f(x, y):\n    return {'a': x[0] + y[-1], 'b': [i ** 2 for i in range(10)]}\n" * 2000,
    "special tokens": "<|endoftext|> " * 10000,
}


@pytest.mark.parametrize("text", SAMPLES.values(), ids=SAMPLES.keys())
@pytest.mark.parametrize("method", list(TruncationMethod))
def test_truncated_text_fits_the_token_limit(text, method):
    truncated = truncate_text_for_embedding(text, max_tokens=8191, truncation_method=method)

    tokens = len(tiktoken.get_encoding("cl100k_base").encode(truncated, disallowed_special=()))
    assert 8000 < tokens <= 8191
    assert "...[truncated for embedding]..." in truncated


def test_text_within_the_token_limit_is_kept_whole():
    text = "word " * 8000

    assert truncate_text_for_embedding(text, max_tokens=8191) == text


def test_truncation_counts_tokens_with_the_models_encoding():
    text = "机器学习是人工智能的一个分支。" * 2000
    o200k = tiktoken.get_encoding("o200k_base")

    truncated = truncate_text_for_embedding(text, max_tokens=1000, model="gpt-4o")

    assert 900 < len(o200k.encode(truncated)) <= 1000


def test_default_limit_fits_openai_embedding_models():
    text = "机器学习是人工智能的一个分支，它使计算机能够从数据中学习。" * 3000
    embedder = OpenAIEmbedder(connection=connections.OpenAI(api_key="key"))

    truncated = embedder._apply_text_truncation(text)

    assert len(tiktoken.encoding_for_model(embedder.model).encode(truncated)) <= 8191
