import json
import os
import subprocess
import sys
import time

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


def test_truncation_reads_the_tokenizer_litellm_ships_instead_of_downloading_it(tmp_path):
    # A fresh process with an empty tiktoken cache and no network, as in a deployment without egress.
    script = """
import tiktoken.load

def refuse_download(blobpath):
    raise ConnectionError(f"No network to fetch {blobpath}")

tiktoken.load.read_file = refuse_download

from dynamiq import connections
from dynamiq.components.embedders.openai import OpenAIEmbedder

embedder = OpenAIEmbedder(connection=connections.OpenAI(api_key="key"))
print(embedder._apply_text_truncation("word " * 10000).count("[truncated for embedding]"))
"""
    env = {name: value for name, value in os.environ.items() if name != "CUSTOM_TIKTOKEN_CACHE_DIR"}
    env["TIKTOKEN_CACHE_DIR"] = str(tmp_path)

    result = subprocess.run(  # nosec B603
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=300, check=False
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "1"


def test_default_limit_fits_openai_embedding_models():
    text = "机器学习是人工智能的一个分支，它使计算机能够从数据中学习。" * 3000
    embedder = OpenAIEmbedder(connection=connections.OpenAI(api_key="key"))

    truncated = embedder._apply_text_truncation(text)

    assert len(tiktoken.encoding_for_model(embedder.model).encode(truncated)) <= 8191


@pytest.mark.parametrize("method", list(TruncationMethod))
def test_truncation_of_long_text_without_spaces_stays_fast(method):
    # Byte-pair encoding is quadratic in the length of a run without spaces, so the whole text must not be tokenized.
    text = "契約書の条項" * 50_000
    encoding = tiktoken.get_encoding("cl100k_base")

    started = time.perf_counter()
    truncated = truncate_text_for_embedding(text, max_tokens=8191, truncation_method=method)
    elapsed = time.perf_counter() - started

    assert elapsed < 10
    assert len(encoding.encode(truncated)) <= 8191
    assert "[truncated for embedding]" in truncated


@pytest.mark.parametrize("method", list(TruncationMethod))
def test_truncation_of_one_long_run_of_a_letter_stays_fast(method):
    # One run is one pretoken, and its tokenizing time grows with the square of its length.
    text = "a" * 500_000
    encoding = tiktoken.get_encoding("cl100k_base")

    started = time.perf_counter()
    truncated = truncate_text_for_embedding(text, max_tokens=8191, truncation_method=method)
    elapsed = time.perf_counter() - started

    assert elapsed < 5
    assert "...[truncated for embedding]..." in truncated
    # A run of "a" tokenizes 8 to a token; tokenizing the result whole would itself take seconds.
    kept = len(truncated) - len("...[truncated for embedding]...")
    message_tokens = len(encoding.encode("...[truncated for embedding]..."))
    assert 8 * (8000 - message_tokens) < kept <= 8 * (8191 - message_tokens)


def test_text_that_fits_but_is_long_is_kept_whole():
    # Runs of spaces tokenize 128 to a token: 70,000 spaces are about 550 tokens.
    text = "start" + " " * 70_000 + "end"

    assert truncate_text_for_embedding(text, max_tokens=8191, truncation_method=TruncationMethod.START) == text


def test_truncated_text_of_long_runs_fits_the_token_limit():
    text = ("契約書の条項" * 500 + " " * 3000 + "=" * 5000 + " word") * 40
    encoding = tiktoken.get_encoding("cl100k_base")

    for method in TruncationMethod:
        truncated = truncate_text_for_embedding(text, max_tokens=2000, truncation_method=method)

        assert 1900 < len(encoding.encode(truncated)) <= 2000
        assert "\ufffd" not in truncated


@pytest.mark.parametrize("method", [TruncationMethod.START, TruncationMethod.MIDDLE])
def test_truncation_keeps_a_tail_that_tokenizes_sparsely(method):
    # A markdown table rule holds about nine characters per token, more than the tail window allows for.
    text = "word " * 10000 + ("=" * 24 + " x ") * 3000
    encoding = tiktoken.get_encoding("cl100k_base")

    truncated = truncate_text_for_embedding(text, max_tokens=8191, truncation_method=method)

    assert 7000 < len(encoding.encode(truncated)) <= 8191
