import pytest
from llama_cloud import LlamaCloudError

from dynamiq.connections import LlamaCloud

EU_URL = "https://api.cloud.eu.llamaindex.ai"
US_URL = "https://api.cloud.llamaindex.ai"


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    """LlamaCloud env vars would otherwise seed the connection and the SDK client."""
    for name in ("LLAMA_CLOUD_API_KEY", "LLAMA_PARSE_API_KEY", "LLAMA_CLOUD_BASE_URL"):
        monkeypatch.delenv(name, raising=False)


def test_client_uses_the_eu_region_by_default():
    client = LlamaCloud(api_key="key").connect()

    assert str(client.base_url).rstrip("/") == EU_URL
    assert client.api_key == "key"


def test_key_and_url_are_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("LLAMA_CLOUD_API_KEY", "env-key")
    monkeypatch.setenv("LLAMA_CLOUD_BASE_URL", US_URL)

    client = LlamaCloud().connect()

    assert client.api_key == "env-key"
    assert str(client.base_url).rstrip("/") == US_URL


def test_an_explicit_url_wins_over_the_environment(monkeypatch):
    monkeypatch.setenv("LLAMA_CLOUD_BASE_URL", US_URL)

    client = LlamaCloud(api_key="key", url=EU_URL).connect()

    assert str(client.base_url).rstrip("/") == EU_URL


def test_missing_key_fails_on_connect():
    with pytest.raises(LlamaCloudError, match="LLAMA_CLOUD_API_KEY"):
        LlamaCloud().connect()
