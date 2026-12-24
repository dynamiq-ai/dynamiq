import ssl
from unittest.mock import MagicMock, patch

import httpx
import openai
import pytest
from psycopg.conninfo import conninfo_to_dict
from pydantic import ValidationError

from dynamiq.connections.connections import AWS as AWSConnection
from dynamiq.connections.connections import Dynamiq as DynamiqConnection
from dynamiq.connections.connections import Http as HttpConnection
from dynamiq.connections.connections import HttpApiKey as HttpApiKeyConnection
from dynamiq.connections.connections import HTTPMethod
from dynamiq.connections.connections import HydraDB as HydraDBConnection
from dynamiq.connections.connections import Milvus as MilvusConnection
from dynamiq.connections.connections import MilvusDeploymentType
from dynamiq.connections.connections import Ollama as OllamaConnection
from dynamiq.connections.connections import OpenAI as OpenAIConnection
from dynamiq.connections.connections import PostgreSQL as PostgreSQLConnection
from dynamiq.connections.connections import Qdrant as QdrantConnection
from dynamiq.connections.connections import _shared_ssl_context
from dynamiq.utils.user_agent import USER_AGENT


@pytest.fixture
def mock_qdrant_env_vars(monkeypatch):
    monkeypatch.setenv("QDRANT_URL", "http://mocked_qdrant_url")
    monkeypatch.setenv("QDRANT_API_KEY", "mocked_api_key")


def test_qdrant_initialization_with_env_vars(mock_qdrant_env_vars):
    qdrant = QdrantConnection()
    assert qdrant.url == "http://mocked_qdrant_url"
    assert qdrant.api_key == "mocked_api_key"


def test_qdrant_initialization_with_provided_values():
    qdrant = QdrantConnection(url="http://custom_qdrant_url", api_key="custom_api_key")
    assert qdrant.url == "http://custom_qdrant_url"
    assert qdrant.api_key == "custom_api_key"


@patch("qdrant_client.QdrantClient")
def test_qdrant_connect(mock_qdrant_client_class, mock_qdrant_env_vars):
    mock_qdrant_client_instance = MagicMock()
    mock_qdrant_client_class.return_value = mock_qdrant_client_instance

    qdrant = QdrantConnection()
    client = qdrant.connect()

    mock_qdrant_client_class.assert_called_once_with(
        url="http://mocked_qdrant_url", api_key="mocked_api_key", check_compatibility=False
    )
    assert client == mock_qdrant_client_instance


@pytest.fixture
def mock_milvus_env_vars(monkeypatch):
    monkeypatch.setenv("MILVUS_URI", "http://mocked_milvus_url")
    monkeypatch.setenv("MILVUS_API_TOKEN", "mocked_api_key")


def test_milvus_initialization_with_env_vars(mock_milvus_env_vars):
    milvus = MilvusConnection()
    assert milvus.uri == "http://mocked_milvus_url"
    assert milvus.api_key == "mocked_api_key"


def test_milvus_initialization_with_provided_values():
    milvus = MilvusConnection(
        deployment_type=MilvusDeploymentType.HOST, uri="http://custom_milvus_url", api_key="custom_api_key"
    )
    assert milvus.uri == "http://custom_milvus_url"
    assert milvus.api_key == "custom_api_key"


@patch("pymilvus.MilvusClient")
def test_milvus_connect_file(mock_milvus_client_class):
    mock_milvus_client_instance = MagicMock()
    mock_milvus_client_class.return_value = mock_milvus_client_instance

    milvus = MilvusConnection(deployment_type=MilvusDeploymentType.FILE, uri="path/to/milvus.db")
    client = milvus.connect()

    mock_milvus_client_class.assert_called_once_with(uri="path/to/milvus.db")
    assert client == mock_milvus_client_instance


@patch("pymilvus.MilvusClient")
def test_milvus_connect_host_with_token(mock_milvus_client_class):
    mock_milvus_client_instance = MagicMock()
    mock_milvus_client_class.return_value = mock_milvus_client_instance

    milvus = MilvusConnection(
        deployment_type=MilvusDeploymentType.HOST, uri="https://cloud.milvus.io", api_key="mocked_api_key"
    )
    client = milvus.connect()

    mock_milvus_client_class.assert_called_once_with(uri="https://cloud.milvus.io", token="mocked_api_key")
    assert client == mock_milvus_client_instance


@patch("pymilvus.MilvusClient")
def test_milvus_connect_host_without_token(mock_milvus_client_class):
    mock_milvus_client_instance = MagicMock()
    mock_milvus_client_class.return_value = mock_milvus_client_instance

    milvus = MilvusConnection(deployment_type=MilvusDeploymentType.HOST, uri="http://localhost:19530", api_key=None)
    client = milvus.connect()

    mock_milvus_client_class.assert_called_once_with(uri="http://localhost:19530")
    assert client == mock_milvus_client_instance


def test_milvus_connect_file_invalid_uri():
    with pytest.raises(ValueError, match="For FILE deployment, URI should point to a file ending with '.db'"):
        MilvusConnection(deployment_type=MilvusDeploymentType.FILE, uri="not_a_db_path")


@pytest.mark.asyncio
async def test_http_connect_async_returns_async_client():
    conn = HttpConnection(method=HTTPMethod.GET, url="https://example.com")
    client = await conn.connect_async()
    try:
        assert isinstance(client, httpx.AsyncClient)
        assert client.follow_redirects is True
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_http_api_key_connect_async_returns_async_client():
    conn = HttpApiKeyConnection(url="https://example.com", api_key="k")
    client = await conn.connect_async()
    try:
        assert isinstance(client, httpx.AsyncClient)
        assert client.follow_redirects is True
    finally:
        await client.aclose()


def test_http_connect_returns_requests_module():
    import requests as requests_module

    conn = HttpConnection(method=HTTPMethod.GET, url="https://example.com")
    assert conn.connect() is requests_module


def test_http_api_key_connect_returns_requests_module():
    import requests as requests_module

    conn = HttpApiKeyConnection(url="https://example.com", api_key="k")
    assert conn.connect() is requests_module


@pytest.fixture
def mock_aws_temporary_credentials(monkeypatch):
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_DEFAULT_REGION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("AWS_DEFAULT_PROFILE", raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "ASIAEXAMPLE")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "session-token")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")


def test_aws_reads_session_token_from_env(mock_aws_temporary_credentials):
    aws = AWSConnection()
    assert aws.session_token == "session-token"


def test_aws_boto3_session_forwards_session_token(mock_aws_temporary_credentials):
    aws = AWSConnection()

    with patch("boto3.Session") as mock_session:
        aws.get_boto3_session()

    mock_session.assert_called_once_with(
        aws_access_key_id="ASIAEXAMPLE",
        aws_secret_access_key="secret",
        aws_session_token="session-token",
        region_name="us-east-1",
    )


def test_aws_conn_params_include_session_token(mock_aws_temporary_credentials):
    assert AWSConnection().conn_params == {
        "aws_access_key_id": "ASIAEXAMPLE",
        "aws_secret_access_key": "secret",
        "aws_session_token": "session-token",
        "aws_region_name": "us-east-1",
    }


def test_aws_omits_session_token_when_unset(monkeypatch):
    monkeypatch.delenv("AWS_DEFAULT_PROFILE", raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAEXAMPLE")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")

    aws = AWSConnection()
    assert aws.session_token is None
    assert "aws_session_token" not in aws.conn_params

    with patch("boto3.Session") as mock_session:
        aws.get_boto3_session()

    assert "aws_session_token" not in mock_session.call_args.kwargs


def test_aws_profile_takes_precedence_over_session_token(mock_aws_temporary_credentials, monkeypatch):
    """A named profile carries its own credentials; mixing in a stray token would break signing."""
    monkeypatch.setenv("AWS_DEFAULT_PROFILE", "some-profile")

    aws = AWSConnection()

    with patch("boto3.Session") as mock_session:
        aws.get_boto3_session()

    mock_session.assert_called_once_with(profile_name="some-profile", region_name="us-east-1")
    assert "aws_session_token" not in aws.conn_params


def test_turbopuffer_api_url_from_region():
    from dynamiq.connections import Turbopuffer

    assert Turbopuffer(api_key="key", region="aws-us-east-1").api_url == "https://aws-us-east-1.turbopuffer.com"


def test_turbopuffer_api_url_prefers_base_url():
    from dynamiq.connections import Turbopuffer

    connection = Turbopuffer(api_key="key", region="aws-us-east-1", base_url="https://tpuf.example.com")

    assert connection.api_url == "https://tpuf.example.com"


@pytest.mark.parametrize("region", [None, "", "evil.com/x", "AWS-US"])
def test_turbopuffer_rejects_invalid_region(region, monkeypatch):
    from dynamiq.connections import Turbopuffer

    monkeypatch.delenv("TURBOPUFFER_REGION", raising=False)

    with pytest.raises(ValueError):
        _ = Turbopuffer(api_key="key", region=region).api_url


@pytest.mark.parametrize(
    "settings, expected",
    [
        ({"region": "aws-us-east-1"}, "https://aws-us-east-1.turbopuffer.com"),
        ({"region": None, "base_url": "https://tpuf.example.com"}, "https://tpuf.example.com"),
    ],
)
def test_turbopuffer_connect_ignores_environment(settings, expected, monkeypatch):
    from dynamiq.connections import Turbopuffer

    monkeypatch.setenv("TURBOPUFFER_REGION", "gcp-us-central1")
    monkeypatch.setenv("TURBOPUFFER_BASE_URL", "https://wrong.example.com")

    client = Turbopuffer(api_key="key", **settings).connect()

    assert str(client.base_url).rstrip("/") == expected


def test_turbopuffer_connect_reads_region_from_environment(monkeypatch):
    from dynamiq.connections import Turbopuffer

    monkeypatch.setenv("TURBOPUFFER_API_KEY", "key")
    monkeypatch.setenv("TURBOPUFFER_REGION", "aws-eu-central-1")

    client = Turbopuffer().connect()

    assert str(client.base_url).rstrip("/") == "https://aws-eu-central-1.turbopuffer.com"


def test_dynamiq_connection_names_the_sdk():
    connection = DynamiqConnection(url="https://api.example.test", api_key="key")

    assert connection.headers == {"Authorization": "Bearer key", "User-Agent": USER_AGENT}
    assert USER_AGENT.startswith("dynamiq-python/")


@pytest.mark.parametrize(
    "env, router_url", [(None, "https://router.getdynamiq.ai/v1"), ("http://synapse:8080/v1", "http://synapse:8080/v1")]
)
def test_dynamiq_connection_router_url_comes_from_the_environment_or_the_public_router(monkeypatch, env, router_url):
    if env is None:
        monkeypatch.delenv("DYNAMIQ_ROUTER_URL", raising=False)
    else:
        monkeypatch.setenv("DYNAMIQ_ROUTER_URL", env)

    connection = DynamiqConnection(url="https://api.example.test", api_key="key")

    assert connection.router_url == router_url
    assert connection.conn_params["api_base"] == "https://api.example.test"


def test_dynamiq_connection_keeps_a_given_user_agent():
    connection = DynamiqConnection(url="https://api.example.test", api_key="key", headers={"User-Agent": "custom/1.0"})

    assert connection.headers["User-Agent"] == "custom/1.0"


def test_hydradb_connection_reads_env(monkeypatch):
    monkeypatch.setenv("HYDRADB_URI", "bolt://db.example:7687")
    monkeypatch.setenv("HYDRADB_TOKEN", "env-token")
    monkeypatch.setenv("HYDRADB_USERNAME", "alice")
    monkeypatch.setenv("HYDRADB_DATABASE", "graphs")

    connection = HydraDBConnection()

    assert connection.uri == "bolt://db.example:7687"
    assert connection.token == "env-token"
    assert connection.username == "alice"
    assert connection.database == "graphs"


def test_hydradb_connection_defaults_and_requires_a_token(monkeypatch):
    for name in ("HYDRADB_URI", "HYDRADB_TOKEN", "HYDRADB_USERNAME", "HYDRADB_DATABASE"):
        monkeypatch.delenv(name, raising=False)

    with pytest.raises(ValidationError, match="token"):
        HydraDBConnection()

    connection = HydraDBConnection(token="secret")

    assert connection.uri == "bolt://localhost:7687"
    assert connection.username == "dynamiq"
    assert connection.database == "default"
    assert connection.connectivity_verification_enabled is True


@pytest.mark.parametrize("token", ["", "   "])
def test_hydradb_connection_rejects_an_empty_token(token):
    with pytest.raises(ValidationError, match="token is required"):
        HydraDBConnection(token=token)


def test_hydradb_connect_uses_the_token_as_the_bolt_password(monkeypatch):
    monkeypatch.delenv("HYDRADB_URI", raising=False)
    monkeypatch.delenv("HYDRADB_USERNAME", raising=False)
    created = MagicMock()

    def driver(uri, auth):
        assert uri == "bolt://localhost:7687"
        assert auth == ("dynamiq", "secret")
        return created

    import neo4j

    monkeypatch.setattr(neo4j.GraphDatabase, "driver", driver)
    connection = HydraDBConnection(token="secret", connectivity_verification_enabled=True)

    assert connection.connect() is created
    created.verify_connectivity.assert_called_once()


def test_hydradb_tracing_and_repr_hide_the_token():
    connection = HydraDBConnection(token="secret-token", uri="bolt://db.example:7687")

    traced = connection.to_dict(for_tracing=True)

    assert traced == {"id": connection.id, "type": connection.type}
    assert "secret-token" not in repr(connection)
    assert "secret-token" not in str(connection)
    assert "bolt://db.example:7687" not in repr(connection)


def test_connection_repr_hides_credentials():
    """repr() and str() of a connection, and of a model holding one, show only its id and type."""
    from dynamiq.connections import E2B as E2BConnection
    from dynamiq.sandboxes.e2b import E2BSandbox

    connection = E2BConnection(api_key="e2b_secret_value", domain="private.example.com")

    for text in (repr(connection), str(connection), repr(E2BSandbox(connection=connection))):
        assert "e2b_secret_value" not in text
        assert "private.example.com" not in text
    assert connection.id in repr(connection)
    assert connection.api_key == "e2b_secret_value"


@pytest.fixture
def ca_bundle_loads():
    """Counts how many times a TLS context loads the CA bundle, starting from no shared context."""
    _shared_ssl_context.cache_clear()
    original = ssl.SSLContext.load_verify_locations
    loads = []

    def counting(self, *args, **kwargs):
        loads.append(args)
        return original(self, *args, **kwargs)

    with patch.object(ssl.SSLContext, "load_verify_locations", counting):
        yield loads


@pytest.mark.asyncio
async def test_openai_clients_load_the_ca_bundle_once(ca_bundle_loads):
    connection = OpenAIConnection(api_key="k", url="https://api.openai.test/v1")

    clients = [connection.connect() for _ in range(3)]
    async_client = await connection.connect_async()

    assert len(ca_bundle_loads) == 1
    assert all(str(client.base_url) == "https://api.openai.test/v1/" for client in clients)
    assert isinstance(async_client, openai.AsyncOpenAI)
    assert (async_client.api_key, str(async_client.base_url)) == ("k", "https://api.openai.test/v1/")
    await async_client.close()


def test_ollama_default_url(monkeypatch):
    monkeypatch.delenv("OLLAMA_API_BASE", raising=False)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)

    conn = OllamaConnection()
    assert conn.url == "http://localhost:11434"
    assert conn.conn_params == {"api_base": "http://localhost:11434"}


def test_ollama_url_from_ollama_api_base(monkeypatch):
    monkeypatch.setenv("OLLAMA_API_BASE", "http://ollama-api:11434")
    monkeypatch.setenv("OLLAMA_HOST", "http://ollama-host:11434")

    conn = OllamaConnection()
    assert conn.url == "http://ollama-api:11434"
    assert conn.conn_params == {"api_base": "http://ollama-api:11434"}


@pytest.mark.parametrize(
    ("host_value", "expected"),
    [
        ("0.0.0.0", "http://0.0.0.0:11434"),
        (":11434", "http://localhost:11434"),
        (":8080", "http://localhost:8080"),
        ("127.0.0.1:11434", "http://127.0.0.1:11434"),
        ("ollama.internal:11434", "http://ollama.internal:11434"),
        ("http://192.168.1.10:11434", "http://192.168.1.10:11434"),
        ("http://ollama.example.com", "http://ollama.example.com"),
        ("https://ollama.example.com", "https://ollama.example.com"),
    ],
)
def test_ollama_url_from_ollama_host(monkeypatch, host_value, expected):
    monkeypatch.delenv("OLLAMA_API_BASE", raising=False)
    monkeypatch.setenv("OLLAMA_HOST", host_value)

    conn = OllamaConnection()
    assert conn.url == expected
    assert conn.conn_params == {"api_base": expected}


def test_ollama_explicit_url_overrides_env(monkeypatch):
    monkeypatch.setenv("OLLAMA_API_BASE", "http://ollama-api:11434")
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:11434")

    conn = OllamaConnection(url="http://explicit:11434")
    assert conn.url == "http://explicit:11434"


def test_ollama_empty_env_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("OLLAMA_API_BASE", "")
    monkeypatch.setenv("OLLAMA_HOST", "   ")

    conn = OllamaConnection()
    assert conn.url == "http://localhost:11434"


@pytest.mark.parametrize("value", ["plain", "p#ss", "p/ss", "p?ss", "p@ss", "p:ss", "p%41ss", "p ss"])
def test_postgresql_conn_params_keeps_reserved_characters(value):
    connection = PostgreSQLConnection(
        host="db.example.test", port=5433, database=f"db-{value}", user=f"user-{value}", password=value
    )

    params = conninfo_to_dict(connection.conn_params)

    assert params == {
        "host": "db.example.test",
        "port": "5433",
        "dbname": f"db-{value}",
        "user": f"user-{value}",
        "password": value,
    }
