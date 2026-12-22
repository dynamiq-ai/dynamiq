import enum
import hashlib
import json
import os
import re
import ssl
import stat
import tempfile
import threading
import weakref
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from enum import Enum
from functools import cache, cached_property, partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal
from urllib.parse import quote, urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    computed_field,
    field_serializer,
    field_validator,
    model_validator,
)
from pydantic_core.core_schema import ValidationInfo

from dynamiq.utils import generate_uuid
from dynamiq.utils.env import get_env_var
from dynamiq.utils.logger import logger
from dynamiq.utils.user_agent import USER_AGENT

if TYPE_CHECKING:
    import httpx
    from chromadb import ClientAPI as ChromaClient
    from clickhouse_connect.driver.client import Client as ClickHouseClient
    from google.cloud.bigquery import Client as BigQueryClient
    from google.cloud.documentai import DocumentProcessorServiceClient as DocumentAIClient
    from neo4j import Driver as Neo4jDriver
    from openai import AsyncOpenAI as AsyncOpenAIClient
    from openai import OpenAI as OpenAIClient
    from pinecone import Pinecone as PineconeClient
    from qdrant_client import QdrantClient
    from turbopuffer import Turbopuffer as TurbopufferClient
    from weaviate import WeaviateClient


class HTTPMethod(str, enum.Enum):
    """
    This enum defines various method types for different HTTP requests.
    """

    GET = "GET"
    POST = "POST"
    PUT = "PUT"
    DELETE = "DELETE"
    PATCH = "PATCH"


class BaseConnection(BaseModel, ABC):
    """Represents a base connection class.

    This class should be subclassed to provide specific implementations for different types of
    connections.

    Attributes:
        id (str): A unique identifier for the connection, generated using `generate_uuid`.
        type (ConnectionType): The type of connection.
    """

    id: str = Field(default_factory=generate_uuid)
    # A node's clone, such as a Map item's or a parallel tool call's, keeps the id: the client cache is keyed by it.
    keeps_id: ClassVar[bool] = True

    @computed_field
    @cached_property
    def type(self) -> str:
        return f"{self.__module__.rsplit('.', 1)[0]}.{self.__class__.__name__}"

    @property
    def conn_params(self) -> dict:
        """
        Returns the parameters required for connection.

        Returns:
            dict: An empty dictionary.
        """
        return {}

    @property
    def completion_params(self) -> dict:
        """Parameters for LLM completion calls specifically.

        Defaults to `conn_params`. Override when a connection carries settings that apply to
        completions but not to the embedding, image or ranking nodes that share the same
        connection - `conn_params` is read by all of them.

        Returns:
            dict: The connection parameters to pass to a completion call.
        """
        return self.conn_params

    def to_dict(self, for_tracing: bool = False, **kwargs) -> dict:
        """Converts the connection instance to a dictionary.

        Returns:
            dict: A dictionary representation of the connection instance.
        """
        kwargs.pop("include_secure_params", None)
        if for_tracing:
            return {"id": self.id, "type": self.type}
        return self.model_dump(**kwargs)

    def __repr_args__(self):
        """Limit ``repr()`` and ``str()`` to the id and type, as ``to_dict(for_tracing=True)`` does.

        Every other field may hold a credential, and a repr ends up in logs, tracebacks and test output.
        """
        return [("id", self.id), ("type", self.type)]

    @abstractmethod
    def connect(self):
        """Connects to the service.

        This method should be implemented by subclasses to establish a connection to the service.

        Raises:
            NotImplementedError: If the method is not implemented by a subclass.
        """
        raise NotImplementedError


class BaseApiKeyConnection(BaseConnection):
    """
    Represents a base connection class that uses an API key for authentication.

    Attributes:
        api_key (str): The API key used for authentication.
    """

    api_key: str

    @abstractmethod
    def connect(self):
        """
        Connects to the service.

        This method should be implemented by subclasses to establish a connection to the service using
        the provided API key.

        Raises:
            NotImplementedError: If the method is not implemented by a subclass.
        """
        raise NotImplementedError

    @property
    def conn_params(self) -> dict:
        """
        Returns the parameters required for connection.

        Returns:
            dict: A dictionary containing the API key with the key 'api_key'.
        """
        return {"api_key": self.api_key}


class HttpApiKey(BaseApiKeyConnection):
    """
    Represents a connection to an API that uses an HTTP API key for authentication.

    Attributes:
        url (str): The URL of the API.
    """

    url: str

    def connect(self):
        """
        Connects to the API.

        This method establishes a connection to the API using the provided URL and returns a requests
        session.

        Returns:
            requests: A requests module for making HTTP requests to the API.
        """
        import requests

        return requests

    async def connect_async(self):
        """Build an httpx.AsyncClient mirroring requests defaults.

        Defaults pinned to match the sync path: ``follow_redirects=True`` (httpx defaults to
        False, requests defaults to True) and ``trust_env=True``. ``timeout=httpx.Timeout(None)``
        is explicit because httpx otherwise applies a 5-second default — the sync ``requests``
        module has no implicit timeout. Callers pass ``timeout=`` per-request.
        """
        import httpx

        return httpx.AsyncClient(  # nosec B113 - timeout=None is intentional; matches requests defaults
            follow_redirects=True,
            trust_env=True,
            timeout=httpx.Timeout(None),
        )

    @property
    def conn_params(self) -> dict:
        """
        Returns the parameters required for connection.

        Returns:
            dict: A dictionary containing the API key with the key 'api_key' and base url with the key 'api_base'.
        """
        return {
            "api_base": self.url,
            "api_key": self.api_key,
        }


class Dynamiq(HttpApiKey):
    """
    Represents a connection to the Dynamiq service.

    The base URL and API key can be provided explicitly or sourced from the
    ``DYNAMIQ_URL`` and ``DYNAMIQ_API_KEY`` environment variables.

    Attributes:
        url (str): The platform API's base URL, which the memory, skills, artifact and knowledge base clients call.
        api_key (str): The key every call authenticates with.
        router_url (str): The Dynamiq router's OpenAI-compatible base URL, which the Dynamiq LLM node calls. It
            defaults to ``DYNAMIQ_ROUTER_URL``, else the public router.
        headers (dict[str, Any]): Headers sent with every call, with the bearer token and the SDK's User-Agent added.
    """

    url: str = Field(default_factory=partial(get_env_var, "DYNAMIQ_URL", "https://api.getdynamiq.ai"))
    api_key: str = Field(default_factory=partial(get_env_var, "DYNAMIQ_API_KEY"))
    router_url: str = Field(
        default_factory=partial(get_env_var, "DYNAMIQ_ROUTER_URL", "https://router.getdynamiq.ai/v1")
    )
    headers: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def setup_headers(self):
        """Ensure bearer token and the SDK's User-Agent are included in default headers."""
        if self.api_key:
            self.headers.update({"Authorization": f"Bearer {self.api_key}"})
        self.headers.setdefault("User-Agent", USER_AGENT)
        return self

    def connect_router(self) -> "OpenAIClient":
        """An OpenAI SDK client for the router at `router_url`, which sends the connection's headers.

        `connect()` returns the requests module for the platform API's clients, so the Dynamiq LLM node gets this one
        from the connection manager instead.
        """
        from openai import OpenAI as OpenAIClient  # deferred: importing the connection must not load the OpenAI SDK

        return OpenAIClient(
            api_key=self.api_key,
            base_url=self.router_url,
            default_headers=self.headers,
            http_client=_openai_http_client(),
        )

    @property
    def conn_params(self) -> dict:
        params = super().conn_params.copy()
        if self.headers:
            params["headers"] = self.headers.copy()
        return params


class Http(BaseConnection):
    """
    Represents a connection to an API.

    Attributes:
        url (str): The URL of the API.
        method (str): HTTP method used for the request, defaults to HTTPMethod.POST.
        headers (dict[str, Any]): Additional headers to include in the request, defaults to an empty dictionary.
        params (Optional[dict[str, Any]]): Parameters to include in the request, defaults to an empty dictionary.
        data (Optional[dict[str, Any]]): Data to include in the request, defaults to an empty dictionary.
    """

    url: str = ""
    method: HTTPMethod
    headers: dict[str, Any] = Field(default_factory=dict)
    params: dict[str, Any] | None = Field(default_factory=dict)
    data: dict[str, Any] | None = Field(default_factory=dict)

    def connect(self):
        """
        Connects to the API.

        This method establishes a connection to the API using the provided URL and returns a requests
        session.

        Returns:
            requests: A requests module for making HTTP requests to the API.
        """
        import requests

        return requests

    async def connect_async(self):
        """Build an httpx.AsyncClient mirroring requests defaults.

        Defaults pinned to match the sync path: ``follow_redirects=True`` (httpx defaults to
        False, requests defaults to True) and ``trust_env=True``. ``timeout=httpx.Timeout(None)``
        is explicit because httpx otherwise applies a 5-second default — the sync ``requests``
        module has no implicit timeout. Callers pass ``timeout=`` per-request.
        """
        import httpx

        return httpx.AsyncClient(  # nosec B113 - timeout=None is intentional; matches requests defaults
            follow_redirects=True,
            trust_env=True,
            timeout=httpx.Timeout(None),
        )


@cache
def _shared_ssl_context() -> "ssl.SSLContext":
    """One TLS context for all OpenAI SDK clients in the process.

    httpx builds a context per client, and building one parses the whole CA bundle: 25-50 ms of CPU per client (twice
    that behind an HTTPS proxy, which gets its own), paid by every node that creates one. A context loads the trust
    store once and is safe to share. `SSL_CERT_FILE` / `SSL_CERT_DIR` are read on first use, as httpx reads them.
    Only HTTP/1.1 clients may share it: httpcore sets the ALPN protocols on the context for every connection it opens.
    """
    import httpx

    return httpx.create_ssl_context()


def _openai_http_client(async_client: bool = False) -> "httpx.Client | httpx.AsyncClient":
    """The httpx client the OpenAI SDK builds for itself, on the shared TLS context."""
    try:  # The SDK's own default type: the SDK's defaults, and it closes itself when garbage collected.
        from openai._base_client import AsyncHttpxClientWrapper as AsyncClient
        from openai._base_client import SyncHttpxClientWrapper as SyncClient
    except ImportError:
        from openai import DefaultAsyncHttpxClient as AsyncClient
        from openai import DefaultHttpxClient as SyncClient

    client_cls = AsyncClient if async_client else SyncClient
    return client_cls(verify=_shared_ssl_context())


class OpenAI(BaseApiKeyConnection):
    """
    Represents a connection to the OpenAI service.

    Attributes:
        api_key (str): The API key for the OpenAI service, fetched from the environment variable 'OPENAI_API_KEY'.
        url (str): The endpoint url for the OpenAI service, fetched from the environment variable 'OPENAI_URL'.
    """

    api_key: str = Field(default_factory=partial(get_env_var, "OPENAI_API_KEY"))
    url: str = Field(default_factory=partial(get_env_var, "OPENAI_URL", "https://api.openai.com/v1"))

    def connect(self) -> "OpenAIClient":
        """
        Connects to the OpenAI service.

        This method establishes a connection to the OpenAI service using the provided API key.

        Returns:
            OpenAIClient: An instance of the OpenAIClient connected with the specified API key.
        """
        # Import in runtime to save memory
        from openai import OpenAI as OpenAIClient

        openai_client = OpenAIClient(api_key=self.api_key, base_url=self.url, http_client=_openai_http_client())
        logger.debug("Connected to OpenAI")
        return openai_client

    async def connect_async(self) -> "AsyncOpenAIClient":
        """
        Creates an async client for the OpenAI service.

        Returns:
            AsyncOpenAIClient: An AsyncOpenAI client with the connection's API key and endpoint.
        """
        from openai import AsyncOpenAI as AsyncOpenAIClient

        return AsyncOpenAIClient(
            api_key=self.api_key, base_url=self.url, http_client=_openai_http_client(async_client=True)
        )

    @property
    def conn_params(self) -> dict:
        """
        Returns the parameters required for connection.
        """
        return {
            "api_base": self.url,
            "api_key": self.api_key,
        }


class Anthropic(BaseApiKeyConnection):
    api_key: str = Field(default_factory=partial(get_env_var, "ANTHROPIC_API_KEY"))

    def connect(self):
        pass


class AWS(BaseConnection):
    access_key_id: str | None = Field(default_factory=partial(get_env_var, "AWS_ACCESS_KEY_ID"))
    secret_access_key: str | None = Field(default_factory=partial(get_env_var, "AWS_SECRET_ACCESS_KEY"))
    # Required alongside the key pair for any temporary credential (STS AssumeRole, IAM
    # Identity Center / SSO export, CI OIDC). Without it SigV4 signing is rejected with
    # InvalidClientTokenId, so credentials that work in the AWS CLI would fail here.
    session_token: str | None = Field(default_factory=partial(get_env_var, "AWS_SESSION_TOKEN"))
    region: str = Field(default_factory=partial(get_env_var, "AWS_DEFAULT_REGION"))
    profile: str | None = Field(default_factory=partial(get_env_var, "AWS_DEFAULT_PROFILE"))

    def connect(self):
        pass

    @property
    def conn_params(self) -> dict:
        """Return parameters with aws_ prefix for compatibility with other systems"""
        params = {}
        if self.profile:
            params["aws_profile_name"] = self.profile
            params["aws_region_name"] = self.region
        else:
            params["aws_access_key_id"] = self.access_key_id
            params["aws_secret_access_key"] = self.secret_access_key
            params["aws_region_name"] = self.region
            if self.session_token:
                params["aws_session_token"] = self.session_token
        return params

    def get_boto3_session(self):
        """Create and return a boto3.Session with properly formatted parameters"""
        import boto3

        params = {}
        if self.profile:
            params["profile_name"] = self.profile
        elif self.access_key_id and self.secret_access_key:
            params["aws_access_key_id"] = self.access_key_id
            params["aws_secret_access_key"] = self.secret_access_key
            if self.session_token:
                params["aws_session_token"] = self.session_token
        if self.region:
            params["region_name"] = self.region
        return boto3.Session(**params)


class AWSTextract(AWS):
    """
    Represents a connection to the Amazon Textract document analysis service.

    Inherits credential resolution (static keys, named profile or the default AWS credential
    chain) from :class:`AWS`.

    Attributes:
        region (str): Region hosting Textract, from 'AWS_TEXTRACT_REGION' or 'AWS_DEFAULT_REGION'.
        endpoint_url (str | None): Custom endpoint (VPC interface, FIPS or a local mock such as
            LocalStack), from 'AWS_TEXTRACT_ENDPOINT_URL'.
        connect_timeout (float): Socket connect timeout, in seconds.
        read_timeout (float): Socket read timeout, in seconds. Generous, because synchronous calls
            on dense pages can take tens of seconds.
        max_attempts (int): Total boto3 attempts per API call.
        retry_mode (str): boto3 retry mode. 'adaptive' adds the client-side rate limiting that
            Textract's burst throttling expects.
    """

    region: str = Field(default_factory=lambda: get_env_var("AWS_TEXTRACT_REGION") or get_env_var("AWS_DEFAULT_REGION"))
    endpoint_url: str | None = Field(default_factory=partial(get_env_var, "AWS_TEXTRACT_ENDPOINT_URL"))
    connect_timeout: float = 10.0
    read_timeout: float = 120.0
    max_attempts: int = 5
    retry_mode: Literal["legacy", "standard", "adaptive"] = "adaptive"

    def connect(self):
        """Build the boto3 Textract client."""
        return self.get_client("textract")

    def get_client(self, service_name: str = "textract"):
        """Build a boto3 client for `service_name` using this connection's credentials and config.

        Parameterized because staging a document for asynchronous analysis also needs `s3` and
        `sts` clients. `endpoint_url` only applies to Textract itself.
        """
        from botocore.config import Config

        params: dict[str, Any] = {
            "config": Config(
                retries={"mode": self.retry_mode, "max_attempts": self.max_attempts},
                connect_timeout=self.connect_timeout,
                read_timeout=self.read_timeout,
                user_agent_extra="dynamiq",
            )
        }
        if self.endpoint_url and service_name == "textract":
            params["endpoint_url"] = self.endpoint_url

        return self.get_boto3_session().client(service_name, **params)


class AWSNeptune(BaseConnection):
    """
    Represents a connection to Amazon Neptune openCypher via HTTP.

    Attributes:
        host (str): Neptune host (e.g. localhost or db-neptune...).
        port (int): Neptune port.
        use_https (bool): Whether to use https for the endpoint.
        verify_ssl (bool): Whether to verify SSL certificates.
        timeout (int): Request timeout in seconds.
    """

    host: str = Field(default_factory=partial(get_env_var, "NEPTUNE_HOST", "localhost"))
    port: int = Field(default_factory=partial(get_env_var, "NEPTUNE_PORT", 8182))
    use_https: bool = Field(default_factory=partial(get_env_var, "NEPTUNE_USE_HTTPS", True))
    verify_ssl: bool = Field(default_factory=partial(get_env_var, "NEPTUNE_VERIFY_SSL", True))
    timeout: int = Field(default_factory=partial(get_env_var, "NEPTUNE_TIMEOUT", 30))

    @property
    def endpoint(self) -> str:
        scheme = "https" if self.use_https else "http"
        return f"{scheme}://{self.host}:{self.port}/openCypher"

    def connect(self):
        import requests

        session = requests.Session()
        logger.debug("Connected to Neptune via HTTP endpoint=%s", self.endpoint)
        return session


class Gemini(BaseApiKeyConnection):
    api_key: str = Field(default_factory=partial(get_env_var, "GEMINI_API_KEY"))

    def connect(self):
        pass


class GoogleCloud(BaseConnection):
    """
    Represents a connection to Google Cloud Platform (GCP) using service account credentials.

    Attributes:
        project_id (str): The GCP project ID.
        private_key_id (str): The private key ID used for authentication.
        private_key (str): The private key used for secure access.
        client_email (str): The service account email address.
        client_id (str): The unique client ID for authentication.
        auth_uri (str): The URI for Google's authentication endpoint.
        token_uri (str): The URI for obtaining OAuth tokens.
        auth_provider_x509_cert_url (str): The URL for Google's authentication provider X.509 certificates.
        client_x509_cert_url (str): The URL for the client's X.509 certificate.
        universe_domain (str): The domain associated with the Google Cloud environment.
    """

    project_id: str | None = Field(default_factory=partial(get_env_var, "GOOGLE_CLOUD_PROJECT_ID"))
    private_key_id: str | None = Field(default_factory=partial(get_env_var, "GOOGLE_CLOUD_PRIVATE_KEY_ID"))
    private_key: str | None = Field(default_factory=partial(get_env_var, "GOOGLE_CLOUD_PRIVATE_KEY"))
    client_email: str | None = Field(default_factory=partial(get_env_var, "GOOGLE_CLOUD_CLIENT_EMAIL"))
    client_id: str | None = Field(default_factory=partial(get_env_var, "GOOGLE_CLOUD_CLIENT_ID"))
    auth_uri: str | None = Field(default_factory=partial(get_env_var, "GOOGLE_CLOUD_AUTH_URI"))
    token_uri: str | None = Field(default_factory=partial(get_env_var, "GOOGLE_CLOUD_TOKEN_URI"))
    auth_provider_x509_cert_url: str | None = Field(
        default_factory=partial(get_env_var, "GOOGLE_CLOUD_AUTH_PROVIDER_X509_CERT_URL")
    )
    client_x509_cert_url: str | None = Field(default_factory=partial(get_env_var, "GOOGLE_CLOUD_CLIENT_X509_CERT_URL"))
    universe_domain: str | None = Field(default_factory=partial(get_env_var, "GOOGLE_CLOUD_UNIVERSE_DOMAIN"))

    SERVICE_ACCOUNT_FIELDS: ClassVar[tuple[str, ...]] = (
        "project_id",
        "private_key_id",
        "private_key",
        "client_email",
        "client_id",
        "client_x509_cert_url",
        "auth_uri",
        "token_uri",
        "auth_provider_x509_cert_url",
        "universe_domain",
    )
    SERVICE_ACCOUNT_REQUIRED_FIELDS: ClassVar[tuple[str, ...]] = ("private_key", "client_email", "token_uri")

    def connect(self):
        pass

    @property
    def has_service_account_credentials(self) -> bool:
        """Whether the service account fields are complete enough to authenticate.

        A partially populated set makes google-auth raise instead of authenticating, so callers
        should treat it the same as no credentials at all.

        Returns:
            bool: True when the required service account fields are all populated.
        """
        return all(getattr(self, field) for field in self.SERVICE_ACCOUNT_REQUIRED_FIELDS)

    @property
    def service_account_info(self) -> dict[str, Any] | None:
        """The service account info to hand to google-auth, or None to let it resolve ADC instead.

        Unset fields are dropped rather than passed as nulls: google-auth reads a `universe_domain`
        of None as a non-default universe and silently switches to self-signed JWT auth. A partial
        set is reported and treated as no credentials at all, since google-auth would raise on it.

        Returns:
            dict[str, Any] | None: The populated service account fields, or None for the ADC path.
        """
        if self.has_service_account_credentials:
            return {field: getattr(self, field) for field in self.SERVICE_ACCOUNT_FIELDS if getattr(self, field)}

        # Only the fields google-auth actually requires are considered: connections populate other
        # Google Cloud fields (`project_id` above all) on their own, and those must not read as an
        # attempt to supply a service account.
        if any(getattr(self, field) for field in self.SERVICE_ACCOUNT_REQUIRED_FIELDS):
            logger.warning(
                f"{type(self).__name__} connection has incomplete service account credentials: "
                f"{', '.join(self.SERVICE_ACCOUNT_REQUIRED_FIELDS)} are all required. "
                f"Falling back to Application Default Credentials."
            )
        return None

    @property
    def conn_params(self):
        """
        Returns the parameters required for the connection.

        This property returns a dictionary containing Google Cloud service account credentials.

        Returns:
            dict: The service account fields, including any that are unset.
        """
        return {field: getattr(self, field) for field in self.SERVICE_ACCOUNT_FIELDS}


class VertexAI(GoogleCloud):
    """
    Represents a connection to the Vertex AI service.

    This connection requires additional GCP application credentials. The credentials should be provided in the
    connection fields (related to Google Cloud) or set in the environment variables. If no service account
    fields are supplied, Application Default Credentials (ADC) are used instead.

    To target a self-deployed model (Model Garden / custom vLLM endpoint) rather than a managed
    publisher model, supply either `vertex_api_base` directly, or `vertex_endpoint_id` together with
    `vertex_endpoint_dns`.

    Model Garden deployments enable a dedicated endpoint, which refuses traffic on the shared
    `{location}-aiplatform.googleapis.com` host. The dedicated DNS is not derivable from the project
    id or number - read it from the API:

        gcloud ai endpoints describe {ENDPOINT_ID} --region={LOCATION} \
            --format='value(dedicatedEndpointDns)'

    Attributes:
        vertex_project_id (str): The GCP project ID.
        vertex_project_location (str): The location of the GCP project.
        vertex_endpoint_id (str): Optional id of a self-deployed Vertex endpoint.
        vertex_endpoint_dns (str): Optional dedicated endpoint DNS for that endpoint.
        vertex_api_base (str): Optional fully-built API base, overriding the two fields above.
    """

    vertex_project_id: str = Field(default_factory=partial(get_env_var, "VERTEXAI_PROJECT_ID"))
    vertex_project_location: str = Field(default_factory=partial(get_env_var, "VERTEXAI_PROJECT_LOCATION"))
    vertex_endpoint_id: str | None = Field(default_factory=partial(get_env_var, "VERTEXAI_ENDPOINT_ID", None))
    vertex_endpoint_dns: str | None = Field(default_factory=partial(get_env_var, "VERTEXAI_ENDPOINT_DNS", None))
    vertex_api_base: str | None = Field(default_factory=partial(get_env_var, "VERTEXAI_API_BASE", None))

    def connect(self):
        pass

    @property
    def api_base(self) -> str | None:
        """Build the API base for a self-deployed Vertex endpoint, if one is configured.

        LiteLLM only ever builds the shared `{location}-aiplatform.googleapis.com` host for
        `vertex_ai/openai/*` models, so a dedicated endpoint has to be addressed explicitly.

        Returns:
            str | None: The api base, or None when no self-deployed endpoint is configured.
        """
        if api_base := (self.vertex_api_base or "").strip():
            return api_base.rstrip("/")

        endpoint_id = (self.vertex_endpoint_id or "").strip()
        endpoint_dns = (self.vertex_endpoint_dns or "").strip()

        if not (endpoint_id and endpoint_dns):
            if endpoint_id or endpoint_dns:
                logger.warning(
                    "VertexAI connection has an incomplete self-deployed endpoint configuration: "
                    "vertex_endpoint_id and vertex_endpoint_dns are both required. Falling back to "
                    "the shared Vertex AI host, which dedicated endpoints reject."
                )
            return None

        project_id = (self.vertex_project_id or "").strip()
        location = (self.vertex_project_location or "").strip()
        if not (project_id and location):
            logger.warning(
                "VertexAI connection cannot address its self-deployed endpoint: vertex_project_id "
                "and vertex_project_location are both required to build the endpoint path. "
                "Falling back to the shared Vertex AI host, which dedicated endpoints reject."
            )
            return None

        host = endpoint_dns.rstrip("/").removeprefix("https://").removeprefix("http://")
        return f"https://{host}/v1/projects/{project_id}/locations/{location}/endpoints/{endpoint_id}"

    @property
    def conn_params(self):
        """
        Returns the parameters required for the connection.

        Includes `vertex_credentials` only when the service account fields are complete enough
        to authenticate, so that LiteLLM falls back to Application Default Credentials otherwise.
        A partially filled service account is never usable - passing it on would make google-auth
        raise instead of falling back.

        `api_base` is deliberately absent here: a self-deployed endpoint serves chat completions,
        while embedder, image and ranker nodes read `conn_params` from the same connection and
        would send their requests to it too. See `completion_params`.

        Returns:
            dict: A dictionary with the keys 'vertex_project' and 'vertex_location', plus
                'vertex_credentials' when available.
        """
        params = {
            "vertex_project": self.vertex_project_id,
            "vertex_location": self.vertex_project_location,
        }

        if service_account_info := self.service_account_info:
            params["vertex_credentials"] = json.dumps(service_account_info)

        return params

    @property
    def completion_params(self) -> dict:
        """Connection params for completion calls, including any self-deployed endpoint.

        Returns:
            dict: `conn_params` plus 'api_base' when a self-deployed endpoint is configured.
        """
        params = self.conn_params
        if api_base := self.api_base:
            params["api_base"] = api_base

        return params


class GoogleDocumentAI(GoogleCloud):
    """
    Represents a connection to the Google Cloud Document AI service.

    Inherits the Google Cloud service account fields. When those fields are not populated,
    Application Default Credentials (ADC) are used instead - the same fallback the VertexAI
    connection relies on.

    The processor itself is not part of the connection: a single project/location pair can host
    many processors, so `processor_id` belongs to the node that uses this connection.

    Attributes:
        location (str): The Document AI multi-region or region, e.g. 'us', 'eu' or 'us-central1'.
            Fetched from the environment variable 'GOOGLE_DOCUMENT_AI_LOCATION', defaults to 'us'.
    """

    location: str = Field(default_factory=partial(get_env_var, "GOOGLE_DOCUMENT_AI_LOCATION", "us"))

    @property
    def api_endpoint(self) -> str:
        """The location-scoped Document AI endpoint.

        Document AI is regionalized: the default global host routes to `us`, so a processor
        created in another region is only reachable through its own endpoint.

        Returns:
            str: The API endpoint host for the configured location.
        """
        return f"{self.location}-documentai.googleapis.com"

    def connect(self) -> "DocumentAIClient":
        """
        Connects to the Google Cloud Document AI API.

        Returns:
            DocumentProcessorServiceClient: A client bound to the connection's location.
        """
        # Import in runtime to save memory
        from google.api_core.client_options import ClientOptions
        from google.cloud import documentai
        from google.oauth2 import service_account

        # None makes the client resolve Application Default Credentials itself.
        credentials = None
        if service_account_info := self.service_account_info:
            credentials = service_account.Credentials.from_service_account_info(service_account_info)

        client = documentai.DocumentProcessorServiceClient(
            credentials=credentials,
            client_options=ClientOptions(api_endpoint=self.api_endpoint),
        )
        logger.debug(f"Connected to Google Document AI at {self.api_endpoint}")
        return client


# BigQuery bills at least 10 MiB for each table a query reads, so a lower limit would fail every query.
BIGQUERY_MINIMUM_BYTES_BILLED = 10 * 1024**2


class BigQuery(BaseConnection):
    """
    Represents a connection to Google BigQuery as the service account whose key it holds.

    The key is its only source of credentials: unlike the other Google Cloud connections, it never falls back to
    Application Default Credentials or the `GOOGLE_CLOUD_*` environment variables, which on a shared runtime belong
    to someone else.

    Attributes:
        project (str): The project that runs the query jobs and is billed for them. It may differ from the service
            account's project and from the projects that hold the data.
        location (str | None): Where query jobs run: "US", "EU", a region such as "europe-west2", or a BigQuery Omni
            region such as "aws-us-east-1". Without it, BigQuery runs each job where the datasets it reads are.
        maximum_bytes_billed (int | None): The most bytes a query may bill, at least 10 MiB. A query that would bill
            more fails before it runs, without a charge.
        service_account (GoogleCloud): The service account key, as the fields of its JSON key file or as the
            file's text.
    """

    project: str = Field(min_length=1)
    location: str | None = None
    maximum_bytes_billed: int | None = Field(default=None, ge=BIGQUERY_MINIMUM_BYTES_BILLED)
    service_account: GoogleCloud

    # Keeps key material out of validation errors, and validates a key assigned later the same way.
    model_config = ConfigDict(hide_input_in_errors=True, validate_assignment=True)

    @field_validator("service_account", mode="before")
    @classmethod
    def _take_the_key_as_given(cls, key: Any) -> Any:
        """Builds the key from its own fields only: a field it lacks is passed as None, so GoogleCloud does not
        fill it in from the environment."""
        if isinstance(key, str):
            key = json.loads(key)
        elif isinstance(key, GoogleCloud):
            # Fields it was not given came from the environment.
            given = key.model_fields_set & set(GoogleCloud.SERVICE_ACCOUNT_FIELDS)
            key = {field: getattr(key, field) for field in given}
        if isinstance(key, dict):
            return dict.fromkeys(GoogleCloud.SERVICE_ACCOUNT_FIELDS) | key
        return key

    @field_serializer("service_account")
    def _dump_the_key(self, key: GoogleCloud) -> dict[str, str | None]:
        """Dumps only the key's fields: the nested GoogleCloud gets a new id on every build, and ConnectionManager
        caches clients by the dump."""
        return {field: getattr(key, field) for field in GoogleCloud.SERVICE_ACCOUNT_FIELDS}

    def _service_account_info(self) -> dict[str, str]:
        """The key's set fields for google-auth: an unset universe_domain passed as None would make it switch to
        self-signed JWTs.

        Raises:
            ConnectionError: If the key lacks a field that google-auth needs to sign in.
        """
        key = self.service_account
        if missing := [field for field in GoogleCloud.SERVICE_ACCOUNT_REQUIRED_FIELDS if not getattr(key, field)]:
            raise ConnectionError(
                f"The BigQuery connection's service account key has no {', '.join(missing)}. "
                "Give the connection the service account's complete JSON key."
            )
        return {field: value for field in GoogleCloud.SERVICE_ACCOUNT_FIELDS if (value := getattr(key, field))}

    def connect(self) -> "BigQueryClient":
        """
        Connects to BigQuery as the connection's service account.

        Returns:
            google.cloud.bigquery.Client: A client that bills its query jobs to `project` and runs them in `location`.

        Raises:
            ConnectionError: If the service account key is incomplete or not valid.
        """
        try:
            from google.cloud.bigquery import Client
        except ModuleNotFoundError as error:
            if error.name != "google.cloud":
                raise
            # Without any Google Cloud package even the shared namespace is missing, which ConnectionManager would
            # put down to the gcp extra.
            raise ModuleNotFoundError(
                "No module named 'google.cloud.bigquery'", name="google.cloud.bigquery"
            ) from error
        from google.oauth2 import service_account

        try:
            credentials = service_account.Credentials.from_service_account_info(self._service_account_info())
        except ValueError as error:
            raise ConnectionError(f"The BigQuery connection's service account key is not valid: {error}") from error

        client = Client(project=self.project, credentials=credentials, location=self.location)
        logger.debug(f"Connected to BigQuery with project={self.project}, location={self.location}.")
        return client


class BigQueryOAuth2(BaseConnection):
    """
    Represents a connection to Google BigQuery as the Google account that signed in, with its OAuth access token.

    Queries run with that account's access and are billed to `project`. The token is used as it is: the connection
    never refreshes it, so whoever holds the sign-in keeps it fresh, and a query after it expires fails until it is.

    Attributes:
        project (str): The project that runs the query jobs and is billed for them. The account needs permission to
            run jobs there (roles/bigquery.jobUser).
        location (str | None): Where query jobs run, as for BigQuery. Without it, BigQuery runs each job where the
            datasets it reads are.
        maximum_bytes_billed (int | None): The most bytes a query may bill, at least 10 MiB.
        access_token (str): The OAuth access token, with a BigQuery scope.
    """

    project: str = Field(min_length=1)
    location: str | None = None
    maximum_bytes_billed: int | None = Field(default=None, ge=BIGQUERY_MINIMUM_BYTES_BILLED)
    access_token: str = Field(min_length=1)

    # Keeps the token out of validation errors.
    model_config = ConfigDict(hide_input_in_errors=True)

    def connect(self) -> "BigQueryClient":
        """
        Connects to BigQuery as the signed-in account.

        Returns:
            google.cloud.bigquery.Client: A client that bills its query jobs to `project` and runs them in `location`.
        """
        try:
            from google.cloud.bigquery import Client
        except ModuleNotFoundError as error:
            if error.name != "google.cloud":
                raise
            raise ModuleNotFoundError(
                "No module named 'google.cloud.bigquery'", name="google.cloud.bigquery"
            ) from error
        from google.oauth2.credentials import Credentials

        # Without an expiry google-auth never tries to refresh the token, which it has no means to.
        credentials = Credentials(token=self.access_token)
        client = Client(project=self.project, credentials=credentials, location=self.location)
        logger.debug(f"Connected to BigQuery as a signed-in account with project={self.project}.")
        return client


class Cohere(BaseApiKeyConnection):
    api_key: str = Field(default_factory=partial(get_env_var, "COHERE_API_KEY"))

    def connect(self):
        pass


class Mistral(BaseApiKeyConnection):
    api_key: str = Field(default_factory=partial(get_env_var, "MISTRAL_API_KEY"))

    def connect(self):
        pass


class Whisper(Http):
    """
    Represents a connection to the Whisper API using an HTTP request.

    Attributes:
        url (str): URL of the Whisper API, fetched from the environment variable "WHISPER_URL".
        method (str): HTTP method used for the request, defaults to HTTPMethod.POST.
        api_key (str): API key for authentication, fetched from the environment variable "OPENAI_API_KEY".
    """

    url: str = Field(default_factory=partial(get_env_var, "WHISPER_URL", "https://api.openai.com/v1/"))
    method: str = HTTPMethod.POST
    api_key: str = Field(default_factory=partial(get_env_var, "OPENAI_API_KEY"))

    @model_validator(mode="after")
    def setup_headers(self):
        """Setup headers after model validation."""
        if self.api_key:
            self.headers.update({"Authorization": f"Bearer {self.api_key}"})
        return self


class Deepgram(BaseApiKeyConnection):
    """
    Represents a connection to the Deepgram speech API (transcription and Aura text-to-speech).

    Attributes:
        api_key (str): API key for authentication, fetched from the environment variable "DEEPGRAM_API_KEY".
        url (str): Base API URL, fetched from the environment variable "DEEPGRAM_URL".
    """

    api_key: str = Field(default_factory=partial(get_env_var, "DEEPGRAM_API_KEY"))
    url: str = Field(default_factory=partial(get_env_var, "DEEPGRAM_URL", "https://api.deepgram.com/v1"))

    def connect(self):
        """
        Connects to the API.

        Returns:
            requests: A requests module for making HTTP requests to the API.
        """
        import requests

        return requests

    async def connect_async(self):
        """Build an httpx.AsyncClient mirroring requests defaults."""
        import httpx

        return httpx.AsyncClient(  # nosec B113 - timeout=None is intentional; matches requests defaults
            follow_redirects=True,
            trust_env=True,
            timeout=httpx.Timeout(None),
        )

    @property
    def conn_params(self) -> dict:
        """
        Returns the parameters required for connection.

        Returns:
            dict: A dictionary containing the API key with the key 'api_key' and base url with the key 'api_base'.
        """
        return {
            "api_base": self.url,
            "api_key": self.api_key,
        }


class ElevenLabs(Http):
    """
    Represents a connection to the ElevenLabs API using an HTTP request.

    Attributes:
        url (str): URL of the ElevenLabs API.
        method (str): HTTP method used for the request, defaults to HTTPMethod.POST.
        api_key (str): API key for authentication, fetched from the environment variable "ELEVENLABS_API_KEY".
    """

    url: str = Field(
        default_factory=partial(
            get_env_var,
            "ELEVENLABS_URL",
            "https://api.elevenlabs.io/v1/",
        )
    )
    method: str = HTTPMethod.POST
    api_key: str = Field(default_factory=partial(get_env_var, "ELEVENLABS_API_KEY"))

    @model_validator(mode="after")
    def setup_headers(self):
        """Setup headers after model validation."""
        if self.api_key:
            self.headers.update({"xi-api-key": self.api_key})
        return self


class MiniMaxRegion(str, enum.Enum):
    """MiniMax API platforms: global (minimax.io) or mainland China (minimax.cn)."""

    GLOBAL = "global"
    CHINA = "china"


MINIMAX_API_BASE_BY_REGION = {
    MiniMaxRegion.GLOBAL: "https://api.minimax.io/v1",
    MiniMaxRegion.CHINA: "https://api.minimax.cn/v1",
}


class MiniMax(Http):
    """
    Represents an HTTP connection to the MiniMax API.

    Attributes:
        region (MiniMaxRegion): Platform the API key belongs to; picks the default base URL.
        url (str): Base API URL, fetched from the environment variable "MINIMAX_URL". Defaults to the region's URL.
        method (str): HTTP method used for the request, defaults to HTTPMethod.POST.
        api_key (str): API key for authentication, fetched from the environment variable "MINIMAX_API_KEY".
    """

    region: MiniMaxRegion = MiniMaxRegion.GLOBAL
    url: str = Field(default_factory=partial(get_env_var, "MINIMAX_URL", ""))
    method: HTTPMethod = HTTPMethod.POST
    api_key: str = Field(default_factory=partial(get_env_var, "MINIMAX_API_KEY"))

    @model_validator(mode="after")
    def setup_connection(self) -> "MiniMax":
        """Select the regional base URL and configure bearer authentication."""
        if not self.url:
            self.url = MINIMAX_API_BASE_BY_REGION[self.region]
        self.headers.update({"Content-Type": "application/json"})
        if self.api_key:
            self.headers.update({"Authorization": f"Bearer {self.api_key}"})
        return self


class Pinecone(BaseApiKeyConnection):
    """
    Represents a connection to the Pinecone service.

    Attributes:
        api_key (str): The API key for the service.
            Defaults to the environment variable 'PINECONE_API_KEY'.
    """

    api_key: str = Field(default_factory=partial(get_env_var, "PINECONE_API_KEY"))

    def connect(self) -> "PineconeClient":
        """
        Connects to the Pinecone service.

        This method establishes a connection to the Pinecone service using the provided API key.

        Returns:
            PineconeClient: An instance of the PineconeClient connected to the service.
        """
        # Import in runtime to save memory
        from pinecone import Pinecone as PineconeClient

        pinecone_client = PineconeClient(self.api_key)
        logger.debug("Connected to Pinecone")
        return pinecone_client


class Qdrant(BaseApiKeyConnection):
    """
    Represents a connection to the Qdrant service.

    Attributes:
        url (str): The URL of the Qdrant service.
            Defaults to the environment variable 'QDRANT_URL'.
        api_key (str): The API key for the Qdrant service.
            Defaults to the environment variable 'QDRANT_API_KEY'.
    """

    url: str = Field(default_factory=partial(get_env_var, "QDRANT_URL"))
    api_key: str = Field(default_factory=partial(get_env_var, "QDRANT_API_KEY"))

    def connect(self) -> "QdrantClient":
        from qdrant_client import QdrantClient

        qdrant_client = QdrantClient(
            url=self.url,
            api_key=self.api_key,
            # The server version check costs a request per client and warns for any server more than a minor away.
            check_compatibility=False,
        )

        return qdrant_client


class Neo4j(BaseConnection):
    """
    Represents a connection to a Neo4j database.

    Attributes:
        uri (str): The Neo4j connection URI, e.g. neo4j://localhost or neo4j+s://xxx.databases.neo4j.io.
        username (str): Username for authentication.
        password (str): Password for authentication.
        database (str | None): Optional database name; if omitted, Neo4j uses the user's home database.
        connectivity_verification_enabled (bool): Whether to call driver.verify_connectivity()
        after creating the driver.
    """

    uri: str = Field(default_factory=partial(get_env_var, "NEO4J_URI"))
    username: str = Field(default_factory=partial(get_env_var, "NEO4J_USERNAME"))
    password: str = Field(default_factory=partial(get_env_var, "NEO4J_PASSWORD"))
    database: str | None = Field(default_factory=partial(get_env_var, "NEO4J_DATABASE", None))
    connectivity_verification_enabled: bool = Field(
        default=True,
        validation_alias="verify_connectivity",
    )

    def connect(self) -> "Neo4jDriver":
        from neo4j import GraphDatabase

        driver = GraphDatabase.driver(self.uri, auth=(self.username, self.password))
        if self.connectivity_verification_enabled:
            driver.verify_connectivity()
        return driver


class HydraDB(BaseConnection):
    """Connection to a HydraDB graph over Bolt.

    HydraDB speaks Bolt, so this uses the ``neo4j`` driver. The token is the password. HydraDB
    ignores the username, but Bolt requires a non-empty one. ``database`` is the HydraDB graph id;
    the server rejects Neo4j's default name ``neo4j``.
    """

    uri: str = Field(default_factory=partial(get_env_var, "HYDRADB_URI", "bolt://localhost:7687"))
    token: str = Field(default_factory=partial(get_env_var, "HYDRADB_TOKEN"))
    username: str = Field(default_factory=partial(get_env_var, "HYDRADB_USERNAME", "dynamiq"))
    database: str = Field(default_factory=partial(get_env_var, "HYDRADB_DATABASE", "default"))
    connectivity_verification_enabled: bool = Field(
        default=True,
        validation_alias="verify_connectivity",
    )

    @model_validator(mode="after")
    def _credentials_present(self) -> "HydraDB":
        # Defaults are not validated against the field type, so a missing token arrives as None
        # rather than failing the ``str`` annotation. Never treat that as a configured credential.
        if not isinstance(self.token, str) or not self.token.strip():
            raise ValueError("HydraDB token is required.")
        if not isinstance(self.username, str) or not self.username.strip():
            raise ValueError("HydraDB username must be a non-empty string.")
        return self

    def connect(self) -> "Neo4jDriver":
        from neo4j import GraphDatabase

        driver = GraphDatabase.driver(self.uri, auth=(self.username, self.token))
        if self.connectivity_verification_enabled:
            driver.verify_connectivity()
        return driver


class WeaviateDeploymentType(str, enum.Enum):
    """
    Defines various deployment types for different Weaviate deployments.

    Attributes:
        WEAVIATE_CLOUD (str): Represents a deployment on Weaviate Cloud.
            Value is 'weaviate_cloud'.
        CUSTOM (str): Represents a custom deployment.
            Value is 'custom'.
    """

    WEAVIATE_CLOUD = "weaviate_cloud"
    CUSTOM = "custom"


class Weaviate(BaseApiKeyConnection):
    """
    Represents a connection to the Weaviate service.

    Attributes:
        deployment_type (WeaviateDeploymentType): The deployment type of the service.
        api_key (str): The API key for the service.
            Defaults to the environment variable 'WEAVIATE_API_KEY'.
        url (str): The URL of the service.
            Defaults to the environment variable 'WEAVIATE_URL'.
        http_host (str): The HTTP host for the service.
            Defaults to the environment variable 'WEAVIATE_HTTP_HOST'.
        http_port (int): The HTTP port for the service.
            Defaults to the environment variable 'WEAVIATE_HTTP_PORT'.
        grpc_host (str): The gRPC host for the service.
            Defaults to the environment variable 'WEAVIATE_GRPC_HOST'.
        grpc_port (int): The gRPC port for the service.
            Defaults to the environment variable 'WEAVIATE_GRPC_PORT'.
        timeout_init (int): Timeout for initialization checks in seconds.
            Defaults to 30.
        timeout_query (int): Timeout for query operations in seconds.
            Defaults to 180.
        timeout_insert (int): Timeout for insert operations in seconds.
            Defaults to 120.
    """

    deployment_type: WeaviateDeploymentType = WeaviateDeploymentType.WEAVIATE_CLOUD
    api_key: str = Field(default_factory=partial(get_env_var, "WEAVIATE_API_KEY"))
    url: str = Field(default_factory=partial(get_env_var, "WEAVIATE_URL"))
    http_host: str = Field(default_factory=partial(get_env_var, "WEAVIATE_HTTP_HOST"))
    http_port: int = Field(default_factory=partial(get_env_var, "WEAVIATE_HTTP_PORT", 443))
    grpc_host: str = Field(default_factory=partial(get_env_var, "WEAVIATE_GRPC_HOST"))
    grpc_port: int = Field(default_factory=partial(get_env_var, "WEAVIATE_GRPC_PORT", 50051))
    timeout_init: int = Field(default=180, description="Timeout for initialization checks in seconds")
    timeout_query: int = Field(default=180, description="Timeout for query operations in seconds")
    timeout_insert: int = Field(default=120, description="Timeout for insert operations in seconds")
    secure: bool = Field(
        default=True,
        description="Whether a custom deployment is reached over TLS. Set to False for a self-hosted Weaviate "
        "served over plain HTTP, such as a local one; an empty api_key then connects without authentication.",
    )

    def connect(self) -> "WeaviateClient":
        """
        Connects to the Weaviate service.

        This method establishes a connection to the Weaviate service using the provided URL and API key.

        Returns:
            WeaviateClient: An instance of the WeaviateClient connected to the specified URL.
        """
        # Import in runtime to save memory
        from weaviate import connect_to_custom, connect_to_weaviate_cloud
        from weaviate.classes.init import AdditionalConfig, Auth, Timeout

        if self.deployment_type == WeaviateDeploymentType.WEAVIATE_CLOUD:
            weaviate_client = connect_to_weaviate_cloud(
                cluster_url=self.url,
                auth_credentials=Auth.api_key(self.api_key),
                additional_config=AdditionalConfig(
                    timeout=Timeout(init=self.timeout_init, query=self.timeout_query, insert=self.timeout_insert)
                ),
            )
            logger.debug(f"Connected to Weaviate with url={self.url}")
            return weaviate_client

        elif self.deployment_type == WeaviateDeploymentType.CUSTOM:
            weaviate_client = connect_to_custom(
                http_host=self.http_host,
                http_port=self.http_port,
                http_secure=self.secure,
                grpc_host=self.grpc_host,
                grpc_port=self.grpc_port,
                grpc_secure=self.secure,
                auth_credentials=Auth.api_key(self.api_key) if self.api_key else None,
                additional_config=AdditionalConfig(
                    timeout=Timeout(
                        init=self.timeout_init, query=self.timeout_query, insert=self.timeout_insert
                    ),  # Values in seconds
                ),
                skip_init_checks=False,
            )
            logger.debug(f"Connected to Weaviate with http_host={self.http_host}")
            return weaviate_client
        else:
            raise ValueError("Invalid deployment type")


class Turbopuffer(BaseApiKeyConnection):
    """
    Represents a connection to the Turbopuffer service.

    Attributes:
        api_key (str): The API key for the service.
            Defaults to the environment variable 'TURBOPUFFER_API_KEY'.
        region (str | None): The region of the service, such as "aws-us-east-1".
            Defaults to the environment variable 'TURBOPUFFER_REGION'.
        base_url (str | None): The API URL of a dedicated or self-hosted cluster. Replaces the regional
            URL when set.
    """

    REGION_PATTERN: ClassVar[re.Pattern] = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")

    api_key: str = Field(default_factory=partial(get_env_var, "TURBOPUFFER_API_KEY"))
    region: str | None = Field(default_factory=partial(get_env_var, "TURBOPUFFER_REGION"))
    base_url: str | None = None

    @property
    def api_url(self) -> str:
        """The URL of the API the connection talks to."""
        if self.base_url:
            return self.base_url
        return f"https://{self._valid_region()}.turbopuffer.com"

    def _valid_region(self) -> str:
        if not self.region or not self.REGION_PATTERN.fullmatch(self.region):
            raise ValueError(f"Invalid Turbopuffer region '{self.region}'. Expected a region such as 'aws-us-east-1'.")
        return self.region

    def connect(self) -> "TurbopufferClient":
        """
        Connects to the Turbopuffer service.

        The SDK reads TURBOPUFFER_REGION and TURBOPUFFER_BASE_URL from the environment whenever they
        are not passed, and rejects a region next to a base URL without a "{region}" placeholder. Both
        are always passed, so the connection's own settings are the only ones used.

        Returns:
            TurbopufferClient: An instance of the Turbopuffer client.

        Raises:
            ValueError: If no base URL is set and the region is missing or invalid.
        """
        from turbopuffer import Turbopuffer as TurbopufferClient

        if self.base_url:
            # An empty region fills the trailing placeholder, which leaves the custom URL unchanged.
            return TurbopufferClient(api_key=self.api_key, base_url=self.base_url + "{region}", region="")
        return TurbopufferClient(
            api_key=self.api_key, base_url="https://{region}.turbopuffer.com", region=self._valid_region()
        )


class Chroma(BaseConnection):
    """
    Represents a connection to the Chroma service.

    Attributes:
        host (str): The host address of the Chroma service, fetched from the environment variable 'CHROMA_HOST'.
        port (int): The port number of the Chroma service, fetched from the environment variable 'CHROMA_PORT'.
    """

    host: str = Field(default_factory=partial(get_env_var, "CHROMA_HOST"))
    port: int = Field(default_factory=partial(get_env_var, "CHROMA_PORT"))

    @property
    def vector_store_cls(self):
        """
        Returns the ChromaVectorStore class.

        This property dynamically imports and returns the ChromaVectorStore class
        from the 'dynamiq.storages.vector' module.

        Returns:
            type: The ChromaVectorStore class.
        """
        from dynamiq.storages.vector import ChromaVectorStore

        return ChromaVectorStore

    def connect(self) -> "ChromaClient":
        """
        Connects to the Chroma service.

        This method establishes a connection to the Chroma service using the provided host and port.

        Returns:
            ChromaClient: An instance of the ChromaClient connected to the specified host and port.
        """
        # Import in runtime to save memory
        from chromadb import HttpClient

        chroma_client = HttpClient(host=self.host, port=self.port)
        logger.debug(f"Connected to Chroma with host={self.host} and port={str(self.port)}")
        return chroma_client


class Unstructured(HttpApiKey):
    """
    Represents a connection to the Unstructured API.

    Attributes:
        url (str): The URL of the Unstructured API, fetched from the environment variable 'UNSTRUCTURED_API_URL'.
        api_key (str): The API key for the Unstructured API, fetched from the environment
            variable 'UNSTRUCTURED_API_KEY'.
    """

    url: str = Field(
        default_factory=partial(
            get_env_var,
            "UNSTRUCTURED_API_URL",
            "https://api.unstructured.io/",
        )
    )
    api_key: str = Field(default_factory=partial(get_env_var, "UNSTRUCTURED_API_KEY"))

    def connect(self):
        """
        Connects to the Unstructured API.
        """
        pass


class Tavily(Http):
    url: str = Field(default="https://api.tavily.com")
    api_key: str = Field(default_factory=partial(get_env_var, "TAVILY_API_KEY"))
    method: Literal[HTTPMethod.POST] = HTTPMethod.POST

    @model_validator(mode="after")
    def setup_headers(self):
        """Setup authorization headers after model validation."""
        if self.api_key:
            self.headers.update({"Authorization": f"Bearer {self.api_key}"})
        return self


class ScaleSerp(Http):
    """
    Connection class for Scale SERP Search API.
    """

    url: str = "https://api.scaleserp.com"
    api_key: str = Field(default_factory=partial(get_env_var, "SERP_API_KEY"))
    method: str = HTTPMethod.GET

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @model_validator(mode="after")
    def setup_params(self):
        """Setup params after model validation."""
        if self.api_key:
            self.params.update({"api_key": self.api_key})
        return self


class ZenRows(Http):
    """
    Connection class for ZenRows Scrape API.
    """

    url: str = "https://api.zenrows.com/v1/"
    api_key: str = Field(default_factory=partial(get_env_var, "ZENROWS_API_KEY"))
    method: str = HTTPMethod.GET

    @model_validator(mode="after")
    def setup_params(self):
        """Setup params after model validation."""
        if self.api_key:
            self.params.update({"apikey": self.api_key})
        return self


class Groq(BaseApiKeyConnection):
    api_key: str = Field(default_factory=partial(get_env_var, "GROQ_API_KEY"))

    def connect(self):
        pass


class TogetherAI(BaseApiKeyConnection):
    api_key: str = Field(default_factory=partial(get_env_var, "TOGETHER_API_KEY"))

    def connect(self):
        pass


class Anyscale(BaseApiKeyConnection):
    api_key: str = Field(default_factory=partial(get_env_var, "ANYSCALE_API_KEY"))

    def connect(self):
        pass


class Firecrawl(Http):
    url: str = Field(default="https://api.firecrawl.dev/v2/")
    api_key: str = Field(default_factory=lambda: get_env_var("FIRECRAWL_API_KEY"))
    method: Literal[HTTPMethod.POST] = HTTPMethod.POST

    @model_validator(mode="after")
    def setup_headers(self):
        """Setup authorization headers after model validation."""
        if self.api_key:
            self.headers.update({"Authorization": f"Bearer {self.api_key}"})
        return self


class E2B(BaseApiKeyConnection):
    api_key: str = Field(default_factory=partial(get_env_var, "E2B_API_KEY"))
    domain: str | None = Field(default_factory=partial(get_env_var, "E2B_DOMAIN"))
    public_preview_domain: str | None = Field(
        default_factory=partial(get_env_var, "E2B_PREVIEW_PUBLIC_DOMAIN", None),
    )

    def connect(self):
        pass


class Daytona(BaseApiKeyConnection):
    api_key: str = Field(default_factory=partial(get_env_var, "DAYTONA_API_KEY"))
    url: str = Field(default_factory=partial(get_env_var, "DAYTONA_API_URL", "https://app.daytona.io/api"))
    target: str | None = Field(default_factory=partial(get_env_var, "DAYTONA_TARGET", None))

    _client: Any = PrivateAttr(default=None)

    def connect(self):
        pass

    def get_client(self):
        """Get or create a cached Daytona SDK client instance."""
        if self._client is None:
            from daytona import Daytona as DaytonaSDK
            from daytona import DaytonaConfig

            config = DaytonaConfig(
                api_key=self.api_key,
                api_url=self.url,
                target=self.target,
            )
            self._client = DaytonaSDK(config)
        return self._client


class Boxd(BaseApiKeyConnection):
    api_key: str = Field(default_factory=partial(get_env_var, "BOXD_API_KEY"))
    org: str | None = Field(default_factory=partial(get_env_var, "BOXD_ORG", None))
    region: str | None = Field(default_factory=partial(get_env_var, "BOXD_REGION", None))

    _client: Any = PrivateAttr(default=None)

    def connect(self):
        pass

    def get_client(self):
        """Get or create a cached boxd SDK client instance."""
        if self._client is None:
            if not self.api_key:
                raise ValueError("A boxd API key is required. Set BOXD_API_KEY or pass api_key to the connection.")
            from boxd import Boxd as BoxdSDK

            self._client = BoxdSDK(api_key=self.api_key, region=self.region)
        return self._client


class HuggingFace(BaseApiKeyConnection):
    api_key: str = Field(default_factory=partial(get_env_var, "HUGGINGFACE_API_KEY"))
    url: str | None = Field(
        default=None,
        description=(
            "Endpoint of a dedicated or self-hosted model for the PII or prompt-injection detector, such as an "
            "Inference Endpoint or Text Embeddings Inference. It serves one model, so each detector needs a connection "
            "of its own. Left empty, the detectors call the Hugging Face router for their model."
        ),
    )

    def connect(self):
        pass


class WatsonX(BaseApiKeyConnection):
    api_key: str = Field(default_factory=partial(get_env_var, "WATSONX_API_KEY"))
    project_id: str = Field(default_factory=partial(get_env_var, "WATSONX_PROJECT_ID"))
    url: str = Field(default_factory=partial(get_env_var, "WATSONX_URL"))

    def connect(self):
        pass

    @property
    def conn_params(self) -> dict:
        """
        Returns the parameters required for connection.

        Returns:
            dict: A dictionary containing

                -the API key with the key 'api_key'.

                -the project ID with the key 'project_id'.

                -the url with the key 'url'.
        """
        return {
            "api_key": self.api_key,
            "project_id": self.project_id,
            "api_base": self.url,
        }


class AzureAI(BaseApiKeyConnection):
    api_key: str = Field(default_factory=partial(get_env_var, "AZURE_API_KEY"))
    url: str = Field(default_factory=partial(get_env_var, "AZURE_URL"))
    api_version: str = Field(default_factory=partial(get_env_var, "AZURE_API_VERSION"))

    def connect(self):
        pass

    @property
    def conn_params(self) -> dict:
        """
        Returns the parameters required for connection.

        Returns:
            dict: A dictionary containing

                -the API key with the key 'api_key'.

                -the base url with the key 'api_base'.

                -the API version with the key 'api_version'.
        """
        return {
            "api_base": self.url,
            "api_key": self.api_key,
            "api_version": self.api_version,
        }


class DeepInfra(BaseApiKeyConnection):
    api_key: str = Field(default_factory=partial(get_env_var, "DEEPINFRA_API_KEY"))

    def connect(self):
        pass


class Cerebras(BaseApiKeyConnection):
    api_key: str = Field(default_factory=partial(get_env_var, "CEREBRAS_API_KEY"))

    def connect(self):
        pass


class Replicate(BaseApiKeyConnection):
    api_key: str = Field(default_factory=partial(get_env_var, "REPLICATE_API_KEY"))

    def connect(self):
        pass


class AI21(BaseApiKeyConnection):
    api_key: str = Field(default_factory=partial(get_env_var, "AI21_API_KEY"))

    def connect(self):
        pass


class SambaNova(BaseApiKeyConnection):
    api_key: str = Field(default_factory=partial(get_env_var, "SAMBANOVA_API_KEY"))

    def connect(self):
        pass


class Novita(BaseApiKeyConnection):
    api_key: str = Field(default_factory=partial(get_env_var, "NOVITA_API_KEY"))

    def connect(self):
        pass


class MilvusDeploymentType(str, enum.Enum):
    """
    Defines general deployment types for Milvus deployments.
    Attributes:
        FILE (str): Represents a file-based deployment, validated with a .db suffix.
        HOST (str): Represents a host-based deployment, which could be a cloud, cluster,
                    or single machine with or without authentication.
    """

    FILE = "file"
    HOST = "host"


class Milvus(BaseConnection):
    """
    Represents a connection to the Milvus service.

    Attributes:
        deployment_type (MilvusDeploymentType): The deployment type of the Milvus service
        api_key (Optional[str]): The API key for Milvus
        uri (str): The URI for the Milvus instance (file path or host URL).
    """

    deployment_type: MilvusDeploymentType = MilvusDeploymentType.HOST
    uri: str = Field(default_factory=partial(get_env_var, "MILVUS_URI", "http://localhost:19530"))
    api_key: str | None = Field(default_factory=partial(get_env_var, "MILVUS_API_TOKEN", None))

    @field_validator("uri")
    @classmethod
    def validate_uri(cls, uri: str, values: ValidationInfo) -> str:
        deployment_type = values.data.get("deployment_type")

        if deployment_type == MilvusDeploymentType.FILE and not uri.endswith(".db"):
            raise ValueError("For FILE deployment, URI should point to a file ending with '.db'.")

        return uri

    def connect(self):
        from pymilvus import MilvusClient

        if self.deployment_type == MilvusDeploymentType.FILE:
            milvus_client = MilvusClient(uri=self.uri)

        elif self.deployment_type == MilvusDeploymentType.HOST:
            if self.api_key:
                milvus_client = MilvusClient(uri=self.uri, token=self.api_key)
            else:
                milvus_client = MilvusClient(uri=self.uri)

        else:
            raise ValueError("Invalid deployment type for Milvus connection.")

        return milvus_client


class Perplexity(BaseApiKeyConnection):
    api_key: str = Field(default_factory=partial(get_env_var, "PERPLEXITYAI_API_KEY"))

    def connect(self):
        pass


class DeepSeek(BaseApiKeyConnection):
    api_key: str = Field(default_factory=partial(get_env_var, "DEEPSEEK_API_KEY"))

    def connect(self):
        pass


# psycopg waits 130 s for each address it tries, and the MySQL driver as long as the operating system does, which
# holds a run that long when a database can't be reached. A serverless database that paused, such as Aurora
# Serverless at 0 ACUs, takes about 15 s to resume as a connection arrives.
SQL_CONNECT_TIMEOUT_SECONDS = 30


def _pem_files(**pems: str | None) -> tuple[tempfile.TemporaryDirectory | None, dict[str, str]]:
    """Writes each PEM text given to a file that only this process's user can read, for drivers that take paths.

    Returns:
        The directory that holds the files, which deletes them as it is cleaned up, or None when nothing was given;
        and the files' paths by name.
    """
    if not any(pems.values()):
        return None, {}
    directory = tempfile.TemporaryDirectory(prefix="dynamiq-tls-")
    try:
        paths = {}
        for name, pem in pems.items():
            if pem:
                path = os.path.join(directory.name, f"{name}.pem")
                with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as file:
                    file.write(pem)
                paths[name] = path
    except BaseException:
        directory.cleanup()
        raise
    return directory, paths


class PostgreSQLSSL(BaseModel):
    """
    TLS for a PostgreSQL connection. libpq judges the settings as the connection opens, so settings that can't work
    fail there, as a server that can't be reached does.

    Attributes:
        mode (str): libpq's sslmode. "verify-full" checks the server's certificate and its name against the host;
            "verify-ca" checks the certificate alone; "require" encrypts without checking; "prefer", the default,
            encrypts when the server can.
        root_cert (str | None): The certificate authority that signed the server's certificate, as PEM text, or
            "system" for the authorities the system trusts, which libpq takes with "verify-full" alone. Without it,
            "verify-ca" and "verify-full" check against libpq's own file, ~/.postgresql/root.crt, and don't connect
            when there is none.
        cert (str | None): A client certificate, as PEM text, for a server that asks for one, with its key.
        key (str | None): The client certificate's private key, as PEM text.
    """

    mode: Literal["disable", "allow", "prefer", "require", "verify-ca", "verify-full"] = "prefer"
    root_cert: str | None = None
    cert: str | None = None
    key: str | None = Field(default=None, repr=False)

    model_config = ConfigDict(hide_input_in_errors=True)

    def libpq_params(self) -> tuple[tempfile.TemporaryDirectory | None, dict[str, str]]:
        """libpq's TLS parameters, with each certificate and key in a file, and the directory that holds the files,
        which deletes them as it is cleaned up."""
        params = {"sslmode": self.mode}
        root_cert = self.root_cert
        if root_cert == "system":
            # libpq's own "system" reads OpenSSL's default paths, which psycopg's binary package sets to a directory
            # of its build: the system's bundle goes by the path Python's ssl module finds. With any other mode, libpq
            # refuses "system", naming verify-full.
            bundle = ssl.get_default_verify_paths().cafile if self.mode == "verify-full" else None
            params["sslrootcert"] = bundle or "system"
            root_cert = None
        directory, paths = _pem_files(sslrootcert=root_cert, sslcert=self.cert, sslkey=self.key)
        return directory, {**params, **paths}


class SSHTunnel(BaseModel):
    """
    An SSH tunnel to reach a database server through, as the platform stores one with a PostgreSQL, MySQL or
    ClickHouse connection. No connection opens one.

    Attributes:
        host (str): The SSH server's host name or address.
        port (int): The SSH server's port.
        user (str): The user to sign in to the SSH server as.
        private_key (str | None): The private key to sign in with.
        private_key_passphrase (str | None): The passphrase the private key is encrypted with.
    """

    host: str
    port: int = 22
    user: str
    private_key: str | None = Field(default=None, repr=False)
    private_key_passphrase: str | None = Field(default=None, repr=False)

    model_config = ConfigDict(hide_input_in_errors=True)


class PostgreSQL(BaseConnection):
    """
    Represents a connection to PostgreSQL.

    Attributes:
        host (str): The server's host name or address.
        port (int): The server's port.
        database (str): The database to connect to.
        user (str): The user to sign in as.
        password (str): The user's password.
        ssl (PostgreSQLSSL | None): TLS settings. Without them, the connection encrypts when the server can.
        ssh_tunnel (SSHTunnel | None): An SSH tunnel to reach the server through, which the connection doesn't open:
            the SQL executor refuses a limited query on a connection that names one rather than connect directly.
    """

    host: str = Field(default_factory=partial(get_env_var, "POSTGRESQL_HOST", "localhost"))
    port: int = Field(default_factory=partial(get_env_var, "POSTGRESQL_PORT", 5432))
    database: str = Field(default_factory=partial(get_env_var, "POSTGRESQL_DATABASE", "db"))
    user: str = Field(default_factory=partial(get_env_var, "POSTGRESQL_USER", "postgres"))
    password: str = Field(default_factory=partial(get_env_var, "POSTGRESQL_PASSWORD", "password"))
    ssl: PostgreSQLSSL | None = None
    ssh_tunnel: SSHTunnel | None = None

    # Keeps the password and the TLS and SSH keys out of validation errors: pydantic hides an input as the model it
    # validates says, not as PostgreSQLSSL or SSHTunnel does.
    model_config = ConfigDict(hide_input_in_errors=True)

    def connect(self):
        try:
            import psycopg

            files, tls = self.ssl.libpq_params() if self.ssl else (None, {})
            try:
                conn = psycopg.connect(
                    host=self.host,
                    port=self.port,
                    dbname=self.database,
                    user=self.user,
                    password=self.password,
                    row_factory=psycopg.rows.dict_row,
                    connect_timeout=SQL_CONNECT_TIMEOUT_SECONDS,
                    # Prepared statements fail behind a pooler in transaction mode, such as PgBouncer or Supavisor.
                    prepare_threshold=None,
                    **tls,
                )
            except BaseException:
                if files is not None:
                    files.cleanup()
                raise
            if files is not None:
                # libpq reads the files again to cancel a query, over a connection of its own, so they go only with
                # the connection.
                weakref.finalize(conn, files.cleanup)
            conn.autocommit = True
            logger.debug(
                f"Connected to PostgreSQL with host={self.host}, "
                f"port={str(self.port)}, user={self.user}, "
                f"database={self.database}."
            )
            return conn
        except Exception as e:
            raise ConnectionError(f"Failed to connect to PostgreSQL: {str(e)}")

    @property
    def conn_params(self) -> str:
        """
        Returns the parameters required for connection.

        Returns:
            dict: A string containing the host, the port, the database,
            the user, and the password for the connection.
        """
        user, password, database = (quote(value, safe="") for value in (self.user, self.password, self.database))
        return f"postgresql://{user}:{password}@{self.host}:{self.port}/{database}"


class ApacheAGE(PostgreSQL):
    """
    Represents a connection to PostgreSQL with Apache AGE enabled.
    """

    pass


class Exa(Http):
    """
    Represents a connection to the Exa AI Search API.

    Attributes:
        url (str): The URL of the Exa API.
        method (Literal[HTTPMethod.POST]): HTTP method used for the request, defaults to POST.
        api_key (str): The API key for authentication, fetched from the environment variable 'EXA_API_KEY'.
    """

    url: Literal["https://api.exa.ai"] = Field(default="https://api.exa.ai")
    method: Literal[HTTPMethod.POST] = HTTPMethod.POST
    api_key: str = Field(default_factory=partial(get_env_var, "EXA_API_KEY"))

    @model_validator(mode="after")
    def setup_headers(self):
        """Setup headers after model validation."""
        if self.api_key:
            self.headers.update({"x-api-key": self.api_key, "Content-Type": "application/json"})
        return self


class Linkup(Http):
    """
    Represents a connection to the Linkup Search API.

    Attributes:
        url (str): The URL of the Linkup API.
        method (Literal[HTTPMethod.POST]): HTTP method used for the request, defaults to POST.
        api_key (str): The API key for authentication, fetched from the environment variable 'LINKUP_API_KEY'.
    """

    url: str = Field(default="https://api.linkup.so/v1/")
    method: Literal[HTTPMethod.POST] = HTTPMethod.POST
    api_key: str = Field(default_factory=partial(get_env_var, "LINKUP_API_KEY"))

    @model_validator(mode="after")
    def setup_headers(self):
        """Setup headers after model validation."""
        if self.api_key:
            self.headers.update({"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"})
        return self


DEFAULT_OLLAMA_URL = "http://localhost:11434"


def _default_ollama_url() -> str:
    raw = get_env_var("OLLAMA_API_BASE", "").strip() or get_env_var("OLLAMA_HOST", "").strip()
    if not raw:
        return DEFAULT_OLLAMA_URL
    if "://" in raw:
        return raw
    parsed = urlsplit(f"http://{raw}")
    host = parsed.hostname or "localhost"
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    port = parsed.port if parsed.port is not None else 11434
    return f"http://{host}:{port}{parsed.path}"


class Ollama(BaseConnection):
    """Represents a connection to Ollama API.

    Attributes:
        url (str): The URL of the Ollama API, resolved from ``OLLAMA_API_BASE`` or
            ``OLLAMA_HOST`` environment variables when not provided explicitly,
            defaulting to "http://localhost:11434".
    """

    url: str = Field(default_factory=_default_ollama_url)

    def connect(self):
        """Connects to the Ollama API.

        Returns:
            requests: A requests module for making HTTP requests to the API.
        """
        import requests

        return requests

    @property
    def conn_params(self) -> dict:
        """Returns the parameters required for connection.

        Returns:
            dict: A dictionary containing the base url with the key 'api_base'.
        """
        return {
            "api_base": self.url,
        }


class Jina(Http):
    """
    Connection class for Jina Scrape API.
    """

    api_key: str = Field(default_factory=partial(get_env_var, "JINA_API_KEY"))
    method: Literal[HTTPMethod.GET] = HTTPMethod.GET

    @model_validator(mode="after")
    def setup_headers(self):
        """Setup headers after model validation."""
        if self.api_key:
            self.headers.update({"Authorization": f"Bearer {self.api_key}"})
        return self


class MySQL(BaseConnection):
    """
    Represents a connection to MySQL or MariaDB.

    Attributes:
        host (str): The server's host name or address.
        port (int): The server's port.
        database (str): The database to connect to.
        user (str): The user to sign in as.
        password (str): The user's password.
        ssh_tunnel (SSHTunnel | None): An SSH tunnel to reach the server through, which the connection doesn't open:
            the SQL executor refuses a limited query on a connection that names one rather than connect directly.
    """

    host: str = Field(default_factory=partial(get_env_var, "MYSQL_HOST", "localhost"))
    port: int = Field(default_factory=partial(get_env_var, "MYSQL_PORT", 3306))
    database: str = Field(default_factory=partial(get_env_var, "MYSQL_DATABASE", "db"))
    user: str = Field(default_factory=partial(get_env_var, "MYSQL_USER", "mysql"))
    password: str = Field(default_factory=partial(get_env_var, "MYSQL_PASSWORD", "password"))
    ssh_tunnel: SSHTunnel | None = None

    # Keeps the password and the SSH key out of validation errors: pydantic hides an input as the model it validates
    # says, not as SSHTunnel does.
    model_config = ConfigDict(hide_input_in_errors=True)

    def connect(self):
        import mysql.connector
        from mysql.connector.constants import ClientFlag

        try:
            conn = mysql.connector.connect(
                host=self.host,
                port=self.port,
                database=self.database,
                user=self.user,
                passwd=self.password,
                connection_timeout=SQL_CONNECT_TIMEOUT_SECONDS,
                # With several statements in one call the server runs them all, and the results nobody reads break
                # every later query on the connection.
                client_flags=[-ClientFlag.MULTI_STATEMENTS],
                # The same protocol on every Python: the C extension, which the driver picks where a wheel of it ships,
                # has no shutdown(), which drops the rows a query leaves unread rather than read them all.
                use_pure=True,
            )
            conn.autocommit = True
            logger.debug(
                f"Connected to MySQL with host={self.host}, " f"user={self.user}, " f"database={self.database}."
            )
            return conn
        except mysql.connector.Error as e:
            raise ConnectionError(f"Failed to connect to MySQL: {str(e)}")

    @property
    def cursor_params(self) -> dict:
        return {"dictionary": True}


class Snowflake(BaseConnection):
    user: str = Field(default_factory=partial(get_env_var, "SNOWFLAKE_USER", "snowflake"))
    password: str = Field(default_factory=partial(get_env_var, "SNOWFLAKE_PASSWORD", "password"))
    account: str = Field(default_factory=partial(get_env_var, "SNOWFLAKE_ACCOUNT", "account"))
    warehouse: str = Field(default_factory=partial(get_env_var, "SNOWFLAKE_WAREHOUSE", "warehouse"))
    database: str = Field(default_factory=partial(get_env_var, "SNOWFLAKE_DATABASE", "db"))
    snowflake_schema: str = Field(default_factory=partial(get_env_var, "SNOWFLAKE_SCHEMA", "schema"), alias="schema")

    def connect(self):
        import snowflake.connector

        try:
            conn = snowflake.connector.connect(
                user=self.user,
                password=self.password,
                account=self.account,
                warehouse=self.warehouse,
                database=self.database,
                schema=self.snowflake_schema,
            )
            logger.debug(
                f"Connected to Snowflake using account={self.account}, "
                f"warehouse={str(self.warehouse)}, user={self.user}, "
                f"database={self.database}, schema={self.snowflake_schema}."
            )
            return conn
        except Exception as e:
            raise ConnectionError(f"Failed to connect to Snowflake: {str(e)}")

    @property
    def cursor_params(self) -> dict:
        from snowflake.connector import DictCursor

        return {"cursor_class": DictCursor}


class AWSRedshift(BaseConnection):
    host: str = Field(default_factory=partial(get_env_var, "AWS_REDSHIFT_HOST"))
    port: int = Field(default_factory=partial(get_env_var, "AWS_REDSHIFT_PORT", 5439))
    database: str = Field(default_factory=partial(get_env_var, "AWS_REDSHIFT_DATABASE", "db"))
    user: str = Field(default_factory=partial(get_env_var, "AWS_REDSHIFT_USER", "awsuser"))
    password: str = Field(default_factory=partial(get_env_var, "AWS_REDSHIFT_PASSWORD", "password"))

    def connect(self):
        try:
            import psycopg

            conn = psycopg.connect(
                host=self.host,
                port=self.port,
                dbname=self.database,
                user=self.user,
                password=self.password,
                client_encoding="utf-8",
                row_factory=psycopg.rows.dict_row,
                connect_timeout=SQL_CONNECT_TIMEOUT_SECONDS,
                # After a prepared statement psycopg may send DEALLOCATE ALL, which Redshift refuses.
                prepare_threshold=None,
            )
            conn.autocommit = True
            # Redshift doesn't report the IntervalStyle psycopg needs to parse an interval, so it comes back as text.
            conn.adapters.register_loader("interval", psycopg.types.string.TextLoader)
            logger.debug(
                f"Connected to Amazon Redshift with host={self.host}, "
                f"port={str(self.port)}, user={self.user}, "
                f"database={self.database}."
            )
            return conn
        except Exception as e:
            raise ConnectionError(f"Failed to connect to Amazon Redshift : {str(e)}")


_ca_directory_path: Path | None = None
_ca_directory_lock = threading.Lock()


def _ca_directory() -> Path:
    """A directory for certificate authorities' files, private to this process's user, so no other user can plant a
    file there for a connection to trust. It is made again should a cleanup of /tmp delete it, or anything leave it
    other than as made."""
    global _ca_directory_path
    with _ca_directory_lock:
        if _ca_directory_path is None or not _is_private_directory(_ca_directory_path):
            _ca_directory_path = Path(tempfile.mkdtemp(prefix="dynamiq-ca-"))
        return _ca_directory_path


def _is_private_directory(path: Path) -> bool:
    """Whether a path is a directory, not a link, that only this process's user can use, where the system says."""
    try:
        status = path.lstat()
    except FileNotFoundError:
        return False
    if not stat.S_ISDIR(status.st_mode):
        return False
    # Windows has no user ids here: its temporary directories are each user's own.
    effective_user = getattr(os, "geteuid", None)
    return effective_user is None or (status.st_uid == effective_user() and not status.st_mode & 0o077)


# ClickHouse's ports for its native protocol, which clickhouse-connect doesn't speak, and its HTTP ports with TLS.
_CLICKHOUSE_NATIVE_PORTS = {9000: 8123, 9440: 8443}
_CLICKHOUSE_TLS_PORTS = (443, 8443)


def _tls_failure(error: BaseException) -> str | None:
    """What failed in a TLS handshake under a driver's own error, which names only the request it was making."""
    cause: BaseException | None = error
    while cause is not None and not isinstance(cause, ssl.SSLError):
        cause = cause.__cause__ or cause.__context__
    if isinstance(cause, ssl.SSLCertVerificationError):
        return (
            f"the server's certificate couldn't be verified ({cause.verify_message}). If a certificate authority of "
            "your own signed it, add that authority's certificate."
        )
    return f"the TLS handshake failed ({cause.reason or cause})." if cause is not None else None


class ClickHouseSSL(BaseModel):
    """
    TLS for a ClickHouse connection.

    Attributes:
        root_cert (str): The certificate authority that signed the server's certificate, as PEM text, for a server
            whose certificate no public authority signed.
    """

    root_cert: str = Field(min_length=1)


class ClickHouse(BaseConnection):
    """
    Represents a connection to ClickHouse over its HTTP interface: ClickHouse Cloud or a server of one's own.

    Attributes:
        host (str): The server's host name, such as abc123.us-east-1.aws.clickhouse.cloud.
        port (int | None): The HTTP port: 8443 with TLS, which ClickHouse Cloud serves, or 8123 without. The native
            protocol's ports, 9000 and 9440, don't work. Without it, the port follows `secure`.
        database (str | None): The database a query uses for tables it doesn't qualify.
        username (str | None): The user to sign in as, with `password`. For the SQL tool's limits, a user that only
            reads is best granted SELECT alone, or given a settings profile with readonly = 2: with readonly = 1 it
            may set no limit, so its profile must set max_execution_time.
        password (str | None): The user's password.
        access_token (str | None): A ClickHouse Cloud access token (a JWT), in place of a username and password.
        secure (bool | None): Whether to connect with TLS. Without it, TLS follows the port: on for 443 and 8443.
        verify (bool | None): Whether to check the server's certificate. On unless set to False.
        ssl (ClickHouseSSL | None): A certificate authority to check the server's certificate by.
        ssh_tunnel (SSHTunnel | None): An SSH tunnel to reach the server through, which isn't supported: a
            connection that names one refuses to connect rather than connect directly.
    """

    host: str = Field(min_length=1)
    port: int | None = None
    database: str | None = None
    username: str | None = None
    password: str | None = None
    access_token: str | None = None
    secure: bool | None = None
    verify: bool | None = None
    ssl: ClickHouseSSL | None = None
    ssh_tunnel: SSHTunnel | None = None

    # Keeps the password, the token and the SSH key out of validation errors.
    model_config = ConfigDict(hide_input_in_errors=True)

    def _endpoint(self) -> tuple[bool, int]:
        """Whether to use TLS, and the port.

        Raises:
            ConnectionError: If the port is one of the native protocol's, or contradicts `secure`.
        """
        if self.port in _CLICKHOUSE_NATIVE_PORTS:
            raise ConnectionError(
                f"Port {self.port} is ClickHouse's native protocol, which this connection doesn't use: connect to the "
                f"HTTP interface, port {_CLICKHOUSE_NATIVE_PORTS[self.port]}."
            )
        # A certificate authority to check the server by means TLS, which keeps the password off the wire.
        secure = self.secure if self.secure is not None else self.port in _CLICKHOUSE_TLS_PORTS or self.ssl is not None
        if self.port in _CLICKHOUSE_TLS_PORTS and not secure:
            raise ConnectionError(f"Port {self.port} serves ClickHouse over TLS: turn secure on, or use port 8123.")
        if self.port == 8123 and secure:
            raise ConnectionError("Port 8123 serves ClickHouse without TLS: use port 8443 for TLS.")
        return secure, self.port or (8443 if secure else 8123)

    def connect(self) -> "ClickHouseClient":
        """
        Connects to ClickHouse and reads the server's settings.

        Returns:
            clickhouse_connect.driver.client.Client: A client that several threads may query at once.

        Raises:
            ConnectionError: If the connection's settings contradict each other, or the server refuses it.
        """
        import clickhouse_connect

        if self.ssh_tunnel:
            raise ConnectionError(
                "ClickHouse connections through an SSH tunnel aren't supported: connect to the server directly."
            )
        secure, port = self._endpoint()
        if self.access_token and (self.username or self.password):
            raise ConnectionError(
                "Sign in to ClickHouse with an access token or with a username and password, not both."
            )
        if self.access_token and not secure:
            raise ConnectionError("A ClickHouse access token is only sent over TLS: turn secure on.")
        if self.access_token:
            credentials = {"access_token": self.access_token}
        else:
            # ClickHouse's own user, which a server of one's own starts with.
            credentials = {"username": self.username or "default"}
            if self.password is not None:
                credentials["password"] = self.password
        ca_cert = self._ca_cert_path() if self.ssl else None
        try:
            client = clickhouse_connect.get_client(
                host=self.host,
                port=port,
                interface="https" if secure else "http",
                database=self.database or None,
                verify=self.verify is not False,
                ca_cert=ca_cert,
                connect_timeout=SQL_CONNECT_TIMEOUT_SECONDS,
                # A backstop: a query's own time limit, and the executor's, stop it well before this.
                send_receive_timeout=300,
                # A session would let only one query run at a time on a client that runs share.
                autogenerate_session_id=False,
                show_clickhouse_errors="scrub",
                tz_mode="aware",
                **credentials,
            )
        except Exception as error:
            raise ConnectionError(
                f"Failed to connect to ClickHouse at {self.host}:{port}: {_tls_failure(error) or error}"
            ) from error
        logger.debug(f"Connected to ClickHouse at {self.host}:{port}, secure={secure}, database={self.database}.")
        return client

    def _ca_cert_path(self) -> str:
        """The certificate authority in a file, as clickhouse-connect takes it. The file stays while the process
        does, since each new connection to the server reads it, in a directory only this process's user can use."""
        pem = self.ssl.root_cert
        path = _ca_directory() / f"{hashlib.sha256(pem.encode()).hexdigest()}.pem"
        if not path.exists():
            with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, suffix=".tmp") as file:
                file.write(pem)
            os.replace(file.name, path)
        return str(path)


class Elasticsearch(BaseConnection):
    """
    Represents a connection to the Elasticsearch service.

    Attributes:
        url (str): The URL of the Elasticsearch service
        api_key (str): API key for authentication
        username (str): Username for basic authentication
        password (str): Password for basic authentication
        cloud_id (str): Cloud ID for Elastic Cloud deployment
        ca_path (str): Path to CA certificate for SSL verification
        verify_certs (bool): Whether to verify SSL certificates
        use_ssl (bool): Whether to use SSL for connection
    """

    url: str = Field(default_factory=partial(get_env_var, "ELASTICSEARCH_URL", None))
    api_key_id: str | None = Field(default_factory=partial(get_env_var, "ELASTICSEARCH_API_KEY_ID", None))
    api_key: str | None = Field(default_factory=partial(get_env_var, "ELASTICSEARCH_API_KEY", None))
    username: str | None = Field(default_factory=partial(get_env_var, "ELASTICSEARCH_USERNAME", None))
    password: str | None = Field(default_factory=partial(get_env_var, "ELASTICSEARCH_PASSWORD", None))
    cloud_id: str | None = Field(default_factory=partial(get_env_var, "ELASTICSEARCH_CLOUD_ID", None))
    ca_path: str | None = Field(default_factory=partial(get_env_var, "ELASTICSEARCH_CA_PATH", None))
    verify_certs: bool = Field(default_factory=partial(get_env_var, "ELASTICSEARCH_VERIFY_CERTS", False))
    use_ssl: bool = Field(default_factory=partial(get_env_var, "ELASTICSEARCH_USE_SSL", True))

    def connect(self):
        """
        Connects to the Elasticsearch service.

        Returns:
            elasticsearch.Elasticsearch: An instance of the Elasticsearch client.

        Raises:
            ConnectionError: If connection fails
            ValueError: If neither API key nor basic auth credentials are provided
        """

        from elasticsearch import Elasticsearch
        from elasticsearch.exceptions import AuthenticationException

        conn_params = {}

        if self.api_key is not None:
            if self.api_key_id is not None:
                conn_params["api_key"] = (self.api_key_id, self.api_key)
            else:
                conn_params["api_key"] = self.api_key
        elif self.username is not None and self.password is not None:
            conn_params["basic_auth"] = (self.username, self.password)
        elif self.cloud_id is None:  # Only require auth for non-cloud deployments
            raise ValueError("Either API key or username/password must be provided")

        if self.use_ssl:
            if self.ca_path is not None:
                conn_params["ca_certs"] = self.ca_path
            conn_params["verify_certs"] = self.verify_certs

        if self.cloud_id is not None:
            conn_params["cloud_id"] = self.cloud_id
        else:
            conn_params["hosts"] = [self.url]

        try:
            es_client = Elasticsearch(**conn_params)
        except Exception as e:
            raise ConnectionError(f"Failed to connect to Elasticsearch: {str(e)}")

        if not es_client.ping():
            try:
                info = es_client.info()
            except AuthenticationException as e:
                info = f"Authentication error: {e}"
            raise ConnectionError(f"Failed to connect to Elasticsearch. {info}")

        logger.debug(f"Connected to Elasticsearch at {self.cloud_id or self.url}")
        return es_client


class AWSOpenSearch(AWS):
    """
    Represents a connection to AWS OpenSearch Service.

    Attributes:
        host (str): The OpenSearch domain endpoint host.
        port (int): The port number for the OpenSearch domain. Defaults to 443.
        region (str): AWS region where the OpenSearch domain is located.
        access_key_id (str): AWS access key ID for authentication.
        secret_access_key (str): AWS secret access key for authentication.
        profile (str): AWS profile name to use for authentication.
        service (str): AWS service name. Defaults to 'es' for Elasticsearch/OpenSearch.
        use_ssl (bool): Whether to use SSL for the connection. Defaults to True.
        verify_certs (bool): Whether to verify SSL certificates. Defaults to True.
        ca_certs (str): Path to CA certificates for SSL verification.
    """

    host: str = Field(default_factory=partial(get_env_var, "AWS_OPENSEARCH_HOST"))
    port: int = Field(default_factory=partial(get_env_var, "AWS_OPENSEARCH_PORT", 443))

    service: str = Field(default_factory=partial(get_env_var, "AWS_OPENSEARCH_SERVICE", "es"))
    use_ssl: bool = Field(default_factory=partial(get_env_var, "AWS_OPENSEARCH_USE_SSL", True))
    verify_certs: bool = Field(default_factory=partial(get_env_var, "AWS_OPENSEARCH_VERIFY_CERTS", True))
    ca_certs: str | None = Field(default_factory=partial(get_env_var, "AWS_OPENSEARCH_CA_CERTS"))

    def connect(self):
        """
        Connect to AWS OpenSearch using inherited AWS credentials/session logic.
        """
        from opensearchpy import OpenSearch, RequestsHttpConnection
        from requests_aws4auth import AWS4Auth

        session = self.get_boto3_session()
        credentials = session.get_credentials()

        if not credentials:
            raise ValueError("Missing AWS credentials: provide profile or access_key_id/secret_access_key")

        awsauth = AWS4Auth(
            credentials.access_key,
            credentials.secret_key,
            self.region,
            self.service,
            session_token=credentials.token,
        )

        conn_params = {
            "hosts": [{"host": self.host, "port": self.port}],
            "http_auth": awsauth,
            "use_ssl": self.use_ssl,
            "verify_certs": self.verify_certs,
            "connection_class": RequestsHttpConnection,
        }

        if self.ca_certs:
            conn_params["ca_certs"] = self.ca_certs

        try:
            client = OpenSearch(**conn_params)
        except Exception as e:
            raise ConnectionError(f"Failed to connect to AWS OpenSearch: {e}")

        if not client.ping():
            raise ConnectionError(f"Failed to ping AWS OpenSearch cluster at {self.host}:{self.port}")

        logger.debug(
            f"Connected to AWS OpenSearch at {self.host}:{self.port} (region={self.region}, profile={self.profile})"
        )
        return client

    @property
    def conn_params(self) -> dict:
        """
        Merge inherited AWS params with OpenSearch-specific settings.
        """
        params = super().conn_params

        params.update(
            {
                "hosts": [{"host": self.host, "port": self.port}],
                "service": self.service,
                "use_ssl": self.use_ssl,
                "verify_certs": self.verify_certs,
            }
        )

        if self.ca_certs:
            params["ca_certs"] = self.ca_certs

        return params


class xAI(BaseApiKeyConnection):
    api_key: str = Field(default_factory=partial(get_env_var, "XAI_API_KEY"))

    def connect(self):
        pass


class FireworksAI(BaseApiKeyConnection):
    api_key: str = Field(default_factory=partial(get_env_var, "FIREWORKS_AI_API_KEY"))

    def connect(self):
        pass


class NvidiaNIM(BaseApiKeyConnection):
    url: str = Field(default_factory=partial(get_env_var, "NVIDIA_NIM_URL"))
    api_key: str = Field(default_factory=partial(get_env_var, "NVIDIA_NIM_API_KEY"))

    def connect(self):
        pass

    @property
    def conn_params(self) -> dict:
        """
        Returns the parameters required for connection.
        """
        return {
            "api_base": self.url,
            "api_key": self.api_key,
        }


class Databricks(BaseApiKeyConnection):
    url: str = Field(default_factory=partial(get_env_var, "DATABRICKS_API_BASE"))
    api_key: str = Field(default_factory=partial(get_env_var, "DATABRICKS_API_KEY"))

    def connect(self):
        pass

    @property
    def conn_params(self) -> dict:
        """
        Returns the parameters required for connection.
        """
        return {
            "api_base": self.url,
            "api_key": self.api_key,
        }


def merge_mcp_http_headers(base: dict[str, Any] | None, extra: dict[str, Any] | None) -> dict[str, Any] | None:
    """Merge connection-level and per-call MCP HTTP headers without mutating either dict.

    Per-call values win on duplicate keys, compared case-insensitively as HTTP header names are: a
    per-call ``authorization`` replaces the connection's ``Authorization`` instead of being sent next
    to it. An empty merge returns ``None`` so the MCP client keeps its default (no extra headers)
    rather than sending ``{}``.
    """
    merged: dict[str, Any] = {}
    names: dict[str, str] = {}  # lowercased name -> the spelling kept in ``merged``
    for headers in (base or {}, extra or {}):
        for key, value in headers.items():
            merged.pop(names.get(str(key).lower(), key), None)
            names[str(key).lower()] = key
            merged[key] = value
    return merged or None


class MCPSse(BaseConnection):
    url: str = Field(..., description="The SSE endpoint URL to connect to.")
    headers: dict[str, Any] | None = Field(default=None, description="Optional headers to include in the SSE request.")
    timeout: float = Field(default=5.0, description="Timeout in seconds for establishing the initial connection.")
    sse_read_timeout: float = Field(default=60 * 5, description="Timeout for reading SSE messages (in seconds).")

    def connect(self, headers: dict[str, Any] | None = None):
        """
        Establishes an SSE connection.

        Args:
            headers: Optional per-call headers merged over ``self.headers``. The connection's
                stored headers are not mutated, so concurrent runs can pass different values.

        Returns:
            Async context manager for the SSE client.
        """
        from mcp.client.sse import sse_client

        return sse_client(
            url=self.url,
            headers=merge_mcp_http_headers(self.headers, headers),
            timeout=self.timeout,
            sse_read_timeout=self.sse_read_timeout,
        )


class MCPStreamableHTTP(BaseConnection):
    url: str = Field(..., description="The endpoint URL to connect to.")
    headers: dict[str, Any] | None = Field(default=None, description="Optional headers to include in the request.")
    timeout: float = Field(default=30.0, description="Timeout in seconds for establishing the initial connection.")
    sse_read_timeout: float = Field(default=60 * 5, description="Timeout for reading messages (in seconds).")

    def connect(self, headers: dict[str, Any] | None = None):
        """
        Establishes a streamable HTTP connection.

        Args:
            headers: Optional per-call headers merged over ``self.headers``. The connection's
                stored headers are not mutated, so concurrent runs can pass different values.

        Returns:
            Async context manager for the streamable HTTP client.
        """
        from mcp.client.streamable_http import streamablehttp_client

        return streamablehttp_client(
            url=self.url,
            headers=merge_mcp_http_headers(self.headers, headers),
            timeout=timedelta(seconds=self.timeout),
            sse_read_timeout=timedelta(seconds=self.sse_read_timeout),
        )


class MCPEncodingErrorHandler(str, Enum):
    STRICT = "strict"
    IGNORE = "ignore"
    REPLACE = "replace"


class MCPStdio(BaseConnection):
    command: str = Field(..., description="The executable to run to start the server.")
    args: list[str] = Field(default_factory=list, description="Command-line arguments to pass to the executable.")
    env: dict[str, str] | None = Field(None, description="Environment variables for the process.")
    cwd: str | Path | None = Field(None, description="Working directory for the process.")
    encoding: str = Field(default="utf-8", description="Text encoding for communication.")
    encoding_error_handler: MCPEncodingErrorHandler = Field(
        default=MCPEncodingErrorHandler.STRICT, description="Strategy for handling encoding errors."
    )

    def connect(self, headers: dict[str, Any] | None = None):
        """
        Establishes a STDIO connection using a subprocess.

        Args:
            headers: Ignored. Present so MCP tools can pass per-call HTTP headers uniformly;
                stdio has no HTTP layer.

        Returns:
            Async context manager for the STDIO client.
        """
        from mcp import StdioServerParameters
        from mcp.client.stdio import stdio_client

        return stdio_client(
            StdioServerParameters(
                command=self.command,
                args=self.args,
                env=self.env,
                cwd=self.cwd,
                encoding=self.encoding,
                encoding_error_handler=self.encoding_error_handler.value,
            )
        )


class DatabricksSQL(BaseConnection):
    server_hostname: str = Field(default_factory=partial(get_env_var, "DATABRICKS_SERVER_HOSTNAME"))
    http_path: str = Field(default_factory=partial(get_env_var, "DATABRICKS_HTTP_PATH"))
    access_token: str = Field(default_factory=partial(get_env_var, "DATABRICKS_TOKEN"))

    def connect(self):
        from databricks import sql

        try:
            conn = sql.connect(
                server_hostname=self.server_hostname,
                http_path=self.http_path,
                access_token=self.access_token,
            )
            logger.debug(
                f"Connected to DataBricks using server hostname={self.server_hostname}, "
                f"http path={str(self.http_path)}"
            )
            return conn
        except Exception as e:
            raise ConnectionError(f"Failed to connect to Databricks: {str(e)}")


class OpenRouter(BaseApiKeyConnection):
    api_key: str = Field(default_factory=partial(get_env_var, "OPENROUTER_API_KEY"))
    url: str = Field(default_factory=partial(get_env_var, "OPENROUTER_API_BASE", "https://openrouter.ai/api/v1"))

    def connect(self):
        pass

    @property
    def conn_params(self) -> dict:
        """
        Returns the parameters required for connection.
        """
        return {
            "api_base": self.url,
            "api_key": self.api_key,
        }


class TypeSafe(HttpApiKey):
    """A connection to the TypeSafe System One API, the judge behind a Judgement node.

    The API key can be provided explicitly or sourced from the ``TYPESAFE_API_KEY`` environment
    variable. The URL is the API root; the node appends the endpoint path.
    """

    url: str = Field(default_factory=partial(get_env_var, "TYPESAFE_URL", "https://api.typesafe.ai"))
    api_key: str = Field(default_factory=partial(get_env_var, "TYPESAFE_API_KEY"))


class Lakera(BaseApiKeyConnection):
    url: str = Field(
        default="https://api.lakera.ai/v2/",
        description="Lakera Guard API root: the hosted API or a self-hosted deployment.",
    )
    api_key: str = Field(default_factory=partial(get_env_var, "LAKERA_API_KEY"))
    project_id: str | None = Field(
        default=None,
        description="Lakera project whose policy screens the requests. Left empty, Lakera applies its default policy.",
    )

    def connect(self):
        """Connects to the Lakera API.

        Returns:
            requests: A requests module for making HTTP requests to the API.
        """
        import requests

        return requests

    @property
    def conn_params(self) -> dict:
        """Returns the parameters required for connection.

        Returns:
            dict: A dictionary containing the headers for authorization.
        """
        return {"Authorization": f"Bearer {self.api_key}"}

    @property
    def guard_url(self) -> str:
        return f"{self.url.rstrip('/')}/guard"


class MistralOCR(Mistral):
    """Connection to the Mistral OCR API."""

    base_url: Literal["https://api.mistral.ai/"] = "https://api.mistral.ai/"

    def connect(self):
        """Connects to the Mistral OCR API.

        Returns:
            requests: A requests module for making HTTP requests to the API.
        """
        import requests

        return requests


class PipedreamEnvironment(enum.Enum):
    DEVELOPMENT = "development"
    PRODUCTION = "production"


class PipedreamOAuth2(BaseConnection):
    access_token: str = Field(default_factory=partial(get_env_var, "PIPEDREAM_ACCESS_TOKEN"))
    project_id: str = Field(default_factory=partial(get_env_var, "PIPEDREAM_PROJECT_ID"))
    url: Literal["https://api.pipedream.com/v1"] = "https://api.pipedream.com/v1"
    environment: PipedreamEnvironment = PipedreamEnvironment.DEVELOPMENT
    expires_at: datetime | None = None

    def connect(self):
        import requests

        return requests

    async def connect_async(self):
        """Build an httpx.AsyncClient mirroring requests defaults."""
        import httpx

        return httpx.AsyncClient(  # nosec B113 - timeout=None is intentional; matches requests defaults
            follow_redirects=True,
            trust_env=True,
            timeout=httpx.Timeout(None),
        )

    @property
    def conn_params(self) -> dict:
        return {
            "Authorization": f"Bearer {self.access_token}",
            "Content-Type": "application/json",
            "X-PD-Environment": self.environment.value,
        }


class Composio(BaseConnection):
    """Composio connection configuration.

    Composio authenticates with a single project-scoped API key; the project is implied by the
    key itself, so no project identifier is sent alongside it.
    """

    api_key: str = Field(default_factory=partial(get_env_var, "COMPOSIO_API_KEY"))
    url: str = "https://backend.composio.dev/api/v3"

    def connect(self):
        import requests

        return requests

    async def connect_async(self):
        """Build an httpx.AsyncClient mirroring requests defaults."""
        import httpx

        return httpx.AsyncClient(  # nosec B113 - timeout=None is intentional; matches requests defaults
            follow_redirects=True,
            trust_env=True,
            timeout=httpx.Timeout(None),
        )

    @property
    def conn_params(self) -> dict:
        return {
            "x-api-key": self.api_key,
            "Content-Type": "application/json",
        }


class StagehandEnvironment(str, enum.Enum):
    BROWSERBASE = "BROWSERBASE"
    LOCAL = "LOCAL"


class Browserbase(BaseConnection):
    """
    Browserbase connection configuration.
    The actual client is created and managed by the Stagehand node on a dedicated event loop.
    """

    browserbase_api_key: str = Field(default_factory=partial(get_env_var, "BROWSERBASE_API_KEY"))
    browserbase_project_id: str = Field(default_factory=partial(get_env_var, "BROWSERBASE_PROJECT_ID"))
    model_api_key: str | None = Field(
        default_factory=lambda: os.environ.get("MODEL_API_KEY") or None,
        description=(
            "API key for the LLM model provider. Optional: when unset, model calls route through "
            "the Browserbase Model Gateway using the Browserbase API key."
        ),
    )
    extra_config: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Additional Stagehand session start options (e.g. self_heal, system_prompt, "
            "dom_settle_timeout_ms, verbose, browserbase_session_create_params)."
        ),
    )

    def connect(self):
        pass


class Stagehand(Browserbase):
    """
    Backward-compatible Browserbase connection for the Stagehand node.
    """

    pass


class SteelBrowserEnvironment(str, enum.Enum):
    CLOUD = "CLOUD"
    SELF_HOSTED = "SELF_HOSTED"


class SteelBrowser(BaseConnection):
    """
    Steel.dev connection configuration for Stagehand.

    Steel sessions are driven by Stagehand's bundled local server, which inherits the process
    environment. With ``anthropic/*`` models, leave ``ANTHROPIC_BASE_URL`` unset (the server then
    defaults to ``https://api.anthropic.com/v1``); if the deployment does set it, the value must
    include the ``/v1`` suffix or model calls fail with 404.
    """

    environment: SteelBrowserEnvironment = Field(
        default=SteelBrowserEnvironment.CLOUD,
        description="""Steel Browser environment type.
        CLOUD for Steel.dev cloud service, SELF_HOSTED for local Steel.dev instance.""",
    )
    api_key: str | None = Field(
        default_factory=lambda: get_env_var("STEEL_API_KEY") or None,
        description="Steel.dev cloud API key. Required when environment=CLOUD.",
    )
    base_url: str | None = Field(
        default=None,
        description="Steel.dev API base URL for self-hosted instances. Required when environment=SELF_HOSTED.",
    )
    model_api_key: str = Field(..., description="API key for the LLM model.")
    session_config: dict[str, Any] = Field(
        default_factory=lambda: {"block_ads": True, "timeout": 3600000},
        description=(
            "Configuration options for Steel session creation. The timeout (ms) overrides Steel's "
            "short default session lifetime so the session outlasts a full agent run."
        ),
    )
    extra_config: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Additional Stagehand session start options (e.g. self_heal, system_prompt, "
            "dom_settle_timeout_ms, verbose)."
        ),
    )

    @model_validator(mode="after")
    def validate_based_on_environment(self):
        """Validate parameters based on the selected environment."""
        if self.environment == SteelBrowserEnvironment.CLOUD:
            if not self.api_key:
                raise ValueError("api_key is required when environment='CLOUD'")
            if self.base_url:
                raise ValueError("base_url should not be provided when environment='CLOUD'")
        elif self.environment == SteelBrowserEnvironment.SELF_HOSTED:
            if not self.base_url:
                self.base_url = "http://localhost:3000"
            if self.api_key:
                raise ValueError("api_key should not be provided when environment='SELF_HOSTED'")
        return self

    def connect(self):
        pass


class BrowserUse(BaseConnection):
    """
    Browser Use Cloud connection configuration for Stagehand.

    The browser is created through the Browser Use Cloud API (``POST /browsers``) and driven over
    CDP by Stagehand's bundled local server, which inherits the process environment. With
    ``anthropic/*`` models, leave ``ANTHROPIC_BASE_URL`` unset or include the ``/v1`` suffix.
    """

    api_key: str = Field(default_factory=partial(get_env_var, "BROWSER_USE_API_KEY"))
    url: str = Field(default="https://api.browser-use.com/api/v4", description="Browser Use Cloud API base URL.")
    model_api_key: str = Field(..., description="API key for the LLM model.")
    session_config: dict[str, Any] = Field(
        default_factory=lambda: {"timeout": 60},
        description=(
            "Request body for browser creation (e.g. proxyCountryCode, profileId, enableRecording). "
            "timeout is in minutes (max 240) so the browser outlasts a full agent run."
        ),
    )
    extra_config: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Additional Stagehand session start options (e.g. self_heal, system_prompt, "
            "dom_settle_timeout_ms, verbose)."
        ),
    )

    @model_validator(mode="after")
    def validate_api_key(self):
        """Fail at construction rather than with an opaque header error on the first tool call."""
        if not self.api_key:
            raise ValueError("api_key is required: pass it or set BROWSER_USE_API_KEY")
        return self

    @property
    def conn_params(self) -> dict:
        return {"X-Browser-Use-API-Key": self.api_key, "Content-Type": "application/json"}

    def connect(self):
        pass


class ExistingChromium(BaseConnection):
    """Connect Stagehand to a Chromium instance managed by a trusted worker's operator.

    Set `DYNAMIQ_STAGEHAND_CDP_URL` to the private browser-level WebSocket endpoint and
    `DYNAMIQ_STAGEHAND_MODEL_API_KEY` to the key for the selected model on that worker.
    Use a browser with a single working tab dedicated to the workflow. The operator retains
    control of the browser lifecycle. Dynamiq ends its Stagehand session and disconnects
    when the tool closes.

    ```yaml
    type: dynamiq.connections.ExistingChromium
    cdp_url_env: DYNAMIQ_STAGEHAND_CDP_URL
    ```

    Local Chromium can provide a loopback WebSocket endpoint. For a hosted browser, use
    its secure browser-level endpoint, such as the CDP URL from the
    [Cloudbrowser virtual browser setup guide](https://cloudbrowser.tv/virtual-browser#virtual-browser-automation).
    Keep the endpoint in the worker's secret configuration. The same endpoint is available to
    workflows using this connection on that worker. Use a dedicated worker for trusted
    workflows and run them one at a time so they do not navigate the same browser concurrently.
    """

    cdp_url_env: Literal["DYNAMIQ_STAGEHAND_CDP_URL"] = Field(
        description="Name of the worker environment variable containing the browser-level WebSocket URL."
    )

    @property
    def model_api_key(self) -> str | None:
        return os.environ.get("DYNAMIQ_STAGEHAND_MODEL_API_KEY")

    def get_cdp_url(self) -> str:
        """Return the configured WebSocket endpoint without echoing invalid input."""
        value = os.environ.get(self.cdp_url_env, "")
        try:
            endpoint = urlsplit(value)
            secure = endpoint.scheme == "wss"
            loopback = endpoint.scheme == "ws" and endpoint.hostname in {"127.0.0.1", "::1", "localhost"}
            if (
                (secure or loopback)
                and endpoint.hostname
                and endpoint.username is None
                and endpoint.password is None
                and (endpoint.port is None or endpoint.port > 0)
                and "#" not in value
                and not any(character.isspace() for character in value)
            ):
                return value
        except ValueError:
            pass
        raise ValueError(f"{self.cdp_url_env} requires a browser-level WSS URL or a loopback WS URL.")

    def connect(self):
        pass


class CuaOperatingSystemType(enum.Enum):
    """Operating system types supported by CUA."""

    LINUX = "linux"
    WINDOWS = "windows"
    MACOS = "macos"


class CuaProviderType(enum.Enum):
    """Provider types supported by CUA."""

    CLOUD = "cloud"
    DOCKER = "docker"


class CuaDockerImage(enum.Enum):
    XFCE = "trycua/cua-xfce:latest"
    UBUNTU = "trycua/cua-ubuntu:latest"


class CuaDesktop(BaseConnection):
    """
    Represents a connection to Cua desktop environment.
    Supports both cloud-based and local Docker-based computer instances
    to interact with a desktop environment.
    """

    api_key: str = Field(
        default_factory=partial(get_env_var, "CUA_API_KEY"),
        description="API key for cloud provider (required for `provider_type='cloud'`)",
    )
    os_type: CuaOperatingSystemType = Field(
        default=CuaOperatingSystemType.LINUX, description="Operating system type for the computer"
    )
    provider_type: CuaProviderType = Field(
        default=CuaProviderType.CLOUD, description="Provider type: `cloud` or `docker`"
    )
    computer_name: str | None = Field(default=None, description="Name of the sandbox to use")
    image: CuaDockerImage | None = Field(
        default=None,
        description="Docker image name (required for `provider_type='docker'`). ",
    )

    def model_post_init(self, __context):
        """Validate configuration after initialization."""
        super().model_post_init(__context)

        if self.provider_type == CuaProviderType.CLOUD and not self.api_key:
            raise ValueError("api_key is required when provider_type is `cloud`")

        if self.provider_type == CuaProviderType.DOCKER and self.image is None:
            raise ValueError("image is required when provider_type is `docker`.")

    def connect(self):
        """
        Connects to the CUA desktop environment.
        Returns:
            Computer: The CUA Computer client instance configured for the specified provider.
        """
        from computer import Computer

        connection_params = {
            "os_type": self.os_type.value,
            "provider_type": self.provider_type.value,
        }

        if self.computer_name:
            connection_params["name"] = self.computer_name

        # Computer reads the CUA_API_KEY environment variable when it is given no key, so the key this
        # connection carries would otherwise go unused.
        if self.provider_type == CuaProviderType.CLOUD:
            connection_params["api_key"] = self.api_key

        if self.provider_type == CuaProviderType.DOCKER and self.image is not None:
            connection_params["image"] = self.image.value

        computer = Computer(**connection_params)

        return computer
