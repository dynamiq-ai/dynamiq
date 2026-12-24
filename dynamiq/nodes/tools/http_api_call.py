import enum
import io
import json
from typing import Any, ClassVar, Literal

import requests
from pydantic import BaseModel, ConfigDict, Field, field_validator

from dynamiq.connections import Http as HttpConnection
from dynamiq.connections import HTTPMethod
from dynamiq.nodes import NodeGroup
from dynamiq.nodes.agents.exceptions import ActionParsingException, ToolExecutionException
from dynamiq.nodes.agents.utils import FileMappedInput
from dynamiq.nodes.node import ConnectionNode, ensure_config
from dynamiq.nodes.tools.utils import refuse_missing_files, sanitize_filename
from dynamiq.runnables import RunnableConfig
from dynamiq.storages.file.base import FileInfo
from dynamiq.types.cancellation import check_cancellation
from dynamiq.types.egress import EgressPolicy, get_default_egress_policy
from dynamiq.utils import egress
from dynamiq.utils.logger import logger

DESCRIPTION_HTTP = """Makes HTTP API requests with support for all methods and configurable parameters.

Key Capabilities:
- All HTTP methods: GET, POST, PUT, DELETE, PATCH
- Custom headers, authentication, and request/response handling
- JSON, form data, and file upload support
- Automatic response parsing and error handling

Usage Strategy:
- Use GET for data retrieval, POST for creation
- Include authentication headers for secured APIs
- Handle different content types with appropriate parameters
- Configure timeouts and retries for reliability

Parameter Guide:
- url: Target API endpoint (required)
- method: HTTP method (GET, POST, PUT, DELETE)
- headers: Custom headers including authentication
- body/files: Request payload for POST/PUT operations

Examples:
- {"url": "https://api.example.com/data", "method": "GET", "headers": {"Authorization": "Bearer token"}}
- {"url": "https://api.com/users", "method": "POST", "body": {"name": "John"}}
- {"url": "https://api.com/upload", "method": "PUT", "files": {"file1.txt": "content1", "file2.pdf": "content2"}}"""

# The answers a later attempt can get past, besides a server error: a resource not there yet, a timeout, a conflict with
# a request still in flight, a request sent too early and a rate limit. Any other answer comes back the same however
# often the request is sent, so a declined card or a rejected payment is sent once, even when it says when to try
# again, and so is a payment the server took under a success code the node does not expect.
RETRYABLE_STATUS_CODES = frozenset({404, 408, 409, 425, 429})

# How much of a response body an error message quotes when an egress policy applies, which keeps a large error page out
# of the run's output and traces.
EGRESS_ERROR_BODY_CHARS = 2000


class ResponseType(str, enum.Enum):
    TEXT = "text"
    RAW = "raw"
    JSON = "json"


class RequestPayloadType(str, enum.Enum):
    RAW = "raw"
    JSON = "json"


def handle_file_upload(input_data: dict[str, str | bytes] | FileMappedInput | None) -> dict[str, io.BytesIO]:
    """
    Handles file uploading and converts all inputs to BytesIO objects.

    Args:
        input_data: Dictionary mapping parameter names to file objects to upload or FileMappedInput object.
            None uploads no file.

    Returns:
        dict[str, io.BytesIO]: Dictionary mapping parameter names to BytesIO objects.

    Raises:
        ToolExecutionException: If a name is left that no stored file has.
        ValueError: If invalid file data type is provided.
    """
    files_data = {}
    if isinstance(input_data, FileMappedInput):
        files = input_data.input
        files_map = {getattr(f, "name", f"file_{id(f)}"): f for f in input_data.files}
    elif input_data is None or isinstance(input_data, dict):
        files = input_data or {}
        # The agent puts each stored file the model names in place of its name, so a name left has no stored file.
        refuse_missing_files(list(files.values()))
        files_map = {}
    else:
        raise ValueError('Map each form field to the file it uploads, e.g. {"file": "report.csv"}.')

    for param_name, file in files.items():
        if isinstance(file, bytes):
            bytes_io = io.BytesIO(file)
            bytes_io.name = param_name
            files_data[param_name] = bytes_io
        elif isinstance(file, io.BytesIO):
            files_data[param_name] = file
        elif isinstance(file, FileInfo):
            bytes_io = io.BytesIO(file.content)
            bytes_io.name = file.name
            files_data[param_name] = bytes_io
        elif isinstance(file, str):
            if files_map:
                if file in files_map:
                    bytes_io = io.BytesIO(files_map[file].getvalue())
                    bytes_io.name = files_map[file].name
                    files_data[param_name] = bytes_io
                else:
                    raise ValueError(f"File {file} not found in files.")
            else:
                raise ValueError(
                    f"Error: Invalid file data type: {type(file)}. "
                    "If you want to use file path from files, provide FileMappedInput object."
                )
        else:
            raise ValueError(f"Error: Invalid file data type: {type(file)}. Expected bytes, BytesIO, or FileInfo.")

    return files_data


def _query_value(value: Any) -> Any:
    """``value`` with each boolean in it, alone or in a list, written ``true`` or ``false``, as httpx writes it."""
    if isinstance(value, (list, tuple)):
        return [_query_value(item) for item in value]
    return str(value).lower() if isinstance(value, bool) else value


class HttpApiCallInputSchema(BaseModel):
    data: dict = Field(default={}, description="Parameter to provide payload.")
    url: str = Field(default="", description="Parameter to provide endpoint url.")
    payload_type: RequestPayloadType = Field(default=None, description="Parameter to specify the type of payload data.")
    headers: dict = Field(default={}, description="Parameter to provide headers to the request.")
    params: dict = Field(default={}, description="Parameter to provide GET parameters in URL.")
    method: HTTPMethod | None = Field(default=None, description="Parameter to specify HTTP method.")
    files: dict[str, io.BytesIO] = Field(
        default={},
        description="Parameter to provide files to the request. Maps parameter names to file paths for file uploads. "
        "Provide strings for file IDs from files.",
        json_schema_extra={"map_from_storage": True, "named_files_only": True},
    )

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @field_validator("data", "headers", "params", mode="before")
    @classmethod
    def validate_dict_fields(cls, value: Any, field: str) -> Any:
        if isinstance(value, str):
            try:
                return json.loads(value or "{}")
            except json.JSONDecodeError as e:
                raise ActionParsingException(f"Invalid JSON string provided for '{field}'. Error: {e}")
        elif isinstance(value, dict):
            return value
        else:
            raise ActionParsingException(f"Expected a dictionary or a JSON string for '{field}'.")

    @field_validator("files", mode="before")
    @classmethod
    def files_validator(cls, input_data: dict[str, str | bytes] | FileMappedInput | None):
        """Validate and process files."""
        return handle_file_upload(input_data)


class HttpApiCall(ConnectionNode):
    """
    A component for sending API requests using requests library.

    Attributes:
        group (Literal[NodeGroup.TOOLS]): The group the node belongs to.
        connection (HttpConnection | None): The connection based on sending http requests.A new connection
            is created if none is provided.
        success_codes(list[int]): The list of codes when request is successful.
        timeout (float): The timeout in seconds.
        data(dict[str,Any]): The data to send as body of request.
        headers(dict[str,Any]): The headers of request.
        payload_type (dict[str, Any]): Parameter to specify the type of payload data.
        params(dict[str,Any]): The additional query params of request.
        url(str): The endpoint url for sending request
        method(str): The HTTP method for sending request.
        response_type(ResponseType|str|None): The type of response content. None, the default, reads an answer the
            server marks as JSON as JSON where it parses, and any other as raw bytes.
    """

    name: str = "api-call"
    description: str = DESCRIPTION_HTTP
    group: Literal[NodeGroup.TOOLS] = NodeGroup.TOOLS
    connection: HttpConnection
    success_codes: list[int] = [200]
    timeout: float = 30
    payload_type: RequestPayloadType = RequestPayloadType.RAW
    data: dict[str, Any] = Field(default_factory=dict)
    headers: dict[str, Any] = Field(default_factory=dict)
    params: dict[str, Any] = Field(default_factory=dict)
    url: str = ""
    method: HTTPMethod | None = None
    response_type: ResponseType | str | None = None
    is_files_allowed: bool = True
    input_schema: ClassVar[type[HttpApiCallInputSchema]] = HttpApiCallInputSchema

    @property
    def to_dict_exclude_tracing_params(self) -> dict[str, bool]:
        return super().to_dict_exclude_tracing_params | {"headers": True}

    @property
    def to_dict_exclude_params(self):
        """Leave out a ``response_type`` of None, with which dynamiq 0.73.0 and earlier fail every request.

        A workflow dumped here can run on an older runtime, one not yet upgraded or rolled back to, and each version
        reads a missing ``response_type`` as its own default.
        """
        if self.response_type is None:
            return super().to_dict_exclude_params | {"response_type": True}
        return super().to_dict_exclude_params

    def _build_request_kwargs(
        self, input_data: HttpApiCallInputSchema, policy: EgressPolicy | None = None
    ) -> dict[str, Any]:
        """Build the kwargs dict passed to the underlying request call.

        ``files`` is only included when at least one upload is present. When files are
        present, ``json`` is dropped: the sync ``requests`` library silently overwrites
        a json body with the multipart payload, and httpx (any version) treats both
        together as ambiguous. Demoting JSON-mode data to multipart form fields would
        change wire shape, so we mirror the sync drop and let multipart-only callers
        send ``data`` (RAW) explicitly when they need form fields alongside files.
        """
        data = self.connection.data | self.data | input_data.data
        payload_type = input_data.payload_type or self.payload_type
        files = {
            param: (sanitize_filename(getattr(file_io, "name", None), default=param), file_io.getvalue())
            for param, file_io in input_data.files.items()
        }
        url = input_data.url or self.url or self.connection.url
        if not url:
            raise ValueError("No url provided.")
        method = input_data.method or self.method or self.connection.method
        params = {
            key: _query_value(value)
            for key, value in (self.connection.params | self.params | input_data.params).items()
            if value is not None
        }
        # httpx replaces the query string of the URL with the params, where requests adds them to it, so the URL is
        # built once, the way requests builds it, and both clients send the same one.
        prepared = requests.PreparedRequest()
        try:
            prepared.prepare_url(url, params)
        except requests.exceptions.RequestException as e:
            if policy is not None:
                raise self._refused(egress.invalid_url_error()) from e
            logger.error(f"Tool {self.name} - {self.id}: failed to get results. Error: {str(e)}")
            error = ToolExecutionException(
                f"Request failed with error: {str(e)}. Please analyze the error and take appropriate action.",
                recoverable=True,
            )
            error.retryable = False
            raise error from e
        kwargs: dict[str, Any] = {
            "method": method,
            "url": prepared.url,
            "headers": self.connection.headers | self.headers | input_data.headers,
            "timeout": self.timeout,
        }
        if files:
            kwargs["files"] = files
        # Only emit ``data`` when there's something to send. ``requests`` treats
        # ``data={}`` as no body, while older/future httpx versions could encode it as
        # an empty form payload with a ``Content-Type`` header — omitting the kwarg
        # keeps both paths byte-identical for the default GET case.
        if payload_type == RequestPayloadType.RAW:
            if data:
                kwargs["data"] = data
        elif not files:
            kwargs["json"] = data
        return kwargs

    def _parse_response(self, response: Any, policy: EgressPolicy | None = None) -> dict[str, Any]:
        """Validate status and shape the response per response_type."""
        if response.status_code not in self.success_codes:
            logger.error(f"Tool {self.name} - {self.id}: failed to get results.")
            error = ToolExecutionException(
                f"Request failed with unexpected status code: {response.status_code} and response: "
                f"{self._error_body(response, policy)}. "
                f"Please analyze the error and take appropriate action.",
                recoverable=True,
            )
            error.retryable = response.status_code >= 500 or response.status_code in RETRYABLE_STATUS_CODES
            raise error

        response_type = self.response_type
        if response_type is None:
            media_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
            if media_type == "application/json":
                # The label is only a guess: middleware that marks every answer as JSON marks an empty body or an error
                # page too, so a body that does not parse comes back as bytes. Both clients decode the text with the
                # charset the server declares, and json refuses the byte order mark some servers put first.
                try:
                    content = json.loads(response.text.removeprefix("\ufeff"))
                except ValueError:
                    content = response.content
            else:
                content = response.content
        elif response_type == ResponseType.TEXT:
            content = response.text
        elif response_type == ResponseType.RAW:
            content = response.content
        elif response_type == ResponseType.JSON:
            try:
                content = response.json()
            except ValueError as e:
                logger.error(f"Tool {self.name} - {self.id}: failed to read the response as JSON. Error: {str(e)}")
                error = ToolExecutionException(
                    f"Request succeeded with status code {response.status_code}, but the response is not valid JSON: "
                    f"{str(e)}. Response: {self._error_body(response, policy)}. Please analyze the error and take "
                    "appropriate action.",
                    recoverable=True,
                )
                # The server took the request, so sending it again could repeat what it did, such as a payment.
                error.retryable = False
                raise error from e
        else:
            allowed_types = [item.value for item in ResponseType]
            raise ValueError(
                f"Response type must be one of the following: {', '.join(allowed_types)}"
            )
        return {"content": content, "status_code": response.status_code}

    @staticmethod
    def _error_body(response: Any, policy: EgressPolicy | None) -> str:
        if policy is None:
            return response.text
        return response.text[:EGRESS_ERROR_BODY_CHARS]

    def _refused(self, error: egress.EgressError) -> ToolExecutionException:
        logger.error(f"Tool {self.name} - {self.id}: request stopped by the egress policy. Error: {error}")
        refused = ToolExecutionException(
            f"Request refused: {error} Please analyze the error and take appropriate action.", recoverable=True
        )
        refused.retryable = isinstance(error, egress.EgressBusyError)
        return refused

    def execute(self, input_data: HttpApiCallInputSchema, config: RunnableConfig = None, **kwargs):
        """Execute the API call.

        This method takes input data and returns content of API call response.

        Args:
            input_data (dict[str, Any]): The input data containing(optionally) data, headers, payload_type,
                params for request.
            config (RunnableConfig, optional): Configuration for the execution. Defaults to None.
            **kwargs: Additional keyword arguments.

        Returns:
             dict: A dictionary with the following keys:
                - "content" (bytes|string|dict[str,Any]): Value containing the result of request.
                - "status_code" (int): The status code of the request.
        """
        config = ensure_config(config)
        check_cancellation(config)
        self.run_on_node_execute_run(config.callbacks, **kwargs)

        policy = config.egress or get_default_egress_policy()
        request_kwargs = self._build_request_kwargs(input_data, policy)

        try:
            if policy is None:
                response = self.client.request(**request_kwargs)
            else:
                response = egress.send(policy, **request_kwargs)
        except egress.EgressError as e:
            raise self._refused(e) from e
        except Exception as e:
            logger.error(f"Tool {self.name} - {self.id}: failed to get results. Error: {str(e)}")
            raise ToolExecutionException(
                f"Request failed with error: {str(e)}. Please analyze the error and take appropriate action.",
                recoverable=True,
            )

        return self._parse_response(response, policy)

    async def execute_async(self, input_data: HttpApiCallInputSchema, config: RunnableConfig = None, **kwargs):
        """Native async execution path mirroring ``execute``."""
        config = ensure_config(config)
        self.run_on_node_execute_run(config.callbacks, **kwargs)

        policy = config.egress or get_default_egress_policy()
        request_kwargs = self._build_request_kwargs(input_data, policy)
        client = await self.get_async_client() if policy is None else None

        try:
            if client is not None:
                response = await client.request(**request_kwargs)
            else:
                response = await egress.send_async(policy, **request_kwargs)
        except egress.EgressError as e:
            raise self._refused(e) from e
        except Exception as e:
            logger.error(f"Tool {self.name} - {self.id}: failed to get results. Error: {str(e)}")
            raise ToolExecutionException(
                f"Request failed with error: {str(e)}. Please analyze the error and take appropriate action.",
                recoverable=True,
            )

        return self._parse_response(response, policy)
