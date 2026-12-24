import enum
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from dynamiq.connections import ScaleSerp
from dynamiq.nodes import NodeGroup
from dynamiq.nodes.agents.exceptions import ToolExecutionException
from dynamiq.nodes.node import ConnectionNode, ensure_config
from dynamiq.nodes.tools.utils import join_base_url
from dynamiq.nodes.types import ActionType
from dynamiq.runnables import RunnableConfig
from dynamiq.types.cancellation import check_cancellation
from dynamiq.utils.logger import logger

DESCRIPTION_SERP = """Performs web search with support for web, news, images, and video results.

Key Capabilities:
- Multi-format search: web, news, images, videos
- Language preferences and safe search filtering
- Customizable result counts (1-100) and time-based filtering

Usage Strategy:
- Web: General research, documentation, comprehensive results
- News: Current events and recent developments
- Images/Videos: Visual content for presentations, analysis
- Use limit parameter for analysis depth

Examples:
- {"query": "coffee shops", "search_type": "web"}
- {"query": "tech news", "search_type": "news", "limit": 5}"""


class SearchType(str, enum.Enum):
    WEB = "web"
    NEWS = "news"
    IMAGES = "images"
    VIDEOS = "videos"

    @property
    def result_key(self) -> str:
        """Returns the corresponding result key for the search type"""
        return {
            SearchType.WEB: "organic_results",
            SearchType.NEWS: "news_results",
            SearchType.IMAGES: "image_results",
            SearchType.VIDEOS: "video_results",
        }[self]


class ScaleSerpInputSchema(BaseModel):
    query: str | None = Field(default=None, description="Parameter to provide a search query.")
    url: str | None = Field(default=None, description="Parameter to provide a search url.")
    limit: int | None = Field(default=None, description="Parameter to specify the number of results to return.")
    search_type: SearchType | None = Field(
        default=None,
        description="Type of search to perform (web, news, images, videos). Defaults to the node's search type.",
    )
    output: str | None = Field(
        default=None,
        description="Output format for the results (json, html, csv). Defaults to json if not specified.",
        json_schema_extra={"is_accessible_to_agent": False},
    )
    include_html: bool | None = Field(
        default=None,
        description="Whether to include HTML content in the results. Defaults to False.",
        json_schema_extra={"is_accessible_to_agent": False},
    )

    @model_validator(mode="after")
    def validate_query_url(self):
        """Validate that either query or url is specified if both are provided"""
        if self.url and self.query:
            raise ValueError("Cannot specify both 'query' and 'url' at the same time.")
        return self


class ScaleSerpTool(ConnectionNode):
    """
    A tool for performing web searches using the Scale SERP API.

    This tool accepts a query or URL and returns search results based on the specified
    search type (organic, news, images, videos). The results include titles, links, and snippets.

    Attributes:
        group (Literal[NodeGroup.TOOLS]): The group to which this tool belongs.
        name (str): The name of the tool.
        description (str): A brief description of the tool.
        connection (ScaleSerp): The connection instance for the Scale SERP API.
        query (str): The default search query to use.
        url (str): The default URL to search.
        limit (int): The default number of search results to return.
        search_type (SearchType): The type of search to perform.
        output (str | None): The output format for the results (json, html, csv).
        include_html (bool): Whether to include HTML content in the results.

    """

    group: Literal[NodeGroup.TOOLS] = NodeGroup.TOOLS
    action_type: ActionType = ActionType.WEB_SEARCH
    name: str = "scale-serp-search"
    description: str = DESCRIPTION_SERP
    is_parallel_execution_allowed: bool = True
    connection: ScaleSerp

    query: str = Field(default="", description="The default search query to use")
    url: str = Field(default="", description="The default URL to search")
    limit: int = Field(default=10, ge=1, le=1000, description="The default number of search results to return")
    search_type: SearchType = Field(default=SearchType.WEB, description="The type of search to perform")
    output: str | None = Field(
        default=None, description="Output format for the results (json, html, csv). Defaults to json if not specified."
    )
    include_html: bool = Field(
        default=False, description="Whether to include HTML content in the results. Defaults to False."
    )
    model_config = ConfigDict(arbitrary_types_allowed=True)
    input_schema: ClassVar[type[ScaleSerpInputSchema]] = ScaleSerpInputSchema

    def _format_search_results(self, results: dict[str, Any], search_type: "SearchType | None" = None) -> str:
        """Formats the search results into a human-readable string.

        ``search_type`` defaults to ``self.search_type`` to preserve historical callers,
        but ``_handle_search_response`` always passes the input-resolved type so the
        formatted markdown and the structured content list draw from the same key.
        """
        active_type = search_type or self.search_type
        content_results = results.get(active_type.result_key, [])

        formatted_results = []
        for result in content_results:
            formatted_results.extend(
                [
                    f"Title: {result.get('title')}",
                    f"Link: {result.get('link')}",
                    f"Snippet: {result.get('snippet', 'N/A')}",
                    "",
                ]
            )

        return "\n".join(formatted_results).strip()

    def _build_request_kwargs(
        self, input_data: ScaleSerpInputSchema
    ) -> tuple[dict[str, Any], Any, str | None, str | None]:
        """Return (request_kwargs, search_type, query, url)."""
        query = input_data.query or self.query
        url = input_data.url or self.url
        limit = input_data.limit or self.limit
        search_type = input_data.search_type or self.search_type
        output_format = input_data.output or self.output
        include_html = input_data.include_html if input_data.include_html is not None else self.include_html

        if not query and not url:
            raise ToolExecutionException(
                "Either 'query' or 'url' must be provided in input data or node parameters.", recoverable=True
            )

        request_kwargs = {
            "method": self.connection.method,
            "url": join_base_url(self.connection.url, "search"),
            "params": self.get_params(
                query=query,
                url=url,
                num=limit,
                search_type=search_type,
                output=output_format,
                include_html=include_html,
            ),
        }
        return request_kwargs, search_type, query, url

    def _wrap_request_exception(self, exc: Exception) -> ToolExecutionException:
        # A request error quotes the URL, whose query carries the API key.
        error = str(exc).replace(self.connection.api_key, "***") if self.connection.api_key else str(exc)
        logger.error(f"Tool {self.name} - {self.id}: unexpected error occurred. Error: {error}")
        return ToolExecutionException(
            f"Tool '{self.name}' encountered an unexpected error. "
            f"Error: {error}. Please analyze the error and take appropriate action.",
            recoverable=True,
        )

    def _handle_response(
        self, response: Any, request_kwargs: dict, search_type: Any, query: str | None, url: str | None
    ) -> dict[str, Any]:
        if response.status_code >= 400:
            try:
                body = response.json()
                request_info = body.get("request_info") if isinstance(body, dict) else None
                if isinstance(request_info, dict) and request_info.get("message"):
                    error_message = request_info["message"]
                else:
                    error_message = body
            except ValueError:
                error_message = response.text
            error = f"HTTP {response.status_code}: {error_message}"
            if self.connection.api_key:
                error = error.replace(self.connection.api_key, "***")
            logger.error(f"Tool {self.name} - {self.id}: failed to get results. Error: {error}")
            raise ToolExecutionException(
                f"Tool '{self.name}' failed to retrieve search results. "
                f"Error: {error}. Please analyze the error and take appropriate action.",
                recoverable=True,
            )
        if request_kwargs["params"].get("output") in ("html", "csv"):
            # These outputs are the page or a table rather than JSON, so there are no results to pick out.
            if self.is_optimized_for_agents:
                return {"content": response.text}
            return {
                "content": {"result": response.text, "sources_with_url": [], "urls": [], "raw_response": response.text}
            }
        return self._handle_search_response(response.json(), search_type, query, url)

    def _handle_search_response(
        self, search_result: dict, search_type: Any, query: str | None, url: str | None
    ) -> dict[str, Any]:
        formatted_results = self._format_search_results(search_result, search_type)
        content_results = search_result.get(search_type.result_key, [])
        sources_with_url = [f"[{result.get('title')}]({result.get('link')})" for result in content_results]

        if self.is_optimized_for_agents:
            search_term = query or url
            return {
                "content": (
                    "## Sources with URLs\n"
                    + "\n".join(sources_with_url)
                    + f"\n\n## Search results for '{search_term}'\n"
                    + formatted_results
                )
            }

        return {
            "content": {
                "result": formatted_results,
                "sources_with_url": sources_with_url,
                "urls": [result.get("link") for result in content_results],
                "raw_response": search_result,
            }
        }

    def execute(
        self, input_data: ScaleSerpInputSchema, config: RunnableConfig | None = None, **kwargs
    ) -> dict[str, Any]:
        """
        Executes the search using the Scale SERP API and returns the formatted results.
        """

        config = ensure_config(config)
        check_cancellation(config)
        self.run_on_node_execute_run(config.callbacks, **kwargs)

        request_kwargs, search_type, query, url = self._build_request_kwargs(input_data)
        try:
            response = self.client.request(**request_kwargs)
            return self._handle_response(response, request_kwargs, search_type, query, url)
        except ToolExecutionException:
            raise
        except Exception as e:
            raise self._wrap_request_exception(e) from None

    async def execute_async(
        self, input_data: ScaleSerpInputSchema, config: RunnableConfig | None = None, **kwargs
    ) -> dict[str, Any]:
        """Native async execution path mirroring ``execute``."""

        config = ensure_config(config)
        self.run_on_node_execute_run(config.callbacks, **kwargs)

        request_kwargs, search_type, query, url = self._build_request_kwargs(input_data)
        client = await self.get_async_client()
        try:
            response = await client.request(**request_kwargs)
            return self._handle_response(response, request_kwargs, search_type, query, url)
        except ToolExecutionException:
            raise
        except Exception as e:
            raise self._wrap_request_exception(e) from None

    def get_params(
        self,
        query: str | None = None,
        url: str | None = None,
        search_type: SearchType | None = None,
        output: str | None = None,
        include_html: bool | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        """
        Prepare the parameters for the API request.
        """
        params = {"api_key": self.connection.api_key, **kwargs}

        current_search_type = search_type or self.search_type

        if current_search_type != SearchType.WEB:
            # httpx renders a str enum by its name, not its value.
            params["search_type"] = SearchType(current_search_type).value

        if query:
            params["q"] = query
        elif url:
            params["url"] = url

        if output:
            params["output"] = output

        if include_html is not None:
            # Stringify with Python's bool repr ("True"/"False") so the wire form is
            # identical across sync and async paths: ``requests`` calls ``str(True)``
            # while ``httpx`` lowercases bools to ``"true"``. Pinning the format here
            # avoids divergence if the upstream API is case-sensitive.
            params["include_html"] = str(include_html)

        return {k: v for k, v in params.items() if v is not None}
