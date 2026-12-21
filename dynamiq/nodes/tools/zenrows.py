from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

from dynamiq.connections import ZenRows
from dynamiq.nodes import NodeGroup
from dynamiq.nodes.agents.exceptions import ToolExecutionException
from dynamiq.nodes.node import ConnectionNode, ensure_config
from dynamiq.nodes.types import ActionType
from dynamiq.runnables import RunnableConfig
from dynamiq.types.cancellation import check_cancellation
from dynamiq.utils.logger import logger

DESCRIPTION_ZENROWS = """Scrapes web content from URLs with advanced anti-bot protection and JavaScript rendering. Handles complex websites with proxy rotation, CAPTCHA solving, and browser automation for reliable data extraction.

Key Capabilities:
- Bypass anti-bot protection and access blocked websites
- JavaScript rendering for dynamic content and SPAs
- Automatic proxy rotation and CAPTCHA solving
- Convert HTML to clean Markdown format for easy processing

Usage Strategy:
Use for websites that block standard scrapers or require JavaScript execution.

Examples:
- Basic scraping: {"url": "https://example.com"}
- E-commerce data: {"url": "https://shop.example.com/products"}
- News articles: {"url": "https://news.example.com/article/123"}"""  # noqa: E501


class ZenRowsInputSchema(BaseModel):
    url: str = Field(default="", description="Parameter to provide a url of the page to scrape.")


class ZenRowsTool(ConnectionNode):
    """
    A tool for scraping web pages.

    This class is responsible for scraping the content of a web page.
    """

    group: Literal[NodeGroup.TOOLS] = NodeGroup.TOOLS
    action_type: ActionType = ActionType.WEB_SCRAPE
    name: str = "zenrows-scrape"
    description: str = DESCRIPTION_ZENROWS
    is_parallel_execution_allowed: bool = True
    connection: ZenRows
    url: str | None = None
    markdown_response: bool = Field(
        default=True,
        description="If True, the content will be parsed as Markdown instead of HTML.",
    )

    model_config = ConfigDict(arbitrary_types_allowed=True)

    input_schema: ClassVar[type[ZenRowsInputSchema]] = ZenRowsInputSchema

    def _build_request_kwargs(self, input_data: ZenRowsInputSchema) -> dict[str, Any]:
        params = {"url": input_data.url or self.url}
        if self.markdown_response:
            params["response_type"] = "markdown"
        return {
            "method": self.connection.method,
            "url": self.connection.url,
            "params": {**self.connection.params, **params},
        }

    def _handle_response(self, response: Any, input_data: ZenRowsInputSchema) -> dict[str, Any]:
        if response.status_code >= 400:
            try:
                body = response.json()
                error = body.get("detail", body) if isinstance(body, dict) else body
            except ValueError:
                error = response.text
            error = f"HTTP {response.status_code}: {error}"
            if self.connection.api_key:
                error = error.replace(self.connection.api_key, "***")
            logger.error(f"Tool {self.name} - {self.id}: failed to get results. Error: {error}")
            raise ToolExecutionException(
                f"Tool '{self.name}' failed to execute the requested action. "
                f"Error: {error}. Please analyze the error and take appropriate action.",
                recoverable=True,
            )
        scrape_result = response.text
        url = input_data.url or self.url
        if self.is_optimized_for_agents:
            result = f"## Source URL\n{url}\n\n## Scraped Result\n\n{scrape_result}\n"
        else:
            result = {"url": url, "content": scrape_result}
        return {"content": result}

    def _wrap_request_exception(self, exc: Exception) -> ToolExecutionException:
        # A request error quotes the URL, whose query carries the API key.
        error = str(exc).replace(self.connection.api_key, "***") if self.connection.api_key else str(exc)
        logger.error(f"Tool {self.name} - {self.id}: unexpected error occurred. Error: {error}")
        return ToolExecutionException(
            f"Tool '{self.name}' encountered an unexpected error. "
            f"Error: {error}. Please analyze the error and take appropriate action.",
            recoverable=True,
        )

    def execute(self, input_data: ZenRowsInputSchema, config: RunnableConfig = None, **kwargs) -> dict[str, Any]:
        """
        Executes the web scraping process.

        Args:
            input_data (dict[str, Any]): A dictionary containing 'input' key with the URL to scrape.
            config (RunnableConfig, optional): Configuration for the runnable, including callbacks.
            kwargs: Additional arguments passed to the execution context.

        Returns:
            dict[str, Any]: A dictionary containing the URL and the scraped content.
        """
        config = ensure_config(config)
        check_cancellation(config)
        self.run_on_node_execute_run(config.callbacks, **kwargs)

        try:
            response = self.client.request(**self._build_request_kwargs(input_data))
            return self._handle_response(response, input_data)
        except ToolExecutionException:
            raise
        except Exception as e:
            raise self._wrap_request_exception(e) from None

    async def execute_async(
        self, input_data: ZenRowsInputSchema, config: RunnableConfig = None, **kwargs
    ) -> dict[str, Any]:
        """Native async execution path mirroring ``execute``."""
        config = ensure_config(config)
        check_cancellation(config)
        self.run_on_node_execute_run(config.callbacks, **kwargs)

        client = await self.get_async_client()
        try:
            response = await client.request(**self._build_request_kwargs(input_data))
            return self._handle_response(response, input_data)
        except ToolExecutionException:
            raise
        except Exception as e:
            raise self._wrap_request_exception(e) from None
