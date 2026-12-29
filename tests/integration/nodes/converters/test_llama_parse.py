import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import httpx
import pytest
from llama_cloud import LlamaCloud as LlamaCloudClient
from PIL import Image

from dynamiq import Workflow, flows
from dynamiq.callbacks import TracingCallbackHandler
from dynamiq.connections import LlamaCloud
from dynamiq.nodes.converters import LlamaParseFileConverter, MultiFileTypeConverter
from dynamiq.nodes.converters.llama_parse import LlamaParseFileConverterInputSchema
from dynamiq.nodes.node import NodeDependency
from dynamiq.nodes.utils import Output
from dynamiq.runnables import RunnableConfig, RunnableStatus
from dynamiq.types import DocumentCreationMode
from dynamiq.types.cancellation import CancellationConfig, CancellationToken
from dynamiq.utils import JsonWorkflowEncoder

EU_URL = "https://api.cloud.eu.llamaindex.ai"
API_KEY = "llx-secret-key"


class FakeLlamaCloudAPI:
    """Answers LlamaCloud requests and keeps what the client sent. ``on_poll`` may return the status to report."""

    def __init__(self, pages=("# One", "# Two"), status="COMPLETED", on_poll=None):
        self.pages = pages
        self.status = status
        self.on_poll = on_poll
        self.requests: list[tuple[str, str]] = []
        self.jobs: list[dict] = []

    def client(self) -> LlamaCloudClient:
        return LlamaCloudClient(
            api_key=API_KEY, base_url=EU_URL, http_client=httpx.Client(transport=httpx.MockTransport(self.handle))
        )

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        self.requests.append((request.method, path))
        if (request.method, path) == ("POST", "/api/v1/beta/files"):
            return httpx.Response(200, json={"id": "file-1", "name": "file", "project_id": "p"})
        if (request.method, path) == ("POST", "/api/v2/parse"):
            self.jobs.append(json.loads(request.content))
            return httpx.Response(200, json=self._job("PENDING"))
        if (request.method, path) == ("POST", "/api/v2/parse/job-1/cancel"):
            self.status = "CANCELLED"
            return httpx.Response(200, json=self._job(self.status))
        if request.method == "DELETE":
            return httpx.Response(200, json={"id": "job-1", "project_id": "p"}) if "parse" in path else _no_content()
        if (request.method, path) == ("GET", "/api/v2/parse/job-1"):
            status = (self.on_poll() if self.on_poll else None) or self.status
            return httpx.Response(200, json=self._result(status, str(request.url)))
        raise AssertionError(f"Unexpected request: {request.method} {path}")

    def _job(self, status: str) -> dict:
        return {"id": "job-1", "project_id": "p", "status": status}

    def _result(self, status: str, url: str) -> dict:
        result = {"job": self._job(status)}
        numbered = list(enumerate(self.pages, start=1))
        if status == "COMPLETED" and re.search(r"expand\S*markdown", url):
            result["markdown"] = {
                "pages": [{"page_number": number, "markdown": text, "success": True} for number, text in numbered]
            }
        if status == "COMPLETED" and re.search(r"expand\S*text", url):
            result["text"] = {"pages": [{"page_number": number, "text": text} for number, text in numbered]}
        return result


def _no_content() -> httpx.Response:
    return httpx.Response(204)


def named(content: bytes, name: str) -> BytesIO:
    file = BytesIO(content)
    file.name = name
    return file


def digital_pdf(name: str = "file.pdf") -> BytesIO:
    """A PDF whose text the local PDF converter can read."""
    canvas = pytest.importorskip("reportlab.pdfgen.canvas")
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer)
    pdf.drawString(72, 720, "Text layer")
    pdf.save()
    return named(buffer.getvalue(), name)


def png(name: str = "scan.png") -> BytesIO:
    buffer = BytesIO()
    Image.new("RGB", (32, 32), "gray").save(buffer, format="PNG")
    return named(buffer.getvalue(), name)


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    for name in ("LLAMA_CLOUD_API_KEY", "LLAMA_PARSE_API_KEY", "LLAMA_CLOUD_BASE_URL"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def api():
    return FakeLlamaCloudAPI()


@pytest.fixture
def connected(api, monkeypatch):
    """Every LlamaCloud connection gets the fake API's client, as nodes loaded from YAML connect themselves."""
    monkeypatch.setattr(LlamaCloud, "connect", lambda self: api.client())
    return api


def build_node(api: FakeLlamaCloudAPI, **overrides) -> LlamaParseFileConverter:
    params = {"connection": LlamaCloud(api_key=API_KEY), "client": api.client(), "poll_interval_seconds": 0.01}
    return LlamaParseFileConverter(id="llama_parse", **(params | overrides))


def run(node, files, **kwargs):
    return Workflow(flow=flows.Flow(nodes=[node])).run(input_data={"files": files}, **kwargs)


@pytest.mark.parametrize("input_type", ["file_paths", "files"])
def test_workflow_passes_the_parsed_file_downstream(api, tmp_path, input_type):
    if input_type == "file_paths":
        path = tmp_path / "file.pdf"
        path.write_bytes(b"%PDF-1.4")
        input_data = {"file_paths": [str(path)], "metadata": {"source": "upload"}}
    else:
        input_data = {"files": [named(b"%PDF-1.4", "file.pdf")], "metadata": {"source": "upload"}}
    node = build_node(api)
    output_node = Output(id="output", depends=[NodeDependency(node)])

    response = Workflow(flow=flows.Flow(nodes=[node, output_node])).run(input_data=input_data)

    assert response.status == RunnableStatus.SUCCESS
    documents = response.output["output"]["output"]["llama_parse"]["output"]["documents"]
    assert [document["content"] for document in documents] == ["# One\n\n# Two"]
    assert documents[0]["metadata"]["source"] == "upload"
    assert documents[0]["metadata"]["file_path"].endswith("file.pdf")


def test_options_reach_the_parse_job(api):
    node = build_node(
        api,
        tier="agentic",
        version="2026-12-01",
        cache_enabled=True,
        delete_after_parse_enabled=False,
        document_creation_mode=DocumentCreationMode.ONE_DOC_PER_PAGE,
    )

    response = run(node, [named(b"%PDF-1.4", "file.pdf")])

    documents = response.output["llama_parse"]["output"]["documents"]
    assert [document["content"] for document in documents] == ["# One", "# Two"]
    assert [document["metadata"]["page_number"] for document in documents] == [1, 2]
    assert api.jobs[0]["tier"] == "agentic"
    assert api.jobs[0]["version"] == "2026-12-01"
    assert not api.jobs[0].get("disable_cache")
    assert not [path for method, path in api.requests if method == "DELETE"]


def test_failed_job_fails_the_node_and_skips_the_downstream_node():
    node = build_node(FakeLlamaCloudAPI(status="FAILED"))
    output_node = Output(id="output", depends=[NodeDependency(node)])

    response = Workflow(flow=flows.Flow(nodes=[node, output_node])).run(
        input_data={"files": [named(b"%PDF-1.4", "file.pdf")]}
    )

    assert response.output["llama_parse"]["status"] == RunnableStatus.FAILURE.value
    assert response.output["output"]["status"] == RunnableStatus.SKIP.value


def test_canceling_the_run_cancels_the_job_and_deletes_the_file():
    token = CancellationToken()
    api = FakeLlamaCloudAPI(status="RUNNING", on_poll=token.cancel)

    response = run(
        build_node(api),
        [named(b"%PDF-1.4", "file.pdf")],
        config=RunnableConfig(cancellation=CancellationConfig(token=token)),
    )

    assert response.status == RunnableStatus.CANCELED
    assert ("POST", "/api/v2/parse/job-1/cancel") in api.requests
    assert ("DELETE", "/api/v2/parse/job-1") in api.requests
    assert any(method == "DELETE" and path.endswith("/file-1") for method, path in api.requests)


def test_canceling_one_run_leaves_a_concurrent_run_of_the_same_node_alone():
    both_running = threading.Barrier(2, timeout=10)
    token = CancellationToken()
    run_state = threading.local()

    def on_poll():
        # Both jobs are still running when one run is cancelled, and finish at the next poll.
        if getattr(run_state, "polled", False):
            return "COMPLETED"
        run_state.polled = True
        both_running.wait()
        token.cancel()
        return "RUNNING"

    # Without a timeout each run polls on the thread that started it.
    node = build_node(FakeLlamaCloudAPI(on_poll=on_poll), error_handling={"timeout_seconds": None})
    configs = [RunnableConfig(cancellation=CancellationConfig(token=token)), RunnableConfig()]

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(node.run, input_data={"files": [named(b"%PDF-1.4", "a.pdf")]}, config=config)
            for config in configs
        ]
        statuses = [future.result(timeout=20).status for future in futures]

    assert statuses == [RunnableStatus.CANCELED, RunnableStatus.SUCCESS]


def test_reconnected_client_is_used(api):
    node = build_node(api)
    node.init_components()
    replacement = FakeLlamaCloudAPI(pages=("# Reconnected",))
    node.client = replacement.client()

    output = node.execute(LlamaParseFileConverterInputSchema(files=[named(b"%PDF-1.4", "a.pdf")]))

    assert output["documents"][0].content == "# Reconnected"
    assert api.requests == []


YAML = """
connections:
  llama-cloud-conn:
    type: dynamiq.connections.LlamaCloud
    api_key: llx-secret-key
nodes:
  parse:
    type: dynamiq.nodes.converters.LlamaParseFileConverter
    name: Parse
    connection: llama-cloud-conn
    tier: agentic_plus
    version: "2026-11-30"
    document_creation_mode: one-doc-per-page
    page_separator: "\\n---\\n"
    headers_and_footers_enabled: false
    cache_enabled: true
    delete_after_parse_enabled: false
    poll_interval_seconds: 0.5
    max_poll_seconds: 30
flows:
  flow:
    nodes: [parse]
workflows:
  workflow:
    flow: flow
"""

MULTI_FILE_YAML = """
connections:
  llama-cloud-conn:
    type: dynamiq.connections.LlamaCloud
    api_key: llx-secret-key
nodes:
  multi:
    type: dynamiq.nodes.converters.MultiFileTypeConverter
    name: Multi
    fallback_converter:
      type: dynamiq.nodes.converters.LlamaParseFileConverter
      name: Fallback
      connection: llama-cloud-conn
      tier: agentic
flows:
  flow:
    nodes: [multi]
workflows:
  workflow:
    flow: flow
"""


def reload(content: str, tmp_path) -> tuple[Workflow, str]:
    """Load a workflow, dump it and load the dump, as the platform does with a saved one."""
    source, dumped = tmp_path / "source.yaml", tmp_path / "dumped.yaml"
    source.write_text(content)
    Workflow.from_yaml_file(str(source), init_components=True).to_yaml_file(str(dumped))
    return Workflow.from_yaml_file(str(dumped), init_components=True), dumped.read_text()


def test_yaml_round_trip_keeps_every_option(connected, tmp_path):
    workflow, dumped = reload(YAML, tmp_path)

    node = workflow.flow.nodes[0]
    assert isinstance(node, LlamaParseFileConverter)
    assert node.connection.url == EU_URL
    expected = {
        "tier": "agentic_plus",
        "version": "2026-11-30",
        "document_creation_mode": "one-doc-per-page",
        "page_separator": "\n---\n",
        "headers_and_footers_enabled": False,
        "cache_enabled": True,
        "delete_after_parse_enabled": False,
        "poll_interval_seconds": 0.5,
        "max_poll_seconds": 30,
    }
    assert {name: value for name, value in node.to_dict().items() if name in expected} == expected
    assert "tier: agentic_plus" in dumped
    assert "file_converter" not in dumped


def test_trace_holds_no_api_key(api):
    tracing = TracingCallbackHandler()

    response = run(build_node(api), [named(b"%PDF-1.4", "a.pdf")], config=RunnableConfig(callbacks=[tracing]))

    assert response.status == RunnableStatus.SUCCESS
    trace = json.dumps([traced.to_dict() for traced in tracing.runs.values()], cls=JsonWorkflowEncoder)
    assert "LlamaParseFileConverter" in trace
    assert API_KEY not in trace


@pytest.mark.parametrize("build_file, source_type", [(digital_pdf, "pdf"), (png, "image")])
@pytest.mark.parametrize("tier, file_type", [("cost_effective", "markdown"), ("fast", "text")])
def test_multi_file_converter_sends_pdfs_and_images_to_llama_parse(api, build_file, source_type, tier, file_type):
    converter = MultiFileTypeConverter(converters=[build_node(api, tier=tier)])

    result = converter.run(input_data={"files": [build_file()]})

    assert result.status == RunnableStatus.SUCCESS
    document = result.output["documents"][0]
    assert document.content == "# One\n\n# Two"
    assert document.metadata["file_type"] == file_type
    assert document.metadata["source_file_type"] == source_type


def test_multi_file_converter_keeps_other_files_on_their_local_converters(api):
    converter = MultiFileTypeConverter(converters=[build_node(api)])

    result = converter.run(input_data={"files": [named(b"plain text", "notes.txt")]})

    assert result.output["documents"][0].content == "plain text"
    assert api.requests == []


def test_llama_parse_fallback_loaded_from_yaml_converts_a_doc_file(connected, tmp_path):
    workflow, _ = reload(MULTI_FILE_YAML, tmp_path)

    # A legacy Word file, which the local converter of documents cannot open.
    response = workflow.run(input_data={"files": [named(bytes.fromhex("d0cf11e0a1b11ae1") + b"\0" * 512, "memo.doc")]})

    assert response.status == RunnableStatus.SUCCESS
    (document,) = response.output[workflow.flow.nodes[0].id]["output"]["documents"]
    assert document["content"] == "# One\n\n# Two"
    assert document["metadata"]["file_type"] == "markdown"
    assert connected.jobs[0]["tier"] == "agentic"
