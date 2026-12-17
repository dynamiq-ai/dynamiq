"""The stored files an agent hands the file fields of E2B Desktop, CUA Desktop, Stagehand and the HTTP call: the files
the model names and no others. Each holds what it uploads, so the whole file store must never reach it unasked. The
Python tool, whose code may read any stored file, gets them all."""

import logging
import re
import sys
import types
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from dynamiq.connections import E2B, Browserbase
from dynamiq.connections import CuaDesktop as CuaDesktopConnection
from dynamiq.connections import Http as HttpConnection
from dynamiq.connections import OpenAI as OpenAIConnection
from dynamiq.nodes.agents import Agent
from dynamiq.nodes.llms import OpenAI
from dynamiq.nodes.tools.cua_desktop.cua_desktop import CuaDesktopTool
from dynamiq.nodes.tools.e2b_desktop import e2b_desktop
from dynamiq.nodes.tools.e2b_desktop.e2b_desktop import E2BDesktopTool
from dynamiq.nodes.tools.http_api_call import HttpApiCall
from dynamiq.nodes.tools.python import Python
from dynamiq.nodes.tools.stagehand import Stagehand
from dynamiq.runnables import RunnableConfig, RunnableStatus
from dynamiq.storages.file.base import FileStoreConfig
from dynamiq.storages.file.in_memory import InMemoryFileStore

STREAM_KEY = "stream-key-7f3a"
STREAM_URL = f"https://6080-sbx-1.e2b.app/vnc.html?autoconnect=true&password={STREAM_KEY}"


@pytest.fixture(autouse=True)
def computer_module(monkeypatch):
    """cua-computer is an optional extra; the CUA connection imports `computer.Computer` when it connects."""
    module = types.ModuleType("computer")
    module.Computer = MagicMock
    monkeypatch.setitem(sys.modules, "computer", module)


TOOLS = {
    "e2b-desktop": (
        lambda: E2BDesktopTool(connection=E2B(api_key="e2b-key")),
        {"action_type": "computer", "action": "wait"},
    ),
    "cua-desktop": (lambda: CuaDesktopTool(connection=CuaDesktopConnection(api_key="cua-key")), {"action": "wait"}),
    "stagehand": (
        lambda: Stagehand(
            connection=Browserbase(browserbase_api_key="bb-key", browserbase_project_id="bb-project"),
            model_name="browser-model",
        ),
        {"action_type": "upload", "instruction": "Upload the report"},
    ),
    "http": (lambda: HttpApiCall(connection=HttpConnection(method="POST", url="https://api.example.com/upload")), {}),
    "python": (lambda: Python(code="def run(inputs): return {}"), {}),
}


def _received(tool_name: str, model_input: dict):
    """What the tool's input holds once the agent has put the stored files the model named in their place."""
    build, required = TOOLS[tool_name]
    store = InMemoryFileStore()
    store.store("report.csv", b"region,revenue\nEMEA,120\n", content_type="text/csv")
    store.store("payroll.xlsx", b"PK\x03\x04", content_type="application/vnd.ms-excel")
    llm = OpenAI(connection=OpenAIConnection(api_key="test-api-key"), model="test-model")
    agent = Agent(
        name="Agent", llm=llm, role="r", tools=[build()], file_store=FileStoreConfig(enabled=True, backend=store)
    )
    tool = agent.tools[0]
    merged = {**required, **model_input}
    agent._inject_files_into_tool(tool, merged)
    return tool.input_schema.model_validate(merged).files


def _names(files) -> list[tuple[str, bytes]]:
    """Each file's name and bytes, whether the field holds one file, a list of them or a map of them."""
    if not files:
        return []
    many = files.values() if isinstance(files, dict) else files if isinstance(files, list) else [files]
    return [(file.name, file.getvalue()) for file in many]


def _outcome(tool_name: str, model_input: dict):
    """The name and bytes of each file the tool receives, or what refused them: the error's type, its message and
    whether the model may correct it."""
    try:
        return _names(_received(tool_name, model_input))
    except Exception as error:
        return type(error).__name__, str(error), getattr(error, "recoverable", None)


REPORT = ("report.csv", b"region,revenue\nEMEA,120\n")
PAYROLL = ("payroll.xlsx", b"PK\x03\x04")
MISSING = "Found no stored file named 'missing.csv'. Name files that exist and call the tool again."


@pytest.mark.parametrize(
    "tool_name, model_input, files",
    [
        ("e2b-desktop", {}, []),
        ("e2b-desktop", {"files": ["report.csv"]}, [REPORT]),
        ("e2b-desktop", {"files": "report.csv"}, [REPORT]),
        ("cua-desktop", {}, []),
        ("cua-desktop", {"files": ["report.csv"]}, [REPORT]),
        ("cua-desktop", {"files": "report.csv"}, [REPORT]),
        ("stagehand", {}, []),
        ("stagehand", {"files": "report.csv"}, [REPORT]),
        ("http", {}, []),
        ("http", {"files": {"file": "report.csv"}}, [REPORT]),
        ("http", {"files": None}, []),
    ],
)
def test_a_tool_gets_only_the_stored_files_the_model_names(tool_name, model_input, files):
    assert _outcome(tool_name, model_input) == files


def test_the_python_tool_gets_the_whole_store():
    assert _outcome("python", {}) == [REPORT, PAYROLL]


@pytest.mark.parametrize(
    "tool_name, model_input",
    [
        ("e2b-desktop", {"files": ["report.csv", "missing.csv"]}),
        ("cua-desktop", {"files": ["missing.csv"]}),
        ("stagehand", {"files": "missing.csv"}),
        ("http", {"files": {"file": "report.csv", "notes": "missing.csv"}}),
    ],
)
def test_a_name_with_no_stored_file_is_refused_for_the_model_to_correct(tool_name, model_input):
    assert _outcome(tool_name, model_input) == ("ToolExecutionException", MISSING, True)


def test_an_http_call_given_a_list_of_names_is_told_to_map_them():
    with pytest.raises(ValidationError, match=re.escape('e.g. {"file": "report.csv"}')):
        _received("http", {"files": ["report.csv"]})


class FakeDesktop:
    """An E2B desktop sandbox that serves its stream behind a key."""

    sandbox_id = "sbx-1"

    def __init__(self):
        self.stream = MagicMock()
        self.stream.get_auth_key.return_value = STREAM_KEY
        self.stream.get_url.side_effect = lambda auth_key: STREAM_URL.replace(STREAM_KEY, auth_key)

    def wait(self, milliseconds):
        pass

    def screenshot(self):
        return b"\x89PNG"


def test_the_desktop_stream_key_reaches_the_platform_but_never_the_model_or_the_logs(monkeypatch, caplog):
    monkeypatch.setattr(e2b_desktop.Sandbox, "create", lambda **kwargs: FakeDesktop())
    caplog.set_level(logging.DEBUG, logger="dynamiq.utils.logger")
    tool = E2BDesktopTool(connection=E2B(api_key="e2b-key"))

    # As an agent runs a tool: run() also writes the node's start and finish lines, its result dumped at DEBUG.
    result = tool.run(input_data={"action_type": "computer", "action": "wait", "duration": 1}, config=RunnableConfig())

    assert result.status == RunnableStatus.SUCCESS, result.error
    assert STREAM_KEY not in str(result.output["content"])
    assert STREAM_KEY not in caplog.text
    assert result.output.get("stream_url") == STREAM_URL
