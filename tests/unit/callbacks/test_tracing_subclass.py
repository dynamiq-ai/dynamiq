"""Node data passed to the execute hooks of tracing handler subclasses."""

from unittest.mock import MagicMock

from dynamiq.callbacks.tracing import BaseTracingClient, DynamiqTracingCallbackHandler, TracingCallbackHandler
from dynamiq.connections import OpenAI as OpenAIConnection
from dynamiq.nodes.llms import OpenAI


SEEN: list[dict] = []


class SerializedRecorder(TracingCallbackHandler):
    def on_node_execute_start(self, serialized, input_data, **kwargs):
        SEEN.append(serialized)


def _llm() -> OpenAI:
    return OpenAI(connection=OpenAIConnection(api_key="sk-secret-123"), model="gpt-4o", client=MagicMock())


def test_subclass_reading_node_data_gets_it_without_secrets():
    handler = SerializedRecorder(client=MagicMock(spec=BaseTracingClient))

    _llm().run_on_node_execute_start([handler], {}, run_id="r", execution_run_id="e")

    assert SEEN[-1]["connection"]["type"] == "dynamiq.connections.OpenAI"
    assert "sk-secret-123" not in str(SEEN[-1])


def test_subclass_that_ignores_node_data_skips_full_serialization(mocker):
    llm = _llm()
    to_dict = mocker.spy(OpenAI, "to_dict")
    handler = DynamiqTracingCallbackHandler(access_key="test-key")

    llm.run_on_node_execute_start([handler], {}, run_id="r", execution_run_id="e")

    assert to_dict.call_count == 0
