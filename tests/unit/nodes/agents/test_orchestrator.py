import json

from dynamiq.connections import OpenAI as OpenAIConnection
from dynamiq.nodes.agents.orchestrators.graph import GraphOrchestrator
from dynamiq.nodes.agents.orchestrators.graph_manager import GraphAgentManager
from dynamiq.nodes.agents.orchestrators.graph_state import GraphState
from dynamiq.nodes.agents.orchestrators.orchestrator import Decision
from dynamiq.nodes.llms import OpenAI
from dynamiq.runnables import RunnableConfig, RunnableResult, RunnableStatus


def _make_orchestrator(**kwargs) -> GraphOrchestrator:
    manager = GraphAgentManager(
        llm=OpenAI(
            model="gpt-4o-mini",
            connection=OpenAIConnection(api_key="test-key"),
            is_postponed_component_init=True,
        )
    )
    return GraphOrchestrator(manager=manager, states=[GraphState(id="step_1")], **kwargs)


def test_analyze_user_input_retries_on_invalid_json_and_preserves_description(mocker):
    orchestrator = _make_orchestrator()
    valid_payload = json.dumps({"decision": "plan", "message": "proceeding"})
    mock_run = mocker.patch.object(
        GraphAgentManager,
        "run",
        side_effect=[
            RunnableResult(
                status=RunnableStatus.SUCCESS,
                output={"content": {"result": "<output>not valid json</output>"}},
            ),
            RunnableResult(
                status=RunnableStatus.SUCCESS,
                output={"content": {"result": f"<output>{valid_payload}</output>"}},
            ),
        ],
    )

    result = orchestrator._analyze_user_input(
        input_task="Analyze sales",
        description="Sales orchestrator",
        config=RunnableConfig(),
    )

    assert result.decision == Decision.PLAN
    assert result.message == "proceeding"
    assert mock_run.call_count == 2
    retry_input = mock_run.call_args_list[1].kwargs["input_data"]
    assert retry_input["description"] == "Sales orchestrator"
    assert "valid JSON" in retry_input["task"]


def test_analyze_user_input_exhausts_retries_on_invalid_json(mocker):
    orchestrator = _make_orchestrator(max_user_analyze_retries=2)
    mock_run = mocker.patch.object(
        GraphAgentManager,
        "run",
        return_value=RunnableResult(
            status=RunnableStatus.SUCCESS,
            output={"content": {"result": "<output>{broken</output>"}},
        ),
    )

    result = orchestrator._analyze_user_input(
        input_task="Analyze sales",
        description="Sales orchestrator",
        config=RunnableConfig(),
    )

    assert result.decision == Decision.RESPOND
    assert "Unable to extract valid JSON" in result.message
    assert mock_run.call_count == 2


def test_analyze_user_input_retries_on_empty_json_dict(mocker):
    orchestrator = _make_orchestrator()
    valid_payload = json.dumps({"decision": "respond", "message": "hello"})
    mock_run = mocker.patch.object(
        GraphAgentManager,
        "run",
        side_effect=[
            RunnableResult(
                status=RunnableStatus.SUCCESS,
                output={"content": {"result": "<output>{}</output>"}},
            ),
            RunnableResult(
                status=RunnableStatus.SUCCESS,
                output={"content": {"result": f"<output>{valid_payload}</output>"}},
            ),
        ],
    )

    result = orchestrator._analyze_user_input(
        input_task="Say hi",
        description="Chat orchestrator",
        config=RunnableConfig(),
    )

    assert result.decision == Decision.RESPOND
    assert result.message == "hello"
    assert mock_run.call_count == 2
    assert mock_run.call_args_list[1].kwargs["input_data"]["description"] == "Chat orchestrator"
