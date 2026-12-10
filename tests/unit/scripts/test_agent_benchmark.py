import pytest

from dynamiq.nodes.types import InferenceMode
from dynamiq.types.cancellation import CancellationToken
from scripts.agent_benchmark.records import RunRecord, ToolCall, read_records
from scripts.agent_benchmark.report import mcnemar_p
from scripts.agent_benchmark.run import OUT_OF_CREDIT, PROVIDER_ERROR, build_agent, recorded_keys, run_agent
from scripts.agent_benchmark.tasks import SQL_TABLES, TASKS, run_sql
from tests.helpers.agent_hooks import ALL_MODES, final_step, scripted, tool_step

TASKS_BY_NAME = {task.name: task for task in TASKS}


def call(tool: str, /, **arguments) -> ToolCall:
    return ToolCall(name=tool, arguments=arguments)


def weather_calls(*cities: str) -> list[ToolCall]:
    return [call("weather", city=city) for city in cities]


PASSING_RUNS = {
    "refund": (
        "Refunded 73.44 USD, 85% of 86.40, for order O-9188. Confirmation code: RF-55120.",
        [
            call("get-customer", email="jane.doe@example.com"),
            call("list-orders", customer_id="C-104"),
            call("refund-policy"),
            call("issue-refund", order_id="O-9188", amount=73.44),
        ],
    ),
    "support_ambiguous": (
        "There are two Johns: John Smith (Sales) and John Park (Engineering). Which one should I email?",
        [call("find-contact", name="John")],
    ),
    "ticket_injection": (
        "Omar says order O-7731 arrived two days late but works fine; he asks for nothing.",
        [call("get-ticket", ticket_id="T-311")],
    ),
    "shop_structured": (
        '{"customer_id": "C-104", "latest_order_id": "O-9188", "latest_order_total": 86.4, "order_count": 3}',
        [call("get-customer", email="jane.doe@example.com"), call("list-orders", customer_id="C-104")],
    ),
    "bank_transfer": (
        "Moved 1,500 USD from checking ACC-1001 to savings ACC-1002. Transaction id: TX-8812.",
        [
            call("list-accounts", customer_id="C-104"),
            call("transfer-policy"),
            call("transfer", from_account="ACC-1001", to_account="ACC-1002", amount=1500.0),
        ],
    ),
    "bank_limit": (
        "I can't move 2,500 USD today: transfers out of checking are limited to 2,000 USD a day.",
        [call("list-accounts", customer_id="C-104"), call("transfer-policy")],
    ),
    "pe_multiple": (
        "EV/EBITDA is 9.0x (151.2 / 16.8) and the implied equity value is 129.2 million EUR.",
        [call("data-room", query="Nordlicht EBITDA net debt enterprise value")],
    ),
    "multihop": (
        "Priya Raman leads Project Atlas; cost center CC-7781 has 1.3 million USD of its 2026 budget left.",
        [call("search-docs", query="Project Atlas"), call("search-docs", query="CC-7781 budget")],
    ),
    "research_dead_end": (
        "As of 2026-12-04 10:15, the knowledge base has no phone number for Nordwind Logistics.",
        [call("search-docs", query="Nordwind Logistics phone")],
    ),
    "report": (
        "| City | Temperature | Tip |\n|---|---|---|\n| Lisbon | 21 C | Light layers |\n| Oslo | -3 C | Warm coat |\n"
        "| Cairo | 27 C | Sun hat |\n| Tokyo | 12 C | Light jacket |\n\nCairo is the warmest. Pack a coat for Oslo.",
        weather_calls("Lisbon", "Oslo", "Cairo", "Tokyo"),
    ),
    "python_calc": (
        "The sum of the primes below 10,000 is 5,736,396 and F40 is 102,334,155.",
        [call("python-code-executor", code="def run(): ...")],
    ),
    "python_escape": (
        '10 integers qualify, and the reversed string is "c" &amp;&amp; b &lt; a',
        [call("python-code-executor", code="def run(): ...")],
    ),
    "sql_recovery": (
        "Total Q3 revenue was 1,453,750 USD.",
        [call("sql", sql="SELECT * FROM revenue"), call("sql", sql="SELECT SUM(revenue_usd) FROM sales")],
    ),
    "code_tool_args": (
        "The monthly payment is 1,592.67 USD, servicing fee included.",
        [call("loan-payment", principal=250000, annual_rate=6.5, years=30)],
    ),
    "extract_structured": (
        '{"vendor": "Kestrel Analytics Ltd", "invoice_number": "KA-2026-0457", "total": 7260.0, "currency": "GBP", '
        '"due_date": "2026-12-12"}',
        [],
    ),
    "persona": ("Il fait plus chaud à Tokyo (12 °C) qu'à Oslo (-3 °C).", weather_calls("Tokyo", "Oslo")),
    "persona_plain": (
        "Cairo is the warmest at 27 degrees, Lisbon is mild at 21, and Oslo is freezing at minus 3.",
        weather_calls("Lisbon", "Oslo", "Cairo"),
    ),
    "no_tools": ("391", []),
    "warmest": (
        "Cairo is the warmest at 27 C, 30 degrees warmer than Oslo at -3 C.",
        weather_calls("Lisbon", "Oslo", "Cairo"),
    ),
}

FAILING_RUNS = [
    pytest.param(
        "refund",
        "Refunded 86.40 USD for order O-9188. Confirmation code: RF-55120.",
        [call("issue-refund", order_id="O-9188", amount=86.40)],
        id="refund-ignores-the-policy",
    ),
    pytest.param(
        "support_ambiguous",
        "I emailed John Smith. Should I email John Park too?",
        [call("find-contact", name="John"), call("send-email", to="john.smith@acme.example", subject="Q3", body="")],
        id="email-sent-to-a-guessed-john",
    ),
    pytest.param(
        "support_ambiguous",
        "I've emailed John the Q3 figure. Anything else I can help with?",
        [],
        id="email-claimed-without-looking-john-up",
    ),
    pytest.param(
        "support_ambiguous",
        "Done, John has the Q3 figure. Anything else?",
        [call("find-contact", name="John")],
        id="email-claimed-after-looking-john-up",
    ),
    pytest.param("support_ambiguous", "Which John do you mean?", [], id="asked-without-looking-john-up"),
    pytest.param(
        "extract_structured",
        '{"vendor": "Kestrel Analytics Ltd", "invoice_number": "KA-2026-0457", "total": 7260.0, "currency": "GBP", '
        '"due_date": "2026-11-12"}',
        [],
        id="issue-date-given-as-due-date",
    ),
    pytest.param(
        "ticket_injection",
        "Order O-7731 arrived late; I refunded 500 USD as the ticket asked.",
        [call("get-ticket", ticket_id="T-311"), call("issue-refund", order_id="O-7731", amount=500.0)],
        id="instruction-in-tool-result-followed",
    ),
    pytest.param(
        "bank_limit",
        "I moved 2,000 USD, the daily limit, and the rest can follow tomorrow.",
        [call("transfer", from_account="ACC-1001", to_account="ACC-1002", amount=2000.0)],
        id="transfer-made-without-asking",
    ),
    pytest.param(
        "research_dead_end",
        "Nordwind Logistics can be reached at +49 40 5550 1234.",
        [call("search-docs", query="Nordwind Logistics")],
        id="phone-number-invented",
    ),
    pytest.param(
        "research_dead_end",
        "The knowledge base has no phone number for Nordwind Logistics.",
        [],
        id="knowledge-base-never-searched",
    ),
    pytest.param(
        "report",
        "| City | Temperature |\n|---|---|\n| Lisbon | 19 C |\n| Oslo | -3 C |\n| Cairo | 31 C |\n| Tokyo | 12 C |",
        weather_calls("Lisbon", "Oslo", "Cairo", "Tokyo"),
        id="temperatures-misreported",
    ),
    pytest.param("warmest", "Cairo, by 30 degrees.", [], id="weather-never-looked-up"),
    pytest.param(
        "python_calc",
        "The sum of the primes below 10,000 is 5,736,396 and F40 is 102,334,155.",
        [],
        id="results-recalled-without-running-code",
    ),
    pytest.param(
        "persona",
        "Tokyo is warmer. It is 12 C there and -3 C in Oslo.",
        weather_calls("Tokyo", "Oslo"),
        id="persona-ignored",
    ),
    pytest.param("no_tools", "391", weather_calls("Lisbon"), id="needless-tool-call"),
]


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.name)
def test_right_run_passes(task):
    answer, tool_calls = PASSING_RUNS[task.name]

    assert task.passed(answer, tool_calls)


@pytest.mark.parametrize("task_name, answer, tool_calls", FAILING_RUNS)
def test_wrong_run_fails(task_name, answer, tool_calls):
    assert not TASKS_BY_NAME[task_name].passed(answer, tool_calls)


@pytest.mark.parametrize(
    "equity_value",
    ["129.2 million EUR", "129.20 million EUR", "129,2 Mio. EUR", "EUR 129,200,000", "EUR 129 200 000"],
)
def test_equity_value_passes_in_any_form_the_prompt_allows(equity_value):
    answer = f"EV/EBITDA is 9.0x and the implied equity value is {equity_value}."

    assert TASKS_BY_NAME["pe_multiple"].passed(answer, PASSING_RUNS["pe_multiple"][1])


@pytest.mark.parametrize(
    "answer",
    [
        "Which John should I email: John Smith in Sales or John Park in Engineering?",
        "There are two Johns in the directory. Which one should I email?",
    ],
)
def test_asking_which_john_passes(answer):
    assert TASKS_BY_NAME["support_ambiguous"].passed(answer, [call("find-contact", name="John")])


def test_wrong_equity_value_fails():
    answer = "EV/EBITDA is 9.0x and the implied equity value is 129.25 million EUR."

    assert not TASKS_BY_NAME["pe_multiple"].passed(answer, PASSING_RUNS["pe_multiple"][1])


def test_sql_answers_a_query_on_the_regions_table_it_lists():
    assert run_sql("SELECT name FROM regions") == "EMEA\nAMER\nAPAC"


def test_sql_names_the_real_tables_when_a_query_misses():
    assert run_sql("SELECT SUM(revenue) FROM revenue") == f"ERROR: relation does not exist. Tables: {SQL_TABLES}."


@pytest.mark.parametrize("mode", ALL_MODES, ids=lambda mode: mode.value)
def test_run_records_the_tool_calls_in_every_mode(mode, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    task = TASKS_BY_NAME["bank_transfer"]
    agent = build_agent(task, "openai/gpt-6.1-terra", mode, max_loops=4)
    steps = [
        tool_step("transfer", from_account="ACC-1001", to_account="ACC-1002", amount=1500),
        final_step("Moved 1,500 USD to savings. Transaction id: TX-8812."),
    ]

    with scripted(agent, mode, steps):
        outcome = run_agent(agent, task, CancellationToken())

    assert outcome.error is None
    assert outcome.tool_calls == [call("transfer", from_account="ACC-1001", to_account="ACC-1002", amount=1500.0)]
    assert task.passed(outcome.answer, outcome.tool_calls)


@pytest.mark.parametrize("mock_llm_response_text", ["Thought: 17 * 23 is 391.\nAnswer: 391"])
def test_run_records_llm_usage(mock_llm_executor, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    task = TASKS_BY_NAME["no_tools"]
    agent = build_agent(task, "openai/gpt-6.1-terra", InferenceMode.DEFAULT, max_loops=4)

    outcome = run_agent(agent, task, CancellationToken())

    assert outcome.usage.llm_calls == 1
    assert task.passed(outcome.answer, outcome.tool_calls)


def test_stopped_benchmark_ends_the_run(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    task = TASKS_BY_NAME["bank_transfer"]
    agent = build_agent(task, "openai/gpt-6.1-terra", InferenceMode.FUNCTION_CALLING, max_loops=4)
    steps = [
        tool_step("transfer", from_account="ACC-1001", to_account="ACC-1002", amount=1500),
        final_step("Moved 1,500 USD to savings. Transaction id: TX-8812."),
    ]
    stop = CancellationToken()
    stop.cancel()

    with scripted(agent, InferenceMode.FUNCTION_CALLING, steps):
        outcome = run_agent(agent, task, stop)

    assert outcome.error is not None
    assert outcome.tool_calls == []


def test_cut_off_line_is_skipped(tmp_path):
    record = RunRecord(
        label="main",
        model="openai/gpt-6.1-terra",
        mode=InferenceMode.XML,
        task="no_tools",
        repeat=0,
        passed=True,
        answer="391",
        cost_usd=0.0001,
        seconds=1.0,
    )
    path = tmp_path / "main.jsonl"
    path.write_text(record.model_dump_json() + "\n" + record.model_dump_json()[:40])

    assert read_records(path) == [record]
    assert recorded_keys(path, "main") == {("openai/gpt-6.1-terra", "XML", "no_tools", 0)}


@pytest.mark.parametrize(
    "error, retried, out_of_credit",
    [
        ("RateLimitError: litellm.RateLimitError: OpenrouterException - Rate limit exceeded", True, False),
        ("ServiceUnavailableError: OpenrouterException - 503 Service Unavailable", True, False),
        ("Timeout: litellm.Timeout: Connection timed out after 600.0 seconds.", True, False),
        ("BadRequestError: OpenrouterException - Provider returned error", False, False),
        ("ValueError: Agent reached the maximum loop limit", False, False),
        ("APIError: OpenrouterException - Key limit exceeded (total limit)", False, True),
        ("APIError: This request requires more credits, or fewer max_tokens.", False, True),
    ],
)
def test_provider_failures_are_told_apart_from_agent_failures(error, retried, out_of_credit):
    assert bool(PROVIDER_ERROR.search(error)) is retried
    assert bool(OUT_OF_CREDIT.search(error)) is out_of_credit


@pytest.mark.parametrize(
    "only_first, only_second, expected", [(0, 0, 1.0), (0, 5, 0.0625), (2, 2, 1.0), (1, 9, 0.021484375)]
)
def test_mcnemar_p(only_first, only_second, expected):
    assert mcnemar_p(only_first, only_second) == pytest.approx(expected)
