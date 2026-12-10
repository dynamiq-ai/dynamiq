"""Run the agent benchmark on OpenRouter models and write one JSON line per run.

    uv run python -m scripts.agent_benchmark.run --tier low-cost --label main --out results/main.jsonl
    uv run python -m scripts.agent_benchmark.run --models google/gemini-4-neon,openai/gpt-6.1-terra \\
        --modes FUNCTION_CALLING,XML --tasks refund,bank_limit --repeats 3 --label pr --out results/pr.jsonl

Each run builds an agent with one task's tools, one inference mode and one model behind OpenRouter (it reads
OPENROUTER_API_KEY), and records whether the answer passed the task's check, the tool calls, the token use and the
cost at list prices. Runs already in --out are skipped, so rerunning a command resumes it, and a larger --repeats adds
repeats.

A run that fails on a rate limit, a provider outage or a timeout is retried, and left out of --out if it keeps
failing: such a failure says nothing about the agent. Running out of credit, or Ctrl-C, stops the runs in flight and
keeps the ones that finished.
"""

import argparse
import json
import os
import re
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from enum import Enum
from pathlib import Path
from typing import Any

import requests
from pydantic import BaseModel, Field

import dynamiq
from dynamiq.callbacks import BaseCallbackHandler
from dynamiq.nodes import NodeGroup
from dynamiq.nodes.agents import Agent
from dynamiq.nodes.llms import OpenRouter
from dynamiq.nodes.types import InferenceMode
from dynamiq.runnables import RunnableConfig, RunnableStatus
from dynamiq.types.cancellation import CancellationConfig, CancellationToken
from dynamiq.utils.litellm import on_litellm_import

from .models import TIERS
from .records import RunRecord, ToolCall, Usage, read_records
from .tasks import TASKS, Task

MODELS_URL = "https://openrouter.ai/api/v1/models"
MAX_TOKENS = 8000
ATTEMPTS = 4
RETRY_DELAY_SECONDS = 15
PROVIDER_ERROR = re.compile(
    r"rate.?limit|\b429\b|internal.?server.?error|service.?unavailable|bad.?gateway|APIConnectionError|timeout|"
    r"timed out|overloaded",
    re.IGNORECASE,
)
OUT_OF_CREDIT = re.compile(r"key limit exceeded|insufficient credits|requires more credits", re.IGNORECASE)


class OutOfCreditError(RuntimeError):
    pass


class Skip(str, Enum):
    OTHER_MODE = "the agent runs the task in another inference mode"
    PROVIDER_ERROR = "the provider kept failing; rerun the command to retry them"
    STOPPED = "the benchmark stopped before they finished; rerun the command to run them"


class Price(BaseModel):
    """OpenRouter list prices, in USD per token."""

    prompt: float
    completion: float
    input_cache_read: float | None = None
    input_cache_write: float | None = None

    def cost(self, usage: Usage) -> float:
        fresh = max(usage.prompt_tokens - usage.cached_tokens - usage.cache_write_tokens, 0)
        cache_read = self.prompt if self.input_cache_read is None else self.input_cache_read
        cache_write = self.prompt if self.input_cache_write is None else self.input_cache_write
        return (
            fresh * self.prompt
            + usage.cached_tokens * cache_read
            + usage.cache_write_tokens * cache_write
            + usage.completion_tokens * self.completion
        )


class Outcome(BaseModel):
    answer: str = ""
    error: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    seconds: float = 0.0


class Job(BaseModel):
    task: Task
    model: str
    mode: InferenceMode
    repeat: int

    @property
    def key(self) -> tuple[str, str, str, int]:
        return self.model, self.mode.value, self.task.name, self.repeat


class RunRecorder(BaseCallbackHandler):
    """Collects the tool calls and LLM token use of one agent run from node callbacks."""

    def __init__(self) -> None:
        self.tool_calls: list[ToolCall] = []
        self.usage = Usage()
        self._lock = threading.Lock()

    def on_node_execute_start(self, serialized: dict[str, Any], input_data: dict[str, Any], **kwargs: Any) -> None:
        if serialized.get("group") != NodeGroup.TOOLS:
            return
        # Round-tripped through JSON so that the record holds plain values whatever the tool's input types are.
        arguments = json.loads(json.dumps(dict(input_data), default=str))
        with self._lock:
            self.tool_calls.append(ToolCall(name=serialized.get("name", ""), arguments=arguments))

    def on_node_execute_run(self, serialized: dict[str, Any], **kwargs: Any) -> None:
        usage = kwargs.get("usage_data")
        if serialized.get("group") != NodeGroup.LLMS or not usage:
            return
        with self._lock:
            self.usage.llm_calls += 1
            self.usage.prompt_tokens += usage.get("prompt_tokens") or 0
            self.usage.completion_tokens += usage.get("completion_tokens") or 0
            self.usage.cached_tokens += usage.get("cache_read_input_tokens") or 0
            self.usage.cache_write_tokens += usage.get("cache_creation_input_tokens") or 0


def quiet_litellm() -> None:
    """Turn off the banners LiteLLM prints to stdout, e.g. for each model missing from its price map."""
    import litellm  # deferred: importing litellm takes seconds; this runs once dynamiq has imported it

    litellm.suppress_debug_info = True


def build_agent(task: Task, model: str, mode: InferenceMode, max_loops: int) -> Agent:
    return Agent(
        name="assistant",
        llm=OpenRouter(model=model, max_tokens=MAX_TOKENS),
        tools=[make_tool() for make_tool in task.tools],
        role=task.role,
        response_format=task.response_format,
        inference_mode=mode,
        max_loops=max_loops,
    )


def run_agent(agent: Agent, task: Task, stop: CancellationToken) -> Outcome:
    recorder = RunRecorder()
    config = RunnableConfig(callbacks=[recorder], cancellation=CancellationConfig(token=stop))
    start = time.monotonic()
    result = agent.run(input_data={"input": task.prompt}, config=config)
    seconds = round(time.monotonic() - start, 1)
    if result.status != RunnableStatus.SUCCESS:
        error = f"{result.error.type.__name__}: {result.error.message}" if result.error else result.status.value
        return Outcome(error=error, tool_calls=recorder.tool_calls, usage=recorder.usage, seconds=seconds)
    content = result.output.get("content")
    answer = json.dumps(content) if isinstance(content, dict | list) else str(content or "")
    return Outcome(answer=answer, tool_calls=recorder.tool_calls, usage=recorder.usage, seconds=seconds)


def pause(seconds: float, stop: CancellationToken) -> None:
    """Sleep for ``seconds``, or until the benchmark stops."""
    deadline = time.monotonic() + seconds
    while not stop.is_canceled and (left := deadline - time.monotonic()) > 0:
        time.sleep(min(left, 1.0))


def run_job(job: Job, label: str, price: Price, max_loops: int, stop: CancellationToken) -> RunRecord | Skip:
    for attempt in range(ATTEMPTS):
        if stop.is_canceled:
            return Skip.STOPPED
        try:
            agent = build_agent(job.task, job.model, job.mode, max_loops)
        except ValueError as error:
            # The agent refuses the combination, e.g. function calling on a model without it: a harness result.
            outcome = Outcome(error=f"{type(error).__name__}: {error}")
        else:
            if agent.inference_mode != job.mode:
                return Skip.OTHER_MODE
            outcome = run_agent(agent, job.task, stop)
        if outcome.error and stop.is_canceled:
            return Skip.STOPPED
        if outcome.error and OUT_OF_CREDIT.search(outcome.error):
            raise OutOfCreditError(outcome.error)
        if not (outcome.error and PROVIDER_ERROR.search(outcome.error)):
            return RunRecord(
                label=label,
                model=job.model,
                mode=job.mode,
                task=job.task.name,
                repeat=job.repeat,
                passed=outcome.error is None and job.task.passed(outcome.answer, outcome.tool_calls),
                answer=outcome.answer,
                error=outcome.error,
                tool_calls=outcome.tool_calls,
                usage=outcome.usage,
                cost_usd=round(price.cost(outcome.usage), 6),
                seconds=outcome.seconds,
            )
        if attempt < ATTEMPTS - 1:
            pause(RETRY_DELAY_SECONDS * (attempt + 1), stop)
    return Skip.PROVIDER_ERROR


def fetch_prices(models: list[str]) -> dict[str, Price]:
    response = requests.get(MODELS_URL, timeout=60)
    response.raise_for_status()
    pricing = {entry["id"]: entry.get("pricing") for entry in response.json()["data"]}
    unknown = [model for model in models if not pricing.get(model)]
    if unknown:
        raise SystemExit(f"OpenRouter lists no model {', '.join(unknown)}.")
    return {model: Price.model_validate(pricing[model]) for model in models}


def recorded_keys(path: Path, label: str) -> set[tuple[str, str, str, int]]:
    records = read_records(path) if path.exists() else []
    if other_labels := {record.label for record in records} - {label}:
        raise SystemExit(
            f"{path} holds runs labelled {', '.join(sorted(other_labels))}; write {label} to another file."
        )
    return {record.key for record in records}


def stop_runs(stop: CancellationToken, futures: set[Future]) -> None:
    """Stop the runs in flight at their next step, and drop the runs not started."""
    stop.cancel()
    for future in futures:
        future.cancel()


def progress_line(record: RunRecord) -> str:
    return (
        f"{record.model:36} {record.mode.value:17} {record.task:18} {'pass' if record.passed else 'FAIL'} "
        f"llm={record.usage.llm_calls:<2} tools={len(record.tool_calls):<2} in={record.usage.prompt_tokens:<6} "
        f"out={record.usage.completion_tokens:<5} ${record.cost_usd:.4f} {record.seconds:4.0f}s "
        f"{(record.error or '')[:120]}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    models = parser.add_mutually_exclusive_group(required=True)
    models.add_argument("--tier", choices=[*TIERS, "all"], help="run the models models.py lists for a tier")
    models.add_argument("--models", help="comma-separated OpenRouter model ids")
    parser.add_argument("--label", required=True, help="names the revision under test, e.g. main")
    parser.add_argument("--out", required=True, type=Path, help="JSON lines file; runs already in it are skipped")
    parser.add_argument("--modes", default=",".join(mode.value for mode in InferenceMode), help="comma-separated")
    parser.add_argument("--tasks", default="", help="comma-separated task names; all tasks by default")
    parser.add_argument("--repeats", type=int, default=2, help="runs of each model, mode and task")
    parser.add_argument("--workers", type=int, default=4, help="runs in parallel")
    parser.add_argument("--max-loops", type=int, default=12, help="the agent's max_loops")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # Most OpenRouter models are missing from LiteLLM's price map, and its banner for each lookup buries the progress.
    on_litellm_import(quiet_litellm)
    if args.models:
        models = [model.strip() for model in args.models.split(",") if model.strip()]
    else:
        models = [model for tier, listed in TIERS.items() if args.tier in (tier, "all") for model in listed]
    models = list(dict.fromkeys(models))
    modes = list(dict.fromkeys(InferenceMode(mode.strip()) for mode in args.modes.split(",") if mode.strip()))
    names = [name.strip() for name in args.tasks.split(",") if name.strip()]
    if unknown := set(names) - {task.name for task in TASKS}:
        raise SystemExit(f"No task {', '.join(sorted(unknown))}.")
    tasks = [task for task in TASKS if not names or task.name in names]
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise SystemExit("Set OPENROUTER_API_KEY.")

    prices = fetch_prices(models)
    recorded = recorded_keys(args.out, args.label)
    # Models vary fastest, which spreads concurrent runs across providers and their rate limits.
    grid = [
        Job(task=task, model=model, mode=mode, repeat=repeat)
        for repeat in range(args.repeats)
        for task in tasks
        for mode in modes
        for model in models
    ]
    jobs = [job for job in grid if job.key not in recorded]
    print(
        f"dynamiq from {Path(dynamiq.__file__).parent}: {len(jobs)} runs to go, {len(recorded)} already in {args.out}"
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    stop = CancellationToken()
    written, skipped, out_of_credit, interrupted = 0, dict.fromkeys(Skip, 0), None, False
    with args.out.open("a") as out, ThreadPoolExecutor(max_workers=args.workers) as pool:
        if args.out.stat().st_size and not args.out.read_text().endswith("\n"):
            # A process killed mid-write leaves a cut-off last line; the next record must start a line of its own.
            out.write("\n")
        pending = {pool.submit(run_job, job, args.label, prices[job.model], args.max_loops, stop) for job in jobs}
        try:
            while pending:
                try:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                except KeyboardInterrupt:
                    if interrupted:
                        raise
                    interrupted = True
                    print("Stopping the runs in flight; the ones that finish are kept.", flush=True)
                    stop_runs(stop, pending)
                    continue
                for future in done:
                    try:
                        result = Skip.STOPPED if future.cancelled() else future.result()
                    except OutOfCreditError as error:
                        out_of_credit = out_of_credit or str(error)
                        stop_runs(stop, pending)
                        continue
                    if isinstance(result, Skip):
                        skipped[result] += 1
                        continue
                    out.write(result.model_dump_json() + "\n")
                    out.flush()
                    written += 1
                    print(progress_line(result), flush=True)
        finally:
            # Leaving the pool waits for the runs it started: a crash must not leave them spending.
            stop_runs(stop, pending)

    print(f"{written} runs written to {args.out}.")
    for reason, count in skipped.items():
        if count:
            print(f"{count} runs left out: {reason.value}.")
    if out_of_credit:
        raise SystemExit(f"Stopped: out of OpenRouter credit ({out_of_credit[:200]}).")
    if interrupted:
        raise SystemExit("Stopped by Ctrl-C.")


if __name__ == "__main__":
    main()
