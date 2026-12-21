"""What a benchmark run records: one RunRecord per line of the results file."""

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from dynamiq.nodes.types import InferenceMode
from dynamiq.utils.logger import logger


class ToolCall(BaseModel):
    """A call that reached a tool, with the arguments the tool received."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class Usage(BaseModel):
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    cache_write_tokens: int = 0


class RunRecord(BaseModel):
    label: str = Field(description="The revision under test, e.g. main.")
    model: str
    mode: InferenceMode
    task: str
    repeat: int
    passed: bool
    answer: str
    error: str | None = Field(default=None, description="Why the run failed, if it did not finish.")
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    cost_usd: float = Field(description="At OpenRouter list prices.")
    seconds: float

    @property
    def key(self) -> tuple[str, str, str, int]:
        return self.model, self.mode.value, self.task, self.repeat


def read_records(path: Path) -> list[RunRecord]:
    """The records in a results file. A line that does not parse, such as one a crash cut off, is skipped."""
    records = []
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            records.append(RunRecord.model_validate_json(line))
        except ValidationError:
            logger.warning(f"{path}:{number} is not a run record; skipping it.")
    return records
