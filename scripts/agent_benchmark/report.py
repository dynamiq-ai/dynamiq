"""Summarize benchmark results, or compare two revisions run on the same grid.

    uv run python -m scripts.agent_benchmark.report results/main.jsonl
    uv run python -m scripts.agent_benchmark.report results/main.jsonl results/pr.jsonl

Two files are compared on the runs they share: the same model, mode, task and repeat. p is the exact two-sided
McNemar test on the runs that passed on one side only; below 0.05, a change in pass rate that large is unlikely to be
noise. Tokens and cost are means per run, the cost at OpenRouter list prices.
"""

import argparse
import math
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from statistics import mean

from .models import tier_of
from .records import RunRecord, read_records

GROUPINGS: dict[str, Callable[[RunRecord], str]] = {
    "all runs": lambda record: "all",
    "tier": lambda record: tier_of(record.model),
    "mode": lambda record: record.mode.value,
    "model": lambda record: record.model,
    "task": lambda record: record.task,
}


def mcnemar_p(only_first: int, only_second: int) -> float:
    """Exact two-sided McNemar p-value, from the counts of runs that passed on one side only."""
    discordant = only_first + only_second
    tail = sum(math.comb(discordant, k) for k in range(min(only_first, only_second) + 1))
    return min(1.0, 2 * tail / 2**discordant)


def grouped(runs: list[RunRecord], key: Callable[[RunRecord], str]) -> list[tuple[str, list[RunRecord]]]:
    groups = defaultdict(list)
    for run in runs:
        groups[key(run)].append(run)
    return sorted(groups.items())


def means(runs: list[RunRecord]) -> tuple[float, float, float]:
    """Prompt tokens, completion tokens and cost, per run."""
    return (
        mean(run.usage.prompt_tokens for run in runs),
        mean(run.usage.completion_tokens for run in runs),
        mean(run.cost_usd for run in runs),
    )


def shift(before: float, after: float, spec: str) -> str:
    change = f" ({(after - before) / before:+.0%})" if before else ""
    return f"{before:{spec}} → {after:{spec}}{change}"


def summarize(runs: list[RunRecord]) -> None:
    for grouping, key in GROUPINGS.items():
        print(f"\n{grouping:<36} {'runs':>5} {'passed':>11} {'errors':>6} {'prompt':>9} {'compl.':>8} {'$/run':>8}")
        for name, group in grouped(runs, key):
            passed = sum(run.passed for run in group)
            errors = sum(run.error is not None for run in group)
            prompt, completion, cost = means(group)
            print(
                f"{name:<36} {len(group):>5} {passed:>5} ({passed / len(group):>3.0%}) {errors:>6} "
                f"{prompt:>9,.0f} {completion:>8,.0f} {cost:>8.4f}"
            )


def compare(first: list[RunRecord], second: list[RunRecord], labels: tuple[str, str]) -> None:
    second_by_key = {run.key: run for run in second}
    pairs = [(run, second_by_key[run.key]) for run in first if run.key in second_by_key]
    print(
        f"{len(pairs)} paired runs. Unpaired: {len(first) - len(pairs)} in {labels[0]}, "
        f"{len(second) - len(pairs)} in {labels[1]}."
    )
    paired_first = {run.key: run for run, _ in pairs}
    paired_second = {run.key: run for _, run in pairs}
    for grouping, key in GROUPINGS.items():
        print(
            f"\n{grouping:<36} {'pairs':>5} {'passed':>11} {'p':>6} {'prompt tokens/run':>26} "
            f"{'completion tokens/run':>22} {'$/run':>26}"
        )
        for name, group in grouped(list(paired_first.values()), key):
            counterparts = [paired_second[run.key] for run in group]
            passed = sum(run.passed for run in group), sum(run.passed for run in counterparts)
            only_first = sum(a.passed and not b.passed for a, b in zip(group, counterparts))
            only_second = sum(b.passed and not a.passed for a, b in zip(group, counterparts))
            (prompt_a, completion_a, cost_a), (prompt_b, completion_b, cost_b) = means(group), means(counterparts)
            print(
                f"{name:<36} {len(group):>5} {passed[0]:>5} → {passed[1]:<3} "
                f"{mcnemar_p(only_first, only_second):>6.3f} {shift(prompt_a, prompt_b, ',.0f'):>26} "
                f"{shift(completion_a, completion_b, ',.0f'):>22} {shift(cost_a, cost_b, '.4f'):>26}"
            )
    for label, winners, losers in ((labels[0], paired_first, paired_second), (labels[1], paired_second, paired_first)):
        keys = sorted(key for key, run in winners.items() if run.passed and not losers[key].passed)
        print(f"\nPassed on {label} only ({len(keys)}):")
        for model, mode, task, repeat in keys:
            print(f"  {model:36} {mode:17} {task:18} repeat {repeat}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", nargs="+", type=Path, help="one results file to summarize, or two to compare")
    args = parser.parse_args()
    if len(args.results) > 2:
        parser.error("give one or two results files")
    runs = [read_records(path) for path in args.results]
    if len(runs) == 1:
        summarize(runs[0])
        return
    labels = [file_runs[0].label if file_runs else path.stem for file_runs, path in zip(runs, args.results)]
    if labels[0] == labels[1]:
        labels = [path.stem for path in args.results]
    compare(runs[0], runs[1], (labels[0], labels[1]))


if __name__ == "__main__":
    main()
