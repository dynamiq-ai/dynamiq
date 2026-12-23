import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from dynamiq.evaluations import PythonEvaluator


def test_python_evaluator_perfect_matches():
    user_code = """
def evaluate(answer, expected):
    return 1.0 if answer == expected else 0.0
"""
    input_data_list = [
        {"answer": "Paris", "expected": "Paris"},
        {"answer": "Berlin", "expected": "Berlin"},
        {"answer": "Madrid", "expected": "Madrid"},
    ]
    evaluator = PythonEvaluator(code=user_code)
    scores = evaluator.run(input_data_list=input_data_list)
    expected_scores = [1.0, 1.0, 1.0]
    for computed, expected in zip(scores, expected_scores):
        assert abs(computed - expected) < 0.01, f"Expected {expected}, got {computed}"


def test_python_evaluator_partial_matches():
    user_code = """
def evaluate(answer, expected):
    return 1.0 if answer == expected else 0.0
"""
    input_data_list = [
        {"answer": "Paris", "expected": "Paris"},
        {"answer": "Berlin", "expected": "Berlin"},
        {"answer": "Madrid", "expected": "Barcelona"},
    ]
    evaluator = PythonEvaluator(code=user_code)
    scores = evaluator.run(input_data_list=input_data_list)
    expected_scores = [1.0, 1.0, 0.0]
    for computed, expected in zip(scores, expected_scores):
        assert abs(computed - expected) < 0.01, f"Expected {expected}, got {computed}"


def test_python_evaluator_empty_strings():
    user_code = """
def evaluate(answer, expected):
    return 1.0 if answer == expected else 0.0
"""
    input_data_list = [
        {"answer": "", "expected": ""},
        {"answer": "New York", "expected": ""},
        {"answer": "", "expected": "Los Angeles"},
    ]
    evaluator = PythonEvaluator(code=user_code)
    scores = evaluator.run(input_data_list=input_data_list)
    expected_scores = [1.0, 0.0, 0.0]
    for computed, expected in zip(scores, expected_scores):
        assert abs(computed - expected) < 0.01, f"Expected {expected}, got {computed}"


def test_python_evaluator_missing_keys():
    user_code = """
def evaluate(answer, expected):
    return 1.0 if answer == expected else 0.0
"""
    # Missing the "expected" key.
    input_data = {"answer": "Paris"}
    evaluator = PythonEvaluator(code=user_code)
    with pytest.raises(ValueError, match="Missing required keys"):
        evaluator.run_single(input_data)


def test_python_evaluator_extra_keys():
    user_code = """
def evaluate(answer, expected):
    return 1.0 if answer == expected else 0.0
"""
    input_data = {"answer": "Paris", "expected": "Paris", "extra": "unexpected"}
    evaluator = PythonEvaluator(code=user_code)
    with pytest.raises(ValueError, match="Unexpected keys provided"):
        evaluator.run_single(input_data)


def test_python_evaluator_default_parameters():
    user_code = """
def evaluate(answer, expected=42):
    return 1.0 if answer == expected else 0.0
"""
    # "expected" is optional.
    input_data = {"answer": 42}
    evaluator = PythonEvaluator(code=user_code)
    score = evaluator.run_single(input_data)
    assert abs(score - 1.0) < 0.01, f"Expected score 1.0, got {score}"


def test_python_evaluator_non_numeric():
    user_code = """
def evaluate(answer, expected):
    return "invalid"
"""
    input_data = {"answer": "Paris", "expected": "Paris"}
    evaluator = PythonEvaluator(code=user_code)
    with pytest.raises(ValueError, match="non-numeric"):
        evaluator.run_single(input_data)


@pytest.mark.parametrize(
    "user_code",
    [
        "x = 1\n",
        "def evaluate_answer(answer):\n    return 1.0\n",
    ],
)
def test_python_evaluator_rejects_code_without_evaluate(user_code):
    with pytest.raises(ValueError):
        PythonEvaluator(code=user_code)


def test_python_evaluator_rejects_code_that_fails_to_compile():
    with pytest.raises(ValueError, match="compilation error"):
        PythonEvaluator(code="def evaluate(answer)\n    return 1.0\n")


def test_python_evaluator_stops_code_past_its_time_limit():
    user_code = """
def evaluate(answer):
    while True:
        pass
"""
    evaluator = PythonEvaluator(code=user_code, timeout_seconds=1)
    started = time.monotonic()
    with pytest.raises(ValueError, match="time limit exceeded"):
        evaluator.run_single({"answer": "Paris"})
    assert time.monotonic() - started < 5


def test_python_evaluator_sleeps_return_at_once():
    # Monty's time limit does not count sleeping, so a real sleep would hold the worker past it.
    user_code = """
import time
def evaluate(answer):
    for _ in range(1000):
        time.sleep(10)
    return 1.0
"""
    evaluator = PythonEvaluator(code=user_code, timeout_seconds=1)
    started = time.monotonic()
    assert evaluator.run_single({"answer": "Paris"}) == 1.0
    assert time.monotonic() - started < 2


def test_python_evaluator_stops_code_past_its_memory_limit():
    user_code = """
def evaluate(answer):
    return len(answer * (10 ** 9))
"""
    evaluator = PythonEvaluator(code=user_code, max_memory_bytes=16 * 1024 * 1024)
    with pytest.raises(ValueError, match="memory limit exceeded"):
        evaluator.run_single({"answer": "Paris"})


def test_python_evaluator_cannot_read_host_environment(monkeypatch):
    monkeypatch.setenv("DYNAMIQ_EVALUATOR_TEST_SECRET", "s3cret")
    user_code = """
import os
def evaluate(answer):
    return float(len(os.getenv("DYNAMIQ_EVALUATOR_TEST_SECRET")))
"""
    evaluator = PythonEvaluator(code=user_code)
    with pytest.raises(ValueError) as excinfo:
        evaluator.run_single({"answer": "Paris"})
    assert "s3cret" not in str(excinfo.value)


def test_python_evaluator_survives_code_that_overflows_a_native_stack():
    # Serializing a deeply nested value segfaulted the host process on pydantic-monty 0.0.16, which ran
    # the code in-process.
    user_code = """
import json
def evaluate(answer):
    nested = []
    for _ in range(200000):
        nested = [nested]
    return float(len(json.dumps(nested)))
"""
    evaluator = PythonEvaluator(code=user_code)
    with pytest.raises(ValueError):
        evaluator.run_single({"answer": "Paris"})
    assert PythonEvaluator(code="def evaluate(answer):\n    return 1.0\n").run_single({"answer": "Paris"}) == 1.0


def test_python_evaluator_runs_each_input_in_a_fresh_interpreter():
    user_code = """
calls = []
def evaluate(answer):
    calls.append(answer)
    return float(len(calls))
"""
    evaluator = PythonEvaluator(code=user_code)
    assert evaluator.run([{"answer": "Paris"}, {"answer": "Berlin"}, {"answer": "Madrid"}]) == [1.0, 1.0, 1.0]


def test_python_evaluator_concurrent_runs_from_threads():
    evaluator = PythonEvaluator(code="def evaluate(a, b):\n    return float(a * b)\n")
    pairs = [(a, b) for a in range(8) for b in range(8)]
    with ThreadPoolExecutor(max_workers=8) as executor:
        scores = list(executor.map(lambda pair: evaluator.run_single({"a": pair[0], "b": pair[1]}), pairs))
    assert scores == [float(a * b) for a, b in pairs]


@pytest.mark.parametrize(
    ("signature", "body", "right", "wrong"),
    [
        pytest.param(
            "answer: str, scores: dict[str, float]",
            "scores[answer]",
            {"answer": "Paris", "scores": {"Paris": 1.0, "Rome": 0.0}},
            {"answer": "Rome", "scores": {"Paris": 1.0, "Rome": 0.0}},
            id="annotation-with-a-comma",
        ),
        pytest.param(
            "answer, bounds=(0, 10)",
            "1.0 if bounds[0] <= answer <= bounds[1] else 0.0",
            {"answer": 10},
            {"answer": 11},
            id="tuple-default",
        ),
        pytest.param(
            "answer, allowed=['yes', 'no']",
            "1.0 if answer in allowed else 0.0",
            {"answer": "no"},
            {"answer": "maybe"},
            id="list-default",
        ),
        pytest.param(
            "answer, closing='), '",
            "1.0 if answer.endswith(closing) else 0.0",
            {"answer": "(a), "},
            {"answer": "(a)"},
            id="string-default-with-a-parenthesis",
        ),
        pytest.param(
            "answer, *, expected, ignore_case=True",
            "1.0 if (answer.lower() == expected.lower() if ignore_case else answer == expected) else 0.0",
            {"answer": "paris", "expected": "Paris"},
            {"answer": "paris", "expected": "Paris", "ignore_case": False},
            id="keyword-only",
        ),
        pytest.param(
            "\n    answer,  # the reply (as text), stripped\n    expected,  # a label = the right answer\n",
            "1.0 if answer == expected else 0.0",
            {"answer": "Paris", "expected": "Paris"},
            {"answer": "Rome", "expected": "Paris"},
            id="comments",
        ),
    ],
)
def test_python_evaluator_reads_the_signature(signature, body, right, wrong):
    evaluator = PythonEvaluator(code=f"def evaluate({signature}) -> float:\n    return {body}\n")

    assert evaluator.run([right, wrong]) == [1.0, 0.0]


def test_python_evaluator_passes_other_keys_to_kwargs():
    user_code = """
def evaluate(answer, **others):
    return 1.0 if answer == others["expected"] else 0.0
"""
    evaluator = PythonEvaluator(code=user_code)
    inputs = [{"answer": "Paris", "expected": "Paris"}, {"answer": "Rome", "expected": "Paris", "topic": "cities"}]
    assert evaluator.run(inputs) == [1.0, 0.0]
    with pytest.raises(ValueError, match=r"Missing required keys: \['answer'\]"):
        evaluator.run_single({"expected": "Paris"})


def test_python_evaluator_names_the_missing_and_unexpected_keys_of_an_annotated_signature():
    user_code = """
def evaluate(answer: str, scores: dict[str, float], *, limit: int, bounds: tuple[int, int] = (0, 10)):
    return scores[answer]
"""
    evaluator = PythonEvaluator(code=user_code)
    with pytest.raises(ValueError, match=r"Missing required keys: \['limit', 'scores'\]"):
        evaluator.run_single({"answer": "Paris"})
    with pytest.raises(ValueError, match=r"Unexpected keys provided: \['float'\]"):
        evaluator.run_single({"answer": "Paris", "scores": {"Paris": 1.0}, "limit": 1, "float": 1.0})


def test_python_evaluator_requires_a_parameter_whose_annotation_contains_an_equals_sign():
    user_code = """
from typing import Literal
def evaluate(answer: Literal["a=1", "b=2"]):
    return 1.0
"""
    evaluator = PythonEvaluator(code=user_code)
    with pytest.raises(ValueError, match=r"Missing required keys: \['answer'\]"):
        evaluator.run_single({})


def test_python_evaluator_rejects_positional_only_parameters():
    with pytest.raises(ValueError, match=r"must not be positional-only: \['answer'\]"):
        PythonEvaluator(code="def evaluate(answer, /, expected):\n    return 1.0\n")


def test_python_evaluator_runs_syntax_that_only_newer_pythons_parse():
    # Monty accepts an f-string that reuses its own quotes; Python 3.11, which may host it, does not.
    user_code = """
def evaluate(scores: dict[str, float]):
    return float(f'{scores['Paris']}')
"""
    assert PythonEvaluator(code=user_code).run_single({"scores": {"Paris": 0.5}}) == 0.5
