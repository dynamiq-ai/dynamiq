from unittest.mock import patch

import pytest

from dynamiq.connections import OpenAI as OpenAIConnection
from dynamiq.evaluations.metrics.context_precision import ContextPrecisionInput
from dynamiq.evaluations.metrics.factual_correctness import (
    FactualCorrectnessEvaluator,
    FactualCorrectnessMode,
)
from dynamiq.nodes.llms import OpenAI


def test_context_precision_input_accepts_empty_batch():
    """Empty contexts_list must stay [] instead of normalizing to [[]]."""
    data = ContextPrecisionInput(questions=[], answers=[], contexts_list=[])
    assert data.questions == []
    assert data.answers == []
    assert data.contexts_list == []


def test_context_precision_input_still_normalizes_single_context_list():
    data = ContextPrecisionInput(
        questions=["q1"],
        answers=["a1"],
        contexts_list=["ctx1", "ctx2"],
    )
    assert data.contexts_list == [["ctx1", "ctx2"]]


def test_factual_correctness_respects_explicit_zero_beta():
    """Passing beta=0.0 must compute F0 (precision), not fall back to self.beta."""
    llm = OpenAI(connection=OpenAIConnection(api_key="test"), model="gpt-4o-mini")
    evaluator = FactualCorrectnessEvaluator(
        llm=llm, mode=FactualCorrectnessMode.F1, beta=1.0
    )

    with (
        patch.object(
            FactualCorrectnessEvaluator,
            "decompose_claims",
            side_effect=[
                [["claim1", "claim2"]],  # answer claims -> P = 0.5
                [["ctx1", "ctx2", "ctx3", "ctx4"]],  # context claims -> R = 1.0
            ],
        ),
        patch.object(
            FactualCorrectnessEvaluator,
            "verify_claims",
            side_effect=[
                [[1, 0]],  # precision verdicts -> P = 0.5
                [[1, 1, 1, 1]],  # recall verdicts -> R = 1.0
            ],
        ),
    ):
        result = evaluator.run_single(answer="a", context="c", beta=0.0)
        assert result.score == pytest.approx(0.5)

    # Also verify batch run() forwards beta=0.0 without falling back to self.beta
    with (
        patch.object(
            FactualCorrectnessEvaluator,
            "decompose_claims",
            side_effect=[
                [["claim1", "claim2"]],
                [["ctx1", "ctx2", "ctx3", "ctx4"]],
            ],
        ),
        patch.object(
            FactualCorrectnessEvaluator,
            "verify_claims",
            side_effect=[
                [[1, 0]],
                [[1, 1, 1, 1]],
            ],
        ),
    ):
        batch = evaluator.run(answers=["a"], contexts=["c"], beta=0.0)
        assert batch.results[0].score == pytest.approx(0.5)


def test_fbeta_from_rates_zero_beta_returns_precision():
    assert FactualCorrectnessEvaluator._fbeta_from_rates(
        0.8, 0.0, 0.0
    ) == pytest.approx(0.8)
    assert FactualCorrectnessEvaluator._fbeta_from_rates(
        0.5, 1.0, 0.0
    ) == pytest.approx(0.5)
