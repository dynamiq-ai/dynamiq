from unittest.mock import MagicMock

import pytest

from dynamiq.evaluations.metrics import FactualCorrectnessEvaluator


def test_factual_correctness_evaluator(openai_node):
    answers = [
        (
            "Albert Einstein was a German theoretical physicist. "
            "He developed the theory of relativity and contributed "
            "to quantum mechanics."
        ),
        ("The Eiffel Tower is located in Berlin, Germany. It was constructed in 1889."),
    ]
    contexts = [
        ("Albert Einstein was a German-born theoretical physicist. " "He developed the theory of relativity."),
        ("The Eiffel Tower is located in Paris, France. " "It was constructed in 1887 and opened in 1889."),
    ]

    evaluator = FactualCorrectnessEvaluator(llm=openai_node)

    evaluator._claim_decomposer.run = MagicMock(
        side_effect=[
            # First call (answer claim decomposition for 1st answer)
            {
                "results": [
                    {
                        "claims": [
                            "Albert Einstein was a German theoretical physicist.",
                            "He developed the theory of relativity.",
                            "He contributed to quantum mechanics.",
                        ]
                    }
                ]
            },
            # Second call (context claim decomposition for 1st context)
            {
                "results": [
                    {
                        "claims": [
                            "Albert Einstein was a German-born theoretical physicist.",
                            "He developed the theory of relativity.",
                        ]
                    }
                ]
            },
            # Third call (answer claim decomposition for 2nd answer)
            {
                "results": [
                    {
                        "claims": [
                            "The Eiffel Tower is located in Berlin, Germany.",
                            "It was constructed in 1889.",
                        ]
                    }
                ]
            },
            # Fourth call (context claim decomposition for 2nd context)
            {
                "results": [
                    {
                        "claims": [
                            "The Eiffel Tower is located in Paris, France.",
                            "It was constructed in 1887.",
                            "It opened in 1889.",
                        ]
                    }
                ]
            },
        ]
    )

    evaluator._nli_evaluator.run = MagicMock(
        side_effect=[
            # First call: Verify answer claims (1st answer) against 1st context (precision)
            {
                "results": [
                    {
                        "results": [
                            {
                                "claim": "Albert Einstein was a German theoretical physicist.",
                                "verdict": "1",
                                "reason": "The reference mentions he was a German-born theoretical physicist.",
                            },
                            {
                                "claim": "He developed the theory of relativity.",
                                "verdict": "1",
                                "reason": "This is explicitly mentioned in the reference.",
                            },
                            {
                                "claim": "He contributed to quantum mechanics.",
                                "verdict": "0",
                                "reason": "The reference does not mention quantum mechanics.",
                            },
                        ]
                    }
                ]
            },
            # Second call: Verify context claims (1st context) against 1st answer (recall)
            {
                "results": [
                    {
                        "results": [
                            {
                                "claim": "Albert Einstein was a German-born theoretical physicist.",
                                "verdict": "1",
                                "reason": "The response asserts he was a German theoretical physicist.",
                            },
                            {
                                "claim": "He developed the theory of relativity.",
                                "verdict": "1",
                                "reason": "This is mentioned in the response.",
                            },
                        ]
                    }
                ]
            },
            # Third call: Verify answer claims (2nd answer) against 2nd context (precision)
            {
                "results": [
                    {
                        "results": [
                            {
                                "claim": "The Eiffel Tower is located in Berlin, Germany.",
                                "verdict": "0",
                                "reason": "The reference states it is in Paris, France.",
                            },
                            {
                                "claim": "It was constructed in 1889.",
                                "verdict": "1",
                                "reason": "The reference mentions it opened in 1889.",
                            },
                        ]
                    }
                ]
            },
            # Fourth call: Verify context claims (2nd context) against 2nd answer (recall)
            {
                "results": [
                    {
                        "results": [
                            {
                                "claim": "The Eiffel Tower is located in Paris, France.",
                                "verdict": "0",
                                "reason": "The response states it is in Berlin, Germany.",
                            },
                            {
                                "claim": "It was constructed in 1887.",
                                "verdict": "0",
                                "reason": "The response does not mention the construction start year.",
                            },
                            {
                                "claim": "It opened in 1889.",
                                "verdict": "1",
                                "reason": "The response mentions it was constructed in 1889.",
                            },
                        ]
                    }
                ]
            },
        ]
    )

    run_output = evaluator.run(answers=answers, contexts=contexts, verbose=False)
    correctness_scores = [res.score for res in run_output.results]

    # Expected scores based on the mocked data:
    # For first item: 2 out of 3 answer claims are supported => TP=2, FP=1.
    # For recall: 2 out of 2 context claims are supported => FN=0.
    # F1 = (2*precision*recall)/(precision+recall) = (2*0.667*1)/(0.667+1)=0.8 (approx).
    # For second item: 1 out of 2 answer claims supported => TP=1, FP=1.
    # For recall: 1 out of 3 context claims supported => FN=2.
    # F1 = (2*0.5*0.333)/(0.5+0.333)=0.4 (approx).
    expected_scores = [0.8, 0.4]

    for computed, expected in zip(correctness_scores, expected_scores):
        assert abs(computed - expected) < 0.01, f"Expected {expected}, got {computed}"


def test_factual_correctness_evaluator_with_list_of_lists(openai_node):
    """
    Test that the FactualCorrectnessEvaluator can handle contexts passed as list[list[str]].
    The evaluator should join each sub-list into a single string and proceed as normal.
    """
    answers = [
        (
            "Albert Einstein was a German theoretical physicist. "
            "He developed the theory of relativity and contributed "
            "to quantum mechanics."
        ),
        ("The Eiffel Tower is located in Berlin, Germany. It was constructed in 1889."),
    ]

    contexts = [
        [
            "Albert Einstein was a German-born theoretical physicist.",
            "He developed the theory of relativity.",
        ],
        [
            "The Eiffel Tower is located in Paris, France.",
            "It was constructed in 1887 and opened in 1889.",
        ],
    ]

    evaluator = FactualCorrectnessEvaluator(llm=openai_node)

    evaluator._claim_decomposer.run = MagicMock(
        side_effect=[
            # 1) Decompose claims from first response
            {
                "results": [
                    {
                        "claims": [
                            "Albert Einstein was a German theoretical physicist.",
                            "He developed the theory of relativity.",
                            "He contributed to quantum mechanics.",
                        ]
                    }
                ]
            },
            # 2) Decompose claims from first context (joined from sub-list)
            {
                "results": [
                    {
                        "claims": [
                            "Albert Einstein was a German-born theoretical physicist.",
                            "He developed the theory of relativity.",
                        ]
                    }
                ]
            },
            # 3) Decompose claims from second response
            {
                "results": [
                    {
                        "claims": [
                            "The Eiffel Tower is located in Berlin, Germany.",
                            "It was constructed in 1889.",
                        ]
                    }
                ]
            },
            # 4) Decompose claims from second context (joined from sub-list)
            {
                "results": [
                    {
                        "claims": [
                            "The Eiffel Tower is located in Paris, France.",
                            "It was constructed in 1887.",
                            "It opened in 1889.",
                        ]
                    }
                ]
            },
        ]
    )

    evaluator._nli_evaluator.run = MagicMock(
        side_effect=[
            # 1) Verify first response claims against first context (precision)
            {
                "results": [
                    {
                        "results": [
                            {
                                "claim": "Albert Einstein was a German theoretical physicist.",
                                "verdict": "1",
                                "reason": "Reference mentions he was German-born.",
                            },
                            {
                                "claim": "He developed the theory of relativity.",
                                "verdict": "1",
                                "reason": "Explicitly mentioned in the reference text.",
                            },
                            {
                                "claim": "He contributed to quantum mechanics.",
                                "verdict": "0",
                                "reason": "Reference does not mention quantum mechanics.",
                            },
                        ]
                    }
                ]
            },
            # 2) Verify first context claims against first response (recall)
            {
                "results": [
                    {
                        "results": [
                            {
                                "claim": "Albert Einstein was a German-born theoretical physicist.",
                                "verdict": "1",
                                "reason": "Response states 'German theoretical physicist'.",
                            },
                            {
                                "claim": "He developed the theory of relativity.",
                                "verdict": "1",
                                "reason": "Mentioned in the response.",
                            },
                        ]
                    }
                ]
            },
            # 3) Verify second response claims against second context (precision)
            {
                "results": [
                    {
                        "results": [
                            {
                                "claim": "The Eiffel Tower is located in Berlin, Germany.",
                                "verdict": "0",
                                "reason": "Reference states it's in Paris, France.",
                            },
                            {
                                "claim": "It was constructed in 1889.",
                                "verdict": "1",
                                "reason": "Reference mentions it opened in 1889.",
                            },
                        ]
                    }
                ]
            },
            # 4) Verify second context claims against second response (recall)
            {
                "results": [
                    {
                        "results": [
                            {
                                "claim": "The Eiffel Tower is located in Paris, France.",
                                "verdict": "0",
                                "reason": "Response states Berlin, Germany.",
                            },
                            {
                                "claim": "It was constructed in 1887.",
                                "verdict": "0",
                                "reason": "Response does not mention 1887.",
                            },
                            {
                                "claim": "It opened in 1889.",
                                "verdict": "1",
                                "reason": "Response says it was constructed in 1889.",
                            },
                        ]
                    }
                ]
            },
        ]
    )

    run_output = evaluator.run(answers=answers, contexts=contexts, verbose=False)
    correctness_scores = [res.score for res in run_output.results]

    # The same scores as with list[str] contexts.
    expected_scores = [0.8, 0.4]

    for computed, expected in zip(correctness_scores, expected_scores):
        assert abs(computed - expected) < 0.01, f"Expected {expected}, got {computed}"


def test_factual_correctness_counts_answer_claims_without_a_verdict_as_unsupported(openai_node):
    evaluator = FactualCorrectnessEvaluator(llm=openai_node, mode="precision")
    evaluator._claim_decomposer.run = MagicMock(
        side_effect=[{"results": [{"claims": ["A.", "B.", "C."]}]}, {"results": [{"claims": ["A."]}]}]
    )
    # One verdict is missing its value and the judge returned nothing for the third claim.
    evaluator._nli_evaluator.run = MagicMock(
        return_value={
            "results": [
                {"results": [{"claim": "A.", "verdict": "1", "reason": "Stated."}, {"claim": "B.", "reason": "?"}]}
            ]
        }
    )

    run_output = evaluator.run(answers=["A. B. C."], contexts=["A."], verbose=False)

    assert abs(run_output.results[0].score - 1 / 3) < 0.01


def _verdicts(*values):
    return {"results": [{"results": [{"claim": f"C{i}.", "verdict": v, "reason": "."} for i, v in enumerate(values)]}]}


def test_factual_correctness_recall_is_the_share_of_context_claims_covered(openai_node):
    evaluator = FactualCorrectnessEvaluator(llm=openai_node, mode="recall")
    evaluator._claim_decomposer.run = MagicMock(
        side_effect=[
            {"results": [{"claims": ["A.", "A again.", "A once more."]}]},
            {"results": [{"claims": ["A.", "B."]}]},
        ]
    )
    # All three answer claims are supported, but the answer covers only one of the two context claims.
    evaluator._nli_evaluator.run = MagicMock(side_effect=[_verdicts("1", "1", "1"), _verdicts("1", "0")])

    run_output = evaluator.run(answers=["A. A again. A once more."], contexts=["A. B."], verbose=False)

    assert run_output.results[0].score == 0.5


def test_factual_correctness_f1_uses_context_claim_recall(openai_node):
    evaluator = FactualCorrectnessEvaluator(llm=openai_node, mode="f1", beta=1.0)
    evaluator._claim_decomposer.run = MagicMock(
        side_effect=[
            {"results": [{"claims": ["A.", "A again.", "A once more."]}]},
            {"results": [{"claims": ["A.", "B."]}]},
        ]
    )
    evaluator._nli_evaluator.run = MagicMock(side_effect=[_verdicts("1", "1", "1"), _verdicts("1", "0")])

    run_output = evaluator.run(answers=["A. A again. A once more."], contexts=["A. B."], verbose=False)

    # Precision 1.0 and recall 0.5.
    assert run_output.results[0].score == 0.67


def test_factual_correctness_counts_context_claims_without_verdicts_as_not_covered(openai_node):
    evaluator = FactualCorrectnessEvaluator(llm=openai_node, mode="recall")
    evaluator._claim_decomposer.run = MagicMock(
        side_effect=[{"results": [{"claims": ["A."]}]}, {"results": [{"claims": ["A.", "B."]}]}]
    )
    evaluator._nli_evaluator.run = MagicMock(side_effect=[_verdicts("1"), {"results": []}])

    run_output = evaluator.run(answers=["A."], contexts=["A. B."], verbose=False)

    assert run_output.results[0].score == 0.0


def _score_with_mode(openai_node, evaluator_mode=None, run_mode=None, single_mode=None, beta=1.0):
    evaluator_kwargs = {"llm": openai_node, "beta": beta}
    if evaluator_mode is not None:
        evaluator_kwargs["mode"] = evaluator_mode
    evaluator = FactualCorrectnessEvaluator(**evaluator_kwargs)
    evaluator._claim_decomposer.run = MagicMock(
        side_effect=[
            {"results": [{"claims": ["A.", "X."]}]},
            {"results": [{"claims": ["A.", "B.", "C.", "D."]}]},
        ]
    )
    # One of the two answer claims is supported, and the answer covers one of the four context claims.
    evaluator._nli_evaluator.run = MagicMock(side_effect=[_verdicts("1", "0"), _verdicts("1", "0", "0", "0")])
    if single_mode is not None:
        return evaluator.run_single(answer="A. X.", context="A. B. C. D.", mode=single_mode).score
    return evaluator.run(answers=["A. X."], contexts=["A. B. C. D."], mode=run_mode).results[0].score


@pytest.mark.parametrize(
    "mode, expected_score",
    [
        ("precision", 0.5),
        ("PRECISION", 0.5),
        ("Precision", 0.5),
        ("recall", 0.25),
        ("Recall", 0.25),
        (" recall ", 0.25),
        ("f1", 0.33),
        ("F1", 0.33),
    ],
)
def test_factual_correctness_reads_the_mode_in_any_letter_case(openai_node, mode, expected_score):
    # Precision 1/2, recall 1/4, F1 2 * 0.5 * 0.25 / 0.75 = 1/3.
    assert _score_with_mode(openai_node, evaluator_mode=mode) == expected_score
    assert _score_with_mode(openai_node, run_mode=mode) == expected_score
    assert _score_with_mode(openai_node, single_mode=mode) == expected_score


def test_factual_correctness_mode_passed_to_run_overrides_the_evaluator_mode(openai_node):
    assert _score_with_mode(openai_node, evaluator_mode="recall", run_mode="PRECISION") == 0.5
    assert _score_with_mode(openai_node, evaluator_mode="precision", single_mode="Recall") == 0.25


def test_factual_correctness_f1_mode_uses_beta(openai_node):
    # F2 = 5 * 0.5 * 0.25 / (4 * 0.5 + 0.25) = 0.625 / 2.25.
    assert _score_with_mode(openai_node, evaluator_mode="F1", beta=2.0) == 0.28


@pytest.mark.parametrize("mode", ["precison", "accuracy", "f2", ""])
def test_factual_correctness_rejects_an_unknown_mode(openai_node, mode):
    with pytest.raises(ValueError, match="Unknown factual correctness mode"):
        FactualCorrectnessEvaluator(llm=openai_node, mode=mode)
    evaluator = FactualCorrectnessEvaluator(llm=openai_node)
    # The mode is checked before any call to the judge.
    evaluator._claim_decomposer.run = MagicMock(side_effect=AssertionError("the judge was called"))
    evaluator._nli_evaluator.run = MagicMock(side_effect=AssertionError("the judge was called"))
    with pytest.raises(ValueError, match="Unknown factual correctness mode"):
        evaluator.run(answers=["A."], contexts=["A."], mode=mode)
    with pytest.raises(ValueError, match="Unknown factual correctness mode"):
        evaluator.run_single(answer="A.", context="A.", mode=mode)


def test_factual_correctness_reads_a_mode_assigned_after_construction(openai_node):
    evaluator = FactualCorrectnessEvaluator(llm=openai_node)
    evaluator.mode = "Recall"
    evaluator._claim_decomposer.run = MagicMock(
        side_effect=[{"results": [{"claims": ["A.", "X."]}]}, {"results": [{"claims": ["A.", "B.", "C.", "D."]}]}]
    )
    evaluator._nli_evaluator.run = MagicMock(side_effect=[_verdicts("1", "0"), _verdicts("1", "0", "0", "0")])

    assert evaluator.run_single(answer="A. X.", context="A. B. C. D.").score == 0.25
