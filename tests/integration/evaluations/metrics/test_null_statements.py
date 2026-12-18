import pytest

from dynamiq.evaluations.metrics import AnswerCorrectnessEvaluator, FactualCorrectnessEvaluator, FaithfulnessEvaluator


def _verdicts(*values):
    return {"results": [{"claim": f"claim {i}", "verdict": value, "reason": ""} for i, value in enumerate(values)]}


def test_factual_correctness_reads_null_context_claims_as_no_claims(openai_node, llm_replies):
    completion = llm_replies({"claims": ["A.", "X."]}, {"claims": None}, _verdicts(1, 0))

    result = FactualCorrectnessEvaluator(llm=openai_node, mode="precision").run_single(answer="A. X.", context="")

    # One of the two answer claims is supported by the context.
    assert result.score == 0.5
    assert completion.call_count == 3


@pytest.mark.parametrize("answer_claims", [None, []])
def test_factual_correctness_reads_null_answer_claims_like_an_empty_list(openai_node, llm_replies, answer_claims):
    llm_replies({"claims": answer_claims}, {"claims": ["A.", "B."]}, {"results": []}, _verdicts(0, 0))

    result = FactualCorrectnessEvaluator(llm=openai_node).run_single(answer="", context="A. B.")

    assert result.score == 0.0
    assert "FP (unsupported): 0" in result.reasoning
    assert "FN (not supported): 2" in result.reasoning


def test_factual_correctness_keeps_other_samples_when_one_has_null_claims(openai_node, llm_replies):
    llm_replies(
        {"claims": None},
        {"claims": ["A."]},
        {"results": []},
        _verdicts(0),
        {"claims": ["A.", "B."]},
        {"claims": ["A.", "B.", "C.", "D."]},
        _verdicts(1, 1),
        _verdicts(1, 1, 0, 0),
    )

    result = FactualCorrectnessEvaluator(llm=openai_node).run(answers=["", "A. B."], contexts=["A.", "A. B. C. D."])

    # Second sample: precision 2/2, recall 2/4, so F1 is 2 * 1 * 0.5 / 1.5.
    assert [item.score for item in result.results] == [0.0, 0.67]
    assert "FP (unsupported): 0" in result.results[0].reasoning


def test_faithfulness_reads_null_statements_as_no_statements(openai_node, llm_replies):
    statements = ["The Eiffel Tower is in Paris.", "The Eiffel Tower is made of gold."]
    completion = llm_replies(
        {"statements": None},
        {"results": []},
        {"statements": statements},
        {
            "results": [
                {"statement": statements[0], "verdict": 1, "reason": "The context says so."},
                {"statement": statements[1], "verdict": 0, "reason": "The context says wrought iron."},
            ]
        },
    )

    result = FaithfulnessEvaluator(llm=openai_node).run(
        questions=["Tell me about the Eiffel Tower."] * 2,
        answers=["", "The Eiffel Tower is in Paris and is made of gold."],
        contexts=["The Eiffel Tower is a wrought-iron tower in Paris."] * 2,
    )

    assert [item.score for item in result.results] == [0.0, 0.5]
    assert "Faithful Statements = 0 out of 0" in result.results[0].reasoning
    assert completion.call_count == 4


def test_answer_correctness_reads_null_statements_as_no_statements(openai_node, llm_replies):
    match = {"match": True, "reasoning": "Both name Berlin."}
    completion = llm_replies(
        {"statements": None},
        {"statements": ["Berlin is the capital of Germany."]},
        {"match": False, "reasoning": "The answer states nothing."},
        {"statements": ["Berlin is the capital of Germany."]},
        {"statements": ["Berlin is the capital of Germany."]},
        match,
        match,
    )

    result = AnswerCorrectnessEvaluator(llm=openai_node).run(
        questions=["What is the capital of Germany?"] * 2,
        answers=["", "Berlin is the capital of Germany."],
        ground_truth_answers=["Berlin is the capital of Germany."] * 2,
    )

    # The empty answer has no statements to classify, so only its ground truth statement is checked.
    assert [item.score for item in result.results] == [0.0, 1.0]
    assert "FN (missing) = 1 " in result.results[0].reasoning
    assert completion.call_count == 7


def test_factual_correctness_reads_null_verdicts_for_answer_claims_as_unsupported(openai_node, llm_replies):
    completion = llm_replies({"claims": ["A.", "X."]}, {"claims": ["A.", "B."]}, {"results": None}, _verdicts(1, 0))

    result = FactualCorrectnessEvaluator(llm=openai_node, mode="recall").run_single(answer="A. X.", context="A. B.")

    # The answer covers one of the two context claims; the answer claims without a verdict count as unsupported.
    assert result.score == 0.5
    assert "FP (unsupported): 2" in result.reasoning
    assert completion.call_count == 4


@pytest.mark.parametrize("context_verdicts", [None, []])
def test_factual_correctness_reads_null_verdicts_for_context_claims_as_not_covered(
    openai_node, llm_replies, context_verdicts
):
    llm_replies({"claims": ["A."]}, {"claims": ["A.", "B."]}, _verdicts(1), {"results": context_verdicts})

    result = FactualCorrectnessEvaluator(llm=openai_node).run_single(answer="A.", context="A. B.")

    # Precision is 1/1 and recall 0/2, so F1 is 0.
    assert result.score == 0.0
    assert "TP (supported): 1" in result.reasoning
    assert "FN (not supported): 2" in result.reasoning


@pytest.mark.parametrize("first_verdicts", [None, []])
def test_faithfulness_reads_null_verdicts_as_unfaithful(openai_node, llm_replies, first_verdicts):
    statements = ["The Eiffel Tower is in Paris.", "The Eiffel Tower is made of gold."]
    completion = llm_replies(
        {"statements": statements},
        {"results": first_verdicts},
        {"statements": statements},
        {
            "results": [
                {"statement": statements[0], "verdict": 1, "reason": "The context says so."},
                {"statement": statements[1], "verdict": 0, "reason": "The context says wrought iron."},
            ]
        },
    )

    result = FaithfulnessEvaluator(llm=openai_node).run(
        questions=["Tell me about the Eiffel Tower."] * 2,
        answers=["The Eiffel Tower is in Paris and is made of gold."] * 2,
        contexts=["The Eiffel Tower is a wrought-iron tower in Paris."] * 2,
    )

    assert [item.score for item in result.results] == [0.0, 0.5]
    assert "Faithful Statements = 0 out of 2" in result.results[0].reasoning
    assert completion.call_count == 4
