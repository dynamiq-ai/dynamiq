import pytest

from dynamiq.evaluations.metrics import BleuScoreEvaluator


def test_bleu_score_evaluator():
    """
    Test the BleuScoreEvaluator to ensure it correctly computes BLEU scores between
    ground truth answers and answers.
    """
    ground_truth_answers = [
        "The cat sits on the mat.",
        "A quick brown fox jumps over the lazy dog.",
        "Python is a versatile programming language used in various domains.",
    ]
    answers = [
        "The cat sits on the mat.",  # Perfect match
        "A fast brown fox leaps over the lazy dog.",  # Slight variation
        "Python is a powerful programming language used across many fields.",  # Slight variation
    ]

    bleu_evaluator = BleuScoreEvaluator()

    bleu_scores = bleu_evaluator.run(ground_truth_answers=ground_truth_answers, answers=answers)

    expected_scores = [1.0, 0.37, 0.26]
    for computed, expected in zip(bleu_scores, expected_scores):
        assert abs(computed - expected) < 0.01, f"Expected {expected}, got {computed}"


CAT = "The cat sat on the mat today."
REVENUE = "Revenue grew ten percent in March."
INVENTED = "Purple elephants never sign any contracts here."


@pytest.mark.parametrize(
    ("ground_truth_answer", "answer", "expected"),
    [
        pytest.param(f"{CAT} {REVENUE}", f"{CAT} {REVENUE}", 1.0, id="identical"),
        # Matches: 7 of 14 words, 6 of 13 bigrams, 5 of 12 trigrams, 4 of 11 4-grams.
        pytest.param(f"{CAT} {REVENUE}", f"{CAT} {INVENTED}", 0.43, id="second-sentence-invented"),
        pytest.param(CAT, f"{CAT} {INVENTED}", 0.43, id="extra-sentence-invented"),
        # Every n-gram matches, times the brevity penalty exp(1 - 13 / 7).
        pytest.param(f"{CAT} {REVENUE}", CAT, 0.42, id="second-sentence-missing"),
        # Matches: 6 of 13 words, 5 of 12 bigrams, 4 of 11 trigrams, 3 of 10 4-grams.
        pytest.param(f"{CAT} {REVENUE}", f"{INVENTED} {REVENUE}", 0.38, id="first-sentence-wrong"),
        # Matches: 13 of 13 words, 11 of 12 bigrams, 9 of 11 trigrams, 7 of 10 4-grams.
        pytest.param(f"{CAT} {REVENUE}", f"{REVENUE} {CAT}", 0.85, id="sentences-swapped"),
        # Matches: 7 of 8 words, 6 of 7 bigrams, 5 of 6 trigrams, 4 of 5 4-grams.
        pytest.param(f"Yes. {CAT}", f"No. {CAT}", 0.84, id="one-word-sentence-wrong"),
    ],
)
def test_bleu_scores_whole_text(ground_truth_answer, answer, expected):
    assert BleuScoreEvaluator().run_single(ground_truth_answer, answer) == expected


@pytest.mark.parametrize(
    ("ground_truth_answer", "answer", "expected"),
    [
        pytest.param("Paris.", "Paris.", 1.0, id="one-word-right"),
        pytest.param("Paris.", "London.", 0.0, id="one-word-wrong"),
        pytest.param("It is Paris.", "It is Paris.", 1.0, id="three-words-right"),
        # The one word matches, times the brevity penalty exp(1 - 4 / 1).
        pytest.param("The capital is Paris.", "Paris.", 0.05, id="one-word-of-a-sentence"),
        # 1 of 4 words; no longer n-gram matches, so they are smoothed to 1/6, 1/8 and 1/8.
        pytest.param("Paris.", "The capital is Paris.", 0.16, id="sentence-for-one-word"),
        pytest.param(CAT, "", 0.0, id="empty-answer"),
        pytest.param(CAT, "?!", 0.0, id="punctuation-only-answer"),
        pytest.param("", CAT, 0.0, id="empty-ground-truth"),
        pytest.param("", "", 0.0, id="both-empty"),
    ],
)
def test_bleu_scores_short_and_empty_text(ground_truth_answer, answer, expected):
    assert BleuScoreEvaluator().run_single(ground_truth_answer, answer) == expected


def test_bleu_batch_scores_rows_around_an_empty_answer():
    scores = BleuScoreEvaluator().run(
        ground_truth_answers=[CAT, CAT, "Paris.", REVENUE], answers=[CAT, "", "Paris.", REVENUE]
    )

    assert scores == [1.0, 0.0, 1.0, 1.0]
