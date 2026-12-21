import re
from typing import Callable

from pydantic import BaseModel, PrivateAttr, model_validator
from sacrebleu import corpus_bleu

from dynamiq.evaluations import BaseEvaluator


class RunInput(BaseModel):
    """
    Input model for batch BLEU score evaluation.

    Attributes:
        ground_truth_answers (list[str]): List of reference strings.
        answers (list[str]): List of candidate response strings.
    """
    ground_truth_answers: list[str]
    answers: list[str]

    @model_validator(mode="after")
    def check_equal_length(self) -> "RunInput":
        """
        Validate that the number of ground truth answers matches the number of answers.

        Raises:
            ValueError: If the lengths differ.

        Returns:
            RunInput: The validated instance.
        """
        if len(self.ground_truth_answers) != len(self.answers):
            raise ValueError("The number of ground truth answers must equal the number of answers.")
        return self


class RunOutput(BaseModel):
    """
    Output model for batch BLEU score evaluation.

    Attributes:
        scores (list[float]): List of computed BLEU scores.
    """

    scores: list[float]


class RunSingleInput(BaseModel):
    """
    Single-run input model for BLEU score evaluation.

    Attributes:
        ground_truth_answer (str): The reference answer.
        answer (str): The candidate answer.
    """

    ground_truth_answer: str
    answer: str


class RunSingleOutput(BaseModel):
    """
    Single-run output model for BLEU score evaluation.

    Attributes:
        score (float): The computed BLEU score.
    """

    score: float


class BleuScoreEvaluator(BaseEvaluator):
    """
    Evaluates BLEU scores using the sacrebleu library.

    Attributes:
        name (str): Name of the metric. Defaults to "BleuScore".
    """
    name: str = "BleuScore"

    _corpus_bleu: Callable = PrivateAttr()

    def __init__(self, **data):
        """
        Initialize the BleuScoreEvaluator and load the sacrebleu corpus_bleu function.
        """
        super().__init__(**data)
        self._initialize_bleu()

    def _initialize_bleu(self) -> None:
        """Initialize the corpus_bleu function from the sacrebleu library."""
        self._corpus_bleu = corpus_bleu

    def run_single(self, ground_truth_answer: str, answer: str) -> float:
        """
        Compute the BLEU score for a single pair of ground truth (reference) and answer.

        Punctuation is removed, then the whole answer is scored as one segment against the whole
        ground truth. An answer shorter than four words is scored on the n-grams it has, so an
        identical one-word answer scores 1.0. If either text has no words, the score is 0.0.

        Args:
            ground_truth_answer (str): The reference answer.
            answer (str): The candidate answer.

        Returns:
            float: The computed BLEU score (as a fraction, e.g., 0.75 for 75%).
        """
        single_input = RunSingleInput(ground_truth_answer=ground_truth_answer, answer=answer)

        reference = self._remove_punctuation(single_input.ground_truth_answer)
        hypothesis = self._remove_punctuation(single_input.answer)

        # sacrebleu returns a percentage.
        bleu_result = self._corpus_bleu([hypothesis], [[reference]], use_effective_order=True).score / 100.0
        score = round(float(bleu_result), 2)

        output = RunSingleOutput(score=score)
        return output.score

    def _remove_punctuation(self, text: str) -> str:
        """
        Remove all punctuation from a text.

        Args:
            text (str): The text to clean.

        Returns:
            str: The text without punctuation.
        """
        return re.sub(r"[^\w\s]", "", text).strip()

    def run(self, ground_truth_answers: list[str], answers: list[str]) -> list[float]:
        """
        Compute BLEU scores for each ground_truth_answer/answer pair in batch.

        Args:
            ground_truth_answers (list[str]): List of reference answers.
            answers (list[str]): List of candidate answers.

        Returns:
            list[float]: List of computed BLEU scores.
        """
        input_data = RunInput(ground_truth_answers=ground_truth_answers, answers=answers)
        scores = []

        for gt, ans in zip(input_data.ground_truth_answers, input_data.answers):
            score = self.run_single(ground_truth_answer=gt, answer=ans)
            scores.append(score)

        output_data = RunOutput(scores=scores)
        return output_data.scores
