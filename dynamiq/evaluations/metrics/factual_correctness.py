from enum import Enum
from typing import Any

from pydantic import BaseModel, PrivateAttr, field_validator, model_validator

from dynamiq.evaluations import BaseEvaluator
from dynamiq.evaluations.llm_evaluator import LLMEvaluator
from dynamiq.evaluations.metrics.utils import parse_binary_verdict
from dynamiq.nodes.llms import BaseLLM
from dynamiq.utils.logger import logger


class FactualCorrectnessMode(str, Enum):
    """
    Score that FactualCorrectnessEvaluator reports.
    """

    PRECISION = "precision"
    RECALL = "recall"
    F1 = "f1"


def parse_factual_correctness_mode(value: Any) -> FactualCorrectnessMode:
    """
    Read an evaluation mode in any letter case, such as "precision", "PRECISION" or "F1".

    Raises:
        ValueError: If the value names no mode, so a misspelled mode cannot silently score as F1.
    """
    normalized = value.strip().lower() if isinstance(value, str) else value
    try:
        return FactualCorrectnessMode(normalized)
    except ValueError:
        allowed = ", ".join(repr(mode.value) for mode in FactualCorrectnessMode)
        raise ValueError(f"Unknown factual correctness mode {value!r}; expected one of {allowed}.") from None


class DecomposeClaimsInput(BaseModel):
    """
    Input model for decomposing texts into claims.

    Attributes:
        texts (list[str]): List of texts to decompose.
    """
    texts: list[str]


class DecomposeClaimsOutput(BaseModel):
    """
    Output model for claim decomposition.

    Attributes:
        claims_list (list[list[str]]): List of lists of claims.
    """
    claims_list: list[list[str]]


class VerifyClaimsInput(BaseModel):
    """
    Input model for verifying claims against premises.

    Attributes:
        premises (list[str]): List of premises.
        claims_list (list[list[str]]): List of lists of claims.
    """
    premises: list[str]
    claims_list: list[list[str]]


class VerifyClaimsOutput(BaseModel):
    """
    Output model for claim verification.

    Attributes:
        verdicts_list (list[list[int]]): List of lists of verdicts (0 or 1).
    """
    verdicts_list: list[list[int]]


class RunInput(BaseModel):
    """
    Input model for running factual correctness evaluation.

    Attributes:
        answers (list[str]): List of response texts.
        contexts (list[str] | list[list[str]]): List of reference texts, or list of lists of
            reference texts.
        mode (str | None): Evaluation mode ('precision', 'recall', or 'f1').
        beta (float | None): Beta value for F-beta score.
        verbose (bool): Flag to enable verbose logging.
    """
    answers: list[str]
    contexts: list[str] | list[list[str]]
    mode: str | None = None
    beta: float | None = None
    verbose: bool = False

    @field_validator("contexts", mode="before")
    def unify_contexts(cls, value):
        """
        Allow contexts to be either list[str] or list[list[str]]. If list[list[str]],
        each sub-list is joined into one string. Otherwise, leave as-is.
        """
        if not isinstance(value, list):
            raise ValueError("contexts must be a list of strings or a list of lists of strings.")
        if all(isinstance(item, list) and all(isinstance(element, str) for element in item) for item in value):
            return [" ".join(sublist) for sublist in value]
        if all(isinstance(item, str) for item in value):
            return value
        raise ValueError("contexts must be either a list of strings or a list of lists of strings.")

    @model_validator(mode="after")
    def check_equal_length(self):
        """
        Confirm that answers and contexts have the same length.
        """
        if len(self.answers) != len(self.contexts):
            raise ValueError("answers and contexts must have the same length.")
        return self


class FactualCorrectnessRunResult(BaseModel):
    """
    Result model for factual correctness evaluation.

    Attributes:
        score (float): The computed factual correctness score.
        reasoning (str): Detailed reasoning explaining the evaluation.
    """
    score: float
    reasoning: str


class RunOutput(BaseModel):
    """
    Output model for factual correctness evaluation.

    Attributes:
        results (list[FactualCorrectnessRunResult]): List of results with score and reasoning.
    """
    results: list[FactualCorrectnessRunResult]


class FactualCorrectnessEvaluator(BaseEvaluator):
    """
    Evaluator class for factual correctness metric.

    Pipeline:
      1) Claim Decomposition: The answer and context are decomposed into standalone,
         verifiable claims.
      2) Claim Verification: The answer claims are verified against the context to compute
         precision (TP vs. FP). Optionally, context claims are verified against answer for
         recall (FN).
      3) Score Computation: Depending on mode, evaluate precision, recall, or F-beta score.
      4) Detailed Reasoning: Generates a user-friendly explanation describing each step,
         including claim lists, TP, FP, FN, and metric computations with emojis.

    Attributes:
        llm (BaseLLM): The language model to use for evaluation.
        mode (FactualCorrectnessMode): Evaluation mode ('precision', 'recall', or 'f1'), in any letter case.
        beta (float): Beta value for F-beta score.
        atomicity (str): Level of atomicity ('low' or 'high').
        coverage (str): Level of coverage ('low' or 'high').
    """
    name: str = "FactualCorrectness"
    llm: BaseLLM
    mode: FactualCorrectnessMode = FactualCorrectnessMode.F1
    beta: float = 1.0
    atomicity: str = "low"
    coverage: str = "low"

    _claim_decomposer: LLMEvaluator = PrivateAttr()
    _nli_evaluator: LLMEvaluator = PrivateAttr()

    @field_validator("mode", mode="before")
    @classmethod
    def parse_mode(cls, value):
        return parse_factual_correctness_mode(value)

    def __init__(self, **data):
        super().__init__(**data)
        self._initialize_evaluators()

    def _initialize_evaluators(self):
        decomposition_instructions = (
            "Decompose the 'Input Text' into standalone factual claims.\n"
            "- Each claim should be a simple, verifiable statement.\n"
            "- Do not include personal opinions or interpretations.\n"
            "- Output a JSON object with key 'claims' containing the list of claims.\n"
            "- Ensure your response is valid JSON, using double quotes for all strings."
        )
        self._claim_decomposer = LLMEvaluator(
            instructions=decomposition_instructions.strip(),
            inputs=[{"name": "input_text", "type": list[str]}],
            outputs=[{"name": "claims", "type": list[str]}],
            examples=[
                {
                    "inputs": {
                        "input_text": [
                            "Albert Einstein was a German theoretical physicist. "
                            "He developed the theory of relativity and contributed "
                            "to quantum mechanics."
                        ]
                    },
                    "outputs": {
                        "claims": [
                            "Albert Einstein was a German theoretical physicist.",
                            "Albert Einstein developed the theory of relativity.",
                            "Albert Einstein contributed to quantum mechanics.",
                        ]
                    },
                },
            ],
            llm=self.llm,
        )

        nli_instructions = (
            "For each 'Claim', determine if it is supported by the 'Premise'.\n"
            "- Return 'verdict': 1 for supported, 0 for unsupported claims.\n"
            "- Provide a brief 'reason' for each verdict.\n"
            "- Output a JSON object with key 'results' containing a list of verdicts.\n"
            "- Each item should have keys 'claim', 'verdict', and 'reason'.\n"
            "- Ensure your response is valid JSON, using double quotes for all strings."
        )
        self._nli_evaluator = LLMEvaluator(
            instructions=nli_instructions.strip(),
            inputs=[
                {"name": "premise", "type": list[str]},
                {"name": "claims", "type": list[list[str]]},
            ],
            outputs=[{"name": "results", "type": list[dict[str, Any]]}],
            examples=[
                {
                    "inputs": {
                        "premise": [
                            "Albert Einstein was a German-born theoretical physicist. "
                            "He developed the theory of relativity."
                        ],
                        "claims": [
                            [
                                "Albert Einstein was a German theoretical physicist.",
                                "Albert Einstein developed the theory of relativity.",
                                "Albert Einstein contributed to quantum mechanics.",
                            ]
                        ],
                    },
                    "outputs": {
                        "results": [
                            {
                                "claim": "Albert Einstein was a German theoretical physicist.",
                                "verdict": 1,
                                "reason": "The premise states he was a German-born theoretical physicist.",
                            },
                            {
                                "claim": "Albert Einstein developed the theory of relativity.",
                                "verdict": 1,
                                "reason": "This is explicitly mentioned in the premise.",
                            },
                            {
                                "claim": "Albert Einstein contributed to quantum mechanics.",
                                "verdict": 0,
                                "reason": "The premise does not mention contributions to quantum mechanics.",
                            },
                        ]
                    },
                },
            ],
            llm=self.llm,
        )

    def decompose_claims(self, texts: list[str]) -> list[list[str]]:
        """
        Decompose each text into claims.

        Args:
            texts (list[str]): List of texts to decompose.

        Returns:
            list[list[str]]: List of lists of claims.
        """
        input_data = DecomposeClaimsInput(texts=texts)
        results = self._claim_decomposer.run(input_text=input_data.texts)
        claims_list = []
        for result in results["results"]:
            claims = result.get("claims")
            if claims is None:
                # A judge that finds no claims may answer null instead of an empty list.
                claims_list.append([])
            elif isinstance(claims, list):
                claims_list.append(claims)
            else:
                claims_list.append([claims])
        output_data = DecomposeClaimsOutput(claims_list=claims_list)
        return output_data.claims_list

    def verify_claims(self, premises: list[str], claims_list: list[list[str]]) -> list[list[int]]:
        """
        Verify the claims against the premises.

        Args:
            premises (list[str]): List of premises.
            claims_list (list[list[str]]): List of lists of claims.

        Returns:
            list[list[int]]: List of lists of verdicts.
        """
        input_data = VerifyClaimsInput(premises=premises, claims_list=claims_list)
        results = self._nli_evaluator.run(
            premise=input_data.premises,
            claims=input_data.claims_list,
        )
        verdicts_list = []
        for result in results["results"]:
            # A null verdict list reads as an empty one, so every claim in it counts as unsupported.
            verdicts_raw = result["results"] or []
            verdicts = []
            for item in verdicts_raw:
                # A malformed item counts as unsupported instead of failing every sample of the run.
                verdict = int(parse_binary_verdict(item.get("verdict") if isinstance(item, dict) else None))
                verdicts.append(verdict)
            verdicts_list.append(verdicts)
        output_data = VerifyClaimsOutput(verdicts_list=verdicts_list)
        return output_data.verdicts_list

    def fbeta_score(self, tp: int, fp: int, fn: int, beta: float) -> float:
        """
        Calculate the F-beta score.

        Args:
            tp (int): True positives.
            fp (int): False positives.
            fn (int): False negatives.
            beta (float): Beta value.

        Returns:
            float: F-beta score.
        """
        precision = tp / (tp + fp + 1e-8) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn + 1e-8) if (tp + fn) > 0 else 0.0
        return self._fbeta_from_rates(precision, recall, beta)

    @staticmethod
    def _fbeta_from_rates(precision: float, recall: float, beta: float) -> float:
        """F-beta from precision (share of answer claims supported) and recall (share of context claims covered)."""
        if beta == 0:
            return precision
        if (precision + recall) == 0:
            return 0.0
        score = (1 + beta**2) * precision * recall / (beta**2 * precision + recall + 1e-8)
        return score

    def _build_reasoning(
        self,
        answer_claims: list[str],
        context_claims: list[str],
        answer_verdicts: list[int],
        context_verdicts: list[int],
        tp: int,
        fp: int,
        fn: int,
        precision: float,
        recall: float,
        score: float,
        mode: str,
        beta: float,
    ) -> str:
        """
        Build a detailed reasoning string for factual correctness evaluation.

        Explains:
        • How the answer and context were decomposed into claims.
        • How claim verification produced verdicts (TP, FP, FN) with emojis.
        • The calculation of the final score depending on the mode.

        Args:
            answer_claims (list[str]): Claims from the answer.
            context_claims (list[str]): Claims from the context.
            answer_verdicts (list[int]): Verdicts from verifying context claims against answer.
            context_verdicts (list[int]): Verdicts from verifying answer claims against context.
            tp (int): True positive count.
            fp (int): False positive count.
            fn (int): False negative count.
            precision (float): Share of answer claims supported by the context.
            recall (float): Share of context claims covered by the answer.
            score (float): Computed score.
            mode (str): Evaluation mode.
            beta (float): Beta value.

        Returns:
            str: Detailed reasoning.
        """
        lines = []
        lines.extend(["Reasoning:", "", "1. Claim Decomposition:", "   Answer was decomposed into claims:"])
        for claim in answer_claims:
            lines.append(f"     - {claim}")
        lines.extend(["   Context was decomposed into claims:"])
        for claim in context_claims:
            lines.append(f"     - {claim}")
        lines.extend(["", "2. Claim Verification:"])
        mapped_context = [("✅" if v == 1 else "❌") for v in context_verdicts]
        lines.extend(
            [
                "   Verification of answer claims against context yields:",
                f"     Verdicts: {mapped_context}   (✅ = supported, ❌ = unsupported)",
                f"     TP (supported): {tp}",
                f"     FP (unsupported): {fp}",
            ]
        )
        if mode != "precision":
            mapped_answer = [("✅" if v == 1 else "❌") for v in answer_verdicts]
            lines.extend(
                [
                    "",
                    "   Verification of context claims against answer yields:",
                    f"     Verdicts: {mapped_answer}",
                    f"     FN (not supported): {fn}",
                ]
            )
        lines.append("")
        if mode == "precision":
            lines.extend([f"Precision = TP/(TP+FP) = {precision:.2f}"])
        elif mode == "recall":
            lines.extend([f"Recall = covered context claims/context claims = {recall:.2f}"])
        else:
            lines.extend(
                [
                    f"Precision = TP/(TP+FP) = {precision:.2f}",
                    f"Recall = covered context claims/context claims = {recall:.2f}",
                    f"F-beta Score (beta={beta:.2f}) = {score:.2f}",
                ]
            )
        lines.extend(["", f"Final Score = {score:.2f}"])
        return "\n".join(lines)

    def run_single(
        self, answer: str, context: str, mode: str | None = None, beta: float | None = None, verbose: bool = False
    ) -> FactualCorrectnessRunResult:
        """
        Evaluate the factual correctness for a single sample.

        Args:
            answer (str): The response text.
            context (str): The reference text.
            mode (str | None): Evaluation mode ('precision', 'recall', or 'f1').
            beta (float | None): Beta value for F-beta score.
            verbose (bool): Flag for verbose logging.

        Returns:
            FactualCorrectnessRunResult: The computed factual correctness score and detailed reasoning.
        """
        evaluation_mode = parse_factual_correctness_mode(self.mode if mode is None else mode)
        beta_value = self.beta if beta is None else beta

        answer_claims_list = self.decompose_claims([answer])
        if not answer_claims_list or answer_claims_list[0] is None:
            if verbose:
                logger.debug(f"No claims decomposed for answer: {answer}. Using empty list.")
            answer_claims = []
        else:
            answer_claims = answer_claims_list[0]

        context_claims_list = self.decompose_claims([context])
        if not context_claims_list or context_claims_list[0] is None:
            if verbose:
                logger.debug(f"No claims decomposed for context: {context}. Using empty list.")
            context_claims = []
        else:
            context_claims = context_claims_list[0]

        # Verify answer claims against context (precision part).
        context_verdicts_list = self.verify_claims(premises=[context], claims_list=[answer_claims])
        if not context_verdicts_list or context_verdicts_list[0] is None:
            if verbose:
                logger.debug(f"No verdicts returned when verifying answer claims against context for answer: {answer}")
            context_verdicts = []
        else:
            context_verdicts = context_verdicts_list[0]
        # Verdicts follow the order of the claims; a claim the judge returned no verdict for counts as unsupported.
        context_verdicts = context_verdicts[: len(answer_claims)]
        tp = sum(context_verdicts)
        fp = len(answer_claims) - tp

        # For recall or F1, verify context claims against answer.
        if evaluation_mode != FactualCorrectnessMode.PRECISION:
            answer_verdicts_list = self.verify_claims(premises=[answer], claims_list=[context_claims])
            if not answer_verdicts_list or answer_verdicts_list[0] is None:
                if verbose:
                    logger.debug(
                        f"No verdicts returned when verifying context claims against answer for answer: {answer}"
                    )
                answer_verdicts = []
            else:
                answer_verdicts = answer_verdicts_list[0][: len(context_claims)]
            # A context claim the judge returned no verdict for counts as not covered.
            fn = len(context_claims) - sum(answer_verdicts)
        else:
            answer_verdicts = []
            fn = 0

        precision = tp / (tp + fp + 1e-8) if (tp + fp) > 0 else 0.0
        # Recall is over the context claims: an answer that repeats one fact in several claims must not
        # inflate how much of the context it covers.
        recall = sum(answer_verdicts) / len(context_claims) if context_claims else 0.0
        if evaluation_mode == FactualCorrectnessMode.PRECISION:
            computed_score = precision
        elif evaluation_mode == FactualCorrectnessMode.RECALL:
            computed_score = recall
        else:
            computed_score = self._fbeta_from_rates(precision, recall, beta_value)

        reasoning_text = self._build_reasoning(
            answer_claims=answer_claims,
            context_claims=context_claims,
            answer_verdicts=answer_verdicts,
            context_verdicts=context_verdicts,
            tp=tp,
            fp=fp,
            fn=fn,
            precision=precision,
            recall=recall,
            score=computed_score,
            mode=evaluation_mode,
            beta=beta_value,
        )

        if verbose:
            logger.debug(f"Answer: {answer}")
            logger.debug(f"Context: {context}")
            logger.debug(f"Answer Claims: {answer_claims}")
            logger.debug(f"Context Claims: {context_claims}")
            logger.debug(f"TP: {tp}, FP: {fp}, FN: {fn}")
            logger.debug(f"Score: {computed_score}")
            logger.debug(reasoning_text)
            logger.debug("-" * 50)

        return FactualCorrectnessRunResult(score=round(computed_score, 2), reasoning=reasoning_text)

    def run(
        self,
        answers: list[str],
        contexts: list[str] | list[list[str]],
        mode: str | None = None,
        beta: float | None = None,
        verbose: bool = False,
    ) -> RunOutput:
        """
        Evaluate the factual correctness of answers against contexts.

        Pipeline:
        1) Decompose both answer and context into claims.
        2) Verify answer claims against context to compute precision.
        3) If mode is recall or F1, verify context claims against answer
           to compute false negatives.
        4) Compute the final score based on the selected mode.
        5) Generate detailed reasoning regarding the claim decomposition,
           verification, and final metric calculations with emojis.

        Args:
            answers (list[str]): List of response texts.
            contexts (list[str] | list[list[str]]): List of context texts.
            mode (str | None): Evaluation mode ('precision', 'recall', or 'f1').
            beta (float | None): Beta value for F-beta score.
            verbose (bool): Flag for verbose logging.

        Returns:
            RunOutput: Contains a list of FactualCorrectnessRunResult.
        """
        run_input = RunInput(answers=answers, contexts=contexts, mode=mode, beta=beta, verbose=verbose)
        evaluation_mode = self.mode if run_input.mode is None else run_input.mode
        beta_value = self.beta if run_input.beta is None else run_input.beta

        results_output = []
        for index in range(len(run_input.answers)):
            answer_sample = run_input.answers[index]
            context_sample = run_input.contexts[index]
            result_single = self.run_single(
                answer=answer_sample,
                context=context_sample,
                mode=evaluation_mode,
                beta=beta_value,
                verbose=run_input.verbose,
            )
            results_output.append(result_single)
        return RunOutput(results=results_output)
