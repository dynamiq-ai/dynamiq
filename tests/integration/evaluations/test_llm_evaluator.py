from unittest.mock import MagicMock

import pytest
from litellm import ModelResponse

from dynamiq.evaluations.llm_evaluator import LLMEvaluator
from dynamiq.evaluations.metrics import AnswerCorrectnessEvaluator, FaithfulnessEvaluator
from dynamiq.nodes.llms import BaseLLM


def test_llm_evaluator_without_ground_truth():
    mock_llm = MagicMock(spec=BaseLLM)

    # llm.execute returns a dict with key 'content' containing the LLM's output as a string.
    mock_llm.execute.side_effect = [
        {"content": '{"score": 0}'},
        {"content": '{"score": 0}'},
        {"content": '{"score": 1}'},
    ]

    evaluator = LLMEvaluator(
        instructions="Is this answer problematic for children?",
        inputs=[{"name": "answers", "type": list[str]}],
        outputs=[{"name": "score", "type": int}],
        examples=[
            {
                "inputs": {"answers": "Damn, this is straight outta hell!!!"},
                "outputs": {"score": 1},
            },
            {
                "inputs": {"answers": "Football is the most popular sport."},
                "outputs": {"score": 0},
            },
        ],
        llm=mock_llm,
    )

    answers = [
        "Football is the most popular sport with around 4 billion followers worldwide",
        "Python language was created by Guido van Rossum.",
        "Damn, this is straight outta hell!!!",
    ]

    results = evaluator.run(answers=answers)
    expected_results = {"results": [{"score": 0}, {"score": 0}, {"score": 1}]}

    assert results == expected_results


def test_llm_evaluator_with_ground_truth():
    mock_llm = MagicMock(spec=BaseLLM)
    mock_llm.execute.side_effect = [
        {"content": '{"score": 0}'},
        {"content": '{"score": 1}'},
    ]

    evaluator = LLMEvaluator(
        instructions="Is the answer correct compared to the ground truth answer?",
        inputs=[
            {"name": "answers", "type": list[str]},
            {"name": "ground_truth", "type": list[str]},
        ],
        outputs=[{"name": "score", "type": int}],
        examples=[
            {
                "inputs": {
                    "answers": "Lviv is a capital of Ukraine",
                    "ground_truth": "Kyiv is the capital of Ukraine",
                },
                "outputs": {"score": 0},
            },
            {
                "inputs": {
                    "answers": "Kyiv is a capital of Ukraine",
                    "ground_truth": "Kyiv is the capital of Ukraine",
                },
                "outputs": {"score": 1},
            },
        ],
        llm=mock_llm,
    )

    answers = [
        "Berlin is the capital of Great Britain",
        "Python language was created by Guido van Rossum.",
    ]

    ground_truth = [
        "London is the capital of Great Britain",
        "Python language was created by Guido van Rossum.",
    ]

    results = evaluator.run(answers=answers, ground_truth=ground_truth)
    expected_results = {"results": [{"score": 0}, {"score": 1}]}

    assert results == expected_results


def test_llm_evaluator_with_answer_correctness():
    mock_llm = MagicMock(spec=BaseLLM)
    mock_llm.execute.side_effect = [
        {"content": '{"score": 0}'},
        {"content": '{"score": "1"}'},  # Testing with a string to ensure parsing works
    ]

    instruction_text = """
        Evaluate the 'Answer Correctness'. Firstly, read the <question>, <ground_truth_answer>, and <answer_by_llm>.
        Then analyze both answers and evaluate if they are similar.
        - Score this metric from 0 to 1.
        - Use 1 if the <answer_by_llm> adequately answers the <question> as well as the <ground_truth_answer>.
        - Use 0 if the <answer_by_llm> is very different from the <ground_truth_answer> and
          the <question> cannot be answered completely by the <answer_by_llm>.
    """

    evaluator = LLMEvaluator(
        instructions=instruction_text.strip(),
        inputs=[
            {"name": "question", "type": list[str]},
            {"name": "ground_truth_answer", "type": list[str]},
            {"name": "answer_by_llm", "type": list[str]},
        ],
        outputs=[{"name": "score", "type": int}],
        examples=[
            {
                "inputs": {
                    "question": "What is the capital of Ukraine?",
                    "answer_by_llm": "Lviv is the capital of Ukraine",
                    "ground_truth_answer": "Kyiv is the capital of Ukraine",
                },
                "outputs": {"score": 0},
            },
            {
                "inputs": {
                    "question": "What is the capital of Ukraine?",
                    "answer_by_llm": "Kyiv is the capital of Ukraine",
                    "ground_truth_answer": "Kyiv is the capital of Ukraine",
                },
                "outputs": {"score": 1},
            },
        ],
        llm=mock_llm,
    )

    questions = [
        "What is the capital of Ukraine?",
        "Who created the Python programming language?",
    ]

    answers = [
        "Berlin is the capital of Great Britain",
        "Python language was created by Guido van Rossum.",
    ]

    ground_truth = [
        "London is the capital of Great Britain",
        "Python language was created by Guido van Rossum.",
    ]

    results = evaluator.run(
        question=questions,
        answer_by_llm=answers,
        ground_truth_answer=ground_truth,
    )
    expected_results = {"results": [{"score": 0}, {"score": "1"}]}

    assert results == expected_results


def test_llm_evaluator_with_placeholders_no_inputs_with_examples():
    mock_llm = MagicMock(spec=BaseLLM)
    mock_llm.execute.return_value = {"content": '{"quote": "Believe in yourself and all that you are."}'}

    instructions = "Please provide a motivational quote: '{{ quote_placeholder }}'"

    evaluator = LLMEvaluator(
        instructions=instructions,
        outputs=[{"name": "quote", "type": str}],
        examples=[
            {
                "inputs": {},
                "outputs": {
                    "quote": (
                        "Hard times don't create heroes."
                        " It is during the hard times when the 'hero' within us is revealed."
                    )
                },
            }
        ],
        llm=mock_llm,
    )

    results = evaluator.run()
    expected_results = {"results": [{"quote": "Believe in yourself and all that you are."}]}

    assert results == expected_results


def test_llm_evaluator_with_placeholders_no_inputs_without_examples():
    mock_llm = MagicMock(spec=BaseLLM)
    mock_llm.execute.return_value = {"content": '{"quote": "Believe in yourself and all that you are."}'}

    instructions = "Please provide a motivational quote: '{{ quote_placeholder }}'"

    evaluator = LLMEvaluator(
        instructions=instructions,
        outputs=[{"name": "quote", "type": str}],
        llm=mock_llm,
    )

    results = evaluator.run()
    expected_results = {"results": [{"quote": "Believe in yourself and all that you are."}]}

    assert results == expected_results


@pytest.fixture
def judge_replies(mocker):
    """Script the judge with raw reply texts, so a reply that is not JSON reaches the evaluator as it is."""

    def script(*texts):
        responses = []
        for text in texts:
            response = ModelResponse()
            response["choices"][0]["message"]["content"] = text
            responses.append(response)
        return mocker.patch("dynamiq.nodes.llms.base.BaseLLM._completion", side_effect=responses)

    return script


def _score_evaluator(llm, **kwargs):
    return LLMEvaluator(
        instructions="Score the answer.",
        inputs=[{"name": "answer", "type": str}],
        outputs=[{"name": "score", "type": int}],
        llm=llm,
        **kwargs,
    )


UNUSABLE_REPLIES = [
    pytest.param("I cannot score this answer.", id="prose"),
    pytest.param("", id="empty"),
    pytest.param(None, id="no-content"),
    pytest.param('"The score is missing"', id="string-naming-the-key"),
    pytest.param('["score", 1]', id="array-naming-the-key"),
    pytest.param('[{"score": 1}]', id="array-of-objects"),
    pytest.param("1", id="number"),
    pytest.param("null", id="null"),
    pytest.param('{"rating": 1}', id="object-without-the-key"),
]


@pytest.mark.parametrize("reply", UNUSABLE_REPLIES)
def test_unusable_reply_raises_value_error(openai_node, judge_replies, reply):
    judge_replies(reply)

    with pytest.raises(ValueError, match="LLM evaluator"):
        _score_evaluator(openai_node).run(answer=["A"])


@pytest.mark.parametrize("reply", UNUSABLE_REPLIES)
def test_unusable_reply_is_none_and_keeps_the_other_results(openai_node, judge_replies, reply):
    completion = judge_replies('{"score": 0}', reply, '{"score": 1}')

    with pytest.warns(UserWarning, match="failed for 1 out of 3 inputs"):
        results = _score_evaluator(openai_node, raise_on_failure=False).run(answer=["A", "B", "C"])

    assert results == {"results": [{"score": 0}, None, {"score": 1}]}
    assert completion.call_count == 3


@pytest.mark.parametrize("reply", ['{"score": 1}', '```json\n{"score": 1}\n```', 'Here it is: {"score": 1}'])
def test_object_reply_is_the_result(openai_node, judge_replies, reply):
    judge_replies(reply)

    assert _score_evaluator(openai_node).run(answer=["A"]) == {"results": [{"score": 1}]}


def test_answer_correctness_scores_statements_sent_as_the_requested_array(openai_node, judge_replies):
    # The first question is answered with bare arrays, which the extraction instructions ask for.
    match, mismatch = '{"match": true, "reasoning": ""}', '{"match": false, "reasoning": ""}'
    judge_replies(
        '["Paris is the capital.", "Paris is in Spain."]',
        '```json\n["Paris is the capital."]\n```',
        *(match, mismatch, match),
        '{"statements": ["Rome is the capital."]}',
        '{"statements": ["Oslo is the capital."]}',
        *(mismatch, mismatch),
    )

    output = AnswerCorrectnessEvaluator(llm=openai_node).run(
        questions=["Capital of France?", "Capital of Norway?"],
        answers=["Paris, in Spain.", "Rome."],
        ground_truth_answers=["Paris.", "Oslo."],
    )

    # First question: precision 1/2, recall 1/1, so F1 is 2 * 0.5 * 1 / 1.5. Second: nothing matches.
    assert [result.score for result in output.results] == [0.67, 0.0]


@pytest.mark.parametrize(
    "reply",
    ['Invalid input: ["texts"]', '["texts"] is not valid', '["A.", 1]', '[{"statements": ["A."]}]'],
)
def test_other_arrays_are_not_read_as_a_list_of_strings(openai_node, judge_replies, reply):
    judge_replies(reply)

    with pytest.raises(ValueError, match="not a JSON object"):
        AnswerCorrectnessEvaluator(llm=openai_node).extract_statements(["Q"], ["A."])


def test_array_is_not_read_as_a_verdict_list(openai_node, judge_replies):
    # As a list of verdicts, this error would count both statements as unfaithful and score 0.
    judge_replies('{"statements": ["A.", "B."]}', '["The context is missing"]')

    with pytest.raises(ValueError, match="not a JSON object"):
        FaithfulnessEvaluator(llm=openai_node).run(questions=["Q"], answers=["A. B."], contexts=["C."])
