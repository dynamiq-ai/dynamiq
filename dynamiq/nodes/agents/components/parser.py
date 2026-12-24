"""Parsing logic for Agent LLM outputs in different formats."""

import json
import re
from collections.abc import Callable

from dynamiq.nodes.agents.exceptions import ActionParsingException
from dynamiq.utils.logger import logger

_ACTION_LABEL_RE = re.compile(r"^[ \t]*Action:", re.MULTILINE)
_ACTION_INPUT_LABEL_RE = re.compile(r"^[ \t]*Action Input:", re.MULTILINE)
# Anywhere in a line, as extract_default_final_answer reads it, but not in bold, italics or a heading
# ("**Answer:**", "### Answer:"): reasoning quoting a labelled line writes it that way.
_ANSWER_LABEL_RE = re.compile(r"(?<![*_#])(?<!#[ \t])(?<!Final )(?:Final )?Answer:")
_OBSERVATION_LABEL_RE = re.compile(r"^[ \t]*Observation:", re.MULTILINE)
# A code fence, or a JSON string. Matching whole strings too keeps the fences inside them, which are the tool's input
# (a README, a Markdown message). The closing quote is optional so that a cut-off string is scanned only once.
_JSON_STRING_OR_FENCE_RE = re.compile(r'("(?:\\.|[^"\\])*+"?)|```(?:json|JSON)?', re.DOTALL)
_LABELS = ("Thought", "Action Input", "Action", "Final Answer", "Answer", "Output Files", "Observation")
_BODY_LABELS = ("Action Input", "Final Answer", "Answer")
# A label written as a heading alone on its line ("### Action"), or in bold or italics ("**Action:**",
# "**Action**:"), after a heading mark ("### Action:"), or in another case ("action:").
_DECORATED_LABEL_RE = re.compile(
    rf"^([ \t]*)#{{1,6}}[ \t]+({'|'.join(_LABELS)})[ \t]*$"
    rf"|^([ \t]*)(?:#{{1,6}}[ \t]+)?([*_]{{1,2}})?({'|'.join(_LABELS)})\4?[ \t]*:(?:[*_]{{1,2}})?",
    re.IGNORECASE | re.MULTILINE,
)


# Models trained on native tool calls can write a token of that format right after a tool's name, as in
# "Action: search</arg_value>" or "Action: search<tool_call>". No tool name contains "<", so the name ends there.
_TOKEN_AFTER_NAME_RE = re.compile(r"(?<=[\w-])<.*", re.DOTALL)


def _action_name(text: str) -> str:
    """The action named by the text between an ``Action:`` label and its ``Action Input:``: its first line, without
    a chat-template token written after the name."""
    return _TOKEN_AFTER_NAME_RE.sub("", text.strip().split("\n", 1)[0]).strip()


def normalize_default_labels(output: str, is_tool: Callable[[str], bool]) -> str:
    """``output`` with its Thought/Action/Action Input/Answer labels in the plain form the parser reads.

    Text after the first Answer label, or after the Action Input of an action that names a tool, is the answer
    or the tool's input, so labels in it are left as written. A reply that already has an action or an answer
    under plain labels is returned as it is: a label written any other way in it is part of its reasoning,
    such as a recap of an earlier step.
    """
    if _default_action_label(output) or _ANSWER_LABEL_RE.search(output):
        return output
    body_started = False
    action_end: int | None = None

    def _has_later_action_input(start: int) -> bool:
        return any(
            (later.group(2) or later.group(5)).lower() == "action input"
            for later in _DECORATED_LABEL_RE.finditer(output, start)
        )

    def plain(match: re.Match) -> str:
        nonlocal body_started, action_end
        if body_started:
            return match.group(0)
        is_heading = match.group(2) is not None
        label = match.group(2) if is_heading else match.group(5)
        name = next(name for name in _LABELS if name.lower() == label.lower())
        written = (match.group(1) if is_heading else match.group(3)) + name + ":"
        # Reasoning can quote a Q&A line ("answer: ..."); written any other way than "Answer:", it is
        # an answer only when no tool input follows it.
        if name in ("Answer", "Final Answer") and match.group(0) != written and _has_later_action_input(match.end()):
            return match.group(0)
        if name == "Action":
            action_end = match.end()
        elif name == "Action Input":
            # After "Action: None" the model goes on to its answer, so its labels are still read.
            body_started = action_end is None or is_tool(_action_name(output[action_end : match.start()]))
        else:
            body_started = name in _BODY_LABELS
        return written

    return _DECORATED_LABEL_RE.sub(plain, output)


def _default_action_label(output: str, is_tool: Callable[[str], bool] | None = None) -> re.Match | None:
    """The ``Action:`` label that the reply's first ``Action Input:`` belongs to, the last one before it.

    Given ``is_tool``, the label counts only if it names a tool. Models write ``Action: None`` or
    ``Action: Final Answer`` before their answer, with or without an input line, and such a line does not
    make the reply a tool call.
    """
    action_input = _ACTION_INPUT_LABEL_RE.search(output)
    actions = list(_ACTION_LABEL_RE.finditer(output, 0, action_input.start())) if action_input else []
    if not actions:
        return None
    named = _action_name(output[actions[-1].end() : action_input.start()])
    return actions[-1] if is_tool is None or is_tool(named) else None


def _default_tool_call(output: str, is_tool: Callable[[str], bool]) -> re.Match | None:
    """The ``Action:`` label of a reply that calls a tool, which an answer written before it does not."""
    action = _default_action_label(output, is_tool)
    answer = _ANSWER_LABEL_RE.search(output)
    return None if action and answer and answer.start() < action.start() else action


def has_default_action_input(output: str, is_tool: Callable[[str], bool]) -> bool:
    """Whether a DEFAULT-mode reply has reached a tool call's ``Action Input:``, after which text is its input."""
    return _default_tool_call(output, is_tool) is not None


def is_default_final_answer(output: str, is_tool: Callable[[str], bool]) -> bool:
    """Whether a DEFAULT-mode reply is a final answer rather than an action.

    An ``Answer:`` label counts only when no tool call (an ``Action:`` that names a tool, with an
    ``Action Input:``) comes before it, so a tool input that contains the text "Answer:" (a FAQ, a test
    fixture) is still run as an action. A reply with neither an answer label nor an action falls back to
    looking for "Answer:" anywhere, as before.
    """
    if _default_tool_call(output, is_tool):
        return False
    if _ANSWER_LABEL_RE.search(output):
        return True
    return not _default_action_label(output) and "Answer:" in output


def cut_default_reply_at_observation(output: str, is_tool: Callable[[str], bool]) -> str:
    """The reply up to an ``Observation:`` the model wrote after its tool call, which it must not write.

    ``Observation:`` is the DEFAULT mode's stop sequence, but reasoning models ignore stop sequences and
    go on to invent the tool result and a final answer.
    """
    action = _default_tool_call(output, is_tool)
    if not action:
        return output
    observation = _OBSERVATION_LABEL_RE.search(output, _ACTION_INPUT_LABEL_RE.search(output, action.end()).end())
    return output[: observation.start()].rstrip() if observation else output


def parse_default_thought(output: str) -> str:
    """
    Extracts thought from the output string in default inference mode format.

    Args:
        output: The LLM output string

    Returns:
        The extracted thought or empty string if not found
    """
    thought_match = re.search(
        r"Thought:\s*(.*?)Action",
        output,
        re.DOTALL,
    )

    if thought_match:
        return thought_match.group(1).strip()

    return ""


def parse_default_action(output: str) -> tuple[str | None, str | None, dict | list | None]:
    """
    Parses the action(s), input(s), and thought from the output string in default inference mode format.

    Supports both single tool actions and multiple sequential tool calls
    when multi-tool is enabled.

    Args:
        output: The output string from the LLM containing Thought, Action, and Action Input
        parallel_tool_calls_enabled: Whether parallel tool calls are enabled

    Returns:
        tuple: (thought, action, action_input) where:
            - thought is the extracted reasoning
            - action is the tool name (first action if multiple are found)
            - action_input is the tool input dict

    Raises:
        ActionParsingException: If parsing fails or format is invalid
    """
    try:
        thought = parse_default_thought(output) or None

        actions = []
        action_input_matches = list(re.finditer(r"Action Input:", output))

        for input_match in action_input_matches:
            preceding_text = output[: input_match.start()]

            # Find the last "Action:" before this "Action Input:"
            # Match action name up to newline or end of string
            all_actions = list(re.finditer(r"Action:\s*(.+?)(?=\n|$|Action)", preceding_text))

            if not all_actions:
                continue

            action_match = all_actions[-1]
            action_name = _action_name(action_match.group(1))

            json_str_candidate = _JSON_STRING_OR_FENCE_RE.sub(
                lambda match: match.group(1) or "", output[input_match.end() :]
            ).strip()

            # Manual JSON extraction with brace counting to handle nested structures
            brace_count = 0
            json_end = 0
            in_string = False
            escape = False
            found_start = False
            start_idx = 0

            for j, char in enumerate(json_str_candidate):
                if not found_start:
                    if char == "{":
                        found_start = True
                        start_idx = j
                        brace_count = 1
                    elif not char.isspace():
                        # Non-whitespace character before '{' means invalid format
                        break
                    continue

                if char == '"' and not escape:
                    in_string = not in_string

                if char == "\\" and not escape:
                    escape = True
                else:
                    escape = False

                if not in_string:
                    if char == "{":
                        brace_count += 1
                    elif char == "}":
                        brace_count -= 1
                        if brace_count == 0:
                            json_end = j + 1
                            break

            if json_end > 0:
                raw_input = json_str_candidate[start_idx:json_end]

                try:
                    # strict=False: models put raw newlines and tabs inside JSON strings (code, multi-line text).
                    action_input = json.loads(raw_input, strict=False)
                    actions.append({"tool_name": action_name, "tool_input": action_input})
                except json.JSONDecodeError as e:
                    raise ActionParsingException(
                        f"Invalid JSON in Action Input for {action_name}: {str(e)} : {raw_input}",
                        recoverable=True,
                    )
            else:
                raise ActionParsingException(
                    f"Could not parse JSON structure in Action Input for {action_name}. "
                    f"Expected JSON object starting with '{{' but found: "
                    f"{json_str_candidate[:100]}{'...' if len(json_str_candidate) > 100 else ''}",
                    recoverable=True,
                )

        if not actions:
            logger.info("No valid Action and Action Input pairs found in the output ")
            raise ActionParsingException(
                "No valid Action and Action Input pairs found in the output.",
                recoverable=True,
            )

        action = actions[0]["tool_name"]
        action_input = actions[0]["tool_input"]
        return thought, action, action_input

    except Exception as e:
        logger.warning(f"Agent reply could not be parsed: {e}")
        if isinstance(e, ActionParsingException):
            raise
        raise ActionParsingException(
            f"Error parsing action(s): {str(e)}. "
            f"Please ensure the output follows the format 'Thought: <text> "
            f"Action: <action> Action Input: <valid JSON>' ",
            recoverable=True,
        )


def extract_default_final_answer(output: str) -> tuple[str, str, str]:
    """
    Extracts the final thought, optional output files, and answer from
    the output string in default inference mode format.

    The expected format is::

        Thought: <reasoning>
        Output Files: <comma-separated paths>   (optional)
        Answer: <response>

    Args:
        output: The LLM output string containing Thought and Answer

    Returns:
        tuple: (thought, answer, output_files_raw) where all are strings
               (empty strings if not found). *output_files_raw* is the raw
               comma-separated value, or "" when the field is absent.
    """
    match = re.search(r"Thought:\s*(.*?)\s*Answer:\s*(.*)", output, re.DOTALL)
    if not match:
        bare = re.search(r"Answer:\s*(.*)", output, re.DOTALL)
        return "", (bare.group(1).strip() if bare else ""), ""

    raw_thought = match.group(1).strip()
    answer = match.group(2).strip()

    files_match = re.search(r"^(.*)\nOutput Files:\s*(.*)$", raw_thought, re.DOTALL)
    if files_match:
        thought = files_match.group(1).strip()
        output_files_raw = files_match.group(2).strip()
    else:
        thought = raw_thought
        output_files_raw = ""

    return thought, answer, output_files_raw
