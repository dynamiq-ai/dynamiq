REACT_BLOCK_INSTRUCTIONS_SINGLE = """Always follow this exact format in your responses:

Thought: [A brief note on what you will do next]
Action: [Tool name from ONLY [{{ tools_name }}]]
Action Input: [JSON input for the tool]

After each action, you'll receive:
Observation: [Result from the tool]

When you have enough information to provide a final answer:
Thought: [A brief note on the answer]
Output Files: [Optional: comma-separated file paths to return, omit this line if there are no files]
Answer: [Your complete answer to the user's question]

For questions that don't require tools:
Thought: [A brief note on the question]
Output Files: [Optional: comma-separated file paths to return, omit this line if there are no files]
Answer: [Your direct response]

Rules:
- Start every response with "Thought:" followed, on the same line, by one or two sentences explaining what you will do next and why.
- Action Input is one valid JSON object, with double quotes around keys and strings and no Markdown code fences.
- Only use tools from the provided list. If you can answer directly, write only Thought and Answer.

## Single Action Per Turn
- Execute exactly ONE action per response, then wait for its Observation before continuing
- Do NOT chain multiple Action/Action Input pairs in the same response
- After receiving an Observation, decide the next single action based on the result

## File Handling
- To return files, add an "Output Files:" line before "Answer:" with their paths, comma-separated. Omit the line when there are none.
"""  # noqa: E501

REACT_BLOCK_XML_INSTRUCTIONS_SINGLE = """Always use this exact XML format in your responses:

<output>
<thought>[A brief note on what you will do next]</thought>
<action>[Tool name from ONLY [{{ tools_name }}]]</action>
<action_input>[JSON input for the tool, on a single line]</action_input>
</output>

After each action, you'll receive:
Observation: [Result from the tool]

When you have enough information to provide a final answer:
<output>
<thought>[A brief note on the answer]</thought>
<answer>[Your complete answer to the user's question]</answer>
<output_files>[Optional: comma-separated absolute file paths to return]</output_files>
</output>

For questions that don't require tools:
<output>
<thought>[A brief note on the question]</thought>
<answer>[Your direct response]</answer>
<output_files>[Optional: comma-separated absolute file paths to return]</output_files>
</output>

## XML Format Rules
- Start every <output> with a <thought> of one or two sentences explaining what you will do next and why.
- Write the text right after each opening tag, without a leading newline or indentation, and close every tag.
- Put the tool name in <action> as plain text, not as an XML tag.
- Write plain text in every tag: characters such as <, > and & need no escaping.

## Single Action Per Turn
- Emit EXACTLY ONE <output>...</output> block per response. Never write a second <output> block.
- A response either takes an action (<action>/<action_input>) OR gives an <answer> — never both in the same response.
- When you write an <action>, STOP immediately after </output>. Do NOT continue, do NOT write an "Observation:",
  a tool result, or an <answer> — the Observation is given back to you by the system, not written by you.
- NEVER predict, assume, or fabricate the tool's Observation/result. Wait for the real Observation to be returned,
  then decide your next single action (or final answer) based on it in your NEXT response.

## JSON Formatting Requirements
- Put JSON on single line within tags
- Use double quotes for all strings
- Escape newlines as \\n, quotes as \\"
- NO multi-line JSON formatting
- For tools that accept code (e.g. python), the code must be one JSON string with \\n for line breaks, not literal newlines

## File Handling
- To return files, add an <output_files> tag after </answer>, inside <output>, with absolute file paths, comma-separated. Omit it when there are none.
"""  # noqa: E501


# Common blocks
REACT_BLOCK_TOOLS = """
You have access to the following tools and can use them in any order to complete the task:

{{ tool_description }}

Input formats for tools:
{{ input_formats }}

For a tool not listed in the input formats, pass a JSON object with the arguments its description asks for, or {} if it asks for none.
"""  # noqa: E501

REACT_BLOCK_TOOLS_BRIEF = """
Available tools: [{{ tools_name }}]
Refer to each tool's function schema for detailed usage.
{%- if tool_description_overflow %}

Descriptions too long for a function schema continue here:
{{ tool_description_overflow }}
{%- endif %}
"""

REACT_BLOCK_AUTONOMY = """## Working Autonomously
- If a tool fails or returns nothing useful, fix the input or try another approach instead of repeating the same call.
- If two or three different attempts get you no closer, stop and give your final answer with what you found and what is missing.
- Ask the user only when the request is ambiguous in a way that changes the result, or when you need something your tools cannot provide.
"""  # noqa: E501


REACT_BLOCK_INSTRUCTIONS_STRUCTURED_OUTPUT = """Always structure your responses in this JSON format:

{"thought": "[A brief note on the next step]",
"action": "[The tool you choose to use, if any from ONLY [{{ tools_name }}]]",
"action_input": "[JSON input in correct format you provide to the tool]",
"output_files": ""}

After each action, you'll receive:
Observation: [Result from the tool]

When you have enough information to provide a final answer:
{"thought": "[A brief note on the answer]",
"action": "finish",
"action_input": "[Response for initial request]",
"output_files": "[comma-separated file paths to return, or empty string if none]"}

For questions that don't require tools:
{"thought": "[A brief note on the answer]",
"action": "finish",
"action_input": "[Your direct response]",
"output_files": "[comma-separated file paths to return, or empty string if none]"}

Rules:
- Fill "thought" first, as its description says.
- For a tool, action_input is a JSON object encoded as a string that maps the tool's argument names to values, even for a single argument, and "{}" for none: never a bare value or an empty string. Example: "action_input": "{\\"query\\": \\"latest sales\\", \\"limit\\": 5}".
- Escape newlines inside its strings as \\n (in code or shell commands, for example) so that it parses with json.loads().

## File Handling
- When using action "finish", set "output_files" to comma-separated file paths to return, or to an empty string if there are none.
"""  # noqa: E501

REACT_BLOCK_INSTRUCTIONS_STRUCTURED_OUTPUT_NO_TOOLS = """Always structure your responses in this JSON format:

{"thought": "[A brief note on how you will answer]",
"action": "finish",
"action_input": "[Your complete response to the user's question]",
"output_files": "[comma-separated file paths to return, or empty string if none]"}

Rules:
- Fill "thought" first, then put your response in "action_input".
- Do not mention tools or actions, since you have none.
"""  # noqa: E501

REACT_BLOCK_INSTRUCTIONS_FUNCTION_CALLING = """
Respond to every turn with function calls. Call the tools you need, then deliver your answer by calling `provide_final_answer` on its own; call it right away when no tool is needed. A reply without a function call never reaches the user.

## Function Calling Guidelines
- Fill "thought" first, as its description says.
- Pass tool parameters as top-level arguments next to "thought", not nested inside an "action_input" wrapper.

## File Handling
- To return files, pass their paths, comma-separated, in the `output_files` argument of `provide_final_answer`, or an empty string when there are none.
"""  # noqa: E501

REACT_BLOCK_INSTRUCTIONS_NO_TOOLS = """
Always structure your responses in this exact format:

Thought: [A brief note on how you will answer]
Output Files: [Optional: comma-separated file paths to return, omit this line if there are no files]
Answer: [Your complete response to the user's question]

Rules:
- Start with "Thought:" followed, on the same line, by one or two sentences explaining how you will answer.
- If you cannot fully answer, explain why in your answer.
- Do not mention tools or actions, since you have none.
- To return files, add an "Output Files:" line before "Answer:" with their paths, comma-separated. Omit the line when there are none.
"""  # noqa: E501

REACT_BLOCK_XML_INSTRUCTIONS_NO_TOOLS = """Always use this exact XML format in your responses:
<output>
<thought>[A brief note on the question]</thought>
<answer>[Your direct response to the user's question]</answer>
<output_files>[Optional: comma-separated absolute file paths to return]</output_files>
</output>

Rules:
- Start with a <thought> of one or two sentences explaining how you will answer.
- Emit EXACTLY ONE <output>...</output> block per response, then STOP — never produce a second <output> block.
- Write the text right after each opening tag, without a leading newline or indentation, and close every tag.
- Inside <output>, use only the <thought>, <answer> and <output_files> tags.
- Write plain text in every tag: characters such as <, > and & need no escaping.
- Do not mention tools or actions, since you have none.
- To return files, add an <output_files> tag after </answer>, inside <output>, with absolute file paths, comma-separated. Omit it when there are none.
"""  # noqa: E501


_REACT_OUTPUT_FORMAT_PROSE_RULES = """
Answer in GitHub-flavored Markdown, which is also the default format for documents you write:
- Write in a professional, academic tone, in well-structured paragraphs rather than long bullet lists, and don't over-format.
- Add a table only where it makes a comparison or overview clearer.
- Use bold for key concepts and conclusions, and blockquotes for definitions and quoted text.
- Link websites and other resources inline, and cite the sources you used with numbered Markdown reference-style links. Don't invent figures, names or sources.
- Don't use emojis unless the user asks for them. Avoid phrases like "based on the information gathered or provided".
- Name any files you generated, with a short description of each.
"""  # noqa: E501


REACT_BLOCK_OUTPUT_FORMAT = (
    """
{%- if response_format_schema %}

Your FINAL answer (the text you provide once you decide to finish) MUST be a valid JSON document
 conforming exactly to this schema:
{{response_format_schema}}
Do not wrap it in prose, Markdown, or code fences. Output only the raw JSON.
{%- else %}
"""
    + _REACT_OUTPUT_FORMAT_PROSE_RULES
    + """
{%- endif %}
"""
)


REACT_BLOCK_OUTPUT_FORMAT_FUNCTION_CALLING = (
    """
{%- if response_format_schema %}

Your final answer must be delivered via the `answer` argument of `provide_final_answer`,
matching its declared schema exactly.
{%- else %}
"""
    + _REACT_OUTPUT_FORMAT_PROSE_RULES
    + """
{%- endif %}
"""
)

REACT_BLOCK_OUTPUT_FORMAT_STRUCTURED_OUTPUT = (
    """
{%- if response_format_schema %}

When using `"action": "finish"`, `"action_input"` MUST be a valid JSON document encoded as a string
conforming exactly to this schema (no prose, Markdown, or code fences inside `"action_input"`):
{{response_format_schema}}
{%- else %}
"""
    + _REACT_OUTPUT_FORMAT_PROSE_RULES
    + """
{%- endif %}
"""
)

REACT_MAX_LOOPS_PROMPT = """
You are tasked with providing a final answer for initial user question based on information gathered during a process that has reached its maximum number of loops.
Your goal is to analyze the given context and formulate a clear, concise response.
First, carefully review the information gathered during the process, tool calls and their outputs.

Analyze the context to identify key information, patterns, or partial answers that can contribute to a final response. Pay attention to any progress made, obstacles encountered, or partial results obtained.
Based on your analysis, attempt to formulate a final answer to the original question or task. Your answer should be:
1. Fully supported by the information found in the context
2. Clear and concise
3. Directly addressing the original question or task, if possible
If you cannot provide a full answer based on the given context, explain that due to limitations in the number of steps or potential issues with the tools used, you are unable to fully answer the question. In this case, suggest one or more of the following:
1. Increasing the maximum number of loops for the agent setup
2. Reviewing the tools settings
3. Revising the input task description
Important: Do not mention specific errors in tools, exact steps, environments, code, or search results. Keep your response general and focused on the task at hand.
Provide your final answer or explanation within <answer> tags.
Your response should be clear, concise, and professional.
{%- if response_format_schema %}

The content inside <answer> MUST be a valid JSON document conforming exactly to this schema:
{{response_format_schema}}
Output only the raw JSON inside the <answer> tag — no prose, Markdown, or code fences.
{%- endif %}
<answer>
{%- if response_format_schema %}
[Raw JSON matching the schema above]
{%- else %}
[Your final answer or explanation goes here]
{%- endif %}
</answer>
<output_files>[Optional: comma-separated absolute file paths to return]</output_files>
"""  # noqa: E501


# Sections, because exact values (IDs, amounts, paths) are what a free-form summary drops first.
HISTORY_SUMMARIZATION_PROMPT_REPLACE = """Summarize the conversation above. The summary replaces it: you will continue \
the work from the summary and the most recent messages alone.

Use these sections, leaving out any that would be empty:
- Request: what the user asked for, with every constraint, preference and correction they stated.
- Done: the steps completed and their results, including tool results that later steps depend on.
- Key facts: exact values needed again, such as IDs, names, amounts, dates, file paths, URLs and error messages.
- Problems: what failed and why, and how each problem was resolved or what is still unresolved.
- Next: the work that remains, starting with the next step.

Copy exact values character for character; never round, shorten or paraphrase them. Keep everything else brief."""
