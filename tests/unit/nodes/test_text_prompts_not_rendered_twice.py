"""Text that a node pastes into its prompt reaches the model as it is.

The summarizer and the contextual splitter put a scraped page or a document into the
prompt text before it becomes a Message. A non-static Message is rendered as a Jinja
template when the LLM node formats it, so a page that shows a Jinja, Vue or Handlebars
template lost its markup, and an unbalanced ``{% ...`` made the run fail.
"""

import uuid

import pytest

from dynamiq import connections
from dynamiq.nodes.llms import OpenAI
from dynamiq.nodes.splitters.contextual import ContextualSplitter
from dynamiq.nodes.tools.llm_summarizer import SummarizerTool
from dynamiq.runnables import RunnableConfig, RunnableStatus

PAGE_WITH_TEMPLATE_MARKUP = (
    "Render the list with {% for u in users %}<li>{{ u.name }}</li>{% endfor %} in the layout.\n"
    "Unclosed tags such as {% if user are common in scraped snippets."
)


def _llm():
    return OpenAI(
        name="TestLLM",
        model="gpt-4o-mini",
        connection=connections.OpenAI(id=str(uuid.uuid4()), api_key="fake-key"),
    )


def _sent_text(mock_completion):
    messages = mock_completion.call_args.kwargs["messages"]
    return "\n".join(m["content"] for m in messages)


@pytest.fixture
def mock_llm_response_text():
    return "cleaned"


def test_summarizer_sends_page_text_with_template_markup_unchanged(mock_llm_executor):
    tool = SummarizerTool(llm=_llm())

    result = tool.run(input_data={"input": PAGE_WITH_TEMPLATE_MARKUP}, config=RunnableConfig())

    assert result.status == RunnableStatus.SUCCESS
    assert PAGE_WITH_TEMPLATE_MARKUP in _sent_text(mock_llm_executor)


def test_contextual_splitter_sends_document_with_template_markup_unchanged(mock_llm_executor):
    splitter = ContextualSplitter.model_construct(llm=_llm())
    prompt_text = f"<document>\n{PAGE_WITH_TEMPLATE_MARKUP}\n</document>"

    context = splitter._call_llm(prompt_text, config=RunnableConfig())

    assert context == "cleaned"
    assert PAGE_WITH_TEMPLATE_MARKUP in _sent_text(mock_llm_executor)


