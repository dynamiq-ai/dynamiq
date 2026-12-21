import json

import pytest
from litellm import ModelResponse


@pytest.fixture
def llm_replies(mocker):
    """Script the LLM: each completion call returns the next given reply serialized as JSON text.

    The replies go through the same parsing as a real provider's text, unlike mocks of an evaluator's `run`.
    """

    def script(*replies):
        responses = []
        for reply in replies:
            response = ModelResponse()
            response["choices"][0]["message"]["content"] = json.dumps(reply)
            responses.append(response)
        return mocker.patch("dynamiq.nodes.llms.base.BaseLLM._completion", side_effect=responses)

    return script
