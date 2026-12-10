from types import SimpleNamespace

import pytest

from devagent.providers.deepseek import DeepSeekProvider, ProviderResponseError
from devagent.runtime.metrics import TokenUsage


def test_provider_explicitly_disables_tools_on_final_round():
    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        message = SimpleNamespace(content="answer", tool_calls=None)
        choice = SimpleNamespace(finish_reason="stop", message=message)
        return SimpleNamespace(usage=None, choices=[choice])

    provider = object.__new__(DeepSeekProvider)
    provider.client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    provider.model = "fake-model"
    provider.last_usage = None
    messages = [{"role": "user", "content": "test"}]
    schema = {"type": "function", "function": {"name": "read_file"}}

    provider.complete(messages, tools=[schema], tool_choice="auto")
    provider.complete(messages, tools=[schema], tool_choice="none")
    provider.complete(messages, tools=[], tool_choice="none")
    provider.complete(messages, tools=[schema])
    provider.complete(messages, tools=None, tool_choice=None)

    assert requests[0]["tools"] == [schema]
    assert requests[0]["tool_choice"] == "auto"
    assert requests[1]["tools"] == [schema]
    assert requests[1]["tool_choice"] == "none"
    assert "tools" not in requests[2]
    assert requests[2]["tool_choice"] == "none"
    assert requests[3]["tool_choice"] == "auto"
    assert "tools" not in requests[4]
    assert "tool_choice" not in requests[4]


@pytest.mark.parametrize(
    "reason,calls",
    [("stop", [object()]), ("tool_calls", None), ("unexpected-secret", None)],
)
def test_provider_rejects_inconsistent_response_without_exposing_content(reason, calls):
    response = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2, total_tokens=12),
        choices=[SimpleNamespace(
            finish_reason=reason,
            message=SimpleNamespace(content="sensitive-content", tool_calls=calls),
        )],
    )
    provider = object.__new__(DeepSeekProvider)
    provider.model = "fake-model"
    provider.client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: response))
    )
    provider.last_usage = None

    with pytest.raises(ProviderResponseError) as caught:
        provider.complete([{"role": "user", "content": "test"}])

    assert "sensitive-content" not in str(caught.value)
    assert "unexpected-secret" not in str(caught.value)
    assert provider.last_usage == TokenUsage(10, 2, 12)


def test_provider_allows_structured_tool_call_with_matching_finish_reason():
    call = SimpleNamespace(
        id="call_1", function=SimpleNamespace(name="read_file", arguments="{}")
    )
    response = SimpleNamespace(
        usage=None,
        choices=[SimpleNamespace(
            finish_reason="tool_calls",
            message=SimpleNamespace(content=None, tool_calls=[call]),
        )],
    )
    provider = object.__new__(DeepSeekProvider)
    provider.model = "fake-model"
    provider.client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: response))
    )
    provider.last_usage = None

    result = provider.complete([{"role": "user", "content": "test"}])
    assert result["tool_calls"][0]["id"] == "call_1"
