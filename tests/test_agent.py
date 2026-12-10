import json

from copy import deepcopy

import pytest

from devagent.runtime.loop import Agent
from devagent.tools.registry import create_registry


class FakeProvider:

    def __init__(self, responses):

        self.responses = iter(responses)
        self.requests = []

    def complete(self, messages, tools=None, tool_choice=None):

        # preserve the request for later assertions
        self.requests.append({
            "messages": deepcopy(messages),
            "tools": deepcopy(tools),
        })

        return deepcopy(next(self.responses))


def make_call(name, arguments, call_id):

    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(arguments),
        },
    }


def make_response(*calls):

    return {
        "role": "assistant",
        "content": None,
        "tool_calls": list(calls),
    }


def make_answer(content):

    return {
        "role": "assistant",
        "content": content,
    }


@pytest.fixture
def registry(tmp_path):

    # prepare a temporary workspace
    file = tmp_path / "calculator.py"

    file.write_text(
        "def add(a, b):\n    return a - b\n",
        encoding="utf-8",
    )

    return create_registry(tmp_path)


def test_direct_answer(registry):

    provider = FakeProvider([
        make_answer("Hello!"),
    ])

    agent = Agent(provider, registry)

    answer = agent.run("Say hello")

    assert answer == "Hello!"
    assert agent.steps == 1
    assert agent.tool_history == []


def test_multi_step_execution(registry):

    provider = FakeProvider([
        make_response(
            make_call("list_files", {}, "call_1"),
        ),
        make_response(
            make_call(
                "read_file",
                {"path": "calculator.py"},
                "call_2",
            ),
        ),
        make_answer("The add function performs subtraction."),
    ])

    agent = Agent(provider, registry)

    answer = agent.run("Find the bug")

    assert "subtraction" in answer
    assert agent.steps == 3

    assert agent.tool_history == [
        "list_files",
        "read_file",
    ]

    # verify the file listing was returned to the model
    second_request = provider.requests[1]["messages"]
    list_result = second_request[-1]

    assert list_result["role"] == "tool"
    assert list_result["tool_call_id"] == "call_1"

    assert json.loads(list_result["content"]) == {
        "ok": True,
        "data": ["calculator.py"],
    }

    # verify the source code was returned to the model
    third_request = provider.requests[2]["messages"]
    read_result = third_request[-1]

    assert read_result["tool_call_id"] == "call_2"

    assert "return a - b" in json.loads(
        read_result["content"]
    )["data"]


def test_multiple_tool_calls(registry):

    provider = FakeProvider([
        make_response(
            make_call("list_files", {}, "call_1"),
            make_call(
                "read_file",
                {"path": "calculator.py"},
                "call_2",
            ),
        ),
        make_answer("Inspection completed"),
    ])

    agent = Agent(provider, registry)

    answer = agent.run("Inspect the workspace")

    assert answer == "Inspection completed"
    assert agent.steps == 2

    assert agent.tool_history == [
        "list_files",
        "read_file",
    ]

    messages = provider.requests[1]["messages"]

    results = [
        message
        for message in messages
        if message["role"] == "tool"
    ]

    assert len(results) == 2
    assert results[0]["tool_call_id"] == "call_1"
    assert results[1]["tool_call_id"] == "call_2"


def test_tool_error_feedback(registry):

    provider = FakeProvider([
        make_response(
            make_call(
                "read_file",
                {"path": "missing.py"},
                "call_1",
            ),
        ),
        make_response(
            make_call(
                "read_file",
                {"path": "calculator.py"},
                "call_2",
            ),
        ),
        make_answer("File inspection completed"),
    ])

    agent = Agent(provider, registry)

    answer = agent.run("Read the calculator")

    assert answer == "File inspection completed"

    messages = provider.requests[1]["messages"]

    error_result = json.loads(
        messages[-1]["content"]
    )

    assert error_result["ok"] is False
    assert error_result["error"] == "File does not exist"

    assert agent.steps == 3


def test_max_steps(registry):

    provider = FakeProvider([
        make_response(
            make_call("list_files", {}, "call_1"),
        ),
        make_response(
            make_call("list_files", {}, "call_2"),
        ),
    ])

    agent = Agent(
        provider,
        registry,
        max_steps=2,
    )

    with pytest.raises(
        RuntimeError,
        match="maximum steps",
    ):
        agent.run("Keep listing files")

    assert agent.steps == 2
    assert len(provider.requests) == 2

    # do not execute additional tools after the budget is exhausted
    assert agent.tool_history == ["list_files"]


def test_empty_response(registry):

    provider = FakeProvider([
        make_answer(""),
    ])

    agent = Agent(provider, registry)

    with pytest.raises(
        RuntimeError,
        match="empty response",
    ):
        agent.run("Inspect the workspace")


def test_empty_task(registry):

    provider = FakeProvider([])

    agent = Agent(provider, registry)

    with pytest.raises(
        ValueError,
        match="Task cannot be empty",
    ):
        agent.run("   ")

    assert provider.requests == []
