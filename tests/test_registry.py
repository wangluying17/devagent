import json

import pytest

from devagent.tools.registry import create_registry


@pytest.fixture
def registry(tmp_path):

    # create an isolated test workspace
    file = tmp_path / "calculator.py"

    file.write_text(
        "def add(a, b):\n    return a - b\n",
        encoding="utf-8",
    )

    return create_registry(tmp_path)


def test_tool_schemas(registry):

    schemas = registry.schemas()

    names = {
        schema["function"]["name"]
        for schema in schemas
    }

    assert names == {"list_files", "read_file"}

    for schema in schemas:
        assert schema["type"] == "function"
        assert "parameters" in schema["function"]


def test_list_files(registry):

    response = json.loads(
        registry.execute("list_files", "{}")
    )

    assert response["ok"] is True
    assert response["data"] == ["calculator.py"]


def test_read_file(registry):

    response = json.loads(
        registry.execute(
            "read_file",
            '{"path": "calculator.py"}',
        )
    )

    assert response["ok"] is True
    assert "return a - b" in response["data"]


@pytest.mark.parametrize(
    "name,arguments,expected_error",
    [
        (
            "delete_file",
            "{}",
            "Unknown tool",
        ),
        (
            "read_file",
            "{}",
            "Invalid tool arguments",
        ),
        (
            "read_file",
            '{"path": 123}',
            "Invalid tool arguments",
        ),
        (
            "read_file",
            '{"path": "calculator.py", "force": true}',
            "Invalid tool arguments",
        ),
        (
            "read_file",
            "not json",
            "Invalid tool arguments",
        ),
        (
            "read_file",
            '{"path": "../../.env"}',
            "Path is not allowed",
        ),
        (
            "read_file",
            '{"path": "missing.py"}',
            "File does not exist",
        ),
    ],
)
def test_invalid_tool_calls(
    registry,
    name,
    arguments,
    expected_error,
):

    response = json.loads(
        registry.execute(name, arguments)
    )

    assert response["ok"] is False
    assert expected_error in response["error"]
