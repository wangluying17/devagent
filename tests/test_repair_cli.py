import json

from pathlib import Path
from types import SimpleNamespace

import pytest

from devagent import cli

from devagent.coding import repair_cli

from devagent.coding.sandbox import (
    SandboxResult,
    SandboxStatus,
)

from devagent.coding.test_execution import (
    CaseOutcome,
    CaseResult,
    SuiteResult,
    SuiteStatus,
)


ORIGINAL = (
    "def add(a, b):\n"
    "    return a - b\n"
)

REPAIRED = (
    "def add(a, b):\n"
    "    return a + b\n"
)

PATCH = (
    "--- a/calculator.py\n"
    "+++ b/calculator.py\n"
    "@@ -1,2 +1,2 @@\n"
    " def add(a, b):\n"
    "-    return a - b\n"
    "+    return a + b\n"
)


class FakeProvider:

    def __init__(
        self,
        *,
        proposal_format="structured",
        include_usage=True,
    ):

        self.proposal_format = (
            proposal_format
        )

        self.include_usage = (
            include_usage
        )

        self.last_usage = None
        self.calls = 0

    def complete(
        self,
        messages,
        *,
        tools,
        tool_choice,
    ):

        assert tools is None
        assert tool_choice is None

        self.calls += 1

        if self.include_usage:

            self.last_usage = SimpleNamespace(
                prompt_tokens=500,
                completion_tokens=100,
                total_tokens=600,
            )

        if self.proposal_format == "structured":

            content = json.dumps(
                {
                    "path": "calculator.py",
                    "source": REPAIRED,
                }
            )

        else:

            content = PATCH

        return {
            "role": "assistant",
            "content": content,
        }


@pytest.fixture
def workspace(tmp_path):

    path = tmp_path / "workspace"

    path.mkdir()

    (path / "calculator.py").write_text(
        ORIGINAL,
        encoding="utf-8",
    )

    (path / "test_calculator.py").write_text(
        "from calculator import add\n"
        "\n"
        "def test_add():\n"
        "    assert add(2, 3) == 5\n"
        "\n"
        "def test_identity():\n"
        "    assert add(4, 0) == 4\n",
        encoding="utf-8",
    )

    return path


@pytest.fixture
def execution(monkeypatch):

    calls = []

    def fake_run(
        workspace,
        *,
        limits,
    ):

        source = (
            Path(workspace)
            / "calculator.py"
        ).read_text()

        calls.append(source)

        repaired = (
            source == REPAIRED
        )

        first = CaseResult(
            nodeid=(
                "test_calculator.py::test_add"
            ),

            outcome=(
                CaseOutcome.PASSED
                if repaired
                else CaseOutcome.FAILED
            ),

            phase="call",

            exception=(
                ""
                if repaired
                else "AssertionError"
            ),

            detail=(
                ""
                if repaired
                else "synthetic failure"
            ),
        )

        second = CaseResult(
            nodeid=(
                "test_calculator.py::test_identity"
            ),

            outcome=CaseOutcome.PASSED,

            phase="call",

            exception="",

            detail="",
        )

        sandbox = SandboxResult(
            status=SandboxStatus.COMPLETED,

            exit_code=(
                0 if repaired else 1
            ),

            duration_seconds=0.01,

            image_id="sha256:" + "a" * 64,

            container_name="synthetic",

            output="",

            output_bytes=0,

            oom_killed=False,

            cleaned_up=True,
        )

        return SuiteResult(
            status=(
                SuiteStatus.PASSED
                if repaired
                else SuiteStatus.FAILED
            ),

            sandbox=sandbox,

            cases=(
                first,
                second,
            ),

            collection=(),

            diagnostic="",
        )

    monkeypatch.setattr(
        "devagent.coding.approved_actions.run_pytest",
        fake_run,
    )

    return calls


@pytest.fixture
def interactive(monkeypatch):

    monkeypatch.setattr(
        repair_cli,
        "_is_interactive",
        lambda: True,
    )

    monkeypatch.setattr(
        repair_cli,
        "_confirm",
        lambda prompt: True,
    )


def arguments(workspace):

    return [
        "Fix calculator addition",
        "--workspace",
        str(workspace),
        "--editable",
        "calculator.py",
        "--json",
    ]


def test_repair_help(capsys):

    with pytest.raises(SystemExit) as error:

        cli.main(
            ["repair", "--help"]
        )

    assert error.value.code == 0

    assert (
        "devagent repair"
        in capsys.readouterr().out
    )


def test_dispatch_repair(monkeypatch):

    def fake_main(
        argv,
        *,
        provider_factory,
    ):

        assert argv == [
            "Fix addition"
        ]

        assert callable(
            provider_factory
        )

        return 7

    monkeypatch.setattr(
        repair_cli,
        "main",
        fake_main,
    )

    assert cli.main(
        [
            "repair",
            "Fix addition",
        ]
    ) == 7


def test_noninteractive_rejected(
    workspace,
    monkeypatch,
):

    monkeypatch.setattr(
        repair_cli,
        "_is_interactive",
        lambda: False,
    )

    def forbidden_provider():

        pytest.fail(
            "model provider must not be initialized"
        )

    with pytest.raises(SystemExit) as error:

        repair_cli.main(
            arguments(workspace),
            provider_factory=forbidden_provider,
        )

    assert error.value.code == 2


def test_start_denied(
    workspace,
    interactive,
    execution,
    monkeypatch,
):

    monkeypatch.setattr(
        repair_cli,
        "_confirm",
        lambda prompt: False,
    )

    def forbidden_provider():

        pytest.fail(
            "denied repair initialized provider"
        )

    status = repair_cli.main(
        arguments(workspace),
        provider_factory=forbidden_provider,
    )

    assert status == 1

    assert not execution

    assert (
        workspace / "calculator.py"
    ).read_text() == ORIGINAL


@pytest.mark.parametrize(
    "proposal_format",
    [
        "structured",
        "diff",
    ],
)
def test_verified_repair(
    workspace,
    interactive,
    execution,
    capsys,
    proposal_format,
):

    provider = FakeProvider(
        proposal_format=proposal_format,
    )

    status = repair_cli.main(
        arguments(workspace)
        + [
            "--proposal-format",
            proposal_format,
        ],

        provider_factory=lambda: provider,
    )

    assert status == 0

    result = json.loads(
        capsys.readouterr().out
    )

    assert (
        result["status"]
        == "verified"
    )

    assert result["repair_verified"]

    assert (
        result["model_attempts"]
        == 1
    )

    assert (
        result["applied_patches"]
        == 1
    )

    assert result["proposal_format"] == proposal_format

    assert (
        result["api_usage"]
        ["actual_total_tokens"]
        == 600
    )

    assert (
        result["approval_states"]
        ["consumed"]
        == 3
    )

    assert provider.calls == 1

    assert execution == [
        ORIGINAL,
        REPAIRED,
    ]

    assert (
        workspace / "calculator.py"
    ).read_text() == REPAIRED


def test_structured_default(
    workspace,
    interactive,
    execution,
    capsys,
):

    provider = FakeProvider()

    assert repair_cli.main(
        arguments(workspace),
        provider_factory=lambda: provider,
    ) == 0

    result = json.loads(
        capsys.readouterr().out
    )

    assert (
        result["proposal_format"]
        == "structured"
    )


def test_missing_usage_preserved(
    workspace,
    interactive,
    execution,
    capsys,
):

    provider = FakeProvider(
        include_usage=False,
    )

    assert repair_cli.main(
        arguments(workspace),
        provider_factory=lambda: provider,
    ) == 0

    result = json.loads(
        capsys.readouterr().out
    )

    usage = result["api_usage"]

    assert usage["attempted"] == 1
    assert usage["complete"] == 0

    assert (
        usage["actual_total_tokens"]
        is None
    )


def test_patch_denied(
    workspace,
    interactive,
    execution,
    monkeypatch,
    capsys,
):

    approvals = iter(
        [
            True,   # start
            True,   # baseline
            False,  # patch
        ]
    )

    monkeypatch.setattr(
        repair_cli,
        "_confirm",
        lambda prompt: next(approvals),
    )

    provider = FakeProvider()

    status = repair_cli.main(
        arguments(workspace),
        provider_factory=lambda: provider,
    )

    assert status == 1

    result = json.loads(
        capsys.readouterr().out
    )

    assert (
        result["status"]
        == "approval_denied"
    )

    assert not result["write_attempted"]

    assert result["applied_patches"] == 0

    assert (
        workspace / "calculator.py"
    ).read_text() == ORIGINAL


def test_regression_test_denied(
    workspace,
    interactive,
    execution,
    monkeypatch,
    capsys,
):

    approvals = iter(
        [
            True,   # start
            True,   # baseline
            True,   # patch
            False,  # candidate tests
        ]
    )

    monkeypatch.setattr(
        repair_cli,
        "_confirm",
        lambda prompt: next(approvals),
    )

    provider = FakeProvider()

    status = repair_cli.main(
        arguments(workspace),
        provider_factory=lambda: provider,
    )

    assert status == 1

    result = json.loads(
        capsys.readouterr().out
    )

    assert (
        result["status"]
        == "approval_denied"
    )

    assert result["write_attempted"]

    assert not result["repair_verified"]

    assert result["latest"] is None

    assert (
        workspace / "calculator.py"
    ).read_text() == REPAIRED


def test_already_passing(
    workspace,
    interactive,
    execution,
    capsys,
):

    (
        workspace / "calculator.py"
    ).write_text(
        REPAIRED
    )

    def forbidden_provider():

        pytest.fail(
            "passing baseline invoked provider"
        )

    status = repair_cli.main(
        arguments(workspace),
        provider_factory=forbidden_provider,
    )

    assert status == 0

    result = json.loads(
        capsys.readouterr().out
    )

    assert (
        result["status"]
        == "already_passing"
    )

    assert not result["repair_verified"]

    assert (
        result["model_attempts"]
        == 0
    )


@pytest.mark.parametrize(
    "path",
    [
        "../outside.py",
        "/tmp/calculator.py",
        "test_calculator.py",
        "conftest.py",
    ],
)
def test_invalid_editable_path(
    workspace,
    path,
):

    with pytest.raises(SystemExit) as error:

        repair_cli.main(
            [
                "Fix addition",
                "--workspace",
                str(workspace),
                "--editable",
                path,
            ],

            provider_factory=lambda: (
                pytest.fail(
                    "invalid path initialized provider"
                )
            ),
        )

    assert error.value.code == 2


def test_stale_usage_not_counted():

    class FailingProvider:

        def __init__(self):

            self.last_usage = None
            self.calls = 0

        def complete(
            self,
            messages,
            **kwargs,
        ):

            self.calls += 1

            if self.calls == 1:

                self.last_usage = SimpleNamespace(
                    prompt_tokens=100,
                    completion_tokens=20,
                    total_tokens=120,
                )

                return {
                    "content": "NO_PATCH"
                }

            raise RuntimeError(
                "synthetic provider failure"
            )

    provider = repair_cli.MeteredProvider(
        FailingProvider
    )

    provider.complete([])

    with pytest.raises(RuntimeError):

        provider.complete([])

    usage = provider.summary()

    assert usage["attempted"] == 2

    assert usage["complete"] == 1

    assert (
        usage["known_total_tokens"]
        == 120
    )

    assert (
        usage["actual_total_tokens"]
        is None
    )


def test_terminal_controls_escaped():

    result = repair_cli.safe_terminal_text(
        "\x1b[31mexample\n"
    )

    assert "\x1b" not in result

    assert "\\u001b" in result

    assert result.endswith("\n")