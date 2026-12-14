import json

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

from devagent import cli, state_cli

from devagent.memory.models import RunStatus
from devagent.memory.sqlite_store import SQLiteStore

from devagent.runtime.metrics import TokenUsage
from devagent.runtime.persistence import (
    PersistentExecution,
)


TASK = "Inspect calculator.py"

FINAL_ANSWER = "The add function performs subtraction."


def model_answer(content=FINAL_ANSWER):
    return {
        "role": "assistant",
        "content": content,
    }


def model_tool_call(name="read_file"):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "read-calculator",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps({
                        "path": "calculator.py",
                    }),
                },
            }
        ],
    }


class FakeProvider:
    def __init__(
        self,
        responses,
        model="test-model",
    ):
        self.responses = list(responses)
        self.model = model
        self.calls = []
        self.last_usage = None

    def complete(
        self,
        messages,
        tools=None,
        tool_choice=None,
    ):
        self.calls.append({
            "messages": messages,
            "tools": tools,
            "tool_choice": tool_choice,
        })

        self.last_usage = None

        response = self.responses.pop(0)

        if isinstance(response, Exception):
            raise response

        self.last_usage = TokenUsage(
            prompt_tokens=7,
            completion_tokens=2,
            total_tokens=9,
        )

        return response


@pytest.fixture
def case(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    (
        workspace / "calculator.py"
    ).write_text(
        "def add(a, b):\n"
        "    return a - b\n",
        encoding="utf-8",
    )

    database = tmp_path / "state.db"

    providers = []
    responses = []

    settings = SimpleNamespace(
        api_key="synthetic-test-key",
        base_url="https://api.deepseek.com",
        model="test-model",
    )

    def provider_factory(
        actual_settings,
        *,
        max_retries,
    ):
        # persistent CLI must disable SDK retries
        assert max_retries == 0

        provider = FakeProvider(
            responses.pop(0),
            model=actual_settings.model,
        )

        providers.append(provider)

        return provider

    monkeypatch.setattr(
        state_cli,
        "load_settings",
        lambda: settings,
    )

    monkeypatch.setattr(
        state_cli,
        "DeepSeekProvider",
        provider_factory,
    )

    return SimpleNamespace(
        workspace=workspace,
        database=database,
        providers=providers,
        responses=responses,
        settings=settings,
    )


def run_command(case, *extra):
    return cli.main([
        "state",
        "run",
        TASK,
        "--workspace",
        str(case.workspace),
        "--state-db",
        str(case.database),
        "--allow-sensitive",
        *extra,
    ])


def query_command(
    case,
    command,
    *arguments,
):
    return cli.main([
        "state",
        command,
        *map(str, arguments),
        "--state-db",
        str(case.database),
    ])


def first_run(case):
    with SQLiteStore(
        case.database
    ) as store:

        sessions = store.list_sessions()

        assert len(sessions) == 1

        runs = store.list_runs(
            sessions[0].session_id
        )

        assert len(runs) == 1

        run = runs[0]

        return (
            run,
            store.latest_checkpoint(
                run.run_id
            ),
        )


def expire_lease(
    monkeypatch,
    run,
):
    timestamp = (
        run.lease_until
        + timedelta(seconds=1)
    )

    class FutureDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.fromtimestamp(
                timestamp.timestamp(),
                tz or timezone.utc,
            )

    monkeypatch.setattr(
        "devagent.memory.sqlite_store.datetime",
        FutureDatetime,
    )

    monkeypatch.setattr(
        "devagent.runtime.persistence._now",
        lambda: FutureDatetime.now(timezone.utc),
    )

    monkeypatch.setattr(
        state_cli,
        "_now",
        lambda: FutureDatetime.now(timezone.utc),
    )

    return timestamp


def write_approval(
    path,
    template,
    timestamp,
):
    approval = dict(template)

    approval.update({
        "approved_until": (
            timestamp + timedelta(minutes=2)
        ).isoformat(),
        "executor_quiescence": (
            "synthetic-test-executor"
        ),
        "external_operations_quiescence": (
            "synthetic-test-external-operation"
        ),
        "uncertain_side_effects": (
            "synthetic-test-side-effects"
        ),
    })

    path.write_text(
        json.dumps(approval),
        encoding="utf-8",
    )

    return path


def resume_command(
    case,
    run_id,
    approval_file,
):
    return cli.main([
        "state",
        "resume",
        str(run_id),
        "--state-db",
        str(case.database),
        "--approval-file",
        str(approval_file),
        "--allow-sensitive",
    ])


def test_legacy_cli_still_available(capsys):
    assert cli.main([]) == 0

    assert (
        "DevAgent is ready."
        in capsys.readouterr().out
    )


def test_state_cli_help(capsys):
    with pytest.raises(SystemExit) as error:
        cli.main([
            "state",
            "--help",
        ])

    assert error.value.code == 0

    output = capsys.readouterr().out

    for command in (
        "run",
        "sessions",
        "runs",
        "inspect",
        "answer",
        "resume",
    ):
        assert command in output


def test_state_run_requires_consent(
    case,
):
    with pytest.raises(SystemExit) as error:
        cli.main([
            "state",
            "run",
            TASK,
            "--workspace",
            str(case.workspace),
            "--state-db",
            str(case.database),
        ])

    assert error.value.code == 2
    assert not case.database.exists()
    assert case.providers == []


def test_persistent_cli_run_and_queries(
    case,
    capsys,
    monkeypatch,
):
    case.responses.append([
        model_tool_call(),
        model_answer(),
    ])

    assert run_command(case) == 0

    captured = capsys.readouterr()

    run, checkpoint = first_run(case)

    assert run.status == RunStatus.COMPLETED

    assert run.attempted_model_rounds == 2
    assert run.committed_tool_results == 1

    assert checkpoint.execution_cursor == (
        "final_answer"
    )

    assert FINAL_ANSWER in captured.out

    assert (
        f"Run ID: {run.run_id}"
        in captured.err
    )

    assert (
        f"Session ID: {run.session_id}"
        in captured.err
    )

    # query commands must work without provider configuration
    def forbidden_settings():
        raise AssertionError(
            "query unexpectedly loaded provider settings"
        )

    monkeypatch.setattr(
        state_cli,
        "load_settings",
        forbidden_settings,
    )

    assert query_command(
        case,
        "sessions",
    ) == 0

    sessions = json.loads(
        capsys.readouterr().out
    )

    assert len(sessions) == 1

    assert sessions[0]["session_id"] == str(
        run.session_id
    )

    assert query_command(
        case,
        "runs",
        run.session_id,
    ) == 0

    runs = json.loads(
        capsys.readouterr().out
    )

    assert runs[0]["run_id"] == str(
        run.run_id
    )

    assert query_command(
        case,
        "inspect",
        run.run_id,
    ) == 0

    output = capsys.readouterr().out

    status = json.loads(output)

    assert status["status"] == "COMPLETED"

    assert status[
        "recovery_precheck"
    ]["blockers"] == [
        "terminal_run",
    ]

    assert status[
        "approval_template"
    ] is None

    # metadata queries must not disclose raw execution content
    assert TASK not in output
    assert FINAL_ANSWER not in output
    assert "synthetic-test-key" not in output
    assert "return a - b" not in output

    assert query_command(
        case,
        "answer",
        run.run_id,
    ) == 0

    assert (
        capsys.readouterr().out.strip()
        == FINAL_ANSWER
    )

    assert len(case.providers) == 1


def test_cli_session_reuse(
    case,
    capsys,
):
    case.responses.extend([
        [model_answer()],
        [model_answer("Second execution")],
    ])

    assert run_command(case) == 0

    capsys.readouterr()

    first, checkpoint = first_run(case)

    assert run_command(
        case,
        "--session-id",
        str(first.session_id),
    ) == 0

    capsys.readouterr()

    with SQLiteStore(
        case.database
    ) as store:

        sessions = store.list_sessions()

        assert len(sessions) == 1

        runs = store.list_runs(
            first.session_id
        )

        assert len(runs) == 2

        assert len({
            run.run_id
            for run in runs
        }) == 2

        assert all(
            run.status == RunStatus.COMPLETED
            for run in runs
        )


@pytest.mark.parametrize(
    "command",
    [
        "sessions",
        "runs",
        "inspect",
        "answer",
    ],
)
def test_query_missing_database(
    case,
    capsys,
    command,
):
    extra = (
        []
        if command == "sessions"
        else [uuid4()]
    )

    assert query_command(
        case,
        command,
        *extra,
    ) == 1

    assert (
        "state database does not exist"
        in capsys.readouterr().err
    )

    assert not case.database.exists()
    assert case.providers == []


def test_incomplete_approval_rejected(
    case,
    tmp_path,
    capsys,
):
    path = tmp_path / "approval.json"

    path.write_text(
        '{"executor_quiescence": ""}',
        encoding="utf-8",
    )

    assert resume_command(
        case,
        uuid4(),
        path,
    ) == 1

    assert (
        "invalid or incomplete takeover approval"
        in capsys.readouterr().err
    )

    assert not case.database.exists()
    assert case.providers == []


def test_unknown_model_outcome_inspection(
    case,
    capsys,
    monkeypatch,
):
    case.responses.append([
        RuntimeError(
            "synthetic provider interruption"
        ),
    ])

    assert run_command(case) == 1

    captured = capsys.readouterr()

    run, checkpoint = first_run(case)

    assert (
        f"Run ID: {run.run_id}"
        in captured.err
    )

    assert run.status == RunStatus.INTERRUPTED

    assert (
        checkpoint.execution_cursor
        == "model_in_flight"
    )

    expire_lease(
        monkeypatch,
        run,
    )

    assert query_command(
        case,
        "inspect",
        run.run_id,
    ) == 0

    result = json.loads(
        capsys.readouterr().out
    )

    assert (
        "unknown_model_outcome"
        in result[
            "recovery_precheck"
        ]["blockers"]
    )

    assert result[
        "approval_template"
    ] is None

    assert query_command(
        case,
        "answer",
        run.run_id,
    ) == 1

    assert (
        "no committed final answer"
        in capsys.readouterr().err
    )


def test_cli_resume_preserves_history(
    case,
    tmp_path,
    capsys,
    monkeypatch,
):
    case.responses.append([
        model_tool_call(),
    ])

    original = (
        PersistentExecution.before_model
    )

    # stop after the first committed tool result
    with monkeypatch.context() as patch:

        def interrupt_before_second_model(
            self,
            number,
            estimated_tokens,
        ):
            if number == 2:
                raise RuntimeError(
                    "synthetic safe interruption"
                )

            return original(
                self,
                number,
                estimated_tokens,
            )

        patch.setattr(
            PersistentExecution,
            "before_model",
            interrupt_before_second_model,
        )

        assert run_command(case) == 1

    capsys.readouterr()

    run, checkpoint = first_run(case)

    assert run.status == RunStatus.INTERRUPTED

    assert (
        checkpoint.execution_cursor
        == "tool_results_committed"
    )

    assert run.attempted_model_rounds == 1
    assert run.committed_tool_results == 1

    # an active lease must prevent takeover approval
    assert query_command(
        case,
        "inspect",
        run.run_id,
    ) == 0

    active = json.loads(
        capsys.readouterr().out
    )

    assert (
        "active_lease"
        in active[
            "recovery_precheck"
        ]["blockers"]
    )

    assert active["approval_template"] is None

    timestamp = expire_lease(
        monkeypatch,
        run,
    )

    assert query_command(
        case,
        "inspect",
        run.run_id,
    ) == 0

    inspected = json.loads(
        capsys.readouterr().out
    )

    assert inspected[
        "recovery_precheck"
    ]["takeover_candidate"]

    assert not inspected[
        "recovery_precheck"
    ]["execution_authorized"]

    template = inspected[
        "approval_template"
    ]

    assert template["approved_until"] is None

    assert template[
        "executor_quiescence"
    ] == ""

    approval_file = write_approval(
        tmp_path / "approval.json",
        template,
        timestamp,
    )

    case.responses.append([
        model_answer(),
    ])

    assert resume_command(
        case,
        run.run_id,
        approval_file,
    ) == 0

    output = capsys.readouterr()

    assert FINAL_ANSWER in output.out

    recovered, saved = first_run(case)

    assert recovered.run_id == run.run_id

    assert recovered.session_id == run.session_id

    assert recovered.status == RunStatus.COMPLETED

    assert (
        recovered.owner_epoch
        == run.owner_epoch + 1
    )

    assert recovered.attempted_model_rounds == 2
    assert recovered.completed_model_rounds == 2
    assert recovered.committed_tool_results == 1

    assert len(case.providers) == 2

    # only one new model call after resume
    assert len(
        case.providers[1].calls
    ) == 1

    assert saved.raw_history[
        :len(checkpoint.raw_history)
    ] == checkpoint.raw_history

    assert saved.execution_cursor == "final_answer"

    # a completed approval cannot be reused
    assert resume_command(
        case,
        run.run_id,
        approval_file,
    ) == 1

    assert len(case.providers) == 2


def test_cli_rejects_custom_endpoint(
    case,
    capsys,
):
    case.settings.base_url = (
        "https://example.invalid"
    )

    assert run_command(case) == 1

    assert (
        "official DeepSeek endpoint"
        in capsys.readouterr().err
    )

    assert not case.database.exists()
    assert case.providers == []


def test_cli_rejects_database_inside_workspace(
    case,
    capsys,
):
    case.database = (
        case.workspace / "state.db"
    )

    assert run_command(case) == 1

    assert (
        "database must be outside workspace"
        in capsys.readouterr().err
    )

    assert not case.database.exists()


def test_cli_mcp_persistent_execution(
    case,
    capsys,
):
    case.responses.append([
        model_tool_call(
            "mcp__filesystem__read_file"
        ),
        model_answer(),
    ])

    assert run_command(
        case,
        "--mcp",
    ) == 0

    capsys.readouterr()

    run, checkpoint = first_run(case)

    assert run.status == RunStatus.COMPLETED

    assert (
        run.execution_config.tool_mode
        == "mcp"
    )

    assert run.committed_tool_results == 1

    assert (
        checkpoint.execution_cursor
        == "final_answer"
    )


def test_cli_bm25_persistent_execution(
    case,
    capsys,
):
    case.responses.append([
        model_answer(),
    ])

    assert run_command(
        case,
        "--retrieval",
        "bm25",
        "--token-budget",
        "12000",
    ) == 0

    capsys.readouterr()

    run, checkpoint = first_run(case)

    assert (
        run.execution_config.retrieval
        == "bm25"
    )

    assert (
        run.execution_config.token_budget
        == 12000
    )

    assert checkpoint.initial_evidence


@pytest.mark.parametrize(
    "max_retries",
    [
        -1,
        True,
        "1",
    ],
)
def test_invalid_provider_retry_policy(
    max_retries,
):
    from devagent.providers.deepseek import (
        DeepSeekProvider,
    )

    with pytest.raises(
        ValueError,
        match="max_retries",
    ):
        DeepSeekProvider(
            None,
            max_retries=max_retries,
        )