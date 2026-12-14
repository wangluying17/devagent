import json

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import anyio
import pytest

from devagent.context.engine import create_context_engine

from devagent.memory.models import (
    EventType,
    RunStatus,
)
from devagent.memory.recovery import InvalidRecoveryState
from devagent.memory.recovery_takeover import TakeoverApproval
from devagent.memory.sqlite_store import SQLiteStore
from devagent.memory.store import IntegrityViolation

from devagent.runtime.harness import (
    ExecutionFailure,
    run_local_agent,
    run_mcp_agent,
)
from devagent.runtime.loop import (
    Agent,
    DEFAULT_SYSTEM_PROMPT,
    MaxStepsExceeded,
)
from devagent.runtime.metrics import TokenUsage
from devagent.runtime.persistence import (
    PersistenceOptions,
    PersistentExecution,
)


TASK = "Inspect main.py and explain the value."

SYSTEM = DEFAULT_SYSTEM_PROMPT


def answer(content="The value is 1."):
    return {
        "role": "assistant",
        "content": content,
    }


def tool_response(
    call_id="read",
    name="read_file",
):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps({
                        "path": "main.py",
                    }),
                },
            }
        ],
    }


class FakeProvider:
    model = "test-model"

    def __init__(self, responses):
        self.responses = list(responses)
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


class FakeRegistry:

    def __init__(self, workspace):
        self.workspace = Path(workspace)
        self.calls = []

    def schemas(self):
        return [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a source file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {
                                "type": "string",
                            },
                        },
                        "required": ["path"],
                    },
                },
            }
        ]

    def execute(self, name, arguments):
        self.calls.append(
            (name, arguments)
        )

        path = json.loads(arguments)["path"]

        return json.dumps({
            "ok": True,
            "data": (
                self.workspace / path
            ).read_text(
                encoding="utf-8"
            ),
        })


@pytest.fixture
def case(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    (workspace / "main.py").write_text(
        "value = 1\n",
        encoding="utf-8",
    )

    workspace = workspace.resolve()

    options = PersistenceOptions(
        database=tmp_path / "runtime.db",
        workspace=workspace,
        provider="fake",
        model="test-model",
        allow_sensitive=True,
    )

    return workspace, options


def load_run(options, run_id):
    with SQLiteStore(
        options.database
    ) as store:

        return (
            store.get_run(run_id),
            store.latest_checkpoint(run_id),
            store.list_events(
                run_id,
                limit=1000,
            ),
        )


def expire_and_approve(
    monkeypatch,
    run,
    checkpoint,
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

    return TakeoverApproval(
        run_id=run.run_id,
        run_version=run.version,
        previous_owner_id=run.owner_id,
        previous_owner_epoch=run.owner_epoch,
        checkpoint_id=checkpoint.checkpoint_id,
        through_seq=checkpoint.through_seq,
        new_owner_id=uuid4(),
        approved_until=(
            timestamp + timedelta(minutes=2)
        ),
        executor_quiescence=(
            "synthetic test executor check"
        ),
        external_operations_quiescence=(
            "synthetic test external check"
        ),
        uncertain_side_effects=(
            "synthetic test side effect check"
        ),
    )


def test_nonpersistent_mode_unchanged(case):
    workspace, options = case

    result = run_local_agent(
        FakeProvider([answer()]),
        FakeRegistry(workspace),
        TASK,
        8,
        SYSTEM,
    )

    assert result.answer == "The value is 1."
    assert result.run_id is None
    assert result.session_id is None

    assert not options.database.exists()


def test_persistence_requires_consent(case):
    workspace, options = case

    provider = FakeProvider([answer()])

    options = replace(
        options,
        allow_sensitive=False,
    )

    with pytest.raises(ExecutionFailure) as failure:
        run_local_agent(
            provider,
            FakeRegistry(workspace),
            TASK,
            8,
            SYSTEM,
            persistence=options,
        )

    assert isinstance(
        failure.value.cause,
        IntegrityViolation,
    )

    assert provider.calls == []
    assert not options.database.exists()


def test_persistent_final_answer(case):
    workspace, options = case

    provider = FakeProvider([answer()])

    result = run_local_agent(
        provider,
        FakeRegistry(workspace),
        TASK,
        8,
        SYSTEM,
        persistence=options,
    )

    run, checkpoint, events = load_run(
        options,
        result.run_id,
    )

    assert result.steps == 1
    assert result.session_id == run.session_id

    assert run.status == RunStatus.COMPLETED
    assert run.attempted_model_rounds == 1
    assert run.completed_model_rounds == 1

    assert checkpoint.execution_cursor == "final_answer"

    assert (
        checkpoint.raw_history[-1]["content"]
        == result.answer
    )

    assert checkpoint.usage["total_tokens"] == 9

    assert [
        event.event_type
        for event in events[-3:]
    ] == [
        EventType.MODEL_FINISHED,
        EventType.RUN_COMPLETED,
        EventType.CHECKPOINT_CREATED,
    ]


@pytest.mark.parametrize("max_steps", [2, 8])
def test_persistent_tool_execution(case, max_steps):
    workspace, options = case

    provider = FakeProvider([
        tool_response(),
        answer(),
    ])

    registry = FakeRegistry(workspace)

    result = run_local_agent(
        provider,
        registry,
        TASK,
        max_steps,
        SYSTEM,
        persistence=options,
    )

    run, checkpoint, events = load_run(
        options,
        result.run_id,
    )

    assert run.status == RunStatus.COMPLETED
    assert run.attempted_model_rounds == 2
    assert run.completed_model_rounds == 2
    assert run.committed_tool_results == 1

    assert len(registry.calls) == 1
    assert len(checkpoint.round_metrics) == 2

    assert len(
        checkpoint.committed_tool_results
    ) == 1

    assert checkpoint.pending_tools == []

    assert result.tool_history == ["read_file"]

    assert provider.calls[0]["tools"] == registry.schemas()
    assert provider.calls[0]["tool_choice"] == "auto"
    if max_steps == 2:
        assert provider.calls[1]["tools"] is None
        assert provider.calls[1]["tool_choice"] is None
        assert [message["role"] for message in provider.calls[1]["messages"]] == [
            "system", "user"
        ]
    else:
        assert provider.calls[1]["tools"] == registry.schemas()
        assert provider.calls[1]["tool_choice"] == "auto"

    operation = UUID_for_tool(
        checkpoint,
        "1:read",
    )

    matching = [
        event.event_type
        for event in events
        if event.operation_id == operation
    ]

    assert matching == [
        EventType.TOOL_STARTED,
        EventType.TOOL_FINISHED,
    ]


def UUID_for_tool(checkpoint, key):
    from uuid import UUID

    return UUID(
        checkpoint.tool_operation_ids[key]
    )


def test_session_reuse(case):
    workspace, options = case

    first = run_local_agent(
        FakeProvider([answer()]),
        FakeRegistry(workspace),
        TASK,
        8,
        SYSTEM,
        persistence=options,
    )

    second = run_local_agent(
        FakeProvider([answer()]),
        FakeRegistry(workspace),
        TASK,
        8,
        SYSTEM,
        persistence=replace(
            options,
            session_id=first.session_id,
        ),
    )

    assert first.run_id != second.run_id

    assert (
        first.session_id
        == second.session_id
    )

    with SQLiteStore(
        options.database
    ) as store:

        assert len(
            store.list_runs(first.session_id)
        ) == 2


@pytest.mark.parametrize(
    "boundary",
    [
        "tools_pending",
        "tool_results_committed",
    ],
)
def test_runtime_resume(
    case,
    monkeypatch,
    boundary,
):
    workspace, options = case

    provider = FakeProvider([
        tool_response(),
        answer(),
    ])

    registry = FakeRegistry(workspace)

    # interrupt at a committed execution boundary
    with monkeypatch.context() as patch:

        if boundary == "tools_pending":
            def interrupt_before_tool(self, call):
                raise RuntimeError(
                    "synthetic interruption"
                )

            patch.setattr(
                PersistentExecution,
                "before_tool",
                interrupt_before_tool,
            )

        else:
            original = (
                PersistentExecution.before_model
            )

            def interrupt_before_model(
                self,
                number,
                estimated_tokens,
            ):
                if number == 2:
                    raise RuntimeError(
                        "synthetic interruption"
                    )

                return original(
                    self,
                    number,
                    estimated_tokens,
                )

            patch.setattr(
                PersistentExecution,
                "before_model",
                interrupt_before_model,
            )

        with pytest.raises(
            ExecutionFailure
        ) as failure:

            run_local_agent(
                provider,
                registry,
                TASK,
                8,
                SYSTEM,
                persistence=options,
            )

    run_id = failure.value.result.run_id

    run, checkpoint, _ = load_run(
        options,
        run_id,
    )

    assert run.status == RunStatus.INTERRUPTED

    assert checkpoint.execution_cursor == boundary

    assert run.attempted_model_rounds == 1

    assert len(provider.calls) == 1

    expected_before = (
        0
        if boundary == "tools_pending"
        else 1
    )

    assert len(registry.calls) == expected_before

    approval = expire_and_approve(
        monkeypatch,
        run,
        checkpoint,
    )

    resumed_provider = FakeProvider([
        answer(),
    ])

    result = run_local_agent(
        resumed_provider,
        registry,
        TASK,
        8,
        SYSTEM,
        persistence=replace(
            options,
            approval=approval,
        ),
    )

    final, saved, events = load_run(
        options,
        run_id,
    )

    assert result.run_id == run_id
    assert final.status == RunStatus.COMPLETED

    assert final.owner_epoch == (
        run.owner_epoch + 1
    )

    assert final.attempted_model_rounds == 2
    assert final.completed_model_rounds == 2

    assert final.committed_tool_results == 1

    # a previously committed model or tool must not be replayed
    assert len(resumed_provider.calls) == 1
    assert len(registry.calls) == 1

    assert result.steps == 2
    assert len(result.round_metrics) == 2

    assert sum(
        metric.usage.total_tokens
        for metric in result.round_metrics
    ) == 18

    assert saved.execution_cursor == "final_answer"

    assert [
        event.event_type
        for event in events
    ].count(
        EventType.MODEL_STARTED
    ) == 2

    assert [
        event.event_type
        for event in events
    ].count(
        EventType.TOOL_STARTED
    ) == 1


def test_unknown_model_outcome_blocks_resume(
    case,
    monkeypatch,
):
    workspace, options = case

    provider = FakeProvider([
        RuntimeError(
            "synthetic provider failure"
        ),
    ])

    with pytest.raises(
        ExecutionFailure
    ) as failure:

        run_local_agent(
            provider,
            FakeRegistry(workspace),
            TASK,
            8,
            SYSTEM,
            persistence=options,
        )

    run, checkpoint, _ = load_run(
        options,
        failure.value.result.run_id,
    )

    assert run.status == RunStatus.INTERRUPTED
    assert run.attempted_model_rounds == 1
    assert run.completed_model_rounds == 0

    assert (
        checkpoint.execution_cursor
        == "model_in_flight"
    )

    assert checkpoint.usage is None

    approval = expire_and_approve(
        monkeypatch,
        run,
        checkpoint,
    )

    resumed_provider = FakeProvider([
        answer(),
    ])

    with pytest.raises(
        ExecutionFailure
    ) as rejected:

        run_local_agent(
            resumed_provider,
            FakeRegistry(workspace),
            TASK,
            8,
            SYSTEM,
            persistence=replace(
                options,
                approval=approval,
            ),
        )

    assert isinstance(
        rejected.value.cause,
        InvalidRecoveryState,
    )

    assert resumed_provider.calls == []


def test_unknown_tool_outcome_blocks_resume(
    case,
    monkeypatch,
):
    workspace, options = case

    class BrokenRegistry(FakeRegistry):
        def execute(self, name, arguments):
            self.calls.append(
                (name, arguments)
            )

            raise RuntimeError(
                "synthetic tool interruption"
            )

    registry = BrokenRegistry(workspace)

    with pytest.raises(
        ExecutionFailure
    ) as failure:

        run_local_agent(
            FakeProvider([tool_response()]),
            registry,
            TASK,
            8,
            SYSTEM,
            persistence=options,
        )

    run, checkpoint, _ = load_run(
        options,
        failure.value.result.run_id,
    )

    assert run.status == RunStatus.INTERRUPTED

    assert checkpoint.execution_cursor == "tool_in_flight"
    assert checkpoint.committed_tool_count == 0

    approval = expire_and_approve(
        monkeypatch,
        run,
        checkpoint,
    )

    resumed_provider = FakeProvider([answer()])
    resumed_registry = FakeRegistry(workspace)

    with pytest.raises(ExecutionFailure):
        run_local_agent(
            resumed_provider,
            resumed_registry,
            TASK,
            8,
            SYSTEM,
            persistence=replace(
                options,
                approval=approval,
            ),
        )

    assert resumed_provider.calls == []
    assert resumed_registry.calls == []


def test_persistent_budget_exhaustion(case):
    workspace, options = case

    provider = FakeProvider([
        tool_response(),
    ])

    registry = FakeRegistry(workspace)

    with pytest.raises(
        ExecutionFailure
    ) as failure:

        run_local_agent(
            provider,
            registry,
            TASK,
            1,
            SYSTEM,
            persistence=options,
        )

    assert isinstance(
        failure.value.cause,
        MaxStepsExceeded,
    )

    run, checkpoint, events = load_run(
        options,
        failure.value.result.run_id,
    )

    assert run.status == RunStatus.FAILED

    assert run.attempted_model_rounds == 1
    assert run.completed_model_rounds == 1

    assert registry.calls == []

    assert not any(
        event.event_type == EventType.TOOL_STARTED
        for event in events
    )


def test_persistent_workspace_change(case):
    workspace, options = case

    class ChangingProvider(FakeProvider):
        def complete(
            self,
            messages,
            tools=None,
            tool_choice=None,
        ):
            response = super().complete(
                messages,
                tools,
                tool_choice,
            )

            (workspace / "main.py").write_text(
                "value = 2\n",
                encoding="utf-8",
            )

            return response

    provider = ChangingProvider([answer()])

    with pytest.raises(
        ExecutionFailure
    ) as failure:

        run_local_agent(
            provider,
            FakeRegistry(workspace),
            TASK,
            8,
            SYSTEM,
            persistence=options,
        )

    assert isinstance(
        failure.value.cause,
        InvalidRecoveryState,
    )

    run, checkpoint, _ = load_run(
        options,
        failure.value.result.run_id,
    )

    assert run.status == RunStatus.INTERRUPTED

    assert (
        checkpoint.execution_cursor
        == "model_in_flight"
    )


def test_persistent_bm25_context(case):
    workspace, options = case

    engine = create_context_engine(
        workspace,
        mode="bm25",
        token_budget=12000,
    )

    result = run_local_agent(
        FakeProvider([answer()]),
        FakeRegistry(workspace),
        TASK,
        8,
        SYSTEM,
        context_engine=engine,
        persistence=options,
    )

    run, checkpoint, _ = load_run(
        options,
        result.run_id,
    )

    assert run.status == RunStatus.COMPLETED

    assert (
        run.execution_config.retrieval
        == "bm25"
    )

    assert checkpoint.initial_evidence

    assert checkpoint.initial_evidence[0][
        "chunk"
    ]["path"] == "main.py"


def test_persistent_mcp_execution(case):
    workspace, options = case

    provider = FakeProvider([
        tool_response(
            name="mcp__filesystem__read_file"
        ),
        answer(),
    ])

    async def execute():
        return await run_mcp_agent(
            provider,
            workspace,
            TASK,
            8,
            SYSTEM,
            persistence=replace(
                options,
                tool_mode="mcp",
            ),
        )

    result = anyio.run(execute)

    run, checkpoint, _ = load_run(
        options,
        result.run_id,
    )

    assert run.status == RunStatus.COMPLETED

    assert run.execution_config.tool_mode == "mcp"

    assert run.committed_tool_results == 1

    assert checkpoint.execution_cursor == "final_answer"

    assert result.tool_history == [
        "mcp__filesystem__read_file"
    ]
