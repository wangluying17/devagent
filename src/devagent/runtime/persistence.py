import json

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID, uuid4

from devagent.context.budget import BudgetConfig
from devagent.context.compressor import CompressionConfig
from devagent.context.finalization import (
    EvidenceDiagnostic,
    FinalizationDiagnostics,
)
from devagent.context.models import CodeChunk, RetrievalHit
from devagent.context.token_counter import Utf8TokenEstimator

from devagent.memory.checkpoint import configuration_fingerprint
from devagent.memory.models import (
    Checkpoint,
    ExecutionConfig,
    ExecutionEvent,
    EventType,
    Run,
    RunStatus,
    Session,
)
from devagent.memory.recovery import InvalidRecoveryState
from devagent.memory.recovery_config import text_fingerprint
from devagent.memory.recovery_takeover import TakeoverApproval
from devagent.memory.recovery_workspace import workspace_fingerprint
from devagent.memory.sqlite_store import SQLiteStore
from devagent.memory.store import IntegrityViolation

from devagent.runtime.metrics import RoundMetrics, TokenUsage
from devagent.runtime.state import transition_run


LEASE_DURATION = timedelta(minutes=5)
RENEWAL_THRESHOLD = timedelta(minutes=2)


@dataclass(frozen=True)
class PersistenceOptions:
    database: str | Path
    workspace: str | Path
    provider: str
    model: str

    allow_sensitive: bool = False
    tool_mode: str = "local"

    session_id: UUID | None = None

    skill_identifier: str | None = None
    skill_digest: str | None = None
    embedding_model: str | None = None

    approval: TakeoverApproval | None = field(
        default=None,
        repr=False,
    )


def _now():
    return datetime.now(timezone.utc)


def _json_copy(value):
    return json.loads(
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
        )
    )


def schema_fingerprint(schemas):
    encoded = json.dumps(
        schemas,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )

    return text_fingerprint(encoded)


def _serialize_metrics(metric):
    return _json_copy(asdict(metric))


def _restore_metrics(records):
    restored = []

    for record in records:
        values = deepcopy(record)

        usage = values.get("usage")

        values["usage"] = (
            TokenUsage(**usage)
            if usage is not None
            else None
        )

        diagnostics = values.get(
            "finalization_diagnostics"
        )

        if diagnostics is not None:
            diagnostics["entries"] = tuple(
                EvidenceDiagnostic(**entry)
                for entry in diagnostics["entries"]
            )

            values["finalization_diagnostics"] = (
                FinalizationDiagnostics(**diagnostics)
            )

        restored.append(
            RoundMetrics(**values)
        )

    return restored


def _serialize_evidence(packed):
    if packed is None:
        return []

    return [
        _json_copy(asdict(hit))
        for hit in packed.hits
    ]


def _restore_evidence(records):
    return [
        RetrievalHit(
            chunk=CodeChunk(**record["chunk"]),
            score=record["score"],
            source_ranks=tuple(
                tuple(item)
                for item in record["source_ranks"]
            ),
        )
        for record in records
    ]


class PersistentExecution:
    """coordinate durable execution boundaries for one agent run."""

    def __init__(self, options, agent, task):
        if not isinstance(options, PersistenceOptions):
            raise TypeError("invalid persistence options")

        if options.allow_sensitive is not True:
            raise IntegrityViolation(
                "explicit persistence consent is required"
            )

        if options.approval is not None:
            if not isinstance(
                options.approval,
                TakeoverApproval,
            ):
                raise TypeError(
                    "invalid takeover approval"
                )

            if options.session_id is not None:
                raise ValueError(
                    "cannot select a new session during resume"
                )

        self.options = options
        self.agent = agent
        self.task = task

        self.workspace = Path(
            options.workspace
        ).resolve(strict=True)

        self.database = Path(
            options.database
        ).resolve()

        # keep execution databases outside the scanned workspace
        if self.database.is_relative_to(self.workspace):
            raise ValueError(
                "database must be outside workspace"
            )

        self.store = None
        self.run = None
        self.checkpoint = None

        self.config = None
        self.manifest = None
        self.workspace_digest = None

    @property
    def resuming(self):
        return self.options.approval is not None

    def __enter__(self):
        self.store = SQLiteStore(self.database)
        return self

    def __exit__(self, error_type, error, traceback):
        try:
            if error is not None:
                try:
                    self.interrupt()

                except Exception:
                    # retain the original failure and durable snapshot
                    error.add_note(
                        "Unable to persist interruption; "
                        "inspect the last committed checkpoint."
                    )
        finally:
            self.store.close()

        return False

    def configure(self, schemas):
        from devagent.mcp.adapter import UnifiedToolRegistry

        options = self.options
        engine = self.agent.context_engine

        actual_mode = (
            "mcp"
            if isinstance(
                self.agent.registry,
                UnifiedToolRegistry,
            )
            else "local"
        )

        if options.tool_mode != actual_mode:
            raise InvalidRecoveryState(
                "tool mode does not match registry"
            )

        actual_model = getattr(
            self.agent.provider,
            "model",
            None,
        )

        if (
            isinstance(actual_model, str)
            and actual_model != options.model
        ):
            raise InvalidRecoveryState(
                "provider model identity mismatch"
            )

        if options.provider == "unspecified":
            raise ValueError(
                "provider identity is required"
            )

        if options.model == "unspecified":
            raise ValueError(
                "model identity is required"
            )

        # phase 4 supports read-only filesystem tools
        allowed_tools = {
            "read_file",
            "list_files",
            "mcp__filesystem__read_file",
            "mcp__filesystem__list_files",
        }

        for schema in schemas:
            name = schema["function"]["name"]

            if name not in allowed_tools:
                raise InvalidRecoveryState(
                    "unsupported persistent tool"
                )

        retrieval = "none"
        token_budget = None
        reserved_output = 2048

        if engine is not None:
            retrieval = engine.mode

            budget = engine.budget.config

            token_budget = budget.total_tokens
            reserved_output = budget.reserved_output_tokens

            # reject context policies not represented by the fingerprint
            expected_budget = BudgetConfig(
                total_tokens=token_budget,
                reserved_output_tokens=reserved_output,
            )

            if (
                budget != expected_budget
                or reserved_output != 2048
                or type(engine.budget.counter)
                is not Utf8TokenEstimator
                or engine.compressor.config
                != CompressionConfig()
            ):
                raise InvalidRecoveryState(
                    "unsupported persistent context policy"
                )

        if retrieval not in {
            "none",
            "bm25",
            "embedding",
            "hybrid",
        }:
            raise InvalidRecoveryState(
                "unsupported retrieval mode"
            )

        if (
            (options.skill_identifier is None)
            != (options.skill_digest is None)
        ):
            raise InvalidRecoveryState(
                "skill identity and digest must be paired"
            )

        semantic = retrieval in {
            "embedding",
            "hybrid",
        }

        if semantic != bool(options.embedding_model):
            raise InvalidRecoveryState(
                "embedding identity does not match retrieval"
            )

        self.config = ExecutionConfig(
            provider=options.provider,
            model=options.model,
            skill=options.skill_identifier,
            retrieval=retrieval,
            tool_mode=options.tool_mode,
            token_budget=token_budget,
            reserved_output_tokens=reserved_output,
            tool_schema_fingerprint=schema_fingerprint(
                schemas
            ),
        )

        self.manifest = {
            "provider": self.config.provider,
            "model": self.config.model,
            "retrieval": retrieval,
            "max_steps": self.agent.max_steps,
            "token_budget": token_budget,
            "workspace_identifier": str(self.workspace),
            "system_prompt_digest": text_fingerprint(
                self.agent.system_prompt
            ),
            "skill_identifier": options.skill_identifier,
            "skill_digest": options.skill_digest,
            "tool_schema_digest": (
                self.config.tool_schema_fingerprint
            ),
            "embedding_model": options.embedding_model,
            "reserved_output_tokens": reserved_output,
        }

        # validate fingerprint inputs before any external invocation
        configuration_fingerprint(**self.manifest)

        self.workspace_digest = workspace_fingerprint(
            self.options.workspace
        )

    def _verify_workspace(self):
        if (
            workspace_fingerprint(self.workspace)
            != self.workspace_digest
        ):
            raise InvalidRecoveryState(
                "workspace changed during execution"
            )

    def _event(self, kind, **fields):
        return ExecutionEvent(
            run_id=self.run.run_id,
            seq=1,
            event_type=kind,
            **fields,
        )

    def start(self, messages, packed):
        self._verify_workspace()

        # create the session, run and first checkpoint together
        with self.store.transaction():

            if self.options.session_id is None:
                session = Session(
                    retention_policy="explicit",
                    privacy_policy="local-opt-in",
                )

                self.store.create_session(session)

            else:
                session = self.store.get_session(
                    self.options.session_id
                )

            run = Run(
                session_id=session.session_id,
                task=self.task,
                workspace=str(self.workspace),
                execution_config=self.config,
                max_steps=self.agent.max_steps,
            )

            self.store.create_run_with_event(
                run,
                ExecutionEvent(
                    run_id=run.run_id,
                    seq=1,
                    event_type=EventType.RUN_CREATED,
                ),
            )

            owner = uuid4()

            owned = self.store.acquire_run(
                run.run_id,
                run.version,
                owner,
                _now() + LEASE_DURATION,
            )

            target = transition_run(
                owned,
                RunStatus.RUNNING,
                now=max(
                    _now(),
                    owned.updated_at,
                ),
            )

            evidence = _serialize_evidence(packed)

            draft = Checkpoint(
                run_id=run.run_id,
                through_seq=1,
                current_round=0,
                execution_cursor="before_model",
                configuration_fingerprint=(
                    configuration_fingerprint(
                        **self.manifest
                    )
                ),
                fingerprint_manifest=self.manifest,
                workspace_fingerprint=self.workspace_digest,
                raw_history=deepcopy(messages),
                initial_evidence=evidence,
                active_evidence=[],
                original_task=self.task,
                original_system_prompt=(
                    self.agent.system_prompt
                ),
            )

            saved = self.store.save_checkpoint(
                draft,
                owned.version,
                owner,
                owned.owner_epoch,
                run=target,
                event=ExecutionEvent(
                    run_id=run.run_id,
                    seq=1,
                    event_type=EventType.RUN_STARTED,
                ),
                allow_sensitive=True,
            )

        self.run = target
        self.checkpoint = saved

    def resume(self, schemas):
        approval = self.options.approval

        old = self.store.get_run(
            approval.run_id
        )

        checkpoint = self.store.latest_checkpoint(
            approval.run_id
        )

        if checkpoint is None:
            raise InvalidRecoveryState(
                "missing recovery checkpoint"
            )

        if old.task != self.task:
            raise InvalidRecoveryState(
                "resume task does not match original task"
            )

        if checkpoint.checkpoint_id != approval.checkpoint_id:
            raise InvalidRecoveryState(
                "resume checkpoint has changed"
            )

        messages = deepcopy(checkpoint.raw_history)

        hits = _restore_evidence(
            checkpoint.initial_evidence
        )

        engine = self.agent.context_engine
        packed = None

        if engine is not None:
            # restore previously selected evidence without reretrieval
            packed = engine.budget.pack(
                messages[:2],
                schemas if old.max_steps > 1 else [],
                hits,
            )

            if tuple(hits) != packed.hits:
                raise InvalidRecoveryState(
                    "original evidence cannot be restored"
                )

        elif hits:
            raise InvalidRecoveryState(
                "context engine is required for recovery"
            )

        metrics = _restore_metrics(
            checkpoint.round_metrics
        )

        self._verify_workspace()

        resumed, saved = self.store.takeover_run(
            old.run_id,
            approval,
            _now() + LEASE_DURATION,
            current_config=self.config,
            current_max_steps=self.agent.max_steps,
            workspace=self.workspace,
            current_system_prompt=self.agent.system_prompt,
            current_skill_digest=(
                self.options.skill_digest
            ),
            current_embedding_model=(
                self.options.embedding_model
            ),
            allow_sensitive=True,
        )

        self.run = resumed
        self.checkpoint = saved

        return (
            messages,
            packed,
            metrics,
            deepcopy(saved.pending_tools),
        )

    def _assert_current(self):
        current = self.store.get_run(
            self.run.run_id
        )

        checkpoint = self.store.latest_checkpoint(
            self.run.run_id
        )

        latest = self.store.latest_event(
            self.run.run_id
        )

        if (
            current != self.run
            or checkpoint != self.checkpoint
            or latest is None
            or latest.seq != self.checkpoint.through_seq
        ):
            raise InvalidRecoveryState(
                "persistent execution state has changed"
            )

    def _fence(self):
        self.store.check_run_fence(
            self.run.run_id,
            self.run.version,
            self.run.owner_id,
            self.run.owner_epoch,
        )

    def _ready(self):
        self._verify_workspace()

        with self.store.transaction():
            self._assert_current()
            self._fence()

            run = self.run
            checkpoint = self.checkpoint

            # renew before starting another external operation
            if (
                run.lease_until - _now()
                <= RENEWAL_THRESHOLD
            ):
                run, checkpoint = (
                    self.store.renew_run_lease(
                        run.run_id,
                        run.version,
                        run.owner_id,
                        run.owner_epoch,
                        _now() + LEASE_DURATION,
                        allow_sensitive=True,
                    )
                )

        self.run = run
        self.checkpoint = checkpoint

    def _advance(self, **changes):
        return Run.model_validate({
            **self.run.model_dump(),
            "version": self.run.version + 1,
            "updated_at": max(
                _now(),
                self.run.updated_at,
            ),
            **changes,
        })

    def _transition(self, destination, **changes):
        target = transition_run(
            self.run,
            destination,
            now=max(
                _now(),
                self.run.updated_at,
            ),
        )

        return Run.model_validate({
            **target.model_dump(),
            **changes,
        })

    def _draft(self, target, **changes):
        return self.checkpoint.model_copy(
            deep=True,
            update={
                "checkpoint_id": uuid4(),
                "created_at": max(
                    _now(),
                    self.checkpoint.created_at,
                ),
                "checksum": None,
                "run_version": target.version,
                "run_status": target.status,
                "current_round": (
                    target.attempted_model_rounds
                ),
                "attempted_model_rounds": (
                    target.attempted_model_rounds
                ),
                "completed_model_rounds": (
                    target.completed_model_rounds
                ),
                "committed_tool_count": (
                    target.committed_tool_results
                ),
                **changes,
            },
        )

    def _commit(self, target, event, **changes):
        draft = self._draft(
            target,
            **changes,
        )

        with self.store.transaction():
            self._assert_current()

            saved = self.store.save_checkpoint(
                draft,
                self.run.version,
                self.run.owner_id,
                self.run.owner_epoch,
                run=target,
                event=event,
                allow_sensitive=True,
            )

        self.run = target
        self.checkpoint = saved

    def before_model(self, number, estimated_tokens):
        self._ready()

        if self.checkpoint.execution_cursor not in {
            "before_model",
            "tool_results_committed",
        }:
            raise InvalidRecoveryState(
                "model invocation is not at a safe boundary"
            )

        if (
            number != self.run.attempted_model_rounds + 1
            or number > self.run.max_steps
        ):
            raise InvalidRecoveryState(
                "invalid persistent model round"
            )

        operation = uuid4()

        target = self._advance(
            attempted_model_rounds=number
        )

        self._commit(
            target,
            self._event(
                EventType.MODEL_STARTED,
                operation_id=operation,
                round_number=number,
                payload={
                    "estimated_input_tokens": estimated_tokens,
                },
            ),
            execution_cursor="model_in_flight",
            in_flight_operation_id=operation,
        )

        self._fence()

    def after_model(
        self,
        response,
        metrics,
        *,
        final_answer=False,
    ):
        self._verify_workspace()

        cp = self.checkpoint

        if cp.execution_cursor != "model_in_flight":
            raise InvalidRecoveryState(
                "no matching model invocation"
            )

        operation = cp.in_flight_operation_id
        number = self.run.attempted_model_rounds

        metric = _serialize_metrics(metrics)
        usage = metric["usage"]

        calls = response.get("tool_calls") or []

        tool_ids = dict(
            cp.tool_operation_ids
        )

        for call in calls:
            key = f"{number}:{call['id']}"

            if key in tool_ids:
                raise InvalidRecoveryState(
                    "duplicate tool operation"
                )

            tool_ids[key] = str(uuid4())

        target = self._advance(
            completed_model_rounds=number
        )

        event = self._event(
            EventType.MODEL_FINISHED,
            operation_id=operation,
            round_number=number,
            payload={"usage": usage},
        )

        changes = {
            "raw_history": [
                *cp.raw_history,
                deepcopy(response),
            ],
            "committed_model_responses": [
                *cp.committed_model_responses,
                deepcopy(response),
            ],
            "model_operation_id": operation,
            "model_operation_ids": [
                *cp.model_operation_ids,
                str(operation),
            ],
            "tool_operation_ids": tool_ids,
            "pending_tools": deepcopy(calls),
            "round_metrics": [
                *cp.round_metrics,
                metric,
            ],
            "usage": usage,
            "in_flight_operation_id": None,
            "in_flight_tool_call_id": None,
        }

        if not final_answer:
            self._commit(
                target,
                event,
                execution_cursor=(
                    "tools_pending"
                    if calls
                    else "model_response_committed"
                ),
                **changes,
            )

            return

        if calls:
            raise InvalidRecoveryState(
                "final answer cannot contain tool calls"
            )

        # persist the final response and terminal status atomically
        completed = transition_run(
            target,
            RunStatus.COMPLETED,
            now=max(
                _now(),
                target.updated_at,
            ),
        )

        draft = self._draft(
            completed,
            execution_cursor="final_answer",
            **changes,
        )

        with self.store.transaction():
            self._assert_current()

            self.store.update_run(
                target,
                self.run.version,
                self.run.owner_id,
                self.run.owner_epoch,
            )

            self.store.append_event(
                event,
                target.owner_id,
                target.owner_epoch,
            )

            saved = self.store.save_checkpoint(
                draft,
                target.version,
                target.owner_id,
                target.owner_epoch,
                run=completed,
                event=self._event(
                    EventType.RUN_COMPLETED
                ),
                allow_sensitive=True,
            )

        self.run = completed
        self.checkpoint = saved

    def before_tool(self, call):
        self._ready()

        cp = self.checkpoint

        if (
            cp.execution_cursor != "tools_pending"
            or not cp.pending_tools
            or cp.pending_tools[0] != call
        ):
            raise InvalidRecoveryState(
                "tool is not the next pending invocation"
            )

        if (
            self.run.attempted_model_rounds
            >= self.run.max_steps
        ):
            raise InvalidRecoveryState(
                "no model round remains after tool execution"
            )

        number = self.run.completed_model_rounds

        call_id = call["id"]
        key = f"{number}:{call_id}"

        operation = UUID(
            cp.tool_operation_ids[key]
        )

        target = self._transition(
            RunStatus.WAITING_TOOL
        )

        self._commit(
            target,
            self._event(
                EventType.TOOL_STARTED,
                operation_id=operation,
                round_number=number,
                tool_call_id=call_id,
            ),
            execution_cursor="tool_in_flight",
            pending_tools=deepcopy(
                cp.pending_tools[1:]
            ),
            in_flight_operation_id=operation,
            in_flight_tool_call_id=call_id,
        )

        self._fence()

    def after_tool(self, message):
        self._verify_workspace()

        cp = self.checkpoint

        if (
            cp.execution_cursor != "tool_in_flight"
            or message["tool_call_id"]
            != cp.in_flight_tool_call_id
        ):
            raise InvalidRecoveryState(
                "tool result correlation mismatch"
            )

        content = message["content"]

        try:
            payload = json.loads(content)

            ok = (
                payload.get("ok")
                if isinstance(payload, dict)
                else None
            )

        except (TypeError, ValueError, RecursionError):
            ok = None

        if ok is True:
            kind = EventType.TOOL_FINISHED
            outcome = "success"

        elif ok is False:
            kind = EventType.TOOL_FAILED
            outcome = "error"

        else:
            kind = EventType.TOOL_FINISHED
            outcome = "unknown"

        target = self._transition(
            RunStatus.RUNNING,
            committed_tool_results=(
                self.run.committed_tool_results + 1
            ),
        )

        self._commit(
            target,
            self._event(
                kind,
                operation_id=cp.in_flight_operation_id,
                round_number=self.run.completed_model_rounds,
                tool_call_id=cp.in_flight_tool_call_id,
                payload={
                    "outcome": outcome,
                    "result_bytes": len(
                        content.encode("utf-8")
                    ),
                },
            ),
            execution_cursor=(
                "tools_pending"
                if cp.pending_tools
                else "tool_results_committed"
            ),
            raw_history=[
                *cp.raw_history,
                deepcopy(message),
            ],
            committed_tool_results=[
                *cp.committed_tool_results,
                deepcopy(message),
            ],
            in_flight_operation_id=None,
            in_flight_tool_call_id=None,
        )

        # persistent mode stops rather than continuing uncertain effects
        if ok is not True:
            raise InvalidRecoveryState(
                "tool outcome requires review"
            )

    def fail(self):
        if self.run is None:
            return

        if self.run.status in {
            RunStatus.FAILED,
            RunStatus.COMPLETED,
        }:
            return

        self._commit(
            self._transition(RunStatus.FAILED),
            self._event(EventType.RUN_FAILED),
        )

    def interrupt(self):
        if self.run is None:
            return

        if self.run.status not in {
            RunStatus.RUNNING,
            RunStatus.WAITING_TOOL,
        }:
            return

        # preserve the last durable execution boundary
        self._commit(
            self._transition(
                RunStatus.INTERRUPTED
            ),
            self._event(
                EventType.RUN_INTERRUPTED
            ),
        )