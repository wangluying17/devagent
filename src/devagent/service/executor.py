"""Safe blocking executor interface and a cooperative local simulation."""

from dataclasses import dataclass
import hashlib
import json
import re
import weakref
from threading import Event, Lock
from time import monotonic
from typing import Protocol

from .approvals import ApprovalOperation, ApprovalState
from .models import TaskStatus
from .registry import TaskRecord


_OUTCOME_STATUSES = frozenset({
    TaskStatus.COMPLETED, TaskStatus.FAILED,
    TaskStatus.CANCELLED, TaskStatus.INTERRUPTED,
})
_DIAGNOSTIC_CODES = frozenset({
    "simulated", "executor_failed", "executor_exception", "invalid_outcome",
    "cancelled_before_start", "cancelled_by_executor", "shutdown_cancelled",
})


@dataclass(frozen=True)
class ExecutionOutcome:
    status: TaskStatus
    diagnostic_code: str | None = None
    runtime_summary: dict | None = None

    def __post_init__(self):
        if not isinstance(self.status, TaskStatus) or self.status not in _OUTCOME_STATUSES:
            raise ValueError("invalid execution outcome")
        if self.diagnostic_code is not None and self.diagnostic_code not in _DIAGNOSTIC_CODES:
            raise ValueError("invalid diagnostic code")


class TaskExecutor(Protocol):
    def execute(self, record: TaskRecord, cancellation: Event) -> ExecutionOutcome:
        """Run one task, observing the supplied cooperative cancellation signal."""
        ...


class SimulatedTaskExecutor:
    """Simulate bounded work without invoking a model or modifying a workspace."""

    def __init__(self, duration: float = 0.1):
        if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not 0 <= duration <= 30:
            raise ValueError("invalid simulation duration")
        self.duration = duration

    def execute(self, record: TaskRecord, cancellation: Event) -> ExecutionOutcome:
        if cancellation.wait(self.duration):
            return ExecutionOutcome(TaskStatus.CANCELLED, "cancelled_by_executor")
        return ExecutionOutcome(TaskStatus.COMPLETED, "simulated")


class SimulatedApprovalExecutor:
    """Demonstrate two approvals without executing either operation."""

    def execute(self, record: TaskRecord, cancellation: Event) -> ExecutionOutcome:
        raise RuntimeError("approval coordinator is required")

    def execute_with_approval(self, record: TaskRecord, cancellation: Event, coordinator) -> ExecutionOutcome:
        operations = (
            (ApprovalOperation.APPLY_PATCH, "Synthetic patch preview: no files will be modified."),
            (ApprovalOperation.RUN_TESTS, "Synthetic test preview: no tests or commands will be run."),
        )
        for operation, preview in operations:
            if cancellation.is_set():
                return ExecutionOutcome(TaskStatus.CANCELLED, "cancelled_by_executor")
            canonical = json.dumps(
                {"task_id": str(record.summary.task_id), "workspace": str(record.workspace),
                 "operation": operation.value, "preview": preview},
                sort_keys=True, ensure_ascii=True, separators=(",", ":"),
            ).encode("utf-8")
            digest = hashlib.sha256(canonical).hexdigest()
            decision = coordinator.request(record.summary.task_id, operation, digest, preview, cancellation)
            if decision is ApprovalState.CANCELLED or cancellation.is_set():
                return ExecutionOutcome(TaskStatus.CANCELLED, "cancelled_by_executor")
            if decision is not ApprovalState.CONSUMED:
                return ExecutionOutcome(TaskStatus.FAILED, "executor_failed")
        if cancellation.is_set():
            return ExecutionOutcome(TaskStatus.CANCELLED, "cancelled_by_executor")
        return ExecutionOutcome(TaskStatus.COMPLETED, "simulated")


class _RuntimeCancelled(BaseException):
    """Stop at a safe boundary without being swallowed by the repair loop."""


def _check_cancel(cancellation):
    if cancellation.is_set():
        raise _RuntimeCancelled()


def _safe_preview(text, workspace):
    """Conservatively reject previews that cannot be safely displayed."""
    if str(workspace) in text:
        raise ValueError("approval preview is unsafe")
    if re.search(r"(?i)(?:password|passwd|secret|token|api[_-]?key|authorization|credential)\s*[=:]", text):
        raise ValueError("approval preview is unsafe")
    if re.search(r"-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:sk|ghp|github_pat)-[A-Za-z0-9_-]{12,}", text):
        raise ValueError("approval preview is unsafe")
    if re.search(r"\b[A-Za-z0-9+/=_-]{40,}\b", text):
        raise ValueError("approval preview is unsafe")
    for line in text.splitlines():
        if line.startswith(("--- ", "+++ ")):
            continue
        if not line.startswith(("+", "-", " ", "@@")):
            raise ValueError("approval preview is unsafe")
        content = line if line.startswith("@@") else line[1:]
        if any(char in content for char in "\"'#\\`"):
            raise ValueError("approval preview is unsafe")
        if re.search(r"(?:^|[\s=(])/(?:[A-Za-z0-9_.-]+/)+", content):
            raise ValueError("approval preview is unsafe")
        if re.search(r"\b\d{12,}\b", content):
            raise ValueError("approval preview is unsafe")
    return text


class RuntimeTaskExecutor:
    """Run existing coding repair with service approvals and bounded execution."""

    def __init__(self, workspace_root, provider_factory):
        from pathlib import Path
        self.workspace_root = Path(workspace_root).resolve(strict=True)
        self.provider_factory = provider_factory
        self._provider_lock = Lock()
        self._providers = {}

    def _new_provider(self):
        provider = self.provider_factory()
        if not callable(getattr(provider, "complete", None)):
            raise ValueError("invalid provider")
        with self._provider_lock:
            for key, reference in tuple(self._providers.items()):
                if isinstance(reference, weakref.ReferenceType) and reference() is None:
                    del self._providers[key]
            key = id(provider)
            previous = self._providers.get(key)
            existing = previous() if isinstance(previous, weakref.ReferenceType) else previous
            if existing is provider:
                raise ValueError("provider instances cannot be shared between tasks")
            if len(self._providers) >= 1000:
                raise ValueError("provider identity capacity reached")
            try:
                reference = weakref.ref(provider)
            except TypeError:
                reference = provider
            self._providers[key] = reference
        return provider

    def execute(self, record: TaskRecord, cancellation: Event) -> ExecutionOutcome:
        raise RuntimeError("approval coordinator is required")

    def execute_with_approval(self, record: TaskRecord, cancellation: Event, coordinator) -> ExecutionOutcome:
        from uuid import uuid4
        from devagent.coding.approval import ApprovalGate
        from devagent.coding.approved_actions import ApprovedCodingActions, PatchApproval, TestApproval
        from devagent.coding.models import CodingMode
        from devagent.coding.proposer import StructuredModelPatchProposer, parse_patch_proposal
        from devagent.coding.repair import RepairLoop
        from devagent.coding.repair_cli import MeteredProvider, result_summary, multi_agent_summary
        from devagent.service.config import ServiceConfig

        registry = coordinator.registry
        task_id = record.summary.task_id
        uncertain = False
        approval_outcome = None

        def begin(kind, operation=None):
            _check_cancel(cancellation)
            token = registry.begin_runtime_operation(task_id, kind, operation)
            if token is None:
                raise _RuntimeCancelled()
            return token

        class Provider(MeteredProvider):
            def complete(self, messages, *, tools=None, tool_choice=None):
                nonlocal uncertain
                if tools is not None or tool_choice is not None:
                    raise RuntimeError("repair provider cannot execute tools")
                _check_cancel(cancellation)
                if self.provider is None:
                    self.provider = executor._new_provider()
                _check_cancel(cancellation)
                if self.attempted >= request.model_call_limit:
                    raise RuntimeError("model call budget exhausted")
                token = begin("model")
                try:
                    result = super().complete(messages, tools=tools, tool_choice=tool_choice)
                except BaseException:
                    uncertain = True
                    registry.end_runtime_operation(task_id, token, False)
                    raise
                try:
                    registry.end_runtime_operation(task_id, token, True)
                except BaseException:
                    uncertain = True
                    raise
                return result

        class Actions(ApprovedCodingActions):
            def prepare_patch(self, diff):
                _check_cancel(cancellation)
                return super().prepare_patch(diff)

            def prepare_tests(self, **kwargs):
                _check_cancel(cancellation)
                return super().prepare_tests(**kwargs)

            def apply_patch(self, plan):
                nonlocal uncertain
                token = begin("tool", "apply_patch")
                try:
                    result = super().apply_patch(plan)
                except BaseException:
                    uncertain = True
                    registry.end_runtime_operation(task_id, token, False)
                    raise
                try:
                    registry.end_runtime_operation(task_id, token, True)
                except BaseException:
                    uncertain = True
                    raise
                return result

            def run_tests(self, plan):
                nonlocal uncertain
                token = begin("tool", "run_tests")
                try:
                    result = super().run_tests(plan)
                except BaseException:
                    uncertain = True
                    registry.end_runtime_operation(task_id, token, False)
                    raise
                try:
                    registry.end_runtime_operation(task_id, token, True)
                except BaseException:
                    uncertain = True
                    raise
                return result

        def reviewer(plan):
            nonlocal approval_outcome
            _check_cancel(cancellation)
            if isinstance(plan, PatchApproval):
                path, _ = parse_patch_proposal(plan.diff, record.editable_files)
                _safe_preview(plan.diff, record.workspace)
                preview = (f"Operation: apply_patch\nPath: {path}\n"
                           f"Operation digest: {plan.request.digest}\n"
                           f"Preview digest: {plan.preview_digest}\nUnified diff:\n{plan.diff}")
                operation = ApprovalOperation.APPLY_PATCH
            elif isinstance(plan, TestApproval):
                preview = (f"Operation: run_tests\nCommand: pytest\n"
                           f"Operation digest: {plan.request.digest}\nSource digest: {plan.source_digest}\n"
                           f"Timeout seconds: {plan.timeout_seconds}\nMemory MB: {plan.memory_mb}\n"
                           f"Maximum output bytes: {plan.max_output_bytes}\n")
                operation = ApprovalOperation.RUN_TESTS
            else:
                raise ValueError("unsupported approval plan")
            decision = coordinator.request(task_id, operation, plan.request.digest, preview, cancellation)
            if decision in {ApprovalState.DENIED, ApprovalState.EXPIRED}:
                approval_outcome = decision.value
            _check_cancel(cancellation)
            return decision is ApprovalState.CONSUMED

        try:
            _check_cancel(cancellation)
            from devagent.service.models import TaskCreate
            request = TaskCreate.model_validate(record.request.model_dump())
            if request.allow_model_data is not True:
                raise ValueError("model data consent is required")
            if tuple(request.editable_files) != record.editable_files:
                raise ValueError("editable files do not match the task")
            config = ServiceConfig(self.workspace_root)
            workspace = config.resolve_workspace(request.workspace)
            if workspace != record.workspace:
                raise ValueError("workspace changed")
            if config.resolve_editable_files(workspace, list(record.editable_files)) != record.editable_files:
                raise ValueError("editable files changed")
            _check_cancel(cancellation)
            gate = ApprovalGate(workspace, CodingMode.REPAIR, uuid4())
            actions = Actions(gate)
            executor = self
            provider = Provider(self.provider_factory)
            started = monotonic()
            if request.strategy == "multi":
                from devagent.orchestration.coding_workflow import run_multi_agent_repair
                multi = run_multi_agent_repair(
                    actions=actions, provider=provider, human_reviewer=reviewer,
                    task=request.task, editable_files=record.editable_files,
                    max_attempts=request.max_attempts,
                    max_model_calls=request.model_call_limit,
                    should_stop=cancellation.is_set,
                    stop_exception=_RuntimeCancelled,
                )
                result = multi.repair
            else:
                multi = None
                proposer = StructuredModelPatchProposer(provider)
                loop = RepairLoop(actions, proposer, reviewer, editable_files=record.editable_files,
                                  max_attempts=request.max_attempts, stop_exception=_RuntimeCancelled)
                result = loop.run(request.task)
            raw = result_summary(result, gate, provider, "structured", monotonic() - started)
            summary = {key: raw[key] for key in (
                "repair_verified", "model_attempts", "applied_patches", "write_attempted",
                "baseline", "latest", "comparison", "api_usage",
            )}
            summary["repair_status"] = raw["status"]
            summary["approval_outcome"] = approval_outcome
            if multi is not None:
                summary["multi_agent"] = multi_agent_summary(multi)
            if uncertain:
                return ExecutionOutcome(TaskStatus.INTERRUPTED, "executor_exception", summary)
            if cancellation.is_set() and result.status.value not in {"verified", "already_passing"}:
                return ExecutionOutcome(TaskStatus.CANCELLED, "cancelled_by_executor", summary)
            status = TaskStatus.COMPLETED if result.status.value in {"verified", "already_passing"} else TaskStatus.FAILED
            return ExecutionOutcome(status, None, summary)
        except _RuntimeCancelled:
            if uncertain:
                return ExecutionOutcome(TaskStatus.INTERRUPTED, "executor_exception")
            return ExecutionOutcome(TaskStatus.CANCELLED, "cancelled_by_executor")
        except Exception:
            return ExecutionOutcome(TaskStatus.INTERRUPTED, "executor_exception")
