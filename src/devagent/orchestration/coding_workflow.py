
"""Multi-agent proposal adapter for the coding repair loop."""
from devagent.orchestration.budget import ModelCallBudget
from dataclasses import dataclass
from uuid import UUID

from devagent.coding.approved_actions import (
    ApprovedCodingActions,
)

from devagent.coding.proposer import (
    ProposalError,
    ProposalRequest,
    RetryableProposalError,
)

from devagent.coding.repair import (
    RepairLoop,
    RepairResult,
    RepairStatus,
    ReviewCallback,
)

from devagent.orchestration.coding_executor import (
    CodingRoleExecutor,
    RoleMeter,
    parse_object,
    role_text,
)

from devagent.orchestration.engine import (
    WorkflowEngine,
)

from devagent.orchestration.models import (
    AgentRole,
    TaskType,
)

from devagent.orchestration.registry import (
    create_default_registry,
)

from devagent.orchestration.state import (
    WorkflowStatus,
)

from devagent.orchestration.tasks import (
    TaskSpec,
    WorkflowPlan,
)


@dataclass(frozen=True)
class ProposalAttempt:

    attempt: int

    workflow_id: UUID | None

    status: WorkflowStatus

    dispatch_order: tuple[str, ...]

    message_count: int

    artifact_count: int


def build_proposal_plan(
    task: str,
) -> WorkflowPlan:

    return WorkflowPlan(
        goal=task,
        tasks=(
            TaskSpec(
                task_id="plan",
                agent_id="planner",
                task_type=TaskType.PLAN,
                description=(
                    "Analyze the original repair task."
                ),
                acceptance_criteria=(
                    "Produce bounded repair guidance.",
                ),
            ),
            TaskSpec(
                task_id="propose",
                agent_id="coder",
                task_type=TaskType.CODE,
                description=(
                    "Produce a structured source proposal."
                ),
                depends_on=("plan",),
                acceptance_criteria=(
                    "Generate one valid candidate patch.",
                ),
            ),
            TaskSpec(
                task_id="review",
                agent_id="reviewer",
                task_type=TaskType.REVIEW,
                description=(
                    "Review the exact candidate patch."
                ),
                depends_on=(
                    "plan",
                    "propose",
                ),
                acceptance_criteria=(
                    "Return a validated review decision.",
                ),
            ),
        ),
    )


class MultiAgentPatchProposer:
    """Implement the existing PatchProposer protocol."""

    def __init__(
        self,
        provider,
        *,
        meter: RoleMeter | None = None,
    ):

        self.meter = (
            meter
            if meter is not None
            else RoleMeter(provider)
        )

        self.registry = create_default_registry()

        self.attempts: list[
            ProposalAttempt
        ] = []

        self._previous_review = None
        self.review_rejections = 0

    def propose(
        self,
        request: ProposalRequest,
    ) -> str:

        executor = CodingRoleExecutor(
            self.meter,
            request,
            previous_review=(
                self._previous_review
            ),
        )

        engine = WorkflowEngine(
            self.registry,
            executor,
        )

        result = engine.run(
            build_proposal_plan(
                request.task
            )
        )

        self.attempts.append(
            ProposalAttempt(
                attempt=request.attempt,
                workflow_id=result.workflow_id,
                status=result.status,
                dispatch_order=(
                    result.dispatch_order
                ),
                message_count=len(
                    result.messages
                ),
                artifact_count=len(
                    result.artifacts
                ),
            )
        )

        if (
            result.status
            is WorkflowStatus.INTERRUPTED
        ):

            raise RuntimeError(
                "multi-agent proposal interrupted"
            )

        if executor.retryable_failure:

            raise RetryableProposalError(
                "multi-agent proposal requires regeneration"
            )

        if (
            executor.invalid_proposal
            or result.status
            is not WorkflowStatus.COMPLETED
        ):

            raise ProposalError(
                "multi-agent proposal failed"
            )

        candidate = result.get_task(
            "propose"
        ).output

        review_text = result.get_task(
            "review"
        ).output

        if candidate == "NO_PATCH":

            return "NO_PATCH"

        if (
            candidate is None
            or review_text is None
        ):

            raise ProposalError(
                "missing candidate or review"
            )

        review = parse_object(
            review_text
        )

        if review["decision"] == "reject":
            self.review_rejections += 1
            self._previous_review = (
                review["feedback"]
            )
            raise RetryableProposalError(
                "reviewer rejected candidate patch"
            )

        if review["decision"] != "accept":

            raise ProposalError(
                "invalid review decision"
            )

        self._previous_review = None

        return candidate


def _suite_summary(suite):

    if suite is None:
        return None

    return {
        "status": suite.status.value,
        "total": suite.total,
        "passed": suite.passed,
        "failed": suite.failed,
        "errors": suite.errors,
        "skipped": suite.skipped,
        "not_run": suite.not_run,
        "xpassed": suite.xpassed,
        "success": suite.success,
    }


def repair_facts(
    result: RepairResult,
) -> dict:

    comparison = result.comparison

    return {
        "status": result.status.value,
        "repair_verified": result.repair_verified,
        "baseline": _suite_summary(
            result.baseline
        ),
        "latest": _suite_summary(
            result.latest
        ),
        "model_attempts": result.model_attempts,
        "applied_patches": result.applied_patches,
        "write_attempted": result.write_attempted,
        "comparison": (
            {
                "same_image": (
                    comparison.same_image
                ),
                "regression_count": len(
                    comparison.regressed
                ),
                "removed_count": len(
                    comparison.removed
                ),
                "added_count": len(
                    comparison.added
                ),
                "repair_verified": (
                    comparison.repair_verified
                ),
            }
            if comparison is not None
            else None
        ),
    }


@dataclass(frozen=True)
class MultiAgentRepairResult:

    repair: RepairResult

    proposal_attempts: tuple[
        ProposalAttempt, ...
    ]

    tester_status: str

    tester_note: str | None

    usage: dict

    review_rejections: int = 0

    budget_denials: int = 0

_TESTER_ELIGIBLE = {
    RepairStatus.VERIFIED,
    RepairStatus.ALREADY_PASSING,
    RepairStatus.REGRESSION,
    RepairStatus.VERIFICATION_FAILED,
    RepairStatus.ATTEMPTS_EXHAUSTED,
    RepairStatus.TEST_SET_CHANGED,
    RepairStatus.IMAGE_CHANGED,
}


def analyze_repair(
    meter: RoleMeter,
    result: RepairResult,
) -> tuple[str, str | None]:

    if (
        result.status not in _TESTER_ELIGIBLE
        or result.baseline is None
        or result.latest is None
    ):

        return "not_run", None

    try:

        text = role_text(
            meter,
            AgentRole.TESTER,
            (
                "Analyze the supplied actual test metrics. "
                "Do not invent tests or modify the "
                "verification decision. "
                "Return exactly one JSON object with "
                'fields "repair_verified" and "summary". '
                "Copy the authoritative repair_verified "
                "boolean exactly as supplied."
            ),
            repair_facts(result),
            max_output_bytes=4096,
        )

        data = parse_object(
            text
        )

        if set(data) != {
            "repair_verified",
            "summary",
        }:

            return "unavailable", None

        if (
            type(data["repair_verified"]) is not bool
            or data["repair_verified"]
            != result.repair_verified
            or not isinstance(data["summary"], str)
            or not data["summary"].strip()
        ):

            return "unavailable", None

        return (
            "completed",
            data["summary"],
        )

    except (Exception, KeyboardInterrupt):

        # advisory analysis must not change repair status
        return "unavailable", None


def run_multi_agent_repair(
    *,
    actions: ApprovedCodingActions,
    provider,
    human_reviewer: ReviewCallback,
    task: str,
    editable_files: tuple[str, ...],
    max_attempts: int = 3,
    max_model_calls: int | None = None,
    should_stop=None,
    stop_exception=None,
) -> MultiAgentRepairResult:

    if (
        type(max_attempts) is not int
        or not 1 <= max_attempts <= 5
    ):
        raise ValueError(
            "max_attempts must be between 1 and 5"
        )

    limit = (
        max_model_calls
        if max_model_calls is not None
        else max_attempts * 3 + 1
    )

    budget = ModelCallBudget(limit)

    meter = RoleMeter(
        provider,
        budget=budget,
    )

    proposer = MultiAgentPatchProposer(
        provider,
        meter=meter,
    )

    stop_options = {"stop_exception": stop_exception} if stop_exception is not None else {}
    loop = RepairLoop(
        actions,
        proposer,
        human_reviewer,
        editable_files=editable_files,
        max_attempts=max_attempts,
        **stop_options,
    )

    result = loop.run(task)

    if should_stop is not None and should_stop():
        tester_status, tester_note = "unavailable", None
    else:
        try:
            tester_status, tester_note = analyze_repair(
                meter,
                result,
            )
        except BaseException as error:
            if stop_exception is None or not isinstance(error, stop_exception):
                raise
            tester_status, tester_note = "unavailable", None

    usage = {
        **meter.summary(),
        "budget": budget.summary(),
    }

    return MultiAgentRepairResult(
        repair=result,
        proposal_attempts=tuple(
            proposer.attempts
        ),
        tester_status=tester_status,
        tester_note=tester_note,
        usage=usage,
        review_rejections=(
            proposer.review_rejections
        ),
        budget_denials=budget.denied,
    )
