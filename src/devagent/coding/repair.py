"""Bounded, approval-gated autonomous repair loop."""

from dataclasses import dataclass
from enum import Enum
from threading import Lock
from typing import Callable

from devagent.coding.approval import (
    ApprovalError,
)
from devagent.coding.approved_actions import (
    ApprovedCodingActions,
    PatchApproval,
    TestApproval,
    source_snapshot,
)
from devagent.coding.models import CodingMode
from devagent.coding.proposer import (
    PatchProposer,
    ProposalError,
    RetryableProposalError,
    ProposalRequest,
    parse_patch_proposal,
    validate_editable_path,
)
from devagent.coding.test_execution import (
    SuiteResult,
    SuiteComparison,
    build_test_feedback,
    compare_results,
)


class RepairStatus(str, Enum):
    VERIFIED = "verified"
    ALREADY_PASSING = "already_passing"
    APPROVAL_DENIED = "approval_denied"
    APPROVAL_FAILED = "approval_failed"
    BASELINE_UNUSABLE = "baseline_unusable"
    NO_PATCH = "no_patch"
    INVALID_PATCH = "invalid_patch"
    PROPOSAL_FAILED = "proposal_failed"
    WORKSPACE_CHANGED = "workspace_changed"
    TEST_SET_CHANGED = "test_set_changed"
    IMAGE_CHANGED = "image_changed"
    REGRESSION = "regression"
    TEST_EXECUTION_FAILED = "test_execution_failed"
    VERIFICATION_FAILED = "verification_failed"
    ATTEMPTS_EXHAUSTED = "attempts_exhausted"
    ERROR = "error"
    CANCELLED = "cancelled"


class WorkspaceChanged(RuntimeError):
    """Source changes were detected outside the workflow."""


@dataclass(frozen=True)
class RepairResult:
    status: RepairStatus
    reason: str
    baseline: SuiteResult | None
    latest: SuiteResult | None
    comparison: SuiteComparison | None
    model_attempts: int
    applied_patches: int
    write_attempted: bool

    @property
    def repair_verified(self) -> bool:

        return (
            self.status
            is RepairStatus.VERIFIED
        )


ReviewCallback = Callable[
    [PatchApproval | TestApproval],
    bool,
]


def _changed_paths(
    before: dict[str, bytes],
    after: dict[str, bytes],
) -> set[str]:

    return {
        path
        for path in (
            before.keys() | after.keys()
        )
        if before.get(path)
        != after.get(path)
    }


def _ordinary_suite(
    suite: SuiteResult,
) -> bool:
    """Require a complete ordinary pass/fail test suite."""

    return (
        suite.status.value
        in ("passed", "failed")
        and bool(suite.cases)
        and all(
            case.outcome.value
            in ("passed", "failed")
            for case in suite.cases
        )
    )


class RepairLoop:
    """Coordinate proposal, approval, execution and verification."""

    def __init__(
        self,
        actions: ApprovedCodingActions,
        proposer: PatchProposer,
        reviewer: ReviewCallback,
        *,
        editable_files: tuple[str, ...],
        max_attempts: int = 3,
        stop_exception=None,
    ):

        if (
            actions.gate.mode
            is not CodingMode.REPAIR
        ):
            raise ValueError(
                "repair mode required"
            )

        if (
            type(max_attempts) is not int
            or not 1 <= max_attempts <= 5
        ):
            raise ValueError(
                "max_attempts must be between 1 and 5"
            )

        if (
            not isinstance(
                editable_files,
                tuple,
            )
            or not editable_files
            or len(editable_files) > 10
        ):
            raise ValueError(
                "explicit editable files required"
            )

        paths = tuple(
            validate_editable_path(path)
            for path in editable_files
        )

        if len(set(paths)) != len(paths):
            raise ValueError(
                "duplicate editable files"
            )

        self.actions = actions
        self.proposer = proposer
        self.reviewer = reviewer

        self.editable_files = paths
        self.max_attempts = max_attempts
        self.stop_exception = stop_exception

        self._used = False
        self._lock = Lock()

    @property
    def workspace(self):

        return self.actions.gate.workspace

    def _snapshot(self):

        self.actions.gate.check_workspace()

        result = source_snapshot(
            self.workspace
        )

        self.actions.gate.check_workspace()

        return result

    def _require_unchanged(
        self,
        expected,
    ):

        if self._snapshot() != expected:
            raise WorkspaceChanged(
                "workspace changed outside repair loop"
            )

    def _authorize(
        self,
        plan,
        expected,
    ) -> bool:

        decision = self.reviewer(plan)

        if decision is not True:

            self.actions.gate.deny(
                plan.request.request_id
            )

            return False

        try:

            self._require_unchanged(
                expected
            )

        except WorkspaceChanged:

            self.actions.gate.deny(
                plan.request.request_id
            )

            raise

        self.actions.gate.approve(
            plan.request.request_id,
            confirmation=(
                plan.request.confirmation
            ),
        )

        return True

    def _proposal_request(
        self,
        task,
        attempt,
        snapshot,
        latest,
        previous_proposal_error: str | None = None,
    ):

        try:

            sources = tuple(
                (
                    path,
                    snapshot[path].decode(
                        "utf-8",
                        errors="strict",
                    ),
                )
                for path in self.editable_files
            )

        except (KeyError, UnicodeDecodeError):

            raise ProposalError(
                "editable source is unavailable or invalid"
            ) from None

        return ProposalRequest(
            task=task,
            attempt=attempt,
            max_attempts=self.max_attempts,
            sources=sources,
            feedback=build_test_feedback(
                latest
            ),
            previous_proposal_error=previous_proposal_error,
        )

    def run(
        self,
        task: str,
    ) -> RepairResult:

        if (
            not isinstance(task, str)
            or not task.strip()
            or len(task.encode("utf-8")) > 4096
        ):
            raise ValueError(
                "invalid repair task"
            )

        # one repair execution per loop instance
        with self._lock:

            if self._used:
                raise RuntimeError(
                    "repair loop already used"
                )

            self._used = True

        baseline = None
        latest = None
        comparison = None

        model_attempts = 0
        applied_patches = 0
        write_attempted = False
        previous_proposal_error = None

        def finish(status, reason):

            return RepairResult(
                status=status,
                reason=reason,
                baseline=baseline,
                latest=latest,
                comparison=comparison,
                model_attempts=model_attempts,
                applied_patches=applied_patches,
                write_attempted=write_attempted,
            )

        try:

            expected = self._snapshot()

            if any(
                path not in expected
                for path in self.editable_files
            ):
                return finish(
                    RepairStatus.INVALID_PATCH,
                    "editable file does not exist",
                )

            # baseline test authorization
            baseline_plan = (
                self.actions.prepare_tests()
            )

            if not self._authorize(
                baseline_plan,
                expected,
            ):
                return finish(
                    RepairStatus.APPROVAL_DENIED,
                    "baseline test approval denied",
                )

            baseline = self.actions.run_tests(
                baseline_plan
            )

            latest = baseline

            self._require_unchanged(
                expected
            )

            if not _ordinary_suite(baseline):

                return finish(
                    RepairStatus.BASELINE_UNUSABLE,
                    "baseline is not a complete pass/fail suite",
                )

            if baseline.success:

                return finish(
                    RepairStatus.ALREADY_PASSING,
                    "baseline tests already pass",
                )

            # bounded repair iterations
            for attempt in range(
                1,
                self.max_attempts + 1,
            ):

                self._require_unchanged(
                    expected
                )

                model_attempts += 1

                try:

                    request = self._proposal_request(
                        task,
                        attempt,
                        expected,
                        latest,
                        previous_proposal_error,
                    )

                    proposal = self.proposer.propose(
                        request
                    )

                except RetryableProposalError as error:

                    previous_proposal_error = str(error)

                    if attempt < self.max_attempts:
                        continue

                    return finish(
                        RepairStatus.INVALID_PATCH,
                        previous_proposal_error,
                    )

                except ProposalError:

                    return finish(
                        RepairStatus.INVALID_PATCH,
                        "invalid model proposal",
                    )

                except Exception as error:

                    return finish(
                        RepairStatus.PROPOSAL_FAILED,
                        type(error).__name__,
                    )

                try:

                    parsed = parse_patch_proposal(
                        proposal,
                        self.editable_files,
                    )

                except RetryableProposalError as error:

                    previous_proposal_error = str(error)

                    if attempt < self.max_attempts:
                        continue

                    return finish(
                        RepairStatus.INVALID_PATCH,
                        previous_proposal_error,
                    )

                except ProposalError as error:

                    return finish(
                        RepairStatus.INVALID_PATCH,
                        str(error),
                    )

                previous_proposal_error = None

                if parsed is None:

                    return finish(
                        RepairStatus.NO_PATCH,
                        "model returned no patch",
                    )

                target_path, diff = parsed

                self._require_unchanged(
                    expected
                )

                # preview the patch before approval
                try:

                    patch_plan = (
                        self.actions.prepare_patch(
                            diff
                        )
                    )

                except Exception as error:

                    return finish(
                        RepairStatus.INVALID_PATCH,
                        type(error).__name__,
                    )

                if not self._authorize(
                    patch_plan,
                    expected,
                ):
                    return finish(
                        RepairStatus.APPROVAL_DENIED,
                        "patch approval denied",
                    )

                # previous test results no longer describe the workspace
                latest = None
                comparison = None

                write_attempted = True

                self.actions.apply_patch(
                    patch_plan
                )

                applied_patches += 1

                after = self._snapshot()

                changed = _changed_paths(
                    expected,
                    after,
                )

                if changed != {target_path}:

                    return finish(
                        RepairStatus.WORKSPACE_CHANGED,
                        "unexpected source changes after patch",
                    )

                expected = after

                # candidate test authorization
                candidate_plan = (
                    self.actions.prepare_tests()
                )

                if not self._authorize(
                    candidate_plan,
                    expected,
                ):
                    return finish(
                        RepairStatus.APPROVAL_DENIED,
                        "regression test approval denied",
                    )

                latest = self.actions.run_tests(
                    candidate_plan
                )

                self._require_unchanged(
                    expected
                )

                if not _ordinary_suite(latest):

                    return finish(
                        RepairStatus.TEST_EXECUTION_FAILED,
                        "candidate is not a complete pass/fail suite",
                    )

                comparison = compare_results(
                    baseline,
                    latest,
                )

                if (
                    comparison.removed
                    or comparison.added
                ):

                    return finish(
                        RepairStatus.TEST_SET_CHANGED,
                        "candidate test set differs from baseline",
                    )

                if not comparison.same_image:

                    return finish(
                        RepairStatus.IMAGE_CHANGED,
                        "sandbox image differs from baseline",
                    )

                if comparison.regressed:

                    return finish(
                        RepairStatus.REGRESSION,
                        "previously passing tests regressed",
                    )

                if latest.success:

                    if comparison.repair_verified:

                        return finish(
                            RepairStatus.VERIFIED,
                            "repair passed regression verification",
                        )

                    return finish(
                        RepairStatus.VERIFICATION_FAILED,
                        "passing tests did not satisfy verification",
                    )

                # failed tests become feedback for the next attempt

            return finish(
                RepairStatus.ATTEMPTS_EXHAUSTED,
                "repair attempt limit reached",
            )

        except WorkspaceChanged as error:

            return finish(
                RepairStatus.WORKSPACE_CHANGED,
                str(error),
            )

        except ApprovalError as error:

            return finish(
                RepairStatus.APPROVAL_FAILED,
                str(error),
            )

        except Exception as error:

            return finish(
                RepairStatus.ERROR,
                type(error).__name__,
            )

        except BaseException as error:
            if self.stop_exception is None or not isinstance(error, self.stop_exception):
                raise
            return finish(RepairStatus.CANCELLED, "repair cancelled")
