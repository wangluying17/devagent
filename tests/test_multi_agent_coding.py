
"""Offline integration tests for multi-agent coding."""

from dataclasses import replace
from types import SimpleNamespace
import json

import pytest

from devagent.coding.proposer import (
    ProposalError,
    ProposalRequest,
    RetryableProposalError,
)

from devagent.coding.repair import (
    RepairResult,
    RepairStatus,
)

from devagent.coding.test_execution import (
    CaseOutcome,
    CaseResult,
    SuiteResult,
    SuiteStatus,
)

from devagent.orchestration import (
    AgentRole,
    MultiAgentPatchProposer,
    RoleMeter,
    WorkflowStatus,
    run_multi_agent_repair,
)

from devagent.orchestration.coding_workflow import (
    analyze_repair,
    repair_facts,
)


SOURCE = (
    "def add(a, b):\n"
    "    return a - b\n"
)

REPAIRED = (
    "def add(a, b):\n"
    "    return a + b\n"
)


def make_request(**updates):

    request = ProposalRequest(
        task="fix the calculator addition bug",
        attempt=1,
        max_attempts=3,
        sources=(
            (
                "calculator.py",
                SOURCE,
            ),
        ),
        feedback={
            "failed": 1,
        },
    )

    return replace(
        request,
        **updates,
    )


def candidate():

    return json.dumps(
        {
            "path": "calculator.py",
            "source": REPAIRED,
        }
    )


def review(
    decision="accept",
):

    return json.dumps(
        {
            "decision": decision,
            "feedback": "review feedback",
        }
    )


class FakeProvider:

    def __init__(
        self,
        responses,
        *,
        include_usage=True,
    ):

        self.responses = list(
            responses
        )

        self.requests = []

        self.last_usage = None

        self.include_usage = include_usage

    def complete(
        self,
        messages,
        tools=None,
        tool_choice=None,
    ):

        self.requests.append(
            messages
        )

        assert tools is None
        assert tool_choice is None

        self.last_usage = None

        if not self.responses:

            raise AssertionError(
                "unexpected model call"
            )

        response = self.responses.pop(0)

        if isinstance(
            response,
            BaseException,
        ):

            raise response

        if self.include_usage:

            self.last_usage = SimpleNamespace(
                prompt_tokens=100,
                completion_tokens=20,
                total_tokens=120,
            )

        if isinstance(response, dict):

            return response

        return {
            "role": "assistant",
            "content": response,
        }


def test_multi_agent_proposal():

    provider = FakeProvider(
        [
            "use addition instead of subtraction",
            candidate(),
            review(),
        ]
    )

    proposer = MultiAgentPatchProposer(
        provider
    )

    result = proposer.propose(
        make_request()
    )

    assert "-    return a - b" in result

    assert "+    return a + b" in result

    assert len(provider.requests) == 3

    attempt = proposer.attempts[0]

    assert attempt.status is WorkflowStatus.COMPLETED

    assert attempt.dispatch_order == (
        "plan",
        "propose",
        "review",
    )

    assert attempt.artifact_count == 3

    coder_payload = json.loads(
        provider.requests[1][1]["content"]
    )

    assert coder_payload["task"] == (
        "fix the calculator addition bug"
    )

    assert coder_payload["test_feedback"][
        "planning_evidence"
    ] == (
        "use addition instead of subtraction"
    )


def test_role_usage_statistics():

    provider = FakeProvider(
        [
            "repair plan",
            candidate(),
            review(),
        ]
    )

    proposer = MultiAgentPatchProposer(
        provider
    )

    proposer.propose(
        make_request()
    )

    usage = proposer.meter.summary()

    assert usage["planner"][
        "actual_total_tokens"
    ] == 120

    assert usage["coder"][
        "actual_total_tokens"
    ] == 120

    assert usage["reviewer"][
        "actual_total_tokens"
    ] == 120

    assert usage["tester"][
        "attempted_calls"
    ] == 0

    assert usage["total"][
        "actual_total_tokens"
    ] == 360


def test_unknown_usage_is_not_zero():

    provider = FakeProvider(
        [
            "repair plan",
            candidate(),
            review(),
        ],
        include_usage=False,
    )

    proposer = MultiAgentPatchProposer(
        provider
    )

    proposer.propose(
        make_request()
    )

    usage = proposer.meter.summary()

    assert usage["total"][
        "attempted_calls"
    ] == 3

    assert usage["total"][
        "actual_total_tokens"
    ] is None


def test_review_rejection_prevents_proposal():

    provider = FakeProvider(
        [
            "repair plan",
            candidate(),
            review("reject"),
        ]
    )

    proposer = MultiAgentPatchProposer(
        provider
    )

    with pytest.raises(
        RetryableProposalError,
    ):

        proposer.propose(
            make_request()
        )


def test_review_feedback_reaches_next_attempt():

    provider = FakeProvider(
        [
            "first plan",
            candidate(),
            review("reject"),
            "second plan",
            candidate(),
            review("accept"),
        ]
    )

    proposer = MultiAgentPatchProposer(
        provider
    )

    with pytest.raises(
        RetryableProposalError,
    ):

        proposer.propose(
            make_request()
        )

    result = proposer.propose(
        make_request(attempt=2)
    )

    assert "+    return a + b" in result

    second_plan = json.loads(
        provider.requests[3][1]["content"]
    )

    assert second_plan[
        "previous_review_feedback"
    ] == "review feedback"

    assert len(proposer.attempts) == 2


def test_no_patch_skips_reviewer_model():

    provider = FakeProvider(
        [
            "repair plan",
            "NO_PATCH",
        ]
    )

    proposer = MultiAgentPatchProposer(
        provider
    )

    assert proposer.propose(
        make_request()
    ) == "NO_PATCH"

    assert len(provider.requests) == 2


def test_planner_tool_call_rejected():

    provider = FakeProvider(
        [
            {
                "role": "assistant",
                "content": "plan",
                "tool_calls": [
                    {"id": "forbidden"},
                ],
            }
        ]
    )

    proposer = MultiAgentPatchProposer(
        provider
    )

    with pytest.raises(ProposalError):

        proposer.propose(
            make_request()
        )

    assert len(provider.requests) == 1


def test_unauthorized_candidate_path():

    provider = FakeProvider(
        [
            "repair plan",
            json.dumps(
                {
                    "path": "other.py",
                    "source": REPAIRED,
                }
            ),
        ]
    )

    proposer = MultiAgentPatchProposer(
        provider
    )

    with pytest.raises(ProposalError):

        proposer.propose(
            make_request()
        )

    assert len(provider.requests) == 2


def test_oversized_planner_output():

    provider = FakeProvider(
        [
            "x" * 2049,
        ]
    )

    proposer = MultiAgentPatchProposer(
        provider
    )

    with pytest.raises(
        RetryableProposalError,
    ):

        proposer.propose(
            make_request()
        )

    assert len(provider.requests) == 1


def test_invalid_review_decision():

    provider = FakeProvider(
        [
            "repair plan",
            candidate(),
            review("execute"),
        ]
    )

    proposer = MultiAgentPatchProposer(
        provider
    )

    with pytest.raises(
        RetryableProposalError,
    ):

        proposer.propose(
            make_request()
        )


def test_provider_failure_not_retried():

    provider = FakeProvider(
        [
            RuntimeError("synthetic failure"),
        ]
    )

    proposer = MultiAgentPatchProposer(
        provider
    )

    with pytest.raises(RuntimeError):

        proposer.propose(
            make_request()
        )

    assert len(provider.requests) == 1

    assert proposer.meter.summary()["total"][
        "actual_total_tokens"
    ] is None


def suite(passed):

    return SuiteResult(
        status=(
            SuiteStatus.PASSED
            if passed
            else SuiteStatus.FAILED
        ),
        sandbox=SimpleNamespace(
            success=passed,
        ),
        cases=(
            CaseResult(
                nodeid="test_calculator.py::test_add",
                outcome=(
                    CaseOutcome.PASSED
                    if passed
                    else CaseOutcome.FAILED
                ),
                phase="call",
                exception="",
                detail="",
            ),
        ),
    )


def repair_result(
    status=RepairStatus.VERIFIED,
):

    return RepairResult(
        status=status,
        reason="synthetic test fixture",
        baseline=suite(False),
        latest=suite(True),
        comparison=None,
        model_attempts=1,
        applied_patches=1,
        write_attempted=True,
    )


def test_repair_facts():

    facts = repair_facts(
        repair_result()
    )

    assert facts["repair_verified"] is True

    assert facts["baseline"]["failed"] == 1

    assert facts["latest"]["passed"] == 1


def test_tester_analyzes_actual_metrics():

    provider = FakeProvider(
        [
            json.dumps(
                {
                    "repair_verified": True,
                    "summary": (
                        "regression verification passed"
                    ),
                }
            )
        ]
    )

    meter = RoleMeter(provider)

    status, note = analyze_repair(
        meter,
        repair_result(),
    )

    assert status == "completed"

    assert note is not None

    assert meter.calls[0].role is AgentRole.TESTER

    payload = json.loads(
        provider.requests[0][1]["content"]
    )

    assert payload["baseline"]["failed"] == 1

    assert payload["latest"]["passed"] == 1


def test_tester_cannot_override_verification():

    provider = FakeProvider(
        [
            json.dumps(
                {
                    "repair_verified": True,
                    "summary": "false success claim",
                }
            )
        ]
    )

    result = repair_result(
        RepairStatus.VERIFICATION_FAILED
    )

    status, note = analyze_repair(
        RoleMeter(provider),
        result,
    )

    assert status == "unavailable"
    assert note is None
    assert result.repair_verified is False


def test_approval_denial_skips_tester():

    provider = FakeProvider([])

    status, note = analyze_repair(
        RoleMeter(provider),
        repair_result(
            RepairStatus.APPROVAL_DENIED
        ),
    )

    assert status == "not_run"
    assert note is None

    assert provider.requests == []


def test_tester_error_preserves_repair_result():

    provider = FakeProvider(
        [
            RuntimeError(
                "synthetic provider failure"
            ),
        ]
    )

    result = repair_result()

    status, note = analyze_repair(
        RoleMeter(provider),
        result,
    )

    assert status == "unavailable"

    assert note is None

    assert result.repair_verified is True


def test_repair_loop_adapter(
    monkeypatch,
):

    from devagent.orchestration import (
        coding_workflow,
    )

    actions = object()

    def human_reviewer(plan):
        return False

    class FakeRepairLoop:

        def __init__(
            self,
            supplied_actions,
            proposer,
            reviewer,
            *,
            editable_files,
            max_attempts,
        ):

            assert supplied_actions is actions

            assert reviewer is human_reviewer

            assert editable_files == (
                "calculator.py",
            )

            assert max_attempts == 1

            self.proposer = proposer

        def run(self, task):

            patch = self.proposer.propose(
                make_request(
                    task=task,
                    max_attempts=1,
                )
            )

            assert "+    return a + b" in patch

            return repair_result()

    monkeypatch.setattr(
        coding_workflow,
        "RepairLoop",
        FakeRepairLoop,
    )

    provider = FakeProvider(
        [
            "repair plan",
            candidate(),
            review(),
            json.dumps(
                {
                    "repair_verified": True,
                    "summary": "verified",
                }
            ),
        ]
    )

    result = run_multi_agent_repair(
        actions=actions,
        provider=provider,
        human_reviewer=human_reviewer,
        task="fix addition",
        editable_files=(
            "calculator.py",
        ),
        max_attempts=1,
    )

    assert result.repair.repair_verified

    assert result.tester_status == "completed"

    assert len(
        result.proposal_attempts
    ) == 1

    assert result.usage["total"][
        "attempted_calls"
    ] == 4
