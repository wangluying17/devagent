from dataclasses import replace
from difflib import unified_diff
import json
from uuid import uuid4

import pytest

from devagent.coding.approval import (
    ApprovalGate,
)
from devagent.coding.approved_actions import (
    ApprovedCodingActions,
    PatchApproval,
    TestApproval as ApprovedTestPlan,
)
from devagent.coding.models import CodingMode
from devagent.coding.proposer import (
    ModelPatchProposer,
    StructuredModelPatchProposer,
    ProposalError,
    RetryableProposalError,
    ProposalRequest,
    parse_patch_proposal,
    validate_editable_path,
)
from devagent.coding.repair import (
    RepairLoop,
    RepairStatus,
)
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

INTERMEDIATE = (
    "def add(a, b):\n"
    "    return a if b == 0 else a + b + 1\n"
)

REPAIRED = (
    "def add(a, b):\n"
    "    return a + b\n"
)

REGRESSED = (
    "def add(a, b):\n"
    "    return a * b\n"
)

TEST_SOURCE = (
    "from calculator import add\n"
    "\n"
    "def test_add():\n"
    "    assert add(2, 3) == 5\n"
    "\n"
    "def test_zero():\n"
    "    assert add(4, 0) == 4\n"
)


def make_diff(
    before,
    after,
    path="calculator.py",
):

    return "".join(
        unified_diff(
            before.splitlines(
                keepends=True
            ),
            after.splitlines(
                keepends=True
            ),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
        )
    )


class ScriptedProposer:

    def __init__(
        self,
        replacements,
    ):

        self.replacements = iter(
            replacements
        )

        self.requests = []

    def propose(
        self,
        request,
    ):

        self.requests.append(
            request
        )

        source = dict(
            request.sources
        )["calculator.py"]

        replacement = next(
            self.replacements
        )

        return make_diff(
            source,
            replacement,
        )


@pytest.fixture
def workspace(tmp_path):

    path = tmp_path / "workspace"

    path.mkdir()

    (path / "calculator.py").write_text(
        ORIGINAL
    )

    (path / "test_calculator.py").write_text(
        TEST_SOURCE
    )

    return path


@pytest.fixture
def actions(workspace):

    gate = ApprovalGate(
        workspace,
        CodingMode.REPAIR,
        uuid4(),
    )

    return ApprovedCodingActions(
        gate
    )


def make_suite(source):

    outcomes = [
        (
            "test_calculator.py::test_add",
            source == REPAIRED,
        ),
        (
            "test_calculator.py::test_zero",
            source != REGRESSED,
        ),
    ]

    cases = tuple(
        CaseResult(
            nodeid=nodeid,
            outcome=(
                CaseOutcome.PASSED
                if passed
                else CaseOutcome.FAILED
            ),
            phase="call",
            exception=(
                ""
                if passed
                else "AssertionError"
            ),
            detail=(
                ""
                if passed
                else "synthetic assertion failure"
            ),
        )
        for nodeid, passed in outcomes
    )

    success = all(
        passed
        for _, passed in outcomes
    )

    sandbox = SandboxResult(
        status=SandboxStatus.COMPLETED,
        exit_code=0 if success else 1,
        duration_seconds=0.01,
        image_id="sha256:" + "a" * 64,
        container_name="synthetic-container",
        output="",
        output_bytes=0,
        oom_killed=False,
        cleaned_up=True,
    )

    return SuiteResult(
        status=(
            SuiteStatus.PASSED
            if success
            else SuiteStatus.FAILED
        ),
        sandbox=sandbox,
        cases=cases,
        collection=(),
        diagnostic="",
    )


@pytest.fixture
def execution(monkeypatch):

    calls = []

    def fake_run_pytest(
        workspace,
        *,
        limits,
    ):

        source = (
            workspace / "calculator.py"
        ).read_text()

        calls.append(source)

        return make_suite(source)

    monkeypatch.setattr(
        "devagent.coding.approved_actions.run_pytest",
        fake_run_pytest,
    )

    return calls


def create_loop(
    actions,
    proposer,
    reviewer=lambda plan: True,
    *,
    max_attempts=3,
):

    return RepairLoop(
        actions,
        proposer,
        reviewer,
        editable_files=(
            "calculator.py",
        ),
        max_attempts=max_attempts,
    )


def test_single_attempt_repair(
    actions,
    workspace,
    execution,
):

    proposer = ScriptedProposer(
        [REPAIRED]
    )

    approvals = []

    def reviewer(plan):

        approvals.append(
            plan.request.action.value
        )

        return True

    loop = create_loop(
        actions,
        proposer,
        reviewer,
    )

    result = loop.run(
        "Fix calculator addition"
    )

    assert result.repair_verified
    assert result.model_attempts == 1
    assert result.applied_patches == 1

    assert execution == [
        ORIGINAL,
        REPAIRED,
    ]

    assert approvals == [
        "run_tests",
        "apply_patch",
        "run_tests",
    ]

    assert (
        workspace / "calculator.py"
    ).read_text() == REPAIRED

    assert (
        workspace / "test_calculator.py"
    ).read_text() == TEST_SOURCE


def test_multiple_repair_attempts(
    actions,
    execution,
):

    proposer = ScriptedProposer(
        [
            INTERMEDIATE,
            REPAIRED,
        ]
    )

    loop = create_loop(
        actions,
        proposer,
    )

    result = loop.run(
        "Fix calculator addition"
    )

    assert result.repair_verified
    assert result.model_attempts == 2
    assert result.applied_patches == 2

    assert execution == [
        ORIGINAL,
        INTERMEDIATE,
        REPAIRED,
    ]

    assert len(proposer.requests) == 2

    assert dict(
        proposer.requests[1].sources
    )["calculator.py"] == INTERMEDIATE


def test_already_passing(
    actions,
    workspace,
    execution,
):

    (workspace / "calculator.py").write_text(
        REPAIRED
    )

    proposer = ScriptedProposer([])

    loop = create_loop(
        actions,
        proposer,
    )

    result = loop.run("Fix addition")

    assert (
        result.status
        is RepairStatus.ALREADY_PASSING
    )

    assert result.model_attempts == 0
    assert result.applied_patches == 0
    assert len(execution) == 1
    assert not result.repair_verified


def test_baseline_approval_denied(
    actions,
    execution,
):

    loop = create_loop(
        actions,
        ScriptedProposer([]),
        reviewer=lambda plan: False,
    )

    result = loop.run("Fix addition")

    assert (
        result.status
        is RepairStatus.APPROVAL_DENIED
    )

    assert not execution
    assert result.model_attempts == 0
    assert not result.write_attempted


def test_patch_approval_denied(
    actions,
    workspace,
    execution,
):

    loop = create_loop(
        actions,
        ScriptedProposer(
            [REPAIRED]
        ),
        reviewer=lambda plan: not isinstance(
            plan,
            PatchApproval,
        ),
    )

    result = loop.run("Fix addition")

    assert (
        result.status
        is RepairStatus.APPROVAL_DENIED
    )

    assert result.applied_patches == 0
    assert not result.write_attempted

    assert (
        workspace / "calculator.py"
    ).read_text() == ORIGINAL


def test_candidate_approval_denied(
    actions,
    execution,
):

    def reviewer(plan):

        if isinstance(plan, ApprovedTestPlan):

            return len(execution) == 0

        return True

    loop = create_loop(
        actions,
        ScriptedProposer(
            [REPAIRED]
        ),
        reviewer,
    )

    result = loop.run("Fix addition")

    assert (
        result.status
        is RepairStatus.APPROVAL_DENIED
    )

    assert result.applied_patches == 1
    assert result.write_attempted
    assert result.latest is None
    assert execution == [ORIGINAL]


def test_attempt_limit(
    actions,
    execution,
):

    loop = create_loop(
        actions,
        ScriptedProposer(
            [INTERMEDIATE]
        ),
        max_attempts=1,
    )

    result = loop.run("Fix addition")

    assert (
        result.status
        is RepairStatus.ATTEMPTS_EXHAUSTED
    )

    assert result.model_attempts == 1
    assert not result.repair_verified


def test_regression_stops_loop(
    actions,
    execution,
):

    loop = create_loop(
        actions,
        ScriptedProposer(
            [
                REGRESSED,
                REPAIRED,
            ]
        ),
    )

    result = loop.run("Fix addition")

    assert (
        result.status
        is RepairStatus.REGRESSION
    )

    assert result.model_attempts == 1
    assert result.applied_patches == 1


def test_test_file_changes_detected(
    actions,
    workspace,
    execution,
):

    def reviewer(plan):

        if isinstance(
            plan,
            PatchApproval,
        ):

            (
                workspace
                / "test_calculator.py"
            ).write_text(
                "def test_add():\n"
                "    assert True\n"
            )

        return True

    loop = create_loop(
        actions,
        ScriptedProposer(
            [REPAIRED]
        ),
        reviewer,
    )

    result = loop.run("Fix addition")

    assert (
        result.status
        is RepairStatus.WORKSPACE_CHANGED
    )

    assert result.applied_patches == 0
    assert not result.write_attempted


def test_test_set_changes_detected(
    actions,
    monkeypatch,
):

    calls = []

    def fake_run(
        workspace,
        *,
        limits,
    ):

        calls.append(True)

        source = (
            workspace / "calculator.py"
        ).read_text()

        suite = make_suite(source)

        if len(calls) == 2:

            suite = replace(
                suite,
                cases=suite.cases[:1],
            )

        return suite

    monkeypatch.setattr(
        "devagent.coding.approved_actions.run_pytest",
        fake_run,
    )

    loop = create_loop(
        actions,
        ScriptedProposer(
            [REPAIRED]
        ),
    )

    result = loop.run("Fix addition")

    assert (
        result.status
        is RepairStatus.TEST_SET_CHANGED
    )

    assert not result.repair_verified


def test_image_change_detected(
    actions,
    monkeypatch,
):

    calls = []

    def fake_run(
        workspace,
        *,
        limits,
    ):

        calls.append(True)

        source = (
            workspace / "calculator.py"
        ).read_text()

        suite = make_suite(source)

        if len(calls) == 2:

            suite = replace(
                suite,
                sandbox=replace(
                    suite.sandbox,
                    image_id=(
                        "sha256:" + "b" * 64
                    ),
                ),
            )

        return suite

    monkeypatch.setattr(
        "devagent.coding.approved_actions.run_pytest",
        fake_run,
    )

    loop = create_loop(
        actions,
        ScriptedProposer(
            [REPAIRED]
        ),
    )

    result = loop.run("Fix addition")

    assert (
        result.status
        is RepairStatus.IMAGE_CHANGED
    )


def test_loop_cannot_be_reused(
    actions,
    execution,
):

    loop = create_loop(
        actions,
        ScriptedProposer(
            [REPAIRED]
        ),
    )

    loop.run("Fix addition")

    with pytest.raises(RuntimeError):

        loop.run("Fix another bug")


@pytest.mark.parametrize(
    "attempts",
    [0, -1, 6, True, 1.5],
)
def test_invalid_attempt_limit(
    actions,
    attempts,
):

    with pytest.raises(ValueError):

        create_loop(
            actions,
            ScriptedProposer([]),
            max_attempts=attempts,
        )


@pytest.mark.parametrize(
    "path",
    [
        "../calculator.py",
        "/tmp/calculator.py",
        "tests/test_calculator.py",
        "test_calculator.py",
        "calculator_test.py",
        "conftest.py",
        ".hidden.py",
        "calculator.sh",
        "src//calculator.py",
    ],
)
def test_unsafe_editable_paths(path):

    with pytest.raises(ProposalError):

        validate_editable_path(path)


def test_parse_valid_patch():

    diff = make_diff(
        ORIGINAL,
        REPAIRED,
    )

    path, parsed = parse_patch_proposal(
        diff,
        ("calculator.py",),
    )

    assert path == "calculator.py"
    assert parsed == diff


def test_parse_fenced_patch():

    diff = make_diff(
        ORIGINAL,
        REPAIRED,
    )

    path, parsed = parse_patch_proposal(
        f"```diff\n{diff}```",
        ("calculator.py",),
    )

    assert path == "calculator.py"
    assert parsed == diff


def test_no_patch():

    assert parse_patch_proposal(
        "NO_PATCH",
        ("calculator.py",),
    ) is None


def test_unauthorized_patch():

    diff = make_diff(
        ORIGINAL,
        REPAIRED,
        path="other.py",
    )

    with pytest.raises(ProposalError):

        parse_patch_proposal(
            diff,
            ("calculator.py",),
        )


def invalid_count_diff(path="calculator.py"):
    diff = make_diff(ORIGINAL, REPAIRED, path=path)
    return diff.replace("@@ -1,2 +1,2 @@", "@@ -1,3 +1,2 @@")


def invalid_real_counts_diff():
    context = "".join(f" context_{number}\n" for number in range(14))
    return (
        "--- a/calculator.py\n+++ b/calculator.py\n"
        "@@ -2,11 +2,13 @@\n"
        f"{context}-old\n+new\n+extra_one\n+extra_two\n"
    )


class RawProposer:
    def __init__(self, proposals, workspace):
        self.proposals = iter(proposals)
        self.workspace = workspace
        self.requests = []
        self.observed_sources = []

    def propose(self, request):
        self.requests.append(request)
        self.observed_sources.append((self.workspace / "calculator.py").read_text())
        return next(self.proposals)


def test_invalid_hunk_counts():
    diff = invalid_real_counts_diff()
    with pytest.raises(RetryableProposalError, match="hunk line count mismatch") as error:
        parse_patch_proposal(diff, ("calculator.py",))
    assert "declared old=11, new=13" in str(error.value)
    assert "actual old=15, new=17" in str(error.value)


@pytest.mark.parametrize("body", [
    "@@bad\n-old\n+new\n",
    "@@ -0,2 +1,2 @@\n keep\n-old\n+new\n",
    "@@ -1 +1 @@\n-old\n+new\n@@bad\n-old2\n+new2\n",
])
def test_bad_hunk_header_retryable_after_authorization(body):
    diff = "--- a/calculator.py\n+++ b/calculator.py\n" + body
    with pytest.raises(RetryableProposalError):
        parse_patch_proposal(diff, ("calculator.py",))

    unauthorized = "--- a/other.py\n+++ b/other.py\n" + body
    with pytest.raises(ProposalError) as error:
        parse_patch_proposal(unauthorized, ("calculator.py",))
    assert not isinstance(error.value, RetryableProposalError)


def test_hunk_omitted_counts_and_multiple_hunks():
    diff = (
        "--- a/calculator.py\n+++ b/calculator.py\n"
        "@@ -1 +1 @@\n-old\n+new\n"
        "@@ -4,2 +4,3 @@\n keep\n-old2\n+new2\n+extra\n"
    )
    path, parsed = parse_patch_proposal(diff, ("calculator.py",))
    assert path == "calculator.py"
    assert parsed == diff


def test_invalid_hunk_then_valid_patch(actions, workspace, execution):
    proposer = RawProposer([invalid_real_counts_diff(), make_diff(ORIGINAL, REPAIRED)], workspace)
    approvals = []

    def reviewer(plan):
        approvals.append(plan.request.action.value)
        return True

    result = create_loop(actions, proposer, reviewer, max_attempts=2).run("Fix calculator")

    assert result.status is RepairStatus.VERIFIED
    assert result.model_attempts == 2
    assert result.applied_patches == 1
    assert proposer.observed_sources == [ORIGINAL, ORIGINAL]
    assert proposer.requests[0].previous_proposal_error is None
    assert "hunk line count mismatch" in proposer.requests[1].previous_proposal_error
    assert "declared old=11, new=13" in proposer.requests[1].previous_proposal_error
    assert "actual old=15, new=17" in proposer.requests[1].previous_proposal_error
    assert proposer.requests[1].feedback == proposer.requests[0].feedback
    assert execution == [ORIGINAL, REPAIRED]
    assert approvals == ["run_tests", "apply_patch", "run_tests"]
    assert (workspace / "calculator.py").read_text() == REPAIRED
    assert (workspace / "test_calculator.py").read_text() == TEST_SOURCE


def test_invalid_hunk_retry_limit(actions, workspace, execution, monkeypatch):
    proposer = RawProposer([invalid_count_diff(), invalid_count_diff()], workspace)
    approvals = []

    def reject_patch_action(*args, **kwargs):
        pytest.fail("invalid hunks must not reach patch preview or application")

    monkeypatch.setattr(actions, "prepare_patch", reject_patch_action)
    monkeypatch.setattr(actions, "apply_patch", reject_patch_action)

    def reviewer(plan):
        approvals.append(plan.request.action.value)
        return True

    result = create_loop(actions, proposer, reviewer, max_attempts=2).run("Fix calculator")

    assert result.status is RepairStatus.INVALID_PATCH
    assert "hunk line count mismatch" in result.reason
    assert result.model_attempts == 2
    assert result.applied_patches == 0
    assert not result.write_attempted
    assert proposer.observed_sources == [ORIGINAL, ORIGINAL]
    assert proposer.requests[0].previous_proposal_error is None
    assert "hunk line count mismatch" in proposer.requests[1].previous_proposal_error
    assert execution == [ORIGINAL]
    assert approvals == ["run_tests"]
    assert (workspace / "calculator.py").read_text() == ORIGINAL


def test_retry_feedback_clears_after_valid_patch(actions, workspace, execution):
    proposer = RawProposer([
        invalid_count_diff(),
        make_diff(ORIGINAL, INTERMEDIATE),
        make_diff(INTERMEDIATE, REPAIRED),
    ], workspace)
    result = create_loop(actions, proposer, max_attempts=3).run("Fix calculator")

    assert result.status is RepairStatus.VERIFIED
    assert result.model_attempts == 3
    assert result.applied_patches == 2
    assert proposer.requests[0].previous_proposal_error is None
    assert "hunk line count mismatch" in proposer.requests[1].previous_proposal_error
    assert proposer.requests[2].previous_proposal_error is None
    assert execution == [ORIGINAL, INTERMEDIATE, REPAIRED]


def test_model_proposer_sends_previous_hunk_error():
    class FakeProvider:
        def complete(self, messages, *, tools, tool_choice):
            assert tools is None and tool_choice is None
            payload = json.loads(messages[1]["content"])
            assert payload["previous_proposal_error"] == "hunk line count mismatch"
            return {"role": "assistant", "content": "NO_PATCH"}

    request = ProposalRequest(
        task="Fix addition", attempt=2, max_attempts=3,
        sources=(("calculator.py", ORIGINAL),), feedback={},
        previous_proposal_error="hunk line count mismatch",
    )
    assert ModelPatchProposer(FakeProvider()).propose(request) == "NO_PATCH"


def test_unauthorized_patch_not_retried(actions, workspace, execution):
    proposer = RawProposer([invalid_count_diff("other.py"), make_diff(ORIGINAL, REPAIRED)], workspace)
    approvals = []

    def reviewer(plan):
        approvals.append(plan.request.action.value)
        return True

    result = create_loop(actions, proposer, reviewer, max_attempts=2).run("Fix calculator")

    assert result.status is RepairStatus.INVALID_PATCH
    assert "unauthorized" in result.reason
    assert result.model_attempts == 1
    assert result.applied_patches == 0
    assert not result.write_attempted
    assert len(proposer.requests) == 1
    assert execution == [ORIGINAL]
    assert approvals == ["run_tests"]
    assert (workspace / "calculator.py").read_text() == ORIGINAL


def test_multi_file_patch():

    diff = (
        make_diff(
            ORIGINAL,
            REPAIRED,
        )
        + make_diff(
            ORIGINAL,
            REPAIRED,
            path="other.py",
        )
    )

    with pytest.raises(ProposalError):

        parse_patch_proposal(
            diff,
            (
                "calculator.py",
                "other.py",
            ),
        )


def test_test_file_patch_rejected():

    diff = make_diff(
        ORIGINAL,
        REPAIRED,
        path="test_calculator.py",
    )

    with pytest.raises(ProposalError):

        parse_patch_proposal(
            diff,
            ("test_calculator.py",),
        )


@pytest.mark.parametrize(
    "content",
    [
        "",
        "Here is my proposed fix.",
        "a" * 40000,
        "<｜｜DSML｜｜ calls>",
    ],
    ids=["empty", "explanation", "oversized", "tool_protocol"],
)
def test_invalid_proposal(content):

    with pytest.raises(ProposalError):

        parse_patch_proposal(
            content,
            ("calculator.py",),
        )


def test_model_proposer_disables_tools():

    diff = make_diff(
        ORIGINAL,
        REPAIRED,
    )

    class FakeProvider:

        def complete(
            self,
            messages,
            *,
            tools,
            tool_choice,
        ):

            assert tools is None
            assert tool_choice is None

            assert messages[0]["role"] == "system"
            assert messages[1]["role"] == "user"

            return {
                "role": "assistant",
                "content": diff,
            }

    proposer = ModelPatchProposer(
        FakeProvider()
    )

    request = ProposalRequest(
        task="Fix addition",
        attempt=1,
        max_attempts=3,
        sources=(
            ("calculator.py", ORIGINAL),
        ),
        feedback={
            "status": "failed",
        },
    )

    assert proposer.propose(request) == diff


def test_model_tool_call_rejected():

    class FakeProvider:

        def complete(
            self,
            messages,
            **kwargs,
        ):

            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "synthetic",
                    },
                ],
            }

    proposer = ModelPatchProposer(
        FakeProvider()
    )

    request = ProposalRequest(
        task="Fix addition",
        attempt=1,
        max_attempts=3,
        sources=(
            ("calculator.py", ORIGINAL),
        ),
        feedback={},
    )

    with pytest.raises(ProposalError):

        proposer.propose(request)


class StructuredProvider:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def complete(self, messages, *, tools, tool_choice):
        assert tools is None and tool_choice is None
        self.requests.append(json.loads(messages[1]["content"]))
        return {"role": "assistant", "content": next(self.responses)}


def structured_request(source=ORIGINAL, path="calculator.py"):
    return ProposalRequest(task="Fix the bug", attempt=1, max_attempts=3,
                           sources=((path, source),), feedback={})


def structured_response(source, path="calculator.py"):
    return json.dumps({"path": path, "source": source})


def test_structured_generates_valid_diff_without_writing():
    from devagent.coding.patch import parse_diff

    provider = StructuredProvider([structured_response(REPAIRED)])
    diff = StructuredModelPatchProposer(provider).propose(structured_request())
    assert parse_patch_proposal(diff, ("calculator.py",))[0] == "calculator.py"
    assert len(parse_diff(diff)) == 1
    assert "-    return a - b" in diff and "+    return a + b" in diff
    assert provider.requests[0]["sources"]["calculator.py"] == ORIGINAL


def test_structured_binary_search_multiline_hunk_is_valid():
    from devagent.coding.patch import parse_diff
    from devagent.coding.benchmark import BENCHMARK_TASKS

    task = next(item for item in BENCHMARK_TASKS if item.task_id == "binary_search")
    provider = StructuredProvider([structured_response(task.reference_source, "solution.py")])
    diff = StructuredModelPatchProposer(provider).propose(structured_request(task.buggy_source, "solution.py"))
    patch = parse_diff(diff)
    assert len(patch) == 1 and patch[0].hunks
    assert parse_patch_proposal(diff, ("solution.py",))[1] == diff


@pytest.mark.parametrize("response", [
    "{invalid", '{"path":"calculator.py","path":"calculator.py","source":"x\\n"}',
    '{"path":"calculator.py","source":"x\\n","other":1}',
    '[{"path":"calculator.py","source":"x\\n"},{"path":"other.py","source":"x\\n"}]',
    json.dumps({"path": "calculator.py", "source": ""}),
    json.dumps({"path": "calculator.py", "source": "x" * (1024 * 1024)}),
    json.dumps({"path": "calculator.py", "source": "\ud800"}),
    json.dumps({"path": "calculator.py", "source": "x\r\n"}),
], ids=["invalid_json", "duplicate_key", "unknown_field", "multiple_files",
        "empty_source", "oversized_source", "invalid_utf8", "crlf_source"])
def test_structured_malformed_response_rejected(response):
    proposer = StructuredModelPatchProposer(StructuredProvider([response]))
    with pytest.raises(RetryableProposalError):
        proposer.propose(structured_request())


@pytest.mark.parametrize("path", ["other.py", "test_calculator.py", "../calculator.py", ".hidden.py"])
def test_structured_unauthorized_path_stops_immediately(path):
    proposer = StructuredModelPatchProposer(StructuredProvider([structured_response(REPAIRED, path)]))
    with pytest.raises(ProposalError) as error:
        proposer.propose(structured_request())
    assert not isinstance(error.value, RetryableProposalError)


def test_structured_no_patch_and_unchanged_source():
    for response in ("NO_PATCH", structured_response(ORIGINAL)):
        proposer = StructuredModelPatchProposer(StructuredProvider([response]))
        assert proposer.propose(structured_request()) == "NO_PATCH"


def test_structured_bad_json_retry_then_approved_patch(actions, workspace, execution):
    provider = StructuredProvider(["{invalid", structured_response(REPAIRED)])
    approvals = []
    def reviewer(plan):
        approvals.append(plan.request.action.value)
        return True
    result = create_loop(actions, StructuredModelPatchProposer(provider), reviewer, max_attempts=2).run("Fix calculator")
    assert result.status is RepairStatus.VERIFIED
    assert result.model_attempts == 2 and result.applied_patches == 1
    assert provider.requests[1]["previous_proposal_error"]
    assert execution == [ORIGINAL, REPAIRED]
    assert approvals == ["run_tests", "apply_patch", "run_tests"]
    assert (workspace / "calculator.py").read_text() == REPAIRED


def test_structured_retry_is_bounded_and_never_approves_patch(actions, workspace, execution):
    provider = StructuredProvider(["{invalid", "{invalid"])
    approvals = []
    def reviewer(plan):
        approvals.append(plan.request.action.value)
        return True
    result = create_loop(actions, StructuredModelPatchProposer(provider), reviewer, max_attempts=2).run("Fix calculator")
    assert result.status is RepairStatus.INVALID_PATCH and result.model_attempts == 2
    assert result.applied_patches == 0 and not result.write_attempted
    assert approvals == ["run_tests"] and execution == [ORIGINAL]
    assert (workspace / "calculator.py").read_text() == ORIGINAL


def test_structured_unchanged_does_not_request_patch_approval(actions, workspace, execution):
    provider = StructuredProvider([structured_response(ORIGINAL)])
    approvals = []
    def reviewer(plan):
        approvals.append(plan.request.action.value)
        return True
    result = create_loop(actions, StructuredModelPatchProposer(provider), reviewer).run("Fix calculator")
    assert result.status is RepairStatus.NO_PATCH
    assert not result.write_attempted and result.applied_patches == 0
    assert approvals == ["run_tests"] and execution == [ORIGINAL]
    assert (workspace / "calculator.py").read_text() == ORIGINAL


def test_structured_tool_call_is_not_retryable():
    class ToolProvider:
        def complete(self, messages, *, tools, tool_choice):
            return {"role": "assistant", "content": None, "tool_calls": [{"id": "call"}]}
    with pytest.raises(ProposalError) as error:
        StructuredModelPatchProposer(ToolProvider()).propose(structured_request())
    assert not isinstance(error.value, RetryableProposalError)


def test_structured_unauthorized_proposal_is_not_retried(actions, workspace, execution):
    provider = StructuredProvider([structured_response(REPAIRED, "other.py"), structured_response(REPAIRED)])
    approvals = []
    def reviewer(plan):
        approvals.append(plan.request.action.value)
        return True
    result = create_loop(actions, StructuredModelPatchProposer(provider), reviewer, max_attempts=2).run("Fix calculator")
    assert result.status is RepairStatus.INVALID_PATCH and result.model_attempts == 1
    assert len(provider.requests) == 1 and not result.write_attempted
    assert result.applied_patches == 0 and approvals == ["run_tests"]
    assert execution == [ORIGINAL] and (workspace / "calculator.py").read_text() == ORIGINAL
