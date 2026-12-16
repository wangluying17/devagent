from dataclasses import replace
from difflib import unified_diff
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
    ProposalError,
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