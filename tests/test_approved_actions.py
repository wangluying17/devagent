from dataclasses import replace
from uuid import uuid4

import pytest

from devagent.coding.approval import (
    ApprovalError,
    ApprovalGate,
    ApprovalState,
)
from devagent.coding.approved_actions import (
    ApprovedCodingActions,
    source_fingerprint,
)
from devagent.coding.models import CodingMode
from devagent.coding.sandbox import SandboxLimits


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


@pytest.fixture
def workspace(tmp_path):

    path = tmp_path / "workspace"

    path.mkdir()

    (path / "calculator.py").write_text(
        ORIGINAL,
        encoding="utf-8",
    )

    return path


@pytest.fixture
def actions(workspace):

    gate = ApprovalGate(
        workspace,
        CodingMode.REPAIR,
        uuid4(),
    )

    return ApprovedCodingActions(gate)


def approve(actions, plan):

    actions.gate.approve(
        plan.request.request_id,
        confirmation=plan.request.confirmation,
    )


def test_patch_without_approval(
    actions,
    workspace,
):

    plan = actions.prepare_patch(PATCH)

    with pytest.raises(ApprovalError):
        actions.apply_patch(plan)

    assert (
        workspace / "calculator.py"
    ).read_text() == ORIGINAL


def test_approved_patch(
    actions,
    workspace,
):

    plan = actions.prepare_patch(PATCH)

    approve(actions, plan)

    actions.apply_patch(plan)

    assert (
        workspace / "calculator.py"
    ).read_text() == REPAIRED

    assert (
        actions.gate.inspect(
            plan.request.request_id
        ).state
        is ApprovalState.CONSUMED
    )


def test_denied_patch(
    actions,
    workspace,
):

    plan = actions.prepare_patch(PATCH)

    actions.gate.deny(
        plan.request.request_id
    )

    with pytest.raises(ApprovalError):
        actions.apply_patch(plan)

    assert (
        workspace / "calculator.py"
    ).read_text() == ORIGINAL


def test_tampered_patch(
    actions,
    workspace,
):

    plan = actions.prepare_patch(PATCH)

    approve(actions, plan)

    changed = replace(
        plan,
        diff=PATCH.replace(
            "return a + b",
            "return a * b",
        ),
    )

    with pytest.raises(ApprovalError):
        actions.apply_patch(changed)

    assert (
        workspace / "calculator.py"
    ).read_text() == ORIGINAL


def test_modified_patch_source(
    actions,
    workspace,
):

    plan = actions.prepare_patch(PATCH)

    approve(actions, plan)

    source = ORIGINAL + "\n# changed\n"

    (workspace / "calculator.py").write_text(
        source
    )

    with pytest.raises(ApprovalError):
        actions.apply_patch(plan)

    assert (
        workspace / "calculator.py"
    ).read_text() == source


def test_tests_require_approval(
    actions,
    monkeypatch,
):

    plan = actions.prepare_tests()

    def unexpected_execution(*args, **kwargs):
        pytest.fail("test execution was not approved")

    monkeypatch.setattr(
        "devagent.coding.approved_actions.run_pytest",
        unexpected_execution,
    )

    with pytest.raises(ApprovalError):
        actions.run_tests(plan)


def test_approved_test_execution(
    actions,
    workspace,
    monkeypatch,
):

    result = object()
    calls = []

    def fake_run_pytest(
        root,
        *,
        limits,
    ):

        calls.append(
            (root, limits)
        )

        return result

    monkeypatch.setattr(
        "devagent.coding.approved_actions.run_pytest",
        fake_run_pytest,
    )

    plan = actions.prepare_tests()

    approve(actions, plan)

    assert actions.run_tests(plan) is result

    assert len(calls) == 1
    assert calls[0][0] == workspace.resolve()

    assert (
        actions.gate.inspect(
            plan.request.request_id
        ).state
        is ApprovalState.CONSUMED
    )


def test_test_approval_cannot_be_reused(
    actions,
    monkeypatch,
):

    calls = []

    def fake_run_pytest(*args, **kwargs):

        calls.append(True)

        return object()

    monkeypatch.setattr(
        "devagent.coding.approved_actions.run_pytest",
        fake_run_pytest,
    )

    plan = actions.prepare_tests()

    approve(actions, plan)

    actions.run_tests(plan)

    with pytest.raises(ApprovalError):
        actions.run_tests(plan)

    assert len(calls) == 1


def test_source_changes_after_approval(
    actions,
    workspace,
    monkeypatch,
):

    plan = actions.prepare_tests()

    approve(actions, plan)

    (workspace / "calculator.py").write_text(
        REPAIRED
    )

    def unexpected_execution(*args, **kwargs):
        pytest.fail("changed workspace was executed")

    monkeypatch.setattr(
        "devagent.coding.approved_actions.run_pytest",
        unexpected_execution,
    )

    with pytest.raises(
        ApprovalError,
        match="workspace source changed",
    ):
        actions.run_tests(plan)


def test_changed_test_limits(
    actions,
    monkeypatch,
):

    plan = actions.prepare_tests(
        limits=SandboxLimits(
            timeout_seconds=10,
        ),
    )

    approve(actions, plan)

    changed = replace(
        plan,
        timeout_seconds=20,
    )

    def unexpected_execution(*args, **kwargs):
        pytest.fail("modified limits were accepted")

    monkeypatch.setattr(
        "devagent.coding.approved_actions.run_pytest",
        unexpected_execution,
    )

    with pytest.raises(ApprovalError):
        actions.run_tests(changed)


def test_failed_execution_consumes_approval(
    actions,
    monkeypatch,
):

    def failed_execution(*args, **kwargs):
        raise RuntimeError("synthetic execution failure")

    monkeypatch.setattr(
        "devagent.coding.approved_actions.run_pytest",
        failed_execution,
    )

    plan = actions.prepare_tests()

    approve(actions, plan)

    with pytest.raises(RuntimeError):
        actions.run_tests(plan)

    assert (
        actions.gate.inspect(
            plan.request.request_id
        ).state
        is ApprovalState.CONSUMED
    )


def test_source_fingerprint_is_stable(
    workspace,
):

    before = source_fingerprint(workspace)
    after = source_fingerprint(workspace)

    assert before == after


def test_source_fingerprint_changes(
    workspace,
):

    before = source_fingerprint(workspace)

    (workspace / "calculator.py").write_text(
        REPAIRED
    )

    assert (
        source_fingerprint(workspace)
        != before
    )


def test_source_fingerprint_ignores_hidden_files(
    workspace,
):

    before = source_fingerprint(workspace)

    (workspace / ".env").write_text(
        "SECRET=synthetic\n"
    )

    (workspace / ".hidden.py").write_text(
        "secret = 'synthetic'\n"
    )

    assert (
        source_fingerprint(workspace)
        == before
    )


def test_source_fingerprint_rejects_symlink(
    workspace,
    tmp_path,
):

    outside = tmp_path / "outside.py"

    outside.write_text("value = 1\n")

    (workspace / "linked.py").symlink_to(
        outside
    )

    with pytest.raises(ApprovalError):
        source_fingerprint(workspace)


def test_source_fingerprint_rejects_hardlink(
    workspace,
    tmp_path,
):

    outside = tmp_path / "outside.py"

    outside.write_text("value = 1\n")

    (workspace / "linked.py").hardlink_to(
        outside
    )

    with pytest.raises(ApprovalError):
        source_fingerprint(workspace)


def test_analyze_mode_cannot_prepare_patch(
    workspace,
):

    gate = ApprovalGate(
        workspace,
        CodingMode.ANALYZE,
        uuid4(),
    )

    actions = ApprovedCodingActions(gate)

    with pytest.raises(ApprovalError):
        actions.prepare_patch(PATCH)


def test_patch_mode_cannot_prepare_tests(
    workspace,
):

    gate = ApprovalGate(
        workspace,
        CodingMode.PATCH,
        uuid4(),
    )

    actions = ApprovedCodingActions(gate)

    with pytest.raises(ApprovalError):
        actions.prepare_tests()