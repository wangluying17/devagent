import os
from uuid import uuid4

import pytest

from devagent.memory.checkpoint import (
    InvalidCheckpoint,
    configuration_fingerprint,
    seal_checkpoint,
)
from devagent.memory.models import (
    Checkpoint,
    Run,
    RunStatus,
)
from devagent.memory.recovery import InvalidRecoveryState
from devagent.memory.recovery_workspace import (
    workspace_fingerprint,
    verify_recovery_workspace,
)


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()

    (root / "main.py").write_text(
        "print('hello')\n",
        encoding="utf-8",
    )

    (root / "README.md").write_text(
        "# example project\n",
        encoding="utf-8",
    )

    return root.resolve()


def make_workspace_case(workspace):
    # build a sealed checkpoint with workspace evidence
    run = Run(
        session_id=uuid4(),
        task="inspect repository",
        workspace=str(workspace),
        status=RunStatus.RUNNING,
        max_steps=8,
    )

    manifest = {
        "provider": "fake",
        "model": "model",
        "retrieval": "none",
        "max_steps": 8,
        "token_budget": None,
        "workspace_identifier": str(workspace),
        "system_prompt_digest": None,
        "skill_digest": None,
        "tool_schema_digest": None,
        "embedding_model": None,
        "reserved_output_tokens": 2048,
    }

    checkpoint = seal_checkpoint(
        Checkpoint(
            run_id=run.run_id,
            through_seq=1,
            checkpoint_sequence=1,
            run_version=run.version,
            run_status=run.status,
            current_round=0,
            execution_cursor="before_model",
            configuration_fingerprint=(
                configuration_fingerprint(**manifest)
            ),
            fingerprint_manifest=manifest,
            workspace_fingerprint=(
                workspace_fingerprint(workspace)
            ),
            attempted_model_rounds=0,
            completed_model_rounds=0,
            committed_tool_count=0,
            max_steps=8,
            original_task=run.task,
            original_system_prompt="system",
            raw_history=[
                {
                    "role": "system",
                    "content": "system",
                },
                {
                    "role": "user",
                    "content": run.task,
                },
            ],
        )
    )

    return run, checkpoint


def test_workspace_fingerprint_deterministic(
    tmp_path,
):
    first = tmp_path / "first"
    second = tmp_path / "second"

    first.mkdir()
    second.mkdir()

    # create identical files in different orders
    (first / "a.py").write_text(
        "a = 1",
        encoding="utf-8",
    )

    (first / "b.py").write_text(
        "b = 2",
        encoding="utf-8",
    )

    (second / "b.py").write_text(
        "b = 2",
        encoding="utf-8",
    )

    (second / "a.py").write_text(
        "a = 1",
        encoding="utf-8",
    )

    assert (
        workspace_fingerprint(first)
        == workspace_fingerprint(second)
    )


@pytest.mark.parametrize(
    "change",
    [
        "modify",
        "add",
        "delete",
        "rename",
    ],
)
def test_workspace_content_changes(
    workspace,
    change,
):
    original = workspace_fingerprint(workspace)

    if change == "modify":
        (workspace / "main.py").write_text(
            "print('changed')\n",
            encoding="utf-8",
        )

    elif change == "add":
        (workspace / "utils.py").write_text(
            "value = 1",
            encoding="utf-8",
        )

    elif change == "delete":
        (workspace / "main.py").unlink()

    elif change == "rename":
        (workspace / "main.py").rename(
            workspace / "app.py"
        )

    assert (
        workspace_fingerprint(workspace)
        != original
    )


def test_workspace_excluded_entries(
    workspace,
):
    original = workspace_fingerprint(workspace)

    (workspace / ".env").write_text(
        "synthetic value",
        encoding="utf-8",
    )

    (workspace / "credentials.txt").write_text(
        "synthetic credentials",
        encoding="utf-8",
    )

    (workspace / "image.png").write_bytes(
        b"synthetic image"
    )

    for name in (
        ".git",
        ".venv",
        "__pycache__",
        "node_modules",
        "venv",
    ):
        directory = workspace / name
        directory.mkdir()

        (directory / "ignored.py").write_text(
            "ignored = True",
            encoding="utf-8",
        )

    assert (
        workspace_fingerprint(workspace)
        == original
    )


def test_empty_workspace(tmp_path):
    root = tmp_path / "empty"
    root.mkdir()

    first = workspace_fingerprint(root)
    second = workspace_fingerprint(root)

    assert first == second
    assert first.startswith("sha256:")
    assert len(first) == 71


@pytest.mark.parametrize(
    "link_type",
    [
        "file",
        "directory",
    ],
)
def test_workspace_rejects_symbolic_links(
    workspace,
    tmp_path,
    link_type,
):
    if link_type == "file":
        target = tmp_path / "outside.py"

        target.write_text(
            "outside = True",
            encoding="utf-8",
        )

        link = workspace / "link.py"

    else:
        target = tmp_path / "outside"
        target.mkdir()

        link = workspace / "link-directory"

    link.symlink_to(target)

    with pytest.raises(
        InvalidRecoveryState,
        match="symbolic link",
    ):
        workspace_fingerprint(workspace)


def test_workspace_rejects_symlink_root(
    workspace,
    tmp_path,
):
    link = tmp_path / "linked-workspace"
    link.symlink_to(workspace)

    with pytest.raises(
        InvalidRecoveryState,
        match="symbolic link workspace",
    ):
        workspace_fingerprint(link)


def test_workspace_rejects_special_file(
    workspace,
):
    os.mkfifo(workspace / "pipe.txt")

    with pytest.raises(
        InvalidRecoveryState,
        match="unsupported workspace file type",
    ):
        workspace_fingerprint(workspace)


def test_workspace_rejects_hard_link(
    workspace,
    tmp_path,
):
    outside = tmp_path / "outside.py"

    outside.write_text(
        "outside = True",
        encoding="utf-8",
    )

    os.link(
        outside,
        workspace / "linked.py",
    )

    with pytest.raises(
        InvalidRecoveryState,
        match="hard-linked",
    ):
        workspace_fingerprint(workspace)


@pytest.mark.parametrize(
    ("limits", "message"),
    [
        (
            {"max_files": 1},
            "file limit",
        ),
        (
            {"max_bytes": 1},
            "byte limit",
        ),
        (
            {"max_entries": 1},
            "entry limit",
        ),
    ],
)
def test_workspace_scan_limits(
    workspace,
    limits,
    message,
):
    with pytest.raises(
        InvalidRecoveryState,
        match=message,
    ):
        workspace_fingerprint(
            workspace,
            **limits,
        )


@pytest.mark.parametrize(
    "limits",
    [
        {"max_files": 0},
        {"max_bytes": -1},
        {"max_entries": True},
    ],
)
def test_workspace_invalid_limits(
    workspace,
    limits,
):
    with pytest.raises(
        InvalidRecoveryState,
        match="invalid workspace scan limit",
    ):
        workspace_fingerprint(
            workspace,
            **limits,
        )


def test_verify_matching_workspace(
    workspace,
):
    run, checkpoint = make_workspace_case(
        workspace
    )

    assert verify_recovery_workspace(
        run=run,
        checkpoint=checkpoint,
        workspace=workspace,
    ) is None


def test_verify_changed_workspace(
    workspace,
):
    run, checkpoint = make_workspace_case(
        workspace
    )

    (workspace / "main.py").write_text(
        "print('changed')",
        encoding="utf-8",
    )

    with pytest.raises(
        InvalidRecoveryState,
        match="workspace fingerprint mismatch",
    ):
        verify_recovery_workspace(
            run=run,
            checkpoint=checkpoint,
            workspace=workspace,
        )


def test_verify_different_workspace_identity(
    workspace,
    tmp_path,
):
    run, checkpoint = make_workspace_case(
        workspace
    )

    other = tmp_path / "another-workspace"
    other.mkdir()

    # identical contents do not imply identical identity
    for path in workspace.iterdir():
        (other / path.name).write_bytes(
            path.read_bytes()
        )

    assert (
        workspace_fingerprint(workspace)
        == workspace_fingerprint(other)
    )

    with pytest.raises(
        InvalidRecoveryState,
        match="workspace identity mismatch",
    ):
        verify_recovery_workspace(
            run=run,
            checkpoint=checkpoint,
            workspace=other,
        )


def test_verify_missing_workspace_fingerprint(
    workspace,
):
    run, checkpoint = make_workspace_case(
        workspace
    )

    incomplete = seal_checkpoint(
        checkpoint.model_copy(
            update={
                "checksum": None,
                "workspace_fingerprint": None,
            }
        )
    )

    with pytest.raises(
        InvalidRecoveryState,
        match="missing stored workspace fingerprint",
    ):
        verify_recovery_workspace(
            run=run,
            checkpoint=incomplete,
            workspace=workspace,
        )


def test_verify_corrupt_workspace_checkpoint(
    workspace,
):
    run, checkpoint = make_workspace_case(
        workspace
    )

    corrupted = checkpoint.model_copy(
        update={
            "checksum": "invalid-checksum",
        }
    )

    with pytest.raises(InvalidCheckpoint):
        verify_recovery_workspace(
            run=run,
            checkpoint=corrupted,
            workspace=workspace,
        )


def test_verify_stale_workspace_checkpoint(
    workspace,
):
    run, checkpoint = make_workspace_case(
        workspace
    )

    newer = run.model_copy(
        update={
            "version": run.version + 1,
        }
    )

    with pytest.raises(
        InvalidRecoveryState,
        match="run version",
    ):
        verify_recovery_workspace(
            run=newer,
            checkpoint=checkpoint,
            workspace=workspace,
        )


def test_workspace_missing_directory(
    tmp_path,
):
    with pytest.raises(
        InvalidRecoveryState,
        match="workspace is unavailable",
    ):
        workspace_fingerprint(
            tmp_path / "missing"
        )