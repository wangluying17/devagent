import os

from dataclasses import replace

import pytest

from devagent.coding import patch as module

from devagent.coding.patch import (
    PatchApplyError,
    PatchEngine,
    PatchError,
    generate_diff,
    parse_diff,
)


@pytest.fixture
def workspace(tmp_path):
    (tmp_path / "a.py").write_text(
        "value = 1\n"
    )

    (tmp_path / "b.py").write_text(
        "value = 2\n"
    )

    return tmp_path


def change(path, old=1, new=3):
    return generate_diff(
        path,
        f"value = {old}\n",
        f"value = {new}\n",
    )


def test_preview_and_apply(workspace):
    engine = PatchEngine(workspace)

    plan = engine.preview(
        change("a.py")
    )

    # preview must not modify source files
    assert (
        (workspace / "a.py").read_text()
        == "value = 1\n"
    )

    assert (
        plan.changes[0].before_sha256
        != plan.changes[0].after_sha256
    )

    assert engine.apply(
        plan,
        confirm=plan.digest,
    ) == ("a.py",)

    assert (
        (workspace / "a.py").read_text()
        == "value = 3\n"
    )


@pytest.mark.parametrize(
    "old,new",
    [
        (
            "",
            "x = 1\n",
        ),
        (
            "x = 1\n",
            "",
        ),
        (
            "a\nb\n",
            "start\na\nb\nend\n",
        ),
        (
            "a\nb\nc\n",
            "a\nc\n",
        ),
        (
            "# 中文\nx = 1\n",
            "# 中文\nx = 2\n",
        ),
        (
            "\n".join(map(str, range(40))) + "\n",
            "changed\n"
            + "\n".join(map(str, range(1, 39)))
            + "\nlast\n",
        ),
    ],
)
def test_roundtrip(tmp_path, old, new):
    source = tmp_path / "main.py"

    source.write_bytes(
        old.encode()
    )

    engine = PatchEngine(tmp_path)

    plan = engine.preview(
        generate_diff(
            "main.py",
            old,
            new,
        )
    )

    engine.apply(
        plan,
        confirm=plan.digest,
    )

    assert source.read_bytes() == new.encode()


def test_multiple_files(workspace):
    engine = PatchEngine(workspace)

    plan = engine.preview(
        change("a.py")
        + change("b.py", 2, 4)
    )

    assert engine.apply(
        plan,
        confirm=plan.digest,
    ) == ("a.py", "b.py")

    assert (
        (workspace / "a.py").read_text()
        == "value = 3\n"
    )

    assert (
        (workspace / "b.py").read_text()
        == "value = 4\n"
    )


@pytest.mark.parametrize(
    "path",
    [
        "../outside.py",
        "/tmp/outside.py",
        ".git/config.py",
        "dir/../a.py",
        "dir//a.py",
        "venv/a.py",
        "a.txt",
        "dir\\a.py",
    ],
)
def test_unsafe_paths(path):
    diff = (
        change("a.py")
        .replace("a/a.py", "a/" + path)
        .replace("b/a.py", "b/" + path)
    )

    with pytest.raises(PatchError):
        parse_diff(diff)


@pytest.mark.parametrize(
    "diff",
    [
        "",
        "```diff\n",
        change("a.py").replace(
            "+++ b/a.py",
            "+++ b/b.py",
        ),
        change("a.py") + change("a.py"),
        change("a.py").replace(
            "@@ -1 +1 @@",
            "@@ -1,2 +1 @@",
        ),
        change("a.py").replace(
            "-value = 1",
            "?value = 1",
        ),
        change("a.py")
        + "\\ No newline at end of file\n",
        (
            "--- /dev/null\n"
            "+++ b/a.py\n"
            "@@ -0,0 +1 @@\n"
            "+x\n"
        ),
        pytest.param("x" * (module.MAX_BYTES + 1) + "\n", id="oversized_diff"),
    ],
)
def test_invalid_diff(diff):
    with pytest.raises(PatchError):
        parse_diff(diff)


@pytest.mark.parametrize(
    "diff",
    [
        change("a.py", 9, 3),
        change("a.py").replace(
            "@@ -1 +1 @@",
            "@@ -1 +2 @@",
        ),
        change("a.py").replace(
            "@@ -1 +1 @@",
            "@@ -3 +3 @@",
        ),
    ],
)
def test_invalid_hunk_application(
    workspace,
    diff,
):
    with pytest.raises(PatchError):
        PatchEngine(workspace).preview(diff)

    assert (
        (workspace / "a.py").read_text()
        == "value = 1\n"
    )


def test_explicit_confirmation(workspace):
    engine = PatchEngine(workspace)

    plan = engine.preview(
        change("a.py")
    )

    with pytest.raises(
        PatchError,
        match="confirmation",
    ):
        engine.apply(
            plan,
            confirm="wrong",
        )

    assert (
        (workspace / "a.py").read_text()
        == "value = 1\n"
    )


def test_stale_preview_prevents_all_writes(
    workspace,
):
    engine = PatchEngine(workspace)

    plan = engine.preview(
        change("a.py")
        + change("b.py", 2, 4)
    )

    # simulate an edit after preview
    (workspace / "b.py").write_text(
        "value = 99\n"
    )

    with pytest.raises(
        PatchError,
        match="stale",
    ):
        engine.apply(
            plan,
            confirm=plan.digest,
        )

    # neither original target should be overwritten
    assert (
        (workspace / "a.py").read_text()
        == "value = 1\n"
    )

    assert (
        (workspace / "b.py").read_text()
        == "value = 99\n"
    )


def test_preview_cannot_be_modified(workspace):
    engine = PatchEngine(workspace)

    plan = engine.preview(
        change("a.py")
    )

    forged = replace(
        plan,
        changes=(
            replace(
                plan.changes[0],
                after=b"evil\n",
            ),
        ),
    )

    with pytest.raises(
        PatchError,
        match="stale",
    ):
        engine.apply(
            forged,
            confirm=forged.digest,
        )

    assert (
        (workspace / "a.py").read_text()
        == "value = 1\n"
    )


def test_replay_rejected(workspace):
    engine = PatchEngine(workspace)

    plan = engine.preview(
        change("a.py")
    )

    engine.apply(
        plan,
        confirm=plan.digest,
    )

    with pytest.raises(
        PatchError,
        match="stale",
    ):
        engine.apply(
            plan,
            confirm=plan.digest,
        )


@pytest.mark.parametrize(
    "kind",
    [
        "symlink",
        "hardlink",
        "directory",
        "fifo",
        "missing",
    ],
)
def test_unsafe_file_types(
    tmp_path,
    kind,
):
    outside = tmp_path / "original.py"

    outside.write_text(
        "value = 1\n"
    )

    root = tmp_path / "workspace"
    root.mkdir()

    target = root / "a.py"

    if kind == "symlink":
        target.symlink_to(outside)

    elif kind == "hardlink":
        os.link(outside, target)

    elif kind == "directory":
        target.mkdir()

    elif kind == "fifo":
        os.mkfifo(target)

    with pytest.raises(PatchError):
        PatchEngine(root).preview(
            change("a.py")
        )

    assert (
        outside.read_text()
        == "value = 1\n"
    )


def test_symlink_parent(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()

    (tmp_path / "a.py").write_text(
        "value = 1\n"
    )

    (root / "linked").symlink_to(
        tmp_path,
        target_is_directory=True,
    )

    with pytest.raises(PatchError):
        PatchEngine(root).preview(
            change("linked/a.py")
        )


def test_preserve_permissions(workspace):
    path = workspace / "a.py"

    path.chmod(0o640)

    engine = PatchEngine(workspace)

    plan = engine.preview(
        change("a.py")
    )

    engine.apply(
        plan,
        confirm=plan.digest,
    )

    assert (
        path.stat().st_mode & 0o777
        == 0o640
    )


def test_rollback_after_second_file_failure(
    workspace,
    monkeypatch,
):
    engine = PatchEngine(workspace)

    plan = engine.preview(
        change("a.py")
        + change("b.py", 2, 4)
    )

    original = module.os.replace

    def fail_second(src, dst, **kwargs):

        if dst == "b.py":
            raise OSError(
                "injected failure"
            )

        return original(
            src,
            dst,
            **kwargs,
        )

    monkeypatch.setattr(
        module.os,
        "replace",
        fail_second,
    )

    with pytest.raises(
        PatchApplyError
    ) as failure:

        engine.apply(
            plan,
            confirm=plan.digest,
        )

    assert failure.value.unrestored == ()

    assert (
        (workspace / "a.py").read_text()
        == "value = 1\n"
    )

    assert (
        (workspace / "b.py").read_text()
        == "value = 2\n"
    )

    assert not list(
        workspace.glob(
            ".devagent-patch-*"
        )
    )


def test_rollback_failure_is_reported(
    workspace,
    monkeypatch,
):
    engine = PatchEngine(workspace)

    plan = engine.preview(
        change("a.py")
        + change("b.py", 2, 4)
    )

    original = module.os.replace

    calls = 0

    def fail_after_first(
        src,
        dst,
        **kwargs,
    ):
        nonlocal calls

        calls += 1

        if calls > 1:
            raise OSError(
                "injected failure"
            )

        return original(
            src,
            dst,
            **kwargs,
        )

    monkeypatch.setattr(
        module.os,
        "replace",
        fail_after_first,
    )

    with pytest.raises(
        PatchApplyError
    ) as failure:

        engine.apply(
            plan,
            confirm=plan.digest,
        )

    # do not falsely report a successful rollback
    assert (
        failure.value.unrestored
        == ("a.py",)
    )

    assert (
        (workspace / "a.py").read_text()
        == "value = 3\n"
    )

    assert (
        (workspace / "b.py").read_text()
        == "value = 2\n"
    )