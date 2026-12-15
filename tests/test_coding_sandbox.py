import json
import os
import sys

from pathlib import Path
from types import SimpleNamespace

import pytest

from devagent.coding import sandbox as module

from devagent.coding.sandbox import (
    DockerSandbox,
    ProcessCapture,
    SandboxCleanupError,
    SandboxCommand,
    SandboxError,
    SandboxLimits,
    SandboxStatus,
)


IMAGE_ID = "sha256:" + "a" * 64


def captured(
    output=b"",
    code=0,
    status=SandboxStatus.COMPLETED,
):
    return ProcessCapture(
        status=status,
        returncode=code,
        output=output,
    )


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()

    (root / "main.py").write_text(
        "print('hello sandbox')\n",
        encoding="utf-8",
    )

    return root


@pytest.fixture
def fake_docker(monkeypatch):

    state = SimpleNamespace(
        calls=[],

        info=captured(b"linux\n"),

        image=captured(
            (IMAGE_ID + "\n{}\n").encode()
        ),

        create=captured(b"container-id\n"),

        start=captured(b"hello sandbox\n"),

        exit_state={
            "Status": "exited",
            "Running": False,
            "ExitCode": 0,
            "OOMKilled": False,
            "Error": "",
        },

        remove=captured(b"removed\n"),
        remaining=captured(),

        snapshot_files=None,
        snapshot_content=None,
        snapshot_mode=None,
    )

    monkeypatch.setenv(
        "DOCKER_HOST",
        "unix:///tmp/devagent-test.sock",
    )

    monkeypatch.delenv(
        "DOCKER_CONTEXT",
        raising=False,
    )

    monkeypatch.setenv(
        "DEEPSEEK_API_KEY",
        "synthetic-secret",
    )

    monkeypatch.setattr(
        module.shutil,
        "which",
        lambda name: "/usr/bin/docker",
    )

    def capture(
        argv,
        *,
        timeout_seconds,
        max_output_bytes,
        env=None,
    ):
        assert argv[1] == "--config"
        assert argv[3] == "--host"

        # verify no host credentials are inherited
        assert "DEEPSEEK_API_KEY" not in env
        assert "DOCKER_HOST" not in env

        config = Path(argv[2]) / "config.json"

        assert json.loads(
            config.read_text()
        ) == {}

        args = argv[5:]

        state.calls.append({
            "args": args,
            "timeout": timeout_seconds,
            "output_limit": max_output_bytes,
        })

        if args[0] == "info":
            return state.info

        if args[:2] == [
            "image",
            "inspect",
        ]:
            return state.image

        if args[:2] == [
            "container",
            "create",
        ]:
            mount = args[
                args.index("--mount") + 1
            ]

            path = mount.split(
                "source=",
                1,
            )[1].split(
                ",target=",
                1,
            )[0]

            snapshot = Path(path)

            state.snapshot_files = sorted(
                file.relative_to(
                    snapshot
                ).as_posix()
                for file in snapshot.rglob("*")
                if file.is_file()
            )

            if (snapshot / "main.py").exists():
                state.snapshot_content = (
                    snapshot / "main.py"
                ).read_text()

                state.snapshot_mode = (
                    snapshot / "main.py"
                ).stat().st_mode & 0o777

            return state.create

        if args[:2] == [
            "container",
            "start",
        ]:
            return state.start

        if args[:2] == [
            "container",
            "inspect",
        ]:
            return captured(
                json.dumps(
                    state.exit_state
                ).encode()
            )

        if args[:2] == [
            "container",
            "rm",
        ]:
            return state.remove

        if args[:2] == [
            "container",
            "ls",
        ]:
            return state.remaining

        raise AssertionError(
            f"unexpected docker command: {args}"
        )

    monkeypatch.setattr(
        module,
        "_capture",
        capture,
    )

    return state


def find_command(
    fake,
    first,
    second,
):
    return next(
        call
        for call in fake.calls
        if call["args"][:2] == [
            first,
            second,
        ]
    )


def test_sandbox_execution(
    workspace,
    fake_docker,
):
    result = DockerSandbox().run(
        workspace,
        SandboxCommand.PYTHON_FILE,
        script="main.py",
    )

    assert result.success

    assert (
        result.status
        is SandboxStatus.COMPLETED
    )

    assert result.exit_code == 0
    assert result.cleaned_up
    assert result.image_id == IMAGE_ID

    assert (
        result.output
        == "hello sandbox\n"
    )

    assert result.output_bytes == 14

    create = find_command(
        fake_docker,
        "container",
        "create",
    )["args"]

    expected = {
        "--network": "none",
        "--ipc": "none",
        "--user": "65534:65534",
        "--cap-drop": "ALL",
        "--security-opt": "no-new-privileges=true",
        "--cpus": "1.0",
        "--memory": "256m",
        "--memory-swap": "256m",
        "--pids-limit": "64",
        "--pull": "never",
        "--log-driver": "none",
        "--restart": "no",
        "--entrypoint": "/usr/local/bin/python",
    }

    for flag, value in expected.items():
        assert create[
            create.index(flag) + 1
        ] == value

    assert "--read-only" in create
    assert "--privileged" not in create
    assert "--publish" not in create

    assert IMAGE_ID in create

    assert create[-1] == (
        "/workspace/main.py"
    )

    mount = create[
        create.index("--mount") + 1
    ]

    assert mount.endswith(
        ",target=/workspace,readonly"
    )

    cleanup = find_command(
        fake_docker,
        "container",
        "rm",
    )["args"]

    assert "--force" in cleanup

    assert (
        cleanup[-1]
        == result.container_name
    )


def test_snapshot_filters_private_files(
    workspace,
    fake_docker,
):
    original = (
        workspace / "main.py"
    ).read_text()

    (workspace / ".env").write_text(
        "SECRET=synthetic\n"
    )

    (workspace / ".hidden.py").write_text(
        "secret = 1\n"
    )

    (workspace / "notes.txt").write_text(
        "private notes\n"
    )

    cache = workspace / "__pycache__"
    cache.mkdir()

    (cache / "ignored.py").write_text(
        "ignored = True\n"
    )

    DockerSandbox().run(
        workspace,
        SandboxCommand.PYTHON_FILE,
        script="main.py",
    )

    assert fake_docker.snapshot_files == [
        "main.py",
    ]

    assert (
        fake_docker.snapshot_mode
        == 0o444
    )

    assert (
        fake_docker.snapshot_content
        == original
    )

    assert (
        (workspace / "main.py").read_text()
        == original
    )


@pytest.mark.parametrize(
    "exit_code,oom",
    [
        (1, False),
        (137, True),
    ],
)
def test_unsuccessful_exit(
    workspace,
    fake_docker,
    exit_code,
    oom,
):
    fake_docker.start = captured(
        b"execution failed\n",
        code=exit_code,
    )

    fake_docker.exit_state.update({
        "ExitCode": exit_code,
        "OOMKilled": oom,
    })

    result = DockerSandbox().run(
        workspace
    )

    assert not result.success

    assert (
        result.status
        is SandboxStatus.COMPLETED
    )

    assert result.exit_code == exit_code
    assert result.oom_killed is oom
    assert result.cleaned_up


@pytest.mark.parametrize(
    "status",
    [
        SandboxStatus.TIMEOUT,
        SandboxStatus.OUTPUT_LIMIT,
    ],
)
def test_interrupted_execution(
    workspace,
    fake_docker,
    status,
):
    fake_docker.start = captured(
        b"partial output",
        code=None,
        status=status,
    )

    limits = SandboxLimits(
        timeout_seconds=5,
        max_output_bytes=1024,
    )

    result = DockerSandbox().run(
        workspace,
        limits=limits,
    )

    assert result.status is status
    assert result.exit_code is None
    assert not result.success
    assert result.cleaned_up

    start = find_command(
        fake_docker,
        "container",
        "start",
    )

    assert start["timeout"] == 5
    assert start["output_limit"] == 1024

    assert not any(
        call["args"][:2] == [
            "container",
            "inspect",
        ]
        for call in fake_docker.calls
    )

    find_command(
        fake_docker,
        "container",
        "rm",
    )


def test_cleanup_failure_is_reported(
    workspace,
    fake_docker,
):
    fake_docker.remove = captured(
        b"remove failed",
        code=1,
    )

    fake_docker.remaining = captured(
        b"remaining container\n"
    )

    with pytest.raises(
        SandboxCleanupError
    ) as error:

        DockerSandbox().run(
            workspace
        )

    assert (
        error.value.container_name.startswith(
            "devagent-sandbox-"
        )
    )


def test_missing_container_cleanup(
    workspace,
    fake_docker,
):
    fake_docker.create = captured(
        b"create failed",
        code=1,
    )

    fake_docker.remove = captured(
        b"container not found",
        code=1,
    )

    fake_docker.remaining = captured()

    with pytest.raises(
        SandboxError,
        match="unable to create",
    ):
        DockerSandbox().run(
            workspace
        )

    find_command(
        fake_docker,
        "container",
        "rm",
    )

    find_command(
        fake_docker,
        "container",
        "ls",
    )


def test_creation_timeout(
    workspace,
    fake_docker,
):
    fake_docker.create = captured(
        code=None,
        status=SandboxStatus.TIMEOUT,
    )

    with pytest.raises(
        SandboxError,
        match="creation outcome uncertain",
    ):
        DockerSandbox().run(
            workspace
        )

    find_command(
        fake_docker,
        "container",
        "rm",
    )


def test_missing_image(
    workspace,
    fake_docker,
):
    fake_docker.image = captured(
        b"image not found",
        code=1,
    )

    with pytest.raises(
        SandboxError,
        match="image unavailable",
    ):
        DockerSandbox().run(
            workspace
        )

    assert not any(
        call["args"][:2] == [
            "container",
            "create",
        ]
        for call in fake_docker.calls
    )


def test_image_volumes_rejected(
    workspace,
    fake_docker,
):
    fake_docker.image = captured(
        (
            IMAGE_ID
            + '\n{"Volumes": {"/data": {}}}\n'
        ).encode()
    )

    with pytest.raises(
        SandboxError,
        match="writable volumes",
    ):
        DockerSandbox().run(
            workspace
        )

@pytest.mark.parametrize(
    "config",
    [
        {},
        {"Volumes": None},
        {"Volumes": {}},
        {"Env": ["PYTHON_VERSION=3.11.18"]},
    ],
)
def test_image_config_compatibility(
    workspace,
    fake_docker,
    config,
):
    fake_docker.image = captured(
        (
            IMAGE_ID
            + "\n"
            + json.dumps(config)
            + "\n"
        ).encode()
    )

    result = DockerSandbox().run(
        workspace
    )

    assert result.success
    assert result.image_id == IMAGE_ID


@pytest.mark.parametrize(
    "config",
    [
        "null",
        "[]",
        '"invalid"',
        '{"Volumes": true}',
        '{"Volumes": []}',
        "invalid-json",
    ],
)
def test_invalid_image_config(
    workspace,
    fake_docker,
    config,
):
    fake_docker.image = captured(
        (
            IMAGE_ID
            + "\n"
            + config
            + "\n"
        ).encode()
    )

    with pytest.raises(SandboxError):
        DockerSandbox().run(
            workspace
        )

    assert not any(
        call["args"][:2] == [
            "container",
            "create",
        ]
        for call in fake_docker.calls
    )

def test_invalid_container_state(
    workspace,
    fake_docker,
):
    fake_docker.exit_state[
        "Status"
    ] = "running"

    with pytest.raises(
        SandboxError,
        match="did not exit normally",
    ):
        DockerSandbox().run(
            workspace
        )

    find_command(
        fake_docker,
        "container",
        "rm",
    )


def test_remote_docker_rejected(
    workspace,
    fake_docker,
    monkeypatch,
):
    monkeypatch.setenv(
        "DOCKER_HOST",
        "tcp://192.0.2.1:2375",
    )

    with pytest.raises(
        SandboxError,
        match="local unix",
    ):
        DockerSandbox().run(
            workspace
        )

    assert fake_docker.calls == []


def test_missing_docker(
    workspace,
    monkeypatch,
):
    monkeypatch.setattr(
        module.shutil,
        "which",
        lambda name: None,
    )

    with pytest.raises(
        SandboxError,
        match="executable not found",
    ):
        DockerSandbox().run(
            workspace
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"timeout_seconds": 0},
        {"timeout_seconds": 121},
        {"timeout_seconds": True},
        {"max_output_bytes": 0},
        {"max_output_bytes": 262145},
        {"memory_mb": 64},
        {"memory_mb": 2048},
        {"memory_mb": "256"},
    ],
)
def test_invalid_limits(kwargs):
    with pytest.raises(ValueError):
        SandboxLimits(**kwargs)


@pytest.mark.parametrize(
    "script",
    [
        "../outside.py",
        "/tmp/outside.py",
        "-c",
        "main.sh",
        "dir//main.py",
        ".hidden.py",
        "main.py;echo hello",
    ],
)
def test_invalid_script_paths(
    workspace,
    script,
):
    with pytest.raises(
        SandboxError,
        match="invalid python script",
    ):
        DockerSandbox().run(
            workspace,
            SandboxCommand.PYTHON_FILE,
            script=script,
        )


def test_missing_script(
    workspace,
):
    with pytest.raises(
        SandboxError,
        match="not found in snapshot",
    ):
        DockerSandbox().run(
            workspace,
            SandboxCommand.PYTHON_FILE,
            script="missing.py",
        )


def test_script_disallowed_for_unittest(
    workspace,
):
    with pytest.raises(
        SandboxError,
        match="only supported",
    ):
        DockerSandbox().run(
            workspace,
            SandboxCommand.UNITTEST,
            script="main.py",
        )


@pytest.mark.parametrize(
    "kind",
    [
        "symlink",
        "hardlink",
        "fifo",
    ],
)
def test_unsafe_workspace_entries(
    workspace,
    tmp_path,
    kind,
):
    outside = tmp_path / "outside.py"

    outside.write_text(
        "secret = 1\n"
    )

    target = workspace / "unsafe.py"

    if kind == "symlink":
        target.symlink_to(outside)

    elif kind == "hardlink":
        os.link(
            outside,
            target,
        )

    else:
        os.mkfifo(target)

    with pytest.raises(SandboxError):
        DockerSandbox().run(
            workspace
        )


def test_source_file_size_limit(
    workspace,
):
    (workspace / "large.py").write_bytes(
        b"x" * (
            module.MAX_SOURCE_BYTES + 1
        )
    )

    with pytest.raises(
        SandboxError,
        match="oversized",
    ):
        DockerSandbox().run(
            workspace
        )


def test_workspace_file_limit(
    workspace,
    monkeypatch,
):
    monkeypatch.setattr(
        module,
        "MAX_WORKSPACE_FILES",
        1,
    )

    (workspace / "extra.py").write_text(
        "value = 2\n"
    )

    with pytest.raises(
        SandboxError,
        match="snapshot limit",
    ):
        DockerSandbox().run(
            workspace
        )


def test_workspace_entry_limit(
    workspace,
    monkeypatch,
):
    monkeypatch.setattr(
        module,
        "MAX_WORKSPACE_ENTRIES",
        1,
    )

    (workspace / "notes.txt").write_text(
        "notes"
    )

    with pytest.raises(
        SandboxError,
        match="entry limit",
    ):
        DockerSandbox().run(
            workspace
        )


def test_capture_real_subprocess_exit():
    result = module._capture(
        [
            sys.executable,
            "-c",
            "print('hello'); raise SystemExit(3)",
        ],
        timeout_seconds=5,
        max_output_bytes=1024,
    )

    assert (
        result.status
        is SandboxStatus.COMPLETED
    )

    assert result.returncode == 3
    assert result.output == b"hello\n"


def test_capture_real_timeout():
    result = module._capture(
        [
            sys.executable,
            "-c",
            "import time; time.sleep(10)",
        ],
        timeout_seconds=1,
        max_output_bytes=1024,
    )

    assert (
        result.status
        is SandboxStatus.TIMEOUT
    )

    assert result.returncode is None


def test_capture_real_output_limit():
    result = module._capture(
        [
            sys.executable,
            "-c",
            "import sys; sys.stdout.write('x' * 100000)",
        ],
        timeout_seconds=5,
        max_output_bytes=1024,
    )

    assert (
        result.status
        is SandboxStatus.OUTPUT_LIMIT
    )

    assert len(result.output) == 1024

    assert (
        result.output
        == b"x" * 1024
    )


def test_capture_exact_output_limit():
    result = module._capture(
        [
            sys.executable,
            "-c",
            "import sys; sys.stdout.write('x' * 1024)",
        ],
        timeout_seconds=5,
        max_output_bytes=1024,
    )

    assert (
        result.status
        is SandboxStatus.COMPLETED
    )

    assert result.returncode == 0
    assert len(result.output) == 1024


# real docker integration tests are explicitly enabled


real_docker = pytest.mark.skipif(
    os.environ.get(
        "DEVAGENT_DOCKER_INTEGRATION"
    ) != "1",
    reason="real docker integration is opt-in",
)


@real_docker
def test_real_docker_isolation(
    workspace,
    monkeypatch,
):
    monkeypatch.setenv(
        "DEEPSEEK_API_KEY",
        "synthetic-secret",
    )

    (workspace / "main.py").write_text(
        "import os\n"
        "from pathlib import Path\n"
        "\n"
        "assert os.getuid() != 0\n"
        "assert 'DEEPSEEK_API_KEY' not in os.environ\n"
        "assert not Path('/workspace/.env').exists()\n"
        "\n"
        "try:\n"
        "    Path('/workspace/new.py').write_text('x')\n"
        "except OSError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('workspace is writable')\n"
        "\n"
        "Path('/tmp/sandbox.txt').write_text('ok')\n"
        "print('isolation verified')\n",
        encoding="utf-8",
    )

    (workspace / ".env").write_text(
        "SECRET=synthetic\n"
    )

    result = DockerSandbox().run(
        workspace,
        SandboxCommand.PYTHON_FILE,
        script="main.py",
    )

    assert result.success, result.output

    assert (
        "isolation verified"
        in result.output
    )

    assert not (
        workspace / "new.py"
    ).exists()


@real_docker
def test_real_docker_timeout(
    workspace,
):
    (workspace / "main.py").write_text(
        "import time\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )

    result = DockerSandbox().run(
        workspace,
        SandboxCommand.PYTHON_FILE,
        script="main.py",
        limits=SandboxLimits(
            timeout_seconds=3,
        ),
    )

    assert (
        result.status
        is SandboxStatus.TIMEOUT
    )

    assert result.exit_code is None
    assert result.cleaned_up
    assert not result.success


@real_docker
def test_real_docker_output_limit(
    workspace,
):
    (workspace / "main.py").write_text(
        "print('x' * 100000)\n",
        encoding="utf-8",
    )

    result = DockerSandbox().run(
        workspace,
        SandboxCommand.PYTHON_FILE,
        script="main.py",
        limits=SandboxLimits(
            max_output_bytes=1024,
        ),
    )

    assert (
        result.status
        is SandboxStatus.OUTPUT_LIMIT
    )

    assert result.output_bytes == 1024
    assert result.cleaned_up
    assert not result.success