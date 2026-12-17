import json
import os
import re
import selectors
import shutil
import stat
import subprocess
import tempfile
import time

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from uuid import uuid4


IMAGE = "python:3.11-slim"
PYTEST_IMAGE = "devagent-pytest:0.1.0"

MAX_SOURCE_BYTES = 128 * 1024
MAX_WORKSPACE_BYTES = 4 * 1024 * 1024
MAX_WORKSPACE_FILES = 200
MAX_WORKSPACE_ENTRIES = 2000

CONTROL_TIMEOUT = 20
CONTROL_OUTPUT = 16 * 1024

EXCLUDED_DIRECTORIES = {
    "venv",
    "__pycache__",
    "node_modules",
    "build",
    "dist",
}


class SandboxError(RuntimeError):
    pass


class SandboxCleanupError(SandboxError):
    def __init__(self, container_name):
        self.container_name = container_name

        super().__init__(
            "unable to confirm container cleanup: "
            + container_name
        )


class SandboxCommand(str, Enum):
    VERSION = "version"
    PYTHON_FILE = "python_file"
    UNITTEST = "unittest"
    PYTEST = "pytest"


class SandboxStatus(str, Enum):
    COMPLETED = "completed"
    TIMEOUT = "timeout"
    OUTPUT_LIMIT = "output_limit"


@dataclass(frozen=True)
class SandboxLimits:
    timeout_seconds: int = 30
    max_output_bytes: int = 65536
    memory_mb: int = 256

    def __post_init__(self):
        values = (
            (self.timeout_seconds, 1, 120),
            (self.max_output_bytes, 1, 262144),
            (self.memory_mb, 128, 1024),
        )

        for value, minimum, maximum in values:
            if (
                type(value) is not int
                or not minimum <= value <= maximum
            ):
                raise ValueError(
                    "invalid sandbox resource limit"
                )


@dataclass(frozen=True)
class SandboxResult:
    status: SandboxStatus
    exit_code: int | None
    duration_seconds: float
    image_id: str
    container_name: str

    output: str = field(repr=False)

    output_bytes: int = 0
    oom_killed: bool | None = None
    cleaned_up: bool = True

    @property
    def success(self):
        return (
            self.status is SandboxStatus.COMPLETED
            and self.exit_code == 0
            and self.oom_killed is not True
            and self.cleaned_up
        )


@dataclass(frozen=True)
class ProcessCapture:
    status: SandboxStatus
    returncode: int | None
    output: bytes = field(repr=False)


def _capture(
    argv,
    *,
    timeout_seconds,
    max_output_bytes,
    env=None,
):
    """capture subprocess output with strict time and size limits."""

    deadline = (
        time.monotonic()
        + timeout_seconds
    )

    output = bytearray()

    process = subprocess.Popen(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        shell=False,
        env=env,
    )

    status = SandboxStatus.COMPLETED

    try:
        with selectors.DefaultSelector() as selector:

            selector.register(
                process.stdout,
                selectors.EVENT_READ,
            )

            while True:
                remaining = (
                    deadline - time.monotonic()
                )

                if remaining <= 0:
                    status = SandboxStatus.TIMEOUT
                    break

                events = selector.select(
                    remaining
                )

                if not events:
                    status = SandboxStatus.TIMEOUT
                    break

                # read at most one byte beyond the allowed limit
                size = min(
                    8192,
                    max_output_bytes
                    - len(output)
                    + 1,
                )

                chunk = os.read(
                    process.stdout.fileno(),
                    size,
                )

                if not chunk:
                    try:
                        process.wait(
                            timeout=max(
                                0,
                                deadline
                                - time.monotonic(),
                            )
                        )

                    except subprocess.TimeoutExpired:
                        status = (
                            SandboxStatus.TIMEOUT
                        )

                    break

                available = (
                    max_output_bytes
                    - len(output)
                )

                output.extend(
                    chunk[:available]
                )

                if len(chunk) > available:
                    status = (
                        SandboxStatus.OUTPUT_LIMIT
                    )
                    break

        return ProcessCapture(
            status=status,
            returncode=(
                process.returncode
                if status
                is SandboxStatus.COMPLETED
                else None
            ),
            output=bytes(output),
        )

    finally:
        # stopping the docker client does not stop its container
        if process.poll() is None:
            process.kill()

        process.wait()
        process.stdout.close()


def _checked(result, message):
    if (
        result.status
        is not SandboxStatus.COMPLETED
        or result.returncode != 0
    ):
        raise SandboxError(message)

    try:
        return result.output.decode(
            "utf-8"
        ).strip()

    except UnicodeError:
        raise SandboxError(
            "invalid docker control response"
        ) from None


def _file_metadata(info):
    return (
        info.st_dev,
        info.st_ino,
        info.st_mode,
        info.st_nlink,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def _read_source(path):
    initial = path.lstat()

    if (
        not stat.S_ISREG(initial.st_mode)
        or initial.st_nlink != 1
        or initial.st_size > MAX_SOURCE_BYTES
    ):
        raise SandboxError(
            "unsafe or oversized source file"
        )

    fd = os.open(
        path,
        os.O_RDONLY
        | os.O_NOFOLLOW
        | os.O_NONBLOCK,
    )

    with os.fdopen(fd, "rb") as stream:

        opened = os.fstat(
            stream.fileno()
        )

        if (
            _file_metadata(initial)
            != _file_metadata(opened)
        ):
            raise SandboxError(
                "source changed during open"
            )

        data = stream.read(
            MAX_SOURCE_BYTES + 1
        )

        final = os.fstat(
            stream.fileno()
        )

        if (
            len(data) > MAX_SOURCE_BYTES
            or len(data) != final.st_size
            or _file_metadata(opened)
            != _file_metadata(final)
            or _file_metadata(final)
            != _file_metadata(path.lstat())
        ):
            raise SandboxError(
                "source changed during snapshot"
            )

    return data


def _snapshot(workspace, destination):
    """copy a bounded set of python files without following links."""

    root = Path(workspace)

    if root.is_symlink():
        raise SandboxError(
            "workspace cannot be a symbolic link"
        )

    root = root.resolve(
        strict=True
    )

    if not root.is_dir():
        raise SandboxError(
            "workspace must be a directory"
        )

    if destination.resolve().is_relative_to(root):
        raise SandboxError(
            "snapshot must be outside source workspace"
        )

    destination.mkdir()
    destination.chmod(0o755)

    files = []
    total_bytes = 0
    entries = 0

    def visit(source, target, depth):

        nonlocal total_bytes
        nonlocal entries

        if depth > 16:
            raise SandboxError(
                "workspace nesting limit exceeded"
            )

        with os.scandir(source) as iterator:

            for entry in iterator:

                entries += 1

                if entries > MAX_WORKSPACE_ENTRIES:
                    raise SandboxError(
                        "workspace entry limit exceeded"
                    )

                if (
                    entry.name.startswith(".")
                    or entry.name
                    in EXCLUDED_DIRECTORIES
                ):
                    continue

                path = Path(entry.path)

                if entry.is_symlink():
                    raise SandboxError(
                        "workspace contains a symbolic link"
                    )

                if entry.is_dir(
                    follow_symlinks=False
                ):
                    child = target / entry.name

                    child.mkdir()
                    child.chmod(0o755)

                    visit(
                        path,
                        child,
                        depth + 1,
                    )

                    continue

                if not entry.is_file(
                    follow_symlinks=False
                ):
                    raise SandboxError(
                        "unsupported workspace entry"
                    )

                if path.suffix != ".py":
                    continue

                data = _read_source(path)

                total_bytes += len(data)

                if (
                    total_bytes > MAX_WORKSPACE_BYTES
                    or len(files)
                    >= MAX_WORKSPACE_FILES
                ):
                    raise SandboxError(
                        "workspace snapshot limit exceeded"
                    )

                copied = target / entry.name

                copied.write_bytes(data)
                copied.chmod(0o444)

                files.append(
                    copied.relative_to(
                        destination
                    ).as_posix()
                )

    visit(
        root,
        destination,
        0,
    )

    return tuple(sorted(files))


def _python_arguments(
    command,
    script,
):
    if not isinstance(
        command,
        SandboxCommand,
    ):
        raise TypeError(
            "invalid sandbox command"
        )

    base = [
        "-u",
        "-B",
        "-E",
        "-s",
    ]

    if command is SandboxCommand.PYTHON_FILE:

        if (
            not isinstance(script, str)
            or len(script) > 512
            or not script.endswith(".py")
            or any(
                not re.fullmatch(
                    r"[A-Za-z0-9_][A-Za-z0-9_.-]*",
                    part,
                )
                for part in script.split("/")
            )
        ):
            raise SandboxError(
                "invalid python script path"
            )

        return [
            *base,
            "/workspace/" + script,
        ]

    if script is not None:
        raise SandboxError(
            "script is only supported in python_file mode"
        )

    if command is SandboxCommand.VERSION:
        return [
            *base,
            "--version",
        ]

    if command is SandboxCommand.UNITTEST:
        return [
            *base,
            "-m",
            "unittest",
            "discover",
            "-s",
            ".",
            "-p",
            "test_*.py",
            "-v",
        ]
    if command is SandboxCommand.PYTEST:
        return [
            "-I",
            "-u",
            "-B",
            "/opt/devagent/runner.py",
        ]
    raise SandboxError(
        "unsupported sandbox command"
    )


def _local_docker_host(binary):
    """resolve the active docker endpoint and reject remote hosts."""

    context = os.environ.get(
        "DOCKER_CONTEXT"
    )

    host = os.environ.get(
        "DOCKER_HOST"
    )

    if context or not host:

        if not context:
            context = _checked(
                _capture(
                    [
                        binary,
                        "context",
                        "show",
                    ],
                    timeout_seconds=CONTROL_TIMEOUT,
                    max_output_bytes=CONTROL_OUTPUT,
                ),
                "unable to resolve docker context",
            )

        host = _checked(
            _capture(
                [
                    binary,
                    "context",
                    "inspect",
                    "--format",
                    "{{.Endpoints.docker.Host}}",
                    context,
                ],
                timeout_seconds=CONTROL_TIMEOUT,
                max_output_bytes=CONTROL_OUTPUT,
            ),
            "unable to inspect docker context",
        )

    if (
        not host
        or not host.startswith("unix:///")
        or "\n" in host
        or "\r" in host
        or "\0" in host
    ):
        raise SandboxError(
            "only a local unix docker endpoint is supported"
        )

    return host


class DockerClient:
    """use a trusted local docker daemon and isolated cli configuration."""

    def __init__(self, directory):
        binary = shutil.which("docker")

        if binary is None:
            raise SandboxError(
                "docker executable not found"
            )

        self.binary = str(
            Path(binary).resolve()
        )

        host = _local_docker_host(
            self.binary
        )

        config = directory / "docker-config"

        config.mkdir(mode=0o700)

        (config / "config.json").write_text(
            "{}\n",
            encoding="utf-8",
        )

        self.prefix = [
            self.binary,
            "--config",
            str(config),
            "--host",
            host,
        ]

        # do not inherit application api keys or docker proxy settings
        self.env = {
            "PATH": os.environ.get(
                "PATH",
                os.defpath,
            ),
            "HOME": str(Path.home()),
        }

        system = self.checked(
            [
                "info",
                "--format",
                "{{.OSType}}",
            ],
            "docker daemon unavailable",
        )

        if system != "linux":
            raise SandboxError(
                "linux containers are required"
            )

    def capture(
        self,
        arguments,
        *,
        timeout_seconds=CONTROL_TIMEOUT,
        max_output_bytes=CONTROL_OUTPUT,
    ):
        return _capture(
            [
                *self.prefix,
                *arguments,
            ],
            timeout_seconds=timeout_seconds,
            max_output_bytes=max_output_bytes,
            env=self.env,
        )

    def checked(
        self,
        arguments,
        message,
    ):
        return _checked(
            self.capture(arguments),
            message,
        )

    def image_id(self, image=IMAGE):
        if image not in (
            IMAGE,
            PYTEST_IMAGE,
        ):
            raise SandboxError(
                "unsupported sandbox image"
            )

        value = self.checked(
            [
                "image",
                "inspect",
                "--format",
                "{{.Id}}\n{{json .Config}}",
                image,
            ],
            f"local sandbox image unavailable: {image}",
        )

        try:
            identity, config = value.split(
                "\n",
                1,
            )

            config = json.loads(config)

            if not isinstance(config, dict):
                raise ValueError(
                    "invalid image config"
                )

            volumes = config.get("Volumes")

        except (ValueError, TypeError):
            raise SandboxError(
                "invalid image metadata"
            ) from None

        if not re.fullmatch(
            r"sha256:[0-9a-f]{64}",
            identity,
        ):
            raise SandboxError(
                "invalid sandbox image identity"
            )

        if volumes not in (None, {}):
            raise SandboxError(
                "sandbox image declares writable volumes"
            )

        return identity

    def cleanup(self, name):
        result = self.capture([
            "container",
            "rm",
            "--force",
            "--volumes",
            name,
        ])

        if (
            result.status
            is SandboxStatus.COMPLETED
            and result.returncode == 0
        ):
            return

        # removal failure may mean the container never existed
        remaining = self.capture([
            "container",
            "ls",
            "--all",
            "--filter",
            f"name=^/{name}$",
            "--format",
            "{{.Names}}",
        ])

        if (
            remaining.status
            is not SandboxStatus.COMPLETED
            or remaining.returncode != 0
            or remaining.output.strip()
        ):
            raise SandboxCleanupError(name)


def _create_arguments(
    name,
    image,
    snapshot,
    arguments,
    limits,
):
    mount_path = str(
        snapshot.resolve()
    )

    if any(
        character in mount_path
        for character in (",", "\n", "\r")
    ):
        raise SandboxError(
            "unsupported bind mount path"
        )

    return [
        "container",
        "create",

        "--name", name,
        "--label", "devagent.sandbox=true",

        "--pull", "never",
        "--restart", "no",
        "--network", "none",
        "--ipc", "none",

        "--user", "65534:65534",

        "--cap-drop", "ALL",
        "--security-opt",
        "no-new-privileges=true",

        "--read-only",
        "--no-healthcheck",

        "--cpus", "1.0",
        "--memory", f"{limits.memory_mb}m",
        "--memory-swap", f"{limits.memory_mb}m",
        "--pids-limit", "64",

        "--ulimit", "nofile=128:128",
        "--ulimit", "core=0:0",

        "--log-driver", "none",

        "--tmpfs",
        "/tmp:rw,noexec,nosuid,nodev,size=64m,mode=1777",

        "--env", "HOME=/tmp",
        "--env", "TMPDIR=/tmp",

        "--mount",
        (
            "type=bind,"
            f"source={mount_path},"
            "target=/workspace,"
            "readonly"
        ),

        "--workdir", "/workspace",
        "--entrypoint", "/usr/local/bin/python",

        image,
        *arguments,
    ]


class DockerSandbox:
    """execute predefined python commands in a disposable container."""

    def run(
        self,
        workspace,
        command=SandboxCommand.UNITTEST,
        *,
        script=None,
        limits=SandboxLimits(),
    ):
        if not isinstance(
            limits,
            SandboxLimits,
        ):
            raise TypeError(
                "invalid sandbox limits"
            )

        arguments = _python_arguments(
            command,
            script,
        )

        with tempfile.TemporaryDirectory(
            prefix="devagent-sandbox-"
        ) as directory:

            directory = Path(directory)

            snapshot = directory / "workspace"

            try:
                files = _snapshot(
                    workspace,
                    snapshot,
                )

            except OSError:
                raise SandboxError(
                    "unable to create workspace snapshot"
                ) from None

            if (
                script is not None
                and script not in files
            ):
                raise SandboxError(
                    "python script not found in snapshot"
                )

            client = DockerClient(directory)

            image = client.image_id(
                PYTEST_IMAGE
                if command is SandboxCommand.PYTEST
                else IMAGE
            )

            name = (
                "devagent-sandbox-"
                + uuid4().hex
            )

            create = _create_arguments(
                name,
                image,
                snapshot,
                arguments,
                limits,
            )

            started = time.monotonic()

            try:
                created = client.capture(
                    create
                )

                if (
                    created.status
                    is not SandboxStatus.COMPLETED
                ):
                    raise SandboxError(
                        "container creation outcome uncertain: "
                        + name
                    )

                _checked(
                    created,
                    "unable to create sandbox container",
                )

                captured = client.capture(
                    [
                        "container",
                        "start",
                        "--attach",
                        name,
                    ],
                    timeout_seconds=(
                        limits.timeout_seconds
                    ),
                    max_output_bytes=(
                        limits.max_output_bytes
                    ),
                )

                duration = (
                    time.monotonic()
                    - started
                )

                exit_code = None
                oom_killed = None

                if (
                    captured.status
                    is SandboxStatus.COMPLETED
                ):
                    state_json = client.checked(
                        [
                            "container",
                            "inspect",
                            "--format",
                            "{{json .State}}",
                            name,
                        ],
                        "unable to inspect sandbox exit state",
                    )

                    try:
                        state = json.loads(
                            state_json
                        )

                        if (
                            state["Status"] != "exited"
                            or state["Running"] is not False
                            or type(state["ExitCode"]) is not int
                            or type(state["OOMKilled"]) is not bool
                            or state.get("Error")
                        ):
                            raise ValueError(
                                "invalid exit state"
                            )

                        exit_code = state["ExitCode"]
                        oom_killed = state["OOMKilled"]

                    except (
                        ValueError,
                        TypeError,
                        KeyError,
                        AttributeError,
                    ):
                        raise SandboxError(
                            "container did not exit normally"
                        ) from None

                result = SandboxResult(
                    status=captured.status,
                    exit_code=exit_code,
                    duration_seconds=duration,
                    image_id=image,
                    container_name=name,
                    output=captured.output.decode(
                        "utf-8",
                        errors="replace",
                    ),
                    output_bytes=len(
                        captured.output
                    ),
                    oom_killed=oom_killed,
                )

            finally:
                # always remove the container, including after timeout
                client.cleanup(name)

            return result