"""Approval-gated patch and test execution."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import os
import stat

from devagent.coding.approval import (
    ApprovalAction,
    ApprovalError,
    ApprovalGate,
    ApprovalRequest,
    operation_digest,
)
from devagent.coding.patch import PatchEngine
from devagent.coding.sandbox import SandboxLimits
from devagent.coding.test_execution import (
    SuiteResult,
    run_pytest,
)


MAX_SOURCE_FILES = 1000
MAX_SOURCE_ENTRIES = 4096
MAX_SOURCE_FILE_BYTES = 1024 * 1024
MAX_SOURCE_TOTAL_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True)
class PatchApproval:
    request: ApprovalRequest
    diff: str
    preview_digest: str


@dataclass(frozen=True)
class TestApproval:
    request: ApprovalRequest
    source_digest: str
    timeout_seconds: int
    max_output_bytes: int
    memory_mb: int


def _file_identity(info):
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
        info.st_nlink,
        info.st_mode,
    )


def _read_source(
    directory_fd: int,
    name: str,
) -> bytes:

    flags = (
        os.O_RDONLY
        | os.O_NOFOLLOW
        | os.O_NONBLOCK
    )

    fd = os.open(
        name,
        flags,
        dir_fd=directory_fd,
    )

    with os.fdopen(fd, "rb") as file:

        before = os.fstat(file.fileno())

        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
        ):
            raise ApprovalError(
                "unsafe source file"
            )

        if before.st_size > MAX_SOURCE_FILE_BYTES:
            raise ApprovalError(
                "source file size limit exceeded"
            )

        data = file.read(
            MAX_SOURCE_FILE_BYTES + 1
        )

        after = os.fstat(file.fileno())

        if (
            len(data) > MAX_SOURCE_FILE_BYTES
            or len(data) != before.st_size
            or _file_identity(before)
            != _file_identity(after)
        ):
            raise ApprovalError(
                "source changed during fingerprinting"
            )

        return data


def source_snapshot(
    workspace: Path,
) -> dict[str, bytes]:
    """Read bounded visible Python sources."""

    records: dict[str, bytes] = {}

    total_bytes = 0
    total_entries = 0

    def on_error(error):
        raise error

    try:

        for (
            directory,
            dirs,
            files,
            directory_fd,
        ) in os.fwalk(
            workspace,
            topdown=True,
            follow_symlinks=False,
            onerror=on_error,
        ):

            total_entries += (
                len(dirs) + len(files)
            )

            if total_entries > MAX_SOURCE_ENTRIES:
                raise ApprovalError(
                    "workspace entry limit exceeded"
                )

            dirs[:] = sorted(
                name
                for name in dirs
                if not name.startswith(".")
                and name != "__pycache__"
            )

            for name in dirs:

                info = os.stat(
                    name,
                    dir_fd=directory_fd,
                    follow_symlinks=False,
                )

                if not stat.S_ISDIR(info.st_mode):
                    raise ApprovalError(
                        "unsafe source directory"
                    )

            for name in sorted(files):

                if (
                    name.startswith(".")
                    or not name.endswith(".py")
                ):
                    continue

                if len(records) >= MAX_SOURCE_FILES:
                    raise ApprovalError(
                        "source file count limit exceeded"
                    )

                data = _read_source(
                    directory_fd,
                    name,
                )

                total_bytes += len(data)

                if total_bytes > MAX_SOURCE_TOTAL_BYTES:
                    raise ApprovalError(
                        "workspace source size limit exceeded"
                    )

                relative = (
                    Path(directory) / name
                ).relative_to(
                    workspace
                ).as_posix()

                records[relative] = data

    except OSError:
        raise ApprovalError(
            "unable to snapshot workspace"
        ) from None

    return dict(sorted(records.items()))


def source_fingerprint(
    workspace: Path,
) -> str:
    """Fingerprint bounded visible Python sources."""

    snapshot = source_snapshot(workspace)

    return operation_digest(
        {
            "version": 1,
            "files": [
                (
                    path,
                    sha256(data).hexdigest(),
                )
                for path, data in snapshot.items()
            ],
        }
    )


class ApprovedCodingActions:
    """Execute coding operations only with matching approval."""

    def __init__(
        self,
        gate: ApprovalGate,
    ):
        self.gate = gate

    @staticmethod
    def _patch_digest(
        diff: str,
        preview_digest: str,
    ) -> str:

        return operation_digest(
            {
                "version": 1,
                "action": "apply_patch",
                "diff": diff,
                "preview_digest": preview_digest,
            }
        )

    @staticmethod
    def _test_digest(
        source_digest: str,
        limits: SandboxLimits,
    ) -> str:

        return operation_digest(
            {
                "version": 1,
                "action": "run_tests",
                "command": "pytest",
                "source_digest": source_digest,
                "timeout_seconds": limits.timeout_seconds,
                "max_output_bytes": limits.max_output_bytes,
                "memory_mb": limits.memory_mb,
            }
        )

    def prepare_patch(
        self,
        diff: str,
    ) -> PatchApproval:

        action = ApprovalAction.APPLY_PATCH

        self.gate.require_permission(action)
        self.gate.check_workspace()

        engine = PatchEngine(
            self.gate.workspace
        )

        preview = engine.preview(diff)

        digest = self._patch_digest(
            diff,
            preview.digest,
        )

        request = self.gate.request(
            action,
            digest,
        )

        return PatchApproval(
            request=request,
            diff=diff,
            preview_digest=preview.digest,
        )

    def apply_patch(
        self,
        plan: PatchApproval,
    ):

        self.gate.require_permission(
            ApprovalAction.APPLY_PATCH
        )

        self.gate.check_workspace()

        engine = PatchEngine(
            self.gate.workspace
        )

        preview = engine.preview(
            plan.diff
        )

        if preview.digest != plan.preview_digest:
            raise ApprovalError(
                "patch preview changed"
            )

        digest = self._patch_digest(
            plan.diff,
            preview.digest,
        )

        # consume authorization before modifying files
        self.gate.consume(
            plan.request.request_id,
            action=ApprovalAction.APPLY_PATCH,
            digest=digest,
        )

        return engine.apply(
            preview,
            confirm=preview.digest,
        )

    def prepare_tests(
        self,
        *,
        limits: SandboxLimits | None = None,
    ) -> TestApproval:

        action = ApprovalAction.RUN_TESTS

        self.gate.require_permission(action)
        self.gate.check_workspace()

        if limits is None:
            limits = SandboxLimits(
                max_output_bytes=262144,
            )

        source_digest = source_fingerprint(
            self.gate.workspace
        )

        digest = self._test_digest(
            source_digest,
            limits,
        )

        request = self.gate.request(
            action,
            digest,
        )

        return TestApproval(
            request=request,
            source_digest=source_digest,
            timeout_seconds=limits.timeout_seconds,
            max_output_bytes=limits.max_output_bytes,
            memory_mb=limits.memory_mb,
        )

    def run_tests(
        self,
        plan: TestApproval,
    ) -> SuiteResult:

        self.gate.require_permission(
            ApprovalAction.RUN_TESTS
        )

        self.gate.check_workspace()

        current_digest = source_fingerprint(
            self.gate.workspace
        )

        if current_digest != plan.source_digest:
            raise ApprovalError(
                "workspace source changed; "
                "new approval required"
            )

        limits = SandboxLimits(
            timeout_seconds=plan.timeout_seconds,
            max_output_bytes=plan.max_output_bytes,
            memory_mb=plan.memory_mb,
        )

        digest = self._test_digest(
            current_digest,
            limits,
        )

        # failed executions also consume authorization
        self.gate.consume(
            plan.request.request_id,
            action=ApprovalAction.RUN_TESTS,
            digest=digest,
        )

        return run_pytest(
            self.gate.workspace,
            limits=limits,
        )