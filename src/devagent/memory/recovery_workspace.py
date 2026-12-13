import hashlib
import json
import os
import stat
from pathlib import Path

from devagent.memory.models import Checkpoint, Run
from devagent.memory.recovery import InvalidRecoveryState
from devagent.memory.recovery_rounds import (
    recover_model_round_budget,
)


ALLOWED_EXTENSIONS = {
    ".py",
    ".md",
    ".txt",
}

EXCLUDED_DIRS = {
    "__pycache__",
    "node_modules",
    "venv",
}

EXCLUDED_FILES = {
    "credentials.txt",
    "secrets.txt",
    "passwords.txt",
    "tokens.txt",
    "api_keys.txt",
}

MAX_FILES = 500
MAX_BYTES = 32 * 1024 * 1024
MAX_ENTRIES = 10000

FINGERPRINT_POLICY = "devagent-workspace-v1"


def _workspace_root(workspace: str | Path) -> Path:
    # validate the workspace root
    if not isinstance(workspace, (str, Path)):
        raise InvalidRecoveryState(
            "invalid workspace path"
        )

    if isinstance(workspace, str) and not workspace.strip():
        raise InvalidRecoveryState(
            "invalid workspace path"
        )

    try:
        path = Path(workspace)

        if path.is_symlink():
            raise InvalidRecoveryState(
                "symbolic link workspace is not allowed"
            )

        root = path.resolve(strict=True)

        if not root.is_dir():
            raise InvalidRecoveryState(
                "workspace is not a directory"
            )

        return root

    except OSError:
        raise InvalidRecoveryState(
            "workspace is unavailable"
        ) from None


def _stat_signature(info: os.stat_result) -> tuple:
    # detect ordinary file replacement or modification
    return (
        info.st_dev,
        info.st_ino,
        info.st_mode,
        info.st_nlink,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def _hash_file(
    path: Path,
    *,
    remaining_bytes: int,
) -> tuple[str, int]:
    # inspect the file before opening it
    before = path.lstat()

    if not stat.S_ISREG(before.st_mode):
        raise InvalidRecoveryState(
            "unsupported workspace file type"
        )

    if before.st_nlink != 1:
        raise InvalidRecoveryState(
            "hard-linked workspace file is not allowed"
        )

    if before.st_size > remaining_bytes:
        raise InvalidRecoveryState(
            "workspace byte limit exceeded"
        )

    if not hasattr(os, "O_NOFOLLOW"):
        raise InvalidRecoveryState(
            "secure file opening is unavailable"
        )

    flags = (
        os.O_RDONLY
        | os.O_NOFOLLOW
        | os.O_NONBLOCK
    )

    fd = os.open(path, flags)

    digest = hashlib.sha256()
    consumed = 0

    with os.fdopen(fd, "rb") as stream:

        opened = os.fstat(stream.fileno())

        if (
            _stat_signature(before)
            != _stat_signature(opened)
        ):
            raise InvalidRecoveryState(
                "workspace file changed before reading"
            )

        while True:
            # read bounded chunks without loading the full file
            chunk = stream.read(
                min(
                    65536,
                    remaining_bytes - consumed + 1,
                )
            )

            if not chunk:
                break

            consumed += len(chunk)

            if consumed > remaining_bytes:
                raise InvalidRecoveryState(
                    "workspace byte limit exceeded"
                )

            digest.update(chunk)

        after = os.fstat(stream.fileno())

        if (
            _stat_signature(opened)
            != _stat_signature(after)
            or consumed != opened.st_size
        ):
            raise InvalidRecoveryState(
                "workspace file changed during reading"
            )

    # verify the path still refers to the same file
    if (
        _stat_signature(after)
        != _stat_signature(path.lstat())
    ):
        raise InvalidRecoveryState(
            "workspace file changed after reading"
        )

    return digest.hexdigest(), consumed


def workspace_fingerprint(
    workspace: str | Path,
    *,
    max_files: int = MAX_FILES,
    max_bytes: int = MAX_BYTES,
    max_entries: int = MAX_ENTRIES,
) -> str:
    """fingerprint a bounded workspace under a fixed policy."""

    for value in (
        max_files,
        max_bytes,
        max_entries,
    ):
        if type(value) is not int or value <= 0:
            raise InvalidRecoveryState(
                "invalid workspace scan limit"
            )

    root = _workspace_root(workspace)

    directories = [root]
    records = []

    total_bytes = 0
    entry_count = 0

    try:
        while directories:

            directory = directories.pop()

            if not stat.S_ISDIR(
                directory.lstat().st_mode
            ):
                raise InvalidRecoveryState(
                    "workspace directory changed"
                )

            with os.scandir(directory) as entries:

                for entry in entries:

                    entry_count += 1

                    if entry_count > max_entries:
                        raise InvalidRecoveryState(
                            "workspace entry limit exceeded"
                        )

                    # exclude hidden files and directories
                    if entry.name.startswith("."):
                        continue

                    if entry.name in EXCLUDED_DIRS:
                        continue

                    if (
                        entry.name.lower()
                        in EXCLUDED_FILES
                    ):
                        continue

                    # reject visible symbolic links
                    if entry.is_symlink():
                        raise InvalidRecoveryState(
                            "symbolic link in workspace"
                        )

                    path = Path(entry.path)

                    info = entry.stat(
                        follow_symlinks=False
                    )

                    if stat.S_ISDIR(info.st_mode):
                        directories.append(path)
                        continue

                    if not stat.S_ISREG(info.st_mode):
                        raise InvalidRecoveryState(
                            "unsupported workspace file type"
                        )

                    if (
                        path.suffix.lower()
                        not in ALLOWED_EXTENSIONS
                    ):
                        continue

                    if len(records) >= max_files:
                        raise InvalidRecoveryState(
                            "workspace file limit exceeded"
                        )

                    digest, size = _hash_file(
                        path,
                        remaining_bytes=(
                            max_bytes - total_bytes
                        ),
                    )

                    total_bytes += size

                    records.append({
                        "path": path.relative_to(
                            root
                        ).as_posix(),
                        "size": size,
                        "sha256": digest,
                    })

    except OSError:
        raise InvalidRecoveryState(
            "workspace scan failed"
        ) from None

    # make the fingerprint independent of traversal order
    records.sort(
        key=lambda item: item["path"]
    )

    manifest = {
        "policy": FINGERPRINT_POLICY,
        "files": records,
    }

    encoded = json.dumps(
        manifest,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    digest = hashlib.sha256(encoded).hexdigest()

    return f"sha256:{digest}"


def verify_recovery_workspace(
    *,
    run: Run,
    checkpoint: Checkpoint,
    workspace: str | Path,
) -> None:
    """verify workspace identity and scoped content."""

    # validate checkpoint integrity and run identity
    recover_model_round_budget(
        run=run,
        checkpoint=checkpoint,
    )

    if checkpoint.workspace_fingerprint is None:
        raise InvalidRecoveryState(
            "missing stored workspace fingerprint"
        )

    root = _workspace_root(workspace)

    original_workspace = Path(run.workspace)

    # require a canonical absolute workspace identity
    if (
        not original_workspace.is_absolute()
        or original_workspace != root
    ):
        raise InvalidRecoveryState(
            "workspace identity mismatch"
        )

    current = workspace_fingerprint(root)

    if current != checkpoint.workspace_fingerprint:
        raise InvalidRecoveryState(
            "workspace fingerprint mismatch"
        )