"""Service workspace configuration and path validation."""

import os
import math
from dataclasses import dataclass
from pathlib import Path

from devagent.coding.proposer import validate_editable_path


class WorkspaceError(ValueError):
    """Invalid service workspace or editable file."""


@dataclass(frozen=True)
class ServiceConfig:

    workspace_root: Path
    max_tasks: int = 128
    max_concurrency: int = 2
    queue_capacity: int = 32
    event_history_capacity: int = 128
    max_event_connections: int = 16
    heartbeat_interval: float = 10.0
    approval_timeout: int = 120
    approval_history_capacity: int = 16

    def __post_init__(self):

        try:
            root = Path(self.workspace_root).resolve(
                strict=True
            )

        except (OSError, RuntimeError, ValueError):
            raise WorkspaceError(
                "invalid configured workspace root"
            ) from None

        if not root.is_dir():
            raise WorkspaceError(
                "workspace root must be a directory"
            )

        if (
            type(self.max_tasks) is not int
            or not 1 <= self.max_tasks <= 1000
        ):
            raise ValueError("invalid task capacity")

        if type(self.max_concurrency) is not int or not 1 <= self.max_concurrency <= 32:
            raise ValueError("invalid concurrency limit")

        if type(self.queue_capacity) is not int or not 1 <= self.queue_capacity <= 1000:
            raise ValueError("invalid queue capacity")

        if type(self.event_history_capacity) is not int or not 1 <= self.event_history_capacity <= 1000:
            raise ValueError("invalid event history capacity")
        if type(self.max_event_connections) is not int or not 1 <= self.max_event_connections <= 1000:
            raise ValueError("invalid event connection limit")
        if (type(self.heartbeat_interval) not in (int, float)
                or not math.isfinite(self.heartbeat_interval)
                or not 0 < self.heartbeat_interval <= 300):
            raise ValueError("invalid heartbeat interval")
        if type(self.approval_timeout) is not int or not 1 <= self.approval_timeout <= 600:
            raise ValueError("invalid approval timeout")
        if type(self.approval_history_capacity) is not int or not 1 <= self.approval_history_capacity <= 1000:
            raise ValueError("invalid approval capacity")

        object.__setattr__(
            self,
            "workspace_root",
            root,
        )

    @classmethod
    def from_env(cls, *, max_tasks=128, max_concurrency=2, queue_capacity=32,
                 event_history_capacity=128, max_event_connections=16, heartbeat_interval=10.0,
                 approval_timeout=120, approval_history_capacity=16):

        root = os.environ.get(
            "DEVAGENT_WORKSPACE_ROOT"
        )

        if not root:
            raise WorkspaceError(
                "DEVAGENT_WORKSPACE_ROOT is required"
            )

        return cls(workspace_root=Path(root), max_tasks=max_tasks,
                   max_concurrency=max_concurrency, queue_capacity=queue_capacity,
                   event_history_capacity=event_history_capacity,
                   max_event_connections=max_event_connections, heartbeat_interval=heartbeat_interval,
                   approval_timeout=approval_timeout,
                   approval_history_capacity=approval_history_capacity)

    def resolve_workspace(
        self,
        relative_path: str,
    ) -> Path:

        path = Path(relative_path)

        if (
            path.is_absolute()
            or ".." in path.parts
            or "\\" in relative_path
            or "\x00" in relative_path
        ):
            raise WorkspaceError(
                "invalid workspace path"
            )

        try:
            target = (
                self.workspace_root / path
            ).resolve(strict=True)

        except (OSError, RuntimeError, ValueError):
            raise WorkspaceError(
                "invalid workspace path"
            ) from None

        if (
            not target.is_relative_to(
                self.workspace_root
            )
            or not target.is_dir()
        ):
            raise WorkspaceError(
                "workspace outside configured root"
            )

        return target

    def resolve_editable_files(
        self,
        workspace: Path,
        paths: list[str],
    ) -> tuple[str, ...]:

        normalized = []

        for path in paths:

            try:
                relative = validate_editable_path(path)

                target = (
                    workspace / relative
                ).resolve(strict=True)

            except (OSError, RuntimeError, ValueError):
                raise WorkspaceError(
                    "invalid editable file"
                ) from None

            if (
                not target.is_relative_to(workspace)
                or not target.is_file()
            ):
                raise WorkspaceError(
                    "invalid editable file"
                )

            normalized.append(relative)

        if len(set(normalized)) != len(normalized):
            raise WorkspaceError(
                "duplicate editable files"
            )

        return tuple(normalized)
