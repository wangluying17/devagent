from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class CodingMode(str, Enum):
    ANALYZE = "analyze"
    PATCH = "patch"
    REPAIR = "repair"


class Capability(str, Enum):
    READ_WORKSPACE = "read_workspace"
    APPLY_PATCH = "apply_patch"
    EXECUTE_TESTS = "execute_tests"


class PolicyDecision(str, Enum):
    ALLOW = "allow"
    REQUIRE_APPROVAL = "require_approval"
    DENY = "deny"


@dataclass(frozen=True)
class CodingTask:
    objective: str
    workspace: str | Path
    mode: CodingMode = CodingMode.ANALYZE
    max_steps: int = 8

    def __post_init__(self):
        if (
            not isinstance(self.objective, str)
            or not self.objective.strip()
        ):
            raise ValueError(
                "coding objective cannot be empty"
            )

        if not isinstance(self.mode, CodingMode):
            raise TypeError("invalid coding mode")

        if (
            type(self.max_steps) is not int
            or not 1 <= self.max_steps <= 32
        ):
            raise ValueError(
                "max_steps must be between 1 and 32"
            )

        if not isinstance(
            self.workspace,
            (str, Path),
        ):
            raise TypeError(
                "invalid workspace path"
            )

        if not str(self.workspace).strip():
            raise ValueError(
                "workspace path cannot be empty"
            )

        root = Path(self.workspace)

        # reject a symbolic link as the workspace root
        if root.is_symlink():
            raise ValueError(
                "workspace cannot be a symbolic link"
            )

        try:
            root = root.resolve(strict=True)

        except (OSError, RuntimeError):
            raise ValueError(
                "workspace does not exist"
            ) from None

        if not root.is_dir():
            raise ValueError(
                "workspace must be a directory"
            )

        object.__setattr__(
            self,
            "workspace",
            root,
        )

        object.__setattr__(
            self,
            "objective",
            self.objective.strip(),
        )


@dataclass(frozen=True)
class PolicyResult:
    decision: PolicyDecision
    capability: Capability | None
    reason: str

    @property
    def allowed(self) -> bool:
        return self.decision is PolicyDecision.ALLOW

    @property
    def requires_approval(self) -> bool:
        return (
            self.decision
            is PolicyDecision.REQUIRE_APPROVAL
        )