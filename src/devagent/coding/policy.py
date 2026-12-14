from devagent.coding.models import (
    Capability,
    CodingMode,
    PolicyDecision,
    PolicyResult,
)


_TOOL_CAPABILITIES = {
    "list_files": Capability.READ_WORKSPACE,
    "read_file": Capability.READ_WORKSPACE,

    "mcp__filesystem__list_files": (
        Capability.READ_WORKSPACE
    ),
    "mcp__filesystem__read_file": (
        Capability.READ_WORKSPACE
    ),

    "apply_patch": Capability.APPLY_PATCH,
    "run_tests": Capability.EXECUTE_TESTS,
}


class CodingPolicy:
    """evaluate tool capabilities using deny-by-default rules."""

    def __init__(
        self,
        mode: CodingMode = CodingMode.ANALYZE,
    ):
        if not isinstance(mode, CodingMode):
            raise TypeError(
                "invalid coding mode"
            )

        self._mode = mode

    @property
    def mode(self) -> CodingMode:
        return self._mode

    def decide(
        self,
        tool_name: str,
    ) -> PolicyResult:

        if (
            not isinstance(tool_name, str)
            or not tool_name
        ):
            return PolicyResult(
                decision=PolicyDecision.DENY,
                capability=None,
                reason="invalid_tool_name",
            )

        capability = _TOOL_CAPABILITIES.get(
            tool_name
        )

        # unknown capabilities are never implicitly trusted
        if capability is None:
            return PolicyResult(
                decision=PolicyDecision.DENY,
                capability=None,
                reason="unknown_tool",
            )

        if capability is Capability.READ_WORKSPACE:
            return PolicyResult(
                decision=PolicyDecision.ALLOW,
                capability=capability,
                reason="read_only_operation",
            )

        if capability is Capability.APPLY_PATCH:

            if self.mode in {
                CodingMode.PATCH,
                CodingMode.REPAIR,
            }:
                return PolicyResult(
                    decision=(
                        PolicyDecision.REQUIRE_APPROVAL
                    ),
                    capability=capability,
                    reason="workspace_write_requires_approval",
                )

            return PolicyResult(
                decision=PolicyDecision.DENY,
                capability=capability,
                reason="write_not_permitted_in_mode",
            )

        if capability is Capability.EXECUTE_TESTS:

            if self.mode is CodingMode.REPAIR:
                return PolicyResult(
                    decision=(
                        PolicyDecision.REQUIRE_APPROVAL
                    ),
                    capability=capability,
                    reason="test_execution_requires_approval",
                )

            return PolicyResult(
                decision=PolicyDecision.DENY,
                capability=capability,
                reason="execution_not_permitted_in_mode",
            )

        # retain a conservative fallback for future capabilities
        return PolicyResult(
            decision=PolicyDecision.DENY,
            capability=capability,
            reason="unsupported_capability",
        )