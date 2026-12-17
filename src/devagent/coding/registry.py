import json

from copy import deepcopy

from devagent.coding.models import PolicyDecision
from devagent.coding.policy import CodingPolicy


class PolicyToolRegistry:
    """restrict a trusted registry using coding application policy."""

    def __init__(
        self,
        registry,
        policy: CodingPolicy,
    ):
        if not isinstance(policy, CodingPolicy):
            raise TypeError("invalid coding policy")

        self._registry = registry
        self._policy = policy

        self._schemas = []
        self._allowed_names = set()

        schemas = registry.schemas()

        if not isinstance(schemas, list):
            raise ValueError(
                "invalid registry schemas"
            )

        seen = set()

        for schema in schemas:

            if (
                not isinstance(schema, dict)
                or schema.get("type") != "function"
                or not isinstance(
                    schema.get("function"),
                    dict,
                )
            ):
                raise ValueError(
                    "invalid tool schema"
                )

            function = schema["function"]
            name = function.get("name")

            if (
                not isinstance(name, str)
                or not name.strip()
            ):
                raise ValueError(
                    "invalid tool schema name"
                )

            if name in seen:
                raise ValueError(
                    "duplicate tool schema"
                )

            seen.add(name)

            decision = self._policy.decide(name)

            # expose only tools that can actually be executed
            if decision.allowed:
                self._schemas.append(
                    deepcopy(schema)
                )

                self._allowed_names.add(name)

    def schemas(self):
        # protect the stored schema snapshot from caller mutation
        return deepcopy(self._schemas)

    @staticmethod
    def _rejected(reason):
        return json.dumps({
            "ok": False,
            "error": "tool_policy_denied",
            "reason": reason,
        })

    def execute(
        self,
        name: str,
        arguments: str,
    ) -> str:

        decision = self._policy.decide(name)

        # check again at execution time
        if (
            decision.decision
            is PolicyDecision.DENY
        ):
            return self._rejected(
                decision.reason
            )

        if decision.requires_approval:
            return self._rejected(
                "human_approval_required"
            )

        if name not in self._allowed_names:
            return self._rejected(
                "tool_not_exposed"
            )

        return self._registry.execute(
            name,
            arguments,
        )