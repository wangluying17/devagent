import hashlib

from devagent.memory.checkpoint import (
    InvalidCheckpoint,
    configuration_fingerprint,
)
from devagent.memory.models import (
    Checkpoint,
    ExecutionConfig,
    Run,
)
from devagent.memory.recovery import InvalidRecoveryState
from devagent.memory.recovery_rounds import (
    recover_model_round_budget,
)


_SUPPORTED_RETRIEVAL_MODES = {
    "none",
    "bm25",
    "embedding",
    "hybrid",
}

_SEMANTIC_RETRIEVAL_MODES = {
    "embedding",
    "hybrid",
}


def text_fingerprint(text: str) -> str:
    """calculate a deterministic digest of exact text."""

    if not isinstance(text, str):
        raise TypeError("fingerprint input must be text")

    digest = hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()

    return f"sha256:{digest}"


def verify_recovery_configuration(
    *,
    run: Run,
    checkpoint: Checkpoint,
    current_config: ExecutionConfig,
    current_max_steps: int,
    current_workspace_identifier: str,
    current_system_prompt: str,
    current_skill_digest: str | None = None,
    current_embedding_model: str | None = None,
) -> None:
    """verify configuration consistency without authorizing resume."""

    # verify checkpoint integrity and execution counters
    recover_model_round_budget(
        run=run,
        checkpoint=checkpoint,
    )

    if not isinstance(current_config, ExecutionConfig):
        raise InvalidRecoveryState(
            "invalid current execution configuration"
        )

    # compare the original and current execution settings
    if current_config != run.execution_config:
        raise InvalidRecoveryState(
            "execution configuration has changed"
        )

    if (
        type(current_max_steps) is not int
        or current_max_steps != run.max_steps
    ):
        raise InvalidRecoveryState(
            "max_steps has changed"
        )

    if current_workspace_identifier != run.workspace:
        raise InvalidRecoveryState(
            "workspace identifier has changed"
        )

    if checkpoint.original_task != run.task:
        raise InvalidRecoveryState(
            "original task does not match run"
        )

    if (
        not isinstance(current_system_prompt, str)
        or not current_system_prompt.strip()
    ):
        raise InvalidRecoveryState(
            "invalid current system prompt"
        )

    if current_config.provider == "unspecified":
        raise InvalidRecoveryState(
            "provider identity is unspecified"
        )

    if current_config.model == "unspecified":
        raise InvalidRecoveryState(
            "model identity is unspecified"
        )

    if (
        current_config.retrieval
        not in _SUPPORTED_RETRIEVAL_MODES
    ):
        raise InvalidRecoveryState(
            "unsupported retrieval mode"
        )

    manifest = checkpoint.fingerprint_manifest

    # missing digests are not proof of consistency
    if manifest.get("system_prompt_digest") is None:
        raise InvalidRecoveryState(
            "missing stored system prompt digest"
        )

    if manifest.get("tool_schema_digest") is None:
        raise InvalidRecoveryState(
            "missing stored tool schema digest"
        )

    if current_config.tool_schema_fingerprint is None:
        raise InvalidRecoveryState(
            "missing current tool schema digest"
        )

    # require skill evidence when a skill is active
    if current_config.skill is not None:

        if manifest.get("skill_digest") is None:
            raise InvalidRecoveryState(
                "missing stored skill digest"
            )

        if current_skill_digest is None:
            raise InvalidRecoveryState(
                "missing current skill digest"
            )

    elif current_skill_digest is not None:
        raise InvalidRecoveryState(
            "unexpected current skill digest"
        )

    # require embedding identity for semantic retrieval
    if (
        current_config.retrieval
        in _SEMANTIC_RETRIEVAL_MODES
    ):
        if manifest.get("embedding_model") is None:
            raise InvalidRecoveryState(
                "missing stored embedding model"
            )

        if current_embedding_model is None:
            raise InvalidRecoveryState(
                "missing current embedding model"
            )

    elif current_embedding_model is not None:
        raise InvalidRecoveryState(
            "unexpected current embedding model"
        )

    # rebuild the fingerprint from current inputs
    try:
        current_fingerprint = configuration_fingerprint(
            provider=current_config.provider,
            model=current_config.model,
            retrieval=current_config.retrieval,
            max_steps=current_max_steps,
            token_budget=current_config.token_budget,
            workspace_identifier=(
                current_workspace_identifier
            ),
            system_prompt_digest=text_fingerprint(
                current_system_prompt
            ),
            skill_identifier=current_config.skill,
            skill_digest=current_skill_digest,
            tool_schema_digest=(
                current_config.tool_schema_fingerprint
            ),
            embedding_model=current_embedding_model,
            reserved_output_tokens=(
                current_config.reserved_output_tokens
            ),
        )

    except InvalidCheckpoint:
        raise InvalidRecoveryState(
            "invalid current fingerprint inputs"
        ) from None

    if (
        current_fingerprint
        != checkpoint.configuration_fingerprint
    ):
        raise InvalidRecoveryState(
            "configuration fingerprint mismatch"
        )