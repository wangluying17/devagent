from uuid import uuid4

import pytest

from devagent.memory.checkpoint import (
    InvalidCheckpoint,
    configuration_fingerprint,
    seal_checkpoint,
)
from devagent.memory.models import (
    Checkpoint,
    ExecutionConfig,
    Run,
    RunStatus,
)
from devagent.memory.recovery import InvalidRecoveryState
from devagent.memory.recovery_config import (
    text_fingerprint,
    verify_recovery_configuration,
)


SYSTEM_PROMPT = "You are a coding assistant."

SCHEMA_DIGEST = text_fingerprint(
    "synthetic tool schema"
)

SKILL_DIGEST = text_fingerprint(
    "synthetic skill instructions"
)

EMBEDDING_MODEL = (
    "intfloat/multilingual-e5-small"
)


def make_configuration_case(
    *,
    retrieval="none",
    skill=None,
    manifest_updates=None,
):
    # create a synthetic execution configuration
    config = ExecutionConfig(
        provider="fake",
        model="model",
        retrieval=retrieval,
        skill=skill,
        tool_mode="mcp",
        token_budget=12000,
        reserved_output_tokens=2048,
        tool_schema_fingerprint=SCHEMA_DIGEST,
    )

    run = Run(
        session_id=uuid4(),
        task="inspect repository",
        workspace="workspace",
        execution_config=config,
        status=RunStatus.RUNNING,
        max_steps=8,
    )

    skill_digest = (
        SKILL_DIGEST
        if skill is not None
        else None
    )

    embedding_model = (
        EMBEDDING_MODEL
        if retrieval in {"embedding", "hybrid"}
        else None
    )

    manifest = {
        "provider": config.provider,
        "model": config.model,
        "retrieval": config.retrieval,
        "max_steps": run.max_steps,
        "token_budget": config.token_budget,
        "workspace_identifier": run.workspace,
        "system_prompt_digest": text_fingerprint(
            SYSTEM_PROMPT
        ),
        "skill_identifier": config.skill,
        "skill_digest": skill_digest,
        "tool_schema_digest": SCHEMA_DIGEST,
        "embedding_model": embedding_model,
        "reserved_output_tokens": (
            config.reserved_output_tokens
        ),
    }

    if manifest_updates:
        manifest.update(manifest_updates)

    checkpoint = seal_checkpoint(
        Checkpoint(
            run_id=run.run_id,
            through_seq=1,
            checkpoint_sequence=1,
            run_version=run.version,
            run_status=run.status,
            current_round=0,
            execution_cursor="before_model",
            configuration_fingerprint=(
                configuration_fingerprint(**manifest)
            ),
            fingerprint_manifest=manifest,
            attempted_model_rounds=0,
            completed_model_rounds=0,
            committed_tool_count=0,
            max_steps=run.max_steps,
            original_task=run.task,
            original_system_prompt=SYSTEM_PROMPT,
            raw_history=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": run.task,
                },
            ],
        )
    )

    current = {
        "current_config": config,
        "current_max_steps": run.max_steps,
        "current_workspace_identifier": run.workspace,
        "current_system_prompt": SYSTEM_PROMPT,
        "current_skill_digest": skill_digest,
        "current_embedding_model": embedding_model,
    }

    return run, checkpoint, current


@pytest.mark.parametrize(
    ("retrieval", "skill"),
    [
        ("none", None),
        ("bm25", None),
        ("embedding", None),
        ("hybrid", "code-reviewer"),
    ],
)
def test_matching_recovery_configuration(
    retrieval,
    skill,
):
    run, checkpoint, current = (
        make_configuration_case(
            retrieval=retrieval,
            skill=skill,
        )
    )

    assert verify_recovery_configuration(
        run=run,
        checkpoint=checkpoint,
        **current,
    ) is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("provider", "another-provider"),
        ("model", "another-model"),
        ("retrieval", "bm25"),
        ("skill", "another-skill"),
        ("tool_mode", "local"),
        ("token_budget", 16000),
        ("reserved_output_tokens", 1024),
        (
            "tool_schema_fingerprint",
            text_fingerprint("changed tool schema"),
        ),
    ],
)
def test_changed_execution_configuration(
    field,
    value,
):
    run, checkpoint, current = (
        make_configuration_case()
    )

    current["current_config"] = (
        run.execution_config.model_copy(
            update={field: value}
        )
    )

    with pytest.raises(
        InvalidRecoveryState,
        match="execution configuration has changed",
    ):
        verify_recovery_configuration(
            run=run,
            checkpoint=checkpoint,
            **current,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("current_max_steps", 16),
        ("current_max_steps", True),
        (
            "current_workspace_identifier",
            "another-workspace",
        ),
        (
            "current_system_prompt",
            "You are a different assistant.",
        ),
        (
            "current_skill_digest",
            text_fingerprint("changed skill"),
        ),
        (
            "current_embedding_model",
            "another-embedding-model",
        ),
    ],
)
def test_changed_fingerprint_inputs(
    field,
    value,
):
    run, checkpoint, current = (
        make_configuration_case(
            retrieval="hybrid",
            skill="code-reviewer",
        )
    )

    current[field] = value

    with pytest.raises(InvalidRecoveryState):
        verify_recovery_configuration(
            run=run,
            checkpoint=checkpoint,
            **current,
        )


@pytest.mark.parametrize(
    "field",
    [
        "system_prompt_digest",
        "tool_schema_digest",
        "skill_digest",
        "embedding_model",
    ],
)
def test_missing_stored_fingerprint_evidence(
    field,
):
    run, checkpoint, current = (
        make_configuration_case(
            retrieval="hybrid",
            skill="code-reviewer",
            manifest_updates={
                field: None,
            },
        )
    )

    with pytest.raises(
        InvalidRecoveryState,
        match="missing stored",
    ):
        verify_recovery_configuration(
            run=run,
            checkpoint=checkpoint,
            **current,
        )


@pytest.mark.parametrize(
    "field",
    [
        "current_skill_digest",
        "current_embedding_model",
    ],
)
def test_missing_current_fingerprint_evidence(
    field,
):
    run, checkpoint, current = (
        make_configuration_case(
            retrieval="hybrid",
            skill="code-reviewer",
        )
    )

    current[field] = None

    with pytest.raises(
        InvalidRecoveryState,
        match="missing current",
    ):
        verify_recovery_configuration(
            run=run,
            checkpoint=checkpoint,
            **current,
        )


def test_configuration_rejects_changed_task():
    run, checkpoint, current = (
        make_configuration_case()
    )

    changed = run.model_copy(
        update={
            "task": "another task",
        }
    )

    with pytest.raises(
        InvalidRecoveryState,
        match="original task",
    ):
        verify_recovery_configuration(
            run=changed,
            checkpoint=checkpoint,
            **current,
        )


def test_configuration_rejects_stale_checkpoint():
    run, checkpoint, current = (
        make_configuration_case()
    )

    newer = run.model_copy(
        update={
            "version": run.version + 1,
        }
    )

    with pytest.raises(
        InvalidRecoveryState,
        match="run version",
    ):
        verify_recovery_configuration(
            run=newer,
            checkpoint=checkpoint,
            **current,
        )


def test_configuration_rejects_corrupt_checkpoint():
    run, checkpoint, current = (
        make_configuration_case()
    )

    corrupted = checkpoint.model_copy(
        update={
            "checksum": "invalid-checksum",
        }
    )

    with pytest.raises(InvalidCheckpoint):
        verify_recovery_configuration(
            run=run,
            checkpoint=corrupted,
            **current,
        )