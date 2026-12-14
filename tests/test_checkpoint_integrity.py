import math
from uuid import uuid4

import pytest

from devagent.memory.checkpoint import (CheckpointTooLarge, InvalidCheckpoint,
    configuration_fingerprint, seal_checkpoint, verify_checkpoint)
from devagent.memory.models import Checkpoint, RunStatus


def snapshot():
    manifest = dict(provider="fake", model="model", retrieval="none", max_steps=8,
                    token_budget=None, workspace_identifier="workspace", system_prompt_digest=None,
                    skill_digest=None, tool_schema_digest=None, embedding_model=None,
                    reserved_output_tokens=2048)
    return Checkpoint(run_id=uuid4(), through_seq=1, checkpoint_sequence=1, run_version=0, run_status=RunStatus.RUNNING,
        current_round=0, execution_cursor="before_model", configuration_fingerprint=configuration_fingerprint(**manifest),
        fingerprint_manifest=manifest,
        original_task="task", original_system_prompt="system", max_steps=8,
        attempted_model_rounds=0, completed_model_rounds=0, committed_tool_count=0,
        raw_history=[{"role":"system", "content":"system"}, {"role":"user", "content":"task"}])


def test_checksum_roundtrip_and_tampering():
    sealed = seal_checkpoint(snapshot())
    verify_checkpoint(Checkpoint.from_json(sealed.to_json()))
    for field, value in (("run_id", uuid4()), ("run_version", 3), ("checkpoint_id", uuid4())):
        with pytest.raises(InvalidCheckpoint):
            verify_checkpoint(sealed.model_copy(update={field: value}))
    sealed.raw_history[1]["content"] = "changed"
    with pytest.raises(InvalidCheckpoint):
        verify_checkpoint(sealed)


def test_canonical_json_and_bounds():
    first = snapshot()
    first.initial_evidence.append({"a": 1, "b": 2})
    second = first.model_copy(deep=True)
    second.initial_evidence[0] = {"b": 2, "a": 1}
    assert seal_checkpoint(first).checksum == seal_checkpoint(second).checksum
    with pytest.raises(CheckpointTooLarge):
        seal_checkpoint(first, max_bytes=10)
    first.initial_evidence.append({"bad": math.nan})
    with pytest.raises(InvalidCheckpoint):
        seal_checkpoint(first)


def test_fingerprint_whitelist():
    args = dict(provider="fake", model="model", retrieval="none", max_steps=8,
                token_budget=None, workspace_identifier="workspace", system_prompt_digest=None,
                skill_digest=None, tool_schema_digest=None)
    assert configuration_fingerprint(**args) == configuration_fingerprint(**args)
    with pytest.raises(TypeError):
        configuration_fingerprint(**args, headers={})
    with pytest.raises(InvalidCheckpoint):
        configuration_fingerprint(**(args | {"system_prompt_digest": "unverified"}))
    with pytest.raises(InvalidCheckpoint):
        configuration_fingerprint(**(args | {"model": "sk-" + "x" * 20}))


def test_snapshot_repr_hides_private_content_and_credentials_are_rejected():
    cp = snapshot().model_copy(update={"original_task": "PRIVATE_MARKER"})
    assert "PRIVATE_MARKER" not in str(cp)
    assert "PRIVATE_MARKER" not in repr(cp)
    cp = snapshot()
    cp.initial_evidence.append({"authorization": "synthetic"})
    with pytest.raises(InvalidCheckpoint) as error:
        seal_checkpoint(cp)
    assert "synthetic" not in str(error.value)


def test_full_serialized_size_limit():
    cp = snapshot()
    sealed = seal_checkpoint(cp)
    length = len(sealed.to_json().encode("utf-8"))
    assert seal_checkpoint(cp, max_bytes=length).checksum == sealed.checksum
    with pytest.raises(CheckpointTooLarge):
        seal_checkpoint(cp, max_bytes=length - 1)


def test_oversized_nested_content_rejected_before_copy():
    cp = snapshot()
    cp.initial_evidence.append({"content": "a" * 3000})
    with pytest.raises(CheckpointTooLarge):
        seal_checkpoint(cp, max_bytes=2000)
    cp.initial_evidence[:] = [{"content": "a" * 600}, {"content": "b" * 600}]
    with pytest.raises(CheckpointTooLarge):
        seal_checkpoint(cp, max_bytes=1000)
