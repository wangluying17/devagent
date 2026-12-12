"""Deterministic checkpoint snapshots; validity is not recovery authorization."""

import hashlib
import json
import re
from uuid import UUID

from devagent.memory.models import Checkpoint, RunStatus

MAX_CHECKPOINT_BYTES = 2 * 1024 * 1024
_FINGERPRINT = re.compile(r"sha256:[0-9a-f]{64}\Z")
_CURSORS = {"before_model", "model_in_flight", "model_response_committed",
            "tools_pending", "tool_in_flight", "tool_results_committed", "final_answer"}
_SECRET_KEYS = {"api_key", "apikey", "authorization", "authentication", "password",
                "secret", "access_token", "refresh_token", "environment", "env", "headers"}
_SECRET_TEXT = re.compile(r"(?i)(?:\bsk-[a-z0-9_-]{12,}|\bbearer\s+[a-z0-9._~+/-]{12,}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|[\"']?(?:api_key|authorization|password|secret|access_token)[\"']?\s*[:=])")


class InvalidCheckpoint(ValueError):
    """Invalid snapshot without disclosing its private contents."""


class CheckpointTooLarge(InvalidCheckpoint):
    pass


def _preflight_size(checkpoint: Checkpoint, limit: int) -> None:
    """Reject obviously oversized values before pydantic copies nested data."""
    remaining = limit
    seen = set()

    def consume(value, depth):
        nonlocal remaining
        if depth > 100:
            raise InvalidCheckpoint("Checkpoint nesting is too deep")
        if isinstance(value, str):
            if len(value) > remaining:
                raise CheckpointTooLarge("Checkpoint exceeds size limit")
            remaining -= len(value.encode("utf-8"))
        elif isinstance(value, (dict, list)):
            if id(value) in seen:
                raise InvalidCheckpoint("Checkpoint contains a cycle")
            seen.add(id(value))
            remaining -= len(value)
            if remaining < 0:
                raise CheckpointTooLarge("Checkpoint exceeds size limit")
            if isinstance(value, dict):
                for key, item in value.items():
                    consume(key, depth + 1)
                    consume(item, depth + 1)
            else:
                for item in value:
                    consume(item, depth + 1)
            seen.remove(id(value))
        else:
            remaining -= 1
        if remaining < 0:
            raise CheckpointTooLarge("Checkpoint exceeds size limit")

    for name in type(checkpoint).model_fields:
        consume(getattr(checkpoint, name), 0)


def preflight_checkpoint(checkpoint: Checkpoint, *, max_bytes: int = MAX_CHECKPOINT_BYTES) -> None:
    """Reject obviously oversized drafts before copying their nested contents.

    This is an inexpensive lower-bound check, not snapshot validation. The
    complete canonical JSON must still be measured during sealing and reading.
    """
    if not isinstance(checkpoint, Checkpoint):
        raise InvalidCheckpoint("Invalid checkpoint")
    if type(max_bytes) is not int or max_bytes <= 0:
        raise InvalidCheckpoint("Invalid checkpoint size limit")
    try:
        _preflight_size(checkpoint, max_bytes)
    except InvalidCheckpoint:
        raise
    except Exception:
        raise InvalidCheckpoint("Invalid checkpoint snapshot") from None


def _reject_known_credentials(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key.lower().replace("-", "_") in _SECRET_KEYS:
                raise InvalidCheckpoint("Checkpoint contains prohibited credential material")
            _reject_known_credentials(item)
    elif isinstance(value, list):
        for item in value:
            _reject_known_credentials(item)
    elif isinstance(value, str) and _SECRET_TEXT.search(value):
        raise InvalidCheckpoint("Checkpoint contains prohibited credential material")


def configuration_fingerprint(*, provider: str, model: str, retrieval: str,
                              max_steps: int, token_budget: int | None,
                              workspace_identifier: str, system_prompt_digest: str | None,
                              skill_digest: str | None, tool_schema_digest: str | None,
                              embedding_model: str | None = None,
                              skill_identifier: str | None = None,
                              reserved_output_tokens: int = 2048) -> str:
    """Fingerprint only explicit non-secret inputs; None means not verified."""
    for value in (provider, model, retrieval, workspace_identifier):
        if not isinstance(value, str) or not value.strip() or len(value) > 512:
            raise InvalidCheckpoint("Invalid fingerprint input")
    if embedding_model is not None and (not isinstance(embedding_model, str) or not embedding_model.strip() or len(embedding_model) > 512):
        raise InvalidCheckpoint("Invalid fingerprint input")
    if skill_identifier is not None and (not isinstance(skill_identifier, str) or not skill_identifier.strip() or len(skill_identifier) > 512):
        raise InvalidCheckpoint("Invalid fingerprint input")
    for value in (system_prompt_digest, skill_digest, tool_schema_digest):
        if value is not None and (not isinstance(value, str) or not _FINGERPRINT.fullmatch(value)):
            raise InvalidCheckpoint("Invalid fingerprint digest")
    if (type(max_steps) is not int or max_steps <= 0 or
        type(reserved_output_tokens) is not int or reserved_output_tokens < 0 or
        (token_budget is not None and (type(token_budget) is not int or token_budget <= reserved_output_tokens))):
        raise InvalidCheckpoint("Invalid fingerprint budget")
    values = dict(provider=provider, model=model, retrieval=retrieval, max_steps=max_steps,
                  token_budget=token_budget, workspace_identifier=workspace_identifier,
                  system_prompt_digest=system_prompt_digest, skill_digest=skill_digest,
                  tool_schema_digest=tool_schema_digest, embedding_model=embedding_model, skill_identifier=skill_identifier,
                  reserved_output_tokens=reserved_output_tokens)
    _reject_known_credentials(values)
    return "sha256:" + hashlib.sha256(json.dumps(values, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _usage(value):
    if value is None:
        return
    if (not isinstance(value, dict) or set(value) != {"prompt_tokens", "completion_tokens", "total_tokens"}
            or any(type(v) is not int or v < 0 for v in value.values())
            or value["prompt_tokens"] + value["completion_tokens"] != value["total_tokens"]):
        raise InvalidCheckpoint("Invalid usage")


def validate_snapshot(checkpoint: Checkpoint, *, max_bytes: int = MAX_CHECKPOINT_BYTES) -> None:
    """Validate self-contained message and cursor relations, not external state."""
    try:
        preflight_checkpoint(checkpoint, max_bytes=max_bytes)
        # pydantic's frozen setting does not freeze nested containers
        checkpoint._validate_json_containers()
        c = checkpoint
        _reject_known_credentials(c.model_dump(mode="json"))
        if (c.checkpoint_sequence is None or c.checkpoint_sequence != c.through_seq or
            c.run_version is None or c.run_status is None or c.attempted_model_rounds is None or
            c.completed_model_rounds is None or c.committed_tool_count is None or c.max_steps is None or
            c.original_task is None or c.original_system_prompt is None):
            raise InvalidCheckpoint("Incomplete checkpoint")
        if c.execution_cursor not in _CURSORS:
            raise InvalidCheckpoint("Unknown execution cursor")
        if c.run_status == RunStatus.PENDING and (c.execution_cursor != "before_model" or c.attempted_model_rounds != 0):
            raise InvalidCheckpoint("Invalid pending run cursor")
        if c.run_status == RunStatus.WAITING_TOOL and c.execution_cursor != "tool_in_flight":
            raise InvalidCheckpoint("Invalid waiting run cursor")
        if c.run_status == RunStatus.RUNNING and c.execution_cursor == "tool_in_flight":
            raise InvalidCheckpoint("Invalid running run cursor")
        if c.run_status == RunStatus.COMPLETED and c.execution_cursor != "final_answer":
            raise InvalidCheckpoint("Invalid completed run cursor")
        if c.run_status == RunStatus.FAILED and c.execution_cursor == "final_answer":
            raise InvalidCheckpoint("Invalid failed run cursor")
        if not _FINGERPRINT.fullmatch(c.configuration_fingerprint):
            raise InvalidCheckpoint("Invalid configuration fingerprint")
        if not isinstance(c.fingerprint_manifest, dict):
            raise InvalidCheckpoint("Missing configuration manifest")
        try:
            fingerprint = configuration_fingerprint(**c.fingerprint_manifest)
        except (TypeError, ValueError):
            raise InvalidCheckpoint("Invalid configuration manifest") from None
        if fingerprint != c.configuration_fingerprint:
            raise InvalidCheckpoint("Configuration fingerprint mismatch")
        if c.fingerprint_manifest.get("max_steps") != c.max_steps:
            raise InvalidCheckpoint("Configuration does not match checkpoint")
        system_digest = c.fingerprint_manifest.get("system_prompt_digest")
        if system_digest is not None and system_digest != "sha256:" + hashlib.sha256(c.original_system_prompt.encode("utf-8")).hexdigest():
            raise InvalidCheckpoint("System prompt digest mismatch")
        if c.workspace_fingerprint is not None and not _FINGERPRINT.fullmatch(c.workspace_fingerprint):
            raise InvalidCheckpoint("Invalid workspace fingerprint")
        if not (c.completed_model_rounds <= c.attempted_model_rounds <= c.max_steps) or c.current_round != c.attempted_model_rounds:
            raise InvalidCheckpoint("Invalid model round counts")
        history = c.raw_history
        if len(history) < 2 or history[0] != {"role": "system", "content": c.original_system_prompt} or history[1] != {"role": "user", "content": c.original_task}:
            raise InvalidCheckpoint("Raw history does not match original task")
        calls = {}
        results = {}
        responses = []
        open_calls = set()
        active_round = 0
        for msg in history[2:]:
            if not isinstance(msg, dict):
                raise InvalidCheckpoint("Invalid history message")
            role = msg.get("role")
            if role == "assistant":
                if open_calls:
                    raise InvalidCheckpoint("Unpaired tool calls")
                if set(msg) - {"role", "content", "tool_calls"} or not isinstance(msg.get("content"), (str, type(None))):
                    raise InvalidCheckpoint("Invalid assistant message")
                responses.append(msg)
                active_round += 1
                entries = msg.get("tool_calls", [])
                if not isinstance(entries, list):
                    raise InvalidCheckpoint("Invalid tool calls")
                for call in entries:
                    if (not isinstance(call, dict) or set(call) != {"id", "type", "function"} or
                        not isinstance(call["id"], str) or not call["id"].strip() or f"{active_round}:{call['id']}" in calls or
                        call["type"] != "function" or not isinstance(call["function"], dict) or
                        set(call["function"]) != {"name", "arguments"} or
                        not isinstance(call["function"]["name"], str) or not call["function"]["name"].strip() or
                        not isinstance(call["function"]["arguments"], str)):
                        raise InvalidCheckpoint("Invalid tool call")
                    call_key = f"{active_round}:{call['id']}"
                    calls[call_key] = call
                    open_calls.add(call_key)
            elif role == "tool":
                if set(msg) != {"role", "tool_call_id", "content"} or not isinstance(msg.get("content"), str):
                    raise InvalidCheckpoint("Invalid tool result")
                call_id = msg.get("tool_call_id")
                call_key = f"{active_round}:{call_id}"
                if not isinstance(call_id, str) or call_key not in open_calls:
                    raise InvalidCheckpoint("Unpaired or duplicate tool result")
                results[call_key] = msg
                open_calls.remove(call_key)
            else:
                raise InvalidCheckpoint("Invalid raw history role")
        if responses != c.committed_model_responses or list(results.values()) != c.committed_tool_results:
            raise InvalidCheckpoint("History projections mismatch")
        if c.committed_tool_count != len(results):
            raise InvalidCheckpoint("Invalid committed tool count")
        if len(responses) != c.completed_model_rounds or len(c.model_operation_ids) != len(responses):
            raise InvalidCheckpoint("Incomplete model response history")
        model_ids = []
        for value in c.model_operation_ids:
            if not isinstance(value, str) or str(UUID(value)) != value or UUID(value).int == 0:
                raise InvalidCheckpoint("Invalid model operation identifier")
            model_ids.append(value)
        if len(set(model_ids)) != len(model_ids):
            raise InvalidCheckpoint("Duplicate model operation identifier")
        if responses and (c.model_operation_id is None or str(c.model_operation_id) != model_ids[-1]):
            raise InvalidCheckpoint("Model operation identifier required")
        if set(c.tool_operation_ids) != set(calls):
            raise InvalidCheckpoint("Tool operation identifiers do not match calls")
        operation_ids = []
        for value in c.tool_operation_ids.values():
            if not isinstance(value, str) or str(UUID(value)) != value or UUID(value).int == 0:
                raise InvalidCheckpoint("Invalid tool operation identifier")
            operation_ids.append(value)
        if len(set(operation_ids + model_ids)) != len(operation_ids + model_ids):
            raise InvalidCheckpoint("Duplicate tool operation identifier")
        pending_ids = []
        for call in c.pending_tools:
            call_key = f"{active_round}:{call.get('id')}" if isinstance(call, dict) else ""
            if not isinstance(call, dict) or call_key not in calls or calls[call_key] != call:
                raise InvalidCheckpoint("Pending tool not in response")
            pending_ids.append(call_key)
        in_flight_key = f"{active_round}:{c.in_flight_tool_call_id}" if c.execution_cursor == "tool_in_flight" else None
        expected_pending = [key for key in calls if key in open_calls and key != in_flight_key]
        if pending_ids != expected_pending:
            raise InvalidCheckpoint("Invalid pending tools")
        if c.execution_cursor == "model_in_flight":
            if c.in_flight_operation_id is None or c.in_flight_tool_call_id is not None or open_calls or c.attempted_model_rounds != c.completed_model_rounds + 1:
                raise InvalidCheckpoint("Invalid in-flight model")
            if str(c.in_flight_operation_id) in model_ids + operation_ids:
                raise InvalidCheckpoint("Duplicate in-flight operation identifier")
        elif c.execution_cursor == "tool_in_flight":
            call_key = f"{active_round}:{c.in_flight_tool_call_id}"
            if (c.in_flight_operation_id is None or call_key not in open_calls or
                str(c.in_flight_operation_id) != c.tool_operation_ids.get(call_key)):
                raise InvalidCheckpoint("Invalid in-flight tool")
        elif c.in_flight_operation_id is not None or c.in_flight_tool_call_id is not None:
            raise InvalidCheckpoint("Unexpected in-flight operation")
        if c.execution_cursor != "model_in_flight" and c.attempted_model_rounds != c.completed_model_rounds:
            raise InvalidCheckpoint("Unresolved model request")
        if c.execution_cursor in {"tools_pending", "tool_in_flight"}:
            if not open_calls:
                raise InvalidCheckpoint("Pending tool required")
        elif open_calls:
            raise InvalidCheckpoint("Unexpected pending tools")
        if c.execution_cursor in {"model_response_committed", "tools_pending", "tool_in_flight", "tool_results_committed", "final_answer"} and not responses:
            raise InvalidCheckpoint("Model response required")
        if c.execution_cursor == "final_answer" and (not isinstance(responses[-1].get("content"), str) or not responses[-1]["content"].strip() or responses[-1].get("tool_calls")):
            raise InvalidCheckpoint("Invalid final answer")
        if c.execution_cursor == "final_answer":
            # the same protocol-text guard is used by the non-persistent agent
            from devagent.runtime.loop import contains_tool_protocol
            if contains_tool_protocol(responses[-1]["content"]):
                raise InvalidCheckpoint("Invalid final answer")
        _usage(c.usage)
        if len(c.round_metrics) != c.completed_model_rounds:
            raise InvalidCheckpoint("Incomplete round metrics")
        allowed_metrics = {"round_number", "usage", "estimated_raw_tokens", "estimated_input_tokens",
                           "compacted_results", "evicted_chunks", "estimated_evidence_saved",
                           "estimated_finalization_saved", "finalization_diagnostics"}
        for number, item in enumerate(c.round_metrics, 1):
            if (not isinstance(item, dict) or set(item) - allowed_metrics or
                type(item.get("round_number")) is not int or item["round_number"] != number or "usage" not in item):
                raise InvalidCheckpoint("Invalid round metrics")
            for key in allowed_metrics - {"round_number", "usage", "finalization_diagnostics"}:
                if key in item and (type(item[key]) is not int or
                    (key != "estimated_finalization_saved" and item[key] < 0)):
                    raise InvalidCheckpoint("Invalid round metrics")
            if item.get("finalization_diagnostics") is not None and not isinstance(item["finalization_diagnostics"], dict):
                raise InvalidCheckpoint("Invalid round metrics")
            _usage(item["usage"])
        if c.usage != (c.round_metrics[-1]["usage"] if c.round_metrics else None):
            raise InvalidCheckpoint("Usage projection mismatch")
        if any(hit not in c.initial_evidence for hit in c.active_evidence):
            raise InvalidCheckpoint("Active evidence does not match initial evidence")
    except InvalidCheckpoint:
        raise
    except Exception:
        raise InvalidCheckpoint("Invalid checkpoint snapshot") from None


def _canonical(checkpoint: Checkpoint, *, max_bytes: int = MAX_CHECKPOINT_BYTES) -> bytes:
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("Invalid checkpoint size limit")
    try:
        data = checkpoint.model_dump(mode="json")
        data.pop("checksum", None)
        encoded = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except Exception:
        raise InvalidCheckpoint("Invalid checkpoint serialization") from None
    if len(encoded) > max_bytes:
        raise CheckpointTooLarge("Checkpoint exceeds size limit")
    return encoded


def seal_checkpoint(checkpoint: Checkpoint, *, max_bytes: int = MAX_CHECKPOINT_BYTES) -> Checkpoint:
    validate_snapshot(checkpoint, max_bytes=max_bytes)
    digest = "sha256:" + hashlib.sha256(_canonical(checkpoint, max_bytes=max_bytes)).hexdigest()
    sealed = Checkpoint.model_validate({**checkpoint.model_dump(), "checksum": digest})
    if len(sealed.to_json().encode("utf-8")) > max_bytes:
        raise CheckpointTooLarge("Checkpoint exceeds size limit")
    return sealed


def verify_checkpoint(checkpoint: Checkpoint, *, max_bytes: int = MAX_CHECKPOINT_BYTES) -> None:
    validate_snapshot(checkpoint, max_bytes=max_bytes)
    if not isinstance(checkpoint.checksum, str) or not _FINGERPRINT.fullmatch(checkpoint.checksum):
        raise InvalidCheckpoint("Missing or invalid checkpoint checksum")
    digest = "sha256:" + hashlib.sha256(_canonical(checkpoint, max_bytes=max_bytes)).hexdigest()
    if digest != checkpoint.checksum:
        raise InvalidCheckpoint("Checkpoint checksum mismatch")
    if len(checkpoint.to_json().encode("utf-8")) > max_bytes:
        raise CheckpointTooLarge("Checkpoint exceeds size limit")
