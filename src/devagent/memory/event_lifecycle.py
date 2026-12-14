"""Validation of the deliberately small public event payload contract."""

import re
from uuid import UUID

from devagent.memory.models import EventType, ExecutionEvent
from devagent.memory.store import InvalidEvent
from devagent.runtime.diagnostics import _safe_path

_MODEL = {EventType.MODEL_STARTED, EventType.MODEL_FINISHED, EventType.MODEL_FAILED}
_TOOL = {EventType.TOOL_STARTED, EventType.TOOL_FINISHED, EventType.TOOL_FAILED}
_NAME = re.compile(r"[A-Za-z0-9_.:/-]{1,128}\Z")


def validate_event(event: ExecutionEvent) -> None:
    if not isinstance(event, ExecutionEvent):
        raise InvalidEvent("Invalid event")
    kind = event.event_type
    payload = event.payload
    allowed_by_type = {
        EventType.MODEL_STARTED: {"provider", "model", "estimated_input_tokens"},
        EventType.MODEL_FINISHED: {"provider", "model", "estimated_input_tokens", "usage"},
        EventType.MODEL_FAILED: {"provider", "model", "estimated_input_tokens", "usage", "error_type"},
        EventType.TOOL_STARTED: {"tool_name", "path"},
        EventType.TOOL_FINISHED: {"tool_name", "path", "outcome", "result_bytes"},
        EventType.TOOL_FAILED: {"tool_name", "path", "outcome", "result_bytes", "error_type"},
        EventType.CHECKPOINT_CREATED: {"checkpoint_id"},
    }
    allowed = allowed_by_type.get(kind, set())
    if not isinstance(payload, dict) or set(payload) - allowed:
        raise InvalidEvent("Invalid event payload")
    if kind == EventType.CHECKPOINT_CREATED:
        try:
            value = payload["checkpoint_id"]
            if type(value) is not str or str(UUID(value)) != value or UUID(value).int == 0:
                raise ValueError
        except (KeyError, ValueError, TypeError, AttributeError):
            raise InvalidEvent("Invalid checkpoint reference") from None
    if kind in _MODEL | _TOOL:
        if event.round_number is None:
            raise InvalidEvent("Event round is required")
        if kind in _MODEL and event.tool_call_id is not None:
            raise InvalidEvent("Unexpected tool call id")
        if kind in _TOOL and event.tool_call_id is None:
            raise InvalidEvent("Tool call id is required")
        if event.tool_call_id is not None and (not _NAME.fullmatch(event.tool_call_id)
                                                or event.tool_call_id.lower().startswith("sk-")):
            raise InvalidEvent("Invalid tool call id")
    elif event.round_number is not None or event.tool_call_id is not None:
        raise InvalidEvent("Unexpected event correlation")
    for field in ("provider", "model", "tool_name", "error_type"):
        if field in payload:
            value = payload[field]
            if not isinstance(value, str) or not _NAME.fullmatch(value) or value.lower().startswith("sk-"):
                raise InvalidEvent("Invalid event metadata")
    if "outcome" in payload:
        outcomes = ("success", "unknown") if kind == EventType.TOOL_FINISHED else ("error",)
        if payload["outcome"] not in outcomes:
            raise InvalidEvent("Invalid event outcome")
    for field in ("estimated_input_tokens", "result_bytes"):
        if field in payload and (type(payload[field]) is not int or payload[field] < 0):
            raise InvalidEvent("Invalid event count")
    if "usage" in payload and payload["usage"] is not None:
        usage = payload["usage"]
        if (not isinstance(usage, dict) or set(usage) != {"prompt_tokens", "completion_tokens", "total_tokens"}
                or any(type(v) is not int or v < 0 for v in usage.values())
                or usage["prompt_tokens"] + usage["completion_tokens"] != usage["total_tokens"]):
            raise InvalidEvent("Invalid event usage")
    if "path" in payload:
        path = payload["path"]
        if _safe_path(path) is None:
            raise InvalidEvent("Invalid event path")
