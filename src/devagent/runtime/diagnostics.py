import hashlib
import json
import re
from dataclasses import dataclass


_TOOLS = {"read_file", "list_files", "mcp__filesystem__read_file", "mcp__filesystem__list_files"}
_SENSITIVE = ("secret", "credential", "password", "token", "api_key", "apikey", "private", "key")


@dataclass(frozen=True)
class ToolDiagnostic:
    round_number: int
    name: str
    path: str | None
    start_line: int | None
    end_line: int | None
    status: str
    result_bytes: int
    duplicate_count: int


def _safe_path(value: object) -> str | None:
    if not isinstance(value, str) or len(value) > 200 or not value:
        return None
    if value == ".":
        return "."
    if not re.fullmatch(r"[A-Za-z0-9_./-]+", value) or value.startswith("/"):
        return None
    parts = value.split("/")
    if any(not part or part.startswith(".") or any(word in part.casefold() for word in _SENSITIVE) for part in parts):
        return None
    # do not expose strings resembling credentials embedded in a path
    if any(re.search(r"(?i)(?:^|[._-])(?:sk|pk|ghp|github_pat)[_-][a-z0-9_-]{12,}", part)
           or re.search(r"[A-Za-z0-9_-]{40,}", part) for part in parts):
        return None
    return value


def collect_tool_diagnostic(round_number: int, name: str, arguments: str, result: str, counts: dict[bytes, int]) -> ToolDiagnostic:
    # retain only a digest for duplicate counting
    try:
        normalized = json.dumps(json.loads(arguments), sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        normalized = arguments
    digest = hashlib.sha256(json.dumps([name, normalized], ensure_ascii=True).encode()).digest()
    duplicate_count = counts.get(digest, 0)
    counts[digest] = duplicate_count + 1
    safe_name = name if name in _TOOLS else "[other tool]"
    path = None
    start = end = None
    try:
        args = json.loads(arguments)
        if safe_name != "[other tool]" and isinstance(args, dict):
            path = _safe_path(args.get("path"))
            if path is not None:
                start_value, end_value = args.get("start_line"), args.get("end_line")
                if type(start_value) is int and 0 < start_value <= 1000000:
                    start = start_value
                if type(end_value) is int and 0 < end_value <= 1000000:
                    end = end_value
    except (TypeError, ValueError, RecursionError):
        pass
    try:
        payload = json.loads(result)
        ok = payload.get("ok") if isinstance(payload, dict) else None
        status = "ok" if ok is True else "error" if ok is False else "unknown"
    except (TypeError, ValueError, RecursionError):
        status = "unknown"
    return ToolDiagnostic(round_number, safe_name, path, start, end, status, len(result.encode("utf-8")), duplicate_count)
