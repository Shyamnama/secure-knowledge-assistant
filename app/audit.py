"""Audit log: one JSON line per call.

Records time, key id, team, channel, tool, query and outcome. Never records raw API keys,
document text or answer text. Queries are truncated and scrubbed of anything that looks like a key.
"""

from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MAX_QUERY_CHARS = 500
_KEY_PATTERNS = [
    re.compile(r"ska_[A-Za-z0-9_\-]{8,}"),                 # this service's keys
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{8,}"),              # Anthropic keys pasted by mistake
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]{8,}"),
]
ALLOWED_FIELDS = {
    "request_id", "key_id", "team", "channel", "tool", "query",
    "outcome", "n_results", "cited_ids", "latency_ms", "detail",
}


def scrub(text: str | None) -> str | None:
    if text is None:
        return None
    for pat in _KEY_PATTERNS:
        text = pat.sub("[REDACTED]", text)
    if len(text) > MAX_QUERY_CHARS:
        text = text[:MAX_QUERY_CHARS] + "…"
    return text


class AuditLogger:
    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self.entries: list[dict[str, Any]] = []  # in-memory copy, used by tests
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, **fields: Any) -> dict[str, Any]:
        unknown = set(fields) - ALLOWED_FIELDS
        if unknown:  # guard against someone logging chunk or answer text by accident
            raise ValueError(f"audit fields not allowed: {sorted(unknown)}")
        entry: dict[str, Any] = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds")}
        entry.update(fields)
        if isinstance(entry.get("query"), str):
            entry["query"] = scrub(entry["query"])
        if isinstance(entry.get("latency_ms"), float):
            entry["latency_ms"] = round(entry["latency_ms"], 1)
        line = json.dumps(entry, ensure_ascii=False)
        with self._lock:
            self.entries.append(entry)
            if self.path:
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
        return entry
