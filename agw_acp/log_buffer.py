"""Bounded in-memory log ring buffer with automatic secret redaction for the Web Panel."""

from __future__ import annotations

import collections
import datetime
import logging
import re
import threading
from typing import Any, Deque, Dict, List

_REDACT_PATTERNS: List[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s,\"']+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(x-(?:api-key|goog-api-key|panel-token)\s*[:=]\s*)[^\s,\"']+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{8,}"), r"\1[REDACTED]"),
    (re.compile(r"\bya29\.[A-Za-z0-9._~+/-]{10,}"), "[REDACTED_OAUTH_TOKEN]"),
    (re.compile(r"\b1//[A-Za-z0-9._~+/-]{10,}"), "[REDACTED_REFRESH_TOKEN]"),
    (re.compile(r"\bsk-acp-[A-Za-z0-9_-]{12,}"), "[REDACTED_API_TOKEN]"),
    (re.compile(r"(?i)([?&](?:code|access_token|refresh_token|id_token|client_secret|key|api_key)=)[^&\s\"']+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)([\"'](?:access_token|refresh_token|id_token|client_secret|password|api_key|token|raw_key)[\"']\s*:\s*[\"'])[^\"']+"), r"\1[REDACTED]"),
    (re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/\s?#,'\"<>]+)@"), r"\1***:***@"),
]


def redact_sensitive_text(text: str) -> str:
    """Scrub OAuth codes, bearer tokens, proxy credentials, and JSON secret fields from log/output lines."""
    out = text
    for pat, repl in _REDACT_PATTERNS:
        out = pat.sub(repl, out)
    return out


class RedactingFormatter(logging.Formatter):
    """Per-handler formatter wrapper that redacts the final rendered string (including custom objects & tracebacks)
    without mutating shared `LogRecord` fields, failing closed if formatting raises unexpectedly."""

    def __init__(self, base: logging.Formatter | None = None) -> None:
        super().__init__()
        self._base = base or logging.Formatter("%(levelname)s:%(name)s:%(message)s")

    @property
    def base_formatter(self) -> logging.Formatter:
        return self._base

    def format(self, record: logging.LogRecord) -> str:
        try:
            rendered = self._base.format(record)
            return redact_sensitive_text(rendered)
        except Exception:
            return "[REDACTED_LOG_ERROR]"


class AccessLogRedactionFilter(logging.Filter):
    """Redacts secrets, OAuth tokens, exceptions, and proxy credentials in access & gateway log records."""

    _exc_formatter = logging.Formatter()

    @staticmethod
    def _scrub_arg(arg: Any) -> Any:
        if isinstance(arg, str):
            return redact_sensitive_text(arg)
        if isinstance(arg, BaseException):
            return redact_sensitive_text(str(arg))
        return arg

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            if isinstance(record.args, tuple):
                record.args = tuple(self._scrub_arg(arg) for arg in record.args)
            elif isinstance(record.args, dict):
                record.args = {k: self._scrub_arg(v) for k, v in record.args.items()}
            if isinstance(record.msg, str) and record.msg:
                record.msg = redact_sensitive_text(record.msg)
            if isinstance(record.exc_text, str) and record.exc_text:
                record.exc_text = redact_sensitive_text(record.exc_text)
            elif record.exc_info:
                formatted_exc = self._exc_formatter.formatException(record.exc_info)
                record.exc_text = redact_sensitive_text(formatted_exc)
        except Exception:
            pass
        return True


class InMemoryLogBuffer(logging.Handler):
    """Thread-safe bounded ring buffer capturing gateway logs for the panel Logs tab."""

    def __init__(self, *, maxlen: int = 400) -> None:
        super().__init__()
        self._records: Deque[Dict[str, Any]] = collections.deque(maxlen=max(50, maxlen))
        self._lock = threading.Lock()
        self._seq = 0

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record) if self.formatter else record.getMessage()
            ts = datetime.datetime.fromtimestamp(record.created, tz=datetime.timezone.utc).strftime(
                "%Y-%m-%d %H:%M:%S"
            )
            entry = {
                "seq": 0,
                "ts": ts,
                "level": record.levelname,
                "logger": record.name,
                "message": redact_sensitive_text(msg)[:2000],
            }
            with self._lock:
                self._seq += 1
                entry["seq"] = self._seq
                self._records.append(entry)
        except Exception:
            # Never allow logging handler errors to bubble into application code.
            pass

    def snapshot(self, *, level: str = "ALL", limit: int = 200) -> List[Dict[str, Any]]:
        lvl = (level or "ALL").strip().upper()
        cap = max(1, min(400, int(limit)))
        with self._lock:
            items = list(self._records)
        if lvl != "ALL":
            items = [it for it in items if it["level"] == lvl]
        return items[-cap:]

    def clear(self) -> None:
        with self._lock:
            self._records.clear()
