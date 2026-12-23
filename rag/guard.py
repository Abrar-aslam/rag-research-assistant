"""Protections for a public deployment: rate limits and per-visitor upload ownership."""
import re
import threading
import time
from collections import deque


class Limiter:
    """Sliding-window limits. Each rule is (max_calls, window_seconds, message)."""

    def __init__(self, rules: list[tuple[int, int, str]]):
        self.rules = [(n, secs, msg, deque()) for n, secs, msg in rules]
        self._lock = threading.Lock()

    def blocked(self, now: float | None = None) -> str | None:
        """Return why the next call is refused, or None if it is allowed. Does not count the call."""
        now = time.monotonic() if now is None else now
        with self._lock:
            for limit, secs, message, calls in self.rules:
                while calls and now - calls[0] >= secs:
                    calls.popleft()
                if len(calls) >= limit:
                    return message
        return None

    def record(self, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        with self._lock:
            for *_, calls in self.rules:
                calls.append(now)


def admit(*limiters: Limiter) -> str | None:
    """Count one call against every limiter, or return the reason it is refused."""
    for limiter in limiters:
        if reason := limiter.blocked():
            return reason
    for limiter in limiters:
        limiter.record()
    return None


# Uploads are stored as "u<visitor id>__<file name>", so one visitor never sees or searches another's.
UPLOAD = re.compile(r"^u([0-9a-f]{8})__(.+)$")


def upload_name(visitor: str, filename: str) -> str:
    return f"u{visitor}__{filename.replace(chr(92), '/').rsplit('/', 1)[-1]}"


def owner(source: str) -> str | None:
    """Visitor id that uploaded this source, or None for the shared base documents."""
    m = UPLOAD.match(source)
    return m.group(1) if m else None


def label(source: str) -> str:
    m = UPLOAD.match(source)
    return m.group(2) if m else source


def visible(source: str, visitor: str) -> bool:
    return owner(source) in (None, visitor)
