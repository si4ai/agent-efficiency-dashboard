"""UTC timestamp and duration parsing and formatting."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

DURATION_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([smhdw])\s*$", re.IGNORECASE)
UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}


class TimeParseError(ValueError):
    """Raised when a timestamp or duration string cannot be parsed."""


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_time(value: str | int | float | datetime) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, (int, float)):
        num = float(value)
        if abs(num) > 1e11:
            num = num / 1000.0
        return datetime.fromtimestamp(num, tz=timezone.utc)
    text = str(value).strip()
    if not text:
        raise TimeParseError("empty timestamp")
    if text.endswith("Z") or text.endswith("z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as exc:
        raise TimeParseError(
            f"invalid timestamp {value!r}; use ISO-8601 UTC such as 2026-12-25T10:36:20Z"
        ) from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def parse_duration(text: str) -> timedelta:
    match = DURATION_RE.match(str(text))
    if not match:
        raise TimeParseError(
            f"invalid duration {text!r}; use a number plus s, m, h, d or w (e.g. 24h, 7d)"
        )
    amount = float(match.group(1))
    unit = match.group(2).lower()
    if amount <= 0:
        raise TimeParseError(f"duration must be positive: {text!r}")
    return timedelta(seconds=amount * UNITS[unit])
