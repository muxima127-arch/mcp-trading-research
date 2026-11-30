"""OHLCV validation.

Rows are validated as raw mappings so that bad input (NaN, text, missing keys) is reported as
issues instead of crashing. Only fully valid data is converted to :class:`Bar` objects.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

FIELDS = ("timestamp", "open", "high", "low", "close", "volume")
PRICE_FIELDS = ("open", "high", "low", "close")


@dataclass(frozen=True, slots=True)
class Bar:
    """One validated candle. ``ts`` is the original timestamp, ``epoch`` a sortable float."""

    ts: str | int | float
    epoch: float
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass(frozen=True, slots=True)
class Issue:
    index: int
    code: str
    field: str | None
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "code": self.code,
            "field": self.field,
            "message": self.message,
        }


@dataclass(slots=True)
class ValidationResult:
    issues: list[Issue] = field(default_factory=list)
    bars: list[Bar] = field(default_factory=list)
    row_count: int = 0

    @property
    def valid(self) -> bool:
        return not self.issues


def _to_float(value: Any) -> float | None:
    """Return a finite float or None. Booleans and non-numeric text are rejected."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _parse_timestamp(value: Any) -> tuple[float, str] | None:
    """Return ``(epoch_seconds, kind)`` where kind is 'numeric' or 'datetime', or None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int | float):
        as_float = float(value)
        return (as_float, "numeric") if math.isfinite(as_float) else None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            moment = datetime.fromisoformat(text)
        except ValueError:
            parsed_number = _to_float(text)
            return (parsed_number, "numeric") if parsed_number is not None else None
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=UTC)
        return moment.timestamp(), "datetime"
    return None


def validate_rows(rows: Sequence[Mapping[str, Any]]) -> ValidationResult:
    """Validate raw candle rows.

    Checks: required fields, finite numbers (no NaN/inf), positive prices, volume >= 0,
    high >= max(open, close), low <= min(open, close), strictly increasing timestamps
    (out-of-order and duplicates are reported separately).
    """
    result = ValidationResult(row_count=len(rows))
    issues = result.issues
    seen: set[float] = set()
    prev_epoch: float | None = None
    kind: str | None = None
    parsed: list[Bar | None] = []

    for i, row in enumerate(rows):
        if not isinstance(row, Mapping):
            issues.append(Issue(i, "NOT_AN_OBJECT", None, "row is not an object"))
            parsed.append(None)
            continue
        row_ok = True
        for name in FIELDS:
            if name not in row or row[name] is None or row[name] == "":
                issues.append(Issue(i, "MISSING_FIELD", name, f"missing field '{name}'"))
                row_ok = False

        numbers: dict[str, float] = {}
        for name in (*PRICE_FIELDS, "volume"):
            if name in row and row[name] is not None and row[name] != "":
                number = _to_float(row[name])
                if number is None:
                    issues.append(
                        Issue(
                            i,
                            "NOT_A_NUMBER",
                            name,
                            f"'{name}' is NaN, infinite or not numeric: {row[name]!r}",
                        )
                    )
                    row_ok = False
                else:
                    numbers[name] = number

        epoch: float | None = None
        if "timestamp" in row and row["timestamp"] is not None and row["timestamp"] != "":
            stamp = _parse_timestamp(row["timestamp"])
            if stamp is None:
                issues.append(
                    Issue(
                        i,
                        "BAD_TIMESTAMP",
                        "timestamp",
                        f"unparseable timestamp: {row['timestamp']!r}",
                    )
                )
                row_ok = False
            else:
                epoch, stamp_kind = stamp
                if kind is None:
                    kind = stamp_kind
                elif stamp_kind != kind:
                    issues.append(
                        Issue(
                            i,
                            "BAD_TIMESTAMP",
                            "timestamp",
                            f"timestamp kind '{stamp_kind}' differs from '{kind}'",
                        )
                    )
                    row_ok = False
                    epoch = None
                if epoch is not None:
                    if epoch in seen:
                        issues.append(
                            Issue(
                                i,
                                "DUPLICATE_TIMESTAMP",
                                "timestamp",
                                f"duplicate timestamp: {row['timestamp']!r}",
                            )
                        )
                        row_ok = False
                    elif prev_epoch is not None and epoch < prev_epoch:
                        issues.append(
                            Issue(
                                i,
                                "NON_MONOTONIC_TIMESTAMP",
                                "timestamp",
                                f"timestamp goes backwards: {row['timestamp']!r}",
                            )
                        )
                        row_ok = False
                    seen.add(epoch)
                    prev_epoch = epoch

        for name in PRICE_FIELDS:
            if name in numbers and numbers[name] <= 0:
                issues.append(
                    Issue(
                        i, "NON_POSITIVE_PRICE", name, f"'{name}' must be > 0, got {numbers[name]}"
                    )
                )
                row_ok = False
        if "volume" in numbers and numbers["volume"] < 0:
            issues.append(
                Issue(
                    i, "NEGATIVE_VOLUME", "volume", f"volume must be >= 0, got {numbers['volume']}"
                )
            )
            row_ok = False
        if all(name in numbers for name in PRICE_FIELDS):
            o, h, lo, c = (numbers[n] for n in PRICE_FIELDS)
            if h < max(o, c):
                issues.append(
                    Issue(i, "HIGH_BELOW_BODY", "high", f"high {h} < max(open, close) {max(o, c)}")
                )
                row_ok = False
            if lo > min(o, c):
                issues.append(
                    Issue(i, "LOW_ABOVE_BODY", "low", f"low {lo} > min(open, close) {min(o, c)}")
                )
                row_ok = False

        if row_ok and epoch is not None:
            ts = row["timestamp"]
            parsed.append(
                Bar(
                    ts,
                    epoch,
                    numbers["open"],
                    numbers["high"],
                    numbers["low"],
                    numbers["close"],
                    numbers["volume"],
                )
            )
        else:
            parsed.append(None)

    if not issues:
        result.bars = [b for b in parsed if b is not None]
    return result


def summarize_issues(issues: Sequence[Issue], max_issues: int = 100) -> dict[str, Any]:
    """JSON-friendly summary: counts per code plus the first ``max_issues`` issues."""
    counts = Counter(issue.code for issue in issues)
    return {
        "issue_count": len(issues),
        "issue_counts_by_code": dict(sorted(counts.items())),
        "issues": [issue.to_dict() for issue in issues[:max_issues]],
        "issues_truncated": len(issues) > max_issues,
    }
