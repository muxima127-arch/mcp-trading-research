from __future__ import annotations

from typing import Any

from mcp_trading_research.validation import summarize_issues, validate_rows


def row(ts: Any, o: Any, h: Any, lo: Any, c: Any, v: Any = 100) -> dict[str, Any]:
    return {"timestamp": ts, "open": o, "high": h, "low": lo, "close": c, "volume": v}


def codes(rows: list[dict[str, Any]]) -> list[tuple[int, str]]:
    return [(i.index, i.code) for i in validate_rows(rows).issues]


def test_valid_data_returns_bars_and_no_issues() -> None:
    res = validate_rows([row("2024-01-01", 10, 12, 9, 11), row("2024-01-02", 11, 13, 10, 12)])
    assert res.valid
    assert len(res.bars) == 2
    assert res.bars[0].close == 11.0


def test_high_and_low_violations() -> None:
    assert codes([row(1, 10, 10.5, 9, 11)]) == [(0, "HIGH_BELOW_BODY")]
    assert codes([row(1, 10, 12, 10.5, 11)]) == [(0, "LOW_ABOVE_BODY")]


def test_nan_inf_and_text_are_reported_not_raised() -> None:
    found = codes(
        [row(1, float("nan"), 12, 9, 11), row(2, 10, "abc", 9, 11), row(3, 10, float("inf"), 9, 11)]
    )
    assert found == [(0, "NOT_A_NUMBER"), (1, "NOT_A_NUMBER"), (2, "NOT_A_NUMBER")]


def test_duplicate_and_non_monotonic_timestamps() -> None:
    rows = [
        row(1, 10, 11, 9, 10),
        row(2, 10, 11, 9, 10),
        row(2, 10, 11, 9, 10),
        row(1.5, 10, 11, 9, 10),
    ]
    assert codes(rows) == [(2, "DUPLICATE_TIMESTAMP"), (3, "NON_MONOTONIC_TIMESTAMP")]


def test_negative_volume_zero_volume_ok() -> None:
    assert codes([row(1, 10, 11, 9, 10, -1)]) == [(0, "NEGATIVE_VOLUME")]
    assert codes([row(1, 10, 11, 9, 10, 0)]) == []


def test_missing_field_and_bad_timestamp_and_non_positive_price() -> None:
    bad = {"timestamp": "yesterday", "open": 1, "high": 2, "low": 0, "close": 1}
    found = codes([bad])
    assert (0, "MISSING_FIELD") in found
    assert (0, "BAD_TIMESTAMP") in found
    assert (0, "NON_POSITIVE_PRICE") in found


def test_mixed_timestamp_kinds_flagged() -> None:
    found = codes([row("2024-01-01", 10, 11, 9, 10), row(5, 10, 11, 9, 10)])
    assert found == [(1, "BAD_TIMESTAMP")]


def test_empty_input_is_valid_with_zero_rows() -> None:
    res = validate_rows([])
    assert res.valid and res.row_count == 0 and res.bars == []


def test_summary_truncates_and_counts() -> None:
    rows = [row(i, 10, 5, 9, 10) for i in range(5)]
    summary = summarize_issues(validate_rows(rows).issues, max_issues=2)
    assert summary["issue_count"] == 5
    assert summary["issue_counts_by_code"] == {"HIGH_BELOW_BODY": 5}
    assert len(summary["issues"]) == 2 and summary["issues_truncated"] is True
