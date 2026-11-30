from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from mcp_trading_research import server
from mcp_trading_research.data import DataAccessError


@pytest.fixture(autouse=True)
def _reset_sandbox() -> Iterator[None]:
    yield
    server.configure(None)


def candles(closes: list[float]) -> list[dict[str, Any]]:
    out = []
    for i, c in enumerate(closes):
        o = closes[i - 1] if i else c
        out.append(
            {
                "timestamp": i,
                "open": o,
                "high": max(o, c) + 1,
                "low": min(o, c) - 0.5,
                "close": c,
                "volume": 10,
            }
        )
    return out


def test_requires_exactly_one_source() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        server.validate_ohlcv()
    with pytest.raises(ValueError, match="exactly one"):
        server.validate_ohlcv(candles=candles([1.0, 2.0]), csv_path="a.csv")


def test_csv_without_configured_dir_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MCP_TRADING_DATA_DIR", raising=False)
    with pytest.raises(DataAccessError, match="disabled"):
        server.validate_ohlcv(csv_path="sample_ohlcv.csv")


def test_configure_enables_csv(tmp_path: Path) -> None:
    (tmp_path / "d.csv").write_text(
        "timestamp,open,high,low,close,volume\n1,10,11,9,10,1\n2,10,12,9,11,1\n"
    )
    server.configure(str(tmp_path))
    assert server.validate_ohlcv(csv_path="d.csv")["valid"] is True


def test_indicators_return_null_during_warmup() -> None:
    out = server.compute_indicators(
        [{"name": "SMA", "period": 3}], candles=candles([1.0, 2.0, 3.0, 4.0])
    )
    assert out["indicators"]["sma_3"] == [None, None, 2.0, 3.0]


def test_indicators_on_invalid_data_return_issues_not_values() -> None:
    bad = candles([1.0, 2.0])
    bad[1]["close"] = float("nan")
    out = server.compute_indicators([{"name": "sma", "period": 2}], candles=bad)
    assert out["valid"] is False and out["issues"][0]["code"] == "NOT_A_NUMBER"


def test_backtest_rejects_invalid_data_and_bad_params() -> None:
    bad = candles([1.0, 2.0])
    bad[0]["volume"] = -1
    assert server.run_backtest_tool(candles=bad)["valid"] is False
    with pytest.raises(ValueError):
        server.run_backtest_tool(candles=candles([1.0, 2.0]), fast_period=5, slow_period=3)
    with pytest.raises(ValueError):
        server.run_backtest_tool(candles=candles([1.0, 2.0]), fee_rate=0.9)


def test_backtest_report_shape_and_costs_lower_return() -> None:
    closes = [10.0] * 5 + [11.0 + i for i in range(10)] + [20.0 - i for i in range(10)]
    free = server.run_backtest_tool(
        candles=candles(closes), fast_period=2, slow_period=4, fee_rate=0.0, slippage_rate=0.0
    )
    costly = server.run_backtest_tool(
        candles=candles(closes),
        fast_period=2,
        slow_period=4,
        fee_rate=0.01,
        slippage_rate=0.01,
        include_equity=False,
    )
    assert free["number_of_trades"] >= 1
    assert costly["total_return"] < free["total_return"]
    assert "equity_curve" not in costly and len(free["equity_curve"]) == len(closes)
    assert 0.0 <= free["max_drawdown"] < 1.0
