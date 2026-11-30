"""MCP server (stdio) exposing validation, indicators and backtesting tools."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import Any

from mcp.server.mcpserver import MCPServer

from . import __version__
from .backtest import BacktestConfig, SmaCrossover, run_backtest
from .data import DataSandbox
from .indicators import atr, ema, rsi, sma
from .validation import Bar, ValidationResult, summarize_issues, validate_rows

INSTRUCTIONS = (
    "Research tools for OHLCV data. Not financial advice; no brokers, no real orders. "
    "Pass candles inline (list of {timestamp, open, high, low, close, volume}) or a csv_path "
    "relative to the server's configured data directory."
)

MAX_INLINE_CANDLES = 50_000

mcp = MCPServer("mcp-trading-research", instructions=INSTRUCTIONS, version=__version__)
_sandbox: DataSandbox | None = None


def configure(data_dir: str | None) -> None:
    """Set the CSV directory (overrides the MCP_TRADING_DATA_DIR environment variable)."""
    global _sandbox
    _sandbox = DataSandbox(data_dir) if data_dir else None


def _get_sandbox() -> DataSandbox:
    return _sandbox if _sandbox is not None else DataSandbox.from_env()


def _load_rows(candles: list[dict[str, Any]] | None, csv_path: str | None) -> list[dict[str, Any]]:
    if (candles is None) == (csv_path is None):
        raise ValueError("provide exactly one of 'candles' or 'csv_path'")
    if csv_path is not None:
        return _get_sandbox().load_rows(csv_path)
    assert candles is not None
    if len(candles) > MAX_INLINE_CANDLES:
        raise ValueError(f"too many inline candles (max {MAX_INLINE_CANDLES}); use csv_path")
    return candles


def _invalid(result: ValidationResult, max_issues: int = 100) -> dict[str, Any]:
    return {
        "valid": False,
        "error": "input data failed validation",
        **summarize_issues(result.issues, max_issues),
    }


def _round(values: Sequence[float | None]) -> list[float | None]:
    return [None if v is None else round(v, 8) for v in values]


@mcp.tool()
def validate_ohlcv(
    candles: list[dict[str, Any]] | None = None,
    csv_path: str | None = None,
    max_issues: int = 100,
) -> dict[str, Any]:
    """Validate OHLCV candles and return a structured issue list.

    Checks: strictly increasing timestamps (duplicates and out-of-order reported separately),
    high >= max(open, close), low <= min(open, close), no NaN/inf/non-numeric values, prices > 0,
    volume >= 0, all fields present. Provide exactly one of `candles` or `csv_path`.
    """
    result = validate_rows(_load_rows(candles, csv_path))
    return {
        "valid": result.valid,
        "row_count": result.row_count,
        **summarize_issues(result.issues, max_issues),
    }


@mcp.tool()
def compute_indicators(
    indicators: list[dict[str, Any]],
    candles: list[dict[str, Any]] | None = None,
    csv_path: str | None = None,
    last_n: int | None = None,
) -> dict[str, Any]:
    """Compute SMA, EMA, RSI (Wilder) or ATR (Wilder) on validated candles.

    `indicators` is a list like [{"name": "sma", "period": 20}, {"name": "rsi", "period": 14}].
    Values before the warm-up period are null. Value at index t uses only bars 0..t.
    `last_n` limits the output to the last N rows.
    """
    result = validate_rows(_load_rows(candles, csv_path))
    if not result.valid:
        return _invalid(result)
    bars = result.bars
    closes = [b.close for b in bars]
    columns: dict[str, list[float | None]] = {}
    for spec in indicators:
        name = str(spec.get("name", "")).lower()
        period = spec.get("period", 14)
        if not isinstance(period, int) or isinstance(period, bool):
            raise ValueError(f"period must be an integer, got {period!r}")
        key = f"{name}_{period}"
        if name == "sma":
            columns[key] = sma(closes, period)
        elif name == "ema":
            columns[key] = ema(closes, period)
        elif name == "rsi":
            columns[key] = rsi(closes, period)
        elif name == "atr":
            columns[key] = atr([b.high for b in bars], [b.low for b in bars], closes, period)
        else:
            raise ValueError(f"unknown indicator {name!r}; use sma, ema, rsi or atr")
    if not columns:
        raise ValueError("no indicators requested")
    start = 0 if last_n is None else max(0, len(bars) - last_n)
    return {
        "valid": True,
        "row_count": len(bars),
        "timestamps": [b.ts for b in bars[start:]],
        "indicators": {key: _round(col[start:]) for key, col in columns.items()},
    }


def _build_report(
    bars: list[Bar], config: BacktestConfig, strategy: SmaCrossover, include_equity: bool
) -> dict[str, Any]:
    res = run_backtest(bars, strategy, config)
    report: dict[str, Any] = {
        "valid": True,
        "strategy": {
            "name": "sma_crossover",
            "fast_period": strategy.fast,
            "slow_period": strategy.slow,
            "rule": "long while SMA(fast) > SMA(slow) at bar t close; "
            "order fills at open of bar t+1",
        },
        "config": {
            "initial_cash": config.initial_cash,
            "fee_rate": config.fee_rate,
            "slippage_rate": config.slippage_rate,
        },
        "bar_count": res.bar_count,
        "number_of_trades": len(res.trades),
        "total_return": round(res.total_return, 8),
        "max_drawdown": round(res.max_drawdown, 8),
        "final_equity": round(res.equity[-1], 8),
        "total_fees": round(res.total_fees, 8),
        "dropped_final_signal": res.dropped_final_signal,
        "trades": [t.to_dict() for t in res.trades],
        "notice": "Research output on supplied data only. Not financial advice.",
    }
    if include_equity:
        report["equity_curve"] = [
            {"timestamp": b.ts, "equity": round(e, 8)}
            for b, e in zip(bars, res.equity, strict=True)
        ]
    return report


@mcp.tool(name="run_backtest")
def run_backtest_tool(
    candles: list[dict[str, Any]] | None = None,
    csv_path: str | None = None,
    fast_period: int = 10,
    slow_period: int = 30,
    fee_rate: float = 0.001,
    slippage_rate: float = 0.0005,
    initial_cash: float = 10_000.0,
    include_equity: bool = True,
) -> dict[str, Any]:
    """Backtest a long-only SMA crossover with next-bar-open execution.

    A signal computed on bar t (using bars 0..t) fills at the open of bar t+1, with slippage
    and a proportional fee per side. Returns trades, equity curve, total return, max drawdown
    and number of trades. Simplified research model, not a prediction of live results.
    """
    result = validate_rows(_load_rows(candles, csv_path))
    if not result.valid:
        return _invalid(result)
    config = BacktestConfig(
        initial_cash=initial_cash, fee_rate=fee_rate, slippage_rate=slippage_rate
    )
    return _build_report(
        result.bars, config, SmaCrossover(fast_period, slow_period), include_equity
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="mcp-trading-research", description=__doc__)
    parser.add_argument(
        "--data-dir",
        help="directory CSV files may be read from "
        "(default: $MCP_TRADING_DATA_DIR; CSV loading is disabled if unset)",
    )
    args = parser.parse_args(argv)
    configure(args.data_dir)
    mcp.run("stdio")


if __name__ == "__main__":
    main()
