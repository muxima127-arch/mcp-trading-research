"""End-to-end: spawn the server as a subprocess and talk to it over stdio with the SDK client."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parent.parent
GOOD = {"timestamp": "2024-01-01", "open": 10, "high": 12, "low": 9, "close": 11, "volume": 5}


async def _session_run(data_dir: Path, scenario: Any) -> Any:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_trading_research", "--data-dir", str(data_dir)],
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        return await scenario(session)


def _payload(result: Any) -> dict[str, Any]:
    if result.structured_content:
        return dict(result.structured_content)
    return dict(json.loads(result.content[0].text))


def run(scenario: Any, data_dir: Path = ROOT / "data") -> Any:
    return asyncio.run(asyncio.wait_for(_session_run(data_dir, scenario), timeout=60))


def test_initialize_and_list_tools() -> None:
    async def scenario(session: ClientSession) -> list[str]:
        return [t.name for t in (await session.list_tools()).tools]

    assert run(scenario) == ["validate_ohlcv", "compute_indicators", "run_backtest"]


def test_validate_reports_issue_list_over_stdio() -> None:
    bad = {**GOOD, "timestamp": "2024-01-02", "high": 5}

    async def scenario(session: ClientSession) -> dict[str, Any]:
        return _payload(await session.call_tool("validate_ohlcv", {"candles": [GOOD, bad]}))

    out = run(scenario)
    assert out["valid"] is False
    assert [i["code"] for i in out["issues"]] == ["HIGH_BELOW_BODY"]
    assert out["issues"][0]["index"] == 1


def test_indicators_and_backtest_on_sample_csv() -> None:
    async def scenario(session: ClientSession) -> tuple[dict[str, Any], dict[str, Any]]:
        ind = await session.call_tool(
            "compute_indicators",
            {
                "csv_path": "sample_ohlcv.csv",
                "indicators": [{"name": "sma", "period": 5}],
                "last_n": 2,
            },
        )
        bt = await session.call_tool("run_backtest", {"csv_path": "sample_ohlcv.csv"})
        return _payload(ind), _payload(bt)

    ind, bt = run(scenario)
    assert len(ind["indicators"]["sma_5"]) == 2 and ind["timestamps"][-1] == "2024-09-06"
    assert bt["bar_count"] == 250
    assert bt["number_of_trades"] == len(bt["trades"])
    assert all(t["entry_bar"] == t["entry_signal_bar"] + 1 for t in bt["trades"])
    assert len(bt["equity_curve"]) == 250


def test_csv_escape_and_unknown_indicator_are_errors(tmp_path: Path) -> None:
    (tmp_path / "secret.csv").write_text("x\n")
    allowed = tmp_path / "allowed"
    allowed.mkdir()

    async def scenario(session: ClientSession) -> list[Any]:
        a = await session.call_tool("validate_ohlcv", {"csv_path": "../secret.csv"})
        b = await session.call_tool("validate_ohlcv", {"csv_path": str(tmp_path / "secret.csv")})
        c = await session.call_tool(
            "compute_indicators", {"candles": [GOOD], "indicators": [{"name": "macd"}]}
        )
        return [a, b, c]

    for result in run(scenario, allowed):
        assert result.is_error is True
