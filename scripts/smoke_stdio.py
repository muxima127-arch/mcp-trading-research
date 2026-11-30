"""End-to-end smoke test: spawn the server over stdio and talk to it with the MCP SDK client.

Run:  python scripts/smoke_stdio.py            (prints the real responses)
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


async def main() -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_trading_research", "--data-dir", str(DATA_DIR)],
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        init = await session.initialize()
        print("server:", init.server_info.name, init.server_info.version)
        tools = await session.list_tools()
        print("tools:", [t.name for t in tools.tools])
        calls = {
            "validate_ohlcv": {"csv_path": "sample_ohlcv.csv"},
            "compute_indicators": {
                "csv_path": "sample_ohlcv.csv",
                "indicators": [{"name": "sma", "period": 20}, {"name": "rsi", "period": 14}],
                "last_n": 3,
            },
            "run_backtest": {"csv_path": "sample_ohlcv.csv", "include_equity": False},
        }
        for name, args in calls.items():
            result = await session.call_tool(name, args)
            payload = result.structured_content or json.loads(result.content[0].text)
            print(f"--- {name} (is_error={result.is_error})")
            print(json.dumps(payload, indent=2)[:1800])


if __name__ == "__main__":
    asyncio.run(main())
