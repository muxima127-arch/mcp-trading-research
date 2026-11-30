from __future__ import annotations

import random

from mcp_trading_research.validation import Bar


def make_bar(i: int, open_: float, close: float, spread: float = 0.5) -> Bar:
    return Bar(
        ts=i,
        epoch=float(i),
        open=open_,
        high=max(open_, close) + spread,
        low=min(open_, close) - spread,
        close=close,
        volume=100.0,
    )


def bars_from_closes(closes: list[float], opens: list[float] | None = None) -> list[Bar]:
    """Build bars; by default open[i] = close[i-1] (open[0] = close[0])."""
    if opens is None:
        opens = [closes[0], *closes[:-1]]
    return [make_bar(i, o, c) for i, (o, c) in enumerate(zip(opens, closes, strict=True))]


def random_bars(n: int, seed: int) -> list[Bar]:
    rng = random.Random(seed)
    price = 100.0
    out: list[Bar] = []
    for i in range(n):
        open_ = price * (1 + rng.uniform(-0.01, 0.01))
        close = open_ * (1 + rng.uniform(-0.03, 0.03))
        out.append(make_bar(i, open_, close, spread=0.3))
        price = close
    return out
