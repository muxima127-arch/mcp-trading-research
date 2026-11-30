"""Long-only, single-asset backtester with next-bar-open execution.

Timing contract (the core guarantee of this module):

* On bar ``t`` the strategy is called with a :class:`History` that contains bars ``0..t``
  only. It returns the desired position: ``1`` (long) or ``0`` (flat).
* If that differs from the current position, the order is filled at the **open of bar
  ``t+1``**, adjusted for slippage, minus fees. A signal on the last bar cannot execute and is
  dropped (reported in ``dropped_final_signal``).
* Touching ``history[t+1]`` or later raises :class:`LookAheadError`.

Cost model: buys fill at ``open*(1+slippage)``, sells at ``open*(1-slippage)``; the fee is
``fee_rate * notional`` on each side. Each entry invests all available cash. Equity on bar
``t`` is ``cash + qty * close[t]``. A position still open on the last bar is liquidated at
that bar's close with slippage and fee applied (``exit_reason = "end_of_data"``), and the final
equity point is net of that exit cost.

This is a simplified research engine: no shorting, leverage, partial fills, liquidity limits,
borrow costs, taxes, or survivorship handling.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from .indicators import sma
from .validation import Bar


class LookAheadError(IndexError):
    """Raised when a strategy tries to read a bar that is in the future of the decision bar."""


class History:
    """Read-only view of bars ``0..t`` (inclusive) handed to a strategy on bar ``t``."""

    __slots__ = ("_bars", "_last")

    def __init__(self, bars: Sequence[Bar], last: int) -> None:
        self._bars = bars
        self._last = last

    def __len__(self) -> int:
        return self._last + 1

    def __getitem__(self, index: int) -> Bar:
        if index < 0:
            index += len(self)
            if index < 0:
                raise IndexError("index before first bar")
        if index > self._last:
            raise LookAheadError(f"bar {index} is in the future of decision bar {self._last}")
        return self._bars[index]

    def closes(self, last_n: int | None = None) -> list[float]:
        """Closes of bars ``0..t``, or only the last ``last_n`` of them."""
        start = 0 if last_n is None else max(0, len(self) - last_n)
        return [self._bars[i].close for i in range(start, len(self))]


Strategy = Callable[[History], int]


@dataclass(frozen=True, slots=True)
class SmaCrossover:
    """Hold long while SMA(fast) > SMA(slow) of closes up to and including the signal bar."""

    fast: int = 10
    slow: int = 30

    def __post_init__(self) -> None:
        if self.fast < 1 or self.slow < 1 or self.fast >= self.slow:
            raise ValueError("require 1 <= fast < slow")

    def __call__(self, history: History) -> int:
        if len(history) < self.slow:
            return 0
        closes = history.closes(self.slow)
        fast_ma = sma(closes, self.fast)[-1]
        slow_ma = sma(closes, self.slow)[-1]
        assert fast_ma is not None and slow_ma is not None
        return 1 if fast_ma > slow_ma else 0


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    initial_cash: float = 10_000.0
    fee_rate: float = 0.001
    slippage_rate: float = 0.0005

    def __post_init__(self) -> None:
        if not self.initial_cash > 0:
            raise ValueError("initial_cash must be > 0")
        if not 0 <= self.fee_rate < 0.5:
            raise ValueError("fee_rate must be in [0, 0.5)")
        if not 0 <= self.slippage_rate < 0.5:
            raise ValueError("slippage_rate must be in [0, 0.5)")


@dataclass(frozen=True, slots=True)
class Trade:
    entry_signal_bar: int
    entry_bar: int
    entry_time: str | int | float
    entry_price: float
    exit_signal_bar: int | None
    exit_bar: int
    exit_time: str | int | float
    exit_price: float
    quantity: float
    fees: float
    pnl: float
    return_pct: float
    exit_reason: str

    def to_dict(self) -> dict[str, Any]:
        return {name: _r(getattr(self, name)) for name in self.__slots__}


@dataclass(slots=True)
class BacktestResult:
    config: BacktestConfig
    bar_count: int
    signals: list[int]
    trades: list[Trade]
    equity: list[float]
    total_return: float
    max_drawdown: float
    total_fees: float
    dropped_final_signal: bool


def _r(value: Any) -> Any:
    return round(value, 8) if isinstance(value, float) else value


def max_drawdown(equity: Sequence[float], initial: float) -> float:
    """Largest peak-to-trough decline as a fraction of the peak (0.2 = -20%).

    The starting capital counts as the first peak.
    """
    peak = initial
    worst = 0.0
    for value in (initial, *equity):
        peak = max(peak, value)
        worst = max(worst, (peak - value) / peak)
    return worst


def run_backtest(
    bars: Sequence[Bar], strategy: Strategy, config: BacktestConfig | None = None
) -> BacktestResult:
    cfg = config or BacktestConfig()
    n = len(bars)
    if n == 0:
        raise ValueError("need at least one bar")

    cash = cfg.initial_cash
    qty = 0.0
    entry_cash = 0.0
    entry_fee = 0.0
    entry_info: tuple[int, int] | None = None  # (signal_bar, fill_bar)
    entry_price = 0.0
    pending: int | None = None
    pending_signal_bar = -1
    signals: list[int] = []
    equity: list[float] = []
    trades: list[Trade] = []
    total_fees = 0.0

    def close_position(
        fill_bar: int, price: float, exit_signal_bar: int | None, reason: str
    ) -> None:
        nonlocal cash, qty, total_fees
        assert entry_info is not None
        fee = qty * price * cfg.fee_rate
        proceeds = qty * price - fee
        pnl = proceeds - entry_cash
        trades.append(
            Trade(
                entry_signal_bar=entry_info[0],
                entry_bar=entry_info[1],
                entry_time=bars[entry_info[1]].ts,
                entry_price=entry_price,
                exit_signal_bar=exit_signal_bar,
                exit_bar=fill_bar,
                exit_time=bars[fill_bar].ts,
                exit_price=price,
                quantity=qty,
                fees=entry_fee + fee,
                pnl=pnl,
                return_pct=pnl / entry_cash,
                exit_reason=reason,
            )
        )
        total_fees += fee
        cash += proceeds
        qty = 0.0

    for t in range(n):
        bar = bars[t]
        # 1) Execute the order decided on the previous bar, at this bar's open.
        if pending is not None:
            if pending == 1 and qty == 0.0:
                price = bar.open * (1 + cfg.slippage_rate)
                qty = cash / (price * (1 + cfg.fee_rate))
                entry_fee = qty * price * cfg.fee_rate
                total_fees += entry_fee
                entry_cash = cash
                cash = 0.0
                entry_price = price
                entry_info = (pending_signal_bar, t)
            elif pending == 0 and qty > 0.0:
                close_position(t, bar.open * (1 - cfg.slippage_rate), pending_signal_bar, "signal")
            pending = None
        # 2) Mark to market at this bar's close.
        equity.append(cash + qty * bar.close)
        # 3) Decide using bars 0..t only; the order waits for bar t+1.
        decision = strategy(History(bars, t))
        if decision not in (0, 1) or isinstance(decision, bool):
            raise ValueError(f"strategy must return 0 or 1, got {decision!r} on bar {t}")
        signals.append(decision)
        if t < n - 1:
            pending, pending_signal_bar = decision, t

    dropped = signals[-1] != (1 if qty > 0.0 else 0)
    if qty > 0.0:
        close_position(n - 1, bars[-1].close * (1 - cfg.slippage_rate), None, "end_of_data")
        equity[-1] = cash

    return BacktestResult(
        config=cfg,
        bar_count=n,
        signals=signals,
        trades=trades,
        equity=equity,
        total_return=equity[-1] / cfg.initial_cash - 1.0,
        max_drawdown=max_drawdown(equity, cfg.initial_cash),
        total_fees=total_fees,
        dropped_final_signal=dropped,
    )
