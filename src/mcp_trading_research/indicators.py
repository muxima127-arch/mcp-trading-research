"""Technical indicators, pure Python and deterministic.

Every function returns a list with the same length as the input. ``out[t]`` depends only on
inputs at indices ``<= t`` (no look-ahead), so computing on a prefix of a series gives exactly
the same values as computing on the full series and slicing. Values that are not yet defined
(warm-up) are ``None``.

Formulas (``n`` = period):

* SMA: ``SMA[t] = mean(close[t-n+1 .. t])``; first defined at ``t = n-1``.
* EMA: ``alpha = 2/(n+1)``; seeded with ``EMA[n-1] = SMA[n-1]``, then
  ``EMA[t] = alpha*close[t] + (1-alpha)*EMA[t-1]``.
* RSI (Wilder): ``change[t] = close[t]-close[t-1]``; ``gain = max(change,0)``,
  ``loss = max(-change,0)``. Seed ``avgGain[n] = mean(gain[1..n])`` (same for loss), then
  ``avg[t] = (avg[t-1]*(n-1) + x[t]) / n``. ``RSI = 100 - 100/(1+avgGain/avgLoss)``.
  If ``avgLoss == 0``: RSI = 100 when ``avgGain > 0`` else 50. First defined at ``t = n``.
* ATR (Wilder): ``TR[0] = high-low``; ``TR[t] = max(high-low, |high-close[t-1]|,
  |low-close[t-1]|)``. Seed ``ATR[n-1] = mean(TR[0..n-1])``, then
  ``ATR[t] = (ATR[t-1]*(n-1) + TR[t]) / n``.
"""

from __future__ import annotations

from collections.abc import Sequence

Series = list[float | None]


def _check_period(period: int) -> None:
    if isinstance(period, bool) or not isinstance(period, int) or period < 1:
        raise ValueError(f"period must be an integer >= 1, got {period!r}")


def sma(values: Sequence[float], period: int) -> Series:
    _check_period(period)
    out: Series = [None] * len(values)
    for t in range(period - 1, len(values)):
        out[t] = sum(values[t - period + 1 : t + 1]) / period
    return out


def ema(values: Sequence[float], period: int) -> Series:
    _check_period(period)
    out: Series = [None] * len(values)
    if len(values) < period:
        return out
    alpha = 2.0 / (period + 1)
    prev = sum(values[:period]) / period
    out[period - 1] = prev
    for t in range(period, len(values)):
        prev = alpha * values[t] + (1.0 - alpha) * prev
        out[t] = prev
    return out


def _rsi_value(avg_gain: float, avg_loss: float) -> float:
    if avg_loss == 0.0:
        return 100.0 if avg_gain > 0.0 else 50.0
    return 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)


def rsi(values: Sequence[float], period: int = 14) -> Series:
    _check_period(period)
    out: Series = [None] * len(values)
    if len(values) <= period:
        return out
    gains = [0.0] * len(values)
    losses = [0.0] * len(values)
    for t in range(1, len(values)):
        change = values[t] - values[t - 1]
        gains[t] = max(change, 0.0)
        losses[t] = max(-change, 0.0)
    avg_gain = sum(gains[1 : period + 1]) / period
    avg_loss = sum(losses[1 : period + 1]) / period
    out[period] = _rsi_value(avg_gain, avg_loss)
    for t in range(period + 1, len(values)):
        avg_gain = (avg_gain * (period - 1) + gains[t]) / period
        avg_loss = (avg_loss * (period - 1) + losses[t]) / period
        out[t] = _rsi_value(avg_gain, avg_loss)
    return out


def true_range(
    highs: Sequence[float], lows: Sequence[float], closes: Sequence[float]
) -> list[float]:
    if not (len(highs) == len(lows) == len(closes)):
        raise ValueError("highs, lows and closes must have the same length")
    tr: list[float] = []
    for t in range(len(highs)):
        if t == 0:
            tr.append(highs[0] - lows[0])
        else:
            prev_close = closes[t - 1]
            tr.append(
                max(highs[t] - lows[t], abs(highs[t] - prev_close), abs(lows[t] - prev_close))
            )
    return tr


def atr(
    highs: Sequence[float], lows: Sequence[float], closes: Sequence[float], period: int = 14
) -> Series:
    _check_period(period)
    tr = true_range(highs, lows, closes)
    out: Series = [None] * len(tr)
    if len(tr) < period:
        return out
    prev = sum(tr[:period]) / period
    out[period - 1] = prev
    for t in range(period, len(tr)):
        prev = (prev * (period - 1) + tr[t]) / period
        out[t] = prev
    return out
