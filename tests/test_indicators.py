from __future__ import annotations

import random

import pytest

from mcp_trading_research.indicators import atr, ema, rsi, sma, true_range


def test_sma_known_values() -> None:
    assert sma([1, 2, 3, 4, 5], 3) == [None, None, 2.0, 3.0, 4.0]


def test_ema_known_values_seeded_with_sma() -> None:
    out = ema([1, 2, 3, 4, 5], 3)
    assert out[:2] == [None, None]
    assert out[2] == pytest.approx(2.0)
    assert out[3] == pytest.approx(3.0)  # 0.5*4 + 0.5*2
    assert out[4] == pytest.approx(4.0)


def test_rsi_extremes_and_flat() -> None:
    up = rsi([float(i) for i in range(1, 30)], 14)
    assert up[13] is None and up[14] == 100.0
    down = rsi([float(30 - i) for i in range(30)], 14)
    assert down[14] == pytest.approx(0.0)
    assert rsi([5.0] * 20, 14)[14] == 50.0


def test_rsi_wilder_reference_value() -> None:
    # Hand-computable: period 2, closes 10, 11, 10, 12.
    # gains 1,0,2 / losses 0,1,0. Seed avg over changes 1..2: gain 0.5, loss 0.5 -> RSI 50.
    # t=3: gain (0.5*1+2)/2 = 1.25, loss (0.5*1+0)/2 = 0.25 -> RSI = 100-100/(1+5) = 83.333
    out = rsi([10.0, 11.0, 10.0, 12.0], 2)
    assert out[2] == pytest.approx(50.0)
    assert out[3] == pytest.approx(100 - 100 / 6)


def test_true_range_and_atr_known_values() -> None:
    highs = [10.0, 12.0, 11.0]
    lows = [8.0, 9.0, 9.5]
    closes = [9.0, 11.0, 10.0]
    assert true_range(highs, lows, closes) == [2.0, 3.0, 1.5]
    out = atr(highs, lows, closes, 2)
    assert out[0] is None
    assert out[1] == pytest.approx(2.5)
    assert out[2] == pytest.approx((2.5 * 1 + 1.5) / 2)


def test_gap_uses_previous_close_in_true_range() -> None:
    assert true_range([10.0, 20.0], [9.0, 19.0], [9.5, 19.5]) == [1.0, 10.5]


def test_short_series_gives_all_none() -> None:
    assert sma([1.0, 2.0], 5) == [None, None]
    assert ema([1.0], 2) == [None]
    assert rsi([1.0, 2.0], 14) == [None, None]
    assert atr([1.0], [1.0], [1.0], 2) == [None]


def test_invalid_period_rejected() -> None:
    with pytest.raises(ValueError):
        sma([1.0], 0)
    with pytest.raises(ValueError):
        ema([1.0], True)  # bool is not an acceptable period


def test_no_look_ahead_prefix_equals_full() -> None:
    """out[t] must not depend on later inputs: indicators on a prefix match the full run."""
    rng = random.Random(7)
    closes = [100.0]
    for _ in range(120):
        closes.append(closes[-1] * (1 + rng.uniform(-0.02, 0.02)))
    highs = [c * 1.01 for c in closes]
    lows = [c * 0.99 for c in closes]
    for cut in (30, 60, 90):
        assert sma(closes[:cut], 10) == sma(closes, 10)[:cut]
        assert ema(closes[:cut], 10) == ema(closes, 10)[:cut]
        assert rsi(closes[:cut], 14) == rsi(closes, 14)[:cut]
        assert atr(highs[:cut], lows[:cut], closes[:cut], 14) == atr(highs, lows, closes, 14)[:cut]


def test_deterministic() -> None:
    data = [1.0, 3.0, 2.0, 5.0, 4.0, 6.0, 7.0, 5.0]
    assert rsi(data, 3) == rsi(data, 3)
