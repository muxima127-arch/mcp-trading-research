from __future__ import annotations

import dataclasses

import pytest

from helpers import bars_from_closes, make_bar, random_bars
from mcp_trading_research.backtest import (
    BacktestConfig,
    History,
    LookAheadError,
    SmaCrossover,
    max_drawdown,
    run_backtest,
)

NO_COSTS = BacktestConfig(initial_cash=1000.0, fee_rate=0.0, slippage_rate=0.0)


def test_signal_on_bar_t_executes_at_open_of_t_plus_1() -> None:
    # fast=1, slow=2: long when close[t] > mean(close[t-1], close[t]).
    closes = [10.0, 10.0, 12.0, 13.0, 8.0, 8.0, 8.0]
    opens = [10.0, 10.0, 10.5, 12.5, 12.2, 7.5, 8.0]
    bars = bars_from_closes(closes, opens)
    res = run_backtest(bars, SmaCrossover(1, 2), NO_COSTS)
    assert res.signals == [0, 0, 1, 1, 0, 0, 0]
    assert len(res.trades) == 1
    trade = res.trades[0]
    # signalled on close of bar 2, filled at the OPEN of bar 3 (12.5), not the close of bar 2
    assert (trade.entry_signal_bar, trade.entry_bar) == (2, 3)
    assert trade.entry_price == 12.5
    # exit signalled on bar 4, filled at open of bar 5
    assert (trade.exit_signal_bar, trade.exit_bar, trade.exit_price) == (4, 5, 7.5)
    assert trade.exit_reason == "signal"
    assert res.total_return == pytest.approx(7.5 / 12.5 - 1)


def test_fees_and_slippage_hand_computed() -> None:
    cfg = BacktestConfig(initial_cash=1000.0, fee_rate=0.01, slippage_rate=0.02)
    closes = [10.0, 10.0, 12.0, 13.0, 8.0, 8.0, 8.0]
    opens = [10.0, 10.0, 10.5, 12.5, 12.2, 7.5, 8.0]
    res = run_backtest(bars_from_closes(closes, opens), SmaCrossover(1, 2), cfg)
    buy = 12.5 * 1.02
    qty = 1000.0 / (buy * 1.01)
    sell = 7.5 * 0.98
    final = qty * sell * 0.99
    trade = res.trades[0]
    assert trade.entry_price == pytest.approx(buy)
    assert trade.exit_price == pytest.approx(sell)
    assert trade.quantity == pytest.approx(qty)
    assert res.equity[-1] == pytest.approx(final)
    assert res.total_fees == pytest.approx(qty * buy * 0.01 + qty * sell * 0.01)
    assert trade.pnl == pytest.approx(final - 1000.0)


def test_signal_on_last_bar_is_dropped() -> None:
    closes = [10.0, 10.0, 10.0, 12.0]  # crossover signal only on the final bar
    res = run_backtest(bars_from_closes(closes), SmaCrossover(1, 2), NO_COSTS)
    assert res.signals[-1] == 1
    assert res.trades == []
    assert res.dropped_final_signal is True
    assert res.total_return == 0.0


def test_open_position_is_liquidated_at_last_close() -> None:
    closes = [10.0, 10.0, 12.0, 13.0, 14.0, 15.0]
    res = run_backtest(bars_from_closes(closes), SmaCrossover(1, 2), NO_COSTS)
    assert len(res.trades) == 1
    assert res.trades[0].exit_reason == "end_of_data"
    assert res.trades[0].exit_bar == len(closes) - 1
    assert res.trades[0].exit_price == 15.0


def test_flat_market_no_trades_no_drawdown() -> None:
    res = run_backtest(bars_from_closes([5.0] * 40), SmaCrossover(3, 10))
    assert res.trades == [] and res.total_return == 0.0 and res.max_drawdown == 0.0


def test_max_drawdown_known_values() -> None:
    assert max_drawdown([110.0, 99.0, 120.0, 60.0], 100.0) == pytest.approx(0.5)
    assert max_drawdown([90.0, 95.0], 100.0) == pytest.approx(0.10)
    assert max_drawdown([100.0, 101.0], 100.0) == 0.0


# ----- look-ahead protection ------------------------------------------------------------


def test_strategy_sees_only_bars_up_to_decision_bar() -> None:
    bars = random_bars(30, seed=1)
    seen: list[int] = []

    def spy(history: History) -> int:
        seen.append(len(history))
        assert history[len(history) - 1].ts == len(history) - 1
        return 0

    run_backtest(bars, spy, NO_COSTS)
    assert seen == list(range(1, 31))


def test_peeking_strategy_is_rejected() -> None:
    bars = random_bars(20, seed=2)

    def peek_next_close(history: History) -> int:
        today = history[len(history) - 1]
        tomorrow = history[len(history)]  # one bar into the future
        return 1 if tomorrow.close > today.close else 0

    with pytest.raises(LookAheadError):
        run_backtest(bars, peek_next_close, NO_COSTS)


def test_peeking_far_ahead_and_negative_index_guard() -> None:
    history = History(random_bars(10, seed=3), last=4)
    assert len(history) == 5
    assert history[-1].ts == 4
    with pytest.raises(LookAheadError):
        history[9]
    with pytest.raises(IndexError):
        history[-6]


def test_invalid_strategy_output_rejected() -> None:
    with pytest.raises(ValueError, match="0 or 1"):
        run_backtest(random_bars(5, seed=4), lambda h: 2, NO_COSTS)


@pytest.mark.parametrize("seed", [11, 12, 13])
def test_perturbing_future_bars_does_not_change_earlier_decisions(seed: int) -> None:
    """Engine proof: changing every bar after index k leaves everything up to k untouched.

    Signals, fills and equity are all functions of bars known by then, except that a
    signal on bar k fills on bar k+1, so only fills up to bar k are compared.
    """
    n, k = 120, 70
    base = random_bars(n, seed)
    perturbed = base[: k + 1] + [
        make_bar(i, b.open * 1.7 + 3, b.close * 0.4 + 1) for i, b in enumerate(base) if i > k
    ]
    strategy = SmaCrossover(5, 20)
    a = run_backtest(base, strategy, BacktestConfig())
    b = run_backtest(perturbed, strategy, BacktestConfig())
    assert a.signals[: k + 1] == b.signals[: k + 1]
    assert a.equity[: k + 1] == b.equity[: k + 1]
    early_a = [t for t in a.trades if t.exit_bar <= k and t.exit_reason == "signal"]
    early_b = [t for t in b.trades if t.exit_bar <= k and t.exit_reason == "signal"]
    assert early_a == early_b
    # sanity: the perturbation really did change the later part of the run
    assert a.equity[k + 1 :] != b.equity[k + 1 :]


def test_entry_price_depends_on_next_open_not_on_signal_bar() -> None:
    """Change the open of bar t+1 only: the fill moves, the signal on bar t does not."""
    closes = [10.0, 10.0, 12.0, 12.0, 12.0, 12.0]
    bars = bars_from_closes(closes)
    altered = list(bars)
    altered[3] = dataclasses.replace(bars[3], open=11.0, low=10.5)
    base = run_backtest(bars, SmaCrossover(1, 2), NO_COSTS)
    moved = run_backtest(altered, SmaCrossover(1, 2), NO_COSTS)
    assert base.signals[2] == moved.signals[2] == 1
    assert base.trades[0].entry_price == 12.0
    assert moved.trades[0].entry_price == 11.0


def test_config_validation_and_sma_params() -> None:
    with pytest.raises(ValueError):
        BacktestConfig(fee_rate=-0.1)
    with pytest.raises(ValueError):
        BacktestConfig(initial_cash=0)
    with pytest.raises(ValueError):
        SmaCrossover(10, 5)
    with pytest.raises(ValueError):
        run_backtest([], SmaCrossover(1, 2))
