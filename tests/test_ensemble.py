"""複数戦略の同時運用（portfolio）と選別（ensemble）のテスト。"""

import numpy as np
import pandas as pd
import pytest

from daytrade.backtest.engine import BacktestConfig, Trade, run_backtest
from daytrade.backtest.ensemble import (
    SelectionRule,
    round_trip_returns,
    run_ensemble,
    select,
    trade_stats,
)
from daytrade.backtest.portfolio import run_portfolio
from daytrade.backtest.sample_data import make_intraday_ohlcv
from daytrade.core.strategies import Strategy, default_strategies
from daytrade.core.types import ENTRY_RULES, StrategyParams

STRATEGIES = default_strategies(force_close_bar=55, max_hold_bars=20)
ONE_SHARE = BacktestConfig(lot_size=1)


# --- 1口座での同時運用 --- #

@pytest.mark.parametrize("rule", ENTRY_RULES)
@pytest.mark.parametrize("extra", [{}, dict(trailing_stop_atr_mult=1.5, scale_out_atr_mult=1.0)])
def test_single_strategy_matches_reference_engine(rule, extra):
    df = make_intraday_ohlcv(n_days=15)
    params = StrategyParams(entry_rule=rule, force_close_bar=55, gap_min=0.0,
                            volume_surge_mult=1.0, **extra)
    base = run_backtest(df, params, ONE_SHARE)
    port = run_portfolio(df, [Strategy("s", params)], ONE_SHARE, max_positions=1)
    assert base.trades
    assert len(port.trades) == len(base.trades)
    for a, b in zip(port.trades, base.trades):
        assert (a.entry_time, a.exit_time, a.shares, a.exit_reason) == \
               (b.entry_time, b.exit_time, b.shares, b.exit_reason)
        assert a.pnl == pytest.approx(b.pnl)
    np.testing.assert_allclose(port.equity_curve, base.equity_curve)


def _max_overlap(trades) -> int:
    events = [(t.entry_time, 1) for t in trades] + [(t.exit_time, -1) for t in trades]
    level = peak = 0
    for _, step in sorted(events):   # 同時刻は決済(-1)が先
        level += step
        peak = max(peak, level)
    return peak


def test_position_limit_and_shared_cash():
    df = make_intraday_ohlcv(n_days=30, regime="mean_revert")
    one = run_portfolio(df, STRATEGIES, ONE_SHARE, max_positions=1)
    many = run_portfolio(df, STRATEGIES, ONE_SHARE, max_positions=3)
    assert _max_overlap(one.trades) == 1 and one.skipped_full > 0
    assert 2 <= _max_overlap(many.trades) <= 3
    # 口座の増減は全取引の損益合計と一致する（余力の二重計上がない）
    assert many.metrics["final_equity"] - ONE_SHARE.initial_cash == \
        pytest.approx(sum(t.pnl for t in many.trades))


def test_active_limits_new_entries_by_day():
    df = make_intraday_ohlcv(n_days=10)
    day = pd.Timestamp("2024-04-05")
    res = run_portfolio(df, STRATEGIES, ONE_SHARE, active={day: ["trend_pullback"]})
    assert res.trades
    assert {(t.strategy, t.entry_time.normalize()) for t in res.trades} == {("trend_pullback", day)}


def test_unaffordable_lot_is_counted():
    df = make_intraday_ohlcv(n_days=10, base_price=5000.0)   # 1単元50万円 > 30万円
    res = run_portfolio(df, STRATEGIES, BacktestConfig())
    assert not res.trades and res.skipped_unaffordable > 0


def test_retreat_line_stops_the_whole_account():
    df = make_intraday_ohlcv(n_days=30)
    res = run_portfolio(df, STRATEGIES, BacktestConfig(lot_size=1, retreat_drawdown=0.02))
    halted_at = res.equity_curve[res.equity_curve <= 300_000 * 0.98].index[0]
    assert all(t.entry_time < halted_at and t.exit_time <= halted_at for t in res.trades)


def test_duplicate_names_are_rejected():
    with pytest.raises(ValueError):
        run_portfolio(make_intraday_ohlcv(n_days=1), [STRATEGIES[0], STRATEGIES[0]])


# --- 成績の集計 --- #

def test_scale_out_records_count_as_one_trade():
    t0, t1 = pd.Timestamp("2024-04-01 09:00"), pd.Timestamp("2024-04-01 09:10")
    half = dict(entry_time=t0, entry_price=100.0, exit_time=t1, exit_price=0.0, return_pct=0.0)
    trades = [Trade(shares=50, pnl=100.0, exit_reason="scale_out", **half),
              Trade(shares=50, pnl=-50.0, exit_reason="stop_loss", **half)]
    assert round_trip_returns(trades) == [pytest.approx(50.0 / 10_000.0)]


def test_trade_stats():
    s = trade_stats([0.02, 0.02, -0.01, -0.01])
    assert (s.num_trades, s.win_rate) == (4, 0.5)
    assert s.avg_return == pytest.approx(0.005)
    assert s.profit_factor == pytest.approx(2.0)
    assert trade_stats([]).num_trades == 0


# --- 採否 --- #

HIGH_WIN = [0.01] * 70 + [-0.0205] * 30          # 勝率70%・PF約1.14
HIGH_PROFIT = [0.03] * 40 + [-0.01] * 60         # 勝率40%・PF2.0
WIN_BUT_LOSES = [0.001] * 90 + [-0.02] * 10      # 勝率90%でも期待値はマイナス


@pytest.mark.parametrize("mode, adopted", [
    ("win_rate", {"high_win"}), ("profit", {"high_profit"}),
    ("either", {"high_win", "high_profit"}), ("both", set()),
])
def test_modes_pick_by_win_rate_or_profit(mode, adopted):
    rule = SelectionRule(mode=mode, alpha=0.49)   # ここでは偶然の判定を緩めて mode だけを見る
    verdicts = select({"high_win": HIGH_WIN, "high_profit": HIGH_PROFIT,
                       "trap": WIN_BUT_LOSES}, rule)
    # high_win は期待値がわずかにプラス程度なので、有意性の条件は別テストで確認する
    passed = {v.strategy for v in verdicts
              if v.reject_reason in ("", "偶然と区別できない")}
    assert passed == adopted
    assert next(v for v in verdicts if v.strategy == "trap").reject_reason == "期待値マイナス"


def test_too_few_trades_and_luck_are_rejected():
    rule = SelectionRule()
    assert rule.reject_reason(trade_stats([0.05] * 5), 1) == "取引数不足"
    noisy = trade_stats([0.05, -0.03] * 12)       # PF1.67 だがばらつきが大きい
    assert rule.reject_reason(noisy, 6) == "偶然と区別できない"
    assert rule.reject_reason(trade_stats(HIGH_PROFIT), 6) == ""


def test_more_candidates_need_stronger_evidence():
    rule = SelectionRule()
    assert rule.required_t(1) < rule.required_t(6) < rule.required_t(100)


@pytest.mark.parametrize("bad", [dict(mode="x"), dict(min_trades=1), dict(alpha=0.0)])
def test_invalid_rule_is_rejected(bad):
    with pytest.raises(ValueError):
        SelectionRule(**bad)


# --- 選別つきウォークフォワード --- #

def test_keeps_the_strategy_with_a_planted_edge():
    df = make_intraday_ohlcv(n_days=80, regime="mean_revert", seed=1)
    report = run_ensemble(df, STRATEGIES)
    adopted = {name for w in report.windows for name in w.adopted}
    assert "vwap_reversion" in adopted
    assert adopted <= {"vwap_reversion", "rsi_rebound"}      # 順張りは残らない
    assert report.adopted_oos.avg_return > 0 > report.rejected_oos.avg_return
    assert report.selected.metrics["final_equity"] > report.unfiltered.metrics["final_equity"]


def test_trades_nothing_when_there_is_no_edge():
    report = run_ensemble(make_intraday_ohlcv(n_days=80), STRATEGIES)
    assert all(not w.adopted for w in report.windows)
    assert not report.selected.trades
    assert report.selected.metrics["final_equity"] == 300_000
    assert report.unfiltered.trades


def test_selection_never_uses_future_data():
    """選別日より後のデータを差し替えても、その区間の採否と根拠は変わらない。"""
    df = make_intraday_ohlcv(n_days=70, regime="mean_revert", seed=1)
    first = run_ensemble(df, STRATEGIES).windows[0]
    future = df.index.normalize() > first.train_end
    changed = df.copy()
    changed.loc[future, ["open", "high", "low", "close"]] *= 1.5
    assert run_ensemble(changed, STRATEGIES).windows[0].verdicts == first.verdicts


def test_account_trades_only_adopted_strategies_in_test_period():
    df = make_intraday_ohlcv(n_days=80, regime="mean_revert", seed=1)
    report = run_ensemble(df, STRATEGIES)
    assert report.selected.trades
    for t in report.selected.trades:
        window = next(w for w in report.windows
                      if w.test_start <= t.entry_time.normalize() <= w.test_end)
        assert t.strategy in window.adopted
    assert report.selected.equity_curve.index[0].normalize() == report.windows[0].test_start


def test_us_timezone_data_runs():
    df = make_intraday_ohlcv(n_days=30, base_price=150.0)
    df.index = df.index.tz_localize("America/New_York").tz_convert("UTC")
    config = BacktestConfig(initial_cash=2000.0, lot_size=1, session_tz="America/New_York")
    report = run_ensemble(df, STRATEGIES, config=config, train_days=20, test_days=5)
    assert len(report.windows) == 2
    assert report.unfiltered.trades


def test_too_short_data_raises():
    with pytest.raises(ValueError):
        run_ensemble(make_intraday_ohlcv(n_days=10), STRATEGIES)
