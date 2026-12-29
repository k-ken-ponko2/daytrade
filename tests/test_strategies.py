"""エントリー規則・追加した特徴量・逐次計算のテスト。"""

import math

import numpy as np
import pandas as pd
import pytest

from daytrade.backtest.sample_data import make_intraday_ohlcv
from daytrade.core.entries import entry_signal
from daytrade.core.indicators import compute_indicators
from daytrade.core.session import SessionTracker
from daytrade.core.signals import decide
from daytrade.core.strategies import default_strategies
from daytrade.core.types import ENTRY_RULES, Action, Features, PositionState, StrategyParams

NAN = float("nan")

# 各規則が「ちょうど成立する」特徴量（基準値からの差分）
TRIGGERS = {
    "sma_cross": dict(prev_sma_fast=99.0, prev_sma_slow=99.5, sma_fast=100.0, sma_slow=99.6,
                      volume=2000.0),
    "opening_range_breakout": dict(prev_close=100.5, opening_range_high=101.0, close=101.5,
                                   volume=2000.0),
    "trend_pullback": dict(sma_fast=100.5, sma_slow=100.0, prev_sma_fast=100.6,
                           prev_close=100.2, close=101.0),
    "gap_and_go": dict(prev_day_close=98.0, day_open=100.0, prev_close=99.9, close=100.4),
    "vwap_reversion": dict(vwap=105.0, close=101.0, prev_close=100.5),
    "rsi_rebound": dict(prev_rsi=28.0, rsi=32.0),
}
# そこから1つだけ条件を崩すと、エントリーしなくなる
BREAKERS = {
    "sma_cross": dict(volume=1000.0),
    "opening_range_breakout": dict(close=100.9),
    "trend_pullback": dict(sma_slow=101.0),
    "gap_and_go": dict(bar_index=31),
    "vwap_reversion": dict(prev_close=101.5),
    "rsi_rebound": dict(rsi=29.0),
}


def _features(**changes) -> Features:
    base = dict(close=100.0, high=102.0, low=99.0, volume=1000.0,
                sma_fast=100.0, sma_slow=100.0, prev_sma_fast=100.0, prev_sma_slow=100.0,
                vwap=99.0, atr=1.0, volume_avg=1000.0, day_high=103.0, bar_index=20)
    return Features(**{**base, **changes})


@pytest.mark.parametrize("rule", ENTRY_RULES)
def test_rule_enters_only_when_its_condition_holds(rule):
    params = StrategyParams(entry_rule=rule)
    met = TRIGGERS[rule]
    assert decide(_features(**met), PositionState(), params) == Action.ENTER_LONG
    assert not entry_signal(_features(), params)
    assert not entry_signal(_features(**{**met, **BREAKERS[rule]}), params)


@pytest.mark.parametrize("rule", ENTRY_RULES)
def test_rule_never_enters_during_warmup(rule):
    params = StrategyParams(entry_rule=rule)
    assert not entry_signal(_features(**{**TRIGGERS[rule], "atr": NAN}), params)
    for name in TRIGGERS[rule]:
        if name not in ("close", "volume"):
            assert not entry_signal(_features(**{**TRIGGERS[rule], name: NAN}), params), name


def test_unknown_rule_is_rejected():
    with pytest.raises(ValueError):
        StrategyParams(entry_rule="moon")


def test_default_strategies_cover_every_rule_once():
    rules = [s.params.entry_rule for s in default_strategies(force_close_bar=55)]
    assert sorted(rules) == sorted(ENTRY_RULES)


def test_session_features_reset_each_day():
    idx = pd.DatetimeIndex([f"2024-04-0{d} 09:0{m}" for d in (1, 2) for m in range(4)])
    close = pd.Series([10.0, 11, 12, 13, 20, 21, 22, 23], index=idx)
    df = pd.DataFrame({"open": close - 0.5, "high": close + 1, "low": close - 1,
                       "close": close, "volume": 100.0})
    out = compute_indicators(df, StrategyParams(opening_range_bars=2))
    np.testing.assert_array_equal(out["prev_close"], [NAN, 10, 11, 12, NAN, 20, 21, 22])
    np.testing.assert_array_equal(out["day_open"], [9.5] * 4 + [19.5] * 4)
    np.testing.assert_array_equal(out["prev_day_close"], [NAN] * 4 + [13.0] * 4)
    np.testing.assert_array_equal(out["opening_range_high"], [NAN, NAN, 12, 12, NAN, NAN, 22, 22])


def test_session_tracker_matches_batch_indicators():
    """アダプタ用の逐次計算が、基準実装の一括計算と全バーで一致する。"""
    df = make_intraday_ohlcv(n_days=4)
    params = StrategyParams(opening_range_bars=7, rsi_period=9)
    batch = compute_indicators(df, params)
    tracker = SessionTracker(params)
    rows = [tracker.update(r.open, r.high, r.close, ts.normalize())
            for ts, r in zip(df.index, df.itertuples())]
    online = pd.DataFrame(rows, index=df.index)
    pd.testing.assert_frame_equal(online, batch[online.columns], check_names=False)
    assert not math.isnan(online["rsi"].iloc[-1])


def test_indicators_do_not_look_ahead():
    """途中で打ち切ったデータでも、そこまでの特徴量は変わらない。"""
    df = make_intraday_ohlcv(n_days=4)
    cut = 150
    pd.testing.assert_frame_equal(
        compute_indicators(df.iloc[:cut], StrategyParams()),
        compute_indicators(df, StrategyParams()).iloc[:cut], check_freq=False)
