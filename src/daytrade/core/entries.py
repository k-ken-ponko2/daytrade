"""エントリー規則の一覧（戦略ごとの「いつ買うか」）。

decide() は StrategyParams.entry_rule の名前でここの関数を呼ぶ。決済（損切り・利確・時間切れ）は
全戦略共通で decide() 側に残すので、戦略を増やしても単一の真実は崩れない。

どの規則も買い（ロング）のみ。確定済みのバーだけを参照し、未来のバーは見ない。
特徴量が NaN（ウォームアップ中・寄り付き直後など）の間はエントリーしない。
"""

from __future__ import annotations

import math
from typing import Callable

from daytrade.core.types import ENTRY_RULES, Features, StrategyParams


def _is_nan(*values: float) -> bool:
    return any(v is None or (isinstance(v, float) and math.isnan(v)) for v in values)


def _volume_surged(f: Features, params: StrategyParams) -> bool:
    return f.volume_avg > 0 and f.volume >= params.volume_surge_mult * f.volume_avg


def _above_vwap(f: Features, params: StrategyParams) -> bool:
    return f.vwap > 0 and (f.close - f.vwap) / f.vwap >= params.vwap_dev_min


def sma_cross(f: Features, params: StrategyParams) -> bool:
    """順張り：短期SMAの上抜け ＋ 出来高急増 ＋ VWAP より上（＋任意で当日高値更新）。"""
    if _is_nan(f.sma_fast, f.sma_slow, f.prev_sma_fast, f.prev_sma_slow, f.vwap, f.volume_avg):
        return False
    crossed_up = f.prev_sma_fast <= f.prev_sma_slow and f.sma_fast > f.sma_slow
    if not (crossed_up and _volume_surged(f, params) and _above_vwap(f, params)):
        return False
    return not (params.require_day_high_break and f.high < f.day_high)


def opening_range_breakout(f: Features, params: StrategyParams) -> bool:
    """順張り：寄り付き N 本の高値を終値で上抜け ＋ 出来高急増 ＋ VWAP より上。"""
    if _is_nan(f.prev_close, f.opening_range_high, f.vwap, f.volume_avg):
        return False
    broke_out = f.prev_close <= f.opening_range_high < f.close
    return broke_out and _volume_surged(f, params) and _above_vwap(f, params)


def trend_pullback(f: Features, params: StrategyParams) -> bool:
    """順張り（押し目買い）：上昇トレンド中に短期SMAを一度割り、終値で回復した。"""
    if _is_nan(f.sma_fast, f.sma_slow, f.prev_sma_fast, f.prev_close, f.vwap):
        return False
    uptrend = f.sma_fast > f.sma_slow and _above_vwap(f, params)
    return uptrend and f.prev_close < f.prev_sma_fast and f.close > f.sma_fast


def gap_and_go(f: Features, params: StrategyParams) -> bool:
    """順張り：前日終値から上に窓を開けた日の序盤に、始値を終値で上抜け。"""
    if _is_nan(f.day_open, f.prev_day_close, f.prev_close):
        return False
    gapped_up = f.day_open >= f.prev_day_close * (1.0 + params.gap_min)
    return (gapped_up and f.bar_index <= params.gap_window_bars
            and f.prev_close <= f.day_open < f.close)


def vwap_reversion(f: Features, params: StrategyParams) -> bool:
    """逆張り：VWAP から ATR の k 倍以上売られた位置で、終値が前の足より上がった。"""
    if _is_nan(f.vwap, f.atr, f.prev_close):
        return False
    oversold = f.close <= f.vwap - params.reversion_atr_mult * f.atr
    return oversold and f.close > f.prev_close


def rsi_rebound(f: Features, params: StrategyParams) -> bool:
    """逆張り：RSI が売られすぎ水準を下から上へ抜けた。"""
    if _is_nan(f.rsi, f.prev_rsi):
        return False
    return f.prev_rsi < params.rsi_oversold <= f.rsi


_RULES: dict[str, Callable[[Features, StrategyParams], bool]] = {
    fn.__name__: fn
    for fn in (sma_cross, opening_range_breakout, trend_pullback,
               gap_and_go, vwap_reversion, rsi_rebound)
}
assert set(_RULES) == set(ENTRY_RULES), "types.ENTRY_RULES と entries の実装がずれています"


def entry_signal(f: Features, params: StrategyParams) -> bool:
    """params.entry_rule の規則でエントリー可否を返す。損切り幅を決める ATR は全規則で必須。"""
    if _is_nan(f.atr):
        return False
    return bool(_RULES[params.entry_rule](f, params))
