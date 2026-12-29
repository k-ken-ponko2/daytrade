"""同時に走らせる戦略のカタログ。

順張り4種・逆張り2種と、性格の違う戦略を並べている（同じ局面で全滅しにくくするため）。
パラメータは素直な初期値のままで、最適化はしていない。戦略や変種を増やすほど「偶然よく見えた
だけのもの」が混ざるので、増やすときは選別側（backtest/ensemble.py）の候補数補正に任せる。
"""

from __future__ import annotations

from dataclasses import dataclass

from daytrade.core.types import StrategyParams


@dataclass(frozen=True)
class Strategy:
    """名前付きの戦略（名前は成績表・採否の識別に使うので重複不可）。"""

    name: str
    params: StrategyParams
    idea: str = ""


def default_strategies(*, force_close_bar: int | None, max_hold_bars: int = 30) -> list[Strategy]:
    """既定の6戦略。force_close_bar は市場ごとの引け前クローズ（日本株315・米国株380など）。"""
    common = dict(force_close_bar=force_close_bar, max_hold_bars=max_hold_bars)
    # 順張りは利を伸ばす（損1:利3）、逆張りは平均への戻りで早めに取る（損1:利1）
    trend = dict(common, atr_stop_mult=1.5, atr_take_mult=4.5, trailing_stop_atr_mult=2.5)
    revert = dict(common, atr_stop_mult=2.0, atr_take_mult=2.0)
    return [
        Strategy("sma_cross", StrategyParams(entry_rule="sma_cross", **trend),
                 "移動平均の上抜け＋出来高急増"),
        Strategy("opening_range_breakout",
                 StrategyParams(entry_rule="opening_range_breakout", **trend),
                 "寄り付きレンジの高値抜け"),
        Strategy("trend_pullback", StrategyParams(entry_rule="trend_pullback", **trend),
                 "上昇トレンド中の押し目買い"),
        Strategy("gap_and_go", StrategyParams(entry_rule="gap_and_go", **trend),
                 "窓開け上昇の継続"),
        Strategy("vwap_reversion", StrategyParams(entry_rule="vwap_reversion", **revert),
                 "VWAP から売られすぎの反発"),
        Strategy("rsi_rebound", StrategyParams(entry_rule="rsi_rebound", **revert),
                 "RSI 売られすぎからの反発"),
    ]
