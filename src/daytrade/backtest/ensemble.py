"""複数戦略の同時展開と選別（良い戦略の取引だけを残す）。

終わった取引から勝ちだけを抜き出せば勝率はいくらでも上がるが、それは未来を見ているのと同じ。
そこで「過去の成績だけで採否を決め、その先の未知区間でだけ売買する」を繰り返す:

  1. 全戦略を常に紙上（シャドー）で走らせ、1取引ごとの損益率を記録する
  2. 直近 train_days 日の成績が基準（SelectionRule）を満たす戦略だけを採用する
  3. 続く test_days 日は採用した戦略だけを1つの口座で同時に売買する
  4. 区間をずらして 2 に戻る（落ちた戦略も紙上では走り続け、復活できる）

選別が効いたかは、未知区間での「採用した取引 vs 見送った取引」の差で判断する。
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from statistics import NormalDist

import numpy as np
import pandas as pd

from daytrade.backtest.engine import BacktestConfig, Trade, _compute_metrics, run_backtest
from daytrade.backtest.portfolio import PortfolioResult, check_unique_names, run_portfolio
from daytrade.core.indicators import _session_key
from daytrade.core.strategies import Strategy

SELECTION_MODES = ("win_rate", "profit", "either", "both")

# シャドー運用は「1取引の損益率」だけを見るので、元手や単元株の都合で取引が消えないようにする
_SHADOW_CASH = 1e12


# --------------------------------------------------------------------------- #
# 成績の集計
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TradeStats:
    """1取引あたりの損益率（コスト込み）で見た成績。"""

    num_trades: int = 0
    win_rate: float = 0.0
    avg_return: float = 0.0      # 期待値（1取引の平均損益率）
    profit_factor: float = 0.0   # 利益率の合計 ÷ 損失率の合計
    t_stat: float = 0.0          # 平均が0からどれだけ離れているか（標準誤差の何倍か）


def round_trip_returns(trades: Iterable[Trade]) -> list[float]:
    """段階利確で分かれた記録を1回のエントリーにまとめ、損益率のリストにする。"""
    pnl: dict[pd.Timestamp, float] = {}
    cost: dict[pd.Timestamp, float] = {}
    for t in trades:
        pnl[t.entry_time] = pnl.get(t.entry_time, 0.0) + t.pnl
        cost[t.entry_time] = cost.get(t.entry_time, 0.0) + t.entry_price * t.shares
    return [pnl[k] / cost[k] for k in pnl]


def trade_stats(returns: Sequence[float]) -> TradeStats:
    r = np.asarray(returns, dtype=float)
    if r.size == 0:
        return TradeStats()
    gain, loss = float(r[r > 0].sum()), float(-r[r < 0].sum())
    mean = float(r.mean())
    stderr = float(r.std(ddof=1)) / math.sqrt(r.size) if r.size > 1 else 0.0
    return TradeStats(
        num_trades=int(r.size),
        win_rate=float((r > 0).mean()),
        avg_return=mean,
        profit_factor=gain / loss if loss > 0 else (math.inf if gain > 0 else 0.0),
        t_stat=mean / stderr if stderr > 0 else 0.0,
    )


# --------------------------------------------------------------------------- #
# 採否の判定
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SelectionRule:
    """採用基準。

    mode で「勝率が高い(win_rate) / 利益率が高い(profit) / どちらか(either) / 両方(both)」を選ぶ。
    どの mode でも、取引数・期待値プラス・偶然でないこと（alpha）は必須。勝率が高くても
    「小さく勝って大きく負ける」戦略は期待値がマイナスになるため、勝率だけでは採用しない。

    alpha は「本当は優位性のない戦略を1つでも採用してしまう確率」の目安。候補が多いほど偶然の
    当たりが混ざるので、候補数で割って厳しくする（ボンフェローニ補正）。
    """

    mode: str = "either"
    min_trades: int = 20
    min_win_rate: float = 0.55
    min_profit_factor: float = 1.3
    alpha: float = 0.10

    def __post_init__(self) -> None:
        if self.mode not in SELECTION_MODES:
            raise ValueError(f"未知の mode: {self.mode}（{SELECTION_MODES} のいずれか）")
        if self.min_trades < 2:
            raise ValueError("min_trades は2以上にしてください")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha は 0 と 1 の間にしてください")

    def required_t(self, num_candidates: int) -> float:
        """候補数を踏まえて必要な t 値（正規近似・片側）。"""
        return NormalDist().inv_cdf(1.0 - self.alpha / max(num_candidates, 1))

    def reject_reason(self, stats: TradeStats, num_candidates: int) -> str:
        """不採用の理由を返す。採用なら空文字。"""
        if stats.num_trades < self.min_trades:
            return "取引数不足"
        if stats.avg_return <= 0:
            return "期待値マイナス"
        high_win = stats.win_rate >= self.min_win_rate
        high_profit = stats.profit_factor >= self.min_profit_factor
        passed = {
            "win_rate": high_win,
            "profit": high_profit,
            "either": high_win or high_profit,
            "both": high_win and high_profit,
        }[self.mode]
        if not passed:
            return "勝率・利益率が基準未満"
        if stats.t_stat < self.required_t(num_candidates):
            return "偶然と区別できない"
        return ""


@dataclass(frozen=True)
class Verdict:
    """1戦略・1区間の採否と、その根拠になった過去成績。"""

    strategy: str
    stats: TradeStats
    reject_reason: str

    @property
    def adopted(self) -> bool:
        return not self.reject_reason


def select(returns_by_strategy: dict[str, Sequence[float]], rule: SelectionRule) -> list[Verdict]:
    """過去の損益率から各戦略の採否を決める。採用が先・t 値の高い順に並べて返す。"""
    n = len(returns_by_strategy)
    verdicts = []
    for name, returns in returns_by_strategy.items():
        stats = trade_stats(returns)
        verdicts.append(Verdict(name, stats, rule.reject_reason(stats, n)))
    return sorted(verdicts, key=lambda v: (not v.adopted, -v.stats.t_stat))


# --------------------------------------------------------------------------- #
# ウォークフォワード実行
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class EnsembleWindow:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    verdicts: list[Verdict]

    @property
    def adopted(self) -> list[str]:
        return [v.strategy for v in self.verdicts if v.adopted]


@dataclass
class EnsembleReport:
    windows: list[EnsembleWindow]
    selected: PortfolioResult       # 採用した戦略だけを売買した口座（未知区間のみ）
    unfiltered: PortfolioResult     # 比較用：同じ期間に全戦略を売買した口座
    adopted_oos: TradeStats         # 未知区間のシャドー成績：採用した戦略の取引
    rejected_oos: TradeStats        # 未知区間のシャドー成績：見送った戦略の取引
    oos_by_strategy: dict[str, TradeStats] = field(default_factory=dict)


def shadow_trades(df: pd.DataFrame, strategies: Sequence[Strategy],
                  config: BacktestConfig) -> dict[str, list[Trade]]:
    """各戦略を独立に全期間走らせた取引記録（紙上運用）。

    指標は過去のバーしか見ないので、全期間を一度に回しても採否判定に未来は混ざらない。
    """
    shadow = replace(config, initial_cash=_SHADOW_CASH, lot_size=1, retreat_drawdown=None)
    return {s.name: run_backtest(df, s.params, shadow).trades for s in strategies}


def _entered_and_closed_within(trades: list[Trade], start: pd.Timestamp, end: pd.Timestamp,
                               tz: str | None) -> list[Trade]:
    """start〜end（両端の立会日を含む）の中で始まり、終わった取引だけを返す。"""
    if not trades:
        return []
    entry = _session_key(pd.DatetimeIndex([t.entry_time for t in trades]), tz)
    exit_ = _session_key(pd.DatetimeIndex([t.exit_time for t in trades]), tz)
    keep = (entry >= start) & (exit_ <= end)
    return [t for t, k in zip(trades, keep) if k]


def run_ensemble(
    df: pd.DataFrame,
    strategies: Sequence[Strategy],
    *,
    config: BacktestConfig | None = None,
    rule: SelectionRule | None = None,
    train_days: int = 40,
    test_days: int = 10,
    max_positions: int = 2,
) -> EnsembleReport:
    """「過去で選別 → 未知区間で同時売買」を区間をずらしながら繰り返す。"""
    if train_days < 1 or test_days < 1:
        raise ValueError("train_days と test_days は1以上にしてください")
    check_unique_names(strategies)
    config = config or BacktestConfig()
    rule = rule or SelectionRule()

    keys = _session_key(df.index, config.session_tz)
    days = sorted(keys.unique())
    if len(days) < train_days + test_days:
        raise ValueError(f"データが {len(days)} 日分しかありません"
                         f"（最低 {train_days + test_days} 日必要）")

    shadow = shadow_trades(df, strategies, config)
    windows: list[EnsembleWindow] = []
    active: dict[pd.Timestamp, list[str]] = {}
    adopted_returns: list[float] = []
    rejected_returns: list[float] = []
    oos_returns: dict[str, list[float]] = {s.name: [] for s in strategies}

    def _returns(name: str, start, end) -> list[float]:
        return round_trip_returns(
            _entered_and_closed_within(shadow[name], start, end, config.session_tz))

    for i in range(train_days, len(days) - test_days + 1, test_days):
        test = days[i:i + test_days]
        train_start, train_end = days[i - train_days], days[i - 1]
        verdicts = select({s.name: _returns(s.name, train_start, train_end)
                           for s in strategies}, rule)
        window = EnsembleWindow(train_start, train_end, test[0], test[-1], verdicts)
        windows.append(window)
        active.update({day: window.adopted for day in test})
        for v in verdicts:
            oos = _returns(v.strategy, test[0], test[-1])
            oos_returns[v.strategy].extend(oos)
            (adopted_returns if v.adopted else rejected_returns).extend(oos)

    everything = [s.name for s in strategies]
    in_test = (keys >= windows[0].test_start) & (keys <= windows[-1].test_end)

    def _account(active_by_day) -> PortfolioResult:
        # 指標のウォームアップのため全期間を渡し、成績は未知区間だけで集計する
        res = run_portfolio(df, strategies, config, max_positions=max_positions,
                            active=active_by_day)
        res.equity_curve = res.equity_curve[in_test]
        res.metrics = _compute_metrics(res.trades, res.equity_curve, config)
        return res

    return EnsembleReport(
        windows=windows,
        selected=_account(active),
        unfiltered=_account({day: everything for day in active}),
        adopted_oos=trade_stats(adopted_returns),
        rejected_oos=trade_stats(rejected_returns),
        oos_by_strategy={name: trade_stats(r) for name, r in oos_returns.items()},
    )
