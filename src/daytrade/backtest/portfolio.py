"""1つの口座で複数戦略を同時に走らせるバックテスト。

run_backtest() の複数戦略版。約定モデル・株数計算・手数料は同じで、違いは次の3点だけ:
- 余力は全戦略で共有する。1戦略が使えるのは「評価額 ÷ max_positions」まで
  （損失許容額もこの枠に対する割合なので、同時に全部負けても口座の risk_fraction 程度に収まる）。
- 同時保有は max_positions まで。同じバーで競合したら、先に並べた戦略を優先する。
- active で「その日に新規エントリーしてよい戦略」を日ごとに切り替えられる。
  外れた戦略の保有中ポジションは、決済ルールどおりに閉じる。

戦略1つ・max_positions=1 なら run_backtest() と同じ結果になる（テストで確認）。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import pandas as pd

from daytrade.backtest.engine import BacktestConfig, Trade, _compute_metrics, _exit_reason
from daytrade.core.indicators import _session_key, compute_indicators
from daytrade.core.risk import position_size, retreat_triggered
from daytrade.core.signals import _row_to_features, decide, open_position, update_trailing_stop
from daytrade.core.strategies import Strategy
from daytrade.core.types import Action, PositionState


@dataclass
class PortfolioTrade(Trade):
    """どの戦略の取引かを添えたトレード記録。"""

    strategy: str = ""


@dataclass
class PortfolioResult:
    trades: list[PortfolioTrade]
    equity_curve: pd.Series
    skipped_full: int = 0          # 同時保有の上限で見送ったシグナル数
    skipped_unaffordable: int = 0  # 枠内で最低注文単位を買えず見送ったシグナル数
    metrics: dict = field(default_factory=dict)


@dataclass
class _Slot:
    """戦略1つぶんの保有状態。"""

    strategy: Strategy
    rows: list[dict]
    position: PositionState = field(default_factory=PositionState)
    shares: int = 0
    entry_time: pd.Timestamp | None = None


def check_unique_names(strategies: Sequence[Strategy]) -> None:
    names = [s.name for s in strategies]
    if len(set(names)) != len(names):
        raise ValueError(f"戦略名が重複しています: {names}")


def run_portfolio(
    df: pd.DataFrame,
    strategies: Sequence[Strategy],
    config: BacktestConfig | None = None,
    *,
    max_positions: int = 2,
    active: Mapping[pd.Timestamp, Sequence[str]] | None = None,
) -> PortfolioResult:
    """複数戦略を1口座で同時に回す。

    active: 立会日（0時の Timestamp）→ 新規エントリーを許す戦略名（優先順）。
            載っていない日は新規エントリーなし。None なら常に全戦略。
    """
    if max_positions < 1:
        raise ValueError("max_positions は1以上にしてください")
    check_unique_names(strategies)
    config = config or BacktestConfig()

    slots = {
        s.name: _Slot(s, compute_indicators(df, s.params, session_tz=config.session_tz)
                      .to_dict("records"))
        for s in strategies
    }
    all_names = tuple(slots)
    days = _session_key(df.index, config.session_tz)
    closes = df["close"].to_numpy()

    cash = config.initial_cash
    halted = False
    result = PortfolioResult(trades=[], equity_curve=pd.Series(dtype=float))
    equity_points: list[float] = []

    def _sell(slot: _Slot, qty: int, close: float, ts, reason: str) -> None:
        nonlocal cash
        price = close * (1.0 - config.slippage_rate)
        proceeds, cost = price * qty, slot.position.entry_price * qty
        cash += proceeds * (1.0 - config.commission_rate)
        pnl = proceeds - cost - (proceeds + cost) * config.commission_rate
        result.trades.append(PortfolioTrade(
            entry_time=slot.entry_time, entry_price=slot.position.entry_price,
            exit_time=ts, exit_price=price, shares=qty, pnl=pnl,
            return_pct=pnl / cost, exit_reason=reason, strategy=slot.strategy.name,
        ))
        slot.shares -= qty

    for i, ts in enumerate(df.index):
        close = float(closes[i])
        equity = cash + close * sum(s.shares for s in slots.values())
        if not halted and retreat_triggered(equity, config.initial_cash, config.retreat_drawdown):
            halted = True

        # 1. 先に決済（空いた枠と余力を、同じバーの新規エントリーに回せるようにする）
        was_open = [name for name, s in slots.items() if s.position.is_open]
        for name in was_open:
            slot = slots[name]
            params, f = slot.strategy.params, _row_to_features(slot.rows[i])
            update_trailing_stop(slot.position, f, params)
            action = Action.EXIT if halted else decide(f, slot.position, params)
            if action == Action.EXIT:
                reason = _exit_reason(f, slot.position, params, retreated=halted)
                _sell(slot, slot.shares, close, ts, reason)
                slot.position = PositionState()
                continue
            if action == Action.SCALE_OUT:
                lots = math.floor(slot.shares * params.scale_out_fraction / config.lot_size)
                qty = int(lots * config.lot_size)
                if 0 < qty < slot.shares:
                    _sell(slot, qty, close, ts, "scale_out")
                slot.position.scaled_out = True
            slot.position.bars_held += 1

        # 2. 新規エントリー（決済したばかりの戦略は同じバーでは入り直さない）
        allowed = () if halted else all_names if active is None else active.get(days[i], ())
        for name in allowed:
            slot = slots[name]
            if name in was_open:
                continue
            params, f = slot.strategy.params, _row_to_features(slot.rows[i])
            if decide(f, slot.position, params) != Action.ENTER_LONG:
                continue
            if sum(s.position.is_open for s in slots.values()) >= max_positions:
                result.skipped_full += 1
                continue
            price = close * (1.0 + config.slippage_rate)
            prospective = open_position(price, f.atr, params)
            equity = cash + close * sum(s.shares for s in slots.values())
            size = position_size(
                min(cash, equity / max_positions), price, prospective.stop_price,
                risk_fraction=config.risk_fraction, lot_size=config.lot_size,
            )
            if size == 0:
                result.skipped_unaffordable += 1
                continue
            cash -= price * size * (1.0 + config.commission_rate)
            slot.position, slot.shares, slot.entry_time = prospective, size, ts

        equity_points.append(cash + close * sum(s.shares for s in slots.values()))

    result.equity_curve = pd.Series(equity_points, index=df.index, name="equity", dtype=float)
    result.metrics = _compute_metrics(result.trades, result.equity_curve, config)
    return result
