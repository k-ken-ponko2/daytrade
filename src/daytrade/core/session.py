"""バーを1本ずつ受け取って特徴量を更新する部品（エンジン非依存）。

バックテストの基準実装は indicators.compute_indicators() で一括計算するが、
Backtrader / NautilusTrader / ライブは1本ずつしか届かない。両者で定義がずれないよう、
戦略追加で増えた特徴量の逐次計算をここに1つだけ置き、各アダプタから使う
（一括計算との一致は tests/test_strategies.py で確認）。
"""

from __future__ import annotations

from daytrade.core.types import StrategyParams

_NAN = float("nan")


class SessionTracker:
    """prev_close / day_open / prev_day_close / opening_range_high / RSI を逐次更新する。"""

    def __init__(self, params: StrategyParams) -> None:
        self._range_bars = params.opening_range_bars
        self._rsi_period = params.rsi_period
        self._session = None
        self._bar_index = -1
        self._last_close = _NAN       # 直前バーの終値（日をまたぐ）
        self._day_open = _NAN
        self._prev_day_close = _NAN
        self._range_high = float("-inf")
        self._avg_gain = self._avg_loss = 0.0
        self._changes = 0             # RSI のウォームアップ判定用
        self._rsi = _NAN

    def _update_rsi(self, close: float) -> None:
        if self._last_close != self._last_close:  # NaN（最初のバー）
            return
        change = close - self._last_close
        gain, loss = max(change, 0.0), max(-change, 0.0)
        self._changes += 1
        if self._changes == 1:
            self._avg_gain, self._avg_loss = gain, loss
        else:
            self._avg_gain += (gain - self._avg_gain) / self._rsi_period
            self._avg_loss += (loss - self._avg_loss) / self._rsi_period
        if self._changes >= self._rsi_period:
            total = self._avg_gain + self._avg_loss
            self._rsi = 100.0 * self._avg_gain / total if total > 0 else 50.0

    def update(self, open_: float, high: float, close: float, session) -> dict[str, float]:
        """1バーを取り込み、Features にそのまま渡せる辞書を返す。session は立会日の識別子。"""
        if session != self._session:
            self._session = session
            self._bar_index = 0
            self._prev_day_close = self._last_close
            self._day_open = open_
            self._range_high = float("-inf")
            prev_close = _NAN         # 前の足は前日なので使わない
        else:
            self._bar_index += 1
            prev_close = self._last_close

        if self._bar_index < self._range_bars:
            self._range_high = max(self._range_high, high)
        range_done = self._bar_index >= self._range_bars

        prev_rsi = self._rsi
        self._update_rsi(close)
        self._last_close = close
        return {
            "prev_close": prev_close,
            "day_open": self._day_open,
            "prev_day_close": self._prev_day_close,
            "opening_range_high": self._range_high if range_done else _NAN,
            "rsi": self._rsi,
            "prev_rsi": prev_rsi,
        }
