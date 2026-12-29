"""指標計算（エンジン非依存）。

pandas / numpy のみで実装し、外部Cライブラリへの依存をなくしている。
高速化・網羅性が必要になったら、各関数の中身を pandas-ta / TA-Lib 呼び出しに
差し替えればよい（入出力の形は変えないこと）。

入力 DataFrame に期待するカラム: open, high, low, close, volume
インデックスは時刻（分足）を想定。VWAP と当日高値は「日付ごと」に集計する。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

OHLCV_COLUMNS = ("open", "high", "low", "close", "volume")


def _require_columns(df: pd.DataFrame) -> None:
    missing = [c for c in OHLCV_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"必要なカラムがありません: {missing}")


def sma(series: pd.Series, period: int) -> pd.Series:
    """単純移動平均。"""
    return series.rolling(window=period, min_periods=period).mean()


def atr(df: pd.DataFrame, period: int) -> pd.Series:
    """Average True Range（Wilder の平滑化）。"""
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    # Wilder の平滑化 = alpha 1/period の EMA
    return true_range.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def _session_key(index: pd.DatetimeIndex, tz: str | None = None) -> pd.Index:
    """立会日ごとのグループキー（VWAP / 当日高値 / バー連番の日次リセット用）。

    tz を指定し、かつ index が tz-aware の場合は、その取引所タイムゾーンに変換してから
    日付を取る（例：UTC で来る米国株データを America/New_York の取引日で区切る）。
    index が naive の場合は既に取引所ローカル時刻とみなし、そのまま日付化する。
    """
    if tz is not None and index.tz is not None:
        index = index.tz_convert(tz)
    return pd.Index(index.normalize())


def vwap_intraday(df: pd.DataFrame, tz: str | None = None) -> pd.Series:
    """当日始まりからの出来高加重平均価格（立会日ごとに毎朝リセット）。"""
    typical = (df["high"] + df["low"] + df["close"]) / 3.0
    key = _session_key(df.index, tz)
    pv = (typical * df["volume"]).groupby(key).cumsum()
    vol = df["volume"].groupby(key).cumsum()
    return pv / vol.replace(0, np.nan)


def day_high_so_far(df: pd.DataFrame, tz: str | None = None) -> pd.Series:
    """当日寄り付きからその時点までの高値（立会日ごとにリセット）。"""
    key = _session_key(df.index, tz)
    return df["high"].groupby(key).cummax()


def bar_index_intraday(df: pd.DataFrame, tz: str | None = None) -> pd.Series:
    """当日の寄り付きを0としたバー連番。引け前の強制クローズ判定に使う。"""
    key = _session_key(df.index, tz)
    return df.groupby(key).cumcount()


def rsi(close: pd.Series, period: int) -> pd.Series:
    """RSI（Wilder の平滑化）。値動きがまったくない区間は中立の50とする。"""
    change = close.diff()
    smooth = dict(alpha=1.0 / period, adjust=False, min_periods=period)
    gain = change.clip(lower=0).ewm(**smooth).mean()
    loss = (-change).clip(lower=0).ewm(**smooth).mean()
    total = gain + loss
    return (100.0 * gain / total.where(total > 0)).where(total != 0, 50.0)


def opening_range_high(df: pd.DataFrame, bars: int, tz: str | None = None) -> pd.Series:
    """寄り付き bars 本の高値。レンジが確定するまで（bars 本未満）は NaN。"""
    key = _session_key(df.index, tz)
    index = bar_index_intraday(df, tz)
    high = df["high"].where(index < bars).groupby(key).cummax().groupby(key).ffill()
    return high.where(index >= bars)


def previous_day_close(df: pd.DataFrame, tz: str | None = None) -> pd.Series:
    """前立会日の最終終値（初日は NaN）。"""
    key = _session_key(df.index, tz)
    last = df["close"].groupby(key).last().shift(1)
    return pd.Series(last.reindex(key).to_numpy(), index=df.index)


def compute_indicators(df: pd.DataFrame, params, *, session_tz: str | None = None) -> pd.DataFrame:
    """全指標を計算して列を追加した新しい DataFrame を返す。

    params は core.types.StrategyParams を想定（期間パラメータのみ参照）。
    session_tz を渡すと、VWAP/当日高値/バー連番の日次リセットをその取引所TZの取引日で行う
    （米国株なら "America/New_York"。tz-aware なデータでのみ効く）。
    戻り値の列: sma_fast, sma_slow, prev_sma_fast, prev_sma_slow,
                atr, vwap, volume_avg, day_high, bar_index,
                prev_close, day_open, prev_day_close, opening_range_high, rsi, prev_rsi
    """
    _require_columns(df)
    out = df.copy()

    out["sma_fast"] = sma(out["close"], params.fast_period)
    out["sma_slow"] = sma(out["close"], params.slow_period)
    out["prev_sma_fast"] = out["sma_fast"].shift(1)
    out["prev_sma_slow"] = out["sma_slow"].shift(1)

    out["atr"] = atr(out, params.atr_period)
    out["vwap"] = vwap_intraday(out, session_tz)
    out["volume_avg"] = sma(out["volume"], params.volume_avg_period)
    out["day_high"] = day_high_so_far(out, session_tz)
    out["bar_index"] = bar_index_intraday(out, session_tz)

    key = _session_key(out.index, session_tz)
    out["prev_close"] = out["close"].groupby(key).shift(1)
    out["day_open"] = out["open"].groupby(key).transform("first")
    out["prev_day_close"] = previous_day_close(out, session_tz)
    out["opening_range_high"] = opening_range_high(out, params.opening_range_bars, session_tz)
    out["rsi"] = rsi(out["close"], params.rsi_period)
    out["prev_rsi"] = out["rsi"].shift(1)

    return out
