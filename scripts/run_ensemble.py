#!/usr/bin/env python3
"""複数戦略の同時展開 → 過去成績で選別 → 未知区間だけで売買・評価。

実行例:
    PYTHONPATH=src python scripts/run_ensemble.py                        # 優位性のない合成データ
    PYTHONPATH=src python scripts/run_ensemble.py --regime mean_revert   # 逆張りが効く合成データ
    PYTHONPATH=src python scripts/run_ensemble.py --select win_rate --min-win-rate 0.6
    PYTHONPATH=src python scripts/run_ensemble.py --alpaca AAPL --from 2025-10-01 --to 2026-09-30
    PYTHONPATH=src python scripts/run_ensemble.py --jquants-minute 7203 --from 2025-10-01 --to 2026-09-30
"""

from __future__ import annotations

import argparse
import sys

from run_demo import INITIAL_CASH, REAL_PARAMS

from daytrade.backtest.engine import BacktestConfig
from daytrade.backtest.ensemble import SELECTION_MODES, EnsembleReport, SelectionRule, run_ensemble
from daytrade.backtest.sample_data import REGIME_DRIFT, make_intraday_ohlcv
from daytrade.core.markets import JAPAN, US
from daytrade.core.strategies import default_strategies


def _load(args):
    """(分足, 市場, 戦略一覧) を返す。引け前クローズの本数は市場・データに合わせる。"""
    if not (args.alpaca or args.jquants_minute):
        df = make_intraday_ohlcv(n_days=args.days, regime=args.regime, seed=args.seed)
        return df, JAPAN, default_strategies(force_close_bar=55, max_hold_bars=20)

    from daytrade.data.intraday import load_intraday

    source, symbol, market = (("alpaca", args.alpaca, US) if args.alpaca
                              else ("jquants", args.jquants_minute, JAPAN))
    df = load_intraday(source, symbol, from_date=args.from_date, to_date=args.to_date,
                       feed=args.feed)
    params = REAL_PARAMS[market.currency]
    return df, market, default_strategies(force_close_bar=params.force_close_bar,
                                          max_hold_bars=params.max_hold_bars)


def _stats_line(label: str, s) -> str:
    if s.num_trades == 0:
        return f"  {label:<24}{0:>6}{'-':>9}{'-':>11}{'-':>8}"
    return (f"  {label:<24}{s.num_trades:>6}{s.win_rate*100:>8.1f}%"
            f"{s.avg_return*100:>10.3f}%{s.profit_factor:>8.2f}")


def _print_report(report: EnsembleReport, strategies, currency: str) -> None:
    print("\n===== 区間ごとの採否（直前の過去成績だけで決定）=====")
    for w in report.windows:
        print(f"{w.train_start.date()}〜{w.train_end.date()} で選別 → "
              f"{w.test_start.date()}〜{w.test_end.date()} で売買: "
              f"{', '.join(w.adopted) or '採用なし（取引しない）'}")

    print("\n===== 最後の区間の採否理由（過去成績）=====")
    for v in report.windows[-1].verdicts:
        s = v.stats
        print(f"  {v.strategy:<24}取引{s.num_trades:>4}  勝率{s.win_rate*100:>5.1f}%  "
              f"期待値{s.avg_return*100:>+7.3f}%  PF{s.profit_factor:>5.2f}  t{s.t_stat:>+5.1f}  "
              f"{'採用' if v.adopted else '見送り: ' + v.reject_reason}")

    header = f"  {'':<24}{'trades':>6}{'win':>9}{'avg':>11}{'PF':>8}"
    print("\n===== 未知区間の成績（1取引あたり・コスト込み・紙上）=====")
    print(header)
    for s in strategies:
        print(_stats_line(s.name, report.oos_by_strategy[s.name]))
    print(_stats_line("[adopted]", report.adopted_oos))
    print(_stats_line("[rejected]", report.rejected_oos))

    print("\n===== 未知区間の口座成績（余力を共有して同時売買）=====")
    for label, res in (("選別あり", report.selected), ("選別なし（全戦略）", report.unfiltered)):
        m = res.metrics
        print(f"  {label}: {m['initial_cash']:,.0f} → {m['final_equity']:,.0f} {currency}"
              f"（{m['total_return']*100:+.2f}%） 取引{m['num_trades']} "
              f"勝率{m['win_rate']*100:.1f}% 最大DD{m['max_drawdown']*100:.1f}% "
              f"平均日利{m['avg_daily_return']*100:+.3f}%")
        if res.skipped_full or res.skipped_unaffordable:
            print(f"    見送り: 同時保有の上限 {res.skipped_full} 件 / "
                  f"最低注文単位を買えない {res.skipped_unaffordable} 件")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="複数戦略の同時展開と選別")
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--alpaca", metavar="SYMBOL", help="米国株の実データ分足（例: AAPL）")
    src.add_argument("--jquants-minute", metavar="CODE", help="日本株の実データ分足（例: 7203）")
    parser.add_argument("--from", dest="from_date", help="実データの開始日 YYYY-MM-DD")
    parser.add_argument("--to", dest="to_date", help="実データの終了日 YYYY-MM-DD")
    parser.add_argument("--feed", choices=["sip", "iex"], default="sip", help="Alpaca のデータソース")
    parser.add_argument("--regime", choices=list(REGIME_DRIFT), default="mixed",
                        help="合成データの相場局面")
    parser.add_argument("--days", type=int, default=120, help="合成データの日数")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train", type=int, default=40, help="選別に使う過去の日数")
    parser.add_argument("--test", type=int, default=10, help="選別結果で売買する日数")
    parser.add_argument("--max-positions", type=int, default=2, help="同時保有の上限")
    parser.add_argument("--select", choices=SELECTION_MODES, default="either",
                        help="勝率で残す / 利益率で残す / どちらか / 両方")
    parser.add_argument("--min-win-rate", type=float, default=0.55)
    parser.add_argument("--min-pf", type=float, default=1.3, help="最低プロフィットファクタ")
    parser.add_argument("--min-trades", type=int, default=20, help="判定に必要な過去の取引数")
    parser.add_argument("--alpha", type=float, default=0.10,
                        help="偶然の採用を許す確率（小さいほど厳しい）")
    args = parser.parse_args(argv)
    real = args.alpaca or args.jquants_minute
    if real and not (args.from_date and args.to_date):
        parser.error("実データには --from と --to が必要です")

    try:
        df, market, strategies = _load(args)
        if df.empty:
            print("データが0件でした。期間・銘柄・契約プランを確認してください。", file=sys.stderr)
            return 1
        report = run_ensemble(
            df, strategies,
            config=BacktestConfig.for_market(market, initial_cash=INITIAL_CASH[market.currency]),
            rule=SelectionRule(mode=args.select, min_trades=args.min_trades,
                               min_win_rate=args.min_win_rate, min_profit_factor=args.min_pf,
                               alpha=args.alpha),
            train_days=args.train, test_days=args.test, max_positions=args.max_positions,
        )
    except (RuntimeError, ValueError) as exc:   # 認証・権限エラー、日数不足、不正な引数
        print(f"[エラー] {exc}", file=sys.stderr)
        return 1

    _print_report(report, strategies, market.currency)
    if not real:
        print("\n※ 合成データでの動作確認。実際の相場で儲かるかどうかは分からない（README 8章）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
