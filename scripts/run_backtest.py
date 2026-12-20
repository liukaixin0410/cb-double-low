#!/usr/bin/env python3
"""回测入口：三套口径（组合 / 低价增强单跑 / 改良双低单跑）。

回测前强制读取 P0 go/no-go 结论；未通过则拒绝运行，除非显式 --ignore-gate。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from cbquant.backtest.engine import BacktestConfig, BacktestEngine  # noqa: E402
from cbquant.backtest.metrics import excess_return  # noqa: E402
from cbquant.data.store import ParquetStore  # noqa: E402
from cbquant.factor.engine import build_factor_panel  # noqa: E402


def check_gate(out_dir: Path, ignore: bool) -> dict:
    gate_file = out_dir / "p0_coverage.json"
    if not gate_file.exists():
        if ignore:
            return {"go": None, "note": "未找到 P0 报告，按 --ignore-gate 继续"}
        raise SystemExit("未找到 reports/p0_coverage.json，先运行 scripts/coverage_report.py")
    report = json.loads(gate_file.read_text(encoding="utf-8"))
    if not report.get("go") and not ignore:
        raise SystemExit("P0 go/no-go 未通过，拒绝进入回测（PRD 3.3 硬门槛）")
    return report


def run_one(name: str, panel: pd.DataFrame, events: pd.DataFrame, weights: dict,
            config: BacktestConfig) -> dict:
    cfg = BacktestConfig(**{**config.__dict__, "strategy_weights": weights})
    result = BacktestEngine(panel, events, cfg).run()

    out = Path("reports") / name
    out.mkdir(parents=True, exist_ok=True)
    result.equity.to_csv(out / "equity.csv", index=False)
    result.trades.to_csv(out / "trades.csv", index=False)
    result.holdings.to_csv(out / "holdings.csv", index=False)
    (out / "skipped.json").write_text(json.dumps(result.skipped, ensure_ascii=False, indent=2,
                                                default=str), encoding="utf-8")

    return {
        "name": name,
        "performance": result.performance,
        "trades": result.trades,
        "equity": result.equity,
        "skipped": result.skipped,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--rebalance", type=int, default=14)
    parser.add_argument("--ignore-gate", action="store_true")
    parser.add_argument("--out-dir", default="reports")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    gate = check_gate(out_dir, args.ignore_gate)

    store = ParquetStore()
    print("构建因子面板…")
    panel = build_factor_panel(store, start=args.start, end=args.end)
    panel.to_parquet("data/parquet/factor_daily.parquet", index=False)
    print(f"因子面板 {len(panel)} 行，{panel['cb_code'].nunique()} 只，"
          f"{panel['trade_date'].min().date()} ~ {panel['trade_date'].max().date()}")

    events = store.read("cb_event")

    base_cfg = BacktestConfig(rebalance_days=args.rebalance)
    runs = [
        ("portfolio", {"low_price": 0.45, "double_low": 0.45}, "组合（45%/45%/10%现金）"),
        ("low_price_only", {"low_price": 0.90, "double_low": 0.0}, "低价增强单跑"),
        ("double_low_only", {"low_price": 0.0, "double_low": 0.90}, "改良双低单跑"),
    ]

    results = []
    for name, weights, label in runs:
        res = run_one(name, panel, events, weights, base_cfg)
        results.append((name, label, res))

    # 与中证转债指数对比
    bench = store.read("index_daily")[["trade_date", "close"]]

    lines = [
        "# 可转债量化策略 · 回测报告",
        "",
        f"- 回测区间：{panel['trade_date'].min().date()} ~ {panel['trade_date'].max().date()}",
        f"- 初始资金：{base_cfg.initial_cash:,.0f} 元；调仓周期：{args.rebalance} 个交易日",
        f"- 成本假设：佣金 {base_cfg.commission_rate:.3%}、滑点 {base_cfg.slippage_bps}bp、"
        f"单笔不超过当日成交额 {base_cfg.max_participation:.0%}",
        f"- P0 门槛：{'通过' if gate.get('go') else '未通过（已忽略）' if args.ignore_gate else '未通过'}",
        "",
        "## 绩效汇总",
        "",
        "| 口径 | 累计收益 | 年化 | 最大回撤 | 夏普 | 胜率 | 交易笔数 | 单券贡献占比 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, label, res in results:
        p = res["performance"]
        lines.append(
            f"| {label} | {p.total_return:.2%} | {p.annual_return:.2%} | {p.max_drawdown:.2%} | "
            f"{p.sharpe:.2f} | {p.win_rate:.1%} | {p.trade_count} | {p.top_contribution_share:.1%} |"
        )

    lines += ["", "## 基准对比", ""]
    for name, label, res in results:
        ex = excess_return(res["equity"], bench)
        if len(ex):
            lines.append(
                f"- {label}：相对中证转债指数日均超额 {ex.mean():.4%}，"
                f"胜率 {(ex > 0).mean():.1%}，累计超额 {(1 + ex).prod() - 1:.2%}"
            )

    lines += ["", "## 年度收益", "",
              f"（2026 年为部分年度，数据截至 {panel['trade_date'].max().date()}）", ""]
    header = "| 口径 | " + " | ".join(str(y) for y in range(2018, 2027)) + " |"
    lines += [header, "|" + "---|" * 9]
    for name, label, res in results:
        eq = res["equity"].set_index("trade_date")["equity"]
        series = pd.concat([pd.Series([base_cfg.initial_cash],
                                      index=[eq.index.min() - pd.Timedelta(days=1)]), eq]).sort_index()
        yearly = series.resample("YE").last()
        base = yearly.shift(1)
        base.iloc[0] = base_cfg.initial_cash
        yearly_ret = yearly / base - 1
        cells = []
        for y in range(2018, 2027):
            v = yearly_ret.get(pd.Timestamp(f"{y}-12-31"), float("nan"))
            cells.append("—" if pd.isna(v) else f"{v:.1%}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    lines += ["", "## 合格标准判定（PRD 第 10 节）", ""]
    for name, label, res in results:
        p = res["performance"]
        reasons = []
        if p.annual_return < 0.15:
            reasons.append(f"年化 {p.annual_return:.2%} 未达 15%")
        if p.max_drawdown < -0.15:
            reasons.append(f"回撤 {p.max_drawdown:.2%} 超过 15%")
        if p.sharpe < 1:
            reasons.append(f"夏普 {p.sharpe:.2f} 低于 1")
        grade = "A级（进入组合候选）" if not reasons else "B级（需优化，不实盘）"
        if p.max_drawdown < -0.20 or p.annual_return < 0.08:
            grade = "C级（淘汰或重设计）"
        detail = "；".join(reasons) if reasons else "全部条件满足"
        lines.append(f"- {label}：**{grade}** —— {detail}")

    lines += ["", "## 数据与口径说明", ""]
    lines += [
        "- 成交额为「成交量 × 收盘价」估算值，流动性门槛与冲击成本基于该近似值。",
        "- 历史评级序列不可得，评级维度不参与回测；低价增强的信用筛选降级为正股数据缺失即不通过。",
        "- 强赎券在最后交易日前 5 个交易日强制退出；未及时退出的按最后收盘价结算。",
        "- 财务质量、到期收益率因子未接入数据，评分体系中的对应分项计 0 并在下方披露。",
        "",
        "## 尚未完成（不能当作已验证）",
        "",
        "1. 当前结果为全样本回测，尚未做训练/验证/样本外三段划分，存在参数选择偏差风险。",
        "2. 参数敏感性网格（双低阈值、调仓周期、持仓数量、单券仓位）尚未运行。",
        "3. 100 分评分体系与简单排序的对比实验尚未运行。",
        "4. 信用筛选（ST 状态、财务质量、评级变动）未接入，是本版本最大的风险敞口。",
        "5. 组合层约束（单券 10%、单一发行人 10%、单策略 60% 上限）尚未显式建模。",
    ]
    (out_dir / "backtest_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "backtest_metrics.json").write_text(
        json.dumps({name: res["performance"].as_dict() for name, _, res in results},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
