#!/usr/bin/env python3
"""P0 数据覆盖测试与 go/no-go 判定。

判定规则（PRD 3.3）：
- P0-1 历史评级序列：免费源不可得 → 按降级方案处理，不阻断回测
- P0-2 退市名单与行情：缺失则 NO-GO
- P0-3 强赎事件日期：缺失则 NO-GO

同时做一次跨源校验：腾讯收盘价 vs 东财估值序列收盘价。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cbquant.data.store import ParquetStore  # noqa: E402

# 判定阈值（研究假设，非既成标准）
DELIST_END_TOLERANCE_DAYS = 45    # 非强赎券允许的摘牌日与末根K线间隔
P0_2_PASS_RATIO = 0.95            # 退市券生命周期覆盖率达标比例
P0_3_PASS_RATIO = 0.95
PRICE_CROSS_CHECK_TOLERANCE = 0.01  # 两源收盘价相对偏差容忍度
PRICE_CROSS_CHECK_PASS_RATIO = 0.95


def p0_2_delisted(basic: pd.DataFrame, daily: pd.DataFrame, events: pd.DataFrame) -> dict:
    """退市券名单与行情：按「生命周期覆盖率」判定，而非简单看摘牌日间隔。

    强赎券最后交易日早于摘牌日 7~15 天是正常现象；违约券停牌到摘牌更是长达数月。
    因此判定口径为：
    1) 退市券是否都有行情
    2) 行情是否覆盖其上市到「最后交易日」的绝大部分交易日
    3) 强赎券的最后一根 K 线是否等于公告披露的最后交易日
    """
    calendar = pd.Index(sorted(daily["trade_date"].unique()))
    call_last = (
        events[events["event_type"] == "call_last_trade_date"]
        .groupby("cb_code")["event_date"].max()
    )

    scope = basic[basic["delist_date"].notna() & (basic["list_date"] >= "2014-01-01")]
    bars = daily.groupby("cb_code").agg(first_bar=("trade_date", "min"),
                                       last_bar=("trade_date", "max"),
                                       bars=("trade_date", "count"))
    merged = scope.merge(bars, left_on="cb_code", right_index=True, how="left")

    expected_end = merged["cb_code"].map(call_last)
    merged["expected_end"] = expected_end.fillna(merged["delist_date"])
    merged["expected_days"] = [
        int(((calendar >= start) & (calendar <= end)).sum()) if pd.notna(start) and pd.notna(end) else 0
        for start, end in zip(merged["list_date"], merged["expected_end"])
    ]
    merged["coverage"] = np.where(merged["expected_days"] > 0,
                                  merged["bars"].fillna(0) / merged["expected_days"], np.nan)

    merged["tail_ok"] = np.where(
        expected_end.notna(),
        (merged["last_bar"] - expected_end).dt.days.abs().fillna(99) <= 2,
        (merged["delist_date"] - merged["last_bar"]).dt.days.between(0, 45),
    )

    has_bars = merged["bars"].notna()
    coverage_ok = merged["coverage"] >= 0.90
    ok = has_bars & coverage_ok & merged["tail_ok"]

    no_bars = merged[~has_bars]["cb_code"].tolist()
    low_cov = merged[has_bars & ~coverage_ok].sort_values("coverage")
    tail_bad = merged[has_bars & coverage_ok & ~merged["tail_ok"]]

    ratio = float(ok.mean()) if len(merged) else 0.0
    median_cov = float(merged["coverage"].median()) if has_bars.any() else 0.0
    return {
        "checked": int(len(merged)),
        "ok": int(ok.sum()),
        "ratio": round(ratio, 4),
        "median_coverage": round(median_cov, 4),
        "no_bars": no_bars[:20],
        "no_bars_count": len(no_bars),
        "low_coverage": [
            {"cb_code": r.cb_code, "cb_name": r.cb_name, "coverage": round(float(r.coverage), 3)}
            for r in low_cov.head(20).itertuples()
        ],
        "low_coverage_count": int(len(low_cov)),
        "tail_mismatch_count": int(len(tail_bad)),
        "passed": ratio >= P0_2_PASS_RATIO and median_cov >= 0.95,
    }


def p0_3_call_events(basic: pd.DataFrame, events: pd.DataFrame) -> dict:
    """强赎/赎回事件日期完整性。

    分两层核对：
    1) 已识别为强赎的券，是否都有公告日与最后交易日
    2) 全部退市券中，赎回/到期事件类型是否能被识别（不能识别就只能按最后收盘价结算）
    """
    call_ann = events[events["event_type"] == "call_announce"]
    call_codes = set(call_ann["cb_code"])
    last_trade = events[events["event_type"] == "call_last_trade_date"]
    last_trade_codes = set(last_trade["cb_code"])

    redemption_types = {"call_announce", "call_result", "redemption_notice", "maturity_payment"}
    redemption_codes = set(events[events["event_type"].isin(redemption_types)]["cb_code"])

    scope = basic[
        basic["delist_date"].notna()
        & (basic["list_date"] >= "2014-01-01")
        & ~basic["cb_code"].astype(str).str.startswith("404")
    ]
    covered = scope["cb_code"].isin(redemption_codes)
    redemption_ratio = float(covered.mean()) if len(scope) else 0.0

    call_ratio = len(call_codes & last_trade_codes) / len(call_codes) if call_codes else 0.0

    delisted = basic.set_index("cb_code")["delist_date"]
    cross = last_trade.set_index("cb_code")["event_date"].to_frame("last_trade_date").join(delisted, how="left")
    cross["consistent"] = cross["delist_date"] >= cross["last_trade_date"]
    consistency = float(cross["consistent"].mean()) if len(cross) else 0.0

    return {
        "call_announce_count": len(call_codes),
        "with_last_trade_date": len(call_codes & last_trade_codes),
        "call_ratio": round(call_ratio, 4),
        "delisted_scope": int(len(scope)),
        "redemption_covered": int(covered.sum()),
        "redemption_ratio": round(redemption_ratio, 4),
        "delist_consistency": round(consistency, 4),
        "uncovered": scope[~covered]["cb_code"].tolist()[:20],
        "uncovered_count": int((~covered).sum()),
        "passed": call_ratio >= P0_3_PASS_RATIO and redemption_ratio >= P0_3_PASS_RATIO,
    }


def p0_1_rating(basic: pd.DataFrame) -> dict:
    return {
        "rating_available": "仅当前评级，无历史评级变动序列",
        "degradation": "低价增强的信用筛选改用「正股ST状态 + 财务指标」，评级维度标注为不可回测",
        "passed_as_is": False,
        "blocking": False,  # 按 PRD 3.3 降级方案不阻断
    }


def cross_source_price(basic: pd.DataFrame, daily: pd.DataFrame, valuation: pd.DataFrame,
                       sample: int = 30, seed: int = 20261220) -> dict:
    codes = sorted(set(daily["cb_code"]) & set(valuation["cb_code"]))
    if not codes:
        return {"passed": False, "note": "无可比样本"}
    rng = np.random.default_rng(seed)
    picked = rng.choice(codes, size=min(sample, len(codes)), replace=False)

    rows = []
    for code in picked:
        a = daily[daily["cb_code"] == code][["trade_date", "close"]].rename(columns={"close": "tencent"})
        b = valuation[valuation["cb_code"] == code][["trade_date", "close"]].rename(columns={"close": "eastmoney"})
        m = a.merge(b, on="trade_date", how="inner").dropna()
        if m.empty:
            continue
        m["rel_diff"] = (m["tencent"] - m["eastmoney"]).abs() / m["eastmoney"].replace(0, np.nan)
        rows.append(
            {
                "cb_code": code,
                "overlap_days": len(m),
                "median_rel_diff": float(m["rel_diff"].median()),
                "p95_rel_diff": float(m["rel_diff"].quantile(0.95)),
            }
        )
    if not rows:
        return {"passed": False, "note": "无重叠交易日"}
    df = pd.DataFrame(rows)
    overall = float(df["median_rel_diff"].median())
    within = float((df["median_rel_diff"] <= PRICE_CROSS_CHECK_TOLERANCE).mean())
    return {
        "sampled": len(df),
        "median_rel_diff": round(overall, 6),
        "p95_rel_diff": round(float(df["p95_rel_diff"].max()), 6),
        "codes_within_tolerance": round(within, 4),
        "passed": within >= PRICE_CROSS_CHECK_PASS_RATIO,
    }


def core_quality(daily: pd.DataFrame, valuation: pd.DataFrame, stock: pd.DataFrame | None) -> dict:
    days = daily["trade_date"].nunique()
    val_ratio = len(valuation) / len(daily) if len(daily) else 0.0
    premium_cov = float(valuation["conversion_premium"].notna().mean()) if len(valuation) else 0.0
    cp_cov = float(valuation["conversion_price"].notna().mean()) if len(valuation) else 0.0
    return {
        "cb_daily_rows": int(len(daily)),
        "cb_daily_codes": int(daily["cb_code"].nunique()),
        "cb_daily_days": int(days),
        "date_range": [str(daily["trade_date"].min().date()), str(daily["trade_date"].max().date())],
        "valuation_rows": int(len(valuation)),
        "valuation_to_daily_ratio": round(val_ratio, 4),
        "premium_coverage": round(premium_cov, 4),
        "conversion_price_coverage": round(cp_cov, 4),
        "stock_rows": int(len(stock)) if stock is not None else None,
    }


def render_markdown(report: dict) -> str:
    p0_1, p0_2, p0_3 = report["p0_1"], report["p0_2"], report["p0_3"]
    q = report["core"]
    cross = report["cross_check"]

    verdict = "GO（可进入回测；评级维度按降级方案处理）" if report["go"] else "NO-GO（暂停回测）"

    lines = [
        "# 可转债量化系统 · P0 数据覆盖测试报告",
        "",
        f"- 生成时间：{report['generated_at']}",
        f"- 数据版本：{report['version']}",
        f"- 判定结论：**{verdict}**",
        "",
        "## 一、三项 P0 数据",
        "",
        "### P0-1 历史评级序列",
        "",
        f"- 当前可得：{p0_1['rating_available']}",
        f"- 降级方案：{p0_1['degradation']}",
        f"- 是否阻断回测：{'是' if p0_1['blocking'] else '否（已降级）'}",
        "",
        "### P0-2 退市券名单与历史行情",
        "",
        f"- 核对范围：2014 年后退市的 {p0_2['checked']} 只券，通过 {p0_2['ok']} 只，通过率 {p0_2['ratio']:.2%}",
        f"- 行情覆盖率中位数：{p0_2['median_coverage']:.2%}（上市日至最后交易日的交易日口径）",
        f"- 无任何行情：{p0_2['no_bars_count']} 只 {p0_2['no_bars'][:8] if p0_2['no_bars_count'] else ''}",
        f"- 覆盖率低于 90%：{p0_2['low_coverage_count']} 只",
    ]
    for item in p0_2["low_coverage"][:8]:
        lines.append(f"  - {item['cb_code']} {item['cb_name']}：{item['coverage']:.1%}")
    lines += [
        f"- 尾部日期不匹配：{p0_2['tail_mismatch_count']} 只",
        f"- 判定：{'通过' if p0_2['passed'] else '不通过'}（通过率阈值 {P0_2_PASS_RATIO:.0%}，覆盖率中位阈值 95%）",
        "",
        "### P0-3 强赎事件日期",
        "",
        f"- 强赎公告券数：{p0_3.get('call_announce_count', 0)}，"
        f"同时具备最后交易日 {p0_3.get('with_last_trade_date', 0)}"
        f"（{p0_3.get('call_ratio', 0):.2%}）",
        f"- 退市券中可识别赎回/到期事件：{p0_3.get('redemption_covered', 0)}/{p0_3.get('delisted_scope', 0)}"
        f"（{p0_3.get('redemption_ratio', 0):.2%}）",
        f"- 未能识别事件的退市券：{p0_3.get('uncovered_count', 0)} 只，"
        "回测中只能按最后收盘价结算，不做提前退出",
        f"- 与摘牌日一致性：{p0_3.get('delist_consistency', 0):.2%}",
        f"- 判定：{'通过' if p0_3['passed'] else '不通过'}（两项阈值均 {P0_3_PASS_RATIO:.0%}）",
        "",
        "## 二、核心数据质量",
        "",
        f"- 转债日线：{q['cb_daily_rows']} 行 / {q['cb_daily_codes']} 只 / {q['cb_daily_days']} 个交易日，"
        f"区间 {q['date_range'][0]} ~ {q['date_range'][1]}",
        f"- 估值序列：{q['valuation_rows']} 行，相对日线覆盖率 {q['valuation_to_daily_ratio']:.2%}",
        f"- 转股溢价率非空率：{q['premium_coverage']:.2%}",
        f"- 历史转股价非空率：{q['conversion_price_coverage']:.2%}",
        f"- 正股日线：{q['stock_rows']} 行",
        "",
        "## 三、跨源校验（腾讯收盘价 vs 东财估值序列）",
        "",
        f"- 抽样 {cross.get('sampled', 0)} 只，中位相对偏差 {cross.get('median_rel_diff', 0):.4%}，"
        f"最大 P95 偏差 {cross.get('p95_rel_diff', 0):.4%}",
        f"- 偏差在 {PRICE_CROSS_CHECK_TOLERANCE:.0%} 以内的券占比：{cross.get('codes_within_tolerance', 0):.2%}",
        f"- 判定：{'通过' if cross.get('passed') else '不通过'}",
        "",
        "## 四、已知缺口（必须显式记录）",
        "",
        "1. 历史评级变动序列不可得，评级维度不参与历史回测。",
        "2. 成交额由「成交量 × 收盘价 × 单位换算」估算，非交易所原始成交额，流动性筛选使用该近似值。",
        "3. 强赎事件的最后交易日由实际最后一根 K 线反推；该日期在强赎公告中已公开，可用日取强赎公告日。",
        "4. 事件日期仅来自公告标题，未解析 PDF 正文；标题无法定位的日期留空。",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="reports")
    args = parser.parse_args()

    store = ParquetStore()
    basic = store.read("cb_basic")
    daily = store.read("cb_daily")
    valuation = store.read("cb_valuation")
    events = store.read("cb_event")
    stock = store.read("stock_daily") if store.exists("stock_daily") else None

    p0_1 = p0_1_rating(basic)
    p0_2 = p0_2_delisted(basic, daily, events)
    p0_3 = p0_3_call_events(basic, events)
    core = core_quality(daily, valuation, stock)
    cross = cross_source_price(basic, daily, valuation)

    go = bool(p0_2["passed"] and p0_3["passed"])

    report = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "version": store.manifest().get("tables", {}).get("cb_daily", {}).get("version", "unknown"),
        "p0_1": p0_1,
        "p0_2": p0_2,
        "p0_3": p0_3,
        "core": core,
        "cross_check": cross,
        "go": go,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "p0_coverage.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md = render_markdown(report)
    (out_dir / "p0_coverage.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"\n报告已写入 {out_dir/'p0_coverage.md'}")
    return 0 if go else 2


if __name__ == "__main__":
    raise SystemExit(main())
