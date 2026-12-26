#!/usr/bin/env python3
"""生成「改良双低」策略操作台网站（单文件 HTML，双击即可打开）。

数据全部来自本地回测仓库与回测结果，不调用任何在线接口：
- data/parquet/factor_daily.parquet  因子面板（PIT）
- data/parquet/cb_basic.parquet      债券基础信息
- data/parquet/cb_valuation.parquet  最新估值
- data/parquet/cb_event.parquet      强赎/退市事件
- reports/double_low_only/*.csv      回测流水、持仓、净值
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cbquant.backtest.metrics import annualize, max_drawdown, sharpe_ratio  # noqa: E402
from cbquant.data.history import select_close_series  # noqa: E402
from cbquant.data.providers.stock_profile import StockProfileProvider  # noqa: E402
from cbquant.strategy.rules import (  # noqa: E402
    credit_risk_reason,
    filter_double_low,
    score_double_low,
)

REPO = Path(__file__).resolve().parent.parent
LITE = os.environ.get("CB_LITE") == "1"
SKIP_STOCK = os.environ.get("CB_SKIP_STOCK") == "1"
DATA_DIR = REPO / ("data/lite" if LITE else "data/parquet")
INITIAL_CASH = 200_000.0
CASH_WEIGHT = 0.10
TOP_N = 10
REBALANCE_DAYS = 14


def load_panel() -> pd.DataFrame:
    return pd.read_parquet(DATA_DIR / "factor_daily.parquet")


def attach_call_flag(panel: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    first_call = (
        events[events["event_type"] == "call_announce"]
        .groupby("cb_code")["available_date"].min()
    )
    panel = panel.copy()
    panel["call_announced"] = panel["cb_code"].map(first_call)
    panel["call_announced"] = panel["call_announced"].notna() & (
        panel["trade_date"] >= panel["call_announced"]
    )
    return panel


def replay_positions(trades: pd.DataFrame) -> pd.DataFrame:
    """按平均成本法重放流水，得到当前持仓与成本（与 holdings.csv 互相校验）。"""
    book: dict[str, dict] = {}
    for _, t in trades.sort_values("trade_date").iterrows():
        code = t["cb_code"]
        pos = book.setdefault(code, {"shares": 0.0, "cost": 0.0, "last_buy": None})
        if t["side"] == "buy":
            pos["shares"] += t["shares"]
            pos["cost"] += t["amount"] + t["fee"]
            pos["last_buy"] = t["trade_date"]
        else:
            if pos["shares"] <= 0:
                continue
            part = pos["cost"] * min(t["shares"], pos["shares"]) / pos["shares"]
            pos["shares"] -= t["shares"]
            pos["cost"] -= part
            if pos["shares"] <= 1e-9:
                book.pop(code, None)
    rows = []
    for code, pos in book.items():
        if pos["shares"] > 0:
            rows.append({
                "cb_code": code,
                "shares": int(pos["shares"]),
                "cost_amount": round(pos["cost"], 2),
                "avg_cost": round(pos["cost"] / pos["shares"], 4),
            })
    return pd.DataFrame(rows)


def main() -> int:
    panel = load_panel()
    events = pd.read_parquet(DATA_DIR / "cb_event.parquet")
    basic = pd.read_parquet(DATA_DIR / "cb_basic.parquet")
    valuation_path = DATA_DIR / "cb_valuation.parquet"
    if not valuation_path.exists():
        valuation_path = REPO / "data/parquet/cb_valuation.parquet"
    valuation = pd.read_parquet(valuation_path)

    panel = attach_call_flag(panel, events)
    last_date = panel["trade_date"].max()
    latest = panel[panel["trade_date"] == last_date].copy()

    # 正股简称：优先用每日刷新的快照（ST 状态最新），发行列表兜底
    stock_name_map = {
        str(c).zfill(6): n for c, n in
        zip(basic["cb_code"].astype(str).str.zfill(6), basic["stock_name"])
    }
    lite_profiles_path = REPO / "data/lite/stock_profiles.json"
    if lite_profiles_path.exists():
        with open(lite_profiles_path, "r", encoding="utf-8") as fh:
            _lite_profiles = json.load(fh)
        for code, prof in _lite_profiles.items():
            name = prof.get("stock_name")
            if name:
                stock_name_map[str(code).zfill(6)] = name

    signal_result = filter_double_low(latest, stock_names=stock_name_map)
    signals = signal_result.signals
    picked_codes = signals["cb_code"].tolist()
    credit_blocked = signal_result.rejected.get("ST或评级低于BBB+", 0)

    trades = pd.read_csv(REPO / "reports/double_low_only/trades.csv",
                         parse_dates=["trade_date"], dtype={"cb_code": str})
    equity = pd.read_csv(REPO / "reports/double_low_only/equity.csv", parse_dates=["trade_date"])

    positions = replay_positions(trades)
    pos_map = positions.set_index("cb_code").to_dict("index") if len(positions) else {}

    # 调仓日历：以回测中最后一次真实买入日为锚，每 14 个交易日一次
    dates = pd.Index(sorted(panel["trade_date"].unique()))
    buy_dates = trades.loc[trades["side"] == "buy", "trade_date"]
    anchor = buy_dates.max() if len(buy_dates) else dates[0]
    last_reb_idx = int(dates.get_indexer([anchor])[0])
    if last_reb_idx < 0:
        last_reb_idx = 0
    last_reb = dates[last_reb_idx]
    if last_reb_idx + REBALANCE_DAYS < len(dates):
        next_reb = dates[last_reb_idx + REBALANCE_DAYS]
        next_reb_estimated = False
    else:
        # 数据只到最近交易日，下一个调仓日按交易日推算（周六日顺延）
        projected = pd.bdate_range(last_reb + pd.Timedelta(days=1), periods=REBALANCE_DAYS)
        next_reb = projected[-1]
        next_reb_estimated = True

    info = basic.set_index("cb_code").to_dict("index")
    bond_quotes_path = REPO / "data/lite/bond_quotes.json"
    bond_quotes = {}
    if bond_quotes_path.exists():
        with open(bond_quotes_path, "r", encoding="utf-8") as fh:
            bond_quotes = json.load(fh)
    val_latest = (
        valuation.sort_values("trade_date").groupby("cb_code").tail(1).set_index("cb_code").to_dict("index")
    )

    def bond_detail(code: str, row: pd.Series | None = None) -> dict:
        meta = info.get(code, {})
        val = val_latest.get(code, {})
        price = float(row["close"]) if row is not None else float(val.get("close") or 0)
        budget = INITIAL_CASH * (1 - CASH_WEIGHT) / TOP_N
        shares = int(budget / price // 10) * 10 if price > 0 else 0
        return {
            "cb_code": code,
            "cb_name": meta.get("cb_name") or val.get("cb_name") or code,
            "stock_code": meta.get("stock_code"),
            "stock_name": meta.get("stock_name"),
            "price": round(price, 3),
            "pct_chg": None,
            "double_low": round(float(row["double_low"]), 2) if row is not None and pd.notna(row.get("double_low")) else None,
            "premium": round(float(row["conversion_premium"]), 2) if row is not None and pd.notna(row.get("conversion_premium")) else None,
            "pure_bond_value": round(float(val["pure_bond_value"]), 2) if pd.notna(val.get("pure_bond_value")) else None,
            "pure_bond_premium": round(float(row["pure_bond_premium"]), 2) if row is not None and pd.notna(row.get("pure_bond_premium")) else None,
            "conversion_price": round(float(row["conversion_price"]), 3) if row is not None and pd.notna(row.get("conversion_price")) else None,
            "rating": meta.get("rating"),
            "issue_size": float(meta.get("issue_size")) if pd.notna(meta.get("issue_size")) else None,
            "remain_size": (
                float(bond_quotes[code]["remain_size"])
                if code in bond_quotes and bond_quotes[code].get("remain_size") is not None
                else None
            ),
            "list_date": str(pd.Timestamp(meta["list_date"]).date()) if meta.get("list_date") is not None and pd.notna(meta.get("list_date")) else None,
            "expire_date": str(pd.Timestamp(meta["expire_date"]).date()) if meta.get("expire_date") is not None and pd.notna(meta.get("expire_date")) else None,
            "days_to_maturity": int(row["days_to_maturity"]) if row is not None and pd.notna(row.get("days_to_maturity")) else None,
            "amount_5d": round(float(row["amount_5d"]), 0) if row is not None and pd.notna(row.get("amount_5d")) else None,
            "price_pct_250": round(float(row["price_pct_250"]), 3) if row is not None and pd.notna(row.get("price_pct_250")) else None,
            "stock_mom_20": round(float(row["stock_mom_20"]) * 100, 2) if row is not None and pd.notna(row.get("stock_mom_20")) else None,
            "call_days_30": int(row["call_days_30"]) if row is not None and pd.notna(row.get("call_days_30")) else None,
            "call_announced": bool(row["call_announced"]) if row is not None else False,
            "budget": round(budget, 0),
            "suggest_shares": shares,
            "suggest_amount": round(shares * price, 0),
            "gap_skip_price": round(price * 1.15, 2),
        }

    latest_idx = latest.set_index("cb_code")
    price_map = latest_idx["close"].to_dict()

    # 全量行情：最新交易日全部在市转债，维度与买入表对齐
    all_rows = []
    ranked = latest.sort_values("double_low", na_position="last").reset_index(drop=True)
    for i, r in ranked.iterrows():
        detail = bond_detail(r["cb_code"], r)
        detail["rank"] = i + 1
        reasons = []
        credit_reason = credit_risk_reason(
            detail.get("rating"),
            stock_name_map.get(r["cb_code"], detail.get("stock_name")),
        )
        if credit_reason:
            reasons.append(credit_reason)
        if bool(r["call_announced"]):
            reasons.append("已公告强赎")
        if r.get("data_flags"):
            reasons.append("数据缺失")
        if pd.isna(r.get("amount_5d")) or r["amount_5d"] < 5_000_000:
            reasons.append("成交额不足")
        if pd.isna(r.get("days_to_maturity")) or r["days_to_maturity"] < 90:
            reasons.append("剩余期限不足")
        if pd.isna(r.get("double_low")):
            reasons.append("双低值缺失")
        detail["eligible"] = len(reasons) == 0
        detail["block_reason"] = "；".join(reasons)
        all_rows.append(detail)

    # 在市但当日无成交（停牌等）：仍然纳入全量页面，状态标为「当日无成交」
    alive = basic[
        (basic["list_date"] <= last_date)
        & ((basic["delist_date"].isna()) | (basic["delist_date"] > last_date))
        & ~basic["cb_code"].astype(str).str.startswith("404")
    ]
    missing = alive[~alive["cb_code"].isin(latest_idx.index)]
    for _, m in missing.iterrows():
        detail = bond_detail(m["cb_code"], None)
        credit_reason = credit_risk_reason(
            detail.get("rating"),
            stock_name_map.get(m["cb_code"], detail.get("stock_name")),
        )
        block = "当日无成交（停牌/未交易）"
        if credit_reason:
            block += "；" + credit_reason
        detail.update({"rank": None, "eligible": False, "block_reason": block})
        all_rows.append(detail)

    buys = []
    for _, s in signals.iterrows():
        detail = bond_detail(s["cb_code"], latest_idx.loc[s["cb_code"]])
        detail["rank"] = int(s["rank"])
        held = int(pos_map.get(s["cb_code"], {}).get("shares", 0))
        detail["held_shares"] = held
        detail["target_shares"] = detail["suggest_shares"]
        gap = max(detail["target_shares"] - held, 0)
        detail["suggest_shares"] = int(gap // 10) * 10
        detail["suggest_amount"] = round(detail["suggest_shares"] * detail["price"], 0)
        if held == 0:
            detail["action"] = "新买入"
        elif detail["suggest_shares"] > 0:
            detail["action"] = "已持有，补足"
        else:
            detail["action"] = "已持有，无需操作"
        detail["reason"] = "双低值排名前 10"
        buys.append(detail)

    holds, sells = [], []
    for code, pos in pos_map.items():
        row = latest_idx.loc[code] if code in latest_idx.index else None
        detail = bond_detail(code, row)
        detail.update({
            "shares": int(pos["shares"]),
            "avg_cost": round(pos["avg_cost"], 4),
            "cost_amount": round(pos["cost_amount"], 0),
            "market_value": round(pos["shares"] * detail["price"], 0),
            "pnl": round(pos["shares"] * detail["price"] - pos["cost_amount"], 0),
            "pnl_pct": round((pos["shares"] * detail["price"] / pos["cost_amount"] - 1) * 100, 2)
            if pos["cost_amount"] else None,
        })
        reasons = []
        if code not in picked_codes:
            reasons.append("跌出双低前 10")
        if detail["call_announced"]:
            reasons.append("已公告强赎")
        if detail["days_to_maturity"] is not None and detail["days_to_maturity"] < 90:
            reasons.append("剩余期限不足 90 天")
        if detail["amount_5d"] is not None and detail["amount_5d"] < 5_000_000:
            reasons.append("近 5 日成交额不足 500 万")
        if reasons:
            detail["sell_reason"] = "；".join(reasons)
            detail["sell_shares"] = detail["shares"]
            detail["sell_amount"] = detail["market_value"]
            sells.append(detail)
        else:
            holds.append(detail)

    # 迷你走势：前 10 + 持仓，近 5 年收盘价（独立长历史库；缺失时回退面板最近 60 日）
    spark_codes = list(dict.fromkeys(picked_codes + list(pos_map.keys())))
    if LITE:
        hist_path = DATA_DIR / "bond_close_hist.parquet"
        if not hist_path.exists():
            hist_path = REPO / "data/parquet/cb_daily.parquet"
    else:
        hist_path = DATA_DIR / "cb_daily.parquet"
    close_hist = pd.read_parquet(hist_path) if hist_path.exists() else None
    recent = panel[panel["cb_code"].isin(spark_codes)].sort_values("trade_date")
    spark_fallback = {
        code: [
            [str(d.date()), round(float(v), 2)]
            for d, v in grp[["trade_date", "close"]].tail(60).itertuples(index=False)
        ]
        for code, grp in recent.groupby("cb_code")
    }
    spark = {}
    for code in spark_codes:
        series = select_close_series(close_hist, code, last_date, years=5)
        spark[code] = series if series else spark_fallback.get(code, [])

    eq = equity.sort_values("trade_date")
    values = eq["equity"].astype(float)
    total_return = float(values.iloc[-1] / INITIAL_CASH - 1)
    perf = {
        "total_return": round(total_return * 100, 2),
        "annual_return": round(annualize(total_return, len(eq)) * 100, 2),
        "max_drawdown": round(max_drawdown(values) * 100, 2),
        "sharpe": round(sharpe_ratio(values.pct_change()), 2),
        "final_equity": round(float(values.iloc[-1]), 0),
        "start_date": str(eq["trade_date"].iloc[0].date()),
        "end_date": str(eq["trade_date"].iloc[-1].date()),
        "trade_count": int(len(trades)),
    }

    trade_rows = []
    for _, t in trades.sort_values("trade_date").iterrows():
        cur = price_map.get(t["cb_code"])
        trade_rows.append({
            "date": str(t["trade_date"].date()),
            "code": t["cb_code"],
            "name": info.get(t["cb_code"], {}).get("cb_name", ""),
            "side": "买入" if t["side"] == "buy" else "卖出",
            "shares": int(t["shares"]),
            "price": round(float(t["price"]), 3),
            "cur_price": round(float(cur), 3) if cur is not None and pd.notna(cur) else None,
            "amount": round(float(t["amount"]), 0),
            "pnl": None if pd.isna(t["pnl"]) else round(float(t["pnl"]), 0),
            "reason": t["reason"],
        })

    # 正股当前快照（仅展示用，不参与回测）
    stock_codes = sorted({
        item.get("stock_code")
        for collection in (all_rows, buys, holds, sells)
        for item in collection
        if item.get("stock_code")
    })
    provider = StockProfileProvider()
    lite_profiles = REPO / "data/lite/stock_profiles.json"
    if SKIP_STOCK and lite_profiles.exists():
        with open(lite_profiles, "r", encoding="utf-8") as fh:
            stock_profiles = json.load(fh)
        stock_profiles = {k: v for k, v in stock_profiles.items() if k in set(stock_codes)}
    else:
        stock_profiles = provider.bulk(stock_codes) if stock_codes else {}

    for collection in (all_rows, buys, holds, sells):
        for item in collection:
            prof = dict(stock_profiles.get(item.get("stock_code")) or {})
            # ST 判定名称与硬筛选保持同一来源（每日快照优先，发行列表兜底）
            prof["stock_name"] = (
                stock_name_map.get(item["cb_code"]) or item.get("stock_name")
            )
            scored = score_double_low(item, prof)
            item["score"] = scored["total"]
            item["grade"] = scored["grade"]
            item["buy_line"] = scored["buy_line"]
            item["score_parts"] = scored["parts"]

    payload = {
        "meta": {
            "strategy": "改良双低（单跑）",
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "last_trade_date": str(last_date.date()),
            "last_rebalance": str(last_reb.date()),
            "next_rebalance": str(next_reb.date()) if next_reb is not None else None,
            "next_rebalance_estimated": bool(next_reb_estimated),
            "initial_cash": INITIAL_CASH,
            "cash_weight": CASH_WEIGHT,
            "top_n": TOP_N,
            "rebalance_days": REBALANCE_DAYS,
            "per_bond_budget": round(INITIAL_CASH * (1 - CASH_WEIGHT) / TOP_N, 0),
            "position_count": len(pos_map),
            "credit_blocked": credit_blocked,
            "perf": perf,
            "data_version": str(panel["data_version"].iloc[-1]),
        },
        "buys": buys,
        "all_bonds": all_rows,
        "holds": holds,
        "sells": sells,
        "equity": [[str(r.trade_date.date()), round(float(r.equity), 2)] for r in eq.itertuples()],
        "trades": trade_rows,
        "spark": spark,
        "stocks": stock_profiles,
    }

    template = (REPO / "web/template.html").read_text(encoding="utf-8")
    html = template.replace("/*__DATA__*/", json.dumps(payload, ensure_ascii=False))
    out = REPO / "web/index.html"
    out.write_text(html, encoding="utf-8")
    print(f"已生成 {out}（{out.stat().st_size/1024:.0f} KB）")
    print(f"最新交易日 {last_date.date()}，买入候选 {len(buys)} 只，持仓 {len(pos_map)} 只，"
          f"待卖出 {len(sells)} 只，下次调仓日 {next_reb.date() if next_reb is not None else '超出数据范围'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
