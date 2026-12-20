#!/usr/bin/env python3
"""每日增量更新：只刷新在市转债的最新行情与估值，然后重算操作台页面。

设计原则：
- 不重建全量历史仓库，只把最新交易日追加到 data/lite 面板；
- 单券抓取失败时跳过该券并记录，不删除历史、不阻塞整体；
- 抓不到任何新数据时保留旧页面（退出码 0），由部署步骤决定是否跳过发布。
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cbquant.data.providers.eastmoney import EastmoneyProvider  # noqa: E402
from cbquant.data.providers.sina import SinaProvider  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
LITE = REPO / "data/lite"
WINDOW = 250


def alive_codes(basic: pd.DataFrame, today: pd.Timestamp) -> pd.DataFrame:
    alive = basic[
        (basic["list_date"] <= today)
        & ((basic["delist_date"].isna()) | (basic["delist_date"] > today))
        & ~basic["cb_code"].astype(str).str.startswith("404")
    ]
    return alive[["cb_code", "market", "expire_date", "rating", "stock_code"]]


def fetch_one(code: str, market: str, sina: SinaProvider, em: EastmoneyProvider, version: str):
    try:
        kline = sina.bond_daily(code, market.lower(), force=True)
    except Exception:
        kline = pd.DataFrame()
    try:
        val = em.valuation_frame(code, version, force=True)
    except Exception:
        val = pd.DataFrame()
    return code, kline, val


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    panel = pd.read_parquet(LITE / "factor_daily.parquet")
    basic = pd.read_parquet(LITE / "cb_basic.parquet")
    events = pd.read_parquet(LITE / "cb_event.parquet")
    last_date = panel["trade_date"].max()
    today = pd.Timestamp.now().normalize()
    version = "v" + datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")

    alive = alive_codes(basic, today)
    print(f"在市转债 {len(alive)} 只；本地数据截至 {last_date.date()}")

    sina, em = SinaProvider(), EastmoneyProvider()
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fetch_one, r.cb_code, r.market, sina, em, version) for r in alive.itertuples()]
        for fut in futures:
            results.append(fut.result())

    new_rows, val_rows, failures = [], [], []
    for code, kline, val in results:
        if kline.empty:
            failures.append(code)
            continue
        recent = kline[kline["trade_date"] > last_date].sort_values("trade_date")
        if recent.empty:
            continue
        for r in recent.itertuples():
            new_rows.append({
                "cb_code": code,
                "trade_date": r.trade_date,
                "close": float(r.close),
                "amount": float(r.volume) * float(r.close),
            })
        if not val.empty:
            last_val = val.sort_values("trade_date").iloc[-1]
            val_rows.append({
                "cb_code": code,
                "trade_date": last_val["trade_date"],
                "close": last_val["close"],
                "conversion_value": last_val["conversion_value"],
                "pure_bond_value": last_val["pure_bond_value"],
                "conversion_premium": last_val["conversion_premium"],
                "pure_bond_premium": last_val["pure_bond_premium"],
                "conversion_price": last_val["conversion_price"],
            })

    if not new_rows:
        print("没有新交易数据（可能非交易日），保留旧页面。")
        return 0

    fresh = pd.DataFrame(new_rows)
    panel = pd.concat([panel, fresh], ignore_index=True)
    panel = panel.drop_duplicates(subset=["cb_code", "trade_date"], keep="last")
    latest_date = panel["trade_date"].max()

    val_df = pd.DataFrame(val_rows)
    val_df = val_df[val_df["trade_date"] == latest_date]
    val_map = val_df.set_index("cb_code").to_dict("index")
    info = basic.set_index("cb_code").to_dict("index")

    panel = panel.sort_values(["cb_code", "trade_date"])
    latest_idx = panel["trade_date"] == latest_date
    newest = panel[latest_idx].set_index("cb_code")

    amount_5d, pct_250, premium, pure_bond = {}, {}, {}, {}
    for code, grp in panel.groupby("cb_code", sort=False):
        tail = grp.tail(WINDOW)
        close = tail["close"].astype(float)
        last_close = close.iloc[-1]
        pct_250[code] = float((close <= last_close).mean())
        amount_5d[code] = float(grp["amount"].tail(5).sum())
        v = val_map.get(code, {})
        premium[code] = v.get("conversion_premium")
        pure_bond[code] = v.get("pure_bond_value")

    panel.loc[latest_idx, "amount_5d"] = panel.loc[latest_idx, "cb_code"].map(amount_5d)
    panel.loc[latest_idx, "price_pct_250"] = panel.loc[latest_idx, "cb_code"].map(pct_250)
    panel.loc[latest_idx, "premium"] = panel.loc[latest_idx, "cb_code"].map(premium)
    panel.loc[latest_idx, "pure_bond_value"] = panel.loc[latest_idx, "cb_code"].map(pure_bond)
    panel.loc[latest_idx, "double_low"] = panel.loc[latest_idx, "close"] + panel.loc[latest_idx, "premium"]
    panel.loc[latest_idx, "rating"] = panel.loc[latest_idx, "cb_code"].map(
        {c: info.get(c, {}).get("rating") for c in panel.loc[latest_idx, "cb_code"].unique()}
    )
    panel.loc[latest_idx, "days_to_maturity"] = panel.loc[latest_idx, "cb_code"].map(
        {c: (info.get(c, {}).get("expire_date") - latest_date).days if info.get(c, {}).get("expire_date") else np.nan
         for c in panel.loc[latest_idx, "cb_code"].unique()}
    )
    panel.loc[latest_idx, "data_flags"] = ""

    panel.to_parquet(LITE / "factor_daily.parquet", index=False)
    val_df.to_parquet(LITE / "cb_valuation.parquet", index=False)

    print(f"新增 {len(fresh)} 行，覆盖 {fresh['cb_code'].nunique()} 只；最新交易日 {latest_date.date()}；失败 {len(failures)} 只")
    if failures:
        (LITE / "failures.txt").write_text("\n".join(failures), encoding="utf-8")

    env = dict(os.environ, CB_LITE="1", CB_SKIP_STOCK="1")
    subprocess.run([sys.executable, str(REPO / "scripts/build_site.py")], check=True, env=env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
