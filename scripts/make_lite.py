#!/usr/bin/env python3
"""从本地全量仓库导出「轻量数据集」，供每日自动更新与线上部署使用。

产物（data/lite/）：
- cb_basic.parquet        债券基础信息（全量含退市）
- cb_event.parquet        强赎/退市等事件（用于剔除强赎券）
- stock_profiles.json     正股快照（当前值，页面展示用）
- factor_daily.parquet    最近 300 个交易日的因子面板（页面初始快照）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from cbquant.data.providers.stock_profile import StockProfileProvider  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
LITE = REPO / "data/lite"
KEEP_DAYS = 300


def main() -> int:
    LITE.mkdir(parents=True, exist_ok=True)
    basic = pd.read_parquet(REPO / "data/parquet/cb_basic.parquet")
    events = pd.read_parquet(REPO / "data/parquet/cb_event.parquet")
    panel = pd.read_parquet(REPO / "data/parquet/factor_daily.parquet")

    dates = sorted(panel["trade_date"].unique())[-KEEP_DAYS:]
    panel = panel[panel["trade_date"].isin(dates)]

    basic.to_parquet(LITE / "cb_basic.parquet", index=False)
    events.to_parquet(LITE / "cb_event.parquet", index=False)
    panel.to_parquet(LITE / "factor_daily.parquet", index=False)

    latest = panel[panel["trade_date"] == panel["trade_date"].max()]
    codes = [c for c in basic.set_index("cb_code").reindex(latest["cb_code"])["stock_code"].dropna().unique()]
    profiles = StockProfileProvider().bulk(sorted(codes))
    with open(LITE / "stock_profiles.json", "w", encoding="utf-8") as fh:
        json.dump(profiles, fh, ensure_ascii=False)

    size = sum(p.stat().st_size for p in LITE.glob("*")) / 1024
    print(f"lite 导出完成：面板 {len(panel)} 行 / 债券 {basic['cb_code'].nunique()} 只 / 正股 {len(profiles)} 只 / 合计 {size:.0f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
