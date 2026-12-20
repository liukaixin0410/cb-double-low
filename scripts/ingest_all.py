#!/usr/bin/env python3
"""数据采集命令行入口。

用法：
  python scripts/ingest_all.py --stage basic
  python scripts/ingest_all.py --stage market --limit 5
  python scripts/ingest_all.py --stage all
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from cbquant.data.pipeline import DataPipeline  # noqa: E402
from cbquant.data.store import ParquetStore  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all",
                        choices=["basic", "market", "stock", "events", "index", "calendar", "all"])
    parser.add_argument("--limit", type=int, default=None, help="仅处理前 N 只，用于冒烟测试")
    parser.add_argument("--force", action="store_true", help="忽略缓存重新抓取")
    parser.add_argument("--end-date", default=None)
    args = parser.parse_args()

    pipeline = DataPipeline(force=args.force)
    store = pipeline.store
    end_date = pd.Timestamp(args.end_date) if args.end_date else pd.Timestamp.today()

    print(f"数据版本 {pipeline.version}")

    if args.stage in ("basic", "all"):
        basic = pipeline.build_universe()
        print(f"cb_basic: {len(basic)} 只（已退市 {basic['delist_date'].notna().sum()} 只）")
    else:
        basic = store.read("cb_basic")

    if args.stage in ("market", "all"):
        daily, valuation = pipeline.build_market(basic, end_date=end_date, limit=args.limit)
        print(f"cb_daily: {len(daily)} 行；cb_valuation: {len(valuation)} 行")

    if args.stage in ("stock", "all"):
        stock = pipeline.build_stock_daily(basic, end_date=end_date, limit=args.limit)
        print(f"stock_daily: {len(stock)} 行")

    if args.stage in ("events", "all"):
        if args.limit:
            basic_sub = basic.head(args.limit)
        else:
            basic_sub = basic
        events = pipeline.build_events(basic_sub)
        print(f"cb_event: {len(events)} 行")

    if args.stage in ("index", "all"):
        index_df = pipeline.build_index(end_date=end_date)
        print(f"index_daily: {len(index_df)} 行")

    if args.stage in ("calendar", "all"):
        daily = store.read("cb_daily", columns=["cb_code", "trade_date"])
        cal = pipeline.build_calendar(daily)
        print(f"trading_calendar: {len(cal)} 个交易日")

    if pipeline.failures:
        fail_path = Path("data/logs/failures.json")
        fail_path.parent.mkdir(parents=True, exist_ok=True)
        fail_path.write_text(json.dumps(pipeline.failures, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"失败 {len(pipeline.failures)} 项，明细见 {fail_path}")

    print("完成。仓库清单：")
    for table, meta in store.manifest().get("tables", {}).items():
        print(f"  {table:18s} {meta['rows']:>8d} 行  {meta['date_min']} ~ {meta['date_max']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
