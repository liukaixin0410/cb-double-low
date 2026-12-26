#!/usr/bin/env python3
"""每日增量更新：只刷新在市转债的最新行情与估值，然后重算操作台页面。

数据源链条（任一成功即可）：
1. 东财 datacenter 历史估值：收盘价/转股溢价率/纯债价值/转股价（主源，海外可达）
2. 腾讯日线：补成交量（估算成交额）
3. 新浪日线：最后兜底

设计原则：
- 不重建全量历史仓库，只把最新交易日追加到 data/lite 面板；
- 单券、单源失败时记录原因并跳过，不删除历史、不阻塞整体；
- 所有源都失败时以退出码 1 结束（工作流标红，便于发现网络问题）；
- 有成功响应但没有新交易日（周末/节假日）时保留旧页面，退出码 0。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cbquant.data.history import merge_closes  # noqa: E402
from cbquant.data.providers.eastmoney import EastmoneyProvider  # noqa: E402
from cbquant.data.providers.sina import SinaProvider  # noqa: E402
from cbquant.data.providers.stock_profile import StockProfileProvider  # noqa: E402
from cbquant.data.providers.tencent import TencentProvider  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
LITE = REPO / "data/lite"
WINDOW = 250


def alive_codes(basic: pd.DataFrame, today: pd.Timestamp) -> pd.DataFrame:
    alive = basic[
        (basic["list_date"] <= today)
        & ((basic["delist_date"].isna()) | (basic["delist_date"] > today))
    ]
    return alive[["cb_code", "market", "expire_date", "rating", "stock_code"]]


def fetch_one(code: str, market: str, version: str,
              em: EastmoneyProvider, tx: TencentProvider, sina: SinaProvider) -> dict:
    """返回单券三个源的结果与错误，绝不抛异常。"""
    result = {"code": code, "em": None, "tx": None, "sina": None, "errors": []}

    try:
        result["em"] = em.valuation_frame(code, version, force=True)
    except Exception as exc:  # noqa: BLE001
        result["errors"].append(f"eastmoney:{type(exc).__name__}:{str(exc)[:120]}")

    start = "2018-01-01"
    try:
        result["tx"] = tx.kline_frame(code, market, start, pd.Timestamp.today(),
                                       version, kind="cb", force=True)
    except Exception as exc:  # noqa: BLE001
        result["errors"].append(f"tencent:{type(exc).__name__}:{str(exc)[:120]}")

    try:
        result["sina"] = sina.bond_daily(code, market.lower(), force=True)
    except Exception as exc:  # noqa: BLE001
        result["errors"].append(f"sina:{type(exc).__name__}:{str(exc)[:120]}")

    return result


def refresh_universe(version: str) -> pd.DataFrame:
    """刷新债券基础信息（新券上市、评级变化、退市日期），失败则沿用旧文件。"""
    try:
        df = EastmoneyProvider().universe_frame(version, force=True)
        if df is not None and not df.empty:
            df.to_parquet(LITE / "cb_basic.parquet", index=False)
            return df
    except Exception as exc:  # noqa: BLE001
        print(f"[警告] 债券名单刷新失败，沿用旧名单：{type(exc).__name__}: {str(exc)[:150]}")
    return pd.read_parquet(LITE / "cb_basic.parquet")


def fetch_stock_recent(code: str, market: str, tx: TencentProvider,
                       conversion_price: float | None) -> dict:
    """取正股近 120 个交易日日线，算动量与近 30 日强赎触发天数。"""
    from cbquant.data.providers.tencent import tencent_symbol

    out = {"stock_close": np.nan, "stock_mom_20": np.nan, "stock_mom_60": np.nan,
           "call_days_30": np.nan}
    try:
        symbol = tencent_symbol(code, market)
        end = pd.Timestamp.today()
        beg = end - pd.Timedelta(days=200)
        rows = tx._fetch_window(symbol, beg.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"), "qfq", True)
        if not rows:
            return out
        df = pd.DataFrame([r[:6] for r in rows],
                          columns=["trade_date", "open", "close", "high", "low", "volume"])
        df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce")
        df["close"] = pd.to_numeric(df["close"], errors="coerce")
        df = df.dropna(subset=["trade_date", "close"]).drop_duplicates("trade_date").sort_values("trade_date")
        if df.empty:
            return out
        closes = df["close"]
        out["stock_close"] = float(closes.iloc[-1])
        if len(closes) > 20:
            out["stock_mom_20"] = float(closes.iloc[-1] / closes.iloc[-21] - 1)
        if len(closes) > 60:
            out["stock_mom_60"] = float(closes.iloc[-1] / closes.iloc[-61] - 1)
        if conversion_price and pd.notna(conversion_price) and conversion_price > 0:
            last30 = closes.tail(30)
            out["call_days_30"] = int((last30 >= conversion_price * 1.3).sum())
    except Exception:
        pass
    return out


def refresh_snapshots_and_build(latest_codes, latest_date, basic, workers: int = 6) -> None:
    """刷新正股快照、转债剩余规模，再重建页面。

    即使当日没有新交易数据（周末/假日）也会执行：行情快照与剩余规模是
    独立于行情增量的字段，失败时各自保留上一次快照，绝不覆盖成空值。
    """
    info = basic.set_index("cb_code").to_dict("index")

    # 正股快照：行情每日更新，财务沿用已提交的历史值（云端财务接口可能不可达）
    profile_path = LITE / "stock_profiles.json"
    prior_profiles = {}
    if profile_path.exists():
        with open(profile_path, "r", encoding="utf-8") as fh:
            prior_profiles = json.load(fh)
    stock_codes = sorted({
        info.get(c, {}).get("stock_code")
        for c in latest_codes.unique()
        if info.get(c, {}).get("stock_code")
    })
    profiles = StockProfileProvider().refresh_snapshots(
        stock_codes, prior_profiles, workers=workers
    )
    with open(profile_path, "w", encoding="utf-8") as fh:
        json.dump(profiles, fh, ensure_ascii=False)
    quote_ok = sum(1 for v in profiles.values() if v.get("price") is not None)
    print(f"正股快照刷新：{quote_ok}/{len(profiles)} 只有现价")

    # 转债剩余规模（东财 push2）；失败时保留上一次快照不覆盖
    bond_quote_path = LITE / "bond_quotes.json"
    prior_bond_quotes = {}
    if bond_quote_path.exists():
        with open(bond_quote_path, "r", encoding="utf-8") as fh:
            prior_bond_quotes = json.load(fh)
    try:
        remain = EastmoneyProvider().fetch_remaining_sizes(list(latest_codes.unique()))
        for code, size in remain.items():
            prior_bond_quotes[code] = {
                "remain_size": size,
                "trade_date": str(latest_date.date()) if hasattr(latest_date, "date") else str(latest_date),
            }
        with open(bond_quote_path, "w", encoding="utf-8") as fh:
            json.dump(prior_bond_quotes, fh, ensure_ascii=False)
        print(f"转债剩余规模刷新：{len(remain)} 只")
    except Exception as exc:
        print(f"转债剩余规模刷新失败，沿用旧快照：{type(exc).__name__}: {exc}")

    env = dict(os.environ, CB_LITE="1", CB_SKIP_STOCK="1")
    subprocess.run([sys.executable, str(REPO / "scripts/build_site.py")], check=True, env=env)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    version = "v" + datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    panel = pd.read_parquet(LITE / "factor_daily.parquet")
    events = pd.read_parquet(LITE / "cb_event.parquet")
    last_date = panel["trade_date"].max()
    today = pd.Timestamp.now().normalize()

    basic = refresh_universe(version)
    alive = alive_codes(basic, today)
    print(f"在市转债 {len(alive)} 只；本地数据截至 {last_date.date()}")

    em, tx, sina = EastmoneyProvider(), TencentProvider(), SinaProvider()
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(fetch_one, r.cb_code, r.market, version, em, tx, sina)
            for r in alive.itertuples()
        ]
        for fut in futures:
            results.append(fut.result())

    new_close_rows, val_rows = [], []
    volume_map: dict[str, pd.DataFrame] = {}
    ok_em = ok_tx = ok_sina = 0
    sample_errors: list[str] = []

    for item in results:
        code = item["code"]
        em_df, tx_df, sina_df = item["em"], item["tx"], item["sina"]

        if em_df is not None and not em_df.empty:
            ok_em += 1
            em_new = em_df[em_df["trade_date"] > last_date]
            for r in em_new.itertuples():
                if pd.notna(r.close):
                    new_close_rows.append({
                        "cb_code": code,
                        "trade_date": r.trade_date,
                        "close": float(r.close),
                    })
            if not em_new.empty:
                last_em = em_new.sort_values("trade_date").iloc[-1]
                val_rows.append({
                    "cb_code": code,
                    "trade_date": last_em["trade_date"],
                    "close": last_em["close"],
                    "conversion_value": last_em["conversion_value"],
                    "pure_bond_value": last_em["pure_bond_value"],
                    "conversion_premium": last_em["conversion_premium"],
                    "pure_bond_premium": last_em["pure_bond_premium"],
                    "conversion_price": last_em["conversion_price"],
                })

        kline = None
        if tx_df is not None and not tx_df.empty:
            ok_tx += 1
            kline = tx_df[tx_df["trade_date"] > last_date]
        elif sina_df is not None and not sina_df.empty:
            ok_sina += 1
            kline = sina_df[sina_df["trade_date"] > last_date]
            if kline is not None and not kline.empty:
                kline = kline.copy()
                kline["amount"] = kline["volume"] * kline["close"]

        if kline is not None and not kline.empty:
            volume_map[code] = kline[["trade_date", "volume", "amount"]]

        if not (em_df is not None and not em_df.empty) and not (
            tx_df is not None and not tx_df.empty
        ) and not (sina_df is not None and not sina_df.empty):
            if len(sample_errors) < 5:
                sample_errors.append(f"{code}: " + " | ".join(item["errors"][:3]))

    print(f"源可用：东财 {ok_em}/{len(results)}，腾讯 {ok_tx}，新浪 {ok_sina}")
    if not ok_em and not ok_tx and not ok_sina:
        print("[错误] 三个数据源全部失败，无法更新。前几只错误：")
        for line in sample_errors:
            print("  " + line)
        return 1

    if not new_close_rows:
        latest_date = panel["trade_date"].max()
        latest_codes = panel.loc[panel["trade_date"] == latest_date, "cb_code"]
        print("没有新交易数据（可能非交易日），仅刷新正股快照与剩余规模。")
        refresh_snapshots_and_build(latest_codes, latest_date, basic, workers=args.workers)
        return 0

    fresh = pd.DataFrame(new_close_rows).drop_duplicates(["cb_code", "trade_date"], keep="last")
    # 补成交量/成交额（可能部分券缺失，成交额将沿用上一值，不伪造）
    vol_parts = [df.assign(cb_code=code) for code, df in volume_map.items()]
    if vol_parts:
        vol_df = pd.concat(vol_parts, ignore_index=True)
        fresh = fresh.merge(vol_df, on=["cb_code", "trade_date"], how="left")
    else:
        fresh["volume"] = np.nan
        fresh["amount"] = np.nan

    panel = pd.concat([panel, fresh], ignore_index=True)
    panel = panel.drop_duplicates(subset=["cb_code", "trade_date"], keep="last")

    # 收盘价追加到长历史库（详情抽屉近 5 年走势图）；失败不阻塞页面构建
    hist_path = LITE / "bond_close_hist.parquet"
    try:
        hist = pd.read_parquet(hist_path) if hist_path.exists() else None
        close_rows = fresh.loc[fresh["close"].notna(), ["cb_code", "trade_date", "close"]]
        if not close_rows.empty:
            hist = merge_closes(hist, close_rows.to_dict("records"))
            hist.to_parquet(hist_path, index=False)
            print(f"收盘价历史库追加 {len(close_rows)} 行（{close_rows['cb_code'].nunique()} 只）")
    except Exception as exc:  # noqa: BLE001
        print(f"[警告] 收盘价历史库更新失败，沿用旧库：{type(exc).__name__}: {str(exc)[:150]}")

    latest_date = panel["trade_date"].max()

    val_df = pd.DataFrame(val_rows)
    if not val_df.empty:
        val_df = val_df[val_df["trade_date"] == latest_date]
    val_map = val_df.set_index("cb_code").to_dict("index") if not val_df.empty else {}
    info = basic.set_index("cb_code").to_dict("index")

    panel = panel.sort_values(["cb_code", "trade_date"])
    latest_idx = panel["trade_date"] == latest_date
    latest_codes = panel.loc[latest_idx, "cb_code"]

    pct_250, premium, pure_bond, amount_5d = {}, {}, {}, {}
    for code, grp in panel.groupby("cb_code", sort=False):
        tail = grp.tail(WINDOW)
        close = tail["close"].astype(float)
        last_close = close.iloc[-1]
        pct_250[code] = float((close <= last_close).mean())
        if "amount" in tail.columns and tail["amount"].notna().any():
            amount_5d[code] = float(tail["amount"].dropna().tail(5).sum())

    # 成交额缺失时沿用上一交易日的 amount_5d（标注为陈旧值，绝不凭空填 0）
    prev_amount = {}
    if "amount_5d" in panel.columns:
        prev = panel[panel["trade_date"] < latest_date].sort_values("trade_date").groupby("cb_code")["amount_5d"].last()
        prev_amount = prev.to_dict()

    panel.loc[latest_idx, "amount_5d"] = latest_codes.map(
        lambda c: amount_5d.get(c) if c in amount_5d else prev_amount.get(c)
    )
    panel.loc[latest_idx, "price_pct_250"] = latest_codes.map(pct_250)
    panel.loc[latest_idx, "premium"] = latest_codes.map(lambda c: val_map.get(c, {}).get("conversion_premium"))
    panel.loc[latest_idx, "pure_bond_value"] = latest_codes.map(lambda c: val_map.get(c, {}).get("pure_bond_value"))
    panel.loc[latest_idx, "conversion_premium"] = latest_codes.map(lambda c: val_map.get(c, {}).get("conversion_premium"))
    panel.loc[latest_idx, "pure_bond_premium"] = latest_codes.map(lambda c: val_map.get(c, {}).get("pure_bond_premium"))
    panel.loc[latest_idx, "conversion_price"] = latest_codes.map(lambda c: val_map.get(c, {}).get("conversion_price"))
    panel.loc[latest_idx, "stock_code"] = latest_codes.map(
        {c: info.get(c, {}).get("stock_code") for c in latest_codes.unique()}
    )
    panel.loc[latest_idx, "expire_date"] = latest_codes.map(
        {c: info.get(c, {}).get("expire_date") for c in latest_codes.unique()}
    )
    panel.loc[latest_idx, "double_low"] = panel.loc[latest_idx, "close"] + panel.loc[latest_idx, "premium"]
    panel.loc[latest_idx, "rating"] = latest_codes.map(
        {c: info.get(c, {}).get("rating") for c in latest_codes.unique()}
    )
    panel.loc[latest_idx, "days_to_maturity"] = latest_codes.map(
        {
            c: (info.get(c, {}).get("expire_date") - latest_date).days
            if info.get(c, {}).get("expire_date") is not None and pd.notna(info.get(c, {}).get("expire_date"))
            else np.nan
            for c in latest_codes.unique()
        }
    )

    # 正股近 120 日：动量、强赎触发天数（逐券抓取，失败留空不伪造）
    stock_codes_latest = latest_codes.tolist()
    stock_jobs = []
    for code in stock_codes_latest:
        meta = info.get(code, {})
        sc = meta.get("stock_code")
        market = meta.get("market")
        cp = val_map.get(code, {}).get("conversion_price")
        if sc:
            stock_jobs.append((code, str(sc), market, cp))

    stock_metrics: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            code: pool.submit(fetch_stock_recent, sc, market or "", tx, cp)
            for code, sc, market, cp in stock_jobs
        }
        for code, fut in futs.items():
            try:
                stock_metrics[code] = fut.result()
            except Exception:
                stock_metrics[code] = {}

    for field in ("stock_close", "stock_mom_20", "stock_mom_60", "call_days_30"):
        panel.loc[latest_idx, field] = latest_codes.map(
            lambda c, f=field: stock_metrics.get(c, {}).get(f, np.nan)
        )

    # data_flags：缺关键字段如实标记，其余为空字符串（筛选器要求 == ""）
    def _flag(code: str) -> str:
        flags = []
        row = panel.loc[latest_idx & (panel["cb_code"] == code)]
        if len(row) and pd.isna(row.iloc[0]["conversion_premium"]):
            flags.append("缺溢价率")
        if code not in amount_5d and code not in prev_amount:
            flags.append("缺成交额")
        if code in amount_missing_set:
            flags.append("成交额沿用旧值")
        return "；".join(flags)

    amount_missing_set = {c for c in latest_codes if c not in amount_5d}
    panel.loc[latest_idx, "data_flags"] = latest_codes.map(_flag)
    # 新追加的历史行同样置空，避免 NaN 被当成数据缺失
    panel.loc[panel["trade_date"] > last_date, "data_flags"] = ""

    # 把因子列补齐到新追加的历史行，避免空列
    for col in ["amount_5d", "price_pct_250", "premium", "pure_bond_value", "double_low",
                "rating", "days_to_maturity", "data_flags", "conversion_premium",
                "pure_bond_premium", "conversion_price", "stock_mom_20", "stock_mom_60",
                "call_days_30", "stock_close"]:
        if col not in panel.columns:
            panel[col] = np.nan

    panel.to_parquet(LITE / "factor_daily.parquet", index=False)
    if not val_df.empty:
        val_df.to_parquet(LITE / "cb_valuation.parquet", index=False)

    amount_missing = sum(1 for c in latest_codes if c not in amount_5d)
    print(
        f"新增 {len(fresh)} 行，覆盖 {fresh['cb_code'].nunique()} 只；最新交易日 {latest_date.date()}；"
        f"成交额沿用旧值 {amount_missing} 只"
    )

    refresh_snapshots_and_build(latest_codes, latest_date, basic, workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
