"""数据采集主流程：从免费源构建 point-in-time 数据仓库。

数据源优先级（2026-12 实测）：
- 转债日线：新浪（含已退市券）→ 腾讯兜底
- 正股日线：新浪（含成交额、换手率）→ 腾讯兜底
- 基础信息与历史估值：东财 datacenter
- 强赎/回售等事件：巨潮公告标题

设计要点：
- 每个原始响应落盘缓存，支持中断续跑；重建仓库不重复抓网络
- 单券抓取失败不影响整体，失败清单落盘，覆盖率报告如实暴露缺口
- 只有通过 schema 校验的数据才会原子写入，失败绝不覆盖旧版本
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from cbquant.config import SETTINGS
from cbquant.data.providers.cninfo import CninfoProvider
from cbquant.data.providers.eastmoney import EastmoneyProvider
from cbquant.data.providers.http import HttpClient
from cbquant.data.providers.sina import SinaProvider
from cbquant.data.providers.tencent import TencentProvider
from cbquant.data.store import ParquetStore, new_data_version

logger = logging.getLogger(__name__)


def _setup_logging(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(log_dir / "ingest.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if not any(isinstance(h, logging.FileHandler) for h in root.handlers):
        root.addHandler(handler)


def _pit_fill(df: pd.DataFrame, version: str, source: str) -> pd.DataFrame:
    df["effective_date"] = df["trade_date"]
    df["available_date"] = df["trade_date"]
    df["ingest_time"] = pd.Timestamp.utcnow().tz_localize(None)
    df["data_version"] = version
    df["source"] = source
    df["completeness_flag"] = "ok"
    return df


class DataPipeline:
    def __init__(self, store: Optional[ParquetStore] = None, version: Optional[str] = None,
                 force: bool = False) -> None:
        self.store = store or ParquetStore()
        self.version = version or new_data_version()
        self.force = force
        _setup_logging(SETTINGS.data.log_dir)
        self.failures: List[Dict[str, str]] = []
        self.sina = SinaProvider()
        self.tencent = TencentProvider()

    # ---------------- 基础信息 ----------------
    def build_universe(self) -> pd.DataFrame:
        provider = EastmoneyProvider()
        df = provider.universe_frame(self.version, force=self.force)
        meta = self.store.write("cb_basic", df, source_note="东财全市场转债列表（含已退市）")
        logger.info("cb_basic 写入 %s 行, 版本 %s", meta["rows"], meta["version"])
        return df

    # ---------------- 转债行情 ----------------
    def _bond_daily(self, row: pd.Series, end_date: pd.Timestamp) -> Tuple[pd.DataFrame, str]:
        code, market = row["cb_code"], row["market"]

        raw = self.sina.bond_daily(code, market, force=self.force)
        if not raw.empty:
            df = raw.copy()
            # 新浪转债成交量单位为「张」，成交额按 张数×收盘价 估算
            df["amount"] = df["volume"] * df["close"]
            df["pct_chg"] = df["close"].pct_change() * 100
            df["turnover"] = np.nan
            df = df[["trade_date", "open", "high", "low", "close", "volume", "amount", "pct_chg", "turnover"]]
            df = df[df["trade_date"] >= row["list_date"]]
            df.insert(0, "cb_code", code)
            return _pit_fill(df, self.version, "sina:bond_daily"), "sina"

        # 兜底：腾讯（成交量单位「手」，换算成「张」）
        start = row["list_date"]
        end = row["delist_date"] if pd.notna(row.get("delist_date")) else end_date
        df = self.tencent.kline_frame(code, market, start, end, self.version, kind="cb", force=self.force)
        if df.empty:
            return df, "none"
        df["volume"] = df["volume"] * 10.0
        return df, "tencent"

    def _fetch_one(self, row: pd.Series, end_date: pd.Timestamp) -> Tuple[str, pd.DataFrame, pd.DataFrame]:
        code = row["cb_code"]
        daily, source = self._bond_daily(row, end_date)
        if not daily.empty:
            daily["source"] = f"{source}:bond_daily"
        eastmoney = EastmoneyProvider(client=HttpClient())
        valuation = eastmoney.valuation_frame(code, self.version, force=self.force)
        return code, daily, valuation

    def build_market(self, basic: pd.DataFrame, end_date: Optional[pd.Timestamp] = None,
                     limit: Optional[int] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
        end_date = pd.Timestamp(end_date or pd.Timestamp.today()).normalize()
        rows = basic.sort_values("list_date")
        if limit:
            rows = rows.head(limit)

        daily_frames: List[pd.DataFrame] = []
        val_frames: List[pd.DataFrame] = []
        # 新浪对并发较敏感，控制在 4 个线程
        workers = 4
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(self._fetch_one, row, end_date): row["cb_code"] for _, row in rows.iterrows()}
            done = 0
            for fut in as_completed(futures):
                code = futures[fut]
                try:
                    _, daily, valuation = fut.result()
                except Exception as exc:  # noqa: BLE001 - 单券失败不阻断整体
                    self.failures.append({"stage": "market", "code": code, "error": str(exc)[:200]})
                    logger.warning("行情抓取失败 %s: %s", code, exc)
                    continue
                if daily.empty:
                    self.failures.append({"stage": "kline", "code": code, "error": "empty"})
                else:
                    daily_frames.append(daily)
                if valuation.empty:
                    self.failures.append({"stage": "valuation", "code": code, "error": "empty"})
                else:
                    val_frames.append(valuation)
                done += 1
                if done % 100 == 0:
                    logger.info("已处理 %s/%s 只", done, len(rows))

        if not daily_frames:
            raise RuntimeError("转债日线为空，暂停写入（不允许用空数据覆盖历史）")
        daily_df = pd.concat(daily_frames, ignore_index=True)
        self.store.write("cb_daily", daily_df, source_note="新浪转债日线（含已退市券），成交额为估算")
        val_df = pd.concat(val_frames, ignore_index=True) if val_frames else pd.DataFrame()
        if not val_df.empty:
            self.store.write("cb_valuation", val_df, source_note="东财历史转股价值/纯债价值/溢价率")
        return daily_df, val_df

    # ---------------- 正股日线 ----------------
    def _stock_daily(self, row: pd.Series, end_date: pd.Timestamp) -> Tuple[pd.DataFrame, str]:
        code = str(row["stock_code"])
        market = "SH" if code.startswith("6") else "SZ"
        start = (row["list_date"] - pd.Timedelta(days=180)).strftime("%Y%m%d")
        end = (row["delist_date"] if pd.notna(row.get("delist_date")) else end_date).strftime("%Y%m%d")

        raw = self.sina.stock_daily(code, market, start, end, force=self.force)
        if not raw.empty:
            df = raw.copy()
            # 新浪换手率为小数（0.000752），统一换算为百分比
            df["turnover"] = pd.to_numeric(df["turnover"], errors="coerce") * 100
            df["pct_chg"] = df["close"].pct_change() * 100
            df = df[["trade_date", "open", "high", "low", "close", "volume", "amount", "pct_chg", "turnover"]]
            df.insert(0, "stock_code", code)
            return _pit_fill(df, self.version, "sina:stock_daily"), "sina"

        df = self.tencent.kline_frame(code, market, start, end, self.version, kind="stock", force=self.force)
        if df.empty:
            return df, "none"
        df["volume"] = df["volume"] * 100.0
        return df, "tencent"

    def build_stock_daily(self, basic: pd.DataFrame, end_date: Optional[pd.Timestamp] = None,
                          limit: Optional[int] = None) -> pd.DataFrame:
        end_date = pd.Timestamp(end_date or pd.Timestamp.today()).normalize()
        stocks = basic.dropna(subset=["stock_code"]).drop_duplicates(subset=["stock_code"])
        if limit:
            stocks = stocks.head(limit)

        frames: List[pd.DataFrame] = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(self._stock_daily, row, end_date): row["stock_code"]
                       for _, row in stocks.iterrows()}
            done = 0
            for fut in as_completed(futures):
                code = futures[fut]
                try:
                    df, source = fut.result()
                except Exception as exc:  # noqa: BLE001
                    self.failures.append({"stage": "stock", "code": code, "error": str(exc)[:200]})
                    continue
                if df.empty:
                    self.failures.append({"stage": "stock", "code": code, "error": "empty"})
                else:
                    df["source"] = f"{source}:stock_daily"
                    frames.append(df)
                done += 1
                if done % 100 == 0:
                    logger.info("正股已处理 %s/%s 只", done, len(stocks))

        if not frames:
            raise RuntimeError("正股日线为空")
        stock_df = pd.concat(frames, ignore_index=True)
        self.store.write("stock_daily", stock_df, source_note="新浪正股日线（含成交额、换手率）")
        return stock_df

    # ---------------- 事件 ----------------
    def build_events(self, basic: pd.DataFrame) -> pd.DataFrame:
        provider = CninfoProvider()

        def fetch(row: pd.Series) -> pd.DataFrame:
            column = "sse" if row["market"] == "SH" else "szse"
            return provider.extract_events(row["cb_code"], row["cb_name"], row["list_date"],
                                           column=column, force=self.force)

        frames: List[pd.DataFrame] = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(fetch, row): row["cb_code"] for _, row in basic.iterrows()}
            done = 0
            for fut in as_completed(futures):
                code = futures[fut]
                try:
                    df = fut.result()
                except Exception as exc:  # noqa: BLE001
                    self.failures.append({"stage": "events", "code": code, "error": str(exc)[:200]})
                    continue
                if not df.empty:
                    frames.append(df)
                done += 1
                if done % 100 == 0:
                    logger.info("公告已处理 %s/%s 只", done, len(basic))

        if not frames:
            raise RuntimeError("公告事件为空")
        events = pd.concat(frames, ignore_index=True)

        # 强赎券的最后交易日：用实际最后一根 K 线反推（该日期在强赎公告中已披露）
        daily = self.store.read("cb_daily", columns=["cb_code", "trade_date"])
        last_bar = daily.groupby("cb_code")["trade_date"].max().rename("last_trade_date")
        call_dates = (
            events[events["event_type"] == "call_announce"]
            .groupby("cb_code")["announce_date"].min()
            .rename("claim_available")
        )
        derived = pd.concat([last_bar, call_dates], axis=1).dropna().reset_index()
        extra = pd.DataFrame(
            {
                "cb_code": derived["cb_code"],
                "event_type": "call_last_trade_date",
                "announce_date": derived["claim_available"],
                "event_date": derived["last_trade_date"],
                "detail": "最后交易日由实际最后一根K线反推（该信息在强赎公告中已披露）",
            }
        )

        delist = basic.dropna(subset=["delist_date"])[["cb_code", "delist_date"]]
        delist = delist.merge(call_dates.reset_index(), on="cb_code", how="left")
        delist_event = pd.DataFrame(
            {
                "cb_code": delist["cb_code"],
                "event_type": "delist",
                "announce_date": delist["claim_available"].fillna(delist["delist_date"]),
                "event_date": delist["delist_date"],
                "detail": "摘牌日（东财基础信息）",
            }
        )

        events = pd.concat([events, extra, delist_event], ignore_index=True)

        # 东财基础信息中的赎回/回售日期：对巨潮公告未覆盖到的券做补充
        universe = EastmoneyProvider().fetch_universe_raw(force=False)
        em = pd.DataFrame(universe)
        if not em.empty:
            em_rows = []
            for _, r in em.iterrows():
                code = str(r["SECURITY_CODE"]).zfill(6)
                if pd.notna(r.get("NOTICE_DATE_SH")):
                    em_rows.append({
                        "cb_code": code, "event_type": "redemption_notice",
                        "announce_date": pd.to_datetime(r["NOTICE_DATE_SH"], errors="coerce").normalize(),
                        "event_date": pd.to_datetime(r.get("EXECUTE_START_DATESH"), errors="coerce"),
                        "detail": f"东财赎回公告（执行价 {r.get('EXECUTE_PRICE_SH')}）",
                    })
                if pd.notna(r.get("NOTICE_DATE_HS")):
                    em_rows.append({
                        "cb_code": code, "event_type": "put_notice",
                        "announce_date": pd.to_datetime(r["NOTICE_DATE_HS"], errors="coerce").normalize(),
                        "event_date": pd.to_datetime(r.get("EXECUTE_START_DATEHS"), errors="coerce"),
                        "detail": f"东财回售公告（回售价 {r.get('EXECUTE_PRICE_HS')}）",
                    })
            if em_rows:
                events = pd.concat([events, pd.DataFrame(em_rows)], ignore_index=True)
        events["effective_date"] = events["event_date"].fillna(events["announce_date"])
        events["available_date"] = events["announce_date"].fillna(events["event_date"])
        events["ingest_time"] = pd.Timestamp.utcnow().tz_localize(None)
        events["data_version"] = self.version
        events["source"] = "cninfo:fulltext_title|eastmoney:basic|kline:derived"
        events = events.drop_duplicates(subset=["cb_code", "event_type", "announce_date", "event_date"])
        events["completeness_flag"] = "ok"
        events = events.drop_duplicates(subset=["cb_code", "event_type", "announce_date", "event_date"])
        self.store.write("cb_event", events, source_note="巨潮公告标题抽取 + 东财摘牌日 + K线反推最后交易日")
        return events

    # ---------------- 基准指数 ----------------
    def build_index(self, end_date: Optional[pd.Timestamp] = None) -> pd.DataFrame:
        end_date = pd.Timestamp(end_date or pd.Timestamp.today()).normalize()
        provider = TencentProvider()
        df = provider.kline_frame("000832", "SH", "2014-01-01", end_date, self.version,
                                  kind="stock", force=self.force)
        if df.empty:
            raise RuntimeError("中证转债指数日线为空")
        df = df.rename(columns={"stock_code": "index_code"})
        df["index_code"] = "000832"
        df["source"] = "tencent:kline:index"
        self.store.write("index_daily", df, source_note="中证转债指数 000832")
        return df

    # ---------------- 交易日历 ----------------
    def build_calendar(self, daily: pd.DataFrame) -> pd.DataFrame:
        dates = pd.Index(sorted(daily["trade_date"].unique()))
        cal = pd.DataFrame({"trade_date": pd.to_datetime(dates), "is_open": True})
        cal["effective_date"] = cal["trade_date"]
        cal["available_date"] = cal["trade_date"]
        cal["ingest_time"] = pd.Timestamp.utcnow().tz_localize(None)
        cal["data_version"] = self.version
        cal["source"] = "derived:cb_daily"
        cal["completeness_flag"] = "ok"
        self.store.write("trading_calendar", cal, source_note="由全市场转债日线并集生成")
        return cal
