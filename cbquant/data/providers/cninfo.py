"""巨潮资讯公告数据源。

强赎、回售、下修、停止交易等事件日期在免费源里只有公告文本，
本模块负责按「债券简称」全文检索公告标题，抽取事件日期。
只使用标题，不解析 PDF 正文；无法从标题确定的事件日期留空并标记 partial。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from cbquant.config import SETTINGS
from cbquant.data.providers.http import HttpClient

QUERY_URL = "http://www.cninfo.com.cn/new/hisAnnouncement/query"

# 标题包含以下词说明是「不赎回 / 不下修」类否定公告，必须排除
NEGATIVE_PATTERNS = ("不提前赎回", "不赎回", "不行使", "不向下修正", "不修正", "终止")

EVENT_RULES = (
    ("call_announce", ("提前赎回",), ("结果", "不提前赎回")),
    ("call_result", ("赎回结果",), ()),
    ("stop_trading", ("停止交易", "最后一个交易日"), ("结果",)),
    ("stop_conversion", ("停止转股",), ("结果",)),
    ("put_announce", ("回售",), ("结果", "不回售")),
    ("downward_revision", ("向下修正", "下修"), ("不向下修正", "不修正")),
    ("maturity_payment", ("到期兑付", "兑付"), ("结果",)),
)


class CninfoProvider:
    def __init__(self, client: Optional[HttpClient] = None, raw_dir: Optional[Path] = None) -> None:
        self.client = client or HttpClient(min_interval=0.15)
        self.raw_dir = Path(raw_dir or SETTINGS.data.raw_dir) / "cninfo"

    def query(self, keyword: str, se_date: str, column: str = "szse", page: int = 1,
              page_size: int = 30, force: bool = False) -> dict:
        cache = self.raw_dir / column / f"{keyword}_{se_date}_{page}.json".replace("~", "_")
        if cache.exists() and not force:
            with open(cache, "r", encoding="utf-8") as fh:
                return json.load(fh)

        payload = self.client.post_json(
            QUERY_URL,
            data={
                "pageNum": page,
                "pageSize": page_size,
                "column": column,
                "tabName": "fulltext",
                "searchkey": keyword,
                "secid": "",
                "plate": "",
                "stock": "",
                "searchType": "",
                "category": "",
                "trade": "",
                "seDate": se_date,
                "sortName": "",
                "sortType": "",
                "isHLtitle": "true",
            },
        )
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)
        tmp.replace(cache)
        return payload

    def announcements(self, keyword: str, se_date: str, column: str, max_pages: int = 10,
                      force: bool = False) -> List[dict]:
        # 巨潮单页固定返回 30 条，翻到不足 30 条为止
        out: List[dict] = []
        for page in range(1, max_pages + 1):
            payload = self.query(keyword, se_date, column=column, page=page, force=force)
            items = payload.get("announcements") or []
            out.extend(items)
            if len(items) < 30:
                break
        return out

    @staticmethod
    def _clean_title(title: str) -> str:
        return (title or "").replace("<em>", "").replace("</em>", "").strip()

    def extract_events(self, cb_code: str, cb_name: str, list_date: pd.Timestamp,
                       column: str, force: bool = False) -> pd.DataFrame:
        se_start = (pd.Timestamp(list_date) - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
        se_date = f"{se_start}~2026-12-31"
        items = self.announcements(cb_name, se_date, column=column, force=force)

        records: List[Dict] = []
        for item in items:
            title = self._clean_title(item.get("announcementTitle"))
            if cb_name not in title:
                continue
            ts = item.get("announcementTime")
            if ts is None:
                continue
            ann_date = pd.to_datetime(ts, unit="ms").normalize()
            if any(neg in title for neg in NEGATIVE_PATTERNS):
                continue
            for event_type, must, forbid in EVENT_RULES:
                if any(f in title for f in forbid):
                    continue
                if not any(m in title for m in must):
                    continue
                records.append(
                    {
                        "cb_code": cb_code,
                        "event_type": event_type,
                        "announce_date": ann_date,
                        "event_date": pd.NaT,
                        "detail": title[:120],
                    }
                )
                break

        if not records:
            return pd.DataFrame()
        df = pd.DataFrame(records)
        df = df.sort_values("announce_date").drop_duplicates(
            subset=["cb_code", "event_type", "announce_date"], keep="first"
        )
        return df
