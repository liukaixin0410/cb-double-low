"""腾讯行情数据源。

东财 K 线域名在当前网络不可用，日线行情改由腾讯提供：
- 支持已退市/已到期转债（回测必须包含退市券）
- 返回 日期/开/收/高/低/成交量（手），无成交额，成交额由成交量估算并标记
- 按时间窗口分页拉取，单窗口不超过 1000 个交易日
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd

from cbquant.config import SETTINGS
from cbquant.data.providers.http import HttpClient

KLINE_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"

# 成交量单位换算：转债 1 手 = 10 张（面值 100 元/张）；股票 1 手 = 100 股
CB_VOLUME_MULTIPLIER = 10.0
STOCK_VOLUME_MULTIPLIER = 100.0


def tencent_symbol(code: str, market: str) -> str:
    market = (market or "").upper()
    if market in ("SH", "SSE"):
        return f"sh{code}"
    if market in ("SZ", "SZSE"):
        return f"sz{code}"
    return ("sh" if str(code).startswith(("6", "5", "11", "13")) else "sz") + str(code)


def _year_windows(start: pd.Timestamp, end: pd.Timestamp) -> List[Tuple[str, str]]:
    windows: List[Tuple[str, str]] = []
    cursor = start
    while cursor <= end:
        window_end = min(pd.Timestamp(year=cursor.year + 2, month=12, day=31), end)
        windows.append((cursor.strftime("%Y-%m-%d"), window_end.strftime("%Y-%m-%d")))
        cursor = window_end + pd.Timedelta(days=1)
    return windows


class TencentProvider:
    def __init__(self, client: Optional[HttpClient] = None, raw_dir: Optional[Path] = None) -> None:
        self.client = client or HttpClient()
        self.raw_dir = Path(raw_dir or SETTINGS.data.raw_dir) / "tencent"

    def _fetch_window(self, symbol: str, beg: str, end: str, adjust: str, force: bool) -> List[list]:
        cache = self.raw_dir / "kline" / f"{symbol}_{beg}_{end}_{adjust or 'raw'}.json"
        if cache.exists() and not force:
            with open(cache, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
        else:
            payload = self.client.get_json(
                KLINE_URL, params={"param": f"{symbol},day,{beg},{end},1000,{adjust}"}
            )
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False)
            tmp.replace(cache)

        node = (payload.get("data") or {}).get(symbol) or {}
        return node.get("day") or node.get("qfqday") or []

    def kline_frame(
        self,
        code: str,
        market: str,
        start: str | pd.Timestamp,
        end: str | pd.Timestamp,
        version: str,
        kind: str = "cb",
        force: bool = False,
    ) -> pd.DataFrame:
        symbol = tencent_symbol(code, market)
        start_ts = pd.Timestamp(start).normalize()
        end_ts = pd.Timestamp(end).normalize()
        # 正股用前复权价计算动量，转债本身不涉及除权
        adjust = "qfq" if kind != "cb" else ""
        rows: List[list] = []
        for beg, win_end in _year_windows(start_ts, end_ts):
            rows.extend(self._fetch_window(symbol, beg, win_end, adjust, force))

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame([r[:6] for r in rows], columns=["trade_date", "open", "close", "high", "low", "volume"])
        df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce").dt.normalize()
        for col in ("open", "close", "high", "low", "volume"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["trade_date"]).drop_duplicates(subset=["trade_date"], keep="last")

        multiplier = CB_VOLUME_MULTIPLIER if kind == "cb" else STOCK_VOLUME_MULTIPLIER
        # 成交额无法从腾讯直接取得，用「成交量 × 收盘价 × 单位换算」估算，并在 source 中标注
        df["amount"] = df["volume"] * multiplier * df["close"]
        df["pct_chg"] = df["close"].pct_change() * 100
        df["turnover"] = pd.NA

        code_col = "cb_code" if kind == "cb" else "stock_code"
        df = df.rename(columns={})
        df.insert(0, code_col, str(code).zfill(6))
        df["effective_date"] = df["trade_date"]
        df["available_date"] = df["trade_date"]
        df["ingest_time"] = pd.Timestamp.utcnow().tz_localize(None)
        df["data_version"] = version
        df["source"] = f"tencent:kline:{'cb' if kind == 'cb' else 'stock'}"
        df["completeness_flag"] = "ok"
        return df.reset_index(drop=True)
