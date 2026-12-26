"""东方财富数据源。

用途：
1. 全市场可转债基础信息（含已退市券，1070 只，72 个字段）
2. 单券历史估值序列（转股价值、纯债价值、转股溢价率、历史转股价）

注意：东财 push2his K 线域名在当前网络被拒，日线行情改由腾讯源提供，
本模块只负责 datacenter-web 接口。
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import pandas as pd

from cbquant.config import SETTINGS
from cbquant.data.providers.http import HttpClient, load_or_fetch_json

DATACENTER_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
HISTORY_URL = "https://datacenter-web.eastmoney.com/api/data/get"
PUSH2_URL = "https://push2.eastmoney.com/api/qt/ulist.np/get"

# 东财列表里 sti 后缀表示有担保，评级本身需还原
def _clean_rating(value) -> Optional[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    if not text:
        return None
    return text[:-3] if text.endswith("sti") else text


def _market_from_secucode(secucode: str, cb_code: str) -> str:
    if isinstance(secucode, str) and "." in secucode:
        return secucode.split(".")[-1].upper()
    prefix = str(cb_code)[:2]
    return "SH" if prefix in ("11", "13") else "SZ"


class EastmoneyProvider:
    def __init__(self, client: Optional[HttpClient] = None, raw_dir: Optional[Path] = None) -> None:
        self.client = client or HttpClient()
        self.raw_dir = Path(raw_dir or SETTINGS.data.raw_dir) / "eastmoney"

    # ---------- 全市场转债列表 ----------
    def fetch_universe_raw(self, force: bool = False) -> List[dict]:
        cache = self.raw_dir / "cb_universe.json"
        if cache.exists() and not force:
            import json

            with open(cache, "r", encoding="utf-8") as fh:
                return json.load(fh)

        rows: List[dict] = []
        page = 1
        while True:
            payload = self.client.get_json(
                DATACENTER_URL,
                params={
                    "reportName": "RPT_BOND_CB_LIST",
                    "columns": "ALL",
                    "quoteType": "0",
                    "source": "WEB",
                    "client": "WEB",
                    "pageNumber": page,
                    "pageSize": 500,
                },
            )
            result = payload.get("result") or {}
            data = result.get("data") or []
            rows.extend(data)
            pages = result.get("pages") or 0
            if not data or page >= pages:
                break
            page += 1

        if not rows:
            raise RuntimeError("东财转债列表返回空数据，拒绝覆盖已有仓库")

        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tmp")
        import json

        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(rows, fh, ensure_ascii=False)
        tmp.replace(cache)
        return rows

    def universe_frame(self, version: str, force: bool = False) -> pd.DataFrame:
        rows = self.fetch_universe_raw(force=force)
        df = pd.DataFrame(rows)
        if df.empty:
            raise RuntimeError("东财转债列表为空")

        out = pd.DataFrame(
            {
                "cb_code": df["SECURITY_CODE"].astype(str).str.zfill(6),
                "cb_name": df["SECURITY_NAME_ABBR"],
                "stock_code": df["CONVERT_STOCK_CODE"].astype(str).str.zfill(6),
                "stock_name": df.get("SECURITY_SHORT_NAME"),
                "list_date": pd.to_datetime(df["LISTING_DATE"], errors="coerce"),
                "delist_date": pd.to_datetime(df.get("DELIST_DATE"), errors="coerce"),
                "expire_date": pd.to_datetime(df["EXPIRE_DATE"], errors="coerce"),
                "issue_size": pd.to_numeric(df.get("ACTUAL_ISSUE_SCALE"), errors="coerce"),
                "rating": df["RATING"].map(_clean_rating),
                "initial_conversion_price": pd.to_numeric(df.get("INITIAL_TRANSFER_PRICE"), errors="coerce"),
                "conversion_price": pd.to_numeric(df.get("TRANSFER_PRICE"), errors="coerce"),
                "redeem_clause": df.get("REDEEM_CLAUSE"),
                "resale_clause": df.get("RESALE_CLAUSE"),
                "coupon_desc": df.get("INTEREST_RATE_EXPLAIN"),
                "market": [
                    _market_from_secucode(s, c)
                    for s, c in zip(df.get("SECUCODE", []), df["SECURITY_CODE"].astype(str))
                ],
            }
        )
        out = out.dropna(subset=["list_date"])
        out["conversion_price"] = out["conversion_price"].fillna(out["initial_conversion_price"])
        # 发行条款在上市前已公开，PIT 可用日取上市日（保守）
        out["effective_date"] = out["list_date"]
        out["available_date"] = out["list_date"]
        out["ingest_time"] = pd.Timestamp.utcnow().tz_localize(None)
        out["data_version"] = version
        out["source"] = "eastmoney:RPT_BOND_CB_LIST"
        out["completeness_flag"] = "ok"
        return out

    # ---------- 转债剩余规模（push2：f84 剩余张数 / f20 总市值） ----------
    def fetch_remaining_sizes(
        self, cb_codes: list[str], chunk_size: int = 100, retries: int = 3
    ) -> dict:
        """批量取转债剩余规模（亿元，面值口径）。

        口径与校验：
        - ulist 的 f84 = 剩余张数（每张面值 100 元），剩余规模 = f84 / 1e6 亿元；
        - 板块列表 clist 的 f20 = 总市值（元），剩余规模 = f20 / (f2 × 1e6) 亿元；
          已实测 f116 总市值 = f84 × 最新价，两条路径恒等。
        优先用板块列表一次取全市场，缺失代码再用 ulist 分批兜底；
        网络抖动退避重试，全部失败时由上层保留上一次快照。
        """
        import time

        import requests

        codes = {str(c).zfill(6) for c in cb_codes if c}
        out: dict = {}
        headers = {"User-Agent": "Mozilla/5.0",
                   "Referer": "https://quote.eastmoney.com/"}

        # 主路径：可转债板块全量列表（服务端单页最多返回 100 条，必须按实际条数翻页）
        for attempt in range(retries):
            try:
                page = 1
                collected = 0
                while True:
                    resp = requests.get(
                        "https://push2.eastmoney.com/api/qt/clist/get",
                        params={
                            "pn": page, "pz": 100, "po": 1, "np": 1,
                            "fltt": "2", "invt": "2", "fs": "b:MK0354",
                            "fields": "f12,f2,f20",
                        },
                        headers=headers, timeout=20,
                    )
                    payload = resp.json().get("data") or {}
                    diff = payload.get("diff") or []
                    for item in diff:
                        code = str(item.get("f12", "")).zfill(6)
                        price, mv = item.get("f2"), item.get("f20")
                        if code in codes and price and mv and price > 0:
                            out[code] = round(mv / (price * 1e6), 2)
                    collected += len(diff)
                    total = payload.get("total") or 0
                    if not diff or collected >= total:
                        break
                    page += 1
                    time.sleep(0.2)
                break
            except Exception:
                if attempt == retries - 1:
                    break
                time.sleep(1.0 * (attempt + 1))

        # 兜底：ulist f84 分批
        missing = sorted(codes - set(out))
        for i in range(0, len(missing), chunk_size):
            chunk = missing[i:i + chunk_size]
            secids = ",".join(
                ("1." if c.startswith(("11", "13")) else "0.") + c for c in chunk
            )
            for attempt in range(retries):
                try:
                    resp = requests.get(
                        PUSH2_URL,
                        params={"secids": secids, "fields": "f12,f2,f84",
                                "fltt": "2", "invt": "2"},
                        headers=headers, timeout=20,
                    )
                    diff = ((resp.json().get("data") or {}).get("diff")) or []
                    for item in diff:
                        code = str(item.get("f12", "")).zfill(6)
                        f84 = item.get("f84")
                        if code and isinstance(f84, (int, float)) and f84 > 0:
                            out[code] = round(f84 / 1e6, 2)
                    break
                except Exception:
                    if attempt == retries - 1:
                        break
                    time.sleep(1.0 * (attempt + 1))
            time.sleep(0.2)

        # 再兜底：单券 stock/get。ulist 批量端点在部分网络会被断连，
        # 而 stock/get 在 push2 / 82.push2 / push2his 子域均可访问；
        # 退市券 f84 为字符串 "-"，按缺失处理。
        still_missing = sorted(codes - set(out))
        hosts = ("push2.eastmoney.com", "82.push2.eastmoney.com",
                 "push2his.eastmoney.com")
        for code in still_missing:
            secid = ("1." if code.startswith(("11", "13")) else "0.") + code
            for host in hosts:
                try:
                    resp = requests.get(
                        f"https://{host}/api/qt/stock/get",
                        params={"secid": secid, "fields": "f57,f84",
                                "fltt": "2", "invt": "2"},
                        headers=headers, timeout=15,
                    )
                    f84 = (resp.json().get("data") or {}).get("f84")
                    if isinstance(f84, (int, float)) and f84 > 0:
                        out[code] = round(f84 / 1e6, 2)
                        break
                except Exception:
                    continue
            time.sleep(0.12)
        return out

    # ---------- 单券历史估值 ----------
    def valuation_raw(self, cb_code: str, force: bool = False) -> List[dict]:
        cache = self.raw_dir / "valuation" / f"{cb_code}.json"
        payload = load_or_fetch_json(
            self.client,
            cache,
            HISTORY_URL,
            params={
                "sty": "ALL",
                "token": "894050c76af8597a853f5b408b759f5d",
                "st": "date",
                "sr": "1",
                "source": "WEB",
                "type": "RPTA_WEB_KZZ_LS",
                "filter": f'(zcode="{cb_code}")',
                "p": "1",
                "ps": "8000",
            },
            force=force,
        )
        result = payload.get("result") or {}
        return result.get("data") or []

    def valuation_frame(self, cb_code: str, version: str, force: bool = False) -> pd.DataFrame:
        rows = self.valuation_raw(cb_code, force=force)
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        out = pd.DataFrame(
            {
                "cb_code": str(cb_code).zfill(6),
                "trade_date": pd.to_datetime(df["DATE"], errors="coerce").dt.normalize(),
                "close": pd.to_numeric(df.get("FCLOSE"), errors="coerce"),
                "conversion_value": pd.to_numeric(df.get("SWAPVALUE"), errors="coerce"),
                "pure_bond_value": pd.to_numeric(df.get("PUREBONDVALUE"), errors="coerce"),
                "conversion_premium": pd.to_numeric(df.get("SWAPOR"), errors="coerce"),
                "pure_bond_premium": pd.to_numeric(df.get("PUREBONDOR"), errors="coerce"),
                "conversion_price": pd.to_numeric(df.get("SWAPPRICE"), errors="coerce"),
            }
        ).dropna(subset=["trade_date"])
        out = out.drop_duplicates(subset=["cb_code", "trade_date"], keep="last")
        # 收盘价是收盘后才可得，但策略在收盘定价、次日成交，因此可用日=交易日
        out["effective_date"] = out["trade_date"]
        out["available_date"] = out["trade_date"]
        out["ingest_time"] = pd.Timestamp.utcnow().tz_localize(None)
        out["data_version"] = version
        out["source"] = "eastmoney:RPTA_WEB_KZZ_LS"
        out["completeness_flag"] = "ok"
        return out
