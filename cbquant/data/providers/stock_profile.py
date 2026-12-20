"""正股当前快照（非历史 PIT，仅供详情页参考）。

来源：
- 腾讯行情：最新价、总市值、流通市值、PE(TTM)、PB
- 新浪财务摘要：ROE、毛利率、资产负债率、归母净利润增速

注意：这些是「当前最新值」，不进入回测，也不会被因子/策略使用。
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import requests

from cbquant.config import SETTINGS

QUOTE_URL = "https://qt.gtimg.cn/q={symbol}"
CACHE_TTL_SECONDS = 12 * 3600


def _market_symbol(code: str) -> str:
    return ("sh" if str(code).startswith(("6", "5")) else "sz") + str(code)


class StockProfileProvider:
    def __init__(self, raw_dir: Optional[Path] = None) -> None:
        self.raw_dir = Path(raw_dir or SETTINGS.data.raw_dir) / "stock_profile"

    def _cache_path(self, code: str) -> Path:
        return self.raw_dir / f"{code}.json"

    def bulk(self, codes: list[str], workers: int = 8) -> dict:
        """批量取快照：行情一次拉多只，财务摘要并发拉取，结果落缓存。"""
        codes = [str(c) for c in dict.fromkeys(codes) if c]
        result: dict = {}
        pending = []
        for code in codes:
            path = self._cache_path(code)
            if path.exists() and (time.time() - path.stat().st_mtime) < CACHE_TTL_SECONDS:
                with open(path, "r", encoding="utf-8") as fh:
                    result[code] = json.load(fh)
            else:
                pending.append(code)

        if not pending:
            return result

        quotes = self._batch_quotes(pending)
        from concurrent.futures import ThreadPoolExecutor

        def fetch(code: str) -> tuple[str, dict]:
            data = {"stock_code": code, **quotes.get(code, {})}
            data.update(self._finance(code))
            return code, data

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for code, data in pool.map(fetch, pending):
                self._save(code, data)
                result[code] = data
        return result

    def _batch_quotes(self, codes: list[str]) -> dict:
        out: dict = {}
        for i in range(0, len(codes), 50):
            chunk = codes[i:i + 50]
            symbols = ",".join(_market_symbol(c) for c in chunk)
            try:
                resp = requests.get(
                    QUOTE_URL.format(symbol=symbols),
                    headers={"User-Agent": "Mozilla/5.0", "Referer": "https://finance.sina.com.cn"},
                    timeout=15,
                )
                resp.encoding = "gbk"
                for line in resp.text.split(";"):
                    if "~" not in line:
                        continue
                    arr = line.split('="')[-1].split("~")
                    if len(arr) < 47 or not arr[2]:
                        continue
                    code = arr[2][2:]
                    out[code] = {
                        "stock_name": arr[1],
                        "price": _f(arr[3]),
                        "pe_ttm": _f(arr[39]),
                        "float_mv": _f(arr[44]),
                        "total_mv": _f(arr[45]),
                        "pb": _f(arr[46]),
                    }
            except Exception:
                continue
        return out

    def _finance(self, code: str) -> dict:
        try:
            import akshare as ak

            df = ak.stock_financial_abstract(symbol=code)
            if df is None or df.empty:
                return {}
            period = df.columns[2]
            metrics = {
                "roe": "净资产收益率(ROE)",
                "gross_margin": "毛利率",
                "debt_ratio": "资产负债率",
                "profit_growth": "归属母公司净利润增长率",
            }
            picked = {}
            for key, label in metrics.items():
                rows = df[df["指标"] == label]
                if len(rows):
                    picked[key] = _f(rows.iloc[0][period])
            picked["report_period"] = str(period)
            return picked
        except Exception:
            return {}

    def _save(self, code: str, data: dict) -> None:
        path = self._cache_path(code)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False)
        tmp.replace(path)

    def profile(self, code: str, force: bool = False) -> dict:
        path = self._cache_path(code)
        if path.exists() and not force and (time.time() - path.stat().st_mtime) < CACHE_TTL_SECONDS:
            with open(path, "r", encoding="utf-8") as fh:
                return json.load(fh)

        data: dict = {"stock_code": code}
        symbol = _market_symbol(code)
        try:
            resp = requests.get(
                QUOTE_URL.format(symbol=symbol),
                headers={"User-Agent": "Mozilla/5.0", "Referer": "https://finance.sina.com.cn"},
                timeout=10,
            )
            resp.encoding = "gbk"
            arr = resp.text.split('="')[-1].split("~")
            if len(arr) > 46 and arr[3]:
                data.update({
                    "stock_name": arr[1],
                    "price": _f(arr[3]),
                    "pe_ttm": _f(arr[39]),
                    "float_mv": _f(arr[44]),
                    "total_mv": _f(arr[45]),
                    "pb": _f(arr[46]),
                })
        except Exception:
            pass

        try:
            import akshare as ak

            df = ak.stock_financial_abstract(symbol=code)
            if df is not None and not df.empty:
                period = df.columns[2]
                metrics = {
                    "roe": "净资产收益率(ROE)",
                    "gross_margin": "毛利率",
                    "debt_ratio": "资产负债率",
                    "profit_growth": "归属母公司净利润增长率",
                }
                picked = {}
                for key, label in metrics.items():
                    rows = df[df["指标"] == label]
                    if len(rows):
                        picked[key] = _f(rows.iloc[0][period])
                data["report_period"] = str(period)
                data.update(picked)
        except Exception:
            pass

        if not data.get("stock_name") and "report_period" not in data:
            return data

        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False)
        tmp.replace(path)
        return data


def _f(value) -> Optional[float]:
    try:
        if value is None or value == "" or value == "-":
            return None
        return round(float(value), 3)
    except (TypeError, ValueError):
        return None
