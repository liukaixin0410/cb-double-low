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
EM_QUOTE_URL = "https://push2.eastmoney.com/api/qt/ulist.np/get"
EM_FIN_URL = "https://datacenter.eastmoney.com/securities/api/data/v1/get"
EM_INCOME_URL = "https://emweb.securities.eastmoney.com/PC_HSF10/NewFinanceAnalysis/lrbAjaxNew"
CACHE_TTL_SECONDS = 12 * 3600
# 财务数据按报告期更新，30 天内不重复抓取
FINANCE_TTL_SECONDS = 30 * 24 * 3600


def _market_symbol(code: str) -> str:
    return ("sh" if str(code).startswith(("6", "5")) else "sz") + str(code)


def _stock_secucode(code: str) -> str:
    """东财证券代码后缀：沪市 SH、北交所 BJ、深市 SZ。"""
    code = str(code)
    if code.startswith(("6", "9")):
        return f"{code}.SH"
    if code.startswith(("8", "4")):
        return f"{code}.BJ"
    return f"{code}.SZ"


class StockProfileProvider:
    def __init__(self, raw_dir: Optional[Path] = None) -> None:
        self.raw_dir = Path(raw_dir or SETTINGS.data.raw_dir) / "stock_profile"

    def _cache_path(self, code: str) -> Path:
        return self.raw_dir / f"{code}.json"

    def bulk(self, codes: list[str], workers: int = 8) -> dict:
        """批量取快照：行情一次拉多只，财务摘要并发拉取，结果落缓存。

        只有行情字段完整的缓存才算有效；残缺缓存（例如上次批量请求失败）
        会被重新抓取，避免把缺失值长期固化。
        """
        codes = [str(c) for c in dict.fromkeys(codes) if c]
        result: dict = {}
        pending = []
        for code in codes:
            path = self._cache_path(code)
            if path.exists() and (time.time() - path.stat().st_mtime) < CACHE_TTL_SECONDS:
                with open(path, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                if data.get("price") is not None:
                    result[code] = data
                    continue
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
                # 行情与财务都失败时不覆盖已有完整缓存
                if data.get("price") is not None or data.get("roe") is not None:
                    self._save(code, data)
                result[code] = data
        return result

    def refresh_snapshots(self, codes: list[str], prior: Optional[dict] = None,
                         workers: int = 8) -> dict:
        """每日更新用：刷新行情快照，财务数据优先沿用 prior/缓存（报告期内）。

        prior: 已提交的历史快照 JSON（通常来自上一次 lite 导出），
        用于在云端无法访问财务接口时保留 ROE 等字段。
        """
        codes = [str(c) for c in dict.fromkeys(codes) if c]
        prior = prior or {}
        quotes = self._batch_quotes(codes)
        now = time.time()

        from concurrent.futures import ThreadPoolExecutor

        def resolve(code: str) -> dict:
            data = dict(prior.get(code, {}))
            data["stock_code"] = code
            data.update(quotes.get(code, {}))

            path = self._cache_path(code)
            cached_finance: dict = {}
            if path.exists() and (now - path.stat().st_mtime) < FINANCE_TTL_SECONDS:
                try:
                    with open(path, "r", encoding="utf-8") as fh:
                        cached_finance = json.load(fh)
                except Exception:
                    cached_finance = {}

            need_finance = not (
                data.get("roe") is not None or cached_finance.get("roe") is not None
            )
            if need_finance:
                finance = self._finance(code)
                data.update(finance)
                if finance:
                    cached_finance = {**cached_finance, **finance}

            # 近 10 年年度 ROE/净利润：年报一年一更，已有值（含云端提交值）不重抓
            has_annual = bool(data.get("annual") or cached_finance.get("annual"))
            if not has_annual:
                annual = self.annual_financials(code)
                if annual:
                    data["annual"] = annual
                    cached_finance = {**cached_finance, "annual": annual}

            # 行情与财务合并落盘；任一字段缺失都不丢弃旧值
            merged = {**cached_finance, **{k: v for k, v in data.items() if v is not None}}
            if merged.get("price") is not None or merged.get("roe") is not None:
                self._save(code, merged)
            return merged

        with ThreadPoolExecutor(max_workers=workers) as pool:
            result = {code: out for code, out in zip(codes, pool.map(resolve, codes))}
        return result

    def _batch_quotes(self, codes: list[str], chunk_size: int = 20,
                      retries: int = 3, pause: float = 0.45) -> dict:
        """批量行情：东方财富为主（支持大批量），腾讯兜底。

        腾讯行情对短时间内的高频请求会限流（返回空），因此批次间必须留间隔。
        注意：腾讯返回字段 arr[2] 已是 6 位代码，不能再切片。
        """
        out = self._em_quotes(codes)
        missing = [c for c in codes if c not in out]
        if missing:
            out.update(self._tencent_quotes(missing, chunk_size, retries, pause))
        return out

    def _em_quotes(self, codes: list[str], chunk_size: int = 100) -> dict:
        """东方财富 push2 批量行情。f2 现价/f9 动态PE/f23 PB/f20 总市值/f21 流通市值（元）。"""
        out: dict = {}
        for i in range(0, len(codes), chunk_size):
            chunk = codes[i:i + chunk_size]
            secids = ",".join(
                ("1." if str(c).startswith(("6", "5")) else "0.") + str(c) for c in chunk
            )
            try:
                resp = requests.get(
                    EM_QUOTE_URL,
                    params={
                        "fltt": "2", "invt": "2",
                        "fields": "f12,f14,f2,f9,f23,f20,f21",
                        "secids": secids,
                    },
                    headers={"User-Agent": "Mozilla/5.0",
                             "Referer": "https://quote.eastmoney.com"},
                    timeout=20,
                )
                payload = resp.json()
                for item in ((payload.get("data") or {}).get("diff") or []):
                    code = str(item.get("f12", "")).zfill(6)
                    price = item.get("f2")
                    if not code or price in (None, "-"):
                        continue
                    total_mv = _f(item.get("f20"))
                    float_mv = _f(item.get("f21"))
                    out[code] = {
                        "stock_name": item.get("f14"),
                        "price": _f(price),
                        "pe_ttm": _f(item.get("f9")),  # 东财 f9 为动态市盈率
                        "pb": _f(item.get("f23")),
                        "total_mv": round(total_mv / 1e8, 2) if total_mv else None,
                        "float_mv": round(float_mv / 1e8, 2) if float_mv else None,
                    }
            except Exception:
                continue
            time.sleep(0.2)
        return out

    def _tencent_quotes(self, codes: list[str], chunk_size: int = 20,
                        retries: int = 3, pause: float = 0.45) -> dict:
        """腾讯行情兜底：按固定节奏分批，失败退避重试，仍失败则逐只补齐。"""
        out: dict = {}

        def parse(text: str) -> dict:
            parsed: dict = {}
            for line in text.split(";"):
                if "~" not in line:
                    continue
                arr = line.split('="')[-1].split("~")
                if len(arr) < 47 or not arr[2] or not arr[3]:
                    continue
                code = str(arr[2]).zfill(6)
                parsed[code] = {
                    "stock_name": arr[1],
                    "price": _f(arr[3]),
                    "pe_ttm": _f(arr[39]),
                    "float_mv": _f(arr[44]),
                    "total_mv": _f(arr[45]),
                    "pb": _f(arr[46]),
                }
            return parsed

        for i in range(0, len(codes), chunk_size):
            chunk = codes[i:i + chunk_size]
            symbols = ",".join(_market_symbol(c) for c in chunk)
            parsed: dict = {}
            for attempt in range(retries + 1):
                try:
                    resp = requests.get(
                        QUOTE_URL.format(symbol=symbols),
                        headers={"User-Agent": "Mozilla/5.0",
                                 "Referer": "https://finance.sina.com.cn"},
                        timeout=20,
                    )
                    resp.encoding = "gbk"
                    parsed = parse(resp.text)
                    if len(parsed) >= len(chunk) * 0.8:
                        break
                except Exception:
                    parsed = {}
                time.sleep(1.0 * (attempt + 1))

            missing = [c for c in chunk if c not in parsed]
            if missing:
                # 整批被限流时逐只补齐，放慢节奏
                for code in missing:
                    for attempt in range(2):
                        try:
                            resp = requests.get(
                                QUOTE_URL.format(symbol=_market_symbol(code)),
                                headers={"User-Agent": "Mozilla/5.0",
                                         "Referer": "https://finance.sina.com.cn"},
                                timeout=10,
                            )
                            resp.encoding = "gbk"
                            one = parse(resp.text)
                            if code in one:
                                parsed[code] = one[code]
                                break
                        except Exception:
                            pass
                        time.sleep(0.8 * (attempt + 1))
                    time.sleep(0.25)
            out.update(parsed)
            time.sleep(pause)
        return out

    def annual_financials(self, code: str, years: int = 10) -> list[dict]:
        """近 N 个年度（年报）的加权 ROE 与净利润。

        ROE 取东财 F10 主要财务指标的 ROEJQ（加权净资产收益率，指标原值不自行计算）；
        净利润取利润表严格科目 NETPROFIT（含少数股东损益），单位统一换算为亿元。
        任一接口失败时返回已取到的部分，全部失败返回空列表，由上层保留旧值。
        """
        secucode = _stock_secucode(code)
        prefix, suffix = secucode.split(".")
        headers = {"User-Agent": "Mozilla/5.0",
                   "Referer": "https://emweb.securities.eastmoney.com/"}

        # 1) 年报日期与加权 ROE
        roe_map: dict[str, Optional[float]] = {}
        annual_dates: list[str] = []
        try:
            resp = requests.get(
                EM_FIN_URL,
                params={
                    "reportName": "RPT_F10_FINANCE_MAINFINADATA",
                    "columns": "ALL",
                    "filter": f'(SECUCODE="{secucode}")',
                    "pageNumber": 1, "pageSize": 40,
                    "sortTypes": "-1", "sortColumns": "REPORT_DATE",
                    "source": "HSF10", "client": "PC",
                },
                headers=headers, timeout=20,
            )
            data = ((resp.json().get("result") or {}).get("data")) or []
            for row in data:
                dt = str(row.get("REPORT_DATE") or "")[:10]
                if dt.endswith("-12-31") and dt not in annual_dates:
                    annual_dates.append(dt)
                    roe_map[dt[:4]] = _f(row.get("ROEJQ"))
                if len(annual_dates) >= years:
                    break
        except Exception:
            return []

        if not annual_dates:
            return []

        # 2) 利润表净利润（多报告期批量；该接口单次最多约 5 期，分批请求）
        profit_map: dict[str, Optional[float]] = {}
        for start in range(0, len(annual_dates), 5):
            batch = annual_dates[start:start + 5]
            try:
                resp = requests.get(
                    EM_INCOME_URL,
                    params={
                        "companyType": "4", "reportDateType": "0", "reportType": "1",
                        "dates": ",".join(batch),
                        "code": f"{suffix}{prefix}",
                    },
                    headers=headers, timeout=20,
                )
                for row in ((resp.json() or {}).get("data")) or []:
                    dt = str(row.get("REPORT_DATE") or "")[:10]
                    profit = _f(row.get("NETPROFIT"))  # 严格「净利润」，非归母
                    if dt and profit is not None:
                        profit_map[dt[:4]] = round(profit / 1e8, 2)
            except Exception:
                continue

        out = []
        for dt in sorted(annual_dates):  # 升序，便于前端从早到晚展示
            year = dt[:4]
            if year not in profit_map and year not in roe_map:
                continue
            out.append({
                "year": int(year),
                "roe": roe_map.get(year),
                "net_profit_yi": profit_map.get(year),
            })
        return out[-years:]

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
