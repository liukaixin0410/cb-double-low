"""新浪财经数据源（主源）。

实测结论：
- 转债日线：成交量单位为「张」（面值 100 元），无成交额，成交额按 张数×收盘价 估算
- 正股日线：成交量单位为「股」，成交额与换手率为交易所口径原值
- 已退市转债仍可取到完整历史

使用 akshare 封装的新浪接口，逐券落盘 CSV 缓存，支持断点续跑。
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import pandas as pd

from cbquant.config import SETTINGS

_BOND_COLUMNS = ["trade_date", "open", "high", "low", "close", "volume"]
_STOCK_COLUMNS = ["trade_date", "open", "high", "low", "close", "volume", "amount", "turnover"]


def sina_symbol(code: str, market: str) -> str:
    market = (market or "").upper()
    if market in ("SH", "SSE"):
        return f"sh{code}"
    if market in ("SZ", "SZSE"):
        return f"sz{code}"
    return ("sh" if str(code).startswith(("6", "5", "11", "13")) else "sz") + str(code)


class SinaProvider:
    def __init__(self, raw_dir: Optional[Path] = None, sleep: float = 0.15) -> None:
        self.raw_dir = Path(raw_dir or SETTINGS.data.raw_dir) / "sina"
        self.sleep = sleep

    def _cached(self, path: Path, force: bool) -> Optional[pd.DataFrame]:
        if path.exists() and not force:
            df = pd.read_csv(path, parse_dates=["trade_date"])
            return df if not df.empty else None
        return None

    def _save(self, df: pd.DataFrame, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        df.to_csv(tmp, index=False)
        tmp.replace(path)

    # ---------------- 转债 ----------------
    def bond_daily(self, code: str, market: str, force: bool = False) -> pd.DataFrame:
        path = self.raw_dir / "bond" / f"{code}.csv"
        cached = self._cached(path, force)
        if cached is not None:
            return cached

        import akshare as ak

        symbol = sina_symbol(code, market)
        try:
            raw = ak.bond_zh_hs_cov_daily(symbol=symbol)
        except Exception:
            return pd.DataFrame(columns=_BOND_COLUMNS)
        finally:
            time.sleep(self.sleep)

        if raw is None or raw.empty:
            return pd.DataFrame(columns=_BOND_COLUMNS)
        df = raw.rename(columns={"date": "trade_date"}).copy()
        df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce")
        df = df.dropna(subset=["trade_date"])[_BOND_COLUMNS]
        self._save(df, path)
        return df

    # ---------------- 正股 ----------------
    def stock_daily(self, code: str, market: str, start: str, end: str,
                    force: bool = False) -> pd.DataFrame:
        path = self.raw_dir / "stock" / f"{code}.csv"
        cached = self._cached(path, force)
        if cached is not None:
            return cached

        import akshare as ak

        symbol = sina_symbol(code, market)
        try:
            raw = ak.stock_zh_a_daily(symbol=symbol, start_date=start, end_date=end, adjust="")
        except Exception:
            return pd.DataFrame(columns=_STOCK_COLUMNS)
        finally:
            time.sleep(self.sleep)

        if raw is None or raw.empty:
            return pd.DataFrame(columns=_STOCK_COLUMNS)
        df = raw.rename(columns={"date": "trade_date"}).copy()
        df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce")
        df = df.dropna(subset=["trade_date"])
        for col in _STOCK_COLUMNS:
            if col not in df.columns:
                df[col] = pd.NA
        self._save(df[_STOCK_COLUMNS], path)
        return df[_STOCK_COLUMNS]
