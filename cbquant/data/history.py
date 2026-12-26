"""个券收盘价历史库：近 N 年窗口选取与每日增量合并。

云端每日任务只维护 data/lite 下的增量面板（保留窗口约 250 个交易日），
详情抽屉的长周期走势图需要独立的全量收盘价库
（data/lite/bond_close_hist.parquet，列：cb_code/trade_date/close）。
本模块只做无网络、无副作用的数据清洗与窗口截取，便于单测。
"""
from __future__ import annotations

from typing import Iterable, Optional

import pandas as pd

CLOSE_COLUMNS = ["cb_code", "trade_date", "close"]


def normalize_close_frame(df: pd.DataFrame) -> pd.DataFrame:
    """统一代码为 6 位字符串、日期为 Timestamp、价格为数值，去重排序。"""
    out = df[CLOSE_COLUMNS].copy()
    out["cb_code"] = out["cb_code"].astype(str).str.zfill(6)
    out["trade_date"] = pd.to_datetime(out["trade_date"], errors="coerce")
    out["close"] = pd.to_numeric(out["close"], errors="coerce")
    out = out.dropna(subset=["trade_date", "close"])
    return (
        out.drop_duplicates(["cb_code", "trade_date"], keep="last")
        .sort_values(["cb_code", "trade_date"])
        .reset_index(drop=True)
    )


def select_close_series(
    hist: Optional[pd.DataFrame],
    code: str,
    end_date,
    years: int = 5,
) -> list[list]:
    """取某只转债截至 end_date、近 years 年的收盘价序列 [[YYYY-MM-DD, close], ...]。

    上市不足 years 年的券自然返回上市以来的全部数据；库中无该券时返回空列表，
    由调用方决定是否回退到短窗口，绝不伪造价格。
    """
    if hist is None or hist.empty:
        return []
    code = str(code).zfill(6)
    end = pd.Timestamp(end_date)
    df = hist[(hist["cb_code"] == code) & (hist["trade_date"] <= end)]
    if df.empty:
        return []
    cutoff = end - pd.DateOffset(years=years)
    df = df[df["trade_date"] >= cutoff]
    if df.empty:
        return []
    return [
        [str(d.date()), round(float(c), 2)]
        for d, c in df[["trade_date", "close"]].itertuples(index=False)
    ]


def merge_closes(
    hist: Optional[pd.DataFrame],
    new_rows: Iterable[dict],
) -> pd.DataFrame:
    """把增量行合并进历史库（同一代码同一日期以新值覆盖），返回清洗后的新库。"""
    new = normalize_close_frame(pd.DataFrame(list(new_rows), columns=CLOSE_COLUMNS))
    if hist is None or hist.empty:
        return new
    return normalize_close_frame(pd.concat([hist, new], ignore_index=True))
