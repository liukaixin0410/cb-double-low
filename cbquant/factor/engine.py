"""因子计算引擎。

每个因子独立可测，只依赖 point-in-time 读取结果：
- 双低值 = 收盘价 + 转股溢价率（百分点）
- 转股溢价率、纯债溢价率
- 价格历史分位
- 正股动量
- 流动性（5 日成交额、均值）
- 强赎进度（近 30 个交易日中正股收盘 ≥ 转股价×130% 的天数）

滚动窗口一律向后看，绝不含当日之后的数据。
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from cbquant.data.store import ParquetStore

PRICE_PERCENTILE_WINDOW = 250
PRICE_PERCENTILE_MIN_PERIODS = 120
MOMENTUM_WINDOWS = (20, 60)
LIQUIDITY_WINDOW = 5
CALL_WINDOW = 30
CALL_RATIO = 1.30


def double_low(close: pd.Series, premium: pd.Series) -> pd.Series:
    """双低值：价格 + 转股溢价率（溢价比率以百分点计，如 12.3 表示 12.3%）。"""
    return close + premium


def price_percentile(close: pd.Series, window: int = PRICE_PERCENTILE_WINDOW,
                     min_periods: int = PRICE_PERCENTILE_MIN_PERIODS) -> pd.Series:
    """当前价在过去 window 个交易日中的分位（0-1）。窗口不足 min_periods 时为 NaN。"""
    def _rank(arr: np.ndarray) -> float:
        last = arr[-1]
        valid = arr[~np.isnan(arr)]
        if len(valid) < min_periods or np.isnan(last):
            return np.nan
        return float((valid <= last).mean())

    return close.rolling(window=window, min_periods=min_periods).apply(_rank, raw=True)


def momentum(close: pd.Series, window: int) -> pd.Series:
    return close.pct_change(window, fill_method=None)


def call_progress(stock_close: pd.Series, conversion_price: pd.Series,
                  window: int = CALL_WINDOW, ratio: float = CALL_RATIO) -> pd.Series:
    """近 window 个交易日中，正股收盘价不低于转股价×ratio 的天数。"""
    trigger = (stock_close >= conversion_price * ratio).astype(float)
    trigger = trigger.where(conversion_price.notna() & stock_close.notna())
    return trigger.rolling(window=window, min_periods=1).sum()


def _per_code_apply(df: pd.DataFrame, cols_func) -> pd.DataFrame:
    out = []
    for _, grp in df.groupby("cb_code", sort=False):
        grp = grp.sort_values("trade_date")
        out.append(cols_func(grp))
    return pd.concat(out, ignore_index=True) if out else df.iloc[0:0]


def build_factor_panel(store: ParquetStore, start: Optional[str] = None,
                       end: Optional[str] = None) -> pd.DataFrame:
    """构建因子面板。所有输入均来自 PIT 仓库，输出按 (cb_code, trade_date) 唯一。"""
    daily = store.read("cb_daily", columns=["cb_code", "trade_date", "open", "close", "amount"])
    valuation = store.read(
        "cb_valuation",
        columns=["cb_code", "trade_date", "conversion_premium", "pure_bond_premium", "conversion_price"],
    )
    basic = store.read("cb_basic", columns=["cb_code", "stock_code", "expire_date", "rating"])
    stock = store.read("stock_daily", columns=["stock_code", "trade_date", "close"])

    panel = daily.merge(valuation, on=["cb_code", "trade_date"], how="inner")
    panel = panel.merge(basic[["cb_code", "stock_code", "expire_date", "rating"]], on="cb_code", how="left")
    panel["days_to_maturity"] = (pd.to_datetime(panel["expire_date"]) - panel["trade_date"]).dt.days

    if start:
        panel = panel[panel["trade_date"] >= pd.Timestamp(start)]
    if end:
        panel = panel[panel["trade_date"] <= pd.Timestamp(end)]

    # 正股收盘价并入（同一交易日）
    stock_renamed = stock.rename(columns={"close": "stock_close"})
    panel = panel.merge(stock_renamed, on=["stock_code", "trade_date"], how="left")

    def per_code(grp: pd.DataFrame) -> pd.DataFrame:
        grp = grp.sort_values("trade_date").copy()
        grp["double_low"] = double_low(grp["close"], grp["conversion_premium"])
        grp["price_pct_250"] = price_percentile(grp["close"])
        grp["amount_5d"] = grp["amount"].rolling(LIQUIDITY_WINDOW, min_periods=1).sum()
        for w in MOMENTUM_WINDOWS:
            grp[f"stock_mom_{w}"] = momentum(grp["stock_close"], w)
        grp["call_days_30"] = call_progress(grp["stock_close"], grp["conversion_price"])
        return grp

    panel = _per_code_apply(panel, per_code)

    # 保守起见，缺正股数据的样本显式标记，不用 0 填充
    panel["data_flags"] = ""
    panel.loc[panel["stock_close"].isna(), "data_flags"] = "missing_stock"
    panel.loc[panel["conversion_premium"].isna(), "data_flags"] = (
        panel["data_flags"] + "|missing_premium"
    ).str.strip("|")

    panel["effective_date"] = panel["trade_date"]
    panel["available_date"] = panel["trade_date"]
    panel["ingest_time"] = pd.Timestamp.utcnow().tz_localize(None)
    panel["data_version"] = store.manifest().get("tables", {}).get("cb_daily", {}).get("version", "unknown")
    panel["source"] = "derived:factor_engine"
    panel["completeness_flag"] = np.where(panel["data_flags"] == "", "ok", "partial")
    return panel.reset_index(drop=True)


FACTOR_DESCRIPTIONS: Dict[str, str] = {
    "double_low": "收盘价 + 转股溢价率",
    "price_pct_250": "价格在过去250个交易日中的分位",
    "amount_5d": "近5个交易日成交额（估算）",
    "stock_mom_20": "正股20日动量",
    "stock_mom_60": "正股60日动量",
    "call_days_30": "近30个交易日满足强赎触发价的天数",
    "pure_bond_premium": "纯债溢价率",
    "conversion_premium": "转股溢价率",
}
