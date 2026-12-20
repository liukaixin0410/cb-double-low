"""point-in-time 数据契约。

任何入库的历史表都必须满足本模块定义的字段约束，否则 store 拒绝落盘。
这是回测可信度的第一道闸门：宁可入库失败，不可写入无法追溯的数据。
"""
from __future__ import annotations

from typing import Dict, List

import pandas as pd

# PIT 五要素 + 来源 + 完整性标记
PIT_REQUIRED: List[str] = [
    "effective_date",   # 事件发生/生效日
    "available_date",   # 市场可获得日（公告日/披露日），回测读取闸门
    "ingest_time",      # 系统入库时间
    "data_version",     # 数据版本号
    "source",           # 数据来源标识
    "completeness_flag",  # ok / partial / missing
]

TABLE_SPECS: Dict[str, List[str]] = {
    "cb_basic": [
        "cb_code", "cb_name", "stock_code", "stock_name",
        "list_date", "delist_date", "expire_date", "issue_size",
        "rating", "initial_conversion_price", "conversion_price",
        "redeem_clause", "resale_clause", "coupon_desc", "market",
    ],
    "cb_daily": [
        "cb_code", "trade_date", "open", "high", "low", "close",
        "volume", "amount", "pct_chg", "turnover",
    ],
    "cb_valuation": [
        "cb_code", "trade_date", "close", "conversion_value",
        "pure_bond_value", "conversion_premium", "pure_bond_premium",
        "conversion_price",
    ],
    "stock_daily": [
        "stock_code", "trade_date", "open", "high", "low", "close",
        "volume", "amount", "pct_chg", "turnover",
    ],
    "index_daily": [
        "index_code", "trade_date", "open", "high", "low", "close",
        "volume", "amount", "pct_chg",
    ],
    "cb_event": [
        "cb_code", "event_type", "announce_date", "event_date", "detail",
    ],
    "trading_calendar": [
        "trade_date", "is_open",
    ],
}

# 每张表用于去重的业务主键
PRIMARY_KEYS: Dict[str, List[str]] = {
    "cb_basic": ["cb_code"],
    "cb_daily": ["cb_code", "trade_date"],
    "cb_valuation": ["cb_code", "trade_date"],
    "stock_daily": ["stock_code", "trade_date"],
    "index_daily": ["index_code", "trade_date"],
    "cb_event": ["cb_code", "event_type", "announce_date", "event_date"],
    "trading_calendar": ["trade_date"],
}

# 允许为空的字段（其余业务字段为空时 completeness_flag 记 partial）
NULLABLE_BY_TABLE: Dict[str, List[str]] = {
    "cb_basic": [
        "delist_date", "rating", "redeem_clause", "resale_clause",
        "coupon_desc", "conversion_price", "stock_name",
    ],
    "cb_daily": ["volume", "amount", "turnover", "pct_chg"],
    "cb_valuation": [
        "conversion_value", "pure_bond_value", "conversion_premium",
        "pure_bond_premium", "conversion_price",
    ],
    "stock_daily": ["volume", "amount", "turnover", "pct_chg"],
    "index_daily": ["volume", "amount", "pct_chg"],
    "cb_event": ["event_date", "detail"],
}


class SchemaError(ValueError):
    """表结构不满足 PIT 契约。"""


def validate(table: str, df: pd.DataFrame) -> pd.DataFrame:
    """校验并规范化一张历史表，返回带 completeness_flag 的副本。"""
    if table not in TABLE_SPECS:
        raise SchemaError(f"未登记的表：{table}")
    if df is None or df.empty:
        raise SchemaError(f"{table}: 空表拒绝入库（不允许用空数据覆盖历史）")

    missing_pit = [c for c in PIT_REQUIRED if c not in df.columns]
    if missing_pit:
        raise SchemaError(f"{table}: 缺少 PIT 字段 {missing_pit}")

    missing_biz = [c for c in TABLE_SPECS[table] if c not in df.columns]
    if missing_biz:
        raise SchemaError(f"{table}: 缺少业务字段 {missing_biz}")

    out = df.copy()
    for col in ("effective_date", "available_date"):
        out[col] = pd.to_datetime(out[col], errors="coerce").dt.normalize()
        if out[col].isna().any():
            raise SchemaError(f"{table}: {col} 存在无法解析的日期")

    # 行情类数据：可获得日不得早于生效日（否则说明日期写反）
    # 事件类数据：公告日可以早于事件生效日（提前公告是常态），不做该限制
    if table != "cb_event" and (out["available_date"] < out["effective_date"]).any():
        bad = out.loc[out["available_date"] < out["effective_date"], ["effective_date", "available_date"]]
        raise SchemaError(f"{table}: available_date 早于 effective_date，共 {len(bad)} 行")

    if out["data_version"].isna().any() or (out["data_version"].astype(str).str.len() == 0).any():
        raise SchemaError(f"{table}: data_version 不得为空")
    if out["source"].isna().any():
        raise SchemaError(f"{table}: source 不得为空")

    keys = PRIMARY_KEYS[table]
    dup = out.duplicated(subset=keys).sum()
    if dup:
        raise SchemaError(f"{table}: 主键 {keys} 重复 {dup} 行")

    # 完整性标记：业务字段缺值即 partial，不静默当 ok
    nullable = set(NULLABLE_BY_TABLE.get(table, []))
    check_cols = [c for c in TABLE_SPECS[table] if c not in nullable]
    flag = out["completeness_flag"].astype(str).where(out["completeness_flag"].notna(), "ok")
    partial_mask = out[check_cols].isna().any(axis=1)
    flag = flag.mask(partial_mask, "partial")
    out["completeness_flag"] = flag

    return out.sort_values(keys).reset_index(drop=True)


def assert_pit_read(df: pd.DataFrame, trade_date) -> pd.DataFrame:
    """读取闸门：任何越过 trade_date 的记录都说明引擎写错了，直接报错而非静默过滤。"""
    gate = pd.Timestamp(trade_date).normalize()
    bad = df["available_date"] > gate
    if bad.any():
        raise SchemaError(
            f"PIT 违规：{int(bad.sum())} 行 available_date 晚于 {gate.date()}，"
            "回测引擎不得读取未来数据"
        )
    return df
