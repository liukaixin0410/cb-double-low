"""策略层：硬性筛选 + 两套排序（简单排序 / 100 分评分）。

首期默认走简单排序；评分作为第二层对比实验，两者在回测中对比样本外差异。
所有筛选条件都来自 PIT 数据，缺数据一律视为不满足，不给默认通过。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


# 转债评级由高到低的标准排序（东财评级口径）；BBB+ 为买入信用下限
RATING_ORDER = [
    "AAA", "AA+", "AA", "AA-", "A+", "A", "A-",
    "BBB+", "BBB", "BBB-", "BB+", "BB", "BB-",
    "B+", "B", "B-", "CCC", "CC", "C", "D",
]
MIN_RATING = "BBB+"


def rating_rank(rating: Optional[str]) -> Optional[int]:
    """评级在 RATING_ORDER 中的序号；空值或无法识别返回 None。"""
    key = str(rating or "").strip().upper()
    return RATING_ORDER.index(key) if key in RATING_ORDER else None


def is_rating_below(rating: Optional[str], threshold: str = MIN_RATING) -> Optional[bool]:
    """是否严格低于 threshold（如 BBB- 及以下）。评级缺失/无法识别返回 None。"""
    rank = rating_rank(rating)
    if rank is None:
        return None
    return rank > RATING_ORDER.index(threshold)


def is_st_stock_name(name: Optional[str]) -> bool:
    """正股简称是否带 ST 风险警示（含 *ST、S*ST、ST 等）。"""
    return isinstance(name, str) and "ST" in name.upper()


def credit_risk_reason(rating: Optional[str], stock_name: Optional[str]) -> Optional[str]:
    """信用硬规则命中原因；未命中返回 None。

    - 正股 ST：真实风险警示；
    - 评级低于 BBB+：真实低评级；
    - 评级缺失：无法判断，保守拦截（与“缺数据不满足硬筛选”一致），
      但评分层不把缺失伪装成 0 分。
    """
    if is_st_stock_name(stock_name):
        return "正股ST"
    rank = rating_rank(rating)
    if rank is None:
        return "评级缺失"
    if rank > RATING_ORDER.index(MIN_RATING):
        return f"评级低于{MIN_RATING}"
    return None


@dataclass
class StrategyConfig:
    name: str
    price_min: float = 90.0
    price_max: float = 120.0
    min_weeks_amount: float = 5_000_000.0   # 周成交额下限，amount_5d 为估算值
    min_remaining_days: int = 90           # 剩余期限 ≥3 个月
    require_rating: bool = False           # 免费源无历史评级，默认不启用
    min_rating: str = "A+"
    top_n: int = 10
    double_low_max: Optional[float] = None
    mode: str = "simple"                   # simple | score


@dataclass
class StrategyOutput:
    signals: pd.DataFrame
    rejected: Dict[str, int] = field(default_factory=dict)


def _reject_counts(mask: pd.Series) -> int:
    return int(mask.fillna(True).sum())


def filter_low_price(panel: pd.DataFrame) -> StrategyOutput:
    """低价增强：价格区间 + 流动性 + 剩余期限 + 强赎/退市排除。"""
    cfg = StrategyConfig(name="low_price", price_min=90.0, price_max=120.0, top_n=10)
    rejected: Dict[str, int] = {}

    base = panel.copy()
    rejected["价格区间外"] = _reject_counts(~base["close"].between(cfg.price_min, cfg.price_max))
    base = base[base["close"].between(cfg.price_min, cfg.price_max)]

    rejected["成交额不足"] = _reject_counts(base["amount_5d"] < cfg.min_weeks_amount)
    base = base[base["amount_5d"] >= cfg.min_weeks_amount]

    rejected["剩余期限不足"] = _reject_counts(base["days_to_maturity"] < cfg.min_remaining_days)
    base = base[base["days_to_maturity"] >= cfg.min_remaining_days]

    rejected["强赎执行阶段"] = _reject_counts(base["call_announced"])
    base = base[~base["call_announced"].astype(bool)]

    rejected["数据缺失"] = _reject_counts(base["data_flags"] != "")
    base = base[base["data_flags"] == ""]

    signals = base.sort_values(["close", "cb_code"]).head(cfg.top_n).copy()
    signals["strategy"] = "low_price"
    signals["rank"] = range(1, len(signals) + 1)
    return StrategyOutput(signals=signals, rejected=rejected)


def filter_double_low(
    panel: pd.DataFrame, stock_names: Optional[Dict[str, str]] = None
) -> StrategyOutput:
    """改良双低：信用硬门槛 + 双低值升序 + 可信度门槛。

    stock_names: {cb_code: 正股简称}，用于 ST 判定；panel 自带 stock_name
    列时优先使用。评级取 panel.rating 列（当前快照，非历史 PIT）。
    """
    cfg = StrategyConfig(
        name="double_low", price_min=0.0, price_max=1e9,
        min_weeks_amount=5_000_000.0, min_remaining_days=90, top_n=10,
    )
    base = panel.copy()
    rejected: Dict[str, int] = {}

    # 信用硬门槛：正股 ST 或评级低于 BBB+（评级缺失同样拦截）
    if "stock_name" in base.columns:
        name_series = base["stock_name"]
    else:
        name_series = base["cb_code"].map(stock_names or {})
    rating_series = base["rating"] if "rating" in base.columns else pd.Series(None, index=base.index)
    credit_bad = [
        credit_risk_reason(rating, name) is not None
        for rating, name in zip(rating_series, name_series)
    ]
    rejected["ST或评级低于BBB+"] = int(pd.Series(credit_bad, index=base.index).sum())
    base = base[~pd.Series(credit_bad, index=base.index)]

    rejected["强赎执行阶段"] = _reject_counts(base["call_announced"])
    base = base[~base["call_announced"].astype(bool)]

    rejected["数据缺失"] = _reject_counts(base["data_flags"] != "")
    base = base[base["data_flags"] == ""]

    rejected["成交额不足"] = _reject_counts(base["amount_5d"] < cfg.min_weeks_amount)
    base = base[base["amount_5d"] >= cfg.min_weeks_amount]

    rejected["剩余期限不足"] = _reject_counts(base["days_to_maturity"] < cfg.min_remaining_days)
    base = base[base["days_to_maturity"] >= cfg.min_remaining_days]

    rejected["双低值缺失"] = _reject_counts(base["double_low"].isna())
    base = base[base["double_low"].notna()]

    signals = base.sort_values(["double_low", "cb_code"]).head(cfg.top_n).copy()
    signals["strategy"] = "double_low"
    signals["rank"] = range(1, len(signals) + 1)
    return StrategyOutput(signals=signals, rejected=rejected)


def grade_of(score: float) -> str:
    if score >= 85:
        return "S"
    if score >= 75:
        return "A"
    if score >= 65:
        return "B"
    if score >= 55:
        return "C"
    return "D"


def score_double_low(detail: dict, stock: Optional[dict] = None) -> dict:
    """改良双低的 100 分评分（PRD 5.2 权重）。

    数据缺口处理：到期收益率未接入计 0；正股基本面用当前快照（非历史值）。
    返回总分、等级与分项明细，页面直接展示，不参与回测排序。
    """
    stock = stock or {}
    price = detail.get("price")
    premium = detail.get("premium")
    double_low = detail.get("double_low")
    pure = detail.get("pure_bond_value")
    pct = detail.get("price_pct_250")
    amount = detail.get("amount_5d")
    call_days = detail.get("call_days_30")
    rating = (detail.get("rating") or "").strip()

    parts: List[Dict[str, float]] = []

    def add(name: str, score: float, full: float, counted: bool) -> None:
        parts.append({"name": name, "score": round(score, 1), "max": full, "counted": counted})

    # 1) 双低值 15 + 价格历史分位 10（满分 25）
    s = 0.0
    if double_low is not None:
        s += 15 if double_low <= 110 else 12 if double_low <= 120 else 8 if double_low <= 130 else 4 if double_low <= 140 else 0
    if pct is not None:
        s += 10 if pct <= 0.2 else 8 if pct <= 0.4 else 5 if pct <= 0.6 else 2 if pct <= 0.8 else 0
    add("双低值与价格分位", s, 25, double_low is not None)

    # 2) 纯债价值与债底保护 20（到期收益率未接入，按债底覆盖折算）
    s = 0.0
    if pure and price:
        cushion = pure / price
        s = 20 if cushion >= 0.95 else 15 if cushion >= 0.90 else 8 if cushion >= 0.85 else 0
    add("纯债价值/债底（YTM 未接入）", s, 20, bool(pure and price))

    # 3) 正股基本面 15（ROE 8 + PE 7，当前快照）
    s = 0.0
    roe = stock.get("roe")
    pe = stock.get("pe_ttm")
    if roe is not None:
        s += 8 if roe >= 15 else 6 if roe >= 10 else 4 if roe >= 5 else 2 if roe >= 0 else 0
    if pe is not None:
        s += 7 if 0 < pe <= 15 else 5 if pe <= 30 else 3 if pe <= 50 else 0
    add("正股基本面（当前快照）", s, (8 if roe is not None else 0) + (7 if pe is not None else 0),
        roe is not None or pe is not None)

    # 4) 转股溢价率 15
    s = 0.0
    if premium is not None:
        s = 15 if premium <= 10 else 12 if premium <= 20 else 8 if premium <= 30 else 4 if premium <= 50 else 0
    add("转股溢价率", s, 15, premium is not None)

    # 5) 流动性 10
    s = 0.0
    if amount is not None:
        s = 10 if amount >= 1e8 else 8 if amount >= 5e7 else 5 if amount >= 2e7 else 3 if amount >= 5e6 else 0
    add("流动性", s, 10, amount is not None)

    # 6) 信用与偿债能力 10（当前评级 + 正股 ST 硬规则）
    rating_score_table = {
        "AAA": 10, "AA+": 8, "AA": 6, "AA-": 4.5, "A+": 3, "A": 2, "A-": 1, "BBB+": 0.5,
    }
    stock_name = stock.get("stock_name")
    st_flag = is_st_stock_name(stock_name)
    below = is_rating_below(rating)  # None 表示评级缺失
    if st_flag or below is True:
        # 真实风险：信用项 0 分且计入分母，避免总分被缺失/低分项抬高
        reasons = []
        if st_flag:
            reasons.append("正股ST")
        if below is True:
            reasons.append(f"评级{rating.upper()}")
        add(f"信用与偿债能力（{'；'.join(reasons)}）", 0, 10, True)
    elif below is None:
        # 评级缺失：不把“缺数据”伪装成 0 分，维持剔除分母
        add("信用与偿债能力（评级缺失）", 0, 10, False)
    else:
        add("信用与偿债能力（当前评级）", rating_score_table.get(rating, 0), 10, True)

    # 7) 条款风险 5（近 30 日强赎触发天数越少越好）
    s = 0.0
    if call_days is not None:
        s = 5 if call_days <= 3 else 3 if call_days <= 7 else 1 if call_days <= 12 else 0
    add("条款风险", s, 5, call_days is not None)

    raw = sum(p["score"] for p in parts)
    available = sum(p["max"] for p in parts if p["counted"])
    if not available:
        return {"total": None, "raw": 0.0, "available": 0, "grade": "—", "buy_line": False, "parts": parts}
    total = round(raw / available * 100, 1)
    return {
        "total": total,
        "raw": round(raw, 1),
        "available": available,
        "grade": grade_of(total),
        "buy_line": total >= 70,
        "parts": parts,
    }


def score_low_price(row: pd.Series) -> float:
    """100 分评分（第二层对比实验）。权重按 PRD 5.1，分数边界固定可复现。"""
    score = 0.0
    # 价格及历史分位 20
    price = row.get("close")
    if pd.notna(price):
        if price <= 100:
            score += 12
        elif price <= 110:
            score += 9
        elif price <= 120:
            score += 5
    pct = row.get("price_pct_250")
    if pd.notna(pct):
        score += 4 if pct <= 0.2 else 6 if pct <= 0.5 else 2 if pct <= 0.8 else 0

    # 纯债价值与债底保护 20
    pure = row.get("pure_bond_value")
    if pd.notna(pure) and pd.notna(price) and price > 0:
        cushion = pure / price
        score += 20 if cushion >= 0.95 else 15 if cushion >= 0.9 else 8 if cushion >= 0.85 else 0
    else:
        score += 0

    # 到期收益率 15：免费源不可得，明确给 0 并在报告中披露
    score += 0

    # 正股基本面 15：财务数据未接入，明确给 0
    score += 0

    # 评级与偿债能力 15：历史评级不可得，用当前评级作弱代理，仅在严格筛选时使用
    rating = str(row.get("rating") or "")
    rating_score = {"AAA": 15, "AA+": 13, "AA": 11, "AA-": 9, "A+": 6, "A": 3}.get(rating, 0)
    score += rating_score

    # 流动性 10
    amount = row.get("amount_5d")
    if pd.notna(amount):
        score += 10 if amount >= 5e7 else 7 if amount >= 1e7 else 4 if amount >= 5e6 else 0

    # 条款风险 5：强赎进度越低越好
    call_days = row.get("call_days_30")
    if pd.notna(call_days):
        score += 5 if call_days <= 3 else 3 if call_days <= 7 else 1 if call_days <= 12 else 0

    return score
