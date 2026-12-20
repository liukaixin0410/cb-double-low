"""改良双低评分：分档边界与缺失数据的折算口径。"""
from cbquant.strategy.rules import grade_of, score_double_low

GOOD = {
    "price": 95.0, "premium": 8.0, "double_low": 103.0,
    "pure_bond_value": 95.0, "price_pct_250": 0.1,
    "amount_5d": 2e8, "call_days_30": 0, "rating": "AA",
}
GOOD_STOCK = {"roe": 18.0, "pe_ttm": 12.0}


def test_full_data_scores_all_sections():
    result = score_double_low(GOOD, GOOD_STOCK)
    assert result["available"] == 100
    assert result["total"] == 96.0  # AA 级信用项 6/10，其余满分
    assert result["buy_line"] is True
    assert result["grade"] == "S"


def test_missing_sections_are_excluded_from_denominator():
    row = dict(GOOD, rating=None, call_days_30=None)
    result = score_double_low(row, {"pe_ttm": 20.0})
    # 信用 10 + 条款 5 + ROE 8 三项无数据，分母剩 77
    assert result["available"] == 77
    assert result["parts"][-2]["counted"] is False
    assert result["total"] == round(result["raw"] / 77 * 100, 1)


def test_no_data_returns_none_instead_of_zero():
    result = score_double_low({}, None)
    assert result["available"] == 0
    assert result["total"] is None
    assert result["grade"] == "—"


def test_grade_thresholds():
    assert grade_of(85) == "S"
    assert grade_of(84.9) == "A"
    assert grade_of(75) == "A"
    assert grade_of(65) == "B"
    assert grade_of(55) == "C"
    assert grade_of(54.9) == "D"
