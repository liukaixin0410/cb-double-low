"""信用硬规则：ST / 评级低于 BBB+ 移出买入榜，信用项 0 分计入分母。"""
from __future__ import annotations

import unittest

import pandas as pd

from cbquant.strategy.rules import (
    credit_risk_reason,
    filter_double_low,
    is_rating_below,
    is_st_stock_name,
    score_double_low,
)

GOOD = {
    "price": 95.0, "premium": 8.0, "double_low": 103.0,
    "pure_bond_value": 95.0, "price_pct_250": 0.1,
    "amount_5d": 2e8, "call_days_30": 0, "rating": "AA",
}
STOCK = {"roe": 18.0, "pe_ttm": 12.0, "stock_name": "正常公司"}


def _row(code, rating="AA", name="正常公司", **overrides):
    row = {
        "cb_code": code,
        "cb_name": f"转债{code}",
        "stock_name": name,
        "rating": rating,
        "close": 120.0,
        "amount_5d": 1e7,
        "days_to_maturity": 1000,
        "call_announced": 0,
        "data_flags": "",
        "double_low": 140.0,
    }
    row.update(overrides)
    return row


class RatingThresholdTest(unittest.TestCase):
    def test_rating_order(self):
        self.assertFalse(is_rating_below("BBB+", "BBB+"))
        self.assertTrue(is_rating_below("BBB-", "BBB+"))
        self.assertTrue(is_rating_below("CC", "BBB+"))
        self.assertFalse(is_rating_below("AAA", "BBB+"))

    def test_missing_rating_is_none(self):
        self.assertIsNone(is_rating_below(None))
        self.assertIsNone(is_rating_below(""))

    def test_st_name_detection(self):
        self.assertTrue(is_st_stock_name("*ST闻泰"))
        self.assertTrue(is_st_stock_name("ST科蓝"))
        self.assertFalse(is_st_stock_name("闻泰科技"))
        self.assertFalse(is_st_stock_name(None))

    def test_reason_priority(self):
        self.assertEqual(credit_risk_reason("A-", "*ST三房"), "正股ST")
        self.assertEqual(credit_risk_reason("BBB-", "闻泰科技"), "评级低于BBB+")
        self.assertEqual(credit_risk_reason(None, "正常公司"), "评级缺失")
        self.assertIsNone(credit_risk_reason("AA", "正常公司"))


class ScoreCreditItemTest(unittest.TestCase):
    def _score(self, rating, name):
        detail = dict(GOOD, rating=rating)
        stock = dict(STOCK, stock_name=name)
        result = score_double_low(detail, stock)
        credit = next(it for it in result["parts"] if it["name"].startswith("信用"))
        return result, credit

    def test_st_gets_zero_counted(self):
        result, credit = self._score("A-", "*ST三房")
        self.assertEqual(credit["score"], 0)
        self.assertEqual(credit["max"], 10)
        self.assertTrue(credit["counted"])
        self.assertIn("正股ST", credit["name"])
        # 其余六项满分 90，信用项 0 计入分母 → 90.0，而不是被剔出分母后的 100
        self.assertEqual(result["available"], 100)
        self.assertEqual(result["total"], 90.0)

    def test_low_rating_gets_zero_counted(self):
        result, credit = self._score("BBB-", "闻泰科技")
        self.assertEqual(credit["score"], 0)
        self.assertTrue(credit["counted"])
        self.assertIn("评级BBB-", credit["name"])
        self.assertEqual(result["available"], 100)
        self.assertEqual(result["total"], 90.0)

    def test_missing_rating_not_counted(self):
        result, credit = self._score(None, "正常公司")
        self.assertFalse(credit["counted"])
        self.assertIn("评级缺失", credit["name"])
        # 信用项剔出分母：90/90 = 100，不把缺数据当成 0 分
        self.assertEqual(result["available"], 90)
        self.assertEqual(result["total"], 100.0)

    def test_normal_rating_scored(self):
        result, credit = self._score("AA", "正常公司")
        self.assertTrue(credit["counted"])
        self.assertEqual(credit["score"], 6.0)
        self.assertEqual(result["total"], 96.0)


class FilterHardGateTest(unittest.TestCase):
    def setUp(self):
        self.panel = pd.DataFrame([
            _row("110081", rating="BBB-", name="闻泰科技"),
            _row("110092", rating="A-", name="*ST三房"),
            _row("127093", rating="A", name="ST章鼓"),
            _row("118020", rating="BBB", name="芳源股份"),
            _row("123456", rating="AA", name="正常公司"),
        ])
        self.names = {
            "110081": "闻泰科技", "110092": "*ST三房", "127093": "ST章鼓",
            "118020": "芳源股份", "123456": "正常公司",
        }

    def test_credit_gate_removes_risky_bonds(self):
        result = filter_double_low(self.panel, stock_names=self.names)
        codes = set(result.signals["cb_code"].tolist())
        self.assertEqual(codes, {"123456"})
        self.assertEqual(result.rejected["ST或评级低于BBB+"], 4)

    def test_panel_stock_name_column_takes_precedence(self):
        result = filter_double_low(self.panel)
        codes = set(result.signals["cb_code"].tolist())
        self.assertEqual(codes, {"123456"})

    def test_missing_rating_is_conservative_blocked(self):
        panel = pd.DataFrame([_row("123457", rating=None, name="未知评级公司")])
        result = filter_double_low(panel, stock_names={"123457": "未知评级公司"})
        self.assertTrue(result.signals.empty)
        self.assertEqual(result.rejected["ST或评级低于BBB+"], 1)


if __name__ == "__main__":
    unittest.main()
