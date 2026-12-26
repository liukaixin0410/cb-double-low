"""收盘价长历史库：5 年窗口截取、代码归一化与增量合并。"""
from __future__ import annotations

import unittest

import pandas as pd

from cbquant.data.history import (
    merge_closes,
    normalize_close_frame,
    select_close_series,
)


def _hist(rows):
    return normalize_close_frame(pd.DataFrame(rows, columns=["cb_code", "trade_date", "close"]))


class SelectSeriesTest(unittest.TestCase):
    def setUp(self):
        # 2019 年至今的连续月度点，覆盖 5 年窗口内外
        self.hist = _hist([
            ("110001", "2019-01-02", 90.0),
            ("110001", "2021-12-31", 95.0),
            ("110001", "2022-01-04", 96.0),
            ("110001", "2026-12-25", 120.5),
            ("110002", "2023-06-01", 100.0),
        ])

    def test_window_clips_to_last_five_years(self):
        series = select_close_series(self.hist, "110001", "2026-12-25", years=5)
        dates = [p[0] for p in series]
        self.assertEqual(dates[0], "2021-12-31")
        self.assertEqual(dates[-1], "2026-12-25")
        self.assertEqual(len(series), 3)
        self.assertNotIn("2019-01-02", dates)

    def test_code_is_zero_padded(self):
        series = select_close_series(self.hist, 110002, "2026-12-25", years=5)
        self.assertEqual(series, [["2023-06-01", 100.0]])

    def test_unknown_code_returns_empty(self):
        self.assertEqual(select_close_series(self.hist, "999999", "2026-12-25"), [])

    def test_empty_hist(self):
        self.assertEqual(select_close_series(None, "110001", "2026-12-25"), [])
        self.assertEqual(select_close_series(pd.DataFrame(), "110001", "2026-12-25"), [])

    def test_end_date_caps_future_rows(self):
        series = select_close_series(self.hist, "110001", "2022-01-04", years=5)
        # 截止日之后的 2026 行不得出现；5 年窗口回溯到 2017，2019 行保留
        self.assertEqual(
            [p[0] for p in series],
            ["2019-01-02", "2021-12-31", "2022-01-04"],
        )

    def test_short_history_returns_listing_since(self):
        # 上市不足 5 年：返回全部，不伪造更早数据
        series = select_close_series(self.hist, "110002", "2026-12-25", years=5)
        self.assertEqual(len(series), 1)


class MergeClosesTest(unittest.TestCase):
    def test_upsert_dedup_and_clean(self):
        hist = _hist([
            ("110001", "2026-12-24", 100.0),
            ("110001", "2026-12-25", 101.0),
        ])
        merged = merge_closes(hist, [
            {"cb_code": 110001, "trade_date": "2026-12-25", "close": 102.0},  # 覆盖
            {"cb_code": "110001", "trade_date": "2026-12-26", "close": 103.0},
            {"cb_code": "110001", "trade_date": "bad-date", "close": 1},
            {"cb_code": "110001", "trade_date": "2026-12-27", "close": None},
        ])
        rows = merged[merged["cb_code"] == "110001"].sort_values("trade_date")
        self.assertEqual(len(rows), 3)
        latest = rows.iloc[-2]  # 12-25 被覆盖为 102
        self.assertAlmostEqual(latest["close"], 102.0)
        self.assertEqual(rows.iloc[-1]["trade_date"], pd.Timestamp("2026-12-26"))

    def test_merge_into_none(self):
        merged = merge_closes(None, [{"cb_code": "110001", "trade_date": "2026-12-25", "close": 100}])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged.iloc[0]["cb_code"], "110001")


if __name__ == "__main__":
    unittest.main()
