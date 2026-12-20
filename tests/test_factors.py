"""因子计算单元测试：用人工构造的小样本核对每个因子的数值。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cbquant.factor import engine


def test_double_low():
    close = pd.Series([100.0, 110.0])
    premium = pd.Series([10.0, 5.0])
    assert engine.double_low(close, premium).tolist() == [110.0, 115.0]


def test_price_percentile_bounds():
    close = pd.Series(np.arange(1, 31, dtype=float))
    pct = engine.price_percentile(close, window=30, min_periods=30)
    assert np.isnan(pct.iloc[28])          # 窗口未满足
    assert pct.iloc[29] == 1.0             # 最高点为 100 分位


def test_price_percentile_middle():
    close = pd.Series([10, 20, 30, 40, 50, 25], dtype=float)
    pct = engine.price_percentile(close, window=6, min_periods=6)
    # 25 在 [10,20,30,40,50,25] 中不大于它的有 3 个 → 0.5
    assert pct.iloc[5] == 0.5


def test_momentum():
    close = pd.Series([100.0, 100.0, 110.0])
    mom = engine.momentum(close, 2)
    assert abs(mom.iloc[2] - 0.10) < 1e-9


def test_call_progress_counts_trigger_days():
    stock = pd.Series([10, 13.5, 12, 13.1, 14])
    conv = pd.Series([10, 10, 10, 10, 10])
    days = engine.call_progress(stock, conv, window=30, ratio=1.3)
    # 触发条件：>= 13.0 → 第2、4、5 天
    assert days.tolist() == [0, 1, 1, 2, 3]


def test_call_progress_nan_when_conversion_price_missing():
    stock = pd.Series([10, 14])
    conv = pd.Series([10, np.nan])
    days = engine.call_progress(stock, conv, window=30, ratio=1.3)
    assert days.tolist() == [0, 0]
