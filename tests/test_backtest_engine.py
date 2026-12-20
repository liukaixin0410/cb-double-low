"""回测引擎单元测试：验证 T+1 成交、成本扣减、退市结算与无未来函数。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cbquant.backtest.engine import BacktestConfig, BacktestEngine


def _panel(dates, prices_by_code, opens_by_code=None) -> pd.DataFrame:
    rows = []
    for code, closes in prices_by_code.items():
        opens = (opens_by_code or {}).get(code, closes)
        for d, c, o in zip(dates, closes, opens):
            rows.append(
                {
                    "cb_code": code,
                    "trade_date": pd.Timestamp(d),
                    "open": o,
                    "close": c,
                    "amount": 1e9,
                    "amount_5d": 1e9,
                    "double_low": 110.0,
                    "conversion_premium": 10.0,
                    "pure_bond_value": 95.0,
                    "pure_bond_premium": 5.0,
                    "conversion_price": 10.0,
                    "price_pct_250": 0.3,
                    "stock_close": 10.0,
                    "stock_mom_20": 0.0,
                    "stock_mom_60": 0.0,
                    "call_days_30": 0,
                    "days_to_maturity": 1000,
                    "call_announced": False,
                    "data_flags": "",
                    "rating": "AA",
                    "expire_date": pd.Timestamp("2030-01-01"),
                }
            )
    return pd.DataFrame(rows)


def _events(rows=None) -> pd.DataFrame:
    base = pd.DataFrame(
        columns=["cb_code", "event_type", "announce_date", "event_date", "available_date", "effective_date"]
    )
    if rows:
        base = pd.concat([base, pd.DataFrame(rows)], ignore_index=True)
    return base


def test_signal_executes_next_day_open():
    dates = pd.date_range("2020-01-01", periods=5, freq="B")
    panel = _panel(dates, {"110001": [100, 101, 102, 103, 104]},
                   {"110001": [99, 100, 105, 106, 107]})
    cfg = BacktestConfig(initial_cash=100_000, rebalance_days=1, slippage_bps=0, commission_rate=0,
                         strategy_weights={"low_price": 0.45, "double_low": 0.0})
    res = BacktestEngine(panel, _events(), cfg).run()
    buys = res.trades[res.trades["side"] == "buy"]
    assert not buys.empty
    # 第一天收盘产生信号，第二天开盘成交
    assert buys.iloc[0]["trade_date"] == dates[1]
    assert buys.iloc[0]["price"] == pytest.approx(100.0)


def test_slippage_and_commission_deducted():
    dates = pd.date_range("2020-01-01", periods=4, freq="B")
    panel = _panel(dates, {"110001": [100, 100, 100, 100]})
    cfg = BacktestConfig(initial_cash=100_000, rebalance_days=1, slippage_bps=10, commission_rate=0.001,
                         strategy_weights={"low_price": 0.45, "double_low": 0.0})
    res = BacktestEngine(panel, _events(), cfg).run()
    buy = res.trades[res.trades["side"] == "buy"].iloc[0]
    assert buy["price"] == pytest.approx(100 * (1 + 0.001))
    assert buy["fee"] == pytest.approx(buy["amount"] * 0.001)


def test_delisted_position_force_settled():
    dates = pd.date_range("2020-01-01", periods=6, freq="B")
    # 110001 只有前 4 天有行情，之后退市；110002 长期存在但价格过高被筛选剔除，
    # 仅用于把交易日历延续到退市日之后
    closes = [100, 100, 100, 100, np.nan, np.nan]
    panel = _panel(dates, {"110001": closes, "110002": [200] * 6})
    panel = panel.dropna(subset=["close"])
    cfg = BacktestConfig(initial_cash=100_000, rebalance_days=1,
                         strategy_weights={"low_price": 0.45, "double_low": 0.0})
    res = BacktestEngine(panel, _events(), cfg).run()
    sells = res.trades[res.trades["side"] == "sell"]
    assert not sells.empty
    assert sells.iloc[-1]["reason"].startswith("退市") or "强制结算" in sells.iloc[-1]["reason"]
    assert res.equity.iloc[-1]["equity"] == pytest.approx(res.equity.iloc[-1]["cash"], rel=1e-6)


def test_call_announced_triggers_exit_before_last_trade():
    dates = pd.date_range("2020-01-01", periods=8, freq="B")
    panel = _panel(dates, {"110001": [100] * 8})
    events = _events([
        {"cb_code": "110001", "event_type": "call_announce",
         "announce_date": dates[1], "available_date": dates[1], "effective_date": dates[1],
         "event_date": pd.NaT},
        {"cb_code": "110001", "event_type": "call_last_trade_date",
         "announce_date": dates[1], "available_date": dates[1], "effective_date": dates[1],
         "event_date": dates[4]},
    ])
    cfg = BacktestConfig(initial_cash=100_000, rebalance_days=3, call_exit_buffer_days=2,
                         strategy_weights={"low_price": 0.45, "double_low": 0.0})
    res = BacktestEngine(panel, events, cfg).run()
    sells = res.trades[res.trades["side"] == "sell"]
    risk_sells = sells[sells["reason"].str.contains("强赎")]
    assert not risk_sells.empty
    assert risk_sells.iloc[0]["trade_date"] <= dates[4]
