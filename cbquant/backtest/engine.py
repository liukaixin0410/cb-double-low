"""事件驱动回测引擎。

硬原则（PRD 第 6 节）：
1. 当日收盘产生的信号，下一交易日开盘执行
2. 停牌/无成交时不假设按理想价格成交
3. 已强赎、已退市、已到期按真实事件处理，不从历史中删除
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from cbquant.backtest import metrics


@dataclass
class BacktestConfig:
    initial_cash: float = 200_000.0
    commission_rate: float = 0.0001
    min_commission: float = 0.0
    slippage_bps: float = 5.0
    lot_size: int = 10
    max_participation: float = 0.10      # 单笔不超过当日成交额 10%
    rebalance_days: int = 14
    call_exit_buffer_days: int = 5       # 最后交易日前 N 个交易日卖出
    max_pending_days: int = 3
    limit_move_skip: float = 0.15        # 次日跳空超过 15% 不追价
    strategy_weights: Dict[str, float] = field(
        default_factory=lambda: {"low_price": 0.45, "double_low": 0.45}
    )


@dataclass
class BacktestResult:
    equity: pd.DataFrame
    trades: pd.DataFrame
    holdings: pd.DataFrame
    performance: metrics.Performance
    skipped: List[dict] = field(default_factory=list)


class BacktestEngine:
    def __init__(self, panel: pd.DataFrame, events: pd.DataFrame, config: Optional[BacktestConfig] = None) -> None:
        self.cfg = config or BacktestConfig()
        self.events = events.copy()
        self.panel = self._enrich(panel)

        self.close = self.panel.pivot_table(index="trade_date", columns="cb_code", values="close")
        self.open = self.panel.pivot_table(index="trade_date", columns="cb_code", values="open")
        self.amount = self.panel.pivot_table(index="trade_date", columns="cb_code", values="amount")
        self.calendar = pd.Index(sorted(self.panel["trade_date"].unique()))
        self.panel_by_date = {d: g.set_index("cb_code") for d, g in self.panel.groupby("trade_date")}

        self.last_trade_map = self._last_trade_dates()
        self.call_announce_map = self._event_first_dates("call_announce")

    # ---------------- 预处理 ----------------
    def _event_first_dates(self, event_type: str) -> pd.Series:
        ev = self.events[self.events["event_type"] == event_type]
        if ev.empty:
            return pd.Series(dtype="datetime64[ns]")
        return ev.groupby("cb_code")["available_date"].min()

    def _last_trade_dates(self) -> pd.Series:
        ev = self.events[self.events["event_type"] == "call_last_trade_date"].dropna(subset=["event_date"])
        if ev.empty:
            return pd.Series(dtype="datetime64[ns]")
        return ev.groupby("cb_code")["event_date"].max()

    def _enrich(self, panel: pd.DataFrame) -> pd.DataFrame:
        panel = panel.copy()
        call_first = self._event_first_dates("call_announce")
        panel["call_announced"] = panel["cb_code"].map(call_first)
        panel["call_announced"] = panel["call_announced"].notna() & (
            panel["trade_date"] >= panel["call_announced"]
        )
        return panel

    # ---------------- 主循环 ----------------
    def run(self) -> BacktestResult:
        cash = self.cfg.initial_cash
        positions: Dict[str, dict] = {}
        pending: List[dict] = []
        equity_rows, trade_rows, holding_rows, skipped = [], [], [], []

        dates = list(self.calendar)
        last_rebalance_idx = -10**9

        for idx, date in enumerate(dates):
            # 1) 先执行昨日挂单（今日开盘价）
            cash = self._execute_pending(date, pending, positions, cash, trade_rows, skipped)

            # 2) 事件处理：退市/到期在前一日已无法交易，按最后一根K线结算
            cash = self._settle_delisted(date, positions, cash, trade_rows, skipped)

            # 3) 收盘估值
            market_value = self._mark_to_market(date, positions)
            equity_rows.append({"trade_date": date, "cash": cash, "market_value": market_value,
                                "equity": cash + market_value, "positions": len(positions)})
            holding_rows.extend(self._holding_snapshot(date, positions))

            # 4) 风险退出：强赎进入最后 N 个交易日
            self._risk_exits(date, positions, pending)

            # 5) 调仓
            if idx - last_rebalance_idx >= self.cfg.rebalance_days:
                targets = self._targets(date)
                if targets is not None:
                    self._build_orders(date, targets, positions, cash + market_value, pending)
                    last_rebalance_idx = idx

        equity = pd.DataFrame(equity_rows)
        trades = pd.DataFrame(trade_rows)
        holdings = pd.DataFrame(holding_rows)
        perf = metrics.compute_performance(equity, trades, self.cfg.initial_cash)
        return BacktestResult(equity=equity, trades=trades, holdings=holdings,
                              performance=perf, skipped=skipped)

    # ---------------- 交易执行 ----------------
    def _tradable_bar(self, date, code) -> Optional[pd.Series]:
        if code not in self.close.columns:
            return None
        if date not in self.close.index:
            return None
        close = self.close.at[date, code]
        if pd.isna(close):
            return None
        bar = {
            "open": self.open.at[date, code] if code in self.open.columns else np.nan,
            "close": close,
            "amount": self.amount.at[date, code] if code in self.amount.columns else np.nan,
        }
        if pd.isna(bar["open"]):
            bar["open"] = close
        return bar

    def _execute_pending(self, date, pending: List[dict], positions: Dict[str, dict], cash: float,
                         trade_rows: List[dict], skipped: List[dict]) -> float:
        still: List[dict] = []
        for order in pending:
            code = order["cb_code"]
            bar = self._tradable_bar(date, code)
            if bar is None:
                order["wait"] += 1
                if order["wait"] <= self.cfg.max_pending_days:
                    still.append(order)
                else:
                    skipped.append({"date": date, "code": code, "reason": "连续无行情，订单作废"})
                continue

            price = bar["open"]
            slip = self.cfg.slippage_bps / 10_000.0
            if order["side"] == "buy":
                # 跳空过大不追价
                prev_close = order.get("signal_close")
                if prev_close and price > prev_close * (1 + self.cfg.limit_move_skip):
                    skipped.append({"date": date, "code": code, "reason": "次日跳空过大，放弃买入"})
                    continue
                exec_price = price * (1 + slip)
                budget = min(order["amount"], cash)
                if budget <= 0:
                    continue
                amt = bar["amount"]
                liquidity_cap = amt * self.cfg.max_participation if pd.notna(amt) else np.inf
                budget = min(budget, liquidity_cap)
                shares = int(budget / exec_price // self.cfg.lot_size) * self.cfg.lot_size
                if shares <= 0:
                    skipped.append({"date": date, "code": code, "reason": "资金或流动性不足"})
                    continue
                gross = shares * exec_price
                fee = max(gross * self.cfg.commission_rate, self.cfg.min_commission)
                if gross + fee > cash:
                    shares = int((cash - fee) / exec_price // self.cfg.lot_size) * self.cfg.lot_size
                    if shares <= 0:
                        continue
                    gross = shares * exec_price
                    fee = max(gross * self.cfg.commission_rate, self.cfg.min_commission)
                cash -= gross + fee
                pos = positions.setdefault(code, {"shares": 0, "cost": 0.0, "strategy": order.get("strategy", "")})
                pos["shares"] += shares
                pos["cost"] += gross + fee
                trade_rows.append({"trade_date": date, "cb_code": code, "side": "buy", "shares": shares,
                                   "price": exec_price, "amount": gross, "fee": fee, "pnl": np.nan,
                                   "strategy": order.get("strategy", ""), "reason": order.get("reason", "")})
            else:
                pos = positions.get(code)
                if not pos or pos["shares"] <= 0:
                    continue
                exec_price = price * (1 - slip)
                shares = pos["shares"] if order.get("amount", 0) >= 1e18 else min(pos["shares"], int(
                    order["amount"] / exec_price // self.cfg.lot_size) * self.cfg.lot_size)
                amt = bar["amount"]
                if pd.notna(amt):
                    shares = min(shares, int(amt * self.cfg.max_participation / exec_price
                                             // self.cfg.lot_size) * self.cfg.lot_size)
                if shares <= 0:
                    skipped.append({"date": date, "code": code, "reason": "流动性不足，卖出未成交"})
                    continue
                gross = shares * exec_price
                fee = max(gross * self.cfg.commission_rate, self.cfg.min_commission)
                cost_part = pos["cost"] * shares / pos["shares"]
                pnl = gross - fee - cost_part
                cash += gross - fee
                pos["shares"] -= shares
                pos["cost"] -= cost_part
                trade_rows.append({"trade_date": date, "cb_code": code, "side": "sell", "shares": shares,
                                   "price": exec_price, "amount": gross, "fee": fee, "pnl": pnl,
                                   "strategy": pos.get("strategy", ""), "reason": order.get("reason", "")})
                if pos["shares"] <= 0:
                    positions.pop(code, None)
        pending[:] = still
        return cash

    def _settle_delisted(self, date, positions, cash, trade_rows, skipped) -> float:
        for code in list(positions.keys()):
            pos = positions[code]
            if code in self.close.columns:
                last_bar = self.close[code].dropna()
                last_date = last_bar.index.max() if len(last_bar) else None
            else:
                last_date = None
            if last_date is not None and date > last_date:
                # 最后一个交易日之后仍有持仓 → 按最后收盘价强制结算
                price = float(last_bar.loc[last_date])
                gross = pos["shares"] * price
                cost_part = pos["cost"]
                cash += gross
                trade_rows.append({"trade_date": date, "cb_code": code, "side": "sell", "shares": pos["shares"],
                                   "price": price, "amount": gross, "fee": 0.0,
                                   "pnl": gross - cost_part, "strategy": pos.get("strategy", ""),
                                   "reason": "退市/到期强制结算（按最后收盘价，近似兑付价）"})
                skipped.append({"date": date, "code": code, "reason": "持仓到最后一个交易日之后，强制结算"})
                positions.pop(code, None)
        return cash

    def _mark_to_market(self, date, positions) -> float:
        total = 0.0
        for code, pos in positions.items():
            price = None
            if code in self.close.columns:
                series = self.close[code].dropna()
                if len(series) and series.index.min() <= date:
                    prior = series[series.index <= date]
                    if len(prior):
                        price = float(prior.iloc[-1])
            if price is None:
                price = pos["cost"] / pos["shares"] if pos["shares"] else 0.0
            total += pos["shares"] * price
        return total

    def _holding_snapshot(self, date, positions) -> List[dict]:
        rows = []
        for code, pos in positions.items():
            price = None
            if code in self.close.columns:
                series = self.close[code].dropna()
                prior = series[series.index <= date]
                if len(prior):
                    price = float(prior.iloc[-1])
            rows.append({"trade_date": date, "cb_code": code, "shares": pos["shares"],
                         "price": price, "value": pos["shares"] * (price or 0.0),
                         "strategy": pos.get("strategy", "")})
        return rows

    # ---------------- 风险与调仓 ----------------
    def _risk_exits(self, date, positions, pending) -> None:
        for code in list(positions.keys()):
            last_trade = self.last_trade_map.get(code)
            if last_trade is None or pd.isna(last_trade):
                continue
            days_left = int((last_trade - date).days)
            if days_left <= self.cfg.call_exit_buffer_days:
                if not any(o["cb_code"] == code and o["side"] == "sell" for o in pending):
                    pending.append({"cb_code": code, "side": "sell", "amount": 1e18,
                                    "wait": 0, "reason": "强赎最后交易日前退出", "strategy": "risk"})

    def _targets(self, date) -> Optional[Dict[str, dict]]:
        day = self.panel_by_date.get(date)
        if day is None or day.empty:
            return None
        current = day.reset_index()
        from cbquant.strategy.rules import filter_double_low, filter_low_price

        picks = {}
        for strategy, budget in self.cfg.strategy_weights.items():
            if budget <= 0:
                continue
            out = filter_low_price(current) if strategy == "low_price" else filter_double_low(current)
            signals = out.signals
            if signals.empty:
                continue
            weight = budget / len(signals)
            for _, row in signals.iterrows():
                picks[row["cb_code"]] = {"weight": weight, "strategy": strategy, "close": row["close"]}
        return picks

    def _build_orders(self, date, targets: Dict[str, dict], positions: Dict[str, dict],
                      total_equity: float, pending: List[dict]) -> None:
        for code, pos in positions.items():
            if code not in targets:
                if not any(o["cb_code"] == code and o["side"] == "sell" for o in pending):
                    pending.append({"cb_code": code, "side": "sell", "amount": 1e18, "wait": 0,
                                    "reason": "调仓跌出目标池", "strategy": pos.get("strategy", "")})
        for code, info in targets.items():
            target_value = total_equity * info["weight"]
            held = positions.get(code, {}).get("shares", 0)
            price = info["close"]
            if pd.isna(price) or price <= 0:
                continue
            current_value = held * price
            diff = target_value - current_value
            min_ticket = total_equity * 0.005
            if diff > min_ticket:
                if not any(o["cb_code"] == code and o["side"] == "buy" for o in pending):
                    pending.append({"cb_code": code, "side": "buy", "amount": diff, "wait": 0,
                                    "reason": "调仓买入", "strategy": info["strategy"],
                                    "signal_close": price})
            elif diff < -min_ticket and held > 0:
                if not any(o["cb_code"] == code and o["side"] == "sell" for o in pending):
                    pending.append({"cb_code": code, "side": "sell", "amount": -diff, "wait": 0,
                                    "reason": "调仓减仓", "strategy": info["strategy"]})
