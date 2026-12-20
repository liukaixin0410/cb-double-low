"""绩效指标：收益、回撤、夏普、胜率、换手、单券贡献。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd


@dataclass
class Performance:
    total_return: float
    annual_return: float
    max_drawdown: float
    sharpe: float
    volatility: float
    win_rate: float
    profit_loss_ratio: float
    trade_count: int
    turnover: float
    top_contribution_share: float
    days: int
    calendar_days: int

    def as_dict(self) -> Dict[str, float]:
        return {
            "累计收益率": f"{self.total_return:.2%}",
            "年化收益率": f"{self.annual_return:.2%}",
            "最大回撤": f"{self.max_drawdown:.2%}",
            "夏普比率": f"{self.sharpe:.2f}",
            "年化波动率": f"{self.volatility:.2%}",
            "胜率": f"{self.win_rate:.2%}",
            "盈亏比": f"{self.profit_loss_ratio:.2f}",
            "交易笔数": str(self.trade_count),
            "年化换手率": f"{self.turnover:.2f}",
            "单券最大贡献占比": f"{self.top_contribution_share:.2%}",
            "交易日数": str(self.days),
            "自然日数": str(self.calendar_days),
        }


def max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    return float(drawdown.min())


def sharpe_ratio(returns: pd.Series, risk_free: float = 0.0) -> float:
    r = returns.dropna()
    if len(r) < 2 or r.std(ddof=1) == 0:
        return 0.0
    excess = r - risk_free / 252.0
    return float(excess.mean() / r.std(ddof=1) * np.sqrt(252))


def annualize(total_return: float, days: int) -> float:
    if days <= 0:
        return 0.0
    return float((1.0 + total_return) ** (252.0 / days) - 1.0)


def compute_performance(equity: pd.DataFrame, trades: pd.DataFrame,
                        initial_cash: float) -> Performance:
    """equity: trade_date, equity; trades: 含 side/amount/pnl/cb_code。"""
    if equity.empty:
        raise ValueError("净值序列为空")

    eq = equity.sort_values("trade_date").reset_index(drop=True)
    values = eq["equity"].astype(float)
    returns = values.pct_change()

    total_return = float(values.iloc[-1] / initial_cash - 1.0)
    days = len(eq)
    calendar_days = int((eq["trade_date"].iloc[-1] - eq["trade_date"].iloc[0]).days) + 1

    sells = trades[trades["side"] == "sell"] if not trades.empty else pd.DataFrame()
    if len(sells):
        wins = sells[sells["pnl"] > 0]["pnl"]
        losses = sells[sells["pnl"] < 0]["pnl"]
        win_rate = float(len(wins) / len(sells))
        profit_loss = float(wins.mean() / abs(losses.mean())) if len(losses) and len(wins) else float("nan")
    else:
        win_rate, profit_loss = 0.0, float("nan")

    traded = float(trades["amount"].abs().sum()) if not trades.empty else 0.0
    years = max(days / 252.0, 1e-9)
    turnover = traded / initial_cash / years

    if len(sells) and sells["pnl"].notna().any():
        contrib = sells.groupby("cb_code")["pnl"].sum()
        gross = contrib[contrib > 0].sum()
        top_share = float(contrib.max() / gross) if gross > 0 else float("nan")
    else:
        top_share = float("nan")

    return Performance(
        total_return=total_return,
        annual_return=annualize(total_return, days),
        max_drawdown=max_drawdown(values),
        sharpe=sharpe_ratio(returns),
        volatility=float(returns.std(ddof=1) * np.sqrt(252)) if len(returns) > 1 else 0.0,
        win_rate=win_rate,
        profit_loss_ratio=profit_loss,
        trade_count=int(len(trades)),
        turnover=turnover,
        top_contribution_share=top_share,
        days=days,
        calendar_days=calendar_days,
    )


def excess_return(portfolio: pd.DataFrame, benchmark: pd.DataFrame) -> pd.Series:
    """组合相对基准的超额收益（按交易日对齐）。"""
    a = portfolio.set_index("trade_date")["equity"].pct_change()
    b = benchmark.set_index("trade_date")["close"].pct_change()
    joined = pd.concat([a.rename("portfolio"), b.rename("benchmark")], axis=1).dropna()
    return joined["portfolio"] - joined["benchmark"]
