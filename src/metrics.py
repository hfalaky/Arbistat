"""Performance metrics for the simplified backtest page."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252
MONTH_3_DAYS = 63
MONTH_6_DAYS = 126
YEAR_5_DAYS = 5 * TRADING_DAYS


def _empty_if_too_short(value: float | None, enough_data: bool) -> float | None:
    if not enough_data or value is None or not np.isfinite(value):
        return None
    return float(value)


def total_return(equity: pd.Series) -> float | None:
    if len(equity) < 2 or equity.iloc[0] == 0:
        return None
    return float(equity.iloc[-1] / equity.iloc[0] - 1)


def annualized_sharpe(returns: pd.Series) -> float | None:
    r = returns.dropna()
    if len(r) < 2 or r.std(ddof=1) == 0:
        return None
    return float((r.mean() / r.std(ddof=1)) * math.sqrt(TRADING_DAYS))


def annualized_sortino(returns: pd.Series) -> float | None:
    r = returns.dropna()
    downside = r[r < 0]
    if len(r) < 2 or len(downside) < 2 or downside.std(ddof=1) == 0:
        return None
    return float((r.mean() / downside.std(ddof=1)) * math.sqrt(TRADING_DAYS))


def annualized_volatility(returns: pd.Series) -> float | None:
    r = returns.dropna()
    if len(r) < 2:
        return None
    return float(r.std(ddof=1) * math.sqrt(TRADING_DAYS))


def max_drawdown(equity: pd.Series) -> float | None:
    if len(equity) < 2:
        return None
    running_max = equity.cummax()
    dd = equity / running_max - 1
    return float(dd.min())


def probabilistic_sharpe_ratio(returns: pd.Series, benchmark_sr: float = 0.0) -> float | None:
    """Approximate Probabilistic Sharpe Ratio from Lopez de Prado.

    Returns a probability in [0, 1] that the observed Sharpe is above
    `benchmark_sr`, adjusted for skew and kurtosis.
    """
    r = returns.dropna()
    n = len(r)
    if n < 2 or r.std(ddof=1) == 0:
        return None

    sr = annualized_sharpe(r)
    if sr is None:
        return None

    skew = float(r.skew()) if np.isfinite(r.skew()) else 0.0
    kurt = float(r.kurtosis() + 3) if np.isfinite(r.kurtosis()) else 3.0
    denom = 1 - skew * sr + ((kurt - 1) / 4) * sr * sr
    if denom <= 0:
        return None

    z = (sr - benchmark_sr) * math.sqrt(n - 1) / math.sqrt(denom)
    return float(0.5 * (1 + math.erf(z / math.sqrt(2))))


@dataclass(frozen=True)
class MetricBundle:
    total_return: float | None
    sharpe: float | None
    return_3m: float | None
    sharpe_3m: float | None
    drawdown: float | None
    drawdown_6m: float | None
    psr_5y: float | None
    sortino: float | None
    volatility: float | None
    one_year_return: float | None


def compute_metrics(equity: pd.Series, returns: pd.Series) -> MetricBundle:
    equity = equity.dropna()
    returns = returns.reindex(equity.index).fillna(0)

    enough_3m = len(returns) >= MONTH_3_DAYS
    enough_6m = len(returns) >= MONTH_6_DAYS
    enough_1y = len(returns) >= TRADING_DAYS
    enough_5y = len(returns) >= YEAR_5_DAYS

    eq_3m = equity.tail(MONTH_3_DAYS + 1)
    ret_3m = returns.tail(MONTH_3_DAYS)
    eq_6m = equity.tail(MONTH_6_DAYS + 1)
    eq_1y = equity.tail(TRADING_DAYS + 1)
    ret_5y = returns.tail(YEAR_5_DAYS)

    return MetricBundle(
        total_return=total_return(equity),
        sharpe=annualized_sharpe(returns),
        return_3m=_empty_if_too_short(total_return(eq_3m), enough_3m),
        sharpe_3m=_empty_if_too_short(annualized_sharpe(ret_3m), enough_3m),
        drawdown=max_drawdown(equity),
        drawdown_6m=_empty_if_too_short(max_drawdown(eq_6m), enough_6m),
        psr_5y=_empty_if_too_short(probabilistic_sharpe_ratio(ret_5y), enough_5y),
        sortino=annualized_sortino(returns),
        volatility=annualized_volatility(returns),
        one_year_return=_empty_if_too_short(total_return(eq_1y), enough_1y),
    )


def fmt_pct(value: float | None, decimals: int = 2) -> str:
    if value is None or not np.isfinite(value):
        return "--"
    return f"{value * 100:.{decimals}f}%"


def fmt_num(value: float | None, decimals: int = 2) -> str:
    if value is None or not np.isfinite(value):
        return "--"
    return f"{value:.{decimals}f}"
