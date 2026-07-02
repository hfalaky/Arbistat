from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from src.backtest import BacktestConfig, MonthlyPcaBacktester
from src.strategy import PcaStatArbitrageStrategy, PcaStrategyConfig


def synthetic_market_data(rows=260, cols=25):
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2023-01-02", periods=rows)
    common = rng.normal(0.0002, 0.01, rows).cumsum()
    close = pd.DataFrame(index=idx)
    volume = pd.DataFrame(index=idx)
    for i in range(cols):
        noise = rng.normal(0, 0.006, rows).cumsum()
        close[f"S{i}"] = 50 * np.exp(common + noise + i * 0.001)
        volume[f"S{i}"] = 1_000_000 + i * 10_000
    close.iloc[-20:, 0] *= 0.9
    return close, volume


def test_backtester_returns_equity_and_metrics():
    close, volume = synthetic_market_data()
    strategy = PcaStatArbitrageStrategy(PcaStrategyConfig(universe_size=20, lookback=60, components=3))
    config = BacktestConfig(start=date(2023, 7, 1), end=date(2023, 12, 29), initial_cash=100_000)
    result = MonthlyPcaBacktester(strategy, config).run(close, volume)

    assert len(result.equity) > 20
    assert result.equity.iloc[0] == 100_000
    assert result.equity.iloc[-1] > 0
    assert result.metrics.total_return is not None
    assert result.weights.shape[0] == len(result.equity)
