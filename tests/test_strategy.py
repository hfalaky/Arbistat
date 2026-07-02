from __future__ import annotations

import numpy as np
import pandas as pd

from src.strategy import PcaStatArbitrageStrategy, PcaStrategyConfig


def synthetic_prices(rows=90, cols=8):
    rng = np.random.default_rng(42)
    common = rng.normal(0.0005, 0.01, rows).cumsum()
    data = {}
    for i in range(cols):
        noise = rng.normal(0, 0.004, rows).cumsum()
        data[f"S{i}"] = 100 * np.exp(common + noise + i * 0.001)
    # Force one stock into a negative residual region near the end.
    data["S0"][-5:] *= 0.80
    idx = pd.bdate_range("2024-01-01", periods=rows)
    return pd.DataFrame(data, index=idx)


def test_get_weights_outputs_normalized_negative_residual_weights():
    strategy = PcaStatArbitrageStrategy(PcaStrategyConfig(lookback=60, components=3, zscore_threshold=-1.0))
    weights = strategy.get_weights(synthetic_prices())

    assert not weights.empty
    assert weights.abs().sum().round(10) == 1.0
    assert (weights < 0).all()


def test_target_weights_are_opposite_of_residual_weights():
    strategy = PcaStatArbitrageStrategy(PcaStrategyConfig(lookback=60, components=3, universe_size=8))
    close = synthetic_prices()
    volume = pd.Series(1_000_000, index=close.columns)
    latest_close = close.iloc[-1]

    target = strategy.get_target_weights(close, latest_close, volume)

    assert not target.empty
    assert target.sum() > 0
    assert (target > 0).all()
