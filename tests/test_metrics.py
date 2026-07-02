from __future__ import annotations

import numpy as np
import pandas as pd

from src.metrics import compute_metrics


def test_short_window_metrics_are_empty_for_long_horizons():
    idx = pd.bdate_range("2024-01-01", periods=40)
    returns = pd.Series(np.repeat(0.001, len(idx)), index=idx)
    equity = 100_000 * (1 + returns).cumprod()
    metrics = compute_metrics(equity, returns)

    assert metrics.total_return is not None
    assert metrics.return_3m is None
    assert metrics.drawdown_6m is None
    assert metrics.psr_5y is None
