"""PCA statistical-arbitrage strategy.

This module deliberately mirrors the supplied QuantConnect implementation as
closely as a local pandas backtest can:

1. Select equities with price > 5.
2. Sort by dollar volume and keep the top N.
3. Use 60 daily closes.
4. Apply log transform and column-wise centering.
5. Fit PCA.
6. Regress each stock's centered log price on the first PCA factors.
7. Use latest residual z-score.
8. Select z-scores below -1 and target the opposite sign.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.decomposition import PCA


@dataclass(frozen=True)
class PcaStrategyConfig:
    lookback: int = 60
    components: int = 3
    universe_size: int = 20
    zscore_threshold: float = -1.0


class PcaStatArbitrageStrategy:
    """Local implementation of the supplied QuantConnect PCA strategy."""

    name = "Statistical Arbitrage PCA"

    def __init__(self, config: PcaStrategyConfig | None = None) -> None:
        self.config = config or PcaStrategyConfig()

    def select_assets(
        self,
        close_snapshot: pd.Series,
        volume_snapshot: pd.Series,
    ) -> list[str]:
        """Select the most liquid stocks trading above $5.

        QuantConnect uses Fundamental.price and Fundamental.dollar_volume. Here
        we compute dollar volume as close * volume using the latest available
        daily bar before the rebalance.
        """
        data = pd.DataFrame({"price": close_snapshot, "volume": volume_snapshot}).dropna()
        data = data[data["price"] > 5]
        if data.empty:
            return []

        data["dollar_volume"] = data["price"] * data["volume"]
        selected = data.sort_values("dollar_volume").tail(self.config.universe_size)
        return selected.index.tolist()

    def get_weights(self, history: pd.DataFrame) -> pd.Series:
        """Return residual-derived weights exactly like the QC method.

        The returned values are the raw selected residual-zscore weights from
        the QuantConnect `_get_weights` method. The portfolio target is the
        opposite sign and is produced by `get_target_weights`.
        """
        if history.empty:
            return pd.Series(dtype=float)

        clean_history = history.dropna(axis=1, how="any")
        if clean_history.shape[0] < self.config.lookback:
            return pd.Series(dtype=float)
        if clean_history.shape[1] <= self.config.components:
            return pd.Series(dtype=float)
        if (clean_history <= 0).any().any():
            return pd.Series(dtype=float)

        sample = np.log(clean_history)
        sample -= sample.mean()

        model = PCA().fit(sample)
        factors = np.dot(sample, model.components_.T)[:, : self.config.components]
        factors = sm.add_constant(factors)

        ols_models = {
            ticker: sm.OLS(sample[ticker], factors).fit()
            for ticker in sample.columns
        }
        resids = pd.DataFrame({ticker: model.resid for ticker, model in ols_models.items()}, index=sample.index)
        std = resids.std().replace(0, np.nan)
        zscores = ((resids - resids.mean()) / std).iloc[-1].dropna()

        selected = zscores[zscores < self.config.zscore_threshold]
        denom = selected.abs().sum()
        if denom == 0 or np.isnan(denom):
            return pd.Series(dtype=float)
        return selected * (1 / denom)

    def get_target_weights(
        self,
        close_history: pd.DataFrame,
        latest_close: pd.Series,
        latest_volume: pd.Series,
    ) -> pd.Series:
        """Return target portfolio weights for a rebalance date.

        This mirrors QuantConnect's `_select_assets` followed by `_rebalance`:
        `_get_weights` returns residual weights and `_rebalance` sets holdings
        to `-weight` for each selected symbol.
        """
        selected_assets = self.select_assets(latest_close, latest_volume)
        if not selected_assets:
            return pd.Series(dtype=float)

        selected_assets = [s for s in selected_assets if s in close_history.columns]
        history = close_history[selected_assets].tail(self.config.lookback)
        residual_weights = self.get_weights(history)
        if residual_weights.empty:
            return pd.Series(dtype=float)
        return -residual_weights
