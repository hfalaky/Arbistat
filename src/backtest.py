"""Monthly backtest engine for the PCA strategy."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from .metrics import MetricBundle, compute_metrics
from .strategy import PcaStatArbitrageStrategy


@dataclass(frozen=True)
class BacktestConfig:
    start: date
    end: date
    initial_cash: float = 100_000.0
    fee_bps: float = 0.0
    warmup_days: int = 90


@dataclass(frozen=True)
class BacktestResult:
    equity: pd.Series
    daily_returns: pd.Series
    weights: pd.DataFrame
    trades: pd.DataFrame
    metrics: MetricBundle
    total_fees: float


def _first_trading_days_by_month(index: pd.DatetimeIndex) -> list[pd.Timestamp]:
    if len(index) == 0:
        return []
    frame = pd.DataFrame(index=index)
    grouped = frame.groupby([index.year, index.month])
    return [group.index[0] for _, group in grouped]


class MonthlyPcaBacktester:
    """Backtest the supplied QC algorithm using daily bars.

    QuantConnect rebalances monthly after SPY opens. With daily market data we
    approximate this by computing signals from data available before the first
    trading day of each month and applying target weights from that day onward.
    """

    def __init__(self, strategy: PcaStatArbitrageStrategy, config: BacktestConfig) -> None:
        self.strategy = strategy
        self.config = config

    def run(self, close: pd.DataFrame, volume: pd.DataFrame) -> BacktestResult:
        if self.config.end < self.config.start:
            raise ValueError("Backtest end date must be on or after start date.")

        close = close.copy().sort_index()
        volume = volume.copy().sort_index()
        close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
        volume.index = pd.to_datetime(volume.index).tz_localize(None).normalize()

        common_cols = [c for c in close.columns if c in volume.columns]
        close = close[common_cols].dropna(axis=1, how="all")
        volume = volume[common_cols].dropna(axis=1, how="all")

        warmup_start = pd.Timestamp(self.config.start - timedelta(days=self.config.warmup_days))
        start_ts = pd.Timestamp(self.config.start)
        end_ts = pd.Timestamp(self.config.end)

        close = close.loc[(close.index >= warmup_start) & (close.index <= end_ts)]
        volume = volume.loc[(volume.index >= warmup_start) & (volume.index <= end_ts)]
        if close.empty or volume.empty:
            raise ValueError("No market data is available for the selected window.")

        all_returns = close.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0)
        backtest_index = close.loc[(close.index >= start_ts) & (close.index <= end_ts)].index
        if len(backtest_index) < 2:
            raise ValueError("The selected backtest window is too short.")

        rebalance_days = set(_first_trading_days_by_month(backtest_index))
        weights = pd.DataFrame(0.0, index=backtest_index, columns=close.columns)
        trades: list[dict] = []
        total_fees = 0.0
        equity_values: list[float] = []
        daily_returns: list[float] = []

        equity = float(self.config.initial_cash)
        current_weights = pd.Series(0.0, index=close.columns)
        fee_rate = self.config.fee_bps / 10_000

        for dt in backtest_index:
            previous_equity = equity

            # Daily P&L from weights held at the previous close.
            day_return_by_asset = all_returns.loc[dt].reindex(close.columns).fillna(0)
            gross_return = float((current_weights * day_return_by_asset).sum())
            equity *= 1 + gross_return
            day_fee = 0.0

            # Monthly rebalance, mirroring QC month-start scheduling.
            if dt in rebalance_days:
                history_until_previous_bar = close.loc[close.index < dt]
                volume_until_previous_bar = volume.loc[volume.index < dt]

                if len(history_until_previous_bar) >= self.strategy.config.lookback and not volume_until_previous_bar.empty:
                    latest_close = history_until_previous_bar.iloc[-1]
                    latest_volume = volume_until_previous_bar.iloc[-1]
                    target = self.strategy.get_target_weights(
                        close_history=history_until_previous_bar,
                        latest_close=latest_close,
                        latest_volume=latest_volume,
                    )
                    target_weights = pd.Series(0.0, index=close.columns)
                    target_weights.loc[target.index] = target
                    turnover = float((target_weights - current_weights).abs().sum())
                    day_fee = equity * turnover * fee_rate
                    equity -= day_fee
                    total_fees += day_fee

                    changed = target_weights[target_weights.round(10) != current_weights.round(10)]
                    for symbol, new_weight in changed.items():
                        old_weight = float(current_weights.get(symbol, 0.0))
                        new_weight = float(new_weight)
                        if abs(new_weight - old_weight) > 1e-10:
                            trades.append(
                                {
                                    "Date": dt.date().isoformat(),
                                    "Symbol": symbol,
                                    "Old Weight": old_weight,
                                    "New Weight": new_weight,
                                    "Old Value": equity * old_weight,
                                    "New Value": equity * new_weight,
                                    "Turnover": abs(new_weight - old_weight),
                                    "Fee": equity * abs(new_weight - old_weight) * fee_rate,
                                }
                            )
                    current_weights = target_weights

            net_return = equity / previous_equity - 1 if previous_equity else 0.0
            equity_values.append(equity)
            daily_returns.append(net_return)
            weights.loc[dt] = current_weights

        equity_series = pd.Series(equity_values, index=backtest_index, name="Equity")
        return_series = pd.Series(daily_returns, index=backtest_index, name="Daily Return")
        trades_df = pd.DataFrame(trades)
        metrics = compute_metrics(equity_series, return_series)

        return BacktestResult(
            equity=equity_series,
            daily_returns=return_series,
            weights=weights,
            trades=trades_df,
            metrics=metrics,
            total_fees=total_fees,
        )
