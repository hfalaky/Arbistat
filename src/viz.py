"""Plotly helpers for the Streamlit app."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go


def equity_candles(equity: pd.Series) -> pd.DataFrame:
    """Convert a close-only equity curve into candle-like OHLC bars."""
    close = equity.dropna().copy()
    open_ = close.shift(1).fillna(close.iloc[0])
    high = pd.concat([open_, close], axis=1).max(axis=1)
    low = pd.concat([open_, close], axis=1).min(axis=1)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close})


def make_equity_candle_chart(equity: pd.Series) -> go.Figure:
    candles = equity_candles(equity)
    fig = go.Figure(
        data=[
            go.Candlestick(
                x=candles.index,
                open=candles["Open"],
                high=candles["High"],
                low=candles["Low"],
                close=candles["Close"],
                name="Strategy Equity",
            )
        ]
    )
    fig.update_layout(
        template="plotly_white",
        height=520,
        margin=dict(l=10, r=10, t=40, b=10),
        title="Strategy Equity",
        xaxis_title="Date",
        yaxis_title="Equity ($)",
        xaxis_rangeslider_visible=False,
    )
    return fig
