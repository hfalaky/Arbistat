# ArbiStat - PCA Statistical Arbitrage Bot

A Streamlit demo for a quantitative trading bot and statistical-arbitrage platform.
The project presents the ArbiStat concept, runs a simplified PCA stat-arb backtest,
and monitors a demo/paper-trading portfolio.

The app has four pages:

- **Presentation**: project context, value proposition, method, and validation overview.
- **Backtest**: simplified date-window backtest with an equity candlestick chart and the key metrics.
- **Portefeuille**: portfolio monitoring view with capital, P&L, drawdown, exposure, positions, and recent rebalances.
- **Signals**: a simple subscriber-facing signal log page with an Auto Mode toggle.

## Important note on QuantConnect replication

The strategy logic mirrors the supplied QuantConnect algorithm:

- monthly universe/portfolio refresh;
- select liquid US equities trading above $5;
- keep the top 20 by dollar volume;
- use 60 daily closes;
- log-price centering;
- PCA factor extraction;
- OLS residual z-score calculation;
- select residual z-scores below `-1`;
- target the opposite sign of the residual-derived weights.

Outside QuantConnect, the full `Fundamental` universe feed is not available. This project therefore uses a configurable local candidate universe in `src/universe.py` and computes dollar volume from downloaded OHLCV data. The core PCA/OLS weighting method itself is intentionally kept as close as possible to the QuantConnect code.

## Install

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the app

```bash
python -m streamlit run app.py
```

Each time the app runs, it checks the local CSV cache in `data_cache/` and updates market data through the current date using `yfinance`.

## Run tests

```bash
pytest -q
```

## Project layout

```text
app.py                 Streamlit UI
src/backtest.py        Monthly backtest engine
src/data.py            Market data cache/update logic
src/metrics.py         Performance/statistics calculations
src/strategy.py        PCA stat-arb strategy logic
src/universe.py        Local candidate universe
src/viz.py             Plotly equity candlestick helper
tests/                 Lightweight regression tests
```
