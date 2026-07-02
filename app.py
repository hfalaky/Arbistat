from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from src.backtest import BacktestConfig, MonthlyPcaBacktester
from src.data import ensure_market_data, today_date
from src.metrics import fmt_num, fmt_pct
from src.strategy import PcaStatArbitrageStrategy
from src.universe import DEFAULT_CANDIDATE_UNIVERSE
from src.viz import make_equity_candle_chart


st.set_page_config(
    page_title="PCA Stat Arb",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 1.5rem; }
        [data-testid="stMetricValue"] { font-size: 1.8rem; }
        [data-testid="stSidebar"] { background: #f8fafc; }
        .soft-card {
            border: 1px solid #e5e7eb;
            border-radius: 18px;
            padding: 1.1rem;
            background: #ffffff;
            box-shadow: 0 8px 25px rgba(15, 23, 42, 0.04);
        }
    </style>
    """,
    unsafe_allow_html=True,
)


STRATEGY_OPTIONS = ["Statistical Arbitrage PCA"]


@st.cache_data(show_spinner=False)
def load_data_cached(start_date: date, end_date: date) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = ensure_market_data(
        symbols=DEFAULT_CANDIDATE_UNIVERSE,
        start=start_date,
        end=end_date,
    )
    return data.close, data.volume


def render_home() -> None:
    # Intentionally empty per product requirement.
    return None


def render_metric_grid(result) -> None:
    metrics = result.metrics
    cols = st.columns(7)
    cols[0].metric("Return", fmt_pct(metrics.total_return))
    cols[1].metric("Sharpe", fmt_num(metrics.sharpe))
    cols[2].metric("3M Return", fmt_pct(metrics.return_3m))
    cols[3].metric("3M Sharpe", fmt_num(metrics.sharpe_3m))
    cols[4].metric("Drawdown", fmt_pct(metrics.drawdown))
    cols[5].metric("6M Drawdown", fmt_pct(metrics.drawdown_6m))
    cols[6].metric("5Y PSR", fmt_pct(metrics.psr_5y))


def render_stats_table(result) -> None:
    trades = result.trades
    active_days = (result.weights.abs().sum(axis=1) > 0).sum()
    avg_gross = result.weights.abs().sum(axis=1).mean() if not result.weights.empty else 0
    win_rate = (result.daily_returns > 0).mean() if len(result.daily_returns) else None

    stats = pd.DataFrame(
        [
            {"Metric": "Total Trades", "Value": f"{len(trades):,}"},
            {"Metric": "Total Fees", "Value": f"${result.total_fees:,.2f}"},
            {"Metric": "Sortino", "Value": fmt_num(result.metrics.sortino)},
            {"Metric": "Volatility", "Value": fmt_pct(result.metrics.volatility)},
            {"Metric": "Win Rate", "Value": fmt_pct(win_rate)},
            {"Metric": "1Y Return", "Value": fmt_pct(result.metrics.one_year_return)},
            {"Metric": "Avg Gross Exposure", "Value": fmt_pct(avg_gross)},
            {"Metric": "Days Invested", "Value": f"{int(active_days):,}"},
        ]
    )
    st.dataframe(stats, use_container_width=True, hide_index=True)


def render_backtest() -> None:
    today = today_date()
    default_start = date(2024, 1, 1)
    min_start = date(2018, 1, 1)

    st.title("Backtest")

    top = st.columns([1.3, 1, 1, 0.8])
    strategy_name = top[0].selectbox("Strategy", STRATEGY_OPTIONS, index=0)
    start = top[1].date_input("Start", value=default_start, min_value=min_start, max_value=today)
    end = top[2].date_input("End", value=today, min_value=min_start, max_value=today)
    initial_cash = top[3].number_input("Initial Cash", min_value=1_000, max_value=10_000_000, value=100_000, step=10_000)

    if end > today:
        end = today
    if start > end:
        st.error("Start date must be before or equal to end date.")
        return

    # Pull enough data for lookback, warmup, and 5Y PSR when available.
    data_start = min_start if start <= min_start else start - timedelta(days=365 * 6)

    with st.spinner("Updating market data and running the backtest..."):
        close, volume = load_data_cached(data_start, today)
        strategy = PcaStatArbitrageStrategy()
        config = BacktestConfig(start=start, end=end, initial_cash=float(initial_cash), fee_bps=0.0)
        result = MonthlyPcaBacktester(strategy, config).run(close, volume)

    st.caption(f"Strategy selected: {strategy_name}. Market data cache updated through the latest available daily bars.")
    render_metric_grid(result)
    st.plotly_chart(make_equity_candle_chart(result.equity), use_container_width=True)

    st.subheader("More Stats")
    render_stats_table(result)


def render_signals() -> None:
    st.title("Signals")
    left, right = st.columns([0.45, 1.55])
    with left:
        st.toggle("Auto Mode", value=False, help="Turn on automated signal handling when subscribed.")
        st.caption("Signal history appears here once the trading bot subscription is active.")

    empty_logs = pd.DataFrame(
        columns=[
            "Signal Time",
            "Strategy",
            "Symbol",
            "Action",
            "Target Weight",
            "Price",
            "Confidence",
            "Status",
        ]
    )
    with right:
        st.dataframe(empty_logs, use_container_width=True, height=620, hide_index=True)


page = st.sidebar.radio("", ["Home", "Backtest", "Signals"], label_visibility="collapsed")

if page == "Home":
    render_home()
elif page == "Backtest":
    render_backtest()
elif page == "Signals":
    render_signals()
