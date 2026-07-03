from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.backtest import BacktestConfig, MonthlyPcaBacktester
from src.data import ensure_market_data, today_date
from src.metrics import fmt_num, fmt_pct
from src.strategy import PcaStatArbitrageStrategy
from src.universe import DEFAULT_CANDIDATE_UNIVERSE
from src.viz import make_equity_candle_chart


st.set_page_config(
    page_title="ArbiStat",
    page_icon=":chart_with_upwards_trend:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 1.5rem; }
        [data-testid="stMetricValue"] { font-size: 1.8rem; }
        [data-testid="stSidebar"] {
            background: #0f172a;
            border-right: 1px solid #1e293b;
        }
        [data-testid="stSidebar"] * {
            color: #e5e7eb !important;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label {
            border-radius: 8px;
            padding: 0.45rem 0.65rem;
            margin: 0.15rem 0;
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid rgba(148, 163, 184, 0.18);
        }
        [data-testid="stSidebar"] [role="radiogroup"] label:hover {
            background: rgba(37, 99, 235, 0.22);
            border-color: rgba(96, 165, 250, 0.55);
        }
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
            background: #2563eb;
            border-color: #60a5fa;
        }
        .soft-card {
            border: 1px solid #e5e7eb;
            border-radius: 8px;
            padding: 1.1rem;
            background: #ffffff;
            box-shadow: 0 8px 25px rgba(15, 23, 42, 0.04);
        }
        .kicker {
            color: #2563eb;
            font-size: 0.82rem;
            font-weight: 700;
            letter-spacing: 0;
            text-transform: uppercase;
        }
        .hero-title {
            font-size: 2.4rem;
            font-weight: 800;
            line-height: 1.05;
            margin: 0.15rem 0 0.6rem;
        }
        .muted {
            color: #475569;
            line-height: 1.55;
        }
        .step {
            border-left: 3px solid #2563eb;
            padding-left: 0.85rem;
            margin-bottom: 1rem;
        }
        .status-pill {
            display: inline-block;
            border-radius: 999px;
            padding: 0.2rem 0.65rem;
            background: #ecfdf5;
            color: #047857;
            font-weight: 700;
            font-size: 0.82rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


STRATEGY_OPTIONS = ["Statistical Arbitrage PCA"]
PORTFOLIO_WINDOWS = {
    "3 mois": 92,
    "6 mois": 183,
    "1 an": 365,
    "YTD": None,
}


@st.cache_data(show_spinner=False)
def load_data_cached(start_date: date, end_date: date) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = ensure_market_data(
        symbols=DEFAULT_CANDIDATE_UNIVERSE,
        start=start_date,
        end=end_date,
    )
    return data.close, data.volume


def run_strategy_backtest(start: date, end: date, initial_cash: float, fee_bps: float = 0.0):
    today = today_date()
    min_start = date(2018, 1, 1)
    data_start = min_start if start <= min_start else start - timedelta(days=365 * 6)
    close, volume = load_data_cached(data_start, today)
    strategy = PcaStatArbitrageStrategy()
    config = BacktestConfig(start=start, end=end, initial_cash=float(initial_cash), fee_bps=fee_bps)
    result = MonthlyPcaBacktester(strategy, config).run(close, volume)
    return result, close


def fmt_money(value: float | None, decimals: int = 0) -> str:
    if value is None or pd.isna(value):
        return "--"
    return f"${value:,.{decimals}f}"


def make_equity_comparison_chart(equity: pd.Series, close: pd.DataFrame, initial_cash: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=equity.index,
            y=equity,
            mode="lines",
            name="Bot PCA",
            line=dict(color="#2563eb", width=3),
            hovertemplate="%{x|%d/%m/%Y}<br>$%{y:,.0f}<extra></extra>",
        )
    )

    if "SPY" in close.columns:
        benchmark = close["SPY"].dropna()
        benchmark = benchmark.loc[(benchmark.index >= equity.index.min()) & (benchmark.index <= equity.index.max())]
        if len(benchmark) > 1 and benchmark.iloc[0] != 0:
            benchmark_equity = initial_cash * benchmark / benchmark.iloc[0]
            fig.add_trace(
                go.Scatter(
                    x=benchmark_equity.index,
                    y=benchmark_equity,
                    mode="lines",
                    name="Benchmark SPY",
                    line=dict(color="#64748b", width=2, dash="dash"),
                    hovertemplate="%{x|%d/%m/%Y}<br>$%{y:,.0f}<extra></extra>",
                )
            )

    fig.update_layout(
        template="plotly_white",
        height=430,
        margin=dict(l=10, r=10, t=35, b=10),
        title="Valeur du portefeuille",
        xaxis_title="Date",
        yaxis_title="Capital ($)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def make_drawdown_chart(equity: pd.Series) -> go.Figure:
    drawdown = (equity / equity.cummax() - 1) * 100
    fig = go.Figure(
        go.Scatter(
            x=drawdown.index,
            y=drawdown,
            mode="lines",
            fill="tozeroy",
            name="Drawdown",
            line=dict(color="#dc2626", width=2),
            hovertemplate="%{x|%d/%m/%Y}<br>%{y:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        template="plotly_white",
        height=310,
        margin=dict(l=10, r=10, t=35, b=10),
        title="Drawdown",
        xaxis_title="Date",
        yaxis_title="Perte depuis le plus haut (%)",
    )
    return fig


def make_allocation_chart(weights: pd.Series) -> go.Figure | None:
    active = weights[weights.abs() > 0.0001].sort_values(key=lambda series: series.abs(), ascending=True)
    if active.empty:
        return None

    fig = go.Figure(
        go.Bar(
            x=active * 100,
            y=active.index,
            orientation="h",
            marker_color=["#16a34a" if value > 0 else "#dc2626" for value in active],
            hovertemplate="%{y}<br>%{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        template="plotly_white",
        height=max(280, 24 * len(active) + 120),
        margin=dict(l=10, r=10, t=35, b=10),
        title="Allocations actives",
        xaxis_title="Poids cible (%)",
        yaxis_title="Symbole",
    )
    return fig


def make_recent_returns_chart(returns: pd.Series) -> go.Figure:
    recent = returns.tail(30) * 100
    fig = go.Figure(
        go.Bar(
            x=recent.index,
            y=recent,
            marker_color=["#16a34a" if value >= 0 else "#dc2626" for value in recent],
            hovertemplate="%{x|%d/%m/%Y}<br>%{y:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        template="plotly_white",
        height=310,
        margin=dict(l=10, r=10, t=35, b=10),
        title="Rendements journaliers recents",
        xaxis_title="Date",
        yaxis_title="Rendement (%)",
    )
    return fig


def render_home() -> None:
    st.markdown('<div class="kicker">Assistant quantitatif</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-title">ArbiStat</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <p class="muted">
        Une interface simple pour tester une strategie d'arbitrage statistique,
        suivre un portefeuille demo et surveiller les signaux generes par le bot.
        L'objectif est de rendre une logique quantitative complexe lisible en
        quelques indicateurs: performance, risque, exposition et positions.
        </p>
        """,
        unsafe_allow_html=True,
    )

    overview = st.columns(4)
    overview[0].metric("Strategie", "PCA", "stat-arb")
    overview[1].metric("Mode", "Demo", "paper trading")
    overview[2].metric("Capital", "$100k", "modifiable")
    overview[3].metric("Controle", "Risque", "drawdown suivi")

    st.divider()

    st.subheader("Ce que vous pouvez faire")
    action_cols = st.columns(3)
    actions = [
        (
            "Tester la strategie",
            "Lancez un backtest sur la periode de votre choix pour evaluer le rendement, le Sharpe et le drawdown.",
        ),
        (
            "Suivre le portefeuille",
            "Visualisez la valeur du portefeuille, le P&L, l'exposition et les positions actives du bot.",
        ),
        (
            "Lire les signaux",
            "Consultez l'espace dedie aux signaux et au mode automatique pour une future execution connectee.",
        ),
    ]
    for col, (title, body) in zip(action_cols, actions):
        col.markdown(
            f"""
            <div class="soft-card">
                <strong>{title}</strong>
                <p class="muted">{body}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Comment le bot decide")
    st.markdown(
        """
        <div class="step">
            <strong>1. Il observe le marche</strong><br>
            Le bot suit un univers d'actions liquides et recupere les prix et volumes disponibles.
        </div>
        <div class="step">
            <strong>2. Il detecte les ecarts statistiques</strong><br>
            La PCA identifie les relations communes entre actifs, puis le Z-score repere les anomalies.
        </div>
        <div class="step">
            <strong>3. Il transforme les anomalies en positions</strong><br>
            Le portefeuille demo applique des poids cibles et affiche les resultats dans la page Portefeuille.
        </div>
        """,
        unsafe_allow_html=True,
    )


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


def _trade_action(old_weight: float, new_weight: float) -> str:
    if old_weight == 0 and new_weight > 0:
        return "🟢 Ouverture"
    if new_weight == 0 and old_weight > 0:
        return "🔴 Cloture"
    if new_weight > old_weight:
        return "🟢 Renforcement"
    return "🟠 Reduction"


def render_trade_log(result) -> None:
    st.subheader("Journal des trades")
    st.caption(
        "Chaque ligne est une decision prise automatiquement par le bot lors "
        "d'un reequilibrage mensuel : quel titre, quand, et comment sa position a change."
    )

    if result.trades.empty:
        st.info("Aucun trade sur cette periode.")
        return

    log = result.trades.copy()
    log["Date"] = pd.to_datetime(log["Date"])
    log["Action"] = [
        _trade_action(old, new) for old, new in zip(log["Old Weight"], log["New Weight"])
    ]
    log = log.sort_values("Date", ascending=False).reset_index(drop=True)

    log["Montant investi"] = log["New Value"] - log["Old Value"]
    display = log.rename(
        columns={
            "Symbol": "Symbole",
            "Old Weight": "Poids avant",
            "New Weight": "Poids apres",
            "Old Value": "Montant avant",
            "New Value": "Montant apres",
            "Fee": "Frais",
        }
    )
    display["Poids avant"] = display["Poids avant"] * 100
    display["Poids apres"] = display["Poids apres"] * 100
    display = display[
        [
            "Date",
            "Symbole",
            "Action",
            "Poids avant",
            "Poids apres",
            "Montant avant",
            "Montant apres",
            "Montant investi",
            "Frais",
        ]
    ]

    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True,
        height=420,
        column_config={
            "Date": st.column_config.DateColumn("Date", format="DD/MM/YYYY"),
            "Symbole": st.column_config.TextColumn("Symbole"),
            "Action": st.column_config.TextColumn("Action"),
            "Poids avant": st.column_config.NumberColumn("Poids avant", format="%.2f%%"),
            "Poids apres": st.column_config.NumberColumn("Poids apres", format="%.2f%%"),
            "Montant avant": st.column_config.NumberColumn("Montant avant", format="$%,.0f"),
            "Montant apres": st.column_config.NumberColumn("Montant apres", format="$%,.0f"),
            "Montant investi": st.column_config.NumberColumn("Montant investi", format="$%,.0f"),
            "Frais": st.column_config.NumberColumn("Frais", format="$%.2f"),
        },
    )

    csv_bytes = log.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Telecharger le journal complet (CSV)",
        data=csv_bytes,
        file_name="arbistat_journal_trades.csv",
        mime="text/csv",
    )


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

    try:
        with st.spinner("Updating market data and running the backtest..."):
            result, _ = run_strategy_backtest(start=start, end=end, initial_cash=float(initial_cash))
    except Exception as exc:
        st.error(f"Impossible de lancer le backtest: {exc}")
        return

    st.caption(f"Strategy selected: {strategy_name}. Market data cache updated through the latest available daily bars.")
    render_metric_grid(result)
    st.plotly_chart(make_equity_candle_chart(result.equity), use_container_width=True)

    st.subheader("More Stats")
    render_stats_table(result)

    st.divider()
    render_trade_log(result)


def render_portfolio() -> None:
    today = today_date()
    min_start = date(2018, 1, 1)

    st.title("Suivi du portefeuille")
    st.markdown('<span class="status-pill">Paper trading / demo</span>', unsafe_allow_html=True)
    st.caption("Vue de monitoring du bot PCA avec capital, performance, risque, exposition et positions actives.")

    controls = st.columns([0.8, 0.8, 0.9, 0.7])
    window_label = controls[0].selectbox("Fenetre", list(PORTFOLIO_WINDOWS.keys()), index=1)
    end = controls[1].date_input("Date de fin", value=today, min_value=min_start, max_value=today)
    initial_cash = controls[2].number_input(
        "Capital initial",
        min_value=1_000,
        max_value=10_000_000,
        value=100_000,
        step=10_000,
    )
    fee_bps = controls[3].number_input("Frais bps", min_value=0.0, max_value=100.0, value=0.0, step=0.5)

    days = PORTFOLIO_WINDOWS[window_label]
    start = date(end.year, 1, 1) if days is None else end - timedelta(days=days)
    start = max(start, min_start)
    if start >= end:
        st.error("La fenetre de suivi est trop courte.")
        return

    try:
        with st.spinner("Mise a jour des donnees et calcul du portefeuille..."):
            result, close = run_strategy_backtest(
                start=start,
                end=end,
                initial_cash=float(initial_cash),
                fee_bps=float(fee_bps),
            )
    except Exception as exc:
        st.error(f"Impossible de calculer le suivi portefeuille: {exc}")
        return

    latest_equity = float(result.equity.iloc[-1])
    pnl = latest_equity - float(initial_cash)
    latest_weights = result.weights.iloc[-1].dropna() if not result.weights.empty else pd.Series(dtype=float)
    active_weights = latest_weights[latest_weights.abs() > 0.0001]
    gross_exposure = float(active_weights.abs().sum()) if not active_weights.empty else 0.0
    last_return = float(result.daily_returns.iloc[-1]) if len(result.daily_returns) else 0.0
    status = "Actif" if not active_weights.empty else "En attente"

    metrics = st.columns(7)
    metrics[0].metric("Valeur", fmt_money(latest_equity), f"{pnl:+,.0f} $")
    metrics[1].metric("Performance", fmt_pct(result.metrics.total_return), fmt_pct(last_return))
    metrics[2].metric("Sharpe", fmt_num(result.metrics.sharpe))
    metrics[3].metric("Drawdown max", fmt_pct(result.metrics.drawdown))
    metrics[4].metric("Volatilite", fmt_pct(result.metrics.volatility))
    metrics[5].metric("Exposition", fmt_pct(gross_exposure))
    metrics[6].metric("Statut", status, f"{len(active_weights)} position(s)")

    chart_col, risk_col = st.columns([1.35, 0.9])
    with chart_col:
        st.plotly_chart(make_equity_comparison_chart(result.equity, close, float(initial_cash)), use_container_width=True)
    with risk_col:
        st.plotly_chart(make_drawdown_chart(result.equity), use_container_width=True)

    allocation_col, returns_col = st.columns([1, 1])
    with allocation_col:
        allocation_chart = make_allocation_chart(latest_weights)
        if allocation_chart is None:
            st.info("Aucune position active sur la derniere date calculee.")
        else:
            st.plotly_chart(allocation_chart, use_container_width=True)
    with returns_col:
        st.plotly_chart(make_recent_returns_chart(result.daily_returns), use_container_width=True)

    st.subheader("Positions actives")
    if active_weights.empty:
        st.dataframe(
            pd.DataFrame(columns=["Symbole", "Sens", "Poids cible", "Notionnel"]),
            use_container_width=True,
            hide_index=True,
        )
    else:
        positions = pd.DataFrame(
            {
                "Symbole": active_weights.index,
                "Sens": ["Long" if weight > 0 else "Short" for weight in active_weights],
                "Poids cible": [fmt_pct(float(weight)) for weight in active_weights],
                "Notionnel": [fmt_money(latest_equity * float(weight), 2) for weight in active_weights],
            }
        )
        st.dataframe(positions, use_container_width=True, hide_index=True)

    st.subheader("Derniers reequilibrages")
    if result.trades.empty:
        st.info("Aucun reequilibrage detecte sur cette fenetre.")
    else:
        recent_trades = result.trades.tail(5).copy()
        recent_trades = recent_trades.rename(
            columns={
                "Symbol": "Symbole",
                "Old Weight": "Poids avant",
                "New Weight": "Poids apres",
                "Turnover": "Variation",
                "Fee": "Frais",
            }
        )
        for column in ["Poids avant", "Poids apres", "Variation"]:
            recent_trades[column] = recent_trades[column].map(lambda value: fmt_pct(float(value)))
        recent_trades["Frais"] = recent_trades["Frais"].map(lambda value: fmt_money(float(value), 2))
        recent_trades = recent_trades[["Date", "Symbole", "Poids avant", "Poids apres", "Variation", "Frais"]]
        st.dataframe(recent_trades, use_container_width=True, hide_index=True)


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


page = st.sidebar.radio("", ["Presentation", "Backtest", "Portefeuille", "Signals"], label_visibility="collapsed")

if page == "Presentation":
    render_home()
elif page == "Backtest":
    render_backtest()
elif page == "Portefeuille":
    render_portfolio()
elif page == "Signals":
    render_signals()
