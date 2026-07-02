"""Candidate US equity universe for the local version of the QC strategy.

QuantConnect's original algorithm receives a monthly list of all US Equity
fundamentals. In this local app we cannot access that proprietary universe feed,
so we use a broad, configurable list of liquid US stocks and still apply the
same price and dollar-volume filter before PCA.
"""

DEFAULT_CANDIDATE_UNIVERSE = [
    # Mega-cap / high-liquidity tech and communications
    "AAPL", "MSFT", "NVDA", "GOOGL", "GOOG", "AMZN", "META", "TSLA", "AVGO", "ORCL",
    "AMD", "INTC", "CSCO", "QCOM", "TXN", "MU", "ADBE", "CRM", "NOW", "IBM",
    "NFLX", "PANW", "SNOW", "PLTR", "SHOP", "UBER", "ABNB", "PYPL", "SQ", "MRVL",
    # Financials
    "JPM", "BAC", "WFC", "GS", "MS", "C", "AXP", "V", "MA", "BLK",
    # Healthcare
    "LLY", "UNH", "JNJ", "MRK", "ABBV", "PFE", "TMO", "ABT", "DHR", "ISRG",
    # Consumer / industrial / energy / defensive names
    "WMT", "COST", "HD", "LOW", "MCD", "NKE", "SBUX", "DIS", "PEP", "KO",
    "XOM", "CVX", "COP", "SLB", "GE", "CAT", "DE", "BA", "RTX", "LMT",
    "HON", "UPS", "FDX", "UNP", "GM", "F", "T", "VZ", "CMCSA", "TMUS",
    # ETFs kept only for schedule/benchmark convenience, not for universe selection by default
    "SPY",
]

BENCHMARK_SYMBOL = "SPY"
