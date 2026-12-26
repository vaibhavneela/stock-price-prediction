"""Load daily price data from Yahoo Finance, a CSV file, or a synthetic generator."""

from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the OHLCV columns, in date order, without missing, duplicate or non-positive prices."""
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):  # yfinance returns (field, ticker)
        df.columns = df.columns.get_level_values(0)
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Price data is missing columns: {missing}")
    df = df[COLUMNS].astype(float).dropna().sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df = df[(df[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
    df.index.name = "Date"
    return df


def download(ticker: str, start: str = "2020-01-01", end: str | None = None) -> pd.DataFrame:
    """Download split- and dividend-adjusted daily prices. `end` is exclusive."""
    import yfinance as yf

    raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise ValueError(f"No data returned for {ticker!r}. Check the ticker and your connection.")
    return clean(raw)


def load_csv(path: str | Path) -> pd.DataFrame:
    """Read a CSV with a Date column and Open, High, Low, Close, Volume columns."""
    return clean(pd.read_csv(path, index_col="Date", parse_dates=True))


def synthetic(days: int = 1200, seed: int = 0) -> pd.DataFrame:
    """Random-walk prices: nothing here is predictable, which makes it a useful sanity check."""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.018, days)))
    open_ = close * np.exp(rng.normal(0, 0.006, days))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.006, days)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.006, days)))
    volume = rng.lognormal(17, 0.3, days)
    index = pd.bdate_range("2020-01-01", periods=days)
    return clean(pd.DataFrame(dict(zip(COLUMNS, [open_, high, low, close, volume], strict=True)),
                              index=index))
