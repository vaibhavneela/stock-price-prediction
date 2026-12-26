"""Turn daily prices into model inputs. Every feature uses only data up to that day's close."""

import numpy as np
import pandas as pd

from .data import COLUMNS

TARGETS = ["Next_Close", "Next_Return"]


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Relative Strength Index (simple moving average version), from 0 to 100."""
    change = close.diff()
    gain = change.clip(lower=0).rolling(window).mean()
    loss = -change.clip(upper=0).rolling(window).mean()
    total = gain + loss
    return (100 * gain / total).where(total > 0, 50.0).where(total.notna())


def technical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Scale-free features, so a model trained at $70 still makes sense at $250."""
    close, log_volume = df["Close"], np.log1p(df["Volume"])
    ret = np.log(close).diff()
    return pd.DataFrame({
        "Return_1d": ret,
        "Return_2d_ago": ret.shift(1),
        "Return_3d_ago": ret.shift(2),
        "Return_5d": np.log(close / close.shift(5)),
        "Intraday_Return": np.log(close / df["Open"]),
        "Day_Range": np.log(df["High"] / df["Low"]),
        "Close_vs_SMA10": close / close.rolling(10).mean() - 1,
        "Close_vs_SMA50": close / close.rolling(50).mean() - 1,
        "Volatility_10d": ret.rolling(10).std(),
        "RSI_14": rsi(close),
        "Volume_vs_20d": log_volume - log_volume.rolling(20).mean(),
    })


TECHNICAL = list(technical_features(pd.DataFrame(1.0, index=[0], columns=COLUMNS)).columns)


def build_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Join prices, features and targets.

    The last row has features but no target: it is the input for the live forecast.
    """
    out = df[COLUMNS].join(technical_features(df))
    out["Next_Close"] = df["Close"].shift(-1)
    out["Next_Return"] = np.log(out["Next_Close"] / out["Close"])
    return out.dropna(subset=COLUMNS + TECHNICAL)
