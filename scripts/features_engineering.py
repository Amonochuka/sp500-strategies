import pandas as pd
import numpy as np


def compute_bollinger_bands(closes: pd.Series, window: int = 20, num_std: float = 2.0) -> pd.DataFrame:
    middle = closes.rolling(window=window).mean()
    std = closes.rolling(window=window).std()
    upper = middle + (num_std * std)
    lower = middle - (num_std * std)
    width = (upper - lower) / middle.replace(0, np.nan)
    percent = (closes - lower) / (upper - lower).replace(0, np.nan)
    return pd.DataFrame(
        {
            "bb_middle": middle,
            "bb_upper": upper,
            "bb_lower": lower,
            "bb_width": width,
            "bb_percent": percent,
        }
    )


def compute_rsi(closes: pd.Series, window: int = 14) -> pd.Series:
    delta = closes.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=window).mean()
    avg_loss = loss.rolling(window=window).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.rename("rsi")


def compute_macd(
    closes: pd.Series,
    fast_period: int = 12,
    slow_period: int = 26,
    signal_period: int = 9,
) -> pd.DataFrame:
    fast_ema = closes.ewm(span=fast_period, adjust=False).mean()
    slow_ema = closes.ewm(span=slow_period, adjust=False).mean()
    macd_line = fast_ema - slow_ema
    signal_line = macd_line.ewm(span=signal_period, adjust=False).mean()
    histogram = macd_line - signal_line
    return pd.DataFrame(
        {
            "macd": macd_line,
            "macd_signal": signal_line,
            "macd_hist": histogram,
        }
    )


def add_technical_features(
    df: pd.DataFrame,
    ticker_col: str = "Name",
    date_col: str = "date",
    close_col: str = "close",
) -> pd.DataFrame:
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values([ticker_col, date_col])

    frames = []
    for ticker, g in df.groupby(ticker_col, sort=True):
        g = g.copy()
        closes = g[close_col]
        g = g.join(compute_bollinger_bands(closes))
        g = g.join(compute_rsi(closes))
        g = g.join(compute_macd(closes))
        frames.append(g)

    out = pd.concat(frames, axis=0).sort_values([date_col, ticker_col]).reset_index(drop=True)
    return out
