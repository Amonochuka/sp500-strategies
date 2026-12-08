import pandas as pd
import numpy as np


def load_index_data(path: str = "data/HistoricalPrices.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"])
    for col in ["open", "high", "low", "close"]:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .str.replace("$", "", regex=False)
                .str.replace(",", "", regex=False)
                .astype(float)
            )
    df = df.sort_values("date").reset_index(drop=True)
    return df


def load_stocks_data(path: str = "data/all_stocks_5yr.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={"Name": "ticker"})
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    return df


def make_features_and_target(stocks_df: pd.DataFrame) -> pd.DataFrame:
    from .features_engineering import add_technical_features

    df = stocks_df.copy()
    df = df.rename(columns={"ticker": "Name"})
    df = add_technical_features(df, ticker_col="Name", date_col="date", close_col="close")

    # Target on day D is sign(return(D+1, D+2)); shift by -2 relative to day D return base.
    # Compute forward return from D+1 close to D+2 close, then align to day D row.
    df["close_d1"] = df.groupby("Name")["close"].shift(-1)
    df["close_d2"] = df.groupby("Name")["close"].shift(-2)
    df["target"] = np.sign((df["close_d2"] - df["close_d1"]) / df["close_d1"])

    # Features must only use info up to day D; indicators built from rolling windows on close up to D are fine.
    # Drop rows with NaN features/target.
    feature_cols = [
        "bb_middle",
        "bb_upper",
        "bb_lower",
        "bb_width",
        "bb_percent",
        "rsi",
        "macd",
        "macd_signal",
        "macd_hist",
    ]
    df = df.dropna(subset=feature_cols + ["target"]).copy()
    df["target"] = df["target"].astype(int)
    df = df.rename(columns={"Name": "ticker"})
    df = df.set_index(["date", "ticker"]).sort_index()
    return df, feature_cols
