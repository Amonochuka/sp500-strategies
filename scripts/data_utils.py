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


def make_features_and_target(stocks_df: pd.DataFrame) -> tuple:
    from .features_engineering import add_technical_features

    df = stocks_df.copy()
    df = df.rename(columns={"ticker": "Name"})
    df = add_technical_features(df, ticker_col="Name", date_col="date", close_col="close")

    # Target: sign of return between D+1 and D+2, mapped to binary 1=up, 0=not-up
    df["close_d1"] = df.groupby("Name")["close"].shift(-1)
    df["close_d2"] = df.groupby("Name")["close"].shift(-2)
    raw_target = np.sign((df["close_d2"] - df["close_d1"]) / df["close_d1"])
    # Map -1/0/1 -> 1=up, 0=not-up (as project spec: target = sign(return) used as target)
    df["target"] = (raw_target == 1).astype(int)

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
