from __future__ import annotations
import numpy as np
import pandas as pd
from common.db import read_df, upsert_dataframe


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    #compute Relative Strength Index
    delta = series.diff()
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    gain = pd.Series(gain, index=series.index).rolling(period).mean()
    loss = pd.Series(loss, index=series.index).rolling(period).mean()
    rs = gain / (loss + 1e-12)
    return 100 - (100 / (1 + rs))

# Exponential Moving Average
def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()

# Average True Range
def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["high"]
    low = df["low"]
    close = df["close"]
    tr = pd.concat([
        (high - low),
        (high - close.shift()).abs(),
        (low - close.shift()).abs()
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()

#compute features from prices and macro data
def compute_features(prices: pd.DataFrame, macro: pd.DataFrame, benchmark: str) -> pd.DataFrame:
    prices = prices.sort_values(["symbol","asof_date"]).copy()
    prices["close"] = prices["close"].astype(float)

    prices["ret_1d"] = prices.groupby("symbol")["close"].pct_change()

    # Forward targets
    prices["ret_fwd_1d"] = prices.groupby("symbol")["ret_1d"].shift(-1)
    prices["vol_fwd_1d"] = prices.groupby("symbol")["ret_1d"].shift(-1).abs()  # proxy

    # Rolling vols
    prices["vol_20"] = prices.groupby("symbol")["ret_1d"].rolling(20).std().reset_index(level=0, drop=True)
    prices["vol_60"] = prices.groupby("symbol")["ret_1d"].rolling(60).std().reset_index(level=0, drop=True)
    prices["ewma_vol_20"] = prices.groupby("symbol")["ret_1d"].apply(lambda s: s.ewm(span=20, adjust=False).std()).reset_index(level=0, drop=True)

    # Moving Averages
    prices["ma_10"] = prices.groupby("symbol")["close"].rolling(10).mean().reset_index(level=0, drop=True)
    prices["ma_20"] = prices.groupby("symbol")["close"].rolling(20).mean().reset_index(level=0, drop=True)
    prices["ma_50"] = prices.groupby("symbol")["close"].rolling(50).mean().reset_index(level=0, drop=True)
    prices["ma_spread_10_20"] = (prices["ma_10"] / (prices["ma_20"] + 1e-12)) - 1.0

    # Relative Strength Index / Moving Average Convergence Divergence / Average True Range
    prices["rsi_14"] = prices.groupby("symbol")["close"].apply(lambda s: rsi(s, 14)).reset_index(level=0, drop=True)
    prices["macd"] = prices.groupby("symbol")["close"].apply(lambda s: ema(s, 12) - ema(s, 26)).reset_index(level=0, drop=True)
    prices["macd_signal"] = prices.groupby("symbol")["macd"].apply(lambda s: ema(s, 9)).reset_index(level=0, drop=True)
    prices["atr_14"] = prices.groupby("symbol").apply(lambda g: atr(g, 14)).reset_index(level=0, drop=True)

    # Volume z-score
    prices["volume_z_20"] = prices.groupby("symbol")["volume"].apply(
        lambda s: (s - s.rolling(20).mean()) / (s.rolling(20).std() + 1e-12)
    ).reset_index(level=0, drop=True)

    # Benchmark beta/correlation
    bench = prices.loc[prices["symbol"] == benchmark, ["asof_date","ret_1d"]].rename(columns={"ret_1d":"bench_ret"})
    prices = prices.merge(bench, on="asof_date", how="left")

    def rolling_beta(ret, bench_ret, window=60):
        cov = ret.rolling(window).cov(bench_ret)
        var = bench_ret.rolling(window).var()
        return cov / (var + 1e-12)

    prices["beta_60"] = prices.groupby("symbol").apply(
        lambda g: rolling_beta(g["ret_1d"], g["bench_ret"], 60)
    ).reset_index(level=0, drop=True)
    prices["corr_spy_60"] = prices.groupby("symbol").apply(
        lambda g: g["ret_1d"].rolling(60).corr(g["bench_ret"])
    ).reset_index(level=0, drop=True)

    # Simple vol regime label
    med = prices.groupby("symbol")["vol_60"].transform("median")
    prices["regime_vol_60"] = (prices["vol_60"] > med).astype(int)

    macro = macro.copy()
    macro["asof_date"] = pd.to_datetime(macro["asof_date"]).dt.date

    feat = prices.merge(macro, on="asof_date", how="left")

    # Harden macro dtypes
    for col in ["fed_funds","cpi","unemployment","vix"]:
        if col in feat.columns:
            feat[col] = pd.to_numeric(feat[col], errors="coerce")

    keep = [
        "asof_date","symbol",
        "ret_1d","ret_fwd_1d","vol_fwd_1d",
        "rsi_14","macd","macd_signal",
        "ma_10","ma_20","ma_50","ma_spread_10_20",
        "vol_20","vol_60","ewma_vol_20",
        "atr_14","volume_z_20","beta_60","corr_spy_60","regime_vol_60",
        "fed_funds","cpi","unemployment","vix"
    ]
    feat = feat[keep].sort_values(["symbol","asof_date"])

    #need targets but dont require non-null macro features
    feat = feat.dropna(subset=["ret_fwd_1d","vol_fwd_1d"])
    return feat

def build_and_store_features(benchmark: str) -> int:
    prices = read_df("SELECT * FROM prices_daily ORDER BY asof_date, symbol")
    macro = read_df("SELECT * FROM macro_daily ORDER BY asof_date")
    if prices.empty:
        return 0
    feat = compute_features(prices, macro, benchmark=benchmark)
    upsert_dataframe(feat, "features_daily", keys=["asof_date","symbol"])
    return len(feat)
