from __future__ import annotations
from datetime import datetime
import pandas as pd
from pandas_datareader import data as web
from common.db import upsert_dataframe
import yfinance as yf

#normalize price DataFrame to standard format
def _normalize(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.lower().replace(" ", "_") for c in df.columns]
    if "asof_date" not in df.columns:
        if "date" in df.columns:
            df = df.rename(columns={"date": "asof_date"})
        else:
            df = df.reset_index().rename(columns={"index": "asof_date"})
    for col in ["open","high","low","close","volume"]:
        if col not in df.columns:
            df[col] = pd.NA
    if "adj_close" not in df.columns:
        df["adj_close"] = df["close"]
    df["symbol"] = symbol
    df["asof_date"] = pd.to_datetime(df["asof_date"]).dt.date
    df = df[["asof_date","symbol","open","high","low","close","adj_close","volume"]]
    df = df.dropna(subset=["close"])
    return df
#fetch prices from Stooq fallback to Yahoo Finance
def fetch_prices(symbols: list[str], start: str, end: str | None) -> pd.DataFrame:
    frames = []
    for sym in symbols:
        stooq_sym = f"{sym}.US" if "-USD" not in sym and not sym.startswith("^") else sym
        try:
            df = web.DataReader(stooq_sym, "stooq")
            if df is None or df.empty:
                continue
            df = df.reset_index().rename(columns={"Date":"asof_date"}).sort_values("asof_date")
            df = df[df["asof_date"] >= pd.to_datetime(start)]
            #end date filter
            if end:
                df = df[df["asof_date"] <= pd.to_datetime(end)]
            frames.append(_normalize(df, sym))
        except Exception:
            continue

    if not frames:
        try:
            #Yahoo Finance fallback
            end_dt = end or datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
            data = yf.download(" ".join(symbols), start=start, end=end_dt, progress=False, threads=True)
            #handle multi index columns for multiple symbols
            if isinstance(data.columns, pd.MultiIndex):
                for sym in symbols:
                    #skip missing symbols
                    if sym not in data.columns.get_level_values(0):
                        continue
                    sub = data[sym].reset_index().rename(columns={"Date":"asof_date"})
                    frames.append(_normalize(sub, sym))
            else:
                #single symbol case
                sub = data.reset_index().rename(columns={"Date":"asof_date"})
                frames.append(_normalize(sub, symbols[0]))
        except Exception:
            pass
    # combine all
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

#upsert prices into prices_daily table
def upsert_prices(df: pd.DataFrame) -> None:
    upsert_dataframe(df, "prices_daily", keys=["asof_date","symbol"])
