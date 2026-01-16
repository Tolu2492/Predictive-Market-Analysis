from __future__ import annotations
from datetime import datetime, timezone
import pandas as pd
from common.settings import settings
from common.db import upsert_dataframe
from pandas_datareader import data as web

def fetch_fred_series(series_id: str, start: str) -> pd.Series:
    try:
        if settings.fred_api_key:
            import os
            os.environ["FRED_API_KEY"] = settings.fred_api_key
        s = web.DataReader(series_id, "fred", start)
        return s[series_id]
    except Exception:
        return pd.Series(dtype="float64")

def build_macro_daily(start: str, end: str | None) -> pd.DataFrame:
    # Use timezone-aware UTC "today" when end is not provided.
    end_dt = pd.to_datetime(end or datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    idx = pd.date_range(pd.to_datetime(start), end_dt, freq="D")

    fed = fetch_fred_series("FEDFUNDS", start)
    cpi = fetch_fred_series("CPIAUCSL", start)
    unrate = fetch_fred_series("UNRATE", start)

    df = pd.DataFrame(index=idx)
    if not fed.empty:
        df["fed_funds"] = fed.reindex(idx).ffill()
    if not cpi.empty:
        df["cpi"] = cpi.reindex(idx).ffill()
    if not unrate.empty:
        df["unemployment"] = unrate.reindex(idx).ffill()

    df = df.reset_index().rename(columns={"index": "asof_date"})
    df["asof_date"] = pd.to_datetime(df["asof_date"]).dt.date

    for col in ["fed_funds", "cpi", "unemployment"]:
        if col not in df.columns:
            df[col] = pd.NA
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df[["asof_date", "fed_funds", "cpi", "unemployment"]]

def upsert_macro(df: pd.DataFrame) -> None:
    upsert_dataframe(df, "macro_daily", keys=["asof_date"])
