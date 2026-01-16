from __future__ import annotations

import streamlit as st
st.set_page_config(page_title="MarketPulse Dashboard", layout="wide")

import os
import requests
import pandas as pd
import plotly.express as px

API_URL = os.getenv("API_URL", "http://api:8000")

#Streamlit dashboard for MarketPulse.
#Tabs:
# Overview: performance summary + equity curve
# Forecast Lab: explore predictions by symbol and date range
# Risk & Exposure: exposure and daily return distribution
# Explainability: global feature importance + sampled SHAP explanations

# labels used for Plotly axis/legend names.
LABELS = {
    "asof_date": "Date",
    "symbol": "Symbol",

    "pred_ret_fwd_1d": "Predicted next-day return",
    "pred_vol_fwd_1d": "Predicted next-day volatility",
    "pred_ret_direction_prob": "Chance of price going up (next day)",

    "equity": "Strategy value (growth of $1)",
    "benchmark_equity": "Benchmark value (growth of $1)",
    "position_gross": "Exposure level",
    "daily_return": "Strategy daily return",
    "benchmark_return": "Benchmark daily return",

    "importance": "Importance score",
    "feature": "Feature",
    "contribution": "Impact on prediction",

    # features used in explainability labels
    "ret_1d": "Yesterday's return",
    "rsi_14": "Momentum (RSI, 14 days)",
    "macd": "Trend strength (MACD)",
    "macd_signal": "MACD signal line",
    "ma_spread_10_20": "Short vs long trend (10d vs 20d)",
    "vol_20": "Recent volatility (20 days)",
    "vol_60": "Recent volatility (60 days)",
    "ewma_vol_20": "EWMA volatility (20 days)",
    "atr_14": "Average true range (14 days)",
    "volume_z_20": "Volume spike score (20 days)",
    "beta_60": "Market sensitivity (beta, 60 days)",
    "corr_spy_60": "Correlation with SPY (60 days)",
    "regime_vol_60": "Volatility regime (low/high)",
    "fed_funds": "Fed funds rate",
    "cpi": "Inflation (CPI)",
    "unemployment": "Unemployment rate",
    "vix": "Market fear index (VIX)",
}

LABELS = LABELS


def label(name: str) -> str:
    # Convert a raw column name into a label.
    if name in LABELS:
        return LABELS[name]
    return name.replace("_", " ").strip().title()


def safe_json(url: str, params: dict | None = None, timeout: int = 30, default=None):
    # Call an API endpoint and return JSON, or default on error.
    try:
        if params is None:
            params = {}
        req = requests.get(url, params=params, timeout=timeout)
        if req.status_code != 200:
            return default
        return req.json()
    except Exception:
        return default


@st.cache_data(ttl=30)
def get_latest_run() -> dict:
    data = safe_json(f"{API_URL}/runs/latest", default={})
    if data is None:
        return {}
    return data


@st.cache_data(ttl=30)
def get_equity(run_id: str) -> list:
    data = safe_json(f"{API_URL}/equity_curve", params={"run_id": run_id}, timeout=60, default=[])
    if data is None:
        return []
    return data


@st.cache_data(ttl=30)
def get_preds(run_id: str, limit: int = 20000) -> list:
    data = safe_json(f"{API_URL}/predictions", params={"run_id": run_id, "limit": limit}, timeout=60, default=[])
    if data is None:
        return []
    return data


@st.cache_data(ttl=30)
def get_metrics(run_id: str) -> dict:
    data = safe_json(f"{API_URL}/backtest_metrics", params={"run_id": run_id}, timeout=30, default={})
    if data is None:
        return {}
    return data


@st.cache_data(ttl=60)
def get_feature_importance(run_id: str, target: str) -> list:
    data = safe_json(
        f"{API_URL}/feature_importance",
        params={"run_id": run_id, "target": target, "importance_type": "gain"},
        timeout=30,
        default=[],
    )
    if data is None:
        return []
    if isinstance(data, list):
        return data
    return []


@st.cache_data(ttl=30)
def get_shap_available(run_id: str, target: str = "return", limit: int = 200) -> list:
    data = safe_json(
        f"{API_URL}/shap_sample_available",
        params={"run_id": run_id, "target": target, "limit": limit},
        timeout=30,
        default=[],
    )
    if data is None:
        return []
    if isinstance(data, list):
        return data
    return []


@st.cache_data(ttl=30)
def get_shap_sample(run_id: str, asof_date: str, symbol: str, target: str = "return") -> dict:
    data = safe_json(
        f"{API_URL}/shap_sample",
        params={"run_id": run_id, "asof_date": asof_date, "symbol": symbol, "target": target},
        timeout=30,
        default={"top_features": []},
    )
    if data is None:
        return {"top_features": []}
    if isinstance(data, dict):
        return data
    return {"top_features": []}


st.title("MarketPulse — Predictive Finance Analytics")

run = get_latest_run()
run_id = None
if isinstance(run, dict):
    run_id = run.get("run_id")

if run_id is None:
    st.warning("No model run found yet. Run the pipeline first:\n\n`docker compose exec pipelines python -m pipelines.run_flow`")
    st.stop()

created_at = run.get("created_at")
if created_at is None:
    st.caption(f"Latest run: **{run_id}**")
else:
    st.caption(f"Latest run: **{run_id}** (created {created_at})")

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Forecast Lab", "Risk & Exposure", "Explainability"])

# Overview
with tab1:
    metrics = get_metrics(run_id)

    colA, colB = st.columns(2)
    with colA:
        st.subheader("Strategy performance")
        strat = metrics.get("strategy") if isinstance(metrics, dict) else None
        if strat:
            st.metric("Total return", f"{strat['total_return']*100:.2f}%")
            st.metric("Annual return", f"{strat['annual_return']*100:.2f}%")
            st.metric("Annual volatility", f"{strat['annual_vol']*100:.2f}%")
            st.metric("Sharpe ratio", f"{strat['sharpe']:.2f}")
            st.metric("Max drawdown", f"{strat['max_drawdown']*100:.2f}%")
            st.metric("Hit rate", f"{strat['hit_rate']*100:.1f}%")
        else:
            st.info("Historic data not available yet.")

    with colB:
        st.subheader("Benchmark performance")
        bench = metrics.get("benchmark") if isinstance(metrics, dict) else None
        if bench:
            st.metric("Total return", f"{bench['total_return']*100:.2f}%")
            st.metric("Annual return", f"{bench['annual_return']*100:.2f}%")
            st.metric("Annual volatility", f"{bench['annual_vol']*100:.2f}%")
            st.metric("Sharpe ratio", f"{bench['sharpe']:.2f}")
            st.metric("Max drawdown", f"{bench['max_drawdown']*100:.2f}%")
            st.metric("Hit rate", f"{bench['hit_rate']*100:.1f}%")

    eq = pd.DataFrame(get_equity(run_id))
    if not eq.empty and "asof_date" in eq.columns:
        eq["asof_date"] = pd.to_datetime(eq["asof_date"], errors="coerce")
        eq = eq.dropna(subset=["asof_date"])
        fig = px.line(
            eq,
            x="asof_date",
            y=["equity", "benchmark_equity"],
            title="Strategy value vs benchmark value",
            labels=LABELS,
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Equity curve not found yet (run backtest step).")

# Forecast Lab 
with tab2:
    st.subheader("Predictions explorer")

    preds = pd.DataFrame(get_preds(run_id, limit=20000))
    if preds.empty or "asof_date" not in preds.columns:
        st.info("No predictions found.")
        st.stop()

    preds["asof_date"] = pd.to_datetime(preds["asof_date"], errors="coerce")
    preds = preds.dropna(subset=["asof_date"])

    symbols = sorted(preds["symbol"].dropna().unique().tolist())
    if len(symbols) == 0:
        st.info("No symbols found in predictions.")
        st.stop()

    sym = st.selectbox("Symbol", symbols, index=0, key="pred_symbol_select")
    df = preds[preds["symbol"] == sym].sort_values("asof_date").copy()

    # Date range slider controls what data is plotted.
    min_d = df["asof_date"].min().date()
    max_d = df["asof_date"].max().date()
    start_d, end_d = st.slider(
        "Date range",
        min_value=min_d,
        max_value=max_d,
        value=(min_d, max_d),
        key="pred_date_range",
    )
    #Apply date filter
    mask = (df["asof_date"].dt.date >= start_d) & (df["asof_date"].dt.date <= end_d)
    df_f = df.loc[mask]

    if df_f.empty:
        st.info("No data in selected range.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            fig = px.line(
                df_f,
                x="asof_date",
                y="pred_ret_fwd_1d",
                title=f"{sym} — {label('pred_ret_fwd_1d')}",
                labels=LABELS,
            )
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = px.line(
                df_f,
                x="asof_date",
                y="pred_vol_fwd_1d",
                title=f"{sym} — {label('pred_vol_fwd_1d')}",
                labels=LABELS,
            )
            st.plotly_chart(fig, use_container_width=True)

        fig = px.line(
            df_f,
            x="asof_date",
            y="pred_ret_direction_prob",
            title=f"{sym} — {label('pred_ret_direction_prob')}",
            labels=LABELS,
        )
        st.plotly_chart(fig, use_container_width=True)

# Risk & Exposure
with tab3:
    st.subheader("Exposure & daily returns")

    eq = pd.DataFrame(get_equity(run_id))
    if eq.empty or "asof_date" not in eq.columns:
        st.info("No equity curve found.")
        st.stop()

    eq["asof_date"] = pd.to_datetime(eq["asof_date"], errors="coerce")
    eq = eq.dropna(subset=["asof_date"])

    min_d = eq["asof_date"].min().date()
    max_d = eq["asof_date"].max().date()
    start_d, end_d = st.slider(
        "Date range",
        min_value=min_d,
        max_value=max_d,
        value=(min_d, max_d),
        key="risk_date_range",
    )

    mask = (eq["asof_date"].dt.date >= start_d) & (eq["asof_date"].dt.date <= end_d)
    eq_f = eq.loc[mask]

    # Plot exposure and returns
    col1, col2 = st.columns(2)
    with col1:
        fig = px.line(eq_f, x="asof_date", y="position_gross", title="Exposure over time", labels=LABELS)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = px.histogram(eq_f, x="daily_return", nbins=60, title="Distribution of daily returns", labels=LABELS)
        st.plotly_chart(fig, use_container_width=True)

# Explainability
with tab4:
    st.subheader("Explainability — Feature importance")
    st.caption("Stable explainability: global feature importance from the trained XGBoost models (gain).")

    #choose which models importance we want to view.
    target = st.radio(
        "Target",
        ["return", "vol"],
        horizontal=True,
        key="fi_target",
        format_func=lambda x: "Next-day return" if x == "return" else "Next-day volatility",
    )
    #fetch and plot feature importance.
    importance = get_feature_importance(run_id, target=target)
    if len(importance) == 0:
        st.info("No feature-importance data found for this run yet. Re-run the pipeline once to populate it.")
        st.stop()

    df_imp = pd.DataFrame(importance)
    if "importance" not in df_imp.columns or "feature" not in df_imp.columns:
        st.json(importance)
        st.stop()

    df_imp["feature_pretty"] = df_imp["feature"].apply(label)
    df_imp = df_imp.sort_values("importance", ascending=False).head(15)

    fig = px.bar(
        df_imp,
        x="importance",
        y="feature_pretty",
        orientation="h",
        title=f"Top factors — {target} model",
        labels={"importance": "Importance score", "feature_pretty": "Feature"},
    )
    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    #Local SHAP explanations
    st.subheader(" Local explanation (sampled SHAP)")
    st.caption("Only shows rows that actually have a cached explanation.")

    available = get_shap_available(run_id, target="return", limit=200)
    if len(available) == 0:
        st.info("No cached local explanations found for this run.")
        st.stop()

    #builds readable dropdown label.
    options = []
    for r in available:
        t = r.get("target")
        if t is None:
            t = "return"
        options.append(f"{r['asof_date']} — {r['symbol']} ({t})")

    choice = st.selectbox("Pick an available explanation", options, index=0, key="shap_available_pick")

    #find the chosen row.
    chosen = None
    for r in available:
        t = r.get("target")
        if t is None:
            t = "return"
        label_text = f"{r['asof_date']} — {r['symbol']} ({t})"
        if label_text == choice:
            chosen = r
            break
    if chosen is None:
        chosen = available[0]

    shap_res = get_shap_sample(run_id, chosen["asof_date"], chosen["symbol"], target=chosen.get("target", "return"))
    top = shap_res.get("top_features")
    if top is None or not isinstance(top, list) or len(top) == 0:
        st.warning("No local explanation returned for this entry.")
        err = shap_res.get("error")
        raw = shap_res.get("raw")
        if err:
            st.caption(f"API error: {err}")
        if raw:
            st.caption(f"Raw payload: {str(raw)[:200]}...")
        st.stop()

    df_local = pd.DataFrame(top)
    if "feature" in df_local.columns:
        df_local["feature"] = df_local["feature"].apply(label)
    
    fig2 = px.bar(
        df_local,
        x="contribution",
        y="feature",
        orientation="h",
        title=f"What drove this prediction — {chosen['symbol']} on {chosen['asof_date']}",
        labels={"contribution": "Impact on prediction", "feature": "Signal"},
    )
    st.plotly_chart(fig2, use_container_width=True)
