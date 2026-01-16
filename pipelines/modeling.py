from __future__ import annotations
import json
import uuid
from typing import Dict, Tuple, List
import shap
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score
from sklearn.impute import SimpleImputer
from sklearn.metrics import root_mean_squared_error
from sqlalchemy import text
from common.db import get_engine, upsert_dataframe, read_df
from pipelines.config import config

FEATURE_COLS = [
    "ret_1d",
    "rsi_14","macd","macd_signal",
    "ma_spread_10_20",
    "vol_20","vol_60","ewma_vol_20",
    "atr_14","volume_z_20","beta_60","corr_spy_60","regime_vol_60",
    "fed_funds","cpi","unemployment","vix"
]

def walk_forward_splits(df: pd.DataFrame, min_train: int, test_window: int, step: int):
    dates = np.array(sorted(df["asof_date"].unique()))
    start = min_train
    while start + test_window <= len(dates):
        yield dates[:start], dates[start:start + test_window]
        start += step

#extract feature importance from XGBoost model
def _extract_importance(model: XGBRegressor, feature_cols: List[str], importance_type: str = "gain"):
    #handle XGBoost key styles: f0/f1/... or actual feature names.
    try:
        booster = model.get_booster()
        scores = booster.get_score(importance_type=importance_type) or {}
    except Exception:
        scores = {}

    rows = []
    #map feature indices to names
    for k, v in scores.items():
        feat = k
        if isinstance(k, str) and k.startswith("f") and k[1:].isdigit():
            j = int(k[1:])
            if 0 <= j < len(feature_cols):
                feat = feature_cols[j]
        rows.append((feat, float(v)))

    present = {r[0] for r in rows}
    for f in feature_cols:
        if f not in present:
            rows.append((f, 0.0))
    return rows
#store a small SHAP sample for local explanations
def _store_shap_sample(run_id: str, m_ret: XGBRegressor, sample_rows: int = 30) -> int:

    df = read_df("""
        SELECT f.asof_date, f.symbol, {cols}
        FROM features_daily f
        JOIN predictions_daily p
          ON f.asof_date = p.asof_date AND f.symbol = p.symbol
        WHERE p.run_id = :run_id
        ORDER BY f.asof_date DESC
        LIMIT 2000
    """.format(cols=",".join(FEATURE_COLS)), {"run_id": run_id})

    if df.empty:
        return 0

    df[FEATURE_COLS] = df[FEATURE_COLS].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=FEATURE_COLS, how="all")
    if df.empty:
        return 0
    
    #random sample for SHAP computation
    df = df.sample(n=min(sample_rows, len(df)), random_state=42).reset_index(drop=True)
    X = df[FEATURE_COLS].values
    #compute SHAP values
    explainer = shap.TreeExplainer(m_ret)
    shap_vals = explainer.shap_values(X)

    rows = []
    top_k = 6
    #store top k SHAP features per row
    for i in range(len(df)):
        vals = shap_vals[i]
        idx = np.argsort(np.abs(vals))[::-1][:top_k]
        top = [{"feature": FEATURE_COLS[j], "contribution": float(vals[j])} for j in idx]
        rows.append({
            "run_id": run_id,
            "asof_date": df.loc[i, "asof_date"],
            "symbol": df.loc[i, "symbol"],
            "target": "return",
            "top_features": json.dumps(top),
        })

    out = pd.DataFrame(rows)
    engine = get_engine()
    with engine.begin() as conn:
        out.to_sql("_tmp_shap_samples", conn, if_exists="replace", index=False)
        conn.execute(text("""
            INSERT INTO shap_samples (run_id, asof_date, symbol, target, top_features)
            SELECT run_id, asof_date, symbol, target, CAST(top_features AS jsonb)
            FROM _tmp_shap_samples
            ON CONFLICT (run_id, asof_date, symbol, target)
            DO UPDATE SET top_features = EXCLUDED.top_features;
        """))
        conn.execute(text("DROP TABLE IF EXISTS _tmp_shap_samples;"))
    return len(out)
#train return and volatility models store predictions and feature importance
def train_models(
    features: pd.DataFrame,
    min_train_days: int,
    test_window_days: int,
    step_days: int
) -> Tuple[str, Dict]:

    features = features.sort_values(["asof_date","symbol"]).copy()
    features = features.dropna(subset=["ret_fwd_1d","vol_fwd_1d"])

    features[FEATURE_COLS] = features[FEATURE_COLS].apply(pd.to_numeric, errors="coerce")

    dates = np.array(sorted(features["asof_date"].unique()))
    #ensure enough history
    if len(dates) < 80:
        raise RuntimeError(f"Not enough history to train models (have {len(dates)} dates).")

    params_ret = dict(
        n_estimators=250, max_depth=4, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9, random_state=42
    )
    params_vol = dict(
        n_estimators=220, max_depth=4, learning_rate=0.06,
        subsample=0.9, colsample_bytree=0.9, random_state=42
    )

    run_id = str(uuid.uuid4())
    wf_rows = []
    
    for i, (train_dates, test_dates) in enumerate(
        walk_forward_splits(features, min_train_days, test_window_days, step_days), start=1
    ):
        train = features[features["asof_date"].isin(train_dates)]
        test = features[features["asof_date"].isin(test_dates)]
        if len(train) < 300 or len(test) < 50:
            continue

        m_ret_wf = XGBRegressor(**params_ret)
        m_vol_wf = XGBRegressor(**params_vol)

        Xtr = train[FEATURE_COLS].values
        m_ret_wf.fit(Xtr, train["ret_fwd_1d"].values)
        m_vol_wf.fit(Xtr, train["vol_fwd_1d"].values)

        wf_rows.append({
            "window": i,
            "train_end": str(max(train_dates)),
            "test_start": str(min(test_dates)),
            "test_end": str(max(test_dates)),
            "rmse_ret": float(root_mean_squared_error(test["ret_fwd_1d"].values, m_ret_wf.predict(test[FEATURE_COLS].values))),
            "rmse_vol": float(root_mean_squared_error(test["vol_fwd_1d"].values, m_vol_wf.predict(test[FEATURE_COLS].values))),
        })

    cutoff = len(dates) - test_window_days
    train = features[features["asof_date"].isin(dates[:cutoff])]
    test = features[features["asof_date"].isin(dates[cutoff:])].copy()

    m_ret = XGBRegressor(**params_ret).fit(train[FEATURE_COLS].values, train["ret_fwd_1d"].values)
    m_vol = XGBRegressor(**params_vol).fit(train[FEATURE_COLS].values, train["vol_fwd_1d"].values)

    usable_cols = [c for c in FEATURE_COLS if train[c].notna().any()]
    dir_model = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=300))
    ])
    ydir_train = (train["ret_fwd_1d"].values > 0).astype(int)
    dir_model.fit(train[usable_cols].values, ydir_train)

    Xtest = test[FEATURE_COLS].values
    test["pred_ret_fwd_1d"] = m_ret.predict(Xtest)
    test["pred_vol_fwd_1d"] = m_vol.predict(Xtest)
    test["pred_ret_direction_prob"] = dir_model.predict_proba(test[usable_cols].values)[:, 1]

    metrics = {
        "finalroot_mean_squared_error_ret": float(root_mean_squared_error(test["ret_fwd_1d"].values, test["pred_ret_fwd_1d"].values)),
        "finalroot_mean_squared_error_vol": float(root_mean_squared_error(test["vol_fwd_1d"].values, test["pred_vol_fwd_1d"].values)),
        "walk_forward": wf_rows
    }
    try:
        ydir_test = (test["ret_fwd_1d"].values > 0).astype(int)
        metrics["final_auc_dir"] = float(roc_auc_score(ydir_test, test["pred_ret_direction_prob"].values))
    except Exception:
        metrics["final_auc_dir"] = None

    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(text("""
            INSERT INTO model_runs (run_id, model_return, model_vol, params, metrics)
            VALUES (:r, 'XGB', 'XGB', CAST(:p AS jsonb), CAST(:m AS jsonb))
        """), {
            "r": run_id,
            "p": json.dumps({"ret": params_ret, "vol": params_vol, "features": FEATURE_COLS}),
            "m": json.dumps(metrics)
        })

    #feature importance for return and volatility
    imp_rows = []
    for feat, val in _extract_importance(m_ret, FEATURE_COLS, "gain"):
        imp_rows.append({"run_id": run_id, "target": "return", "feature": feat, "importance": val, "importance_type": "gain"})
    for feat, val in _extract_importance(m_vol, FEATURE_COLS, "gain"):
        imp_rows.append({"run_id": run_id, "target": "vol", "feature": feat, "importance": val, "importance_type": "gain"})
    upsert_dataframe(pd.DataFrame(imp_rows), "feature_importance", keys=["run_id","target","feature","importance_type"])

    #predictions
    preds = test[["asof_date","symbol","pred_ret_fwd_1d","pred_vol_fwd_1d","pred_ret_direction_prob"]].copy()
    preds["run_id"] = run_id
    upsert_dataframe(preds, "predictions_daily", keys=["asof_date","symbol","run_id"])

    #SHAP sample
    shap_written = 0
    if getattr(config, "enable_shap_sample", True):
        shap_written = _store_shap_sample(run_id, m_ret, sample_rows=getattr(config, "shap_sample_rows", 30))
    metrics["shap_rows_written"] = int(shap_written)

    return run_id, {"metrics": metrics}
