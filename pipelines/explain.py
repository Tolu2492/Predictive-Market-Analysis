from __future__ import annotations
import json
from typing import Any
import numpy as np
import pandas as pd
from sqlalchemy import text
from common.db import read_df, get_engine
from pipelines.modeling import FEATURE_COLS
from xgboost import XGBRegressor
import shap


def _upsert_shap_jsonb(df: pd.DataFrame) -> None:
    #Upsert into shap_top_features with JSONB casting.
    if df.empty:
        return
    engine = get_engine()
    with engine.begin() as conn:
        tmp = "_tmp_shap_top_features"
        out = df.copy()
        #store as JSON string, then cast to jsonb in SQL
        out["top_features"] = out["top_features"].apply(json.dumps)
        out.to_sql(tmp, conn, if_exists="replace", index=False)

        conn.execute(text(f"""
            INSERT INTO shap_top_features (asof_date, symbol, run_id, top_features)
            SELECT asof_date, symbol, run_id, CAST(top_features AS jsonb)
            FROM {tmp}
            ON CONFLICT (asof_date, symbol, run_id)
            DO UPDATE SET top_features = EXCLUDED.top_features;
        """))
        conn.execute(text(f"DROP TABLE IF EXISTS {tmp};"))

#compute SHAP top features per prediction row
def compute_shap_top_features(run_id: str, top_k: int = 6) -> int:
    '''Compute per-row SHAP top features for the return model.
    If SHAP fails (slow or unavailable), fall back to correlation-based ranking.
    '''
    feats = read_df("""
        SELECT f.*
        FROM features_daily f
        JOIN predictions_daily p
          ON f.asof_date = p.asof_date AND f.symbol = p.symbol
        WHERE p.run_id = :run_id
        ORDER BY f.asof_date, f.symbol
    """, {"run_id": run_id})

    if feats.empty:
        return 0

    #Try SHAP
    try:

        train = read_df("""
            SELECT * FROM features_daily
            WHERE asof_date < (SELECT MIN(asof_date) FROM predictions_daily WHERE run_id = :run_id)
        """, {"run_id": run_id}).dropna(subset=FEATURE_COLS + ["ret_fwd_1d"])

        if len(train) < 500:
            raise RuntimeError("Not enough train rows for SHAP explain.")

        X_train = train[FEATURE_COLS].values
        y_train = train["ret_fwd_1d"].values

        model = XGBRegressor(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            random_state=42
        )
        model.fit(X_train, y_train)

        X = feats[FEATURE_COLS].values
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X)

        rows: list[dict[str, Any]] = []
        for i in range(len(feats)):
            vals = shap_vals[i]
            idx = np.argsort(np.abs(vals))[::-1][:top_k]
            top = [{"feature": FEATURE_COLS[j], "shap": float(vals[j])} for j in idx]
            rows.append({
                "asof_date": feats.loc[i, "asof_date"],
                "symbol": feats.loc[i, "symbol"],
                "run_id": run_id,
                "top_features": top,
            })

        out = pd.DataFrame(rows)
        _upsert_shap_jsonb(out)
        return len(out)

    except Exception:
        #fallback to correlation ranking
        train = read_df("""
            SELECT * FROM features_daily
            WHERE asof_date < (SELECT MIN(asof_date) FROM predictions_daily WHERE run_id = :run_id)
        """, {"run_id": run_id}).dropna(subset=["ret_fwd_1d"])

        if train.empty:
            return 0
        #compute correlation of features with target
        corr = train[FEATURE_COLS].corrwith(train["ret_fwd_1d"]).abs().sort_values(ascending=False)
        top = [{"feature": f, "score": float(corr[f])} for f in corr.index[:top_k]]

        rows = []
        for _, r in feats[["asof_date","symbol"]].iterrows():
            rows.append({"asof_date": r["asof_date"], "symbol": r["symbol"], "run_id": run_id, "top_features": top})

        out = pd.DataFrame(rows)
        _upsert_shap_jsonb(out)
        return len(out)
