from __future__ import annotations
import json
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from common.db import read_df
#FastAPI service that exposes pipeline outputs for the dashboard.
# endpoints:
# /runs/latest
# /predictions
# /equity_curve
# /backtest_metrics
# /feature_importance
# /shap_sample_available
# /shap_sample
# /universe

app = FastAPI(title="MarketPulse API", version="1.0.0")

#allow dashboard to call the API locally.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/runs/latest")
def runs_latest():
    #return the most recent model run metadata.
    try:
        df = read_df(
            """
            SELECT run_id, created_at, model_return, model_vol, params, metrics
            FROM model_runs
            ORDER BY created_at DESC
            LIMIT 1
            """
        )
        if df.empty:
            return {"run_id": None}
        #get the first row as a dict
        row = df.iloc[0].to_dict()
        return {
            "run_id": row["run_id"],
            "created_at": str(row["created_at"]),
            "model_return": row["model_return"],
            "model_vol": row["model_vol"],
            "params": row["params"],
            "metrics": row["metrics"],
        }
    except Exception as err:
        #always return JSON
        return {"run_id": None, "error": str(err)}


@app.get("/predictions")
def predictions(run_id: str = Query(...), limit: int = 20000):
    #return prediction rows for the given run_id.
    try:
        df = read_df(
            """
            SELECT asof_date, symbol, pred_ret_fwd_1d, pred_vol_fwd_1d, pred_ret_direction_prob
            FROM predictions_daily
            WHERE run_id = :run_id
            ORDER BY asof_date DESC, symbol
            LIMIT :limit
            """,
            {"run_id": run_id, "limit": limit},
        )
        if df.empty:
            return []
        df["asof_date"] = df["asof_date"].astype(str)
        return df.to_dict(orient="records")
    except Exception:
        return []

@app.get("/equity_curve")
def equity_curve(run_id: str = Query(...)):
    #return the backtest equity curve for the run.
    try:
        df = read_df(
            """
            SELECT asof_date, equity, benchmark_equity, position_gross, daily_return, benchmark_return
            FROM backtest_equity
            WHERE run_id = :run_id
            ORDER BY asof_date
            """,
            {"run_id": run_id},
        )
        if df.empty:
            return []
        df["asof_date"] = df["asof_date"].astype(str)
        return df.to_dict(orient="records")
    except Exception:
        return []


@app.get("/backtest_metrics")
def backtest_metrics(run_id: str = Query(...)):
    #return JSON summary metrics for the run.
    try:
        df = read_df("SELECT metrics FROM backtest_metrics WHERE run_id = :run_id", {"run_id": run_id})
        if df.empty:
            return {}
        metrics = df.iloc[0]["metrics"]
        if metrics is None:
            return {}
        return metrics
    except Exception:
        return {}


@app.get("/feature_importance")
def feature_importance(
    run_id: str = Query(...),
    target: str = Query("return"),
    importance_type: str = Query("gain"),
):
    #return global feature importance for a run.
    try:
        df = read_df(
            """
            SELECT feature, importance, target, importance_type
            FROM feature_importance
            WHERE run_id = :run_id AND target = :target AND importance_type = :importance_type
            ORDER BY importance DESC, feature
            """,
            {"run_id": run_id, "target": target, "importance_type": importance_type},
        )
        if df.empty:
            return []
        return df.to_dict(orient="records")
    except Exception:
        return []


@app.get("/shap_sample_available")
def shap_sample_available(
    run_id: str = Query(...),
    target: str = Query("return"),
    limit: int = 200,
):
    #return only SHAP rows that are guaranteed to be non-empty.
    try:
        df = read_df(
            """
            SELECT asof_date, symbol, target
            FROM shap_samples
            WHERE run_id = :run_id
              AND target = :target
              AND top_features IS NOT NULL
              AND top_features::text <> '[]'
            ORDER BY asof_date DESC, symbol
            LIMIT :limit
            """,
            {"run_id": run_id, "target": target, "limit": limit},
        )
        if df.empty:
            return []
        df["asof_date"] = df["asof_date"].astype(str)
        return df.to_dict(orient="records")
    except Exception:
        return []


@app.get("/shap_sample")
def shap_sample(
    run_id: str = Query(...),
    asof_date: str = Query(...),
    symbol: str = Query(...),
    target: str = Query("return"),
):
    #Return the SHAP explanation payload for a specific prediction row.cast JSONB -> text and parse it ourselves to avoid driver differences.
    try:
        df = read_df(
            """
            SELECT top_features::text AS tf
            FROM shap_samples
            WHERE run_id = :run_id
              AND asof_date = CAST(:asof_date AS date)
              AND symbol = :symbol
              AND target = :target
            LIMIT 1
            """,
            {"run_id": run_id, "asof_date": asof_date, "symbol": symbol, "target": target},
        )
        if df.empty:
            return {"top_features": []}

        raw = df.iloc[0]["tf"]
        if raw is None:
            return {"top_features": []}

        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return {"top_features": parsed}
            return {"top_features": []}
        except Exception:
            return {"top_features": [], "raw": raw}
    except Exception as err:
        return {"top_features": [], "error": str(err)}


@app.get("/universe")
def universe(run_id: str = Query(None)):
    #return symbol list (overall / per run).
    try:
        if run_id is not None and run_id != "":
            df = read_df(
                """
                SELECT DISTINCT symbol
                FROM predictions_daily
                WHERE run_id = :run_id
                ORDER BY symbol
                """,
                {"run_id": run_id},
            )
        else:
            df = read_df("SELECT DISTINCT symbol FROM prices_daily ORDER BY symbol")

        if df.empty:
            return []
        return df["symbol"].tolist()
    except Exception:
        return []
