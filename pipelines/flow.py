from __future__ import annotations
from common.db import run_sql_file, read_df
from pipelines.config import config
from pipelines.ingest import fetch_prices, upsert_prices
from pipelines.macro import build_macro_daily, upsert_macro
from pipelines.features import build_and_store_features
from pipelines.modeling import train_models
from pipelines.backtest import run_backtest

# Main pipeline runner
# module runs the workflow end-to-end:
# Create DB schema
# then Ingests prices + macro data
# builds features
# train models and write predictions + explainability
# then Backtest and write performance outputs



def marketpulse_run() -> dict:
    run_sql_file("db/schema.sql")

    #ingest prices
    prices_df = fetch_prices(list(config.symbols), start=config.start_date, end=config.end_date)
    upsert_prices(prices_df)
    macro_df = build_macro_daily(start=config.start_date, end=config.end_date)
    upsert_macro(macro_df)

    #builds features table
    feature_rows = build_and_store_features(benchmark=config.benchmark)

    #Train models
    feats = read_df("SELECT * FROM features_daily ORDER BY asof_date, symbol")
    run_id, artifacts = train_models(
        feats,
        min_train_days=config.min_train_days,
        test_window_days=config.test_window_days,
        step_days=config.step_days,
    )

    #backtest using the predictions written for this run_id
    bt = run_backtest(
        run_id=run_id,
        benchmark=config.benchmark,
        ret_threshold=config.ret_threshold,
        vol_threshold=config.vol_threshold,
        txn_cost_bps=config.txn_cost_bps,
        target_annual_vol=config.target_annual_vol,
    )

    return {
        "prices_rows": int(len(prices_df)),
        "macro_rows": int(len(macro_df)),
        "feature_rows": int(feature_rows),
        "run_id": run_id,
        "backtest_metrics": bt,
        "artifacts": artifacts,
    }
