from __future__ import annotations
import json
import numpy as np
import pandas as pd
from common.db import read_df, upsert_dataframe, get_engine
from sqlalchemy import text

def compute_metrics(equity: pd.Series, daily_ret: pd.Series) -> dict:
    # Assume daily returns approx trading days = 252
    total_return = float(equity.iloc[-1] / equity.iloc[0] - 1.0)
    ann_return = float((1.0 + total_return) ** (252 / max(1, len(daily_ret))) - 1.0)
    ann_vol = float(daily_ret.std() * np.sqrt(252))
    sharpe = float((daily_ret.mean() / (daily_ret.std() + 1e-12)) * np.sqrt(252))
    roll_max = equity.cummax()
    drawdown = (equity / (roll_max + 1e-12)) - 1.0
    max_dd = float(drawdown.min())
    hit_rate = float((daily_ret > 0).mean())
    return {
        "total_return": total_return,
        "annual_return": ann_return,
        "annual_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "hit_rate": hit_rate,
    }
#run a backtest for given model run_id and parameters
def run_backtest(run_id: str, benchmark: str, ret_threshold: float, vol_threshold: float,
                 txn_cost_bps: float, target_annual_vol: float) -> dict:
    preds = read_df("""
        SELECT p.asof_date, p.symbol, p.pred_ret_fwd_1d, p.pred_vol_fwd_1d, p.pred_ret_direction_prob,
               f.ret_fwd_1d, f.ret_1d, f.vol_20
        FROM predictions_daily p
        JOIN features_daily f
          ON p.asof_date = f.asof_date AND p.symbol = f.symbol
        WHERE p.run_id = :run_id
        ORDER BY p.asof_date, p.symbol
    """, {"run_id": run_id})

    if preds.empty:
        raise RuntimeError("No predictions found for run_id. Run training first.")

    #use equal-weight basket of all symbols include benchmark for equity comparison
    all_syms = sorted(preds["symbol"].unique().tolist())
    bench_only = preds[preds["symbol"] == benchmark].copy()
    trade_syms = [s for s in all_syms if s != benchmark]

    #build daily portfolio return based on next-day realized return
    port_rows = []
    for d, day in preds.groupby("asof_date"):
        day = day.set_index("symbol")
        # signals for each trade symbol
        sigs = []
        vols = []
        rets = []
        for s in trade_syms:
            if s not in day.index:
                continue
            pr = float(day.loc[s, "pred_ret_fwd_1d"])
            pv = float(day.loc[s, "pred_vol_fwd_1d"])
            rr = float(day.loc[s, "ret_fwd_1d"])
            long = (pr > ret_threshold) and (pv < vol_threshold)
            sigs.append(1.0 if long else 0.0)
            vols.append(float(day.loc[s, "vol_20"]) if pd.notna(day.loc[s, "vol_20"]) else np.nan)
            rets.append(rr)

        if len(sigs) == 0:
            continue
        gross = float(np.mean(sigs))
        
        #scale exposure inversely with recent realized vol
        vol_est = np.nanmedian(vols) if np.isfinite(np.nanmedian(vols)) else 0.02
        target_daily_vol = target_annual_vol / np.sqrt(252)
        leverage = float(np.clip(target_daily_vol / (vol_est + 1e-12), 0.0, 2.0))  # cap
        position_gross = float(gross * leverage)

        #equal weight with longs
        if np.sum(sigs) > 0:
            w = np.array(sigs) / np.sum(sigs)
            asset_ret = float(np.dot(w, np.array(rets)))
        else:
            asset_ret = 0.0

        #approximate as cost when gross changes vs yesterday
        port_rows.append({"asof_date": d, "position_gross": position_gross, "asset_ret": asset_ret})

    port = pd.DataFrame(port_rows).sort_values("asof_date")
    port["asof_date"] = pd.to_datetime(port["asof_date"]).dt.date

    #apply transaction (txn) costs based on turnover in position_gross
    port["turnover"] = port["position_gross"].diff().abs().fillna(port["position_gross"])
    cost = (txn_cost_bps / 10000.0) * port["turnover"]
    port["daily_return"] = port["position_gross"] * port["asset_ret"] - cost

    #benchmark return using benchmarks next day realized return by day
    bench = bench_only[["asof_date","ret_fwd_1d"]].dropna().drop_duplicates("asof_date").sort_values("asof_date")
    bench["asof_date"] = pd.to_datetime(bench["asof_date"]).dt.date
    bench = bench.rename(columns={"ret_fwd_1d":"benchmark_return"})
    port = port.merge(bench, on="asof_date", how="left").fillna({"benchmark_return": 0.0})

    #equity curves
    port["equity"] = (1.0 + port["daily_return"]).cumprod()
    port["benchmark_equity"] = (1.0 + port["benchmark_return"]).cumprod()

    #store in DB
    eq = port[["asof_date","equity","benchmark_equity","position_gross","daily_return","benchmark_return"]].copy()
    eq["run_id"] = run_id
    eq = eq[["asof_date","run_id","equity","benchmark_equity","position_gross","daily_return","benchmark_return"]]
    upsert_dataframe(eq, "backtest_equity", keys=["asof_date","run_id"])

    m = compute_metrics(port["equity"], port["daily_return"])
    m_b = compute_metrics(port["benchmark_equity"], port["benchmark_return"])
    out_metrics = {"strategy": m, "benchmark": m_b}

    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(
            text("""
            INSERT INTO backtest_metrics (run_id, metrics)
            VALUES (:run_id, CAST(:metrics AS jsonb))
            ON CONFLICT (run_id) DO UPDATE SET metrics = EXCLUDED.metrics;
            """),
            {"run_id": run_id, "metrics": json.dumps(out_metrics)},
        )

    return out_metrics
