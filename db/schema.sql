-- Raw prices (daily)
CREATE TABLE IF NOT EXISTS prices_daily (
  asof_date DATE NOT NULL,
  symbol TEXT NOT NULL,
  open DOUBLE PRECISION,
  high DOUBLE PRECISION,
  low DOUBLE PRECISION,
  close DOUBLE PRECISION,
  adj_close DOUBLE PRECISION,
  volume DOUBLE PRECISION,
  PRIMARY KEY (asof_date, symbol)
);

-- Macro data
CREATE TABLE IF NOT EXISTS macro_daily (
  asof_date DATE PRIMARY KEY,
  fed_funds DOUBLE PRECISION,
  cpi DOUBLE PRECISION,
  unemployment DOUBLE PRECISION,
  vix DOUBLE PRECISION
);

-- Feature table (daily per symbol)
CREATE TABLE IF NOT EXISTS features_daily (
  asof_date DATE NOT NULL,
  symbol TEXT NOT NULL,
  -- returns & targets
  ret_1d DOUBLE PRECISION,
  ret_fwd_1d DOUBLE PRECISION,
  vol_fwd_1d DOUBLE PRECISION,
  -- core features
  rsi_14 DOUBLE PRECISION,
  macd DOUBLE PRECISION,
  macd_signal DOUBLE PRECISION,
  ma_10 DOUBLE PRECISION,
  ma_20 DOUBLE PRECISION,
  ma_50 DOUBLE PRECISION,
  ma_spread_10_20 DOUBLE PRECISION,
  vol_20 DOUBLE PRECISION,
  vol_60 DOUBLE PRECISION,
  ewma_vol_20 DOUBLE PRECISION,
  atr_14 DOUBLE PRECISION,
  volume_z_20 DOUBLE PRECISION,
  beta_60 DOUBLE PRECISION,
  corr_spy_60 DOUBLE PRECISION,
  regime_vol_60 INTEGER,
  -- macro joins
  fed_funds DOUBLE PRECISION,
  cpi DOUBLE PRECISION,
  unemployment DOUBLE PRECISION,
  vix DOUBLE PRECISION,
  PRIMARY KEY (asof_date, symbol)
);

-- Metadata for model runs
CREATE TABLE IF NOT EXISTS model_runs (
  run_id TEXT PRIMARY KEY,
  created_at TIMESTAMP NOT NULL DEFAULT NOW(),
  model_return TEXT NOT NULL,
  model_vol TEXT NOT NULL,
  params JSONB NOT NULL,
  metrics JSONB NOT NULL
);

-- Predictions (latest + historical)
CREATE TABLE IF NOT EXISTS predictions_daily (
  asof_date DATE NOT NULL,
  symbol TEXT NOT NULL,
  run_id TEXT NOT NULL REFERENCES model_runs(run_id),
  pred_ret_fwd_1d DOUBLE PRECISION,
  pred_vol_fwd_1d DOUBLE PRECISION,
  pred_ret_direction_prob DOUBLE PRECISION,
  PRIMARY KEY (asof_date, symbol, run_id)
);

-- Backtest results (daily equity curves)
CREATE TABLE IF NOT EXISTS backtest_equity (
  asof_date DATE NOT NULL,
  run_id TEXT NOT NULL REFERENCES model_runs(run_id),
  equity DOUBLE PRECISION NOT NULL,
  benchmark_equity DOUBLE PRECISION NOT NULL,
  position_gross DOUBLE PRECISION NOT NULL,
  daily_return DOUBLE PRECISION NOT NULL,
  benchmark_return DOUBLE PRECISION NOT NULL,
  PRIMARY KEY (asof_date, run_id)
);

-- Backtest summary metrics
CREATE TABLE IF NOT EXISTS backtest_metrics (
  run_id TEXT PRIMARY KEY REFERENCES model_runs(run_id),
  metrics JSONB NOT NULL
);

-- Explainability 
CREATE TABLE IF NOT EXISTS shap_top_features (
  asof_date DATE NOT NULL,
  symbol TEXT NOT NULL,
  run_id TEXT NOT NULL REFERENCES model_runs(run_id),
  top_features JSONB NOT NULL,
  PRIMARY KEY (asof_date, symbol, run_id)
);


-- Local explainability sample (SHAP) for a small set of rows
CREATE TABLE IF NOT EXISTS shap_samples (
  run_id TEXT NOT NULL REFERENCES model_runs(run_id),
  asof_date DATE NOT NULL,
  symbol TEXT NOT NULL,
  target TEXT NOT NULL DEFAULT 'return',
  top_features JSONB NOT NULL,
  created_at TIMESTAMP NOT NULL DEFAULT NOW(),
  PRIMARY KEY (run_id, asof_date, symbol, target)
);


-- Feature importance (from models)
CREATE TABLE IF NOT EXISTS feature_importance (
  run_id TEXT NOT NULL REFERENCES model_runs(run_id),
  target TEXT NOT NULL, -- 'return' / 'vol'
  feature TEXT NOT NULL,
  importance DOUBLE PRECISION NOT NULL,
  importance_type TEXT NOT NULL DEFAULT 'gain',
  created_at TIMESTAMP NOT NULL DEFAULT NOW(),
  PRIMARY KEY (run_id, target, feature, importance_type)
);
