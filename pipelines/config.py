from dataclasses import dataclass

@dataclass(frozen=True)
class ProjectConfig:
    # Data range
    start_date: str = "2018-01-01"
    # None = today
    end_date: str | None = None  

    # Universal symbols (add more you like)
    symbols: tuple[str, ...] = (
        "SPY","QQQ","IWM","XLF","XLK","XLE","XLV","XLY","XLI","XLP","XLU","XLB",
        "VTI","VOO","VEA","VWO","AGG","LQD","BND","GLD","SLV","USO","UNG")
    benchmark: str = "SPY"

    # Modeling parameters
    min_train_days: int = 252 # ~1 year
    test_window_days: int = 63 # ~quarterly
    step_days: int = 63 # ~quarterly walk forward

    # Explainability (SHAP)
    enable_explain: bool = True

    # compute SHAP for a small sample of rows (cached in DB)
    enable_shap_sample: bool = True
    # rows per run
    shap_sample_rows: int = 30 

    # Signal thresholds
    ret_threshold: float = 0.001 # 0.10% predicted next-day return
    vol_threshold: float = 0.02 # 2% predicted vol
    txn_cost_bps: float = 2.0 # 2 bps per trade
    target_annual_vol: float = 0.12 # vol targeting

config = ProjectConfig()
