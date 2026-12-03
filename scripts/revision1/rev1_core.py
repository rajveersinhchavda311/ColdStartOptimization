"""Shared helpers for Revision 1 Phases 2+ (arithmetic path on cached, gate-verified base predictions).

Every function here replicates frozen pipeline code exactly:
  * deployed_sigma      == RiskAwareModel.predict sigma_t (audited in Phase 1, check B)
  * simulate            == evaluation/simulator.simulate + evaluation/metrics (gated vs comparison.csv)
  * extreme masks       == evaluation/extreme (demand > P{p} of TRAIN concurrency)
  * fit_consistent      == models/risk_aware_consistent.RiskAwareConsistentModel.fit_buffer
"""
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation.evt import fit_evt_pipeline, compute_var, compute_cvar  # noqa: E402
from models.risk_aware_consistent import causal_rolling_sigma  # noqa: E402

W, THRESH = 30, 90
MODELS = ["Reactive", "Forecast_Only", "Seasonal_Naive", "Linear_Seasonal", "TCN"]
DATASETS = {
    "azure": (ROOT / "data/processed/azure", ROOT / "results/phase2/azure"),
    "huawei_combined": (ROOT / "data/processed/huawei/combined", ROOT / "results/phase2/huawei/combined"),
}
REGIONS = {f"huawei_{r}": (ROOT / f"data/processed/huawei/{r}", ROOT / f"results/phase2/huawei/{r}")
           for r in ["R1", "R2", "R3", "R4", "R5"]}
ALL_PATHS = {**DATASETS, **REGIONS}   # DATASETS stays the Phase 1-3 iteration set
BASE = ROOT / "results/revision1/phase1_calibration/base_preds"
K_GAUSS_99 = float(norm.pdf(norm.ppf(0.99)) / 0.01)


def deployed_sigma(test_pred, test_lag1, sigma_train) -> np.ndarray:
    n = len(test_pred)
    sig = np.full(n, sigma_train)
    hist = []
    for t in range(1, n):
        hist.append(test_lag1[t] - test_pred[t - 1])
        if len(hist) >= W:
            sig[t] = float(np.std(hist[-W:])) + 1e-8
    return sig


def quiet_evt(z):
    with contextlib.redirect_stdout(io.StringIO()):
        return fit_evt_pipeline(z, threshold_percentile=THRESH, alpha=0.99)


def evt_K(p: dict, alpha: float) -> tuple[float, float]:
    """(VaR_z, CVaR_z) at alpha from fitted GPD params (fit is alpha-independent)."""
    v = compute_var(p["xi"], p["beta"], p["threshold_u"], p["exceedance_prob"], alpha)
    return float(v), float(compute_cvar(p["xi"], p["beta"], v, p["threshold_u"]))


def gauss_K(alpha: float) -> tuple[float, float]:
    q = norm.ppf(alpha)
    return float(q), float(norm.pdf(q) / (1 - alpha))


def emp_K(z: np.ndarray, alpha: float) -> tuple[float, float]:
    q = float(np.quantile(z, alpha))
    tail = z[z > q]
    return q, float(tail.mean()) if len(tail) else float(z.max())


def fit_consistent(train_resid: np.ndarray) -> tuple[dict, np.ndarray]:
    sig = causal_rolling_sigma(train_resid, W)
    z = train_resid[W:] / sig[W:]
    return quiet_evt(z), z


def load_series(ds: str, model: str) -> dict:
    data_dir, p2 = ALL_PATHS[ds]
    d = np.load(BASE / ds / f"{model}.npz")
    train_conc = pd.read_csv(data_dir / "train.csv", usecols=["concurrency"])["concurrency"].to_numpy(np.float64)
    eps_tr = d["train_actual"] - d["train_pred"]
    s_tr = float(d["sigma_train"])
    stored = json.loads((p2 / "evt_parameters.json").read_text())[f"RiskAware({model})"]
    actual = d["test_actual"]
    return dict(
        pred=d["test_pred"], actual=actual, eps_tr=eps_tr, sigma_train=s_tr,
        sig_dyn=deployed_sigma(d["test_pred"], d["test_lag1"], s_tr),
        evt_static=stored,                       # sigma_train-standardized fit (v12 / C3 / C4-v12)
        z_static=eps_tr / s_tr,
        ext99=actual > np.percentile(train_conc, 99),
        ext95=actual > np.percentile(train_conc, 95),
    )


def simulate(pred, actual, ext99, ext95=None) -> dict:
    prov = np.maximum(np.ceil(pred), 0)
    cold = np.maximum(actual - prov, 0)
    idle = np.maximum(prov - actual, 0)
    out = dict(cold_units=float(cold.sum()), idle_units=float(idle.sum()),
               total_cost=float((10 * cold + idle).sum()),
               request_sla=float(1 - cold.sum() / actual.sum()),
               extreme_sla=float(1 - cold[ext99].sum() / actual[ext99].sum()) if ext99.any() else 1.0,
               cold_start_rate=float((cold > 0).mean()))
    if ext95 is not None:
        out["extreme_sla_p95"] = float(1 - cold[ext95].sum() / actual[ext95].sum())
    return out
