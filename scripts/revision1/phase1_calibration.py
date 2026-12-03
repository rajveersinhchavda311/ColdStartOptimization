"""Revision 1, Phase 1 (step B): out-of-sample calibration backtest of the buffer multipliers.

Question (Reviewer 1, comments 2-4; Reviewer 2, comment 15):
    Does the EVT-CVaR multiplier pick the *correct* multiplier for a stated risk
    level alpha, or merely a larger one than the Gaussian?

For every dataset x base model x calibration variant x method x alpha we compare
what the method *predicts* on the standardized residual scale with what the
*test set* actually shows:

  VaR level   K_VaR(alpha): realized exceedance rate of z_test > K_VaR vs nominal 1-alpha
              (Kupiec unconditional coverage, Christoffersen independence and
              conditional coverage, moving-block bootstrap CI of the rate).
  ES level    K_ES(alpha): realized mean of z_test over VaR exceedances vs K_ES
              (McNeil-Frey exceedance-residual bootstrap test, one-sided H1: ES underestimated).
  Buffer      the deployed buffer is sigma * K_ES: realized P(z_test > K_ES) and mean
              shortfall E[z - K_ES | z > K_ES] (in sigma units).
  Required    the multipliers the test set itself would have needed:
              q_test(alpha) (empirical quantile) and e_test(alpha) (empirical ES),
              with moving-block bootstrap CIs.

Calibration variants (fit sample -> standardization):
  static            train residuals / sigma_train          ; test / sigma_train   (C1, C3)
  dynamic_deployed  train residuals / sigma_train (stored) ; test / sigma_t      (C2, C4: as published)
  dynamic_consist   train residuals / rolling sigma        ; test / sigma_t      (McNeil-Frey style)
  dynamic_oos       val residuals / rolling sigma          ; test / sigma_t      (out-of-sample fit)
  static_oos        val residuals / sigma_val              ; test / sigma_val    (out-of-sample fit)

Methods: EVT (POT-GPD, threshold P90, MLE as in evaluation/evt.py), Gaussian
(Phi^-1(alpha), phi(Phi^-1(alpha))/(1-alpha)), Empirical (historical simulation
quantile / tail mean of the fit sample).

Inputs: cached base predictions (phase1_cache_base_preds.py, gate-verified) and
stored EVT parameters (results/phase2/<ds>/evt_parameters.json).
Outputs: results/revision1/phase1_calibration/*.csv, graphs/revision1/phase1/*.png

Run from repo root:  py -3.11 scripts/revision1/phase1_calibration.py
"""
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation.evt import fit_evt_pipeline, compute_var, compute_cvar  # noqa: E402

W = 30
THRESH = 90
ALPHAS = [0.90, 0.95, 0.975, 0.99, 0.995, 0.999]
MODELS = ["Reactive", "Forecast_Only", "Seasonal_Naive", "Linear_Seasonal", "TCN"]
DATASETS = {"azure": ROOT / "results/phase2/azure", "huawei_combined": ROOT / "results/phase2/huawei/combined"}
BASE = ROOT / "results/revision1/phase1_calibration/base_preds"
OUT = ROOT / "results/revision1/phase1_calibration"
B_BOOT = 2000
BLOCK = 60
RNG = np.random.default_rng(20261203)


# ---------------------------------------------------------------- volatility
def rolling_sigma(eps: np.ndarray, sigma_init: float, history: np.ndarray | None = None) -> np.ndarray:
    """sigma[t] = std(last W residuals strictly before t) + 1e-8, exactly as RiskAwareModel.predict.

    `history` (optional) are residuals preceding eps (e.g. train before val), used
    to warm the window; without it the first W steps use sigma_init.
    """
    hist = list(history[-W:]) if history is not None else []
    out = np.empty(len(eps))
    for t in range(len(eps)):
        if t > 0:
            hist.append(eps[t - 1])
        if t == 0 and history is None:
            out[t] = sigma_init
            continue
        out[t] = float(np.std(hist[-W:])) + 1e-8 if len(hist) >= W else sigma_init
    return out


def deployed_test_sigma(test_pred, test_lag1, sigma_train) -> np.ndarray:
    """Replicates RiskAwareModel.predict: residual_{t-1} = lag_1[t] - pred[t-1]."""
    n = len(test_pred)
    sig = np.full(n, sigma_train)
    hist = []
    for t in range(1, n):
        hist.append(test_lag1[t] - test_pred[t - 1])
        if len(hist) >= W:
            sig[t] = float(np.std(hist[-W:])) + 1e-8
    return sig


# ---------------------------------------------------------------- multipliers
def evt_fit(z: np.ndarray) -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        return fit_evt_pipeline(z, threshold_percentile=THRESH, alpha=0.99)


def evt_multipliers(p: dict, alpha: float) -> tuple[float, float]:
    var = compute_var(p["xi"], p["beta"], p["threshold_u"], p["exceedance_prob"], alpha)
    return var, compute_cvar(p["xi"], p["beta"], var, p["threshold_u"])


def gauss_multipliers(alpha: float) -> tuple[float, float]:
    q = norm.ppf(alpha)
    return float(q), float(norm.pdf(q) / (1 - alpha))


def emp_multipliers(z_fit: np.ndarray, alpha: float) -> tuple[float, float]:
    q = float(np.quantile(z_fit, alpha))
    tail = z_fit[z_fit > q]
    return q, float(tail.mean()) if len(tail) else np.nan


# ---------------------------------------------------------------- tests
def kupiec(x: int, n: int, p: float) -> float:
    if n == 0:
        return np.nan
    ph = x / n
    ll0 = (n - x) * np.log(1 - p) + x * np.log(p)
    ll1 = 0.0
    if 0 < x < n:
        ll1 = (n - x) * np.log(1 - ph) + x * np.log(ph)
    return float(chi2.sf(-2 * (ll0 - ll1), 1))


def christoffersen(hits: np.ndarray, p: float) -> tuple[float, float]:
    h = hits.astype(int)
    a, b = h[:-1], h[1:]
    n00 = int(((a == 0) & (b == 0)).sum()); n01 = int(((a == 0) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum()); n11 = int(((a == 1) & (b == 1)).sum())
    def ll(k0, k1, q):
        out = 0.0
        if k0: out += k0 * np.log(1 - q)
        if k1: out += k1 * np.log(q)
        return out
    pi01 = n01 / (n00 + n01) if (n00 + n01) else 0.0
    pi11 = n11 / (n10 + n11) if (n10 + n11) else 0.0
    pi = (n01 + n11) / len(a)
    if pi in (0.0, 1.0):
        return np.nan, np.nan
    lr_ind = -2 * (ll(n00 + n10, n01 + n11, pi) - (ll(n00, n01, pi01) + ll(n10, n11, pi11)))
    x, n = int(h.sum()), len(h)
    ph = x / n
    lr_uc = -2 * ((n - x) * np.log(1 - p) + x * np.log(p) - ((n - x) * np.log(1 - ph) + x * np.log(ph)))
    return float(chi2.sf(lr_ind, 1)), float(chi2.sf(lr_uc + lr_ind, 2))


def block_indices(n: int, block: int, b: int) -> np.ndarray:
    k = int(np.ceil(n / block))
    starts = RNG.integers(0, n - block + 1, size=(b, k))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(b, -1)[:, :n]
    return idx


def mf_test(z_exc: np.ndarray, es_pred: float) -> tuple[float, float]:
    """McNeil-Frey (2000): exceedance residuals r = z - ES over VaR exceedances;
    bootstrap H0 E[r]=0. Returns (one-sided p for H1 E[r]>0, two-sided p)."""
    if len(z_exc) < 3:
        return np.nan, np.nan
    r = z_exc - es_pred
    t_obs = r.mean() / (r.std(ddof=1) / np.sqrt(len(r)))
    rc = r - r.mean()
    bs = RNG.choice(rc, size=(B_BOOT, len(r)), replace=True)
    t_bs = bs.mean(1) / (bs.std(1, ddof=1) / np.sqrt(len(r)) + 1e-12)
    return float((t_bs >= t_obs).mean()), float((np.abs(t_bs) >= abs(t_obs)).mean())


# ---------------------------------------------------------------- per series
def standardized_series(ds: str, model: str) -> dict:
    d = np.load(BASE / ds / f"{model}.npz")
    eps_tr = d["train_actual"] - d["train_pred"]
    eps_va = d["val_actual"] - d["val_pred"]
    eps_te = d["test_actual"] - d["test_pred"]
    s_tr = float(d["sigma_train"])
    sig_te = deployed_test_sigma(d["test_pred"], d["test_lag1"], s_tr)
    sig_tr_roll = rolling_sigma(eps_tr, s_tr)
    sig_va_roll = rolling_sigma(eps_va, s_tr, history=eps_tr)
    s_va = float(np.std(eps_va))
    stored = json.loads((DATASETS[ds] / "evt_parameters.json").read_text())[f"RiskAware({model})"]
    return {
        "static": (eps_tr / s_tr, eps_te / s_tr, stored),
        "dynamic_deployed": (eps_tr / s_tr, eps_te / sig_te, stored),
        "dynamic_consist": ((eps_tr / sig_tr_roll)[W:], eps_te / sig_te, None),
        "dynamic_oos": (eps_va / sig_va_roll, eps_te / sig_te, None),
        "static_oos": (eps_va / s_va, eps_te / s_va, None),
        "_sig_te": sig_te, "_eps_te": eps_te,
    }


def evaluate():
    rows, required = [], []
    for ds in DATASETS:
        for model in MODELS:
            S = standardized_series(ds, model)
            n = len(S["_eps_te"])
            idx = block_indices(n, BLOCK, B_BOOT)
            for variant in ("static", "dynamic_deployed", "dynamic_consist", "dynamic_oos", "static_oos"):
                z_fit, z_te, stored = S[variant]
                evt_p = stored if stored is not None else evt_fit(z_fit)
                z_bs = z_te[idx]
                for alpha in ALPHAS:
                    q_req = float(np.quantile(z_te, alpha))
                    e_req = float(z_te[z_te > q_req].mean())
                    qb = np.quantile(z_bs, alpha, axis=1)
                    eb = np.array([zb[zb > q].mean() for zb, q in zip(z_bs, qb)])
                    required.append(dict(dataset=ds, model=model, variant=variant, alpha=alpha,
                                         q_test=q_req, q_test_lo=np.quantile(qb, .025), q_test_hi=np.quantile(qb, .975),
                                         e_test=e_req, e_test_lo=np.nanquantile(eb, .025), e_test_hi=np.nanquantile(eb, .975)))
                    for method in ("EVT", "Gaussian", "Empirical"):
                        if method == "EVT":
                            kv, ke = evt_multipliers(evt_p, alpha)
                        elif method == "Gaussian":
                            kv, ke = gauss_multipliers(alpha)
                        else:
                            kv, ke = emp_multipliers(z_fit, alpha)
                        hits = z_te > kv
                        x = int(hits.sum())
                        rate_bs = (z_bs > kv).mean(1)
                        p_ind, p_cc = christoffersen(hits, 1 - alpha)
                        z_exc = z_te[hits]
                        mf1, mf2 = mf_test(z_exc, ke)
                        bh = z_te > ke
                        rows.append(dict(
                            dataset=ds, model=model, variant=variant, method=method, alpha=alpha,
                            nominal=1 - alpha, K_VaR=kv, K_ES=ke, T=n, n_exc=x, rate=x / n,
                            rate_lo=float(np.quantile(rate_bs, .025)), rate_hi=float(np.quantile(rate_bs, .975)),
                            rate_ratio=(x / n) / (1 - alpha), p_kupiec=kupiec(x, n, 1 - alpha),
                            p_christ_ind=p_ind, p_christ_cc=p_cc,
                            es_realized=float(z_exc.mean()) if x else np.nan,
                            es_ratio=float(z_exc.mean() / ke) if x else np.nan,
                            p_mf_under=mf1, p_mf_two=mf2,
                            buf_exc_rate=float(bh.mean()),
                            buf_shortfall=float((z_te[bh] - ke).mean()) if bh.any() else 0.0,
                            K_ES_minus_required=ke - e_req,
                            evt_xi=evt_p["xi"], evt_beta=evt_p["beta"], evt_u=evt_p["threshold_u"]))
            print(f"  done {ds} / {model}")
    return pd.DataFrame(rows), pd.DataFrame(required)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    long, req = evaluate()
    long.to_csv(OUT / "calibration_long.csv", index=False)
    req.to_csv(OUT / "required_multipliers.csv", index=False)
    print("wrote", OUT / "calibration_long.csv", len(long), "rows;", OUT / "required_multipliers.csv", len(req), "rows")
