"""Revision 1, Phase 1 (step A): cache base-model predictions on train / val / test.

Every base forecaster is fitted through the exact Phase 2 code path
(TCN: seed 42, deterministic, early stopping on val). Base predictions are
then computed on all three splits and saved as NEW files.

Verification gate (nothing is written for a model unless all pass):
  * test base predictions equal the stored Phase 2 diagnostics
    (results/phase2/<ds>/RiskAware(<model>)_diagnostics.csv, column
    base_prediction) to within 1e-6 relative (max abs diff reported);
  * sigma_train = std(train residuals) equals the stored warm-up sigma_t
    (first row of the diagnostics) to within 1e-9 relative.

Outputs (additive only):
  results/revision1/phase1_calibration/base_preds/<dataset>/<model>.npz
      keys: train_pred, train_actual, val_pred, val_actual, test_pred, test_actual,
            test_lag1, sigma_train
  results/revision1/phase1_calibration/base_preds/<dataset>/gate.json

Run from repo root:  py -3.11 scripts/revision1/phase1_cache_base_preds.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.reactive import ReactiveModel  # noqa: E402
from models.forecast_only import ForecastOnlyModel  # noqa: E402
from models.seasonal_naive import SeasonalNaiveModel  # noqa: E402
from models.linear_seasonal import LinearSeasonalModel  # noqa: E402
from models.tcn import TCNModel  # noqa: E402

DATASETS = {
    "azure": (ROOT / "data/processed/azure", ROOT / "results/phase2/azure"),
    "huawei_combined": (ROOT / "data/processed/huawei/combined", ROOT / "results/phase2/huawei/combined"),
}
MODELS = {
    "Reactive": ReactiveModel,
    "Forecast_Only": ForecastOnlyModel,
    "Seasonal_Naive": SeasonalNaiveModel,
    "Linear_Seasonal": LinearSeasonalModel,
    "TCN": TCNModel,
}
OUT = ROOT / "results/revision1/phase1_calibration/base_preds"
PRED_RTOL = 1e-6
SIGMA_RTOL = 1e-9


def run(ds_name: str, only: set | None) -> dict:
    data_dir, p2_dir = DATASETS[ds_name]
    splits = {k: pd.read_csv(data_dir / f"{k}.csv", parse_dates=["timestamp"]) for k in ("train", "val", "test")}
    out_dir = OUT / ds_name
    out_dir.mkdir(parents=True, exist_ok=True)
    gate_path = out_dir / "gate.json"
    gate = json.loads(gate_path.read_text()) if gate_path.exists() else {}

    for name, cls in MODELS.items():
        if only and name not in only:
            continue
        print(f"\n=== {ds_name} / {name} ===")
        t0 = time.time()
        model = cls()
        if name == "TCN":
            model.fit(splits["train"], val_df=splits["val"])
        else:
            model.fit(splits["train"])
        preds = {k: np.asarray(model.predict(df.drop(columns=["concurrency"])), dtype=np.float64)
                 for k, df in splits.items()}
        actual = {k: df["concurrency"].to_numpy(np.float64) for k, df in splits.items()}

        diag = pd.read_csv(p2_dir / f"RiskAware({name})_diagnostics.csv")
        stored_pred = diag["base_prediction"].to_numpy(np.float64)
        stored_sigma = float(diag["sigma_t"].iloc[0])
        sigma_train = float(np.std(actual["train"] - preds["train"]))

        max_abs = float(np.max(np.abs(preds["test"] - stored_pred)))
        rel = max_abs / float(np.max(np.abs(stored_pred)))
        sig_rel = abs(sigma_train - stored_sigma) / stored_sigma
        actual_ok = bool(np.array_equal(actual["test"], diag["actual_demand"].to_numpy(np.float64)))
        ok = rel <= PRED_RTOL and sig_rel <= SIGMA_RTOL and actual_ok
        gate[name] = {"test_pred_max_abs_diff": max_abs, "test_pred_rel_diff": rel,
                      "sigma_train": sigma_train, "sigma_train_rel_diff": sig_rel,
                      "test_actual_identical": actual_ok, "pass": ok,
                      "fit_seconds": round(time.time() - t0, 2)}
        print(f"  gate: pred rel diff {rel:.2e}, sigma rel diff {sig_rel:.2e}, actual identical {actual_ok} -> "
              f"{'PASS' if ok else 'FAIL'}")
        if not ok:
            print("  GATE FAILED: not saving this model.")
            continue
        np.savez(out_dir / f"{name}.npz",
                 train_pred=preds["train"], train_actual=actual["train"],
                 val_pred=preds["val"], val_actual=actual["val"],
                 test_pred=preds["test"], test_actual=actual["test"],
                 test_lag1=splits["test"]["lag_1"].to_numpy(np.float64),
                 sigma_train=np.float64(sigma_train))
    gate_path.write_text(json.dumps(gate, indent=2))
    return gate


if __name__ == "__main__":
    only = set(sys.argv[1:]) or None
    results = {ds: run(ds, only) for ds in DATASETS}
    failed = [(ds, m) for ds, g in results.items() for m, r in g.items() if not r["pass"]]
    print("\nSUMMARY:", "ALL GATES PASS" if not failed else f"FAILED: {failed}")
    sys.exit(1 if failed else 0)
