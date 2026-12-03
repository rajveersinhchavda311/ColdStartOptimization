"""Revision 1 / Phase 4 (step A): base predictions for Huawei regions R1-R5 (never simulated in v12).

Fits the 5 wrappable base models + Static_P90 per region through the frozen code path
(TCN: seed 42, val_df early stopping), predicts train/val/test.

Gate (per region x wrappable model; nothing saved on failure): the v12 quantities stored by
scripts/run_evt_regions.py in results/phase2/huawei/<R>/evt_parameters.json are reproduced:
sigma_train (rtol 1e-9) and xi / CVaR_z of the sigma_train-standardized GPD fit (abs 1e-9).

Outputs: results/revision1/phase1_calibration/base_preds/huawei_<R>/<model>.npz (same keys as the
Azure/combined cache: train/val/test pred & actual, test_lag1, sigma_train) + gate.json
Run from repo root:  py -3.11 scripts/revision1/phase4_cache_regions.py [R1 R2 ...]
"""
import contextlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "revision1"))
from models.reactive import ReactiveModel  # noqa: E402
from models.forecast_only import ForecastOnlyModel  # noqa: E402
from models.seasonal_naive import SeasonalNaiveModel  # noqa: E402
from models.linear_seasonal import LinearSeasonalModel  # noqa: E402
from models.static_p90 import StaticP90Model  # noqa: E402
from models.tcn import TCNModel  # noqa: E402
from rev1_core import quiet_evt  # noqa: E402

MODELS = {"Reactive": ReactiveModel, "Forecast_Only": ForecastOnlyModel, "Seasonal_Naive": SeasonalNaiveModel,
          "Linear_Seasonal": LinearSeasonalModel, "TCN": TCNModel, "Static_P90": StaticP90Model}
OUT = ROOT / "results/revision1/phase1_calibration/base_preds"
regions = sys.argv[1:] or ["R1", "R2", "R3", "R4", "R5"]
failed = []
for R in regions:
    ddir = ROOT / f"data/processed/huawei/{R}"
    stored = json.loads((ROOT / f"results/phase2/huawei/{R}/evt_parameters.json").read_text())
    splits = {k: pd.read_csv(ddir / f"{k}.csv", parse_dates=["timestamp"]) for k in ("train", "val", "test")}
    od = OUT / f"huawei_{R}"
    od.mkdir(parents=True, exist_ok=True)
    gate = {}
    for name, cls in MODELS.items():
        t0 = time.time()
        model = cls()
        with contextlib.redirect_stdout(io.StringIO()):
            model.fit(splits["train"], val_df=splits["val"]) if name == "TCN" else model.fit(splits["train"])
            preds = {k: np.asarray(model.predict(df.drop(columns=["concurrency"])), dtype=np.float64)
                     for k, df in splits.items()}
        actual = {k: df["concurrency"].to_numpy(np.float64) for k, df in splits.items()}
        eps = actual["train"] - preds["train"]
        s_tr = float(np.std(eps))
        g = dict(sigma_train=s_tr, seconds=round(time.time() - t0, 1))
        if name != "Static_P90":
            ref = stored[f"RiskAware({name})"]
            p = quiet_evt(eps / s_tr)
            g.update(sigma_rel=abs(s_tr - ref["sigma_train"]) / ref["sigma_train"],
                     xi_diff=abs(p["xi"] - ref["xi"]), cvar_diff=abs(p["cvar_z"] - ref["cvar_z"]))
            g["pass"] = bool(g["sigma_rel"] <= 1e-9 and g["xi_diff"] <= 1e-9 and g["cvar_diff"] <= 1e-9)
        else:
            g["pass"] = True  # no stored reference; deterministic percentile
        gate[name] = g
        print(f"{R} {name}: {'PASS' if g['pass'] else 'FAIL'} {g}", flush=True)
        if not g["pass"]:
            failed.append((R, name))
            continue
        np.savez(od / f"{name}.npz", train_pred=preds["train"], train_actual=actual["train"],
                 val_pred=preds["val"], val_actual=actual["val"], test_pred=preds["test"],
                 test_actual=actual["test"], test_lag1=splits["test"]["lag_1"].to_numpy(np.float64),
                 sigma_train=np.float64(s_tr))
    (od / "gate.json").write_text(json.dumps(gate, indent=2))
print("SUMMARY:", "ALL GATES PASS" if not failed else f"FAILED {failed}", flush=True)
sys.exit(1 if failed else 0)
