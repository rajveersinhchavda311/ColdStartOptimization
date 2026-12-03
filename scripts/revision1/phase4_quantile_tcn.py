"""Revision 1 / Phase 4 (step B): Quantile-TCN baseline (pinball loss), tau in {0.95, 0.99, 0.995}.

Same architecture, data, seed (42), optimizer, scheduler and early stopping as the frozen TCN.
The only change is the loss: TCNModel.fit builds its criterion with `nn.MSELoss()` looked up via
the module global `nn` at call time. During fit we point that global at a shim that returns a
pinball loss for MSELoss and delegates every other attribute to torch.nn, then restore it.
Training and validation (early stopping) both use the pinball loss, as in standard quantile regression.
Targets are z-normalized inside TCNModel; quantiles are equivariant under positive affine maps.

Gate: with the shim pointed at the real MSELoss (tau=None), predictions equal the cached TCN.
Outputs: results/revision1/phase4_baselines/quantile_tcn/<ds>/QTCN_tau<tau>.npz (train/val/test pred)
Run from repo root:  py -3.11 scripts/revision1/phase4_quantile_tcn.py
"""
import contextlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import models.tcn as tcn_mod  # noqa: E402

TAUS = [0.95, 0.99, 0.995]
DATASETS = {"azure": ROOT / "data/processed/azure", "huawei_combined": ROOT / "data/processed/huawei/combined"}
CACHE = ROOT / "results/revision1/phase1_calibration/base_preds"
OUT = ROOT / "results/revision1/phase4_baselines/quantile_tcn"


class PinballLoss(torch.nn.Module):
    def __init__(self, tau):
        super().__init__()
        self.tau = tau

    def forward(self, pred, y):
        d = y - pred
        return torch.mean(torch.maximum(self.tau * d, (self.tau - 1) * d))


class NNShim:
    def __init__(self, tau):
        self.tau = tau

    def __getattr__(self, name):
        if name == "MSELoss" and self.tau is not None:
            return lambda *a, **k: PinballLoss(self.tau)
        return getattr(torch.nn, name)


@contextlib.contextmanager
def loss_override(tau):
    orig = tcn_mod.nn
    tcn_mod.nn = NNShim(tau)
    try:
        yield
    finally:
        tcn_mod.nn = orig


def train(splits, tau):
    m = tcn_mod.TCNModel()
    with loss_override(tau), contextlib.redirect_stdout(io.StringIO()):
        m.fit(splits["train"], val_df=splits["val"])
    return {k: np.asarray(m.predict(df.drop(columns=["concurrency"])), dtype=np.float64) for k, df in splits.items()}


log, fails = {}, []
for ds, ddir in DATASETS.items():
    od = OUT / ds
    od.mkdir(parents=True, exist_ok=True)
    splits = {k: pd.read_csv(ddir / f"{k}.csv", parse_dates=["timestamp"]) for k in ("train", "val", "test")}
    gfile = od / "shim_gate.json"
    if not gfile.exists():
        t0 = time.time()
        p = train(splits, None)
        ref = np.load(CACHE / ds / "TCN.npz")["test_pred"]
        rel = float(np.max(np.abs(p["test"] - ref)) / np.max(np.abs(ref)))
        gfile.write_text(json.dumps(dict(rel_diff=rel, pass_=rel <= 1e-6, seconds=round(time.time() - t0, 1))))
        print(f"{ds} shim gate (MSE passthrough): rel diff {rel:.2e} -> {'PASS' if rel <= 1e-6 else 'FAIL'}", flush=True)
        if rel > 1e-6:
            fails.append(ds)
            continue
    for tau in TAUS:
        f = od / f"QTCN_tau{tau}.npz"
        if f.exists():
            continue
        t0 = time.time()
        p = train(splits, tau)
        np.savez(f, train_pred=p["train"], val_pred=p["val"], test_pred=p["test"])
        print(f"{ds} tau {tau}: done in {time.time() - t0:.0f}s", flush=True)
print("SUMMARY:", "ALL OK" if not fails else f"GATE FAILED {fails}", flush=True)
sys.exit(1 if fails else 0)
