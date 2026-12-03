"""
Risk-Aware Model Wrapper, consistent (McNeil-Frey) standardization. Revision 1.
==============================================================================

Identical to models/risk_aware.RiskAwareModel at inference time:

    buffer[t] = sigma_t * CVaR_z,   sigma_t = std(last W reconstructed residuals) + 1e-8

The only change is in fit(). The original wrapper standardized the training residuals
by the GLOBAL training std (z = eps / sigma_train) and then applied CVaR_z with the
ROLLING sigma_t, so fit and inference used different scales. Here the training
residuals are standardized by the same causal rolling volatility used at inference:

    sigma_roll[t] = std(eps[t-W .. t-1]) + 1e-8          (t >= W)
    z[t]          = eps[t] / sigma_roll[t]                (t = W .. n_train-1)
    POT + GPD on z  ->  CVaR_z

This is the two-stage conditional EVT of McNeil & Frey (2000) with a rolling-std
volatility filter. sigma_train is still used for the first W test steps (warm-up),
exactly as in the original wrapper.

Revision 1, Phase 1 (docs/revision1/phase1_calibration.md) motivates the change:
the original fit under-covers its nominal level (Azure VaR exceedance 1.8x nominal),
while this fit is calibrated at alpha = 0.95-0.995.
"""

import numpy as np
import pandas as pd

from models.risk_aware import RiskAwareModel
from evaluation.evt import fit_evt_pipeline


def causal_rolling_sigma(residuals: np.ndarray, window: int) -> np.ndarray:
    """sigma[t] = std(residuals[t-window:t]) + 1e-8 for t >= window; NaN before."""
    eps = np.asarray(residuals, dtype=np.float64)
    out = np.full(len(eps), np.nan)
    for t in range(window, len(eps)):
        out[t] = float(np.std(eps[t - window:t])) + 1e-8
    return out


class RiskAwareConsistentModel(RiskAwareModel):
    """RiskAwareModel whose CVaR_z is fitted on rolling-sigma standardized residuals."""

    @property
    def name(self) -> str:
        return f"RiskAwareC({self.base_model.name})"

    @property
    def description(self) -> str:
        return (f"EVT-CVaR wrapper, consistent rolling standardization "
                f"(alpha={self.alpha}, W={self.volatility_window}) around {self.base_model.name}")

    def fit(self, train_df: pd.DataFrame, **kwargs) -> None:
        print(f"  [{self.name}] Training base model: {self.base_model.name}")
        self.base_model.fit(train_df, **kwargs)
        base_preds = self.base_model.predict(train_df)
        actual = train_df["concurrency"].values.astype(np.float64)
        residuals = actual - base_preds
        self.fit_buffer(residuals)

    def fit_buffer(self, residuals: np.ndarray) -> None:
        """Fit sigma_train and CVaR_z from training residuals (base model already fitted)."""
        residuals = np.asarray(residuals, dtype=np.float64)
        self.sigma_train = float(np.std(residuals))
        if self.sigma_train < 1e-8:
            raise ValueError(f"[{self.name}] Training residual volatility is near zero.")
        W = self.volatility_window
        sig = causal_rolling_sigma(residuals, W)
        z = residuals[W:] / sig[W:]
        print(f"  [{self.name}] Fitting EVT on {len(z):,} rolling-standardized residuals...")
        self.evt_params = fit_evt_pipeline(z, threshold_percentile=self.evt_threshold_percentile,
                                           alpha=self.alpha)
        self.cvar_z = self.evt_params["cvar_z"]
        print(f"  [{self.name}] CVaR_z = {self.cvar_z:.4f}")
