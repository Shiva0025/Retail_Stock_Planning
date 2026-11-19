"""Stock policies: turning a forecast yhat into a stocking quantity q.

Baseline (official, always reported):  q_baseline = yhat           (exact equality, no rounding)
Safety-stock policy (ours):            q_policy  = max(0, yhat + k * sigma)

sigma = rstd_28, the series' standard deviation over the 28 days ending at the forecast origin
(t-14), so it is available when the decision is made. k is chosen on the VALIDATION window to
minimise the provisional stocking cost; it is then frozen for the test window.

Why: with asymmetric costs (lost sale c_u > excess c_o) the cost-minimising stock is the
c_u/(c_u+c_o) quantile of demand (newsvendor). For roughly symmetric forecast errors that
quantile sits above the mean by a multiple of the demand spread — which is exactly yhat + k*sigma.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import stocking_cost_provisional


def q_baseline(y_hat: np.ndarray) -> np.ndarray:
    return np.asarray(y_hat).copy()


def q_safety(y_hat: np.ndarray, sigma: np.ndarray, k: float) -> np.ndarray:
    return np.maximum(0.0, np.asarray(y_hat, np.float64) + k * np.asarray(sigma, np.float64)).astype(np.float32)


def select_k(y, y_hat, sigma, k_grid, c_u, c_o) -> tuple[float, pd.DataFrame]:
    rows = [{"k": k, "nsc_prov": stocking_cost_provisional(y, q_safety(y_hat, sigma, k), c_u, c_o)}
            for k in k_grid]
    tab = pd.DataFrame(rows)
    best = float(tab.loc[tab["nsc_prov"].idxmin(), "k"])
    return best, tab
