# tagon/acquisition.py
"""
TAGON acquisition function:
  α(x) = λ1 * α_knee(x) + λ2 * M(x) + λ3 * σ̂(x)
with scale normalization and multi-knee softmax aggregation (Eq. 12a, 12b).
"""

from __future__ import annotations
import numpy as np


def minmax(v: np.ndarray):
    v = np.asarray(v, dtype=np.float64)
    vmin, vmax = float(np.min(v)), float(np.max(v))
    if vmax - vmin < 1e-12:
        return np.zeros_like(v)
    return (v - vmin) / (vmax - vmin)


def lse_beta(z: np.ndarray, beta: float) -> float:
    # 1/β log sum_i exp(-β z_i) ; returns scalar
    z = np.asarray(z, dtype=np.float64)
    a = -beta * z
    amax = np.max(a)
    return (np.log(np.sum(np.exp(a - amax))) + amax) / beta


class Acquisition:
    def __init__(self, lambdas=(0.5, 0.3, 0.2), beta: float = 6.0):
        self.l1, self.l2, self.l3 = lambdas
        self.beta = float(beta)

    def knee_term(self, F_candidates: np.ndarray, knees: np.ndarray) -> np.ndarray:
        """
        Multi-knee proximity using soft-max aggregation (Eq. 12a):
          α_knee(x) = - LSE_β({ ||F(x)-κ(i)||^2 }_i)
        """
        if knees is None or len(knees) == 0:
            return np.zeros(F_candidates.shape[0], dtype=np.float64)
        scores = []
        for f in F_candidates:
            d2 = np.sum((knees - f) ** 2, axis=1)
            scores.append(-lse_beta(d2, self.beta))
        return np.array(scores, dtype=np.float64)

    def __call__(self,
                 F_candidates: np.ndarray,
                 motif_scores: np.ndarray,
                 sigma_pred: np.ndarray,
                 knees: np.ndarray) -> np.ndarray:
        # Normalize each term to [0,1]
        a_knee = self.knee_term(F_candidates, knees)
        a_knee_n = minmax(a_knee)
        motif_n = minmax(motif_scores)
        # reduce per-candidate uncertainty vector -> scalar (sum or L2)
        if sigma_pred.ndim == 2:
            sig_scalar = np.linalg.norm(sigma_pred, axis=1)
        else:
            sig_scalar = sigma_pred
        sig_n = minmax(sig_scalar)
        # Convex combination (λ sum = 1)
        alpha = self.l1 * a_knee_n + self.l2 * motif_n + self.l3 * sig_n
        return alpha


