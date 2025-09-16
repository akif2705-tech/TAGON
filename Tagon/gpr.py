# tagon/gpr.py
"""
Gaussian Process Regression wrappers for multi-objective prediction.
Matérn 5/2 kernel, output normalization, per-objective models.
"""

from __future__ import annotations
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C, WhiteKernel


class MultiOutputGPR:
    def __init__(self, n_obj: int, length_scale: float = 1.0, noise: float = 1e-6):
        self.n_obj = n_obj
        self.models = []
        self.y_mean = np.zeros(n_obj, dtype=np.float64)
        self.y_std = np.ones(n_obj, dtype=np.float64)
        base_kernel = C(1.0, (1e-2, 1e2)) * Matern(length_scale=length_scale, nu=2.5) + WhiteKernel(noise_level=noise)
        for _ in range(n_obj):
            self.models.append(GaussianProcessRegressor(kernel=base_kernel, normalize_y=False, n_restarts_optimizer=3)

                               )

    def fit(self, X: np.ndarray, Y: np.ndarray):
        # Per-object normalization (standardize)
        self.y_mean = Y.mean(axis=0)
        self.y_std = Y.std(axis=0, ddof=0)
        self.y_std[self.y_std < 1e-12] = 1.0
        Y_n = (Y - self.y_mean) / self.y_std
        for j in range(self.n_obj):
            self.models[j].fit(X, Y_n[:, j])

    def predict(self, X: np.ndarray, return_std: bool = True):
        means = []
        stds = []
        for j in range(self.n_obj):
            m, s = self.models[j].predict(X, return_std=True)
            means.append(m)
            stds.append(s)
        M = np.column_stack(means) * self.y_std + self.y_mean
        S = np.column_stack(stds) * self.y_std if return_std else None
        return M, S

