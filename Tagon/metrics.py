# tagon/metrics.py
"""
Performance metrics: Hypervolume (2D/3D) and IGD+.
"""

from __future__ import annotations
import numpy as np


def dominated_mask(Y: np.ndarray) -> np.ndarray:
    m = Y.shape[0]
    dom = np.zeros(m, dtype=bool)
    for i in range(m):
        for j in range(m):
            if i == j:
                continue
            if np.all(Y[j] <= Y[i]) and np.any(Y[j] < Y[i]):
                dom[i] = True
                break
    return dom


def nondominated(Y: np.ndarray) -> np.ndarray:
    return Y[~dominated_mask(Y)]


def hv_2d(Y: np.ndarray, ref: tuple[float, float]) -> float:
    """
    Hypervolume for 2D minimization sets; assumes ref dominates all points.
    """
    P = nondominated(Y)
    P = P[P[:, 0].argsort()]
    hv = 0.0
    prev_f2 = ref[1]
    for f1, f2 in P:
        width = max(0.0, ref[0] - f1)
        height = max(0.0, prev_f2 - f2)
        hv += width * height
        prev_f2 = f2
    hv += max(0.0, ref[0] - P[-1, 0]) * max(0.0, prev_f2 - 0.0)
    return float(hv)


def hv_3d(Y: np.ndarray, ref: tuple[float, float, float], n_slices: int = 200) -> float:
    """
    Approximate 3D HV by slicing on f3 (Riemann sum).
    """
    f3_vals = np.linspace(0.0, ref[2], n_slices + 1)
    hv = 0.0
    for i in range(n_slices):
        z1, z2 = f3_vals[i], f3_vals[i+1]
        slab = Y[Y[:, 2] <= z2]
        if len(slab) == 0:
            area = (ref[0]) * (ref[1])
        else:
            area = hv_2d(slab[:, :2], (ref[0], ref[1]))
        hv += area * (z2 - z1)
    return float(hv)


def igd_plus(Y: np.ndarray, R: np.ndarray) -> float:
    """
    IGD+: for each ref point r in R, compute min_{y in Y} ||max(y - r, 0)||_2
    """
    dists = []
    for r in R:
        dif = Y - r
        dif = np.maximum(dif, 0.0)
        d = np.sqrt(np.min(np.sum(dif * dif, axis=1)))
        dists.append(d)
    return float(np.mean(dists))
