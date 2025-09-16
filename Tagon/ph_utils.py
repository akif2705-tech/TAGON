# tagon/ph_utils.py
"""
Persistent-homology utilities and knee candidate extraction.

Implements:
- Robust non-dominated filtering with epsilon-dominance
- Vietoris–Rips graph construction
- H1 persistence via ripser (with graceful fallback)
- Single- and multi-knee selection (Eqs. 11–17 in paper)
"""

from __future__ import annotations
import numpy as np
from scipy.spatial.distance import pdist, squareform

try:
    from ripser import ripser
    _HAS_RIPSER = True
except Exception:
    _HAS_RIPSER = False


def epsilon_nondominated(Y: np.ndarray, eps: float = 0.0) -> np.ndarray:
    """
    Robust non-dominated mask under epsilon-dominance (minimization).
    Returns a boolean mask for rows of Y that are non-dominated.
    """
    m = Y.shape[0]
    dominated = np.zeros(m, dtype=bool)
    for i in range(m):
        if dominated[i]:
            continue
        yi = Y[i]
        for j in range(m):
            if i == j or dominated[i]:
                continue
            yj = Y[j]
            # yj dominates yi if yj[k] + eps <= yi[k] for all k and strictly <
            # in at least one coordinate
            if np.all(yj + eps <= yi) and np.any(yj + eps < yi):
                dominated[i] = True
    return ~dominated


def vr_graph(Y: np.ndarray, eps: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Build 1-skeleton (edges) of Vietoris–Rips at scale eps.
    Returns (adjacency matrix A [m x m, 0/1], distances D).
    """
    D = squareform(pdist(Y, metric="euclidean"))
    A = (D <= eps).astype(np.float32)
    np.fill_diagonal(A, 0.0)
    return A, D


def h1_persistence(Y: np.ndarray, maxdim: int = 1, thresh: float | None = None):
    """
    Compute persistence using ripser (H1 loop lifetimes).
    Returns list of (birth, death) for H1; if ripser missing, returns [].
    """
    if not _HAS_RIPSER:
        return []
    res = ripser(Y, maxdim=maxdim, thresh=thresh)
    H1 = res.get("dgms", [[], []])[1]
    # Keep only finite bars
    H1 = [(float(b), float(d)) for (b, d) in H1 if np.isfinite(d)]
    return H1


def top_L_persistent_loops(Y: np.ndarray, tau_threshold: float | None = None, L: int | None = None):
    """
    Select top-L H1 bars by persistence or all above tau_threshold.
    Returns indices into the sorted list and list of (b,d, tau).
    """
    bars = h1_persistence(Y, maxdim=1)
    if not bars:
        return [], []
    enriched = [(b, d, d - b) for (b, d) in bars]
    enriched.sort(key=lambda z: z[2], reverse=True)
    if tau_threshold is not None:
        enriched = [z for z in enriched if z[2] >= tau_threshold]
    if L is not None:
        enriched = enriched[:L]
    idxs = list(range(len(enriched)))
    return idxs, enriched


def knee_vectors_from_loops(Y: np.ndarray,
                            loops: list[tuple[float, float, float]],
                            heuristic: str = "curvature",
                            k_neighbors: int = 10) -> np.ndarray:
    """
    Map persistent loops to knee vectors kappa(i).
    Practical heuristic:
      - For 2D objectives: estimate curvature along a smoothed polygonal chain (sorted by angle),
        then pick local maxima near scales corresponding to long bars.
      - For k>2: use density-weighted central points near minimal chord distances (proxy for bends).

    Returns K = [L x k] knee vectors.
    """
    if Y.ndim != 2 or Y.shape[0] < 5:
        return np.empty((0, Y.shape[1]))

    k = Y.shape[1]
    if k == 2:
        # Angle sort around centroid to build a loop-like ordering
        c = Y.mean(axis=0)
        angles = np.arctan2(Y[:, 1] - c[1], Y[:, 0] - c[0])
        order = np.argsort(angles)
        Yr = Y[order]

        # Smooth with moving average
        win = max(3, min(11, Y.shape[0] // 10 * 2 + 1))
        pad = win // 2
        padY = np.vstack([Yr[[0]*pad], Yr, Yr[[-1]*pad]])
        ker = np.ones(win) / win
        Ys = np.column_stack([np.convolve(padY[:, d], ker, mode="valid") for d in range(2)])

        # Discrete curvature κ ≈ |y''| / (1 + |y'|^2)^(3/2)
        d1 = np.gradient(Ys, axis=0)
        d2 = np.gradient(d1, axis=0)
        curv = np.linalg.norm(d2, axis=1) / (1e-9 + (1.0 + (np.linalg.norm(d1, axis=1) ** 2)) ** 1.5)

        # pick L local maxima proportional to number of loops
        L = max(1, len(loops)) if loops else 1
        idxs = np.argpartition(-curv, range(min(L, len(curv))))[:L]
        knees = Ys[np.sort(idxs)]
        return knees

    # k >= 3: use density + minimal chord
    D = squareform(pdist(Y, metric="euclidean"))
    np.fill_diagonal(D, np.inf)
    # chord = nearest neighbor distance; density proxy = 1/mean_kNN
    k_eff = min(k_neighbors, Y.shape[0] - 1)
    nn = np.partition(D, kth=k_eff, axis=1)[:, :k_eff]
    chord = nn.min(axis=1)
    dens = 1.0 / (1e-9 + nn.mean(axis=1))
    score = dens / (1e-9 + chord)
    L = max(1, len(loops)) if loops else 1
    top = np.argpartition(-score, range(min(L, len(score))))[:L]
    return Y[np.sort(top)]
