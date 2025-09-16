# tagon/benchmarks/kno2.py
"""
KNO2 benchmark with two pronounced knees (Tanabe & Ishibuchi variant).
We provide:
- decision space Ω = [0,1]^2 (can be extended)
- objective functions (minimization)
- analytic Pareto set sampler for reference metrics
"""

from __future__ import annotations
import numpy as np


def f1(x: np.ndarray) -> float:
    # knee-like: convex + cosine ripple
    t = x[0]
    return t + 0.1 * np.cos(5.0 * np.pi * t)


def f2(x: np.ndarray) -> float:
    t = x[0]
    return (1 - t) + 0.1 * np.cos(5.0 * np.pi * (1 - t))


def F(x: np.ndarray) -> np.ndarray:
    return np.array([f1(x), f2(x)], dtype=float)


def sample_decisions(n: int, seed: int | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random((n, 2))


def pareto_reference(n_points: int = 800) -> np.ndarray:
    ts = np.linspace(0.0, 1.0, n_points)
    R = np.column_stack([ts + 0.1 * np.cos(5 * np.pi * ts),
                         (1 - ts) + 0.1 * np.cos(5 * np.pi * (1 - ts))])
    return R
