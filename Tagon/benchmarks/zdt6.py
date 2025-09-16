# tagon/benchmarks/zdt6.py
"""
ZDT6 placeholder (2D minimization); included for completeness.
"""

from __future__ import annotations
import numpy as np


def F(x: np.ndarray) -> np.ndarray:
    x1 = x[0]
    g = 1 + 9 * (np.sum(x[1:]) / (len(x) - 1)) ** 0.25 if len(x) > 1 else 1.0
    f1 = 1 - np.exp(-4 * x1) * np.sin(6 * np.pi * x1) ** 6
    f2 = g * (1 - (f1 / g) ** 2)
    return np.array([f1, f2], dtype=float)
