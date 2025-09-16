# tagon/case_study/vocap.py
"""
Vo-CAP FEM case-study placeholder.

This module is a thin shim so that the repository structure mirrors the paper.
In practice, you would implement:
  - evaluate(x): run DEFORM-3D (or your FEM) for geometry x = [β, TL, TCL]
  - return objectives: [mean effective strain (to MINIMIZE as -strain), max load, CV]
We keep it as NotImplementedError to avoid distributing proprietary FEM scripts.
"""

from __future__ import annotations
import numpy as np


def bounds() -> np.ndarray:
    # β (deg), TL (mm), TCL (mm)
    return np.array([[30.0, 180.0],
                     [10.0, 40.0],
                     [10.0, 50.0]], dtype=float)


def evaluate(x: np.ndarray) -> np.ndarray:
    raise NotImplementedError(
        "Vo-CAP evaluation is domain-specific (FEM). "
        "Please integrate your simulator and return [f1, f2, f3] in minimization form."
    )
