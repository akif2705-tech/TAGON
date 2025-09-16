# tagon/optimizer.py
"""
Two-stage acquisition maximization:
  Stage 1: global candidates via LHS or Sobol
  Stage 2: local refinement via CMA-ES (fallback: Nelder–Mead)
"""

from __future__ import annotations
import numpy as np
from typing import Callable, Tuple

try:
    import cma
    _HAS_CMA = True
except Exception:
    _HAS_CMA = False

from scipy.optimize import minimize
from scipy.stats.qmc import LatinHypercube, Sobol


def sample_candidates(bounds: np.ndarray, n: int, method: str = "lhs", seed: int | None = None) -> np.ndarray:
    d = bounds.shape[0]
    if method == "sobol":
        eng = Sobol(d, scramble=True, seed=seed)
        X = eng.random_base2(int(np.ceil(np.log2(max(2, n)))))[:n]
    else:
        eng = LatinHypercube(d, seed=seed)
        X = eng.random(n)
    lower, upper = bounds[:, 0], bounds[:, 1]
    return lower + X * (upper - lower)


def argmax_acq(acq_fun: Callable[[np.ndarray], np.ndarray],
               bounds: np.ndarray,
               n_cand: int = 200,
               top_k: int = 5,
               seed: int | None = None) -> Tuple[np.ndarray, float]:
    """
    Returns (x_best, a_best).
    """
    C = sample_candidates(bounds, n_cand, method="sobol", seed=seed)
    vals = acq_fun(C)
    idxs = np.argsort(-vals)[:top_k]
    x0s = C[idxs]

    def neg_a(x: np.ndarray) -> float:
        return -float(acq_fun(x.reshape(1, -1))[0])

    best_x, best_v = x0s[0], vals[idxs[0]]
    # CMA-ES refinement (if available)
    for x0 in x0s:
        if _HAS_CMA:
            sigma0 = 0.2 * np.mean(bounds[:, 1] - bounds[:, 0])
            es = cma.CMAEvolutionStrategy(x0.tolist(), sigma0,
                                          {"bounds": [bounds[:, 0].tolist(), bounds[:, 1].tolist()],
                                           "verb_disp": 0})
            while not es.stop():
                xs = es.ask()
                es.tell(xs, [neg_a(np.array(xx)) for xx in xs])
            x_opt = np.array(es.result.xbest)
            a_opt = -neg_a(x_opt)
        else:
            res = minimize(neg_a, x0=x0, method="Nelder-Mead",
                           options={"xatol": 1e-3, "fatol": 1e-3, "maxiter": 200})
            x_opt = np.clip(res.x, bounds[:, 0], bounds[:, 1])
            a_opt = -neg_a(x_opt)

        if a_opt > best_v:
            best_v, best_x = a_opt, x_opt

    return best_x, float(best_v)
