# tagon/run_tagon.py
"""
Minimal runnable example of TAGON on KNO2.

Pipeline:
- Initialize with LHS samples
- Loop: PH -> multi-knee -> GNN -> GPR -> acquisition -> optimizer -> new sample
- Report HV and IGD+ against analytic reference
"""

from __future__ import annotations
import numpy as np
from scipy.stats.qmc import LatinHypercube

from tagon.benchmarks import kno2
from tagon.ph_utils import epsilon_nondominated, vr_graph, top_L_persistent_loops, knee_vectors_from_loops
from tagon.gnn import triangle_list, train_gnn
from tagon.gpr import MultiOutputGPR
from tagon.acquisition import Acquisition
from tagon.optimizer import argmax_acq
from tagon.metrics import hv_2d, igd_plus


def main(seed: int = 42, init_n: int = 8, budget: int = 30):
    rng = np.random.default_rng(seed)
    # Decision bounds (KNO2 uses x in [0,1]^2, but only x[0] matters)
    bounds = np.array([[0.0, 1.0], [0.0, 1.0]], dtype=float)

    # Initial LHS
    lhs = LatinHypercube(d=2, seed=seed).random(init_n)
    X = bounds[:, 0] + lhs * (bounds[:, 1] - bounds[:, 0])
    Y = np.row_stack([kno2.F(x) for x in X])

    # Reference set for metrics
    R = kno2.pareto_reference(800)
    ref_point = (1.1, 1.1)

    # Models
    gpr = MultiOutputGPR(n_obj=2, length_scale=0.2, noise=1e-6)
    acq = Acquisition(lambdas=(0.5, 0.3, 0.2), beta=6.0)

    iters = budget - init_n
    for t in range(iters):
        # Non-dominated set (robust eps=0 for clean benchmark)
        mask_nd = epsilon_nondominated(Y, eps=0.0)
        Y_nd = Y[mask_nd]

        # Topology: persistence -> multi-knee
        _, loops = top_L_persistent_loops(Y_nd, tau_threshold=None, L=None)  # auto
        knees = knee_vectors_from_loops(Y_nd, loops, heuristic="curvature")

        # Graph for GNN at an adaptive epsilon (median distance on ND set)
        if len(Y_nd) >= 5:
            D = np.sqrt(((Y_nd[:, None, :] - Y_nd[None, :, :]) ** 2).sum(-1))
            eps = np.median(D) * 1.2
        else:
            eps = 0.25
        A, _ = vr_graph(Y_nd, eps)
        tris = triangle_list(A)

        # Weak supervision targets
        tau = np.array([lp[2] for lp in loops], dtype=np.float32) if loops else np.zeros(len(Y_nd), dtype=np.float32)
        if len(tau) != len(Y_nd):  # map bar set to nodes: fallback – use density proxy
            tau = np.zeros(len(Y_nd), dtype=np.float32)
        # distance to nearest knee
        if knees is None or len(knees) == 0:
            d2k = np.ones(len(Y_nd), dtype=np.float32)
        else:
            d2k = np.sqrt(((Y_nd[:, None, :] - knees[None, :, :]) ** 2).sum(-1)).min(axis=1).astype(np.float32)

        # Train motif-aware GNN (small, fast)
        _, _, motif = train_gnn(F=Y_nd, A=A, triangles=tris, tau=tau, dist_to_knees=d2k,
                                hidden=64, layers=2, epochs=200, lr=1e-3)

        # Fit GPR on all data
        gpr.fit(X, Y)

        # Acquisition wrapper for optimizer
        def acq_fun(C: np.ndarray) -> np.ndarray:
            F_pred, S_pred = gpr.predict(C, return_std=True)
            # Need motif scores for *candidates*; approximate by nearest ND node’s motif
            if len(Y_nd) == 0:
                motif_c = np.zeros(len(C))
            else:
                d = np.sqrt(((F_pred[:, None, :] - Y_nd[None, :, :]) ** 2).sum(-1))
                nn = np.argmin(d, axis=1)
                motif_c = motif[nn]
            alpha = acq(F_pred, motif_c, S_pred, knees=knees)
            return alpha

        # Maximize acquisition
        x_new, a_new = argmax_acq(acq_fun, bounds, n_cand=200, top_k=5, seed=seed + t)
        y_new = kno2.F(x_new)

        # Update data
        X = np.row_stack([X, x_new])
        Y = np.row_stack([Y, y_new])

        # Progress (optional prints)
        if (t + 1) % 5 == 0 or t == iters - 1:
            hv = hv_2d(Y, ref_point)
            igd = igd_plus(Y, R)
            print(f"[iter {t+1:02d}] HV={hv:.4f}  IGD+={igd:.4f}  alpha_max={a_new:.4f}")

    hv = hv_2d(Y, ref_point)
    igd = igd_plus(Y, R)
    print(f"Final: HV={hv:.4f}, IGD+={igd:.4f} (N={len(X)})")
    return X, Y


if __name__ == "__main__":
    main()
