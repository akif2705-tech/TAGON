# tagon/gnn.py
"""
Motif-aware Graph Neural Network with triangle aggregation.

- Graph: nodes = Pareto points; edges from VR graph; triangles from 2-simplices.
- Feature init h_i^(0) = [normalized f_i || persistence τ_i || d(y_i, K_t)]
- Update: h_i^{l+1} = σ( Ws h_i^l + W1 sum_{j∈N1(i)} h_j^l + W2 sum_{Δ(i,j,q)} (h_j^l + h_q^l)/2 )
- Weak supervision: PH-derived targets (τ_i, knee distances)
"""

from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn


def normalize_rows(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    X = X.astype(np.float64)
    m = np.linalg.norm(X, axis=1, keepdims=True)
    m[m < eps] = 1.0
    return (X / m).astype(np.float32)


def triangle_list(A: np.ndarray) -> list[tuple[int, int, int]]:
    """
    Enumerate triangles (i<j<k) where A is symmetric 0/1 adjacency.
    """
    n = A.shape[0]
    tris = []
    for i in range(n):
        nbrs = np.where(A[i] > 0)[0]
        for u in nbrs:
            if u <= i: 
                continue
            common = np.intersect1d(nbrs, np.where(A[u] > 0)[0], assume_unique=False)
            for v in common:
                if v <= u:
                    continue
                if A[v, i] > 0:
                    tris.append((i, u, v))
    return tris


class MotifGNN(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64, layers: int = 2):
        super().__init__()
        self.L = layers
        self.Ws = nn.ModuleList([nn.Linear(in_dim if i == 0 else hidden, hidden) for i in range(layers)])
        self.W1 = nn.ModuleList([nn.Linear(in_dim if i == 0 else hidden, hidden) for i in range(layers)])
        self.W2 = nn.ModuleList([nn.Linear(in_dim if i == 0 else hidden, hidden) for i in range(layers)])
        self.act = nn.GELU()
        self.readout = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1)  # motif sensitivity score in [unbounded]; later min-max normalized
        )

    def forward(self, H0: torch.Tensor, A: torch.Tensor, triangles: list[tuple[int,int,int]]):
        """
        H0: [n, in_dim], A: [n, n] 0/1
        """
        H = H0
        for l in range(self.L):
            # 1-simplex aggregation
            deg = A.sum(dim=1, keepdim=True).clamp(min=1.0)
            m1 = (A @ H) / deg
            # 2-simplex aggregation
            if len(triangles) > 0:
                tri_acc = torch.zeros_like(H)
                for (i, j, q) in triangles:
                    tri_acc[i] += (H[j] + H[q]) * 0.5
                    tri_acc[j] += (H[i] + H[q]) * 0.5
                    tri_acc[q] += (H[i] + H[j]) * 0.5
                tri_counts = torch.zeros(H.size(0), 1, device=H.device)
                for (i, j, q) in triangles:
                    tri_counts[i] += 1.0
                    tri_counts[j] += 1.0
                    tri_counts[q] += 1.0
                tri_counts = tri_counts.clamp(min=1.0)
                m2 = tri_acc / tri_counts
            else:
                m2 = torch.zeros_like(H)

            H = self.act(self.Ws[l](H) + self.W1[l](m1) + self.W2[l](m2))
        score = self.readout(H).squeeze(-1)
        return H, score

    @staticmethod
    def init_features(F: np.ndarray,
                      tau: np.ndarray,
                      dist_to_knees: np.ndarray) -> np.ndarray:
        """
        h_i^(0) = [normalized F_i || τ_i || d(y_i, K_t)]
        """
        F_norm = normalize_rows(F)
        tau_col = tau.reshape(-1, 1).astype(np.float32)
        d_col = dist_to_knees.reshape(-1, 1).astype(np.float32)
        return np.concatenate([F_norm, tau_col, d_col], axis=1)


def train_gnn(F: np.ndarray,
              A: np.ndarray,
              triangles: list[tuple[int,int,int]],
              tau: np.ndarray,
              dist_to_knees: np.ndarray,
              hidden: int = 64,
              layers: int = 2,
              epochs: int = 200,
              lr: float = 1e-3,
              device: str = "cpu") -> tuple[MotifGNN, np.ndarray, np.ndarray]:
    """
    Weakly-supervised training with PH-derived targets:
      target_i = α τ_i_norm + (1-α)(1 - norm(dist_to_knees))
    """
    n = F.shape[0]
    # Normalize targets to [0,1]
    tau_n = (tau - tau.min()) / (1e-9 + (tau.max() - tau.min())) if np.any(tau) else np.zeros_like(tau)
    d_n = (dist_to_knees - dist_to_knees.min()) / (1e-9 + (dist_to_knees.max() - dist_to_knees.min()))
    target = 0.6 * tau_n + 0.4 * (1.0 - d_n)
    target = target.astype(np.float32)

    H0 = MotifGNN.init_features(F, tau, dist_to_knees)
    model = MotifGNN(in_dim=H0.shape[1], hidden=hidden, layers=layers).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = nn.MSELoss()

    H0_t = torch.from_numpy(H0).to(device)
    A_t = torch.from_numpy(A.astype(np.float32)).to(device)
    y_t = torch.from_numpy(target).to(device)

    for _ in range(epochs):
        model.train()
        _, score = model(H0_t, A_t, triangles)
        loss = loss_fn(score, y_t)
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        H, score = model(H0_t, A_t, triangles)
    motif = score.detach().cpu().numpy()
    # Min-max normalize motif score to [0,1]
    motif = (motif - motif.min()) / (1e-9 + (motif.max() - motif.min())) if n > 1 else motif
    return model, H.detach().cpu().numpy(), motif
