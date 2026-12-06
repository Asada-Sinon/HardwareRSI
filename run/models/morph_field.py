"""
PyTorch differentiable neural morphology field for 2D soft-body evolution.

Maps normalized initial particle coordinates (u, v) in [-1, 1]^2 through
low-frequency Fourier features + lightweight MLP to per-particle hardware traits:
  - alpha in [alpha_min, 1.0]: material presence (SIMP density)
  - bone  in [0.0, 1.0]:       bone-muscle trade-off (stiffness vs contractility)
  - E     in [E_soft, E_bone]: Young's modulus E = E_soft + bone * (E_bone - E_soft)
  - (c_p, s_p):                smooth harmonic actuation coefficients
"""

import math
from typing import Tuple
import numpy as np
import torch
import torch.nn as nn


def build_seed_embryo(
    nx: int = 64,
    ny: int = 32,
    domain_x: float = 1.0,
    domain_y: float = 0.5,
    x_min: float = 0.14,
    x_max: float = 0.38,
    y_min: float = 0.09,
    y_max: float = 0.21,
    ppc_1d: int = 2,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Build a uniform rectangular 2D seed embryo directly above ground (y = 0.08).

    Returns:
        x0:   (N, 2) float32 initial particle positions in world coordinates
        uv:   (N, 2) float32 normalized coordinates in [-1, 1]^2
        vol0: float initial particle volume (dx / ppc_1d)^2
    """
    dx = domain_x / float(nx)
    spacing = dx / float(ppc_1d)
    vol0 = spacing * spacing

    xs = np.arange(x_min + 0.5 * spacing, x_max, spacing, dtype=np.float32)
    ys = np.arange(y_min + 0.5 * spacing, y_max, spacing, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    x0 = np.stack([gx.ravel(), gy.ravel()], axis=-1).astype(np.float32)

    x_lo, x_hi = float(xs.min()), float(xs.max())
    y_lo, y_hi = float(ys.min()), float(ys.max())
    u = 2.0 * (x0[:, 0] - 0.5 * (x_lo + x_hi)) / max(x_hi - x_lo, 1e-6)
    v = 2.0 * (x0[:, 1] - 0.5 * (y_lo + y_hi)) / max(y_hi - y_lo, 1e-6)
    uv = np.stack([u, v], axis=-1).astype(np.float32)

    return x0, uv, vol0


class NeuralMorphologyField(nn.Module):
    """
    Coordinate MLP with low-frequency Fourier features producing smooth,
    spatially coherent morphology, bone/muscle distribution, and actuation phases.
    """

    def __init__(
        self,
        num_freqs: int = 3,
        hidden_dim: int = 64,
        alpha_min: float = 0.02,
        E_soft: float = 250.0,
        E_bone: float = 1250.0,
        init_alpha_bias: float = 0.85,
        init_bone_bias: float = -0.85,
    ):
        super().__init__()
        self.num_freqs = num_freqs
        self.alpha_min = float(alpha_min)
        self.E_soft = float(E_soft)
        self.E_bone = float(E_bone)

        in_dim = 2 + 4 * num_freqs
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 4),
        )
        self._init_weights(init_alpha_bias, init_bone_bias)

    def _init_weights(self, init_alpha_bias: float, init_bone_bias: float):
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.8)
                nn.init.zeros_(m.bias)
        # Keep initial embryo nearly uniform soft tissue with small smooth perturbations
        last: nn.Linear = self.net[-1]
        nn.init.normal_(last.weight, mean=0.0, std=0.05)
        with torch.no_grad():
            last.bias[0] = init_alpha_bias   # sigmoid(0.85) ~ 0.70 -> uniform solid embryo
            last.bias[1] = init_bone_bias    # sigmoid(-0.85) ~ 0.30 -> soft initial embryo
            last.bias[2] = 0.0               # c_p ~ 0
            last.bias[3] = 0.0               # s_p ~ 0

    def encode(self, uv: torch.Tensor) -> torch.Tensor:
        feats = [uv]
        for k in range(1, self.num_freqs + 1):
            ang = float(k) * math.pi * uv
            feats.append(torch.sin(ang))
            feats.append(torch.cos(ang))
        return torch.cat(feats, dim=-1)

    def forward(self, uv: torch.Tensor):
        """
        Args:
            uv: (N, 2) tensor of normalized coordinates in [-1, 1]^2
        Returns:
            alpha: (N,) in [alpha_min, 1.0]
            bone:  (N,) in [0.0, 1.0]
            E:     (N,) in [E_soft, E_bone]
            c_p:   (N,) sin harmonic weight
            s_p:   (N,) cos harmonic weight
        """
        h = self.encode(uv)
        out = self.net(h)
        alpha = self.alpha_min + (1.0 - self.alpha_min) * torch.sigmoid(out[:, 0])
        bone = torch.sigmoid(out[:, 1])
        E = self.E_soft + bone * (self.E_bone - self.E_soft)
        c_p = out[:, 2]
        s_p = out[:, 3]
        return alpha, bone, E, c_p, s_p
