"""
3D PyTorch differentiable neural morphology field for soft-body hardware evolution.

Maps normalized initial 3D cube coordinates (u, v, w) in [-1, 1]^3 through low-frequency
Fourier features + MLP to per-particle 3D hardware traits:
  - alpha     in [alpha_min, 1.0]: material presence (SIMP density; core solid + outer latent cells)
  - bone      in [0.0, 1.0]:       bone-muscle trade-off
  - E         in [E_soft, E_bone]: Young's modulus
  - fiber_dir in S^2 (unit 3D):    learnable 3D muscle fiber orientation field
  - (c1, s1, c2, s2):              dual-harmonic (omega + 2*omega) actuation weights
Plus a learnable global driving frequency:
  - omega = 2 * pi * freq_hz, with freq_hz in [freq_min, freq_max].
"""

import math
from typing import Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_seed_embryo_3d(
    nx: int = 96,
    ny: int = 24,
    nz: int = 24,
    domain_x: float = 3.2,
    domain_y: float = 0.8,
    domain_z: float = 0.8,
    cube_edge_particles: int = 16,
    x_start: float = 0.20,
    y_start: float = 0.09,
    z_center: float = 0.40,
    ppc_1d: int = 2,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Build a uniform 3D cubic seed embryo (N = cube_edge_particles^3) directly above
    flat ground (y = 0.08). Outer shell cells start with low alpha as latent growth cells.

    Returns:
        x0:   (N, 3) float32 world coordinates
        uvw:  (N, 3) float32 normalized coordinates in [-1, 1]^3
        vol0: float initial particle volume (dx / ppc_1d)^3
    """
    dx = domain_x / float(nx)
    spacing = dx / float(ppc_1d)
    vol0 = spacing ** 3

    side_len = cube_edge_particles * spacing
    z_start = z_center - 0.5 * side_len

    idx = np.arange(cube_edge_particles, dtype=np.float32) + 0.5
    xs = x_start + idx * spacing
    ys = y_start + idx * spacing
    zs = z_start + idx * spacing

    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    x0 = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1).astype(np.float32)

    u = 2.0 * (x0[:, 0] - 0.5 * (float(xs.min()) + float(xs.max()))) / max(float(xs.max() - xs.min()), 1e-6)
    v = 2.0 * (x0[:, 1] - 0.5 * (float(ys.min()) + float(ys.max()))) / max(float(ys.max() - ys.min()), 1e-6)
    w = 2.0 * (x0[:, 2] - 0.5 * (float(zs.min()) + float(zs.max()))) / max(float(zs.max() - zs.min()), 1e-6)
    uvw = np.stack([u, v, w], axis=-1).astype(np.float32)

    return x0, uvw, vol0


class NeuralMorphologyField3D(nn.Module):
    """
    3D coordinate MLP with low-frequency Fourier features producing smooth 3D
    morphology (core solid + outer latent cells), bone/muscle differentiation,
    3D muscle fiber directions, dual-harmonic actuation, and learnable frequency.
    """

    def __init__(
        self,
        num_freqs: int = 3,
        hidden_dim: int = 96,
        alpha_min: float = 0.02,
        E_soft: float = 250.0,
        E_bone: float = 1250.0,
        core_alpha_bias: float = 1.1,
        outer_alpha_bias: float = -1.8,
        core_radius: float = 0.55,
        core_sharpness: float = 8.0,
        init_bone_bias: float = -0.85,
        freq_min: float = 1.5,
        freq_max: float = 5.5,
        init_freq_hz: float = 2.5,
    ):
        super().__init__()
        self.num_freqs = num_freqs
        self.alpha_min = float(alpha_min)
        self.E_soft = float(E_soft)
        self.E_bone = float(E_bone)
        self.core_alpha_bias = float(core_alpha_bias)
        self.outer_alpha_bias = float(outer_alpha_bias)
        self.core_radius = float(core_radius)
        self.core_sharpness = float(core_sharpness)
        self.freq_min = float(freq_min)
        self.freq_max = float(freq_max)

        in_dim = 3 + 6 * num_freqs
        # Outputs: [alpha_delta, bone, fx, fy, fz, c1, s1, c2, s2] -> 9 channels
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 9),
        )

        # Learnable global driving frequency (logit-parameterized in [freq_min, freq_max])
        p0 = (init_freq_hz - self.freq_min) / max(self.freq_max - self.freq_min, 1e-6)
        p0 = min(max(p0, 1e-3), 1.0 - 1e-3)
        self.raw_freq = nn.Parameter(torch.tensor([math.log(p0 / (1.0 - p0))], dtype=torch.float32))

        self._init_weights(init_bone_bias)

    def _init_weights(self, init_bone_bias: float):
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.8)
                nn.init.zeros_(m.bias)
        last: nn.Linear = self.net[-1]
        nn.init.normal_(last.weight, mean=0.0, std=0.05)
        with torch.no_grad():
            last.bias[0] = 0.0              # alpha prior handled by core/outer spatial bias
            last.bias[1] = init_bone_bias   # bone ~ 0.30
            last.bias[2] = 1.0              # initial fiber along +x
            last.bias[3] = 0.0
            last.bias[4] = 0.0
            last.bias[5] = 0.0              # c1
            last.bias[6] = 0.0              # s1
            last.bias[7] = 0.0              # c2
            last.bias[8] = 0.0              # s2

    def encode(self, uvw: torch.Tensor) -> torch.Tensor:
        feats = [uvw]
        for k in range(1, self.num_freqs + 1):
            ang = float(k) * math.pi * uvw
            feats.append(torch.sin(ang))
            feats.append(torch.cos(ang))
        return torch.cat(feats, dim=-1)

    def get_omega(self) -> Tuple[torch.Tensor, torch.Tensor]:
        freq_hz = self.freq_min + (self.freq_max - self.freq_min) * torch.sigmoid(self.raw_freq)
        omega = (2.0 * math.pi) * freq_hz
        return omega, freq_hz

    def forward(self, uvw: torch.Tensor):
        """
        Returns:
            alpha:     (N,)
            bone:      (N,)
            E:         (N,)
            fiber_dir: (N, 3) unit vectors
            c1, s1:    (N,) fundamental harmonic weights
            c2, s2:    (N,) 2nd harmonic weights
            omega:     (1,) learnable angular frequency (rad/s)
            freq_hz:   (1,) learnable frequency (Hz)
        """
        h = self.encode(uvw)
        out = self.net(h)

        # Core solid (~0.75) + outer shell latent growth cells (~0.16)
        r_box = uvw.abs().amax(dim=-1)
        core_mask = torch.sigmoid((self.core_radius - r_box) * self.core_sharpness)
        alpha_prior_logit = self.outer_alpha_bias + (self.core_alpha_bias - self.outer_alpha_bias) * core_mask
        alpha = self.alpha_min + (1.0 - self.alpha_min) * torch.sigmoid(out[:, 0] + alpha_prior_logit)

        bone = torch.sigmoid(out[:, 1])
        E = self.E_soft + bone * (self.E_bone - self.E_soft)
        fiber_dir = F.normalize(out[:, 2:5], dim=-1, eps=1e-6)
        c1 = out[:, 5]
        s1 = out[:, 6]
        c2 = out[:, 7]
        s2 = out[:, 8]
        omega, freq_hz = self.get_omega()
        return alpha, bone, E, fiber_dir, c1, s1, c2, s2, omega, freq_hz
