"""
3D PyTorch differentiable neural morphology field for underwater soft-body evolution.

Same Fourier-feature + MLP architecture as run/models/morph_field_3d.py, with the
seed embryo suspended at the center of the 3D water tunnel (y_center=0.40, z_center=0.40).
"""

import math
from typing import Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_seed_embryo_swim_3d(
    nx: int = 60,
    ny: int = 20,
    nz: int = 20,
    domain_x: float = 2.4,
    domain_y: float = 0.8,
    domain_z: float = 0.8,
    cube_edge_particles: int = 16,
    x_center: float = 1.20,
    y_center: float = 0.40,
    z_center: float = 0.40,
    ppc_1d: int = 2,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Build a uniform 3D cubic seed embryo suspended in the center of the water tunnel.

    Returns:
        x0:   (N, 3) float32 world coordinates
        uvw:  (N, 3) float32 normalized coordinates in [-1, 1]^3
        vol0: float initial particle volume
    """
    dx = domain_x / float(nx)
    spacing = dx / float(ppc_1d)
    vol0 = spacing ** 3

    side_len = cube_edge_particles * spacing
    x_start = x_center - 0.5 * side_len
    y_start = y_center - 0.5 * side_len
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

    return x0, uvw, float(vol0)


class NeuralMorphologyField3D(nn.Module):
    """3D coordinate MLP producing morphology, bone/muscle, 3D fiber field, actuation, and frequency."""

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
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 9),
        )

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
            last.bias[0] = 0.0
            last.bias[1] = init_bone_bias
            last.bias[2] = 1.0
            last.bias[3] = 0.0
            last.bias[4] = 0.0
            last.bias[5] = 0.0
            last.bias[6] = 0.0
            last.bias[7] = 0.0
            last.bias[8] = 0.0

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
        h = self.encode(uvw)
        out = self.net(h)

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
