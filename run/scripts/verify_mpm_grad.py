"""
Step 1: Gradient verification for differentiable 2D MLS-MPM (wp.Tape vs central finite differences).

Verifies autodiff gradients w.r.t.:
  1) alpha (material density / SIMP presence)
  2) E     (Young's modulus)
  3) (c_p, s_p) (harmonic muscle actuation weights)

Uses directional central finite differences along multiple random directions
so the perturbation signal across all N particles is well above float32 ULP.
"""

import os
import sys
import math
import time
import numpy as np
import torch
import warp as wp

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RUN_DIR = os.path.dirname(SCRIPT_DIR)
if RUN_DIR not in sys.path:
    sys.path.insert(0, RUN_DIR)

from models.morph_field import build_seed_embryo
from sim.diff_mpm2d import DiffMPMConfig2D, DiffMLSMPM2DSim, run_diff_mpm2d


def compute_loss(
    alpha: torch.Tensor,
    E: torch.Tensor,
    bone: torch.Tensor,
    c_p: torch.Tensor,
    s_p: torch.Tensor,
    x0_x: torch.Tensor,
    sim: DiffMLSMPM2DSim,
) -> torch.Tensor:
    x_T = run_diff_mpm2d(alpha, E, bone, c_p, s_p, sim)
    denom = alpha.sum() + 1e-8
    delta_com_x = (alpha * (x_T[:, 0] - x0_x)).sum() / denom
    v_x_avg = delta_com_x / sim.cfg.duration
    return -v_x_avg


def compare_grads(name: str, g_ad: np.ndarray, g_fd: np.ndarray, full_ad_norm: float):
    norm_ad = float(np.linalg.norm(g_ad))
    norm_fd = float(np.linalg.norm(g_fd))
    cos_sim = float(np.dot(g_ad, g_fd) / (norm_ad * norm_fd + 1e-30))
    rel_err = float(np.linalg.norm(g_ad - g_fd) / (norm_fd + 1e-30))
    max_abs = float(np.max(np.abs(g_ad - g_fd)))
    passed = (full_ad_norm > 1e-10) and (cos_sim > 0.99) and (rel_err < 0.05)
    status = "PASS" if passed else "FAIL"
    print(
        f"[{status}] {name:10s} | cos_sim={cos_sim:.6f} | rel_err={rel_err:.4e} "
        f"| ||g_ad||={full_ad_norm:.4e} | max_abs={max_abs:.4e}"
    )
    return passed, cos_sim, rel_err


def main():
    wp.init()
    device = "cuda:0"
    torch.manual_seed(42)
    np.random.seed(42)

    cfg = DiffMPMConfig2D(
        nx=64,
        ny=32,
        dt=2.5e-4,
        n_steps=40,         # 40 substeps = 0.01s rollout
        damping=1.5,
        A_max=1.0,
        act_stress_scale=140.0,
        freq_hz=2.5,
        ramp_time=0.0,      # active immediately for strong actuation gradient
        device=device,
    )

    x0, uv, vol0 = build_seed_embryo(nx=cfg.nx, ny=cfg.ny, domain_x=cfg.domain_x, domain_y=cfg.domain_y)
    sim = DiffMLSMPM2DSim(cfg, x0, vol0)
    n = sim.n_particles
    print(f"Seed embryo: {n} particles, grid={cfg.nx}x{cfg.ny}, n_steps={cfg.n_steps}, dt={cfg.dt}")

    # Smooth spatially varying test traits
    u = uv[:, 0]
    v = uv[:, 1]
    alpha_np = (0.55 + 0.25 * np.cos(1.5 * u) * np.cos(1.0 * v)).astype(np.float32)
    bone_np = (0.30 + 0.20 * v).astype(np.float32)
    E_np = (250.0 + bone_np * 1000.0).astype(np.float32)
    c_np = (0.6 * np.sin(math.pi * u) + 0.2).astype(np.float32)
    s_np = (0.5 * np.cos(math.pi * u) - 0.15).astype(np.float32)

    x0_x = torch.tensor(x0[:, 0], dtype=torch.float32, device=device)

    alpha_t = torch.tensor(alpha_np, dtype=torch.float32, device=device, requires_grad=True)
    E_t = torch.tensor(E_np, dtype=torch.float32, device=device, requires_grad=True)
    bone_t = torch.tensor(bone_np, dtype=torch.float32, device=device, requires_grad=True)
    c_t = torch.tensor(c_np, dtype=torch.float32, device=device, requires_grad=True)
    s_t = torch.tensor(s_np, dtype=torch.float32, device=device, requires_grad=True)

    # 1) Autodiff forward + backward
    t0 = time.perf_counter()
    loss = compute_loss(alpha_t, E_t, bone_t, c_t, s_t, x0_x, sim)
    loss.backward()
    torch.cuda.synchronize()
    t_ad = time.perf_counter() - t0
    print(f"Autodiff forward+backward ({cfg.n_steps} steps): {t_ad:.3f} s | loss = {loss.item():.6e}")

    g_alpha_ad = alpha_t.grad.detach().cpu().numpy().astype(np.float64)
    g_E_ad = E_t.grad.detach().cpu().numpy().astype(np.float64)
    g_c_ad = c_t.grad.detach().cpu().numpy().astype(np.float64)
    g_s_ad = s_t.grad.detach().cpu().numpy().astype(np.float64)

    for name, arr in [("alpha", g_alpha_ad), ("E", g_E_ad), ("c_p", g_c_ad), ("s_p", g_s_ad)]:
        assert np.all(np.isfinite(arr)), f"NaN/Inf in autodiff gradient for {name}!"

    base_a = alpha_t.detach().clone()
    base_E = E_t.detach().clone()
    base_b = bone_t.detach().clone()
    base_c = c_t.detach().clone()
    base_s = s_t.detach().clone()

    def eval_loss_no_grad(a_arr, e_arr, b_arr, c_arr, s_arr) -> float:
        with torch.no_grad():
            x_T = run_diff_mpm2d(a_arr, e_arr, b_arr, c_arr, s_arr, sim)
            # Accumulate in float64 to avoid reduction rounding noise
            a64 = a_arr.double()
            dx64 = (x_T[:, 0] - x0_x).double()
            delta_com = (a64 * dx64).sum() / (a64.sum() + 1e-8)
            return float((-delta_com / sim.cfg.duration).item())

    num_dirs = 16
    rng = np.random.default_rng(123)

    def directional_check(name: str, g_ad_vec: np.ndarray, perturb_fn, eps: float):
        ad_proj = np.zeros(num_dirs, dtype=np.float64)
        fd_proj = np.zeros(num_dirs, dtype=np.float64)
        dim = len(g_ad_vec)
        for k in range(num_dirs):
            d = rng.standard_normal(dim)
            d = d / np.linalg.norm(d)
            ad_proj[k] = float(np.dot(g_ad_vec, d))
            lp = eval_loss_no_grad(*perturb_fn(d, +eps))
            lm = eval_loss_no_grad(*perturb_fn(d, -eps))
            fd_proj[k] = (lp - lm) / (2.0 * eps)
        return compare_grads(name, ad_proj, fd_proj, float(np.linalg.norm(g_ad_vec)))

    print("-" * 92)
    # Note: d is unit-norm in R^dim, so per-particle delta is eps / sqrt(dim)
    p1, _, _ = directional_check(
        "alpha",
        g_alpha_ad,
        lambda d, s: (base_a + s * torch.tensor(d, dtype=torch.float32, device=device), base_E, base_b, base_c, base_s),
        eps=4e-2,   # ~1.8e-3 per particle
    )
    p2, _, _ = directional_check(
        "E",
        g_E_ad,
        lambda d, s: (base_a, base_E + s * torch.tensor(d, dtype=torch.float32, device=device), base_b, base_c, base_s),
        eps=80.0,   # ~3.7 per particle (<1% of E)
    )
    g_cs_ad = np.concatenate([g_c_ad, g_s_ad])
    p3, _, _ = directional_check(
        "(c_p, s_p)",
        g_cs_ad,
        lambda d, s: (
            base_a,
            base_E,
            base_b,
            base_c + s * torch.tensor(d[:n], dtype=torch.float32, device=device),
            base_s + s * torch.tensor(d[n:], dtype=torch.float32, device=device),
        ),
        eps=5e-2,   # ~1.6e-3 per particle
    )
    print("-" * 92)

    if p1 and p2 and p3:
        print("ALL GRADIENT CHECKS PASSED!")
        sys.exit(0)
    else:
        print("GRADIENT CHECK FAILED!")
        sys.exit(1)


if __name__ == "__main__":
    main()
