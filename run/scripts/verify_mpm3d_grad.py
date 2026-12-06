"""
Step 1 (3D): Gradient verification for differentiable 3D MLS-MPM (wp.Tape vs central FD).

Verifies autodiff gradients w.r.t. all 5 learnable physical quantities:
  1) alpha           (SIMP material density)
  2) E               (Young's modulus)
  3) fiber_dir       (3D learnable muscle fiber direction field)
  4) (c1,s1,c2,s2)   (dual-harmonic omega + 2*omega weights)
  5) omega           (learnable global driving frequency)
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

from models.morph_field_3d import build_seed_embryo_3d
from sim.diff_mpm3d import DiffMPMConfig3D, DiffMLSMPM3DSim, run_diff_mpm3d


def compare_grads(name: str, g_ad: np.ndarray, g_fd: np.ndarray, full_ad_norm: float):
    norm_ad = float(np.linalg.norm(g_ad))
    norm_fd = float(np.linalg.norm(g_fd))
    cos_sim = float(np.dot(g_ad, g_fd) / (norm_ad * norm_fd + 1e-30))
    rel_err = float(np.linalg.norm(g_ad - g_fd) / (norm_fd + 1e-30))
    max_abs = float(np.max(np.abs(g_ad - g_fd)))
    passed = (full_ad_norm > 1e-10) and (cos_sim > 0.99) and (rel_err < 0.05)
    status = "PASS" if passed else "FAIL"
    print(
        f"[{status}] {name:14s} | cos_sim={cos_sim:.6f} | rel_err={rel_err:.4e} "
        f"| ||g_ad||={full_ad_norm:.4e} | max_abs={max_abs:.4e}"
    )
    return passed


def main():
    wp.init()
    device = "cuda:0"
    torch.manual_seed(42)
    np.random.seed(42)

    cfg = DiffMPMConfig3D(
        domain_x=1.6,
        domain_y=0.6,
        domain_z=0.6,
        nx=48,
        ny=18,
        nz=18,
        dt=5.0e-4,
        n_steps=30,         # 30 substeps = 0.015s
        damping=2.5,
        A_max=1.0,
        act_stress_scale=150.0,
        ramp_time=0.0,
        device=device,
    )

    x0, uvw, vol0 = build_seed_embryo_3d(
        nx=cfg.nx, ny=cfg.ny, nz=cfg.nz,
        domain_x=cfg.domain_x, domain_y=cfg.domain_y, domain_z=cfg.domain_z,
    )
    sim = DiffMLSMPM3DSim(cfg, x0, vol0)
    n = sim.n_particles
    print(f"3D Seed embryo: {n} particles, grid={cfg.nx}x{cfg.ny}x{cfg.nz} (dx={cfg.dx:.5f}), n_steps={cfg.n_steps}")

    u, v, w = uvw[:, 0], uvw[:, 1], uvw[:, 2]
    alpha_np = (0.55 + 0.20 * np.cos(1.5 * u) * np.cos(v) * np.cos(w)).astype(np.float32)
    bone_np = (0.30 + 0.18 * v).astype(np.float32)
    E_np = (250.0 + bone_np * 1000.0).astype(np.float32)

    # Non-trivial 3D fiber direction field (tilted in x, y, z)
    fx = 0.8 + 0.2 * np.cos(u)
    fy = 0.4 * np.sin(math.pi * u)
    fz = 0.3 * np.sin(math.pi * w)
    fiber_np = np.stack([fx, fy, fz], axis=-1).astype(np.float32)
    fiber_np /= np.linalg.norm(fiber_np, axis=-1, keepdims=True)

    c1_np = (0.5 * np.sin(math.pi * u) + 0.2).astype(np.float32)
    s1_np = (0.4 * np.cos(math.pi * u) - 0.1).astype(np.float32)
    c2_np = (0.3 * np.sin(math.pi * v) + 0.15 * w).astype(np.float32)
    s2_np = (0.25 * np.cos(math.pi * w) - 0.1).astype(np.float32)
    omega_np = np.array([2.0 * math.pi * 2.8], dtype=np.float32)

    x0_x = torch.tensor(x0[:, 0], dtype=torch.float32, device=device)

    alpha_t = torch.tensor(alpha_np, dtype=torch.float32, device=device, requires_grad=True)
    E_t = torch.tensor(E_np, dtype=torch.float32, device=device, requires_grad=True)
    bone_t = torch.tensor(bone_np, dtype=torch.float32, device=device, requires_grad=True)
    fiber_t = torch.tensor(fiber_np, dtype=torch.float32, device=device, requires_grad=True)
    c1_t = torch.tensor(c1_np, dtype=torch.float32, device=device, requires_grad=True)
    s1_t = torch.tensor(s1_np, dtype=torch.float32, device=device, requires_grad=True)
    c2_t = torch.tensor(c2_np, dtype=torch.float32, device=device, requires_grad=True)
    s2_t = torch.tensor(s2_np, dtype=torch.float32, device=device, requires_grad=True)
    omega_t = torch.tensor(omega_np, dtype=torch.float32, device=device, requires_grad=True)

    # Autodiff forward + backward
    t0 = time.perf_counter()
    x_T = run_diff_mpm3d(alpha_t, E_t, bone_t, fiber_t, c1_t, s1_t, c2_t, s2_t, omega_t, sim)
    denom = alpha_t.sum() + 1e-8
    loss = -((alpha_t * (x_T[:, 0] - x0_x)).sum() / denom) / cfg.duration
    loss.backward()
    torch.cuda.synchronize()
    print(f"Autodiff forward+backward ({cfg.n_steps} steps): {time.perf_counter() - t0:.3f} s | loss = {loss.item():.6e}")

    g_alpha_ad = alpha_t.grad.detach().cpu().numpy().astype(np.float64)
    g_E_ad = E_t.grad.detach().cpu().numpy().astype(np.float64)
    g_fiber_ad = fiber_t.grad.detach().cpu().numpy().astype(np.float64).ravel()
    g_harm_ad = np.concatenate([
        c1_t.grad.detach().cpu().numpy().astype(np.float64),
        s1_t.grad.detach().cpu().numpy().astype(np.float64),
        c2_t.grad.detach().cpu().numpy().astype(np.float64),
        s2_t.grad.detach().cpu().numpy().astype(np.float64),
    ])
    g_omega_ad = omega_t.grad.detach().cpu().numpy().astype(np.float64)

    for nm, arr in [("alpha", g_alpha_ad), ("E", g_E_ad), ("fiber", g_fiber_ad), ("harm", g_harm_ad), ("omega", g_omega_ad)]:
        assert np.all(np.isfinite(arr)), f"NaN/Inf in autodiff gradient for {nm}!"

    base = (
        alpha_t.detach().clone(),
        E_t.detach().clone(),
        bone_t.detach().clone(),
        fiber_t.detach().clone(),
        c1_t.detach().clone(),
        s1_t.detach().clone(),
        c2_t.detach().clone(),
        s2_t.detach().clone(),
        omega_t.detach().clone(),
    )

    def eval_loss_no_grad(a, e, b, f, c1, s1, c2, s2, om) -> float:
        with torch.no_grad():
            xT = run_diff_mpm3d(a, e, b, f, c1, s1, c2, s2, om, sim)
            a64 = a.double()
            dx64 = (xT[:, 0] - x0_x).double()
            delta_com = (a64 * dx64).sum() / (a64.sum() + 1e-8)
            return float((-delta_com / cfg.duration).item())

    rng = np.random.default_rng(123)
    num_dirs = 12

    def dir_check(name: str, g_ad_vec: np.ndarray, perturb_fn, eps: float):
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

    a0, E0, b0, f0, c10, s10, c20, s20, om0 = base
    print("-" * 96)
    p1 = dir_check("alpha", g_alpha_ad, lambda d, s: (a0 + s * torch.tensor(d, dtype=torch.float32, device=device), E0, b0, f0, c10, s10, c20, s20, om0), eps=5e-2)
    p2 = dir_check("E", g_E_ad, lambda d, s: (a0, E0 + s * torch.tensor(d, dtype=torch.float32, device=device), b0, f0, c10, s10, c20, s20, om0), eps=100.0)
    p3 = dir_check("fiber_dir", g_fiber_ad, lambda d, s: (a0, E0, b0, f0 + s * torch.tensor(d.reshape(n, 3), dtype=torch.float32, device=device), c10, s10, c20, s20, om0), eps=5e-2)
    p4 = dir_check("(c1,s1,c2,s2)", g_harm_ad, lambda d, s: (
        a0, E0, b0, f0,
        c10 + s * torch.tensor(d[0:n], dtype=torch.float32, device=device),
        s10 + s * torch.tensor(d[n:2*n], dtype=torch.float32, device=device),
        c20 + s * torch.tensor(d[2*n:3*n], dtype=torch.float32, device=device),
        s20 + s * torch.tensor(d[3*n:4*n], dtype=torch.float32, device=device),
        om0,
    ), eps=8e-2)

    # Scalar omega central finite difference
    eps_om = 5e-2
    lp_om = eval_loss_no_grad(a0, E0, b0, f0, c10, s10, c20, s20, om0 + eps_om)
    lm_om = eval_loss_no_grad(a0, E0, b0, f0, c10, s10, c20, s20, om0 - eps_om)
    g_omega_fd = np.array([(lp_om - lm_om) / (2.0 * eps_om)], dtype=np.float64)
    p5 = compare_grads("omega", g_omega_ad, g_omega_fd, float(np.linalg.norm(g_omega_ad)))
    print("-" * 96)

    if p1 and p2 and p3 and p4 and p5:
        print("ALL 5 3D GRADIENT CHECKS PASSED!")
        sys.exit(0)
    else:
        print("3D GRADIENT CHECK FAILED!")
        sys.exit(1)


if __name__ == "__main__":
    main()
