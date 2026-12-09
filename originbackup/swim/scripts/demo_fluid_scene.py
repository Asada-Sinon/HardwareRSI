"""
Underwater 3D Fluid-Structure Interaction (FSI) scene demo & validation script.

Demonstrates:
  1. Constant -0.5 m/s reverse water current in a 3D periodic-X water tunnel
     (Newton-inspired weakly-compressible viscous MLS-MPM fluid + COM-opposite sponge zone).
  2. Case A (Passive Body): verifies steady -0.50 m/s ambient current & downstream drift.
  3. Case B (Active Traveling-Wave Swimmer): undulating fish-like soft muscle body swimming
     upstream (+x) against the -0.5 m/s current, shedding wake vortices & generating thrust.
  4. End-to-end differentiability check through Warp <-> PyTorch autograd.

Outputs to swim/outputs/fluid_scene_demo/:
  - fluid_scene_active_3views.mp4   (Front X-Y flow+body, Top X-Z vorticity wake+body,
                                     Left Z-Y cross-section, Live telemetry)
  - fluid_validation_summary.png    (Passive vs Active trajectory, velocity, flow stability)
"""

import os
import sys
import time
import json
import math
import argparse
from typing import Dict, Tuple
import numpy as np
import torch
import warp as wp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import imageio.v2 as imageio

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SWIM_DIR = os.path.dirname(SCRIPT_DIR)
if SWIM_DIR not in sys.path:
    sys.path.insert(0, SWIM_DIR)

from models.morph_field_3d import build_seed_embryo_swim_3d, NeuralMorphologyField3D
from sim.diff_mpm3d_fluid import (
    DiffSwimMPMConfig3D,
    DiffSwimMPM3DSim,
    run_diff_swim_mpm3d,
)


def compute_weighted_com_3d(x: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    w = alpha[:, None]
    return (np.sum(w * x, axis=0) / (np.sum(alpha) + 1e-8)).astype(np.float32)


def build_fish_swimmer_traits(
    cfg: DiffSwimMPMConfig3D,
    x_center: float = 1.20,
    y_center: float = 0.40,
    z_center: float = 0.40,
    active: bool = True,
    freq_hz: float = 4.0,
) -> Tuple[np.ndarray, float, Dict[str, object]]:
    """
    Build a streamlined 3D fish-like soft muscle body (length 0.44m, height 0.14m, width 0.10m)
    with a stiff central spine and left/right lateral muscle sheets driven by a head-to-tail
    traveling wave (carangiform/anguilliform undulation) to swim upstream (+x).
    """
    spacing = cfg.dx / 2.0  # 0.02 m
    vol0s = spacing ** 3

    # Bounding grid of particles for the fish body
    nx_b, ny_b, nz_b = 22, 8, 6  # 0.44m x 0.16m x 0.12m
    xs = x_center + (np.arange(nx_b, dtype=np.float32) - 0.5 * (nx_b - 1)) * spacing
    ys = y_center + (np.arange(ny_b, dtype=np.float32) - 0.5 * (ny_b - 1)) * spacing
    zs = z_center + (np.arange(nz_b, dtype=np.float32) - 0.5 * (nz_b - 1)) * spacing
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    x_all = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1).astype(np.float32)

    # Normalized local coords: u in [-1, 1] (-1=tail, +1=head), v in [-1, 1] (y), w in [-1, 1] (z)
    u = (x_all[:, 0] - x_center) / (0.5 * nx_b * spacing)
    v = (x_all[:, 1] - y_center) / (0.5 * ny_b * spacing)
    w = (x_all[:, 2] - z_center) / (0.5 * nz_b * spacing)

    # Streamlined fish + caudal fin silhouette:
    # Body tapers toward tail, then flares vertically into a caudal tail fin for u < -0.60
    half_width_w = np.clip(0.95 * np.sqrt(np.maximum(0.0, 1.0 - ((u - 0.15) / 1.15) ** 2)), 0.18, 1.0)
    body_height_v = np.clip(0.85 * np.sqrt(np.maximum(0.0, 1.0 - ((u - 0.10) / 1.10) ** 2)), 0.25, 1.0)
    tail_flare_v = np.where(u < -0.55, 0.45 + 0.55 * ((-0.55 - u) / 0.45), 0.0)
    half_height_v = np.maximum(body_height_v, tail_flare_v)

    inside = ((v / np.maximum(half_height_v, 0.15)) ** 2 + (w / np.maximum(half_width_w, 0.15)) ** 2) <= 1.05
    x0 = x_all[inside].copy()
    u_s = u[inside]
    v_s = v[inside]
    w_s = w[inside]
    n_p = len(x0)

    alpha = np.ones(n_p, dtype=np.float32)
    # Stiff central spine near w ~ 0, softer lateral muscle on left/right sides
    bone = np.exp(-((w_s / 0.25) ** 2)).astype(np.float32) * 0.55
    E_soft, E_bone = 180.0, 900.0
    E = (E_soft + bone * (E_bone - E_soft)).astype(np.float32)

    # Longitudinal muscle fibers along +x
    fiber_dir = np.zeros((n_p, 3), dtype=np.float32)
    fiber_dir[:, 0] = 1.0

    # Traveling bending wave pushing water downstream (-x) to propel swimmer upstream (+x)
    if active:
        k_wave = 1.35 * math.pi
        amp = 3.5 * np.tanh(w_s / 0.20) * np.clip(0.90 - 0.30 * u_s, 0.35, 1.25)
        phase = -k_wave * u_s
        c1 = (amp * np.cos(phase)).astype(np.float32)
        s1 = (amp * np.sin(phase)).astype(np.float32)
    else:
        c1 = np.zeros(n_p, dtype=np.float32)
        s1 = np.zeros(n_p, dtype=np.float32)

    c2 = np.zeros(n_p, dtype=np.float32)
    s2 = np.zeros(n_p, dtype=np.float32)
    omega = float(2.0 * math.pi * freq_hz)

    traits = {
        "alpha": alpha,
        "bone": bone,
        "E": E,
        "fiber_dir": fiber_dir,
        "c1": c1,
        "s1": s1,
        "c2": c2,
        "s2": s2,
        "omega": omega,
        "freq_hz": freq_hz,
    }
    return x0, float(vol0s), traits


def fig_to_rgb_array(fig) -> np.ndarray:
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    h, w = buf.shape[0] - (buf.shape[0] % 2), buf.shape[1] - (buf.shape[1] % 2)
    return buf[:h, :w, :3].copy()


def compute_vorticity_2d(vel_2d: np.ndarray, dx: float) -> np.ndarray:
    """Compute scalar out-of-plane vorticity (dv/dx - du/dy) on a (nx, ny, 2) periodic-x slice."""
    u = vel_2d[:, :, 0]
    v = vel_2d[:, :, 1]
    dv_dx = (np.roll(v, -1, axis=0) - np.roll(v, 1, axis=0)) / (2.0 * dx)
    du_dy = np.gradient(u, dx, axis=1)
    return (dv_dx - du_dy).astype(np.float32)


def compute_particle_rgba(alpha: np.ndarray, bone: np.ndarray, act: np.ndarray, a_max: float = 1.0) -> np.ndarray:
    cmap = plt.get_cmap("coolwarm")
    act_norm = np.clip(0.5 + 0.5 * (act / max(a_max, 1e-6)), 0.0, 1.0)
    muscle_rgb = cmap(act_norm)[:, :3]
    bone_rgb = np.array([0.96, 0.98, 1.0], dtype=np.float32)[None, :]
    b = np.clip(bone, 0.0, 1.0)[:, None]
    rgb = b * bone_rgb + (1.0 - b) * muscle_rgb
    vis_alpha = np.where(alpha >= 0.25, 0.60 + 0.40 * np.clip(alpha, 0.0, 1.0), 0.0)
    return np.concatenate([rgb, vis_alpha[:, None]], axis=-1).astype(np.float32)


def render_fluid_scene_mp4(
    rollout_active: Dict[str, object],
    rollout_passive: Dict[str, object],
    cfg: DiffSwimMPMConfig3D,
    out_mp4: str,
    fps: int = 30,
):
    """
    Render a 4-panel underwater FSI showcase video:
      - Top-Left:    Front View (X-Y midplane) — flow speed heatmap, velocity arrows, tracers, active swimmer
      - Bottom-Left: Top View (X-Z midplane) — wake vorticity (omega_y) heatmap, velocity arrows, tracers, undulation
      - Top-Right:   Left View (Z-Y cross-section) — swimmer cross-section in water tunnel
      - Bottom-Right: Live Telemetry — Active vs Passive COM displacement & ambient flow (-0.5 m/s)
    """
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)

    bg_color = "#060d18"
    panel_color = "#0a1628"
    grid_color = "#162a45"
    text_color = "#f1f5f9"
    subtext_color = "#94a3b8"
    com_color = "#fbbf24"

    alpha_np = rollout_active["alpha"]
    bone_np = rollout_active["bone"]
    frames_xs = rollout_active["frames_xs"]
    frames_act = rollout_active["frames_act"]
    frames_t = rollout_active["frames_t"]
    frames_vxy = rollout_active["frames_vel_xy"]
    frames_vxz = rollout_active["frames_vel_xz"]
    frames_tr_xy = rollout_active["frames_tracer_xy"]
    frames_tr_xz = rollout_active["frames_tracer_xz"]
    frames_amb_vx = rollout_active["frames_ambient_vx"]
    n_frames = len(frames_xs)

    coms_act = np.array([compute_weighted_com_3d(fx, alpha_np) for fx in frames_xs], dtype=np.float32)
    coms_pas = np.array(
        [compute_weighted_com_3d(fx, rollout_passive["alpha"]) for fx in rollout_passive["frames_xs"]],
        dtype=np.float32,
    )
    dx_act_series = coms_act[:, 0] - coms_act[0, 0]
    dx_pas_series = coms_pas[:, 0] - coms_pas[0, 0]
    t_arr = np.asarray(frames_t, dtype=np.float32)

    # Grid coordinates for quiver & imshow
    gx_vals = (np.arange(cfg.nx) + 0.5) * cfg.dx
    gy_vals = (np.arange(cfg.ny) + 0.5) * cfg.dx
    gz_vals = (np.arange(cfg.nz) + 0.5) * cfg.dx
    qx_step, qy_step = 4, 2
    QX_xy, QY_xy = np.meshgrid(gx_vals[::qx_step], gy_vals[2:-2:qy_step], indexing="ij")
    QX_xz, QZ_xz = np.meshgrid(gx_vals[::qx_step], gz_vals[2:-2:qy_step], indexing="ij")

    fig = plt.figure(figsize=(15.4, 8.2), dpi=110)
    fig.patch.set_facecolor(bg_color)
    gs = GridSpec(2, 2, width_ratios=[3.1, 1.35], height_ratios=[1.0, 1.0], left=0.05, right=0.97, top=0.89, bottom=0.07, wspace=0.16, hspace=0.26)

    ax_xy = fig.add_subplot(gs[0, 0])
    ax_xz = fig.add_subplot(gs[1, 0])
    ax_zy = fig.add_subplot(gs[0, 1])
    ax_tel = fig.add_subplot(gs[1, 1])

    for ax in (ax_xy, ax_xz, ax_zy, ax_tel):
        ax.set_facecolor(panel_color)
        ax.tick_params(colors=subtext_color, labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#254166")

    # Panel titles & static setup
    ax_xy.set_title("Front View (X-Y Midplane)  —  Water Speed |u| & Active Swimmer (Upstream -> +X)", color=text_color, fontsize=10.5, fontweight="bold", pad=6)
    ax_xy.set_xlabel("X (m)  [Periodic Tunnel]", color=subtext_color, fontsize=8.5)
    ax_xy.set_ylabel("Y (m)", color=subtext_color, fontsize=8.5)
    ax_xy.set_xlim(0.0, cfg.domain_x)
    ax_xy.set_ylim(0.0, cfg.domain_y)
    ax_xy.set_aspect("equal", adjustable="box")

    ax_xz.set_title("Top View (X-Z Midplane)  —  Wake Vorticity ω_y & Tail Undulation", color=text_color, fontsize=10.5, fontweight="bold", pad=6)
    ax_xz.set_xlabel("X (m)  [Flow <- -0.50 m/s]", color=subtext_color, fontsize=8.5)
    ax_xz.set_ylabel("Z (m)", color=subtext_color, fontsize=8.5)
    ax_xz.set_xlim(0.0, cfg.domain_x)
    ax_xz.set_ylim(0.0, cfg.domain_z)
    ax_xz.set_aspect("equal", adjustable="box")

    ax_zy.set_title("Left View (Z-Y Cross-Section)", color=text_color, fontsize=10.5, fontweight="bold", pad=6)
    ax_zy.set_xlabel("Z (m)", color=subtext_color, fontsize=8.5)
    ax_zy.set_ylabel("Y (m)", color=subtext_color, fontsize=8.5)
    ax_zy.set_xlim(0.0, cfg.domain_z)
    ax_zy.set_ylim(0.0, cfg.domain_y)
    ax_zy.set_aspect("equal", adjustable="box")
    ax_zy.grid(True, color=grid_color, linestyle="--", linewidth=0.6, alpha=0.7)

    # Tunnel walls overlay
    wall_y0, wall_y1 = 1.75 * cfg.dx, cfg.domain_y - 1.75 * cfg.dx
    for ax in (ax_xy, ax_zy):
        ax.axhline(wall_y0, color="#38bdf8", linewidth=1.2, alpha=0.6, linestyle="--")
        ax.axhline(wall_y1, color="#38bdf8", linewidth=1.2, alpha=0.6, linestyle="--")
    ax_xz.axhline(wall_y0, color="#38bdf8", linewidth=1.2, alpha=0.6, linestyle="--")
    ax_xz.axhline(wall_y1, color="#38bdf8", linewidth=1.2, alpha=0.6, linestyle="--")

    # Initial fluid heatmaps
    spd0 = np.linalg.norm(frames_vxy[0], axis=-1).T  # (ny, nx)
    im_xy = ax_xy.imshow(
        spd0, origin="lower", extent=[0, cfg.domain_x, 0, cfg.domain_y],
        cmap="ocean", vmin=0.0, vmax=1.0, alpha=0.72, aspect="equal", interpolation="bilinear",
    )
    vort0 = compute_vorticity_2d(frames_vxz[0], cfg.dx).T  # (nz, nx)
    im_xz = ax_xz.imshow(
        vort0, origin="lower", extent=[0, cfg.domain_x, 0, cfg.domain_z],
        cmap="PuOr_r", vmin=-6.0, vmax=6.0, alpha=0.78, aspect="equal", interpolation="bilinear",
    )

    # Fluid velocity quiver arrows
    quiv_xy = ax_xy.quiver(
        QX_xy, QY_xy,
        frames_vxy[0][::qx_step, 2:-2:qy_step, 0],
        frames_vxy[0][::qx_step, 2:-2:qy_step, 1],
        color="#bae6fd", alpha=0.45, scale=14.0, width=0.0022, headwidth=3.2,
    )
    quiv_xz = ax_xz.quiver(
        QX_xz, QZ_xz,
        frames_vxz[0][::qx_step, 2:-2:qy_step, 0],
        frames_vxz[0][::qx_step, 2:-2:qy_step, 1],
        color="#e2e8f0", alpha=0.38, scale=14.0, width=0.0022, headwidth=3.2,
    )

    # Fluid tracer particles
    tr_xy_sc = ax_xy.scatter(frames_tr_xy[0][:, 0], frames_tr_xy[0][:, 1], s=4.0, c="#7dd3fc", alpha=0.35, edgecolors="none")
    tr_xz_sc = ax_xz.scatter(frames_tr_xz[0][:, 0], frames_tr_xz[0][:, 2], s=4.0, c="#7dd3fc", alpha=0.32, edgecolors="none")

    # Swimmer solid particles (wrapped x for display in periodic tunnel)
    rgba0 = compute_particle_rgba(alpha_np, bone_np, frames_act[0], cfg.A_max)
    x0_wrap = np.mod(frames_xs[0][:, 0], cfg.domain_x)
    sc_xy = ax_xy.scatter(x0_wrap, frames_xs[0][:, 1], s=14.0, c=rgba0, edgecolors="none", zorder=5)
    sc_xz = ax_xz.scatter(x0_wrap, frames_xs[0][:, 2], s=14.0, c=rgba0, edgecolors="none", zorder=5)
    sc_zy = ax_zy.scatter(frames_xs[0][:, 2], frames_xs[0][:, 1], s=16.0, c=rgba0, edgecolors="none", zorder=5)

    com_xy_dot, = ax_xy.plot([coms_act[0, 0] % cfg.domain_x], [coms_act[0, 1]], "o", color=com_color, markersize=5.5, zorder=6)
    com_xz_dot, = ax_xz.plot([coms_act[0, 0] % cfg.domain_x], [coms_act[0, 2]], "o", color=com_color, markersize=5.5, zorder=6)

    # Telemetry panel (Bottom-Right)
    ax_tel.set_title("COM Displacement Δx(t): Active vs Passive", color=text_color, fontsize=10.0, fontweight="bold", pad=6)
    ax_tel.set_xlabel("Time (s)", color=subtext_color, fontsize=8.5)
    ax_tel.set_ylabel("Δx (m)  [+X = Upstream]", color=subtext_color, fontsize=8.5)
    ax_tel.grid(True, color=grid_color, linestyle="--", linewidth=0.6, alpha=0.8)
    ax_tel.axhline(0.0, color="#475569", linestyle=":", linewidth=1.0)
    y_lo = min(float(dx_pas_series.min()), float(dx_act_series.min()), -0.2) - 0.08
    y_hi = max(float(dx_pas_series.max()), float(dx_act_series.max()), 0.2) + 0.08
    ax_tel.set_xlim(0.0, float(t_arr[-1]))
    ax_tel.set_ylim(y_lo, y_hi)

    line_pas, = ax_tel.plot([], [], color="#94a3b8", linestyle="--", linewidth=1.8, label="Passive Drift")
    line_act, = ax_tel.plot([], [], color="#38bdf8", linewidth=2.3, label="Active Swimmer")
    ax_tel.legend(facecolor=bg_color, edgecolor="#254166", labelcolor=text_color, fontsize=8.2, loc="lower left")

    title_txt = fig.suptitle("", color=text_color, fontsize=13.0, fontweight="bold", y=0.965)
    sub_txt = fig.text(0.5, 0.922, "", ha="center", color=subtext_color, fontsize=9.8)

    with imageio.get_writer(out_mp4, fps=fps, codec="libx264", quality=8, macro_block_size=None) as writer:
        for i in range(n_frames):
            t_cur = float(frames_t[i])
            xs_i = frames_xs[i]
            x_wrap = np.mod(xs_i[:, 0], cfg.domain_x)
            rgba = compute_particle_rgba(alpha_np, bone_np, frames_act[i], cfg.A_max)

            # Update heatmaps & quivers
            spd = np.linalg.norm(frames_vxy[i], axis=-1).T
            im_xy.set_data(spd)
            vort = compute_vorticity_2d(frames_vxz[i], cfg.dx).T
            im_xz.set_data(vort)

            quiv_xy.set_UVC(
                frames_vxy[i][::qx_step, 2:-2:qy_step, 0],
                frames_vxy[i][::qx_step, 2:-2:qy_step, 1],
            )
            quiv_xz.set_UVC(
                frames_vxz[i][::qx_step, 2:-2:qy_step, 0],
                frames_vxz[i][::qx_step, 2:-2:qy_step, 1],
            )

            # Update tracers & swimmer
            tr_xy_sc.set_offsets(frames_tr_xy[i][:, :2])
            tr_xz_sc.set_offsets(frames_tr_xz[i][:, [0, 2]])

            sc_xy.set_offsets(np.column_stack([x_wrap, xs_i[:, 1]]))
            sc_xy.set_facecolors(rgba)
            sc_xz.set_offsets(np.column_stack([x_wrap, xs_i[:, 2]]))
            sc_xz.set_facecolors(rgba)
            sc_zy.set_offsets(np.column_stack([xs_i[:, 2], xs_i[:, 1]]))
            sc_zy.set_facecolors(rgba)

            com_xy_dot.set_data([coms_act[i, 0] % cfg.domain_x], [coms_act[i, 1]])
            com_xz_dot.set_data([coms_act[i, 0] % cfg.domain_x], [coms_act[i, 2]])

            # Update telemetry
            line_pas.set_data(t_arr[:i + 1], dx_pas_series[:i + 1])
            line_act.set_data(t_arr[:i + 1], dx_act_series[:i + 1])

            vx_avg_act = dx_act_series[i] / max(t_cur, 1e-4) if i > 0 else 0.0
            vx_rel = vx_avg_act - cfg.flow_vel_x
            title_txt.set_text(
                f"3D Underwater Coupled MLS-MPM Water Tunnel  |  Constant Reverse Flow = {cfg.flow_vel_x:+.2f} m/s"
            )
            sub_txt.set_text(
                f"t = {t_cur:.2f} s   |   Ambient Flow u_x = {frames_amb_vx[i]:+.3f} m/s   |   "
                f"Active Δx = {dx_act_series[i]:+.3f} m (v_lab = {vx_avg_act:+.3f} m/s, v_rel_water = {vx_rel:+.3f} m/s)   |   "
                f"Passive Δx = {dx_pas_series[i]:+.3f} m"
            )
            rgb = fig_to_rgb_array(fig)
            writer.append_data(rgb)
            if i == (n_frames * 2) // 3:
                imageio.imwrite(os.path.join(os.path.dirname(out_mp4), "fluid_scene_snapshot.png"), rgb)

    plt.close(fig)


def plot_validation_summary(
    rollout_active: Dict[str, object],
    rollout_passive: Dict[str, object],
    cfg: DiffSwimMPMConfig3D,
    out_png: str,
):
    bg_color = "#060d18"
    panel_color = "#0a1628"
    grid_color = "#162a45"
    text_color = "#f1f5f9"
    subtext_color = "#94a3b8"

    t_arr = np.asarray(rollout_active["frames_t"], dtype=np.float32)
    coms_act = np.array([compute_weighted_com_3d(fx, rollout_active["alpha"]) for fx in rollout_active["frames_xs"]])
    coms_pas = np.array([compute_weighted_com_3d(fx, rollout_passive["alpha"]) for fx in rollout_passive["frames_xs"]])
    dx_act = coms_act[:, 0] - coms_act[0, 0]
    dx_pas = coms_pas[:, 0] - coms_pas[0, 0]
    vx_act = np.gradient(dx_act, t_arr)
    vx_pas = np.gradient(dx_pas, t_arr)
    amb_act = np.asarray(rollout_active["frames_ambient_vx"], dtype=np.float32)
    amb_pas = np.asarray(rollout_passive["frames_ambient_vx"], dtype=np.float32)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=130)
    fig.patch.set_facecolor(bg_color)
    fig.subplots_adjust(left=0.055, right=0.98, top=0.84, bottom=0.14, wspace=0.22)
    fig.suptitle(
        "Underwater 3D Coupled MLS-MPM Fluid Scene Validation  (Target Reverse Flow = -0.50 m/s)",
        color=text_color, fontsize=13.0, fontweight="bold", y=0.96,
    )

    for ax in axes:
        ax.set_facecolor(panel_color)
        ax.grid(True, color=grid_color, linestyle="--", linewidth=0.7, alpha=0.8)
        ax.tick_params(colors=subtext_color, labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#254166")

    axes[0].plot(t_arr, amb_pas, color="#94a3b8", linewidth=1.8, linestyle="--", label="Passive Scene Flow")
    axes[0].plot(t_arr, amb_act, color="#38bdf8", linewidth=2.2, label="Active Scene Flow")
    axes[0].axhline(cfg.flow_vel_x, color="#fbbf24", linestyle=":", linewidth=1.4, label="Target (-0.50 m/s)")
    axes[0].set_title("Ambient Water Velocity u_x(t)", color=text_color, fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Time (s)", color=subtext_color)
    axes[0].set_ylabel("u_x (m/s)", color=subtext_color)
    axes[0].set_ylim(-0.65, -0.35)
    axes[0].legend(facecolor=bg_color, edgecolor="#254166", labelcolor=text_color, fontsize=8.5)

    axes[1].plot(t_arr, dx_pas, color="#94a3b8", linewidth=1.8, linestyle="--", label=f"Passive Drift ({dx_pas[-1]:+.3f} m)")
    axes[1].plot(t_arr, dx_act, color="#38bdf8", linewidth=2.3, label=f"Active Swimmer ({dx_act[-1]:+.3f} m)")
    axes[1].axhline(0.0, color="#475569", linestyle=":", linewidth=1.0)
    axes[1].set_title("COM Displacement Δx(t) [+X = Upstream]", color=text_color, fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Time (s)", color=subtext_color)
    axes[1].set_ylabel("Δx (m)", color=subtext_color)
    axes[1].legend(facecolor=bg_color, edgecolor="#254166", labelcolor=text_color, fontsize=8.5)

    axes[2].plot(t_arr, vx_pas, color="#94a3b8", linewidth=1.8, linestyle="--", label="Passive v_x (lab)")
    axes[2].plot(t_arr, vx_act, color="#38bdf8", linewidth=2.3, label="Active v_x (lab)")
    axes[2].plot(t_arr, vx_act - cfg.flow_vel_x, color="#34d399", linewidth=1.8, label="Active v_rel (vs water)")
    axes[2].axhline(0.0, color="#475569", linestyle=":", linewidth=1.0)
    axes[2].axhline(cfg.flow_vel_x, color="#fbbf24", linestyle=":", linewidth=1.1, label="Water Flow (-0.50 m/s)")
    axes[2].set_title("Instantaneous Swimmer Velocity", color=text_color, fontsize=10.5, fontweight="bold")
    axes[2].set_xlabel("Time (s)", color=subtext_color)
    axes[2].set_ylabel("v_x (m/s)", color=subtext_color)
    axes[2].legend(facecolor=bg_color, edgecolor="#254166", labelcolor=text_color, fontsize=8.0)

    fig.savefig(out_png, facecolor=bg_color, dpi=130)
    plt.close(fig)


def run_differentiability_check(device: str) -> Dict[str, object]:
    """Verify exact finite gradients flow through coupled fluid + solid MPM into NeuralMorphologyField3D."""
    cfg_g = DiffSwimMPMConfig3D(n_steps=80, dt=2.5e-4, device=device)
    x0_cube, uvw_np, vol0s = build_seed_embryo_swim_3d(
        nx=cfg_g.nx, ny=cfg_g.ny, nz=cfg_g.nz,
        domain_x=cfg_g.domain_x, domain_y=cfg_g.domain_y, domain_z=cfg_g.domain_z,
        cube_edge_particles=12,
    )
    sim_g = DiffSwimMPM3DSim(cfg_g, x0_cube, vol0s, allocate_tape_states=True)
    model = NeuralMorphologyField3D().to(device)
    uvw_t = torch.tensor(uvw_np, dtype=torch.float32, device=device)
    x0_x_t = torch.tensor(x0_cube[:, 0], dtype=torch.float32, device=device)

    t0 = time.perf_counter()
    alpha, bone, E, fiber_dir, c1, s1, c2, s2, omega, _ = model(uvw_t)
    xs_T = run_diff_swim_mpm3d(alpha, E, bone, fiber_dir, c1, s1, c2, s2, omega, sim_g)
    delta_x = (alpha * (xs_T[:, 0] - x0_x_t)).sum() / (alpha.sum() + 1e-8)
    loss = -delta_x
    loss.backward()
    elapsed = time.perf_counter() - t0

    grad_norms = {}
    all_finite = True
    for name, p in model.named_parameters():
        ok = (p.grad is not None) and bool(torch.isfinite(p.grad).all().item())
        all_finite = all_finite and ok
        grad_norms[name] = float(p.grad.norm().item()) if ok else float("nan")
    total_gn = float(math.sqrt(sum(v * v for v in grad_norms.values() if math.isfinite(v))))
    return {
        "n_steps": cfg_g.n_steps,
        "n_fluid": sim_g.n_fluid,
        "n_solid": sim_g.n_solid,
        "all_grads_finite": all_finite,
        "total_grad_norm": round(total_gn, 6),
        "elapsed_s": round(elapsed, 3),
    }


def main():
    parser = argparse.ArgumentParser(description="Validate & render 3D underwater coupled MLS-MPM fluid scene.")
    parser.add_argument("--duration", type=float, default=2.0, help="Rollout duration in seconds")
    parser.add_argument("--dt", type=float, default=2.5e-4)
    parser.add_argument("--flow-vx", type=float, default=-0.5, help="Constant reverse water flow (m/s)")
    parser.add_argument("--freq-hz", type=float, default=4.0, help="Demo fish undulation frequency (Hz)")
    parser.add_argument("--act-stress-scale", type=float, default=140.0)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--out-name", type=str, default="fluid_scene_demo")
    args = parser.parse_args()

    wp.init()
    n_steps = int(round(args.duration / args.dt))
    out_dir = os.path.join(SWIM_DIR, "outputs", args.out_name)
    os.makedirs(out_dir, exist_ok=True)

    cfg = DiffSwimMPMConfig3D(
        dt=args.dt,
        n_steps=n_steps,
        flow_vel_x=args.flow_vx,
        act_stress_scale=args.act_stress_scale,
        device=args.device,
    )

    x0_fish, vol0s, traits_active = build_fish_swimmer_traits(cfg, active=True, freq_hz=args.freq_hz)
    _, _, traits_passive = build_fish_swimmer_traits(cfg, active=False, freq_hz=args.freq_hz)

    sim = DiffSwimMPM3DSim(cfg, x0_fish, vol0s, allocate_tape_states=False)
    print("=" * 90)
    print(f"Device        : {args.device} ({wp.get_device(args.device).name})")
    print(f"Water Tunnel  : {cfg.domain_x} x {cfg.domain_y} x {cfg.domain_z} m | Grid {cfg.nx}x{cfg.ny}x{cfg.nz} (dx={cfg.dx:.3f} m)")
    print(f"Particles     : {sim.n_fluid:,} fluid + {sim.n_solid:,} solid muscle")
    print(f"Fluid Model   : Tait EOS (kappa={cfg.fluid_bulk_modulus}, gamma={cfg.fluid_gamma}) + Newtonian visc={cfg.fluid_viscosity}")
    print(f"Reverse Flow  : {cfg.flow_vel_x:+.2f} m/s (COM-opposite C^1 sponge zone) | Duration = {cfg.duration:.2f} s ({n_steps} steps)")
    print("=" * 90, flush=True)

    n_frames = max(60, int(round(30.0 * cfg.duration)))

    # 1) Passive drift rollout
    t0 = time.perf_counter()
    rec_passive = sim.rollout_record(
        traits_passive["alpha"], traits_passive["E"], traits_passive["bone"], traits_passive["fiber_dir"],
        traits_passive["c1"], traits_passive["s1"], traits_passive["c2"], traits_passive["s2"],
        traits_passive["omega"], n_frames=n_frames,
    )
    rec_passive.update(traits_passive)
    t_pas = time.perf_counter() - t0
    dx_pas = float(compute_weighted_com_3d(rec_passive["xs_final"], traits_passive["alpha"])[0] - compute_weighted_com_3d(x0_fish, traits_passive["alpha"])[0])
    print(f"[Passive Drift ] elapsed={t_pas:.2f}s ({n_steps / t_pas:.0f} steps/s) | Δx={dx_pas:+.4f} m | v_avg={dx_pas / cfg.duration:+.4f} m/s | amb_u={np.mean(rec_passive['frames_ambient_vx']):+.4f} m/s", flush=True)

    # 2) Active undulating swimmer rollout
    t0 = time.perf_counter()
    rec_active = sim.rollout_record(
        traits_active["alpha"], traits_active["E"], traits_active["bone"], traits_active["fiber_dir"],
        traits_active["c1"], traits_active["s1"], traits_active["c2"], traits_active["s2"],
        traits_active["omega"], n_frames=n_frames,
    )
    rec_active.update(traits_active)
    t_act = time.perf_counter() - t0
    dx_act = float(compute_weighted_com_3d(rec_active["xs_final"], traits_active["alpha"])[0] - compute_weighted_com_3d(x0_fish, traits_active["alpha"])[0])
    print(f"[Active Swimmer] elapsed={t_act:.2f}s ({n_steps / t_act:.0f} steps/s) | Δx={dx_act:+.4f} m | v_lab={dx_act / cfg.duration:+.4f} m/s | v_rel={dx_act / cfg.duration - cfg.flow_vel_x:+.4f} m/s | amb_u={np.mean(rec_active['frames_ambient_vx']):+.4f} m/s", flush=True)

    # 3) Differentiability check
    diff_check = run_differentiability_check(args.device)
    print(f"[Autograd Check] finite={diff_check['all_grads_finite']} | ||grad||={diff_check['total_grad_norm']} | {diff_check['n_steps']} steps in {diff_check['elapsed_s']}s", flush=True)

    # 4) Render video & summary PNG
    t_vis = time.perf_counter()
    out_mp4 = os.path.join(out_dir, "fluid_scene_active_3views.mp4")
    render_fluid_scene_mp4(rec_active, rec_passive, cfg, out_mp4, fps=30)
    out_png = os.path.join(out_dir, "fluid_validation_summary.png")
    plot_validation_summary(rec_active, rec_passive, cfg, out_png)
    print(f"Rendered MP4 ({os.path.getsize(out_mp4) / 1024:.1f} KB) & PNG ({os.path.getsize(out_png) / 1024:.1f} KB) in {time.perf_counter() - t_vis:.1f}s")

    summary = {
        "grid": [cfg.nx, cfg.ny, cfg.nz],
        "dx": cfg.dx,
        "n_fluid_particles": sim.n_fluid,
        "n_solid_particles": sim.n_solid,
        "target_flow_vx": cfg.flow_vel_x,
        "duration_s": cfg.duration,
        "passive": {
            "delta_x_m": round(dx_pas, 4),
            "v_lab_avg_mps": round(dx_pas / cfg.duration, 4),
            "ambient_flow_mean_mps": round(float(np.mean(rec_passive["frames_ambient_vx"])), 4),
            "ambient_flow_std_mps": round(float(np.std(rec_passive["frames_ambient_vx"])), 4),
            "sim_steps_per_sec": round(n_steps / t_pas, 1),
        },
        "active_swimmer": {
            "delta_x_m": round(dx_act, 4),
            "v_lab_avg_mps": round(dx_act / cfg.duration, 4),
            "v_rel_water_avg_mps": round(dx_act / cfg.duration - cfg.flow_vel_x, 4),
            "thrust_gain_vs_passive_m": round(dx_act - dx_pas, 4),
            "ambient_flow_mean_mps": round(float(np.mean(rec_active["frames_ambient_vx"])), 4),
            "sim_steps_per_sec": round(n_steps / t_act, 1),
        },
        "autograd_check": diff_check,
        "outputs": [out_mp4, out_png],
    }
    print("SUMMARY_JSON:", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
