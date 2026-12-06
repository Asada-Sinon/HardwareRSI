"""
Step 2: End-to-end differentiable 2D hardware morphology evolution for flat-ground locomotion.

Optimizes a PyTorch NeuralMorphologyField (alpha, bone/E, harmonic actuation c_p/s_p)
through NVIDIA Warp's wp.Tape() MLS-MPM engine to maximize average horizontal velocity:
    v_x_avg = (com_x(T) - com_x(0)) / T

Outputs (strictly .mp4 and .png only, no .html or .gif) to outputs/exp01_flat_speed/:
  1. evolution_comparison.mp4  (Epoch 0 vs Mid vs Final stacked simulation playback)
  2. morphology_timelapse.mp4  (Static morphology & phase-map sculpting timelapse)
  3. training_curves.png       (4-panel: v_x_avg, total loss, mean(alpha), grad norm)
"""

import os
import sys
import math
import time
import json
import argparse
from typing import Dict, List
import numpy as np
import torch
import warp as wp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import imageio.v2 as imageio

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RUN_DIR = os.path.dirname(SCRIPT_DIR)
if RUN_DIR not in sys.path:
    sys.path.insert(0, RUN_DIR)

from models.morph_field import build_seed_embryo, NeuralMorphologyField
from sim.diff_mpm2d import DiffMPMConfig2D, DiffMLSMPM2DSim, run_diff_mpm2d


def compute_weighted_com_x(x: np.ndarray, alpha: np.ndarray) -> float:
    return float(np.sum(alpha * x[:, 0]) / (np.sum(alpha) + 1e-8))


def compute_particle_rgba(
    alpha: np.ndarray,
    bone: np.ndarray,
    act: np.ndarray,
    a_max: float = 1.0,
    alpha_thresh: float = 0.25,
) -> np.ndarray:
    """
    Blend Bone (bright white) <-> Muscle (blue relax <-> red contract) with alpha visibility.
    Particles with alpha < alpha_thresh are hidden (opacity = 0).
    """
    cmap = plt.get_cmap("coolwarm")
    act_norm = np.clip(0.5 + 0.5 * (act / max(a_max, 1e-6)), 0.0, 1.0)
    muscle_rgb = cmap(act_norm)[:, :3]  # (N, 3)
    bone_rgb = np.array([0.96, 0.98, 1.0], dtype=np.float32)[None, :]  # bright white

    b = np.clip(bone, 0.0, 1.0)[:, None]
    rgb = b * bone_rgb + (1.0 - b) * muscle_rgb

    vis_alpha = np.where(alpha >= alpha_thresh, 0.35 + 0.65 * np.clip(alpha, 0.0, 1.0), 0.0)
    rgba = np.concatenate([rgb, vis_alpha[:, None]], axis=-1).astype(np.float32)
    return rgba


def fig_to_rgb_array(fig) -> np.ndarray:
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    h, w = buf.shape[0] - (buf.shape[0] % 2), buf.shape[1] - (buf.shape[1] % 2)
    return buf[:h, :w, :3].copy()


def render_evolution_comparison_mp4(
    rollouts: List[Dict[str, object]],
    ground_y: float,
    domain_x: float,
    a_max: float,
    out_mp4: str,
    fps: int = 30,
):
    """
    Render 3 stacked panels (Epoch 0, Mid, Final) playing synchronously in one MP4.
    """
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)

    bg_color = "#0b1120"
    panel_color = "#0f172a"
    grid_color = "#1e293b"
    ref_color = "#334155"
    ground_color = "#38bdf8"
    text_color = "#f1f5f9"
    subtext_color = "#94a3b8"
    com_color = "#fbbf24"

    fig_w = 13.6 if domain_x >= 1.5 else 11.0
    fig_h = 7.4 if domain_x >= 1.5 else 8.4
    fig, axes = plt.subplots(3, 1, figsize=(fig_w, fig_h), dpi=110, sharex=True)
    fig.patch.set_facecolor(bg_color)
    fig.subplots_adjust(left=0.055, right=0.925, top=0.90, bottom=0.08, hspace=0.28)

    fig.suptitle(
        f"2D Differentiable Hardware Morphology Evolution — Flat-Ground Locomotion ({domain_x:.1f}m Runway)",
        color=text_color,
        fontsize=13.5,
        fontweight="bold",
        y=0.965,
    )

    n_frames = min(len(r["frames_x"]) for r in rollouts)
    scatters = []
    traj_lines = []
    com_dots = []
    hud_texts = []
    com_histories = []

    x_tick_step = 0.2 if domain_x >= 1.5 else 0.1
    for ax, r in zip(axes, rollouts):
        ax.set_facecolor(panel_color)
        ax.set_xlim(0.0, domain_x)
        ax.set_ylim(0.0, 0.36)
        ax.set_aspect("equal", adjustable="box")

        for xr in np.arange(x_tick_step, domain_x, x_tick_step):
            ax.axvline(xr, color=ref_color, linestyle=":", linewidth=0.8, zorder=1)
        for yr in np.arange(0.1, 0.36, 0.1):
            ax.axhline(yr, color=grid_color, linestyle=":", linewidth=0.7, zorder=1)

        # Ground
        ax.axhspan(0.0, ground_y, color="#172554", alpha=0.50, zorder=1)
        ax.axhline(ground_y, color=ground_color, linewidth=1.8, zorder=2)

        alpha_np = r["alpha"]
        bone_np = r["bone"]
        x0_com = compute_weighted_com_x(r["frames_x"][0], alpha_np)
        ax.axvline(x0_com, color="#475569", linestyle="--", linewidth=1.0, zorder=2)

        # Precompute CoM trajectory for this rollout
        coms = np.array(
            [
                [
                    compute_weighted_com_x(fx, alpha_np),
                    float(np.sum(alpha_np * fx[:, 1]) / (np.sum(alpha_np) + 1e-8)),
                ]
                for fx in r["frames_x"][:n_frames]
            ],
            dtype=np.float32,
        )
        com_histories.append(coms)

        x_init = r["frames_x"][0]
        act_init = r["frames_act"][0]
        rgba0 = compute_particle_rgba(alpha_np, bone_np, act_init, a_max=a_max)
        sizes = np.where(alpha_np >= 0.25, 10.0 + 14.0 * alpha_np, 0.0)

        sc = ax.scatter(x_init[:, 0], x_init[:, 1], c=rgba0, s=sizes, edgecolors="none", zorder=3)
        (tl,) = ax.plot([], [], linestyle="--", color=com_color, linewidth=1.5, alpha=0.9, zorder=4)
        (cd,) = ax.plot([], [], marker="o", color=com_color, markersize=5.0, markeredgecolor="#0b1120", markeredgewidth=0.7, zorder=5)

        hud = ax.text(
            0.012,
            0.91,
            "",
            transform=ax.transAxes,
            color=text_color,
            fontsize=9.5,
            fontweight="bold",
            va="top",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#0b1120", edgecolor="#334155", alpha=0.85),
            zorder=6,
        )

        ax.set_yticks([0.0, 0.08, 0.2, 0.3])
        ax.tick_params(colors=subtext_color, labelsize=8.5)
        for spine in ax.spines.values():
            spine.set_color("#334155")
        ax.set_ylabel("y (m)", color=subtext_color, fontsize=9)

        scatters.append(sc)
        traj_lines.append(tl)
        com_dots.append(cd)
        hud_texts.append(hud)

    axes[-1].set_xticks(np.round(np.arange(0.0, domain_x + 1e-6, x_tick_step), 1))
    axes[-1].set_xlabel("x (m)   [Ground y = 0.08 | Bone: Bright White | Muscle: Blue Relax ↔ Red Contract]", color=subtext_color, fontsize=9.5)

    # Shared colorbar on the right
    cax = fig.add_axes([0.935, 0.14, 0.015, 0.72])
    sm = plt.cm.ScalarMappable(cmap=plt.get_cmap("coolwarm"), norm=Normalize(vmin=-a_max, vmax=a_max))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("Muscle Activation", color=subtext_color, fontsize=9)
    cbar.ax.tick_params(colors=subtext_color, labelsize=8)

    writer = imageio.get_writer(out_mp4, fps=fps, codec="libx264", quality=8, macro_block_size=1)
    try:
        # Hold final frame briefly (0.5s) at end
        frame_indices = list(range(n_frames)) + [n_frames - 1] * max(1, fps // 2)
        for f_idx in frame_indices:
            for r, sc, tl, cd, hud, coms in zip(rollouts, scatters, traj_lines, com_dots, hud_texts, com_histories):
                fx = r["frames_x"][f_idx]
                fact = r["frames_act"][f_idx]
                t_now = r["frames_t"][f_idx]
                alpha_np = r["alpha"]
                bone_np = r["bone"]

                sc.set_offsets(fx)
                sc.set_facecolors(compute_particle_rgba(alpha_np, bone_np, fact, a_max=a_max))

                tl.set_data(coms[: f_idx + 1, 0], coms[: f_idx + 1, 1])
                cd.set_data([coms[f_idx, 0]], [coms[f_idx, 1]])

                dx_now = float(coms[f_idx, 0] - coms[0, 0])
                vx_now = dx_now / max(t_now, 1e-6) if t_now > 1e-5 else 0.0
                hud.set_text(
                    f"{r['label']}  |  t = {t_now:.2f}s  |  Δx = {dx_now:+.4f} m  |  v_avg = {vx_now:+.4f} m/s  |  mean(α) = {alpha_np.mean():.2f}"
                )

            writer.append_data(fig_to_rgb_array(fig))
    finally:
        writer.close()
        plt.close(fig)


def render_morphology_timelapse_mp4(
    snapshots: List[Dict[str, object]],
    x0: np.ndarray,
    ground_y: float,
    out_mp4: str,
    fps: int = 8,
):
    """
    Render timelapse showing static morphology sculpting (left) and muscle phase map (right).
    """
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)

    bg_color = "#0b1120"
    panel_color = "#0f172a"
    text_color = "#f1f5f9"
    subtext_color = "#94a3b8"
    ground_color = "#38bdf8"

    x_lo, x_hi = float(x0[:, 0].min()) - 0.03, float(x0[:, 0].max()) + 0.03
    y_lo, y_hi = ground_y - 0.02, float(x0[:, 1].max()) + 0.03

    fig, (ax_morph, ax_phase) = plt.subplots(1, 2, figsize=(11.2, 4.6), dpi=115)
    fig.patch.set_facecolor(bg_color)
    fig.subplots_adjust(left=0.06, right=0.96, top=0.80, bottom=0.14, wspace=0.18)

    title_text = fig.suptitle("", color=text_color, fontsize=12.5, fontweight="bold", y=0.95)
    subtitle_text = fig.text(0.5, 0.875, "", color=subtext_color, fontsize=9.8, ha="center")

    for ax, ttl in [
        (ax_morph, "Morphology & Tissue Differentiation (White=Bone, Coral=Muscle)"),
        (ax_phase, "Harmonic Actuation Phase Map (Hue=Phase, Size=Amplitude)"),
    ]:
        ax.set_facecolor(panel_color)
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_lo, y_hi)
        ax.set_aspect("equal", adjustable="box")
        ax.axhspan(y_lo, ground_y, color="#172554", alpha=0.5, zorder=1)
        ax.axhline(ground_y, color=ground_color, linewidth=1.8, zorder=2)
        ax.set_title(ttl, color=text_color, fontsize=10, pad=8)
        ax.tick_params(colors=subtext_color, labelsize=8.5)
        for spine in ax.spines.values():
            spine.set_color("#334155")
        ax.set_xlabel("x (m)", color=subtext_color, fontsize=9)
        ax.set_ylabel("y (m)", color=subtext_color, fontsize=9)

    # Faint reference grid of seed embryo particles
    ax_morph.scatter(x0[:, 0], x0[:, 1], color="#334155", s=6, alpha=0.25, zorder=2)
    ax_phase.scatter(x0[:, 0], x0[:, 1], color="#334155", s=6, alpha=0.25, zorder=2)

    sc_morph = ax_morph.scatter(x0[:, 0], x0[:, 1], s=40, edgecolors="none", zorder=4)
    sc_phase = ax_phase.scatter(x0[:, 0], x0[:, 1], s=40, edgecolors="none", zorder=4)

    phase_cmap = plt.get_cmap("twilight_shifted")

    writer = imageio.get_writer(out_mp4, fps=fps, codec="libx264", quality=8, macro_block_size=1)
    try:
        # Hold initial & final frames slightly longer for visual clarity
        seq = [snapshots[0]] * 4 + snapshots + [snapshots[-1]] * 6
        for snap in seq:
            ep = snap["epoch"]
            alpha_np = snap["alpha"]
            bone_np = snap["bone"]
            c_np = snap["c_p"]
            s_np = snap["s_p"]
            vx = snap["v_x_avg"]

            solid = alpha_np >= 0.25
            mean_a = float(alpha_np.mean())
            mean_b_solid = float(bone_np[solid].mean()) if np.any(solid) else 0.0

            title_text.set_text(f"Morphology Sculpting Timelapse — Epoch {ep}")
            subtitle_text.set_text(
                f"v_x_avg = {vx:+.4f} m/s   |   mean(α) = {mean_a:.3f}   |   Solid Particles = {int(solid.sum())}/{len(alpha_np)}   |   mean(bone | solid) = {mean_b_solid:.2f}"
            )

            # Left: bone (bright white) vs muscle (warm coral-orange #f97316)
            bone_rgb = np.array([0.96, 0.98, 1.0], dtype=np.float32)[None, :]
            musc_rgb = np.array([0.95, 0.35, 0.28], dtype=np.float32)[None, :]
            b = np.clip(bone_np, 0.0, 1.0)[:, None]
            rgb_m = b * bone_rgb + (1.0 - b) * musc_rgb
            op_m = np.where(solid, 0.30 + 0.70 * np.clip(alpha_np, 0.0, 1.0), 0.0)
            sc_morph.set_facecolors(np.concatenate([rgb_m, op_m[:, None]], axis=-1))
            sc_morph.set_sizes(np.where(solid, 18.0 + 34.0 * alpha_np, 0.0))

            # Right: phase angle in [-pi, pi] -> [0, 1], amplitude = (1 - bone) * tanh(sqrt(c^2 + s^2))
            phase = np.arctan2(s_np, c_np)  # [-pi, pi]
            phase_norm = (phase + math.pi) / (2.0 * math.pi)
            amp = (1.0 - bone_np) * np.tanh(np.sqrt(c_np * c_np + s_np * s_np))
            rgb_p = phase_cmap(phase_norm)[:, :3]
            op_p = np.where(solid, np.clip(0.20 + 0.80 * amp, 0.0, 1.0), 0.0)
            sc_phase.set_facecolors(np.concatenate([rgb_p, op_p[:, None]], axis=-1))
            sc_phase.set_sizes(np.where(solid, 10.0 + 44.0 * amp, 0.0))

            writer.append_data(fig_to_rgb_array(fig))
    finally:
        writer.close()
        plt.close(fig)


def plot_training_curves(
    history: Dict[str, List[float]],
    target_ratio: float,
    grad_clip: float,
    out_png: str,
):
    """Save 4-subplot training diagnostic figure to PNG."""
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    epochs = np.arange(len(history["v_x_avg"]))

    bg_color = "#0b1120"
    panel_color = "#0f172a"
    grid_color = "#1e293b"
    text_color = "#f1f5f9"
    subtext_color = "#94a3b8"

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2), dpi=130)
    fig.patch.set_facecolor(bg_color)
    fig.subplots_adjust(left=0.08, right=0.96, top=0.89, bottom=0.09, hspace=0.34, wspace=0.22)
    fig.suptitle(
        "End-to-End Differentiable 2D Morphology Evolution — Training Curves",
        color=text_color,
        fontsize=13.5,
        fontweight="bold",
        y=0.96,
    )

    def style_ax(ax, title, ylabel):
        ax.set_facecolor(panel_color)
        ax.grid(True, color=grid_color, linestyle="--", linewidth=0.7, alpha=0.8)
        ax.set_title(title, color=text_color, fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("Epoch", color=subtext_color, fontsize=9.5)
        ax.set_ylabel(ylabel, color=subtext_color, fontsize=9.5)
        ax.tick_params(colors=subtext_color, labelsize=8.5)
        for spine in ax.spines.values():
            spine.set_color("#334155")

    # 1. Average horizontal velocity
    ax = axes[0, 0]
    style_ax(ax, "Average Horizontal Velocity (v_x_avg)", "v_x_avg (m/s)")
    ax.plot(epochs, history["v_x_avg"], color="#38bdf8", linewidth=2.2, label="v_x_avg")
    ax.axhline(0.0, color="#475569", linestyle=":", linewidth=1.0)
    ax.legend(facecolor=bg_color, edgecolor="#334155", labelcolor=text_color, fontsize=8.5)

    # 2. Total Loss
    ax = axes[0, 1]
    style_ax(ax, "Total Objective Loss", "Loss")
    ax.plot(epochs, history["loss_total"], color="#f43f5e", linewidth=2.2, label="Total Loss")
    ax.plot(epochs, history["loss_speed"], color="#fbbf24", linewidth=1.4, linestyle="--", alpha=0.85, label="-v_x_avg")
    ax.legend(facecolor=bg_color, edgecolor="#334155", labelcolor=text_color, fontsize=8.5)

    # 3. Mean material presence alpha
    ax = axes[1, 0]
    style_ax(ax, "Mean Material Presence mean(α)", "mean(α)")
    ax.plot(epochs, history["mean_alpha"], color="#34d399", linewidth=2.2, label="mean(α)")
    ax.axhline(target_ratio, color="#f59e0b", linestyle="--", linewidth=1.3, label=f"Target = {target_ratio:.2f}")
    ax.set_ylim(0.0, 1.0)
    ax.legend(facecolor=bg_color, edgecolor="#334155", labelcolor=text_color, fontsize=8.5)

    # 4. Pre-clip gradient norm
    ax = axes[1, 1]
    style_ax(ax, "Pre-Clip Gradient Norm", "||grad||_2")
    ax.plot(epochs, history["grad_norm"], color="#a78bfa", linewidth=2.0, label="||grad|| (pre-clip)")
    ax.axhline(grad_clip, color="#fb7185", linestyle="--", linewidth=1.3, label=f"Clip = {grad_clip:.1f}")
    ax.set_yscale("log")
    ax.legend(facecolor=bg_color, edgecolor="#334155", labelcolor=text_color, fontsize=8.5)

    fig.savefig(out_png, facecolor=bg_color, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train 2D differentiable soft-body locomotion morphology.")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--n-steps", type=int, default=3400, help="Substeps per training rollout (3400 * 2.5e-4 = 0.85s)")
    parser.add_argument("--eval-steps", type=int, default=0, help="Optional longer rollout steps for MP4 evaluation (0 => same as n-steps)")
    parser.add_argument("--dt", type=float, default=2.5e-4)
    parser.add_argument("--domain-x", type=float, default=1.0)
    parser.add_argument("--nx", type=int, default=64)
    parser.add_argument("--lr", type=float, default=6.0e-3)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--damping", type=float, default=3.0)
    parser.add_argument("--target-ratio", type=float, default=0.50)
    parser.add_argument("--w-vol", type=float, default=2.0)
    parser.add_argument("--w-bin", type=float, default=0.12)
    parser.add_argument("--w-act", type=float, default=0.003)
    parser.add_argument("--out-name", type=str, default="exp01_flat_speed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    wp.init()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = os.path.join(RUN_DIR, "outputs", args.out_name)
    os.makedirs(out_dir, exist_ok=True)

    cfg = DiffMPMConfig2D(
        domain_x=args.domain_x,
        domain_y=0.5,
        nx=args.nx,
        ny=32,
        dt=args.dt,
        n_steps=args.n_steps,
        gravity_y=-9.8,
        rho=1.0,
        nu=0.3,
        ground_y=0.08,
        ground_friction=1.5,
        sticky_ground=False,
        damping=args.damping,
        A_max=1.0,
        act_stress_scale=140.0,
        freq_hz=2.5,
        ramp_time=0.05,
        device=args.device,
    )

    x0, uv_np, vol0 = build_seed_embryo(
        nx=cfg.nx,
        ny=cfg.ny,
        domain_x=cfg.domain_x,
        domain_y=cfg.domain_y,
    )
    sim = DiffMLSMPM2DSim(cfg, x0, vol0)
    uv_t = torch.tensor(uv_np, dtype=torch.float32, device=args.device)
    x0_x_t = torch.tensor(x0[:, 0], dtype=torch.float32, device=args.device)

    model = NeuralMorphologyField(
        num_freqs=3,
        hidden_dim=64,
        alpha_min=0.02,
        E_soft=250.0,
        E_bone=1250.0,
        init_alpha_bias=0.85,
        init_bone_bias=-0.85,
    ).to(args.device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.15)

    print("=" * 88)
    print(f"Device       : {args.device} ({wp.get_device(args.device).name})")
    print(f"Embryo       : {sim.n_particles} particles | Grid {cfg.nx}x{cfg.ny} (dx={cfg.dx:.6f})")
    print(f"Simulation   : {cfg.n_steps} substeps x dt={cfg.dt:.1e} = {cfg.duration:.2f} s | freq={cfg.freq_hz} Hz")
    print(f"Stiffness    : E_soft={model.E_soft:.1f}, E_bone={model.E_bone:.1f}, act_scale={cfg.act_stress_scale:.1f}")
    print(f"Training     : {args.epochs} epochs | lr={args.lr} | clip={args.grad_clip} | target_alpha={args.target_ratio}")
    print("=" * 88)

    history = {
        "v_x_avg": [],
        "delta_x": [],
        "loss_total": [],
        "loss_speed": [],
        "loss_vol": [],
        "loss_bin": [],
        "loss_act": [],
        "mean_alpha": [],
        "grad_norm": [],
    }

    mid_epoch = args.epochs // 2
    saved_traits: Dict[str, Dict[str, object]] = {}
    best_vx = -1e9
    timelapse_snapshots: List[Dict[str, object]] = []

    nan_count = 0
    clip_count = 0

    t_train_start = time.perf_counter()

    for epoch in range(args.epochs + 1):
        t_ep = time.perf_counter()
        optimizer.zero_grad()

        alpha, bone, E, c_p, s_p = model(uv_t)
        x_T = run_diff_mpm2d(alpha, E, bone, c_p, s_p, sim)

        denom = alpha.sum() + 1e-8
        delta_com_x = (alpha * (x_T[:, 0] - x0_x_t)).sum() / denom
        v_x_avg = delta_com_x / cfg.duration

        loss_speed = -v_x_avg
        loss_vol = args.w_vol * (alpha.mean() - args.target_ratio) ** 2
        bin_start = int(0.18 * args.epochs)
        bin_span = max(1, int(0.50 * args.epochs))
        bin_ramp = min(1.0, max(0.0, (epoch - bin_start) / float(bin_span)))
        loss_bin = (args.w_bin * bin_ramp) * (alpha * (1.0 - alpha)).mean()
        loss_act = args.w_act * (alpha * (c_p * c_p + s_p * s_p)).mean()
        loss = loss_speed + loss_vol + loss_bin + loss_act

        is_finite = bool(torch.isfinite(loss).item() and torch.isfinite(x_T).all().item())
        if not is_finite:
            nan_count += 1
            print(f"[WARN] Non-finite forward at epoch {epoch}! Skipping step.")
            continue

        # Save snapshots BEFORE stepping optimizer (so Epoch 0 is true untrained seed!)
        alpha_np = alpha.detach().cpu().numpy().copy()
        bone_np = bone.detach().cpu().numpy().copy()
        E_np = E.detach().cpu().numpy().copy()
        c_np = c_p.detach().cpu().numpy().copy()
        s_np = s_p.detach().cpu().numpy().copy()
        vx_val = float(v_x_avg.item())
        dx_val = float(delta_com_x.item())

        if epoch == 0:
            saved_traits["epoch0"] = {
                "label": "Epoch 0 (Seed Embryo)",
                "epoch": 0,
                "alpha": alpha_np,
                "bone": bone_np,
                "E": E_np,
                "c_p": c_np,
                "s_p": s_np,
                "v_x_avg": vx_val,
                "delta_x": dx_val,
            }
        elif epoch == mid_epoch:
            saved_traits["mid"] = {
                "label": f"Epoch {mid_epoch} (Mid Evolution)",
                "epoch": mid_epoch,
                "alpha": alpha_np,
                "bone": bone_np,
                "E": E_np,
                "c_p": c_np,
                "s_p": s_np,
                "v_x_avg": vx_val,
                "delta_x": dx_val,
            }
        if epoch >= 10 and vx_val > best_vx:
            best_vx = vx_val
            saved_traits["best"] = {
                "label": f"Epoch {epoch} (Best Evolved)",
                "epoch": epoch,
                "alpha": alpha_np,
                "bone": bone_np,
                "E": E_np,
                "c_p": c_np,
                "s_p": s_np,
                "v_x_avg": vx_val,
                "delta_x": dx_val,
            }
        if epoch == args.epochs:
            saved_traits["final"] = {
                "label": f"Epoch {args.epochs} (Final Evolved)",
                "epoch": args.epochs,
                "alpha": alpha_np,
                "bone": bone_np,
                "E": E_np,
                "c_p": c_np,
                "s_p": s_np,
                "v_x_avg": vx_val,
                "delta_x": dx_val,
            }

        if epoch % max(2, args.epochs // 45) == 0 or epoch == args.epochs:
            timelapse_snapshots.append(
                {
                    "epoch": epoch,
                    "alpha": alpha_np,
                    "bone": bone_np,
                    "c_p": c_np,
                    "s_p": s_np,
                    "v_x_avg": vx_val,
                }
            )

        # Backward + optimizer step (except on final evaluation epoch == args.epochs)
        if epoch < args.epochs:
            loss.backward()
            grads_finite = all(
                (p.grad is None) or bool(torch.isfinite(p.grad).all().item())
                for p in model.parameters()
            )
            if not grads_finite:
                nan_count += 1
                optimizer.zero_grad()
                grad_norm_val = float("nan")
                print(f"[WARN] Non-finite gradient at epoch {epoch}! Skipping step.")
            else:
                grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
                grad_norm_val = float(grad_norm_t.item())
                if grad_norm_val > args.grad_clip:
                    clip_count += 1
                optimizer.step()
                scheduler.step()
        else:
            grad_norm_val = history["grad_norm"][-1] if history["grad_norm"] else 0.0

        history["v_x_avg"].append(vx_val)
        history["delta_x"].append(dx_val)
        history["loss_total"].append(float(loss.item()))
        history["loss_speed"].append(float(loss_speed.item()))
        history["loss_vol"].append(float(loss_vol.item()))
        history["loss_bin"].append(float(loss_bin.item()))
        history["loss_act"].append(float(loss_act.item()))
        history["mean_alpha"].append(float(alpha_np.mean()))
        history["grad_norm"].append(grad_norm_val)

        ep_time = time.perf_counter() - t_ep
        if epoch % 10 == 0 or epoch == args.epochs:
            solid_frac = float((alpha_np >= 0.25).mean())
            mean_bone_solid = float(bone_np[alpha_np >= 0.25].mean()) if np.any(alpha_np >= 0.25) else 0.0
            print(
                f"Ep {epoch:3d}/{args.epochs} | v_x={vx_val:+.4f} m/s | Δx={dx_val:+.4f} m "
                f"| loss={loss.item():+.4f} | α_mean={alpha_np.mean():.3f} (solid={solid_frac:.2f}, bone={mean_bone_solid:.2f}) "
                f"| ||g||={grad_norm_val:.3f} | {ep_time:.2f}s"
            )

    train_elapsed = time.perf_counter() - t_train_start
    print("=" * 88)
    print(f"Training completed in {train_elapsed:.1f} s | NaNs={nan_count} | Grad clips={clip_count}/{args.epochs}")

    # Render training_curves.png
    out_png = os.path.join(out_dir, "training_curves.png")
    plot_training_curves(history, args.target_ratio, args.grad_clip, out_png)
    print(f"Saved: {out_png}")

    # Record full physics rollouts for Epoch 0, Mid, and Best/Final and render evolution_comparison.mp4
    t_vis = time.perf_counter()
    eval_steps = args.eval_steps if args.eval_steps > 0 else cfg.n_steps
    if eval_steps != cfg.n_steps:
        eval_cfg = DiffMPMConfig2D(
            domain_x=cfg.domain_x,
            domain_y=cfg.domain_y,
            nx=cfg.nx,
            ny=cfg.ny,
            dt=cfg.dt,
            n_steps=eval_steps,
            gravity_y=cfg.gravity_y,
            rho=cfg.rho,
            nu=cfg.nu,
            ground_y=cfg.ground_y,
            ground_friction=cfg.ground_friction,
            sticky_ground=cfg.sticky_ground,
            damping=cfg.damping,
            A_max=cfg.A_max,
            act_stress_scale=cfg.act_stress_scale,
            freq_hz=cfg.freq_hz,
            ramp_time=cfg.ramp_time,
            device=cfg.device,
        )
        # Lightweight eval simulator (only needs rollout_record, no tape trajectory allocation)
        eval_sim = DiffMLSMPM2DSim.__new__(DiffMLSMPM2DSim)
        eval_sim.cfg = eval_cfg
        eval_sim.device = eval_cfg.device
        eval_sim.n_particles = sim.n_particles
        eval_sim.vol0 = sim.vol0
        eval_sim.x0_np = sim.x0_np
        eval_sim.x0_wp = sim.x0_wp
        eval_sim.sin_schedule = [math.sin(eval_cfg.omega * (s * eval_cfg.dt)) for s in range(eval_steps)]
        eval_sim.cos_schedule = [math.cos(eval_cfg.omega * (s * eval_cfg.dt)) for s in range(eval_steps)]
        eval_sim.ramp_schedule = [min(1.0, (s * eval_cfg.dt) / eval_cfg.ramp_time) if eval_cfg.ramp_time > 0 else 1.0 for s in range(eval_steps)]
        n_vis_frames = int(round(90 * (eval_steps / float(cfg.n_steps))))
    else:
        eval_sim = sim
        n_vis_frames = 90

    final_key = "best" if ("best" in saved_traits and saved_traits["best"]["v_x_avg"] > saved_traits["final"]["v_x_avg"] * 1.05) else "final"
    rollouts = []
    for key in ["epoch0", "mid", final_key]:
        tr = saved_traits[key]
        rec = eval_sim.rollout_record(
            tr["alpha"], tr["E"], tr["bone"], tr["c_p"], tr["s_p"], n_frames=n_vis_frames
        )
        rec.update(tr)
        eval_dx = compute_weighted_com_x(rec["x_final"], tr["alpha"]) - compute_weighted_com_x(x0, tr["alpha"])
        rec["eval_delta_x"] = eval_dx
        rec["eval_v_x_avg"] = eval_dx / eval_sim.cfg.duration
        rollouts.append(rec)

    out_cmp_mp4 = os.path.join(out_dir, "evolution_comparison.mp4")
    render_evolution_comparison_mp4(
        rollouts=rollouts,
        ground_y=cfg.ground_y,
        domain_x=cfg.domain_x,
        a_max=cfg.A_max,
        out_mp4=out_cmp_mp4,
        fps=30,
    )
    print(f"Saved: {out_cmp_mp4} ({os.path.getsize(out_cmp_mp4) / 1024:.1f} KB)")

    # Render morphology_timelapse.mp4
    out_tl_mp4 = os.path.join(out_dir, "morphology_timelapse.mp4")
    render_morphology_timelapse_mp4(
        snapshots=timelapse_snapshots,
        x0=x0,
        ground_y=cfg.ground_y,
        out_mp4=out_tl_mp4,
        fps=8,
    )
    print(f"Saved: {out_tl_mp4} ({os.path.getsize(out_tl_mp4) / 1024:.1f} KB)")
    print(f"Visualization elapsed: {time.perf_counter() - t_vis:.1f} s")

    # Print final summary metrics
    ep0 = saved_traits["epoch0"]
    fin = saved_traits["final"]
    best = saved_traits.get("best", fin)
    summary = {
        "train_elapsed_s": round(train_elapsed, 2),
        "nan_count": nan_count,
        "clip_count": clip_count,
        "epochs": args.epochs,
        "train_duration_s": round(cfg.duration, 3),
        "eval_duration_s": round(eval_sim.cfg.duration, 3),
        "epoch0": {
            "delta_x": round(ep0["delta_x"], 5),
            "v_x_avg": round(ep0["v_x_avg"], 5),
            "mean_alpha": round(float(ep0["alpha"].mean()), 4),
        },
        "best": {
            "epoch": int(best["epoch"]),
            "delta_x": round(best["delta_x"], 5),
            "v_x_avg": round(best["v_x_avg"], 5),
            "mean_alpha": round(float(best["alpha"].mean()), 4),
            "solid_count": int((best["alpha"] >= 0.25).sum()),
            "mean_bone_solid": round(float(best["bone"][best["alpha"] >= 0.25].mean()), 4),
        },
        "final": {
            "delta_x": round(fin["delta_x"], 5),
            "v_x_avg": round(fin["v_x_avg"], 5),
            "mean_alpha": round(float(fin["alpha"].mean()), 4),
            "solid_count": int((fin["alpha"] >= 0.25).sum()),
            "total_particles": int(sim.n_particles),
            "mean_bone_solid": round(float(fin["bone"][fin["alpha"] >= 0.25].mean()), 4),
        },
        "eval_long_rollout": {
            "label": rollouts[-1]["label"],
            "eval_delta_x": round(float(rollouts[-1]["eval_delta_x"]), 5),
            "eval_v_x_avg": round(float(rollouts[-1]["eval_v_x_avg"]), 5),
        },
        "outputs": [out_cmp_mp4, out_tl_mp4, out_png],
    }
    print("SUMMARY_JSON:", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
