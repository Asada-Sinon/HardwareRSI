"""
Step 2 (3D): End-to-end differentiable 3D hardware morphology evolution.

Evolves a 3D soft rectangular embryo on flat high-friction ground (y = 0.08) with:
  - Sculpted 3D morphology (alpha) & bone/muscle differentiation (bone, E)
  - Learnable 3D muscle fiber direction field d_p(u, v, w) in S^2
  - Learnable global driving frequency omega + dual harmonics (omega + 2*omega)

Outputs (strictly .mp4 and .png only, no .html or .gif) to outputs/exp03_3d_evo/:
  1. evolution_comparison_3d.mp4
  2. morphology_timelapse_3d.mp4
  3. training_curves_3d.png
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
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from matplotlib.colors import Normalize
import imageio.v2 as imageio

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RUN_DIR = os.path.dirname(SCRIPT_DIR)
if RUN_DIR not in sys.path:
    sys.path.insert(0, RUN_DIR)

from models.morph_field_3d import build_seed_embryo_3d, NeuralMorphologyField3D
from sim.diff_mpm3d import DiffMPMConfig3D, DiffMLSMPM3DSim, run_diff_mpm3d


def compute_weighted_com_3d(x: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    w = alpha[:, None]
    return (np.sum(w * x, axis=0) / (np.sum(alpha) + 1e-8)).astype(np.float32)


def fig_to_rgb_array(fig) -> np.ndarray:
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    h, w = buf.shape[0] - (buf.shape[0] % 2), buf.shape[1] - (buf.shape[1] % 2)
    return buf[:h, :w, :3].copy()


def compute_particle_rgba_3d(
    alpha: np.ndarray,
    bone: np.ndarray,
    act: np.ndarray,
    a_max: float = 1.0,
    alpha_thresh: float = 0.25,
) -> np.ndarray:
    cmap = plt.get_cmap("coolwarm")
    act_norm = np.clip(0.5 + 0.5 * (act / max(a_max, 1e-6)), 0.0, 1.0)
    muscle_rgb = cmap(act_norm)[:, :3]
    bone_rgb = np.array([0.96, 0.98, 1.0], dtype=np.float32)[None, :]
    b = np.clip(bone, 0.0, 1.0)[:, None]
    rgb = b * bone_rgb + (1.0 - b) * muscle_rgb
    vis_alpha = np.where(alpha >= alpha_thresh, 0.35 + 0.65 * np.clip(alpha, 0.0, 1.0), 0.0)
    return np.concatenate([rgb, vis_alpha[:, None]], axis=-1).astype(np.float32)


def style_3d_axes(ax, xlim, zlim, ylim, ground_y: float, bg_panel="#0f172a"):
    """Note: in matplotlib 3D, vertical axis is Z-plot, so we map (x, z, y) -> (X_plot, Y_plot, Z_plot)."""
    ax.set_facecolor(bg_panel)
    ax.set_xlim(*xlim)
    ax.set_ylim(*zlim)
    ax.set_zlim(*ylim)
    ax.set_box_aspect((xlim[1] - xlim[0], zlim[1] - zlim[0], ylim[1] - ylim[0]))
    ax.view_init(elev=22, azim=-72)

    # Dark panes
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((0.06, 0.09, 0.16, 0.95))
        axis.pane.set_edgecolor("#1e293b")
        axis._axinfo["grid"]["color"] = (0.18, 0.24, 0.35, 0.45)

    # Ground plane wireframe at y = ground_y
    gx = np.linspace(xlim[0], xlim[1], 9)
    gz = np.linspace(zlim[0], zlim[1], 5)
    GX, GZ = np.meshgrid(gx, gz)
    GY = np.full_like(GX, ground_y)
    ax.plot_wireframe(GX, GZ, GY, color="#38bdf8", alpha=0.22, linewidth=0.7)

    ax.tick_params(colors="#94a3b8", labelsize=7.5, pad=1)
    ax.set_xlabel("x (m)", color="#94a3b8", fontsize=8.5, labelpad=4)
    ax.set_ylabel("z (m)", color="#94a3b8", fontsize=8.5, labelpad=2)
    ax.set_zlabel("y (m)", color="#94a3b8", fontsize=8.5, labelpad=2)


def render_evolution_comparison_3d_mp4(
    rollouts: List[Dict[str, object]],
    ground_y: float,
    domain_x: float,
    a_max: float,
    out_mp4: str,
    fps: int = 30,
):
    """Render 3 stacked 3D perspective panels (Epoch 0, Mid, Best/Final) into one MP4."""
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    bg_color = "#0b1120"
    text_color = "#f1f5f9"
    subtext_color = "#94a3b8"
    com_color = "#fbbf24"

    fig = plt.figure(figsize=(12.4, 9.2), dpi=105)
    fig.patch.set_facecolor(bg_color)
    fig.suptitle(
        "3D Differentiable Hardware Evolution — Learnable Fibers + Frequency + Dual Harmonics",
        color=text_color,
        fontsize=13,
        fontweight="bold",
        y=0.975,
    )

    n_frames = min(len(r["frames_x"]) for r in rollouts)
    axes = []
    com_histories = []

    for idx, r in enumerate(rollouts):
        ax = fig.add_subplot(3, 1, idx + 1, projection="3d")
        axes.append(ax)
        alpha_np = r["alpha"]
        coms = np.array([compute_weighted_com_3d(fx, alpha_np) for fx in r["frames_x"][:n_frames]], dtype=np.float32)
        com_histories.append(coms)

    fig.subplots_adjust(left=0.02, right=0.91, top=0.93, bottom=0.04, hspace=0.14)

    # Shared colorbar
    cax = fig.add_axes([0.925, 0.14, 0.015, 0.72])
    sm = plt.cm.ScalarMappable(cmap=plt.get_cmap("coolwarm"), norm=Normalize(vmin=-a_max, vmax=a_max))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("Muscle Activation (Blue Relax ↔ Red Contract)", color=subtext_color, fontsize=8.5)
    cbar.ax.tick_params(colors=subtext_color, labelsize=8)

    writer = imageio.get_writer(out_mp4, fps=fps, codec="libx264", quality=8, macro_block_size=1)
    try:
        frame_indices = list(range(n_frames)) + [n_frames - 1] * max(1, fps // 2)
        for f_idx in frame_indices:
            for ax, r, coms in zip(axes, rollouts, com_histories):
                ax.cla()
                style_3d_axes(ax, (0.0, domain_x), (0.05, 0.55), (0.04, 0.38), ground_y)

                alpha_np = r["alpha"]
                bone_np = r["bone"]
                fx = r["frames_x"][f_idx]
                fact = r["frames_act"][f_idx]
                t_now = r["frames_t"][f_idx]

                # Filter solid particles for clean, fast 3D rendering
                solid = alpha_np >= 0.25
                pts = fx[solid]
                rgba = compute_particle_rgba_3d(alpha_np[solid], bone_np[solid], fact[solid], a_max=a_max)
                sizes = 8.0 + 12.0 * alpha_np[solid]

                # Ground shadow
                ax.scatter(pts[:, 0], pts[:, 2], np.full(len(pts), ground_y + 0.001), c="#020617", alpha=0.22, s=sizes * 0.7, depthshade=False)
                # 3D particles (map world x, z, y -> plot X, Y, Z)
                ax.scatter(pts[:, 0], pts[:, 2], pts[:, 1], c=rgba, s=sizes, edgecolors="none", depthshade=True)

                # Start reference line on ground
                x0_c = float(coms[0, 0])
                ax.plot([x0_c, x0_c], [0.05, 0.55], [ground_y, ground_y], color="#64748b", linestyle="--", linewidth=1.0)

                # CoM trajectory + marker
                c_seg = coms[: f_idx + 1]
                ax.plot(c_seg[:, 0], c_seg[:, 2], c_seg[:, 1], color=com_color, linestyle="--", linewidth=1.5)
                ax.scatter([coms[f_idx, 0]], [coms[f_idx, 2]], [coms[f_idx, 1]], color=com_color, s=24, edgecolors="#0b1120")

                dx_now = float(coms[f_idx, 0] - coms[0, 0])
                vx_now = dx_now / max(t_now, 1e-6) if t_now > 1e-5 else 0.0
                ax.set_title(
                    f"{r['label']}  |  t={t_now:.2f}s  |  Δx={dx_now:+.3f}m  |  v_avg={vx_now:+.3f}m/s  |  f={r['freq_hz']:.2f}Hz  |  α={alpha_np.mean():.2f}",
                    color=text_color,
                    fontsize=9.5,
                    fontweight="bold",
                    pad=0,
                    loc="left",
                )

            writer.append_data(fig_to_rgb_array(fig))
    finally:
        writer.close()
        plt.close(fig)


def render_morphology_timelapse_3d_mp4(
    snapshots: List[Dict[str, object]],
    x0: np.ndarray,
    ground_y: float,
    out_mp4: str,
    fps: int = 8,
):
    """Render 3D morphology sculpting (left) and 3D learned fiber direction field (right)."""
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    bg_color = "#0b1120"
    text_color = "#f1f5f9"
    subtext_color = "#94a3b8"

    xlim = (float(x0[:, 0].min()) - 0.03, float(x0[:, 0].max()) + 0.03)
    ylim = (ground_y - 0.01, float(x0[:, 1].max()) + 0.04)
    zlim = (float(x0[:, 2].min()) - 0.04, float(x0[:, 2].max()) + 0.04)

    fig = plt.figure(figsize=(12.2, 5.4), dpi=110)
    fig.patch.set_facecolor(bg_color)
    ax_m = fig.add_subplot(1, 2, 1, projection="3d")
    ax_f = fig.add_subplot(1, 2, 2, projection="3d")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.80, bottom=0.06, wspace=0.06)

    title_txt = fig.suptitle("", color=text_color, fontsize=12.5, fontweight="bold", y=0.95)
    sub_txt = fig.text(0.5, 0.87, "", color=subtext_color, fontsize=9.5, ha="center")

    tilt_cmap = plt.get_cmap("plasma")
    writer = imageio.get_writer(out_mp4, fps=fps, codec="libx264", quality=8, macro_block_size=1)
    try:
        seq = [snapshots[0]] * 4 + snapshots + [snapshots[-1]] * 6
        for snap in seq:
            ep = snap["epoch"]
            alpha_np = snap["alpha"]
            bone_np = snap["bone"]
            fiber_np = snap["fiber_dir"]
            vx = snap["v_x_avg"]
            f_hz = snap["freq_hz"]

            solid = alpha_np >= 0.25
            pts = x0[solid]
            a_s = alpha_np[solid]
            b_s = bone_np[solid]
            f_s = fiber_np[solid]

            mean_dy = float(np.abs(f_s[:, 1]).mean()) if len(f_s) > 0 else 0.0
            mean_bone = float(b_s.mean()) if len(b_s) > 0 else 0.0

            title_txt.set_text(f"3D Morphology & Fiber Field Sculpting — Epoch {ep}")
            sub_txt.set_text(
                f"v_x_avg={vx:+.4f} m/s  |  freq={f_hz:.2f} Hz  |  mean(α)={alpha_np.mean():.3f}  |  Solid={int(solid.sum())}/{len(alpha_np)}  |  mean(|d_y|)={mean_dy:.2f}  |  bone={mean_bone:.2f}"
            )

            # Left: 3D morphology & bone/muscle
            ax_m.cla()
            style_3d_axes(ax_m, xlim, zlim, ylim, ground_y)
            ax_m.view_init(elev=24, azim=-60)
            bone_rgb = np.array([0.96, 0.98, 1.0], dtype=np.float32)[None, :]
            musc_rgb = np.array([0.95, 0.38, 0.26], dtype=np.float32)[None, :]
            rgb_m = b_s[:, None] * bone_rgb + (1.0 - b_s[:, None]) * musc_rgb
            op_m = 0.35 + 0.65 * np.clip(a_s, 0.0, 1.0)
            rgba_m = np.concatenate([rgb_m, op_m[:, None]], axis=-1)
            ax_m.scatter(pts[:, 0], pts[:, 2], pts[:, 1], c=rgba_m, s=16.0 + 22.0 * a_s, depthshade=True)
            ax_m.set_title("3D Morphology & Tissue (White=Bone, Coral=Muscle)", color=text_color, fontsize=9.8, pad=4)

            # Right: 3D muscle fiber direction vectors (subsampled for clarity)
            ax_f.cla()
            style_3d_axes(ax_f, xlim, zlim, ylim, ground_y)
            ax_f.view_init(elev=24, azim=-60)
            if len(pts) > 0:
                stride = max(1, len(pts) // 220)
                p_sub = pts[::stride]
                f_sub = f_s[::stride]
                tilt_y = np.abs(f_sub[:, 1])  # vertical component magnitude
                colors = tilt_cmap(np.clip(tilt_y, 0.0, 1.0))
                ax_f.scatter(p_sub[:, 0], p_sub[:, 2], p_sub[:, 1], c=colors, s=12, alpha=0.85, depthshade=False)
                ax_f.quiver(
                    p_sub[:, 0], p_sub[:, 2], p_sub[:, 1],
                    f_sub[:, 0], f_sub[:, 2], f_sub[:, 1],
                    length=0.022, normalize=True, color=colors, linewidth=1.0, arrow_length_ratio=0.35,
                )
            ax_f.set_title("Learned 3D Fiber Field d_p (Purple=Horiz, Yellow=Vert)", color=text_color, fontsize=9.8, pad=4)

            writer.append_data(fig_to_rgb_array(fig))
    finally:
        writer.close()
        plt.close(fig)


def plot_training_curves_3d(
    history: Dict[str, List[float]],
    target_ratio: float,
    grad_clip: float,
    out_png: str,
):
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    epochs = np.arange(len(history["v_x_avg"]))

    bg_color = "#0b1120"
    panel_color = "#0f172a"
    grid_color = "#1e293b"
    text_color = "#f1f5f9"
    subtext_color = "#94a3b8"

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.6), dpi=125)
    fig.patch.set_facecolor(bg_color)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.89, bottom=0.09, hspace=0.35, wspace=0.24)
    fig.suptitle(
        "3D Differentiable Hardware Evolution — Training Curves (Learnable Fibers + Frequency + Dual Harmonics)",
        color=text_color,
        fontsize=13,
        fontweight="bold",
        y=0.96,
    )

    def style_ax(ax, title, ylabel):
        ax.set_facecolor(panel_color)
        ax.grid(True, color=grid_color, linestyle="--", linewidth=0.7, alpha=0.8)
        ax.set_title(title, color=text_color, fontsize=10.5, fontweight="bold", pad=7)
        ax.set_xlabel("Epoch", color=subtext_color, fontsize=9)
        ax.set_ylabel(ylabel, color=subtext_color, fontsize=9)
        ax.tick_params(colors=subtext_color, labelsize=8.5)
        for spine in ax.spines.values():
            spine.set_color("#334155")

    ax = axes[0, 0]
    style_ax(ax, "Average Horizontal Velocity (v_x_avg)", "v_x_avg (m/s)")
    ax.plot(epochs, history["v_x_avg"], color="#38bdf8", linewidth=2.2, label="v_x_avg")
    ax.axhline(0.0, color="#475569", linestyle=":", linewidth=1.0)
    ax.legend(facecolor=bg_color, edgecolor="#334155", labelcolor=text_color, fontsize=8.5)

    ax = axes[0, 1]
    style_ax(ax, "Total Objective Loss", "Loss")
    ax.plot(epochs, history["loss_total"], color="#f43f5e", linewidth=2.2, label="Total Loss")
    ax.plot(epochs, history["loss_speed"], color="#fbbf24", linewidth=1.4, linestyle="--", label="-v_x_avg")
    ax.legend(facecolor=bg_color, edgecolor="#334155", labelcolor=text_color, fontsize=8.5)

    ax = axes[0, 2]
    style_ax(ax, "Mean Material Presence mean(α)", "mean(α)")
    ax.plot(epochs, history["mean_alpha"], color="#34d399", linewidth=2.2, label="mean(α)")
    ax.axhline(target_ratio, color="#f59e0b", linestyle="--", linewidth=1.3, label=f"Target={target_ratio:.2f}")
    ax.set_ylim(0.0, 1.0)
    ax.legend(facecolor=bg_color, edgecolor="#334155", labelcolor=text_color, fontsize=8.5)

    ax = axes[1, 0]
    style_ax(ax, "Learned Driving Frequency (freq_hz)", "Frequency (Hz)")
    ax.plot(epochs, history["freq_hz"], color="#f97316", linewidth=2.2, label="freq_hz = ω/(2π)")
    ax.legend(facecolor=bg_color, edgecolor="#334155", labelcolor=text_color, fontsize=8.5)

    ax = axes[1, 1]
    style_ax(ax, "3D Fiber Orientation Components", "mean(|d_i|)")
    ax.plot(epochs, history["fiber_x"], color="#38bdf8", linewidth=1.9, label="|d_x| (forward)")
    ax.plot(epochs, history["fiber_y"], color="#facc15", linewidth=1.9, label="|d_y| (vertical)")
    ax.plot(epochs, history["fiber_z"], color="#c084fc", linewidth=1.9, label="|d_z| (lateral)")
    ax.set_ylim(0.0, 1.05)
    ax.legend(facecolor=bg_color, edgecolor="#334155", labelcolor=text_color, fontsize=8.2)

    ax = axes[1, 2]
    style_ax(ax, "Pre-Clip Gradient Norm", "||grad||_2")
    ax.plot(epochs, history["grad_norm"], color="#a78bfa", linewidth=1.9, label="||grad|| (pre-clip)")
    ax.axhline(grad_clip, color="#fb7185", linestyle="--", linewidth=1.3, label=f"Clip={grad_clip:.1f}")
    ax.set_yscale("log")
    ax.legend(facecolor=bg_color, edgecolor="#334155", labelcolor=text_color, fontsize=8.5)

    fig.savefig(out_png, facecolor=bg_color, dpi=125)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train 3D differentiable soft-body locomotion morphology.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--n-steps", type=int, default=2000, help="Substeps per training rollout (2000 * 4e-4 = 0.80s)")
    parser.add_argument("--eval-steps", type=int, default=4000, help="Longer rollout steps for MP4 evaluation (1.60s)")
    parser.add_argument("--dt", type=float, default=4.0e-4)
    parser.add_argument("--lr", type=float, default=3.5e-3)
    parser.add_argument("--freq-lr", type=float, default=2.0e-2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--damping", type=float, default=4.0)
    parser.add_argument("--target-ratio", type=float, default=0.50)
    parser.add_argument("--w-vol", type=float, default=2.5)
    parser.add_argument("--w-bin", type=float, default=0.16)
    parser.add_argument("--w-act", type=float, default=0.003)
    parser.add_argument("--out-name", type=str, default="exp03_3d_evo")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    wp.init()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = os.path.join(RUN_DIR, "outputs", args.out_name)
    os.makedirs(out_dir, exist_ok=True)

    cfg = DiffMPMConfig3D(
        domain_x=1.6,
        domain_y=0.6,
        domain_z=0.6,
        nx=48,
        ny=18,
        nz=18,
        dt=args.dt,
        n_steps=args.n_steps,
        gravity_y=-9.8,
        rho=1.0,
        nu=0.3,
        ground_y=0.08,
        ground_friction=1.5,
        damping=args.damping,
        A_max=1.0,
        act_stress_scale=135.0,
        ramp_time=0.05,
        device=args.device,
    )

    x0, uvw_np, vol0 = build_seed_embryo_3d(
        nx=cfg.nx, ny=cfg.ny, nz=cfg.nz,
        domain_x=cfg.domain_x, domain_y=cfg.domain_y, domain_z=cfg.domain_z,
    )
    sim = DiffMLSMPM3DSim(cfg, x0, vol0, allocate_tape_states=True)
    uvw_t = torch.tensor(uvw_np, dtype=torch.float32, device=args.device)
    x0_x_t = torch.tensor(x0[:, 0], dtype=torch.float32, device=args.device)

    model = NeuralMorphologyField3D(
        num_freqs=3,
        hidden_dim=96,
        alpha_min=0.02,
        E_soft=250.0,
        E_bone=1250.0,
        init_alpha_bias=0.85,
        init_bone_bias=-0.85,
        freq_min=1.5,
        freq_max=5.5,
        init_freq_hz=2.5,
    ).to(args.device)

    optimizer = torch.optim.Adam(
        [
            {"params": model.net.parameters(), "lr": args.lr},
            {"params": [model.raw_freq], "lr": args.freq_lr},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.15)

    print("=" * 94)
    print(f"Device       : {args.device} ({wp.get_device(args.device).name})")
    print(f"3D Embryo    : {sim.n_particles} particles | Grid {cfg.nx}x{cfg.ny}x{cfg.nz} (dx={cfg.dx:.5f})")
    print(f"Simulation   : {cfg.n_steps} substeps x dt={cfg.dt:.1e} = {cfg.duration:.2f} s | Eval = {args.eval_steps * cfg.dt:.2f} s")
    print(f"Stiffness    : E_soft={model.E_soft:.1f}, E_bone={model.E_bone:.1f}, act_scale={cfg.act_stress_scale:.1f}")
    print(f"Training     : {args.epochs} epochs | lr={args.lr}, freq_lr={args.freq_lr} | clip={args.grad_clip}")
    print("=" * 94)

    history = {
        "v_x_avg": [],
        "delta_x": [],
        "loss_total": [],
        "loss_speed": [],
        "mean_alpha": [],
        "freq_hz": [],
        "fiber_x": [],
        "fiber_y": [],
        "fiber_z": [],
        "grad_norm": [],
    }

    mid_epoch = args.epochs // 2
    saved_traits: Dict[str, Dict[str, object]] = {}
    best_vx = -1e9
    timelapse_snapshots: List[Dict[str, object]] = []

    nan_count = 0
    clip_count = 0
    last_good_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    t_train_start = time.perf_counter()

    for epoch in range(args.epochs + 1):
        t_ep = time.perf_counter()
        optimizer.zero_grad()

        alpha, bone, E, fiber_dir, c1, s1, c2, s2, omega, freq_hz = model(uvw_t)
        x_T = run_diff_mpm3d(alpha, E, bone, fiber_dir, c1, s1, c2, s2, omega, sim)

        denom = alpha.sum() + 1e-8
        delta_com_x = (alpha * (x_T[:, 0] - x0_x_t)).sum() / denom
        v_x_avg = delta_com_x / cfg.duration

        loss_speed = -v_x_avg
        loss_vol = args.w_vol * (alpha.mean() - args.target_ratio) ** 2
        bin_start = int(0.18 * args.epochs)
        bin_span = max(1, int(0.55 * args.epochs))
        bin_ramp = min(1.0, max(0.0, (epoch - bin_start) / float(bin_span)))
        loss_bin = (args.w_bin * bin_ramp) * (alpha * (1.0 - alpha)).mean()
        loss_act = args.w_act * (alpha * (c1 * c1 + s1 * s1 + c2 * c2 + s2 * s2)).mean()
        loss = loss_speed + loss_vol + loss_bin + loss_act

        if not (bool(torch.isfinite(loss).item()) and bool(torch.isfinite(x_T).all().item())):
            nan_count += 1
            print(f"[WARN] Non-finite forward at epoch {epoch}! Skipping.")
            continue

        alpha_np = alpha.detach().cpu().numpy().copy()
        bone_np = bone.detach().cpu().numpy().copy()
        E_np = E.detach().cpu().numpy().copy()
        fiber_np = fiber_dir.detach().cpu().numpy().copy()
        c1_np = c1.detach().cpu().numpy().copy()
        s1_np = s1.detach().cpu().numpy().copy()
        c2_np = c2.detach().cpu().numpy().copy()
        s2_np = s2.detach().cpu().numpy().copy()
        omega_val = float(omega.item())
        freq_val = float(freq_hz.item())
        vx_val = float(v_x_avg.item())
        dx_val = float(delta_com_x.item())

        def make_pack(label: str):
            return {
                "label": label,
                "epoch": epoch,
                "alpha": alpha_np,
                "bone": bone_np,
                "E": E_np,
                "fiber_dir": fiber_np,
                "c1": c1_np,
                "s1": s1_np,
                "c2": c2_np,
                "s2": s2_np,
                "omega": omega_val,
                "freq_hz": freq_val,
                "v_x_avg": vx_val,
                "delta_x": dx_val,
            }

        if epoch == 0:
            saved_traits["epoch0"] = make_pack("Epoch 0 (3D Seed Embryo)")
        elif epoch == mid_epoch:
            saved_traits["mid"] = make_pack(f"Epoch {mid_epoch} (Mid 3D Evolution)")
        if epoch >= 10 and vx_val > best_vx:
            best_vx = vx_val
            saved_traits["best"] = make_pack(f"Epoch {epoch} (Best 3D Evolved)")
        if epoch == args.epochs:
            saved_traits["final"] = make_pack(f"Epoch {args.epochs} (Final 3D Evolved)")

        if epoch % max(2, args.epochs // 40) == 0 or epoch == args.epochs:
            timelapse_snapshots.append(
                {
                    "epoch": epoch,
                    "alpha": alpha_np,
                    "bone": bone_np,
                    "fiber_dir": fiber_np,
                    "v_x_avg": vx_val,
                    "freq_hz": freq_val,
                }
            )

        if epoch < args.epochs:
            loss.backward()
            grads_ok = all((p.grad is None) or bool(torch.isfinite(p.grad).all().item()) for p in model.parameters())
            if not grads_ok:
                nan_count += 1
                optimizer.zero_grad()
                # Rollback to last good weights and shrink lr to escape unstable region
                model.load_state_dict(last_good_state)
                for pg in optimizer.param_groups:
                    pg["lr"] *= 0.6
                grad_norm_val = history["grad_norm"][-1] if history["grad_norm"] else 1.0
                print(f"[WARN] Non-finite gradient at epoch {epoch}! Rolled back & reduced lr.")
            else:
                last_good_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
                grad_norm_val = float(gn.item())
                if grad_norm_val > args.grad_clip:
                    clip_count += 1
                optimizer.step()
                scheduler.step()
        else:
            grad_norm_val = history["grad_norm"][-1] if history["grad_norm"] else 0.0

        solid = alpha_np >= 0.25
        fx_m = float(np.abs(fiber_np[solid, 0]).mean()) if np.any(solid) else 0.0
        fy_m = float(np.abs(fiber_np[solid, 1]).mean()) if np.any(solid) else 0.0
        fz_m = float(np.abs(fiber_np[solid, 2]).mean()) if np.any(solid) else 0.0

        history["v_x_avg"].append(vx_val)
        history["delta_x"].append(dx_val)
        history["loss_total"].append(float(loss.item()))
        history["loss_speed"].append(float(loss_speed.item()))
        history["mean_alpha"].append(float(alpha_np.mean()))
        history["freq_hz"].append(freq_val)
        history["fiber_x"].append(fx_m)
        history["fiber_y"].append(fy_m)
        history["fiber_z"].append(fz_m)
        history["grad_norm"].append(grad_norm_val)

        ep_time = time.perf_counter() - t_ep
        if epoch % 10 == 0 or epoch == args.epochs:
            bone_m = float(bone_np[solid].mean()) if np.any(solid) else 0.0
            print(
                f"Ep {epoch:3d}/{args.epochs} | v_x={vx_val:+.4f} m/s | Δx={dx_val:+.4f} m | f={freq_val:.2f} Hz "
                f"| α={alpha_np.mean():.3f} (sol={solid.mean():.2f}, bone={bone_m:.2f}) "
                f"| |d|=({fx_m:.2f},{fy_m:.2f},{fz_m:.2f}) | ||g||={grad_norm_val:.2f} | {ep_time:.2f}s"
            )

    train_elapsed = time.perf_counter() - t_train_start
    print("=" * 94)
    print(f"3D Training completed in {train_elapsed:.1f} s | NaNs={nan_count} | Grad clips={clip_count}/{args.epochs}")

    # 1) Save training_curves_3d.png
    out_png = os.path.join(out_dir, "training_curves_3d.png")
    plot_training_curves_3d(history, args.target_ratio, args.grad_clip, out_png)
    print(f"Saved: {out_png}")

    # 2) Long-horizon evaluation & render evolution_comparison_3d.mp4
    t_vis = time.perf_counter()
    eval_steps = args.eval_steps if args.eval_steps > 0 else cfg.n_steps
    eval_cfg = DiffMPMConfig3D(
        domain_x=cfg.domain_x,
        domain_y=cfg.domain_y,
        domain_z=cfg.domain_z,
        nx=cfg.nx,
        ny=cfg.ny,
        nz=cfg.nz,
        dt=cfg.dt,
        n_steps=eval_steps,
        gravity_y=cfg.gravity_y,
        rho=cfg.rho,
        nu=cfg.nu,
        ground_y=cfg.ground_y,
        ground_friction=cfg.ground_friction,
        damping=cfg.damping,
        A_max=cfg.A_max,
        act_stress_scale=cfg.act_stress_scale,
        ramp_time=cfg.ramp_time,
        device=cfg.device,
    )
    eval_sim = DiffMLSMPM3DSim(eval_cfg, x0, vol0, allocate_tape_states=False)
    n_vis_frames = int(round(90 * (eval_steps / float(cfg.n_steps))))

    final_key = "best" if ("best" in saved_traits and saved_traits["best"]["v_x_avg"] > saved_traits["final"]["v_x_avg"] * 1.05) else "final"
    rollouts = []
    for key in ["epoch0", "mid", final_key]:
        tr = saved_traits[key]
        rec = eval_sim.rollout_record(
            tr["alpha"], tr["E"], tr["bone"], tr["fiber_dir"],
            tr["c1"], tr["s1"], tr["c2"], tr["s2"], tr["omega"],
            n_frames=n_vis_frames,
        )
        rec.update(tr)
        eval_dx = float(compute_weighted_com_3d(rec["x_final"], tr["alpha"])[0] - compute_weighted_com_3d(x0, tr["alpha"])[0])
        rec["eval_delta_x"] = eval_dx
        rec["eval_v_x_avg"] = eval_dx / eval_cfg.duration
        rollouts.append(rec)

    out_cmp_mp4 = os.path.join(out_dir, "evolution_comparison_3d.mp4")
    render_evolution_comparison_3d_mp4(
        rollouts=rollouts,
        ground_y=cfg.ground_y,
        domain_x=cfg.domain_x,
        a_max=cfg.A_max,
        out_mp4=out_cmp_mp4,
        fps=30,
    )
    print(f"Saved: {out_cmp_mp4} ({os.path.getsize(out_cmp_mp4) / 1024:.1f} KB)")

    # 3) Render morphology_timelapse_3d.mp4
    out_tl_mp4 = os.path.join(out_dir, "morphology_timelapse_3d.mp4")
    render_morphology_timelapse_3d_mp4(
        snapshots=timelapse_snapshots,
        x0=x0,
        ground_y=cfg.ground_y,
        out_mp4=out_tl_mp4,
        fps=8,
    )
    print(f"Saved: {out_tl_mp4} ({os.path.getsize(out_tl_mp4) / 1024:.1f} KB)")
    print(f"3D Visualization elapsed: {time.perf_counter() - t_vis:.1f} s")

    ep0 = saved_traits["epoch0"]
    best = saved_traits.get("best", saved_traits["final"])
    fin = saved_traits["final"]
    summary = {
        "train_elapsed_s": round(train_elapsed, 2),
        "nan_count": nan_count,
        "clip_count": clip_count,
        "epochs": args.epochs,
        "train_duration_s": round(cfg.duration, 3),
        "eval_duration_s": round(eval_cfg.duration, 3),
        "epoch0": {
            "delta_x": round(ep0["delta_x"], 5),
            "v_x_avg": round(ep0["v_x_avg"], 5),
            "mean_alpha": round(float(ep0["alpha"].mean()), 4),
            "freq_hz": round(ep0["freq_hz"], 3),
        },
        "best": {
            "epoch": int(best["epoch"]),
            "delta_x": round(best["delta_x"], 5),
            "v_x_avg": round(best["v_x_avg"], 5),
            "mean_alpha": round(float(best["alpha"].mean()), 4),
            "solid_count": int((best["alpha"] >= 0.25).sum()),
            "total_particles": int(sim.n_particles),
            "mean_bone_solid": round(float(best["bone"][best["alpha"] >= 0.25].mean()), 4),
            "freq_hz": round(best["freq_hz"], 3),
            "fiber_abs_mean": [
                round(float(np.abs(best["fiber_dir"][best["alpha"] >= 0.25, i]).mean()), 3)
                for i in range(3)
            ],
        },
        "final": {
            "delta_x": round(fin["delta_x"], 5),
            "v_x_avg": round(fin["v_x_avg"], 5),
            "mean_alpha": round(float(fin["alpha"].mean()), 4),
            "freq_hz": round(fin["freq_hz"], 3),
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
