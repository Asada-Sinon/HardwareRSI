"""
Minimal 2D differentiable-friendly MLS-MPM soft muscle crawler scene
with headless matplotlib + imageio MP4/GIF export.
"""

import os
import sys
import math
import time
import argparse
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import imageio.v2 as imageio

import warp as wp

# Ensure test root is on sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from sim.mpm2d import MPMConfig2D, MPMMaterials2D, MLSMPM2D


def build_arch_crawler(
    dx: float,
    x_min: float = 0.15,
    x_max: float = 0.39,
    y_min: float = 0.10,
    y_max: float = 0.20,
    notch_x_min: float = 0.22,
    notch_x_max: float = 0.32,
    notch_y_max: float = 0.14,
    bone_y_min: float = 0.162,
    E_bone: float = 1200.0,
    E_muscle: float = 300.0,
    nu_val: float = 0.3,
    particles_per_cell_1d: int = 4,
    fiber_angle_deg: float = 0.0,
):
    """
    Build a 2D 'bone-on-top, muscle-on-bottom' arch/biped soft crawler.
    Returns (x0, alpha, E, nu, act_group, fiber_dir, vol0).
    """
    spacing = dx / float(particles_per_cell_1d)
    vol0 = spacing * spacing

    xs = np.arange(x_min + 0.5 * spacing, x_max, spacing, dtype=np.float32)
    ys = np.arange(y_min + 0.5 * spacing, y_max, spacing, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    pts = np.stack([gx.ravel(), gy.ravel()], axis=-1)

    # Carve out bottom middle arch notch to create rear & front soft feet
    in_notch = (
        (pts[:, 0] > notch_x_min)
        & (pts[:, 0] < notch_x_max)
        & (pts[:, 1] < notch_y_max)
    )
    pts = pts[~in_notch]

    n = len(pts)
    alpha = np.ones(n, dtype=np.float32)
    E = np.full(n, E_muscle, dtype=np.float32)
    nu = np.full(n, nu_val, dtype=np.float32)
    act_group = np.zeros(n, dtype=np.int32)
    fiber_dir = np.zeros((n, 2), dtype=np.float32)
    fiber_dir[:, 0] = 1.0  # default horizontal fiber

    x_mid = 0.5 * (x_min + x_max)
    is_bone = pts[:, 1] >= bone_y_min
    is_rear_muscle = (~is_bone) & (pts[:, 0] < x_mid)
    is_front_muscle = (~is_bone) & (pts[:, 0] >= x_mid)

    E[is_bone] = E_bone
    act_group[is_bone] = 0

    act_group[is_rear_muscle] = 1
    act_group[is_front_muscle] = 2

    rad = math.radians(fiber_angle_deg)
    # Rear muscle fiber angled by +rad, front muscle fiber angled by -rad (or both horizontal if 0)
    fiber_dir[is_rear_muscle] = [math.cos(rad), math.sin(rad)]
    fiber_dir[is_front_muscle] = [math.cos(-rad), math.sin(-rad)]

    return pts, alpha, E, nu, act_group, fiber_dir, vol0


def render_animation(
    frames_x: list,
    frames_act: list,
    frames_t: list,
    com_history: np.ndarray,
    act_group: np.ndarray,
    ground_y: float,
    amp: float,
    out_mp4: str,
    out_gif: str,
    fps: int = 30,
):
    """Render dark-theme HD animation to MP4 and GIF using matplotlib Agg + imageio."""
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)

    is_bone = act_group == 0
    is_muscle = act_group > 0
    x0_com = float(com_history[0, 0])

    # Dark scientific palette
    bg_color = "#0b1120"
    panel_color = "#0f172a"
    grid_color = "#1e293b"
    ref_color = "#334155"
    ground_color = "#38bdf8"
    text_color = "#f1f5f9"
    subtext_color = "#94a3b8"
    bone_color = "#e2e8f0"
    com_color = "#fbbf24"

    cmap = plt.get_cmap("coolwarm")
    norm = Normalize(vmin=-max(amp, 1e-3), vmax=max(amp, 1e-3))

    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=120)
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(panel_color)

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 0.5)
    ax.set_aspect("equal", adjustable="box")

    # Vertical reference lines every 0.1
    for x_ref in np.arange(0.1, 1.0, 0.1):
        ax.axvline(x_ref, color=ref_color, linestyle=":", linewidth=0.9, zorder=1)
    # Subtle horizontal lines
    for y_ref in np.arange(0.1, 0.5, 0.1):
        ax.axhline(y_ref, color=grid_color, linestyle=":", linewidth=0.7, zorder=1)

    # Ground fill and line
    ax.axhspan(0.0, ground_y, color="#172554", alpha=0.45, zorder=1)
    ax.axhline(ground_y, color=ground_color, linewidth=2.0, zorder=2)
    ax.text(
        0.985,
        ground_y - 0.018,
        f"Ground (y = {ground_y:.2f}, high friction)",
        color=ground_color,
        fontsize=8.5,
        ha="right",
        va="top",
        alpha=0.9,
    )

    # Axes styling
    ax.set_xticks(np.round(np.arange(0.0, 1.01, 0.1), 1))
    ax.set_yticks(np.round(np.arange(0.0, 0.51, 0.1), 1))
    ax.tick_params(colors=subtext_color, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.set_xlabel("x (m)", color=subtext_color, fontsize=10)
    ax.set_ylabel("y (m)", color=subtext_color, fontsize=10)
    ax.set_title(
        "2D Differentiable MLS-MPM Soft Muscle Crawler (NVIDIA Warp GPU)",
        color=text_color,
        fontsize=12,
        fontweight="bold",
        pad=10,
    )

    # CoM trajectory line & marker
    (traj_line,) = ax.plot([], [], linestyle="--", color=com_color, linewidth=1.8, alpha=0.9, zorder=5)
    (com_dot,) = ax.plot([], [], marker="o", color=com_color, markersize=5.5, markeredgecolor="#0b1120", markeredgewidth=0.8, zorder=6)

    # Particle scatters
    x_init = frames_x[0]
    act_init = frames_act[0]
    sc_muscle = ax.scatter(
        x_init[is_muscle, 0],
        x_init[is_muscle, 1],
        c=act_init[is_muscle],
        cmap=cmap,
        norm=norm,
        s=14,
        edgecolors="none",
        zorder=3,
    )
    sc_bone = ax.scatter(
        x_init[is_bone, 0],
        x_init[is_bone, 1],
        color=bone_color,
        s=15,
        edgecolors="#94a3b8",
        linewidths=0.25,
        zorder=4,
    )

    # Colorbar for muscle activation
    cbar = fig.colorbar(sc_muscle, ax=ax, fraction=0.026, pad=0.02)
    cbar.set_label("Muscle Activation a(t)  [Blue: Relax ↔ Red: Contract]", color=subtext_color, fontsize=8.5)
    cbar.ax.tick_params(colors=subtext_color, labelsize=8)
    cbar.outline.set_edgecolor("#334155")

    # Legend
    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=bone_color, markeredgecolor="#94a3b8", markersize=6, label="Bone (E=1200)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#ef4444", markersize=6, label="Muscle Contract (a>0)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#3b82f6", markersize=6, label="Muscle Relax (a<0)"),
        Line2D([0], [0], color=com_color, linestyle="--", linewidth=1.8, label="CoM Trajectory"),
    ]
    leg = ax.legend(
        handles=legend_handles,
        loc="upper right",
        frameon=True,
        facecolor="#0f172a",
        edgecolor="#334155",
        fontsize=8,
        labelcolor=text_color,
    )
    leg.set_zorder(7)

    # HUD text
    hud = ax.text(
        0.015,
        0.95,
        "",
        transform=ax.transAxes,
        color=text_color,
        fontsize=9.5,
        family="monospace",
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor="#334155", alpha=0.88),
        zorder=8,
    )

    fig.tight_layout()

    n_frames = len(frames_x)
    images = []

    for idx in range(n_frames):
        xp = frames_x[idx]
        actp = frames_act[idx]
        t_cur = frames_t[idx]
        dx_com = float(com_history[idx, 0]) - x0_com

        sc_muscle.set_offsets(xp[is_muscle])
        sc_muscle.set_array(actp[is_muscle])
        sc_bone.set_offsets(xp[is_bone])

        traj_line.set_data(com_history[: idx + 1, 0], com_history[: idx + 1, 1])
        com_dot.set_data([com_history[idx, 0]], [com_history[idx, 1]])

        hud.set_text(
            f"Frame: {idx + 1:03d}/{n_frames:03d}  |  Time: {t_cur:5.2f} s  |  Δx: {dx_com:+.4f}"
        )

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        rgb = buf[:, :, :3].copy()
        images.append(rgb)

    plt.close(fig)

    # Write MP4 (H.264)
    imageio.mimsave(out_mp4, images, fps=fps, codec="libx264", quality=8, macro_block_size=1)
    # Write GIF (every 2nd frame or full fps=20 for compact smooth playback)
    gif_step = 1 if n_frames <= 120 else 2
    imageio.mimsave(out_gif, images[::gif_step], fps=max(15, fps // gif_step), loop=0)


def run_simulation(
    duration: float = 2.7,
    n_frames: int = 108,
    dt: float = 1.5e-4,
    amp: float = 0.80,
    freq_hz: float = 2.5,
    phase_diff: float = 0.5 * math.pi,
    fiber_angle_deg: float = 15.0,
    act_strength_ratio: float = 0.45,
    render: bool = True,
    device: str = "cuda:0",
):
    wp.init()
    cfg = MPMConfig2D(
        domain_x=1.0,
        domain_y=0.5,
        nx=64,
        ny=32,
        dt=dt,
        gravity_y=-9.8,
        rho=1.0,
        ground_y=0.08,
        sticky_ground=True,
        damping=1.0,
        act_strength_ratio=act_strength_ratio,
        device=device,
    )

    x0, alpha, E, nu, act_group, fiber_dir, vol0 = build_arch_crawler(
        dx=cfg.dx,
        fiber_angle_deg=fiber_angle_deg,
    )
    mat = MPMMaterials2D(
        alpha=alpha,
        E=E,
        nu=nu,
        act_group=act_group,
        fiber_dir=fiber_dir,
        vol0=vol0,
        rho=cfg.rho,
        device=device,
        requires_grad=False,
    )
    solver = MLSMPM2D(cfg, mat)

    state_a = solver.create_state(x0=x0, requires_grad=False)
    state_b = solver.create_state(x0=x0, requires_grad=False)
    actuation = wp.zeros(mat.n_particles, dtype=wp.float32, device=device)
    group_signals_cpu = wp.zeros(3, dtype=wp.float32, device="cpu")
    group_signals_host = group_signals_cpu.numpy()
    group_signals_dev = wp.zeros(3, dtype=wp.float32, device=device)

    total_steps = int(round(duration / dt))
    substeps_per_frame = max(1, total_steps // n_frames)
    total_steps = substeps_per_frame * n_frames
    actual_duration = total_steps * dt
    omega = 2.0 * math.pi * freq_hz

    # Warm up JIT kernels before timing
    solver.compute_actuation(group_signals_dev, actuation)
    solver.substep(state_a, state_b, actuation)
    wp.synchronize()

    # Reset state cleanly after warmup
    state_a = solver.create_state(x0=x0, requires_grad=False)
    state_b = solver.create_state(x0=x0, requires_grad=False)

    frames_x = []
    frames_act = []
    frames_t = []
    com_list = []

    has_nan = False
    t_sim = 0.0

    # Record initial frame (t = 0)
    x_np = state_a.x.numpy()
    frames_x.append(x_np.copy())
    frames_act.append(np.zeros(mat.n_particles, dtype=np.float32))
    frames_t.append(0.0)
    com_list.append(x_np.mean(axis=0))

    t0_wall = time.perf_counter()
    for frame in range(n_frames):
        for _ in range(substeps_per_frame):
            # Smooth ramp-in over first 0.08s so creature lands gently before full actuation
            ramp = min(1.0, t_sim / 0.08)
            a_rear = ramp * amp * math.sin(omega * t_sim)
            a_front = ramp * amp * math.sin(omega * t_sim + phase_diff)
            group_signals_host[0] = 0.0
            group_signals_host[1] = a_rear
            group_signals_host[2] = a_front
            wp.copy(group_signals_dev, group_signals_cpu)

            solver.compute_actuation(group_signals_dev, actuation)
            solver.substep(state_a, state_b, actuation)
            state_a, state_b = state_b, state_a
            t_sim += dt

        x_np = state_a.x.numpy()
        act_np = actuation.numpy()
        if not np.all(np.isfinite(x_np)):
            has_nan = True
            print(f"[ERROR] NaN/Inf detected at frame {frame + 1}, t={t_sim:.4f}s!")
            break

        frames_x.append(x_np.copy())
        frames_act.append(act_np.copy())
        frames_t.append(t_sim)
        com_list.append(x_np.mean(axis=0))

    wp.synchronize()
    sim_elapsed = time.perf_counter() - t0_wall

    com_history = np.asarray(com_list, dtype=np.float32)
    x_init_com = float(com_history[0, 0])
    x_final_com = float(com_history[-1, 0])
    delta_x = x_final_com - x_init_com

    print("=" * 64)
    print(f"Device            : {device} ({wp.get_device(device).name})")
    print(f"Particles         : {mat.n_particles} (bone={int((act_group == 0).sum())}, rear={int((act_group == 1).sum())}, front={int((act_group == 2).sum())})")
    print(f"Grid              : {cfg.nx} x {cfg.ny} (dx={cfg.dx:.6f}), dt={cfg.dt:.1e}")
    print(f"Sim Duration      : {actual_duration:.3f} s ({total_steps} substeps, {n_frames} frames, {substeps_per_frame} substeps/frame)")
    print(f"Sim Wall Time     : {sim_elapsed:.3f} s ({total_steps / max(sim_elapsed, 1e-6):.1f} substeps/s)")
    print(f"NaN Detected      : {has_nan}")
    print(f"Initial CoM x     : {x_init_com:.5f}")
    print(f"Final CoM x       : {x_final_com:.5f}")
    print(f"Total Δx          : {delta_x:+.5f}")
    print("=" * 64)

    if render and not has_nan:
        out_mp4 = os.path.join(PROJECT_DIR, "outputs", "scene01_crawler.mp4")
        out_gif = os.path.join(PROJECT_DIR, "outputs", "scene01_crawler.gif")
        t0_ren = time.perf_counter()
        render_animation(
            frames_x=frames_x,
            frames_act=frames_act,
            frames_t=frames_t,
            com_history=com_history,
            act_group=act_group,
            ground_y=cfg.ground_y,
            amp=amp,
            out_mp4=out_mp4,
            out_gif=out_gif,
            fps=30,
        )
        ren_elapsed = time.perf_counter() - t0_ren
        print(f"Render Wall Time  : {ren_elapsed:.2f} s")
        print(f"Saved MP4         : {out_mp4} ({os.path.getsize(out_mp4) / 1024:.1f} KB)")
        print(f"Saved GIF         : {out_gif} ({os.path.getsize(out_gif) / 1024:.1f} KB)")

    return delta_x, has_nan, sim_elapsed


def main():
    parser = argparse.ArgumentParser(description="2D MLS-MPM Soft Muscle Crawler Demo")
    parser.add_argument("--duration", type=float, default=2.7)
    parser.add_argument("--frames", type=int, default=108)
    parser.add_argument("--dt", type=float, default=1.5e-4)
    parser.add_argument("--amp", type=float, default=0.80)
    parser.add_argument("--freq", type=float, default=2.5)
    parser.add_argument("--phase", type=float, default=0.5 * math.pi)
    parser.add_argument("--fiber-angle", type=float, default=15.0)
    parser.add_argument("--act-ratio", type=float, default=0.45)
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    run_simulation(
        duration=args.duration,
        n_frames=args.frames,
        dt=args.dt,
        amp=args.amp,
        freq_hz=args.freq,
        phase_diff=args.phase,
        fiber_angle_deg=args.fiber_angle,
        act_strength_ratio=args.act_ratio,
        render=not args.no_render,
        device=args.device,
    )


if __name__ == "__main__":
    main()
