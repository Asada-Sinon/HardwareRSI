"""
End-to-end differentiable 3D hardware morphology evolution on a long flat runway.

Evolves a 3D cubic embryo (solid core + low-alpha outer latent growth cells) with:
  - Sculpted 3D morphology (alpha) & bone/muscle differentiation (bone, E)
  - Learnable 3D muscle fiber direction field d_p(u, v, w) in S^2
  - Learnable global driving frequency omega + dual harmonics (omega + 2*omega)

Outputs to outputs/<out_name>/:
  1. final_motion_3views.mp4   (Front X-Y, Left Z-Y, and Top X-Z orthographic views)
  2. evolution_process.mp4     (Morphology & fiber-field evolution timelapse)
  3. training_curves.png       (Loss decrease & velocity increase curves)
"""

import os
import sys
import time
import json
import signal
import pickle
import argparse
from typing import Dict, List
import numpy as np
import torch
import warp as wp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import imageio.v2 as imageio
from scipy.ndimage import label as cc_label

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RUN_DIR = os.path.dirname(SCRIPT_DIR)
if RUN_DIR not in sys.path:
    sys.path.insert(0, RUN_DIR)

from models.morph_field_3d import build_seed_embryo_3d, NeuralMorphologyField3D
from sim.diff_mpm3d import DiffMPMConfig3D, DiffMLSMPM3DSim, run_diff_mpm3d, run_diff_mpm3d_chunked


def compute_weighted_com_3d(x: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    w = alpha[:, None]
    return (np.sum(w * x, axis=0) / (np.sum(alpha) + 1e-8)).astype(np.float32)


def keep_largest_component_3d(alpha_np: np.ndarray, cube_edge: int, thresh: float = 0.25, alpha_min: float = 0.02):
    """Suppress isolated floating voxels outside the largest 6-connected solid component."""
    mask = (alpha_np >= thresh).reshape(cube_edge, cube_edge, cube_edge)
    labeled, n_comp = cc_label(mask)
    if n_comp <= 1:
        return alpha_np.copy(), 0
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    largest_id = int(np.argmax(counts))
    disconnected = (labeled > 0) & (labeled != largest_id)
    cleaned = alpha_np.copy()
    cleaned[disconnected.ravel()] = alpha_min
    return cleaned, int(disconnected.sum())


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


def render_final_motion_3views_mp4(
    rollout: Dict[str, object],
    ground_y: float,
    domain_x: float,
    domain_y: float,
    domain_z: float,
    a_max: float,
    out_mp4: str,
    fps: int = 30,
):
    """
    Render final evolved motion in 3 orthographic views:
      - Front View (X-Y plane, side elevation along runway)
      - Left View  (Z-Y plane, cross-section)
      - Top View   (X-Z plane, plan view)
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

    alpha_np = rollout["alpha"]
    bone_np = rollout["bone"]
    solid = alpha_np >= 0.25
    a_s = alpha_np[solid]
    b_s = bone_np[solid]
    sizes = 7.0 + 11.0 * a_s

    frames_x = rollout["frames_x"]
    frames_act = rollout["frames_act"]
    frames_t = rollout["frames_t"]
    n_frames = len(frames_x)

    coms = np.array([compute_weighted_com_3d(fx, alpha_np) for fx in frames_x], dtype=np.float32)
    x0_c = float(coms[0, 0])
    max_x_reach = float(max(fx[solid, 0].max() for fx in frames_x)) if np.any(solid) else domain_x
    view_span_x = max(3.2, domain_x)
    follow_cam = max_x_reach > (view_span_x - 0.15)
    y_max_view = min(domain_y, max(0.55, float(max(fx[solid, 1].max() for fx in frames_x if np.any(solid)) + 0.10)))

    fig = plt.figure(figsize=(14.8, 7.6), dpi=110)
    fig.patch.set_facecolor(bg_color)
    gs = GridSpec(2, 2, width_ratios=[3.6, 1.05], height_ratios=[1.0, 1.0], left=0.055, right=0.96, top=0.89, bottom=0.08, wspace=0.16, hspace=0.30)

    ax_front = fig.add_subplot(gs[0, 0])  # X-Y
    ax_top = fig.add_subplot(gs[1, 0])    # X-Z
    ax_left = fig.add_subplot(gs[0, 1])   # Z-Y
    ax_info = fig.add_subplot(gs[1, 1])   # Telemetry + Colorbar

    title_txt = fig.suptitle("", color=text_color, fontsize=13.5, fontweight="bold", y=0.96)

    def setup_axes():
        # Front View (X-Y)
        ax_front.set_facecolor(panel_color)
        ax_front.set_xlim(0.0, view_span_x)
        ax_front.set_ylim(0.0, y_max_view)
        ax_front.set_aspect("equal", adjustable="box")
        ax_front.set_title("Front View (X-Y)", color=text_color, fontsize=10.5, fontweight="bold", loc="left", pad=5)
        ax_front.set_xlabel("x (m)", color=subtext_color, fontsize=8.5)
        ax_front.set_ylabel("y (m)", color=subtext_color, fontsize=8.5)
        ax_front.tick_params(colors=subtext_color, labelsize=8)
        for sp in ax_front.spines.values():
            sp.set_color(ref_color)
        ax_front.grid(True, color=grid_color, linestyle=":", linewidth=0.7)
        ax_front.axhspan(0.0, ground_y, color="#172554", alpha=0.55, zorder=1)
        ax_front.axhline(ground_y, color=ground_color, linewidth=1.6, zorder=2)
        ax_front.axvline(x0_c, color="#475569", linestyle="--", linewidth=1.0, zorder=2)

        # Top View (X-Z)
        ax_top.set_facecolor(panel_color)
        ax_top.set_xlim(0.0, view_span_x)
        ax_top.set_ylim(0.0, domain_z)
        ax_top.set_aspect("equal", adjustable="box")
        ax_top.set_title("Top View (X-Z)", color=text_color, fontsize=10.5, fontweight="bold", loc="left", pad=5)
        ax_top.set_xlabel("x (m)", color=subtext_color, fontsize=8.5)
        ax_top.set_ylabel("z (m)", color=subtext_color, fontsize=8.5)
        ax_top.tick_params(colors=subtext_color, labelsize=8)
        for sp in ax_top.spines.values():
            sp.set_color(ref_color)
        ax_top.grid(True, color=grid_color, linestyle=":", linewidth=0.7)
        ax_top.axvline(x0_c, color="#475569", linestyle="--", linewidth=1.0, zorder=2)
        ax_top.axhline(0.5 * domain_z, color="#334155", linestyle=":", linewidth=0.9, zorder=1)

        # Left View (Z-Y)
        ax_left.set_facecolor(panel_color)
        ax_left.set_xlim(0.0, domain_z)
        ax_left.set_ylim(0.0, y_max_view)
        ax_left.set_aspect("equal", adjustable="box")
        ax_left.set_title("Left View (Z-Y)", color=text_color, fontsize=10.5, fontweight="bold", loc="left", pad=5)
        ax_left.set_xlabel("z (m)", color=subtext_color, fontsize=8.5)
        ax_left.set_ylabel("y (m)", color=subtext_color, fontsize=8.5)
        ax_left.tick_params(colors=subtext_color, labelsize=8)
        for sp in ax_left.spines.values():
            sp.set_color(ref_color)
        ax_left.grid(True, color=grid_color, linestyle=":", linewidth=0.7)
        ax_left.axhspan(0.0, ground_y, color="#172554", alpha=0.55, zorder=1)
        ax_left.axhline(ground_y, color=ground_color, linewidth=1.6, zorder=2)

    setup_axes()

    # Static colorbar + telemetry box in ax_info
    ax_info.set_facecolor(panel_color)
    ax_info.set_xticks([])
    ax_info.set_yticks([])
    for sp in ax_info.spines.values():
        sp.set_color(ref_color)
    info_txt = ax_info.text(
        0.08, 0.90, "", transform=ax_info.transAxes,
        color=text_color, fontsize=9.2, family="monospace", va="top", linespacing=1.55,
    )
    sm = plt.cm.ScalarMappable(cmap=plt.get_cmap("coolwarm"), norm=Normalize(vmin=-a_max, vmax=a_max))
    sm.set_array([])
    cax = ax_info.inset_axes([0.08, 0.14, 0.84, 0.10])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_label("Muscle Act (Blue Relax <-> Red Contract)", color=subtext_color, fontsize=7.8)
    cbar.ax.tick_params(colors=subtext_color, labelsize=7.5)

    # Dynamic artists
    sc_front = ax_front.scatter([], [], s=[], edgecolors="none", zorder=4)
    sc_top = ax_top.scatter([], [], s=[], edgecolors="none", zorder=4)
    sc_left = ax_left.scatter([], [], s=[], edgecolors="none", zorder=4)

    tr_front, = ax_front.plot([], [], color=com_color, linestyle="--", linewidth=1.5, zorder=5)
    tr_top, = ax_top.plot([], [], color=com_color, linestyle="--", linewidth=1.5, zorder=5)
    tr_left, = ax_left.plot([], [], color=com_color, linestyle="--", linewidth=1.5, zorder=5)

    dot_front = ax_front.scatter([], [], color=com_color, s=28, edgecolors=bg_color, zorder=6)
    dot_top = ax_top.scatter([], [], color=com_color, s=28, edgecolors=bg_color, zorder=6)
    dot_left = ax_left.scatter([], [], color=com_color, s=28, edgecolors=bg_color, zorder=6)

    writer = imageio.get_writer(out_mp4, fps=fps, codec="libx264", quality=8, macro_block_size=1)
    try:
        frame_indices = list(range(n_frames)) + [n_frames - 1] * max(1, fps // 2)
        for f_idx in frame_indices:
            pts = frames_x[f_idx][solid]
            fact = frames_act[f_idx][solid]
            t_now = frames_t[f_idx]
            rgba = compute_particle_rgba_3d(a_s, b_s, fact, a_max=a_max)

            # Depth-sort per orthographic projection so nearer particles render on top
            ord_f = np.argsort(pts[:, 2])   # Front (X-Y): larger Z closer
            ord_t = np.argsort(pts[:, 1])   # Top   (X-Z): larger Y closer
            ord_l = np.argsort(-pts[:, 0])  # Left  (Z-Y): smaller X closer

            sc_front.set_offsets(pts[ord_f][:, [0, 1]])
            sc_front.set_color(rgba[ord_f])
            sc_front.set_sizes(sizes[ord_f])

            sc_top.set_offsets(pts[ord_t][:, [0, 2]])
            sc_top.set_color(rgba[ord_t])
            sc_top.set_sizes(sizes[ord_t])

            sc_left.set_offsets(pts[ord_l][:, [2, 1]])
            sc_left.set_color(rgba[ord_l])
            sc_left.set_sizes(sizes[ord_l])

            c_seg = coms[: f_idx + 1]
            tr_front.set_data(c_seg[:, 0], c_seg[:, 1])
            tr_top.set_data(c_seg[:, 0], c_seg[:, 2])
            tr_left.set_data(c_seg[:, 2], c_seg[:, 1])

            dot_front.set_offsets([[coms[f_idx, 0], coms[f_idx, 1]]])
            dot_top.set_offsets([[coms[f_idx, 0], coms[f_idx, 2]]])
            dot_left.set_offsets([[coms[f_idx, 2], coms[f_idx, 1]]])

            if follow_cam:
                x_lo = max(0.0, float(coms[f_idx, 0]) - 0.90)
                ax_front.set_xlim(x_lo, x_lo + view_span_x)
                ax_top.set_xlim(x_lo, x_lo + view_span_x)

            dx_now = float(coms[f_idx, 0] - coms[0, 0])
            vx_now = dx_now / max(t_now, 1e-6) if t_now > 1e-5 else 0.0
            title_txt.set_text(
                f"Final 3D Motion (3-View Projection)  |  {rollout['label']}  |  t = {t_now:.2f} s  |  Δx = {dx_now:+.3f} m"
            )
            info_txt.set_text(
                f"Time     : {t_now:6.2f} s\n"
                f"Δx       : {dx_now:+6.3f} m\n"
                f"v_x_avg  : {vx_now:+6.3f} m/s\n"
                f"Freq     : {rollout['freq_hz']:6.2f} Hz\n"
                f"Solid    : {int(solid.sum())}/{len(alpha_np)}\n"
                f"White=Bone | Color=Muscle"
            )
            writer.append_data(fig_to_rgb_array(fig))
    finally:
        writer.close()
        plt.close(fig)


def style_3d_axes(ax, xlim, zlim, ylim, ground_y: float, bg_panel="#0f172a"):
    """Map world (x, z, y) -> matplotlib 3D (X, Y, Z) so y is vertical."""
    ax.set_facecolor(bg_panel)
    ax.set_xlim(*xlim)
    ax.set_ylim(*zlim)
    ax.set_zlim(*ylim)
    ax.set_box_aspect((xlim[1] - xlim[0], zlim[1] - zlim[0], ylim[1] - ylim[0]))
    ax.view_init(elev=24, azim=-60)

    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((0.06, 0.09, 0.16, 0.95))
        axis.pane.set_edgecolor("#1e293b")
        axis._axinfo["grid"]["color"] = (0.18, 0.24, 0.35, 0.45)

    gx = np.linspace(xlim[0], xlim[1], 7)
    gz = np.linspace(zlim[0], zlim[1], 7)
    GX, GZ = np.meshgrid(gx, gz)
    GY = np.full_like(GX, ground_y)
    ax.plot_wireframe(GX, GZ, GY, color="#38bdf8", alpha=0.22, linewidth=0.7)

    ax.tick_params(colors="#94a3b8", labelsize=7.5, pad=1)
    ax.set_xlabel("x (m)", color="#94a3b8", fontsize=8.5, labelpad=4)
    ax.set_ylabel("z (m)", color="#94a3b8", fontsize=8.5, labelpad=2)
    ax.set_zlabel("y (m)", color="#94a3b8", fontsize=8.5, labelpad=2)


def draw_cube_wireframe(ax, x0: np.ndarray):
    """Draw faint wireframe of the full latent embryo cube."""
    xmin, xmax = float(x0[:, 0].min()), float(x0[:, 0].max())
    ymin, ymax = float(x0[:, 1].min()), float(x0[:, 1].max())
    zmin, zmax = float(x0[:, 2].min()), float(x0[:, 2].max())
    corners = [
        (xmin, zmin, ymin), (xmax, zmin, ymin), (xmax, zmax, ymin), (xmin, zmax, ymin),
        (xmin, zmin, ymax), (xmax, zmin, ymax), (xmax, zmax, ymax), (xmin, zmax, ymax),
    ]
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    for a, b in edges:
        ax.plot(
            [corners[a][0], corners[b][0]],
            [corners[a][1], corners[b][1]],
            [corners[a][2], corners[b][2]],
            color="#475569", linestyle=":", linewidth=0.8, alpha=0.6,
        )


def render_evolution_process_mp4(
    snapshots: List[Dict[str, object]],
    x0: np.ndarray,
    ground_y: float,
    out_mp4: str,
    fps: int = 8,
):
    """Render 3D morphology sculpting (left) and learned 3D fiber field (right) over epochs."""
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    bg_color = "#0b1120"
    text_color = "#f1f5f9"
    subtext_color = "#94a3b8"

    xlim = (float(x0[:, 0].min()) - 0.03, float(x0[:, 0].max()) + 0.03)
    ylim = (ground_y - 0.01, float(x0[:, 1].max()) + 0.04)
    zlim = (float(x0[:, 2].min()) - 0.03, float(x0[:, 2].max()) + 0.03)

    fig = plt.figure(figsize=(12.2, 5.6), dpi=110)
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

            mean_bone = float(b_s.mean()) if len(b_s) > 0 else 0.0
            title_txt.set_text(f"3D Hardware Evolution Process — Epoch {ep}")
            sub_txt.set_text(
                f"v_x_avg={vx:+.4f} m/s  |  freq={f_hz:.2f} Hz  |  mean(α)={alpha_np.mean():.3f}  |  Solid={int(solid.sum())}/{len(alpha_np)}  |  bone={mean_bone:.2f}"
            )

            # Left: 3D morphology & bone/muscle inside latent cube
            ax_m.cla()
            style_3d_axes(ax_m, xlim, zlim, ylim, ground_y)
            draw_cube_wireframe(ax_m, x0)
            if len(pts) > 0:
                bone_rgb = np.array([0.96, 0.98, 1.0], dtype=np.float32)[None, :]
                musc_rgb = np.array([0.95, 0.38, 0.26], dtype=np.float32)[None, :]
                rgb_m = b_s[:, None] * bone_rgb + (1.0 - b_s[:, None]) * musc_rgb
                op_m = 0.35 + 0.65 * np.clip(a_s, 0.0, 1.0)
                rgba_m = np.concatenate([rgb_m, op_m[:, None]], axis=-1)
                ax_m.scatter(pts[:, 0], pts[:, 2], pts[:, 1], c=rgba_m, s=10.0 + 16.0 * a_s, depthshade=True)
            ax_m.set_title("Morphology & Tissue (White=Bone, Coral=Muscle)", color=text_color, fontsize=9.8, pad=4)

            # Right: 3D muscle fiber direction vectors (subsampled)
            ax_f.cla()
            style_3d_axes(ax_f, xlim, zlim, ylim, ground_y)
            draw_cube_wireframe(ax_f, x0)
            if len(pts) > 0:
                stride = max(1, len(pts) // 240)
                p_sub = pts[::stride]
                f_sub = f_s[::stride]
                colors = tilt_cmap(np.clip(np.abs(f_sub[:, 1]), 0.0, 1.0))
                ax_f.scatter(p_sub[:, 0], p_sub[:, 2], p_sub[:, 1], c=colors, s=10, alpha=0.85, depthshade=False)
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


def plot_training_curves_3d(history: Dict[str, List[float]], out_png: str):
    """Plot Loss decrease and Velocity increase curves."""
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    epochs = np.arange(len(history["v_x_avg"]))

    bg_color = "#0b1120"
    panel_color = "#0f172a"
    grid_color = "#1e293b"
    text_color = "#f1f5f9"
    subtext_color = "#94a3b8"

    fig, (ax_loss, ax_vel) = plt.subplots(1, 2, figsize=(12.6, 4.8), dpi=130)
    fig.patch.set_facecolor(bg_color)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.84, bottom=0.14, wspace=0.22)
    fig.suptitle(
        "3D Differentiable Hardware Evolution — Loss & Velocity Curves",
        color=text_color,
        fontsize=13,
        fontweight="bold",
        y=0.95,
    )

    for ax, title, ylabel in [
        (ax_loss, "Total Objective Loss", "Loss"),
        (ax_vel, "Average Forward Velocity (v_x_avg)", "v_x_avg (m/s)"),
    ]:
        ax.set_facecolor(panel_color)
        ax.grid(True, color=grid_color, linestyle="--", linewidth=0.7, alpha=0.8)
        ax.set_title(title, color=text_color, fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("Epoch", color=subtext_color, fontsize=9.5)
        ax.set_ylabel(ylabel, color=subtext_color, fontsize=9.5)
        ax.tick_params(colors=subtext_color, labelsize=8.5)
        for spine in ax.spines.values():
            spine.set_color("#334155")

    ax_loss.plot(epochs, history["loss_total"], color="#f43f5e", linewidth=2.2, label="Total Loss")
    ax_loss.plot(epochs, history["loss_speed"], color="#fbbf24", linewidth=1.4, linestyle="--", label="-v_x_avg")
    ax_loss.legend(facecolor=bg_color, edgecolor="#334155", labelcolor=text_color, fontsize=9)

    ax_vel.plot(epochs, history["v_x_avg"], color="#38bdf8", linewidth=2.2, label="v_x_avg (m/s)")
    ax_vel.axhline(0.0, color="#475569", linestyle=":", linewidth=1.0)
    ax_vel.legend(facecolor=bg_color, edgecolor="#334155", labelcolor=text_color, fontsize=9)

    fig.savefig(out_png, facecolor=bg_color, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train 3D differentiable soft-body locomotion morphology.")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--n-steps", type=int, default=2400, help="Substeps per training rollout (2400 * 2.5e-4 = 0.60s)")
    parser.add_argument("--eval-steps", type=int, default=6000, help="Longer rollout steps for final 3-view MP4 (1.50s)")
    parser.add_argument("--dt", type=float, default=2.5e-4)
    parser.add_argument("--cube-edge", type=int, default=16, help="Particles per edge of cubic embryo (16^3 = 4096)")
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--freq-lr", type=float, default=1.0e-2)
    parser.add_argument("--grad-clip", type=float, default=0.5)
    parser.add_argument("--damping", type=float, default=5.0)
    parser.add_argument("--target-ratio", type=float, default=0.30)
    parser.add_argument("--w-vol", type=float, default=2.5)
    parser.add_argument("--w-bin", type=float, default=0.16)
    parser.add_argument("--w-act", type=float, default=0.003)
    parser.add_argument("--w-coh", type=float, default=8.0, help="Anti-detachment cohesion penalty weight")
    parser.add_argument("--coh-tol", type=float, default=0.08, help="Free stretch margin (m) before cohesion penalty")
    parser.add_argument("--w-tv", type=float, default=0.08, help="3D morphology spatial smoothness (TV) weight")
    parser.add_argument("--act-stress-scale", type=float, default=100.0, help="Peak active contraction stress")
    parser.add_argument("--chunk-steps", type=int, default=0, help="Chunk size for gradient-checkpointed long rollouts (0=single tape)")
    parser.add_argument("--carry-decay", type=float, default=0.5, help="Adjoint decay across chunk boundaries in chunked BPTT")
    parser.add_argument("--periodic-x", action="store_true", help="Enable infinite periodic-X runway")
    parser.add_argument("--w-vel", type=float, default=1.0, help="Weight on average/segment forward velocity in loss")
    parser.add_argument("--w-dist", type=float, default=0.0, help="Weight on total forward distance delta_x(T) in loss")
    parser.add_argument("--out-name", type=str, default="exp_3d_cube_500ep")
    parser.add_argument("--resume", type=str, default="", help="Path to checkpoint_latest.pkl to resume training")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    wp.init()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = os.path.join(RUN_DIR, "outputs", args.out_name)
    os.makedirs(out_dir, exist_ok=True)

    use_periodic_x = bool(args.periodic_x) or (args.n_steps * args.dt > 2.0)
    use_chunked = (args.chunk_steps > 0) or (args.n_steps > 4000)
    chunk_steps = args.chunk_steps if args.chunk_steps > 0 else (4000 if use_chunked else args.n_steps)
    # Periodic-X uses nx=48 (domain_x=1.6m tile = 6x robot width) with identical dx=1/30 for 2x less VRAM & faster grid ops
    nx_grid = 48 if use_periodic_x else 96
    dom_x = 1.6 if use_periodic_x else 3.2

    cfg = DiffMPMConfig3D(
        domain_x=dom_x,
        domain_y=0.8,
        domain_z=0.8,
        nx=nx_grid,
        ny=24,
        nz=24,
        dt=args.dt,
        n_steps=args.n_steps,
        gravity_y=-9.8,
        rho=1.0,
        nu=0.3,
        ground_y=0.08,
        ground_friction=1.5,
        damping=args.damping,
        A_max=1.0,
        act_stress_scale=args.act_stress_scale,
        ramp_time=0.05,
        periodic_x=use_periodic_x,
        device=args.device,
    )

    x0, uvw_np, vol0 = build_seed_embryo_3d(
        nx=cfg.nx, ny=cfg.ny, nz=cfg.nz,
        domain_x=cfg.domain_x, domain_y=cfg.domain_y, domain_z=cfg.domain_z,
        cube_edge_particles=args.cube_edge,
    )
    sim = DiffMLSMPM3DSim(
        cfg, x0, vol0,
        allocate_tape_states=True,
        max_tape_steps=(chunk_steps if use_chunked else cfg.n_steps),
    )
    uvw_t = torch.tensor(uvw_np, dtype=torch.float32, device=args.device)
    x0_t = torch.tensor(x0, dtype=torch.float32, device=args.device)
    x0_x_t = x0_t[:, 0]
    x0_center_t = x0_t.mean(dim=0, keepdim=True)
    r0_t = torch.linalg.norm(x0_t - x0_center_t, dim=-1)
    detach_thresh = float(r0_t.max().item()) + 0.15

    model = NeuralMorphologyField3D(
        num_freqs=3,
        hidden_dim=96,
        alpha_min=0.02,
        E_soft=250.0,
        E_bone=1250.0,
        core_alpha_bias=1.1,
        outer_alpha_bias=-1.8,
        core_radius=0.55,
        core_sharpness=8.0,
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
    print(f"3D Cube Seed : {args.cube_edge}^3 = {sim.n_particles} particles | Grid {cfg.nx}x{cfg.ny}x{cfg.nz} (dx={cfg.dx:.5f})")
    print(f"Domain       : {cfg.domain_x} x {cfg.domain_y} x {cfg.domain_z} m | Ground y={cfg.ground_y}")
    print(f"Simulation   : {cfg.n_steps} substeps x dt={cfg.dt:.1e} = {cfg.duration:.2f} s | Eval = {args.eval_steps * cfg.dt:.2f} s")
    print(f"Training     : {args.epochs} epochs | lr={args.lr}, freq_lr={args.freq_lr} | target_alpha={args.target_ratio}")
    print("=" * 94)

    history: Dict[str, List[float]] = {
        "v_x_avg": [],
        "delta_x": [],
        "loss_total": [],
        "loss_speed": [],
        "mean_alpha": [],
        "freq_hz": [],
        "grad_norm": [],
    }

    saved_traits: Dict[str, Dict[str, object]] = {}
    best_vx = -1e9
    timelapse_snapshots: List[Dict[str, object]] = []
    snap_interval = max(1, args.epochs // 60)

    nan_count = 0
    clip_count = 0
    good_checkpoints = [{k: v.detach().clone() for k, v in model.state_dict().items()}]
    consec_nan = 0
    min_lr_floor = args.lr * 0.10
    min_freq_lr_floor = args.freq_lr * 0.10
    t_train_start = time.perf_counter()

    stop_requested = {"flag": False, "sig": None}

    def _handle_stop(signum, _frame):
        stop_requested["flag"] = True
        stop_requested["sig"] = signum
        print(f"\n[INFO] Received signal {signum}; finishing current epoch and rendering outputs...", flush=True)

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    start_epoch = 0
    if args.resume and os.path.isfile(args.resume):
        ck = pickle.load(open(args.resume, "rb"))
        if "model_state_dict" in ck:
            model.load_state_dict(ck["model_state_dict"])
            if "optimizer_state_dict" in ck:
                optimizer.load_state_dict(ck["optimizer_state_dict"])
            if "scheduler_state_dict" in ck:
                scheduler.load_state_dict(ck["scheduler_state_dict"])
            start_epoch = int(ck.get("epoch", 0)) + 1
            history = ck.get("history", history)
            saved_traits = ck.get("saved_traits", saved_traits)
            timelapse_snapshots = ck.get("timelapse_snapshots", timelapse_snapshots)
            nan_count = int(ck.get("nan_count", 0))
            clip_count = int(ck.get("clip_count", 0))
            if "best" in saved_traits:
                best_vx = float(saved_traits["best"]["v_x_avg"])
            good_checkpoints = [{k: v.detach().clone() for k, v in model.state_dict().items()}]
            print(f"[INFO] Resumed from {args.resume} at epoch {start_epoch} (best_vx={best_vx:+.4f})", flush=True)

    stopped_early = False
    last_epoch = start_epoch
    for epoch in range(start_epoch, args.epochs + 1):
        last_epoch = epoch
        t_ep = time.perf_counter()
        optimizer.zero_grad()

        alpha, bone, E, fiber_dir, c1, s1, c2, s2, omega, freq_hz = model(uvw_t)
        denom = alpha.sum() + 1e-8
        com_x_0 = (alpha * x0_x_t).sum() / denom

        if use_chunked:
            x_ckpts = run_diff_mpm3d_chunked(
                alpha, E, bone, fiber_dir, c1, s1, c2, s2, omega, sim,
                chunk_steps=chunk_steps, carry_decay=args.carry_decay,
            )
            x_T = x_ckpts[-1]
            com_x_ckpts = (alpha[None, :] * x_ckpts[:, :, 0]).sum(dim=-1) / denom
            com_x_prev = torch.cat([com_x_0.unsqueeze(0), com_x_ckpts[:-1]], dim=0)
            seg_dt = cfg.duration / float(x_ckpts.shape[0])
            v_segs = (com_x_ckpts - com_x_prev) / seg_dt
            delta_com_x = com_x_ckpts[-1] - com_x_0
            v_x_avg = delta_com_x / cfg.duration
            # Multi-checkpoint cohesion loss across every 1s checkpoint (prevents landing tear)
            com_ckpts = (alpha[None, :, None] * x_ckpts).sum(dim=1, keepdim=True) / denom
            r_ckpts = torch.sqrt(((x_ckpts - com_ckpts) ** 2).sum(dim=-1) + 1e-8)
            excess = torch.relu(r_ckpts - r0_t[None, :] - args.coh_tol)
            loss_coh = args.w_coh * ((alpha[None, :] * (excess ** 2)).sum(dim=-1) / denom).mean()
            loss_speed = -args.w_vel * v_segs.mean() - args.w_dist * delta_com_x
        else:
            x_T = run_diff_mpm3d(alpha, E, bone, fiber_dir, c1, s1, c2, s2, omega, sim)
            x_ckpts = x_T.unsqueeze(0)
            delta_com_x = (alpha * (x_T[:, 0] - x0_x_t)).sum() / denom
            v_x_avg = delta_com_x / cfg.duration
            com_T = (alpha[:, None] * x_T).sum(dim=0, keepdim=True) / denom
            r_T = torch.sqrt(((x_T - com_T) ** 2).sum(dim=-1) + 1e-8)
            excess = torch.relu(r_T - r0_t - args.coh_tol)
            loss_coh = args.w_coh * ((alpha * (excess ** 2)).sum() / denom)
            loss_speed = -args.w_vel * v_x_avg - args.w_dist * delta_com_x

        # 3D spatial smoothness (TV) on alpha cube to prevent isolated floating voxels
        k_edge = args.cube_edge
        a_grid = alpha.view(k_edge, k_edge, k_edge)
        loss_tv = args.w_tv * (
            (a_grid[1:, :, :] - a_grid[:-1, :, :]).pow(2).mean()
            + (a_grid[:, 1:, :] - a_grid[:, :-1, :]).pow(2).mean()
            + (a_grid[:, :, 1:] - a_grid[:, :, :-1]).pow(2).mean()
        )
        loss_vol = args.w_vol * (alpha.mean() - args.target_ratio) ** 2
        bin_start = int(0.18 * args.epochs)
        bin_span = max(1, int(0.55 * args.epochs))
        bin_ramp = min(1.0, max(0.0, (epoch - bin_start) / float(bin_span)))
        loss_bin = (args.w_bin * bin_ramp) * (alpha * (1.0 - alpha)).mean()
        loss_act = args.w_act * (alpha * (c1 * c1 + s1 * s1 + c2 * c2 + s2 * s2)).mean()
        loss = loss_speed + loss_vol + loss_bin + loss_act + loss_coh + loss_tv

        if not (bool(torch.isfinite(loss).item()) and bool(torch.isfinite(x_T).all().item())):
            nan_count += 1
            consec_nan += 1
            rollback_idx = -2 if (consec_nan >= 2 and len(good_checkpoints) >= 2) else -1
            model.load_state_dict(good_checkpoints[rollback_idx])
            optimizer.zero_grad()
            optimizer.state.clear()
            print(f"[WARN] Non-finite forward at epoch {epoch}! Rolled back.")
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

        # Physical sanity telemetry (detach count across all checkpoints & final speed)
        solid = alpha_np >= 0.25
        x_ckpts_np = x_ckpts.detach().cpu().numpy()
        v_T_np = sim.last_v_np if use_chunked else sim.states[-1].v.numpy()
        max_speed = float(np.linalg.norm(v_T_np, axis=1).max())
        detached_cnt = 0
        if np.any(solid):
            for ck_x in x_ckpts_np:
                com_sol = compute_weighted_com_3d(ck_x[solid], alpha_np[solid])
                dist_sol = np.linalg.norm(ck_x[solid] - com_sol[None, :], axis=1)
                detached_cnt = max(detached_cnt, int((dist_sol > detach_thresh).sum()))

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

        grads_ok = True
        if epoch < args.epochs:
            loss.backward()
            grads_ok = all((p.grad is None) or bool(torch.isfinite(p.grad).all().item()) for p in model.parameters())
            if not grads_ok:
                nan_count += 1
                consec_nan += 1
                optimizer.zero_grad()
                rollback_idx = -2 if (consec_nan >= 2 and len(good_checkpoints) >= 2) else -1
                model.load_state_dict(good_checkpoints[rollback_idx])
                optimizer.state.clear()
                floors = [min_lr_floor, min_freq_lr_floor]
                for idx_pg, pg in enumerate(optimizer.param_groups):
                    pg["lr"] = max(floors[idx_pg], pg["lr"] * 0.8)
                    scheduler.base_lrs[idx_pg] = max(floors[idx_pg], scheduler.base_lrs[idx_pg] * 0.8)
                scheduler.eta_min = max(min_lr_floor * 0.5, scheduler.eta_min * 0.8)
                grad_norm_val = history["grad_norm"][-1] if history["grad_norm"] else 1.0
                print(f"[WARN] Non-finite gradient at epoch {epoch}! Rolled back (depth={-rollback_idx}) & damped lr.")
            else:
                consec_nan = 0
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
                grad_norm_val = float(gn.item())
                if grad_norm_val < 50.0 and detached_cnt == 0 and max_speed < 25.0:
                    good_checkpoints.append({k: v.detach().clone() for k, v in model.state_dict().items()})
                    if len(good_checkpoints) > 3:
                        good_checkpoints.pop(0)
                if grad_norm_val > args.grad_clip:
                    clip_count += 1
                optimizer.step()
                scheduler.step()
        else:
            grad_norm_val = history["grad_norm"][-1] if history["grad_norm"] else 0.0

        # Gate best-model saving strictly on finite gradients & physically intact rollout
        physically_intact = grads_ok and (detached_cnt == 0) and (max_speed < 25.0)
        if epoch == 0:
            saved_traits["epoch0"] = make_pack("Epoch 0 (Seed Cube)")
        if epoch >= 10 and physically_intact and vx_val > best_vx:
            best_vx = vx_val
            saved_traits["best"] = make_pack(f"Epoch {epoch} (Best Evolved)")
        if epoch == args.epochs:
            saved_traits["final"] = make_pack(f"Epoch {args.epochs} (Final Evolved)")

        if epoch % snap_interval == 0 or epoch == args.epochs:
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

        history["v_x_avg"].append(vx_val)
        history["delta_x"].append(dx_val)
        history["loss_total"].append(float(loss.item()))
        history["loss_speed"].append(float(loss_speed.item()))
        history["mean_alpha"].append(float(alpha_np.mean()))
        history["freq_hz"].append(freq_val)
        history["grad_norm"].append(grad_norm_val)

        ep_time = time.perf_counter() - t_ep
        if epoch % 10 == 0 or epoch == args.epochs or stop_requested["flag"]:
            bone_m = float(bone_np[solid].mean()) if np.any(solid) else 0.0
            print(
                f"Ep {epoch:3d}/{args.epochs} | v_x={vx_val:+.4f} m/s | Δx={dx_val:+.4f} m | f={freq_val:.2f} Hz "
                f"| loss={loss.item():+.4f} (coh={loss_coh.item():.4f}) | α={alpha_np.mean():.3f} "
                f"(sol={solid.mean():.2f}, bone={bone_m:.2f}) | det={detached_cnt} | vmax={max_speed:.2f} "
                f"| ||g||={grad_norm_val:.2f} | {ep_time:.2f}s"
            )

        if epoch > 0 and epoch % 100 == 0 and not stop_requested["flag"]:
            ckpt_tmp = os.path.join(out_dir, "checkpoint_latest.pkl.tmp")
            ckpt_dst = os.path.join(out_dir, "checkpoint_latest.pkl")
            with open(ckpt_tmp, "wb") as fp:
                pickle.dump(
                    {
                        "epoch": epoch,
                        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "saved_traits": saved_traits,
                        "latest": make_pack(f"Epoch {epoch} (Checkpoint)"),
                        "history": history,
                        "timelapse_snapshots": timelapse_snapshots,
                        "x0": x0,
                        "vol0": vol0,
                        "cfg": cfg,
                        "args": dict(vars(args)),
                        "nan_count": nan_count,
                        "clip_count": clip_count,
                        "train_elapsed": time.perf_counter() - t_train_start,
                    },
                    fp,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            os.replace(ckpt_tmp, ckpt_dst)

        if stop_requested["flag"]:
            stopped_early = True
            saved_traits["final"] = make_pack(f"Epoch {epoch} (Stopped Evolved)")
            if not timelapse_snapshots or timelapse_snapshots[-1]["epoch"] != epoch:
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
            ckpt_tmp = os.path.join(out_dir, "checkpoint_latest.pkl.tmp")
            ckpt_dst = os.path.join(out_dir, "checkpoint_latest.pkl")
            with open(ckpt_tmp, "wb") as fp:
                pickle.dump(
                    {
                        "epoch": epoch,
                        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "saved_traits": saved_traits,
                        "latest": make_pack(f"Epoch {epoch} (Stopped Evolved)"),
                        "history": history,
                        "timelapse_snapshots": timelapse_snapshots,
                        "x0": x0,
                        "vol0": vol0,
                        "cfg": cfg,
                        "args": dict(vars(args)),
                        "nan_count": nan_count,
                        "clip_count": clip_count,
                        "train_elapsed": time.perf_counter() - t_train_start,
                    },
                    fp,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            os.replace(ckpt_tmp, ckpt_dst)
            print(f"[INFO] Graceful stop at epoch {epoch}. Saved resume checkpoint & proceeding to visualization.", flush=True)
            break

    train_elapsed = time.perf_counter() - t_train_start
    print("=" * 94)
    print(f"3D Training completed in {train_elapsed:.1f} s | NaNs={nan_count} | Grad clips={clip_count}/{args.epochs}")

    # 1) Loss & velocity curves
    out_png = os.path.join(out_dir, "training_curves.png")
    plot_training_curves_3d(history, out_png)
    print(f"Saved: {out_png}")

    # 2) Final evolved motion (Front / Left / Top 3-view MP4)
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
        periodic_x=cfg.periodic_x,
        device=cfg.device,
    )
    eval_sim = DiffMLSMPM3DSim(eval_cfg, x0, vol0, allocate_tape_states=False)
    n_vis_frames = min(300, max(90, int(round(30.0 * eval_cfg.duration))))

    final_key = "best" if ("best" in saved_traits and saved_traits["best"]["v_x_avg"] > saved_traits["final"]["v_x_avg"] * 1.05) else "final"
    tr_final = dict(saved_traits[final_key])
    alpha_clean, n_removed_islands = keep_largest_component_3d(
        tr_final["alpha"], cube_edge=args.cube_edge, thresh=0.25, alpha_min=model.alpha_min
    )
    if n_removed_islands > 0:
        print(f"Cleaned {n_removed_islands} disconnected voxel(s) outside largest connected component before eval.")
    tr_final["alpha"] = alpha_clean
    rec_final = eval_sim.rollout_record(
        tr_final["alpha"], tr_final["E"], tr_final["bone"], tr_final["fiber_dir"],
        tr_final["c1"], tr_final["s1"], tr_final["c2"], tr_final["s2"], tr_final["omega"],
        n_frames=n_vis_frames,
    )
    rec_final.update(tr_final)
    eval_dx = float(compute_weighted_com_3d(rec_final["x_final"], tr_final["alpha"])[0] - compute_weighted_com_3d(x0, tr_final["alpha"])[0])
    rec_final["eval_delta_x"] = eval_dx
    rec_final["eval_v_x_avg"] = eval_dx / eval_cfg.duration

    out_3view_mp4 = os.path.join(out_dir, "final_motion_3views.mp4")
    render_final_motion_3views_mp4(
        rollout=rec_final,
        ground_y=cfg.ground_y,
        domain_x=cfg.domain_x,
        domain_y=cfg.domain_y,
        domain_z=cfg.domain_z,
        a_max=cfg.A_max,
        out_mp4=out_3view_mp4,
        fps=30,
    )
    print(f"Saved: {out_3view_mp4} ({os.path.getsize(out_3view_mp4) / 1024:.1f} KB)")

    # 3) Evolution process timelapse MP4
    out_evo_mp4 = os.path.join(out_dir, "evolution_process.mp4")
    render_evolution_process_mp4(
        snapshots=timelapse_snapshots,
        x0=x0,
        ground_y=cfg.ground_y,
        out_mp4=out_evo_mp4,
        fps=8,
    )
    print(f"Saved: {out_evo_mp4} ({os.path.getsize(out_evo_mp4) / 1024:.1f} KB)")
    print(f"Visualization elapsed: {time.perf_counter() - t_vis:.1f} s")

    ep0 = saved_traits["epoch0"]
    best = saved_traits.get("best", saved_traits["final"])
    fin = saved_traits["final"]
    summary = {
        "train_elapsed_s": round(train_elapsed, 2),
        "nan_count": nan_count,
        "clip_count": clip_count,
        "epochs": args.epochs,
        "particles": int(sim.n_particles),
        "grid": [cfg.nx, cfg.ny, cfg.nz],
        "domain": [cfg.domain_x, cfg.domain_y, cfg.domain_z],
        "epoch0": {
            "delta_x": round(ep0["delta_x"], 5),
            "v_x_avg": round(ep0["v_x_avg"], 5),
            "mean_alpha": round(float(ep0["alpha"].mean()), 4),
            "solid_count": int((ep0["alpha"] >= 0.25).sum()),
        },
        "best": {
            "epoch": int(best["epoch"]),
            "delta_x": round(best["delta_x"], 5),
            "v_x_avg": round(best["v_x_avg"], 5),
            "mean_alpha": round(float(best["alpha"].mean()), 4),
            "solid_count": int((best["alpha"] >= 0.25).sum()),
            "freq_hz": round(best["freq_hz"], 3),
        },
        "final": {
            "delta_x": round(fin["delta_x"], 5),
            "v_x_avg": round(fin["v_x_avg"], 5),
            "mean_alpha": round(float(fin["alpha"].mean()), 4),
            "solid_count": int((fin["alpha"] >= 0.25).sum()),
            "freq_hz": round(fin["freq_hz"], 3),
        },
        "eval_long_rollout": {
            "label": rec_final["label"],
            "eval_delta_x": round(eval_dx, 5),
            "eval_v_x_avg": round(rec_final["eval_v_x_avg"], 5),
        },
        "outputs": [out_3view_mp4, out_evo_mp4, out_png],
    }
    print("SUMMARY_JSON:", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
