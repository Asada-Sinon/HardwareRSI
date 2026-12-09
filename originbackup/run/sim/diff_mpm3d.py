"""
End-to-end differentiable 3D MLS-MPM physics engine on NVIDIA Warp + PyTorch.

Features:
- SVD-free Smith et al. (2018) Stable Neo-Hookean 3D elasticity (polynomial in F,
  zero 1/J or log(J) singularity, inversion-safe) for smooth exact wp.Tape() autodiff.
- SIMP continuous relaxation:
    m_p = alpha_p * (rho * vol0)
    P_p = (alpha_p ** 2) * (P_elastic(F_p, E_p) + F_p @ S_act(act_p, d_p))
- Learnable 3D muscle fiber direction field d_p in S^2:
    S_act = (act_p * act_stress_scale) * (d_p @ d_p^T)
- Learnable global driving frequency omega + dual harmonics (omega + 2*omega):
    act_p(t) = ramp(t) * A_max * (1 - bone_p) * tanh(
        c1 * sin(omega*t) + s1 * cos(omega*t) + c2 * sin(2*omega*t) + s2 * cos(2*omega*t)
    )
- Isotropic C^0-continuous high-friction 3D Coulomb ground contact at y <= ground_y.
- Per-substep trajectory state buffers (zero in-place overwrites) + zero-copy PyTorch bridge.
"""

from dataclasses import dataclass
import math
from typing import Dict, List
import numpy as np
import torch
import warp as wp


@dataclass
class DiffMPMConfig3D:
    domain_x: float = 3.2
    domain_y: float = 0.8
    domain_z: float = 0.8
    nx: int = 96
    ny: int = 24
    nz: int = 24
    dt: float = 2.5e-4
    n_steps: int = 2400              # 2400 * 2.5e-4 = 0.60 s
    gravity_y: float = -9.8
    rho: float = 1.0
    nu: float = 0.3
    ground_y: float = 0.08
    ground_friction: float = 1.5     # isotropic 3D Coulomb friction mu
    damping: float = 4.0             # viscous damping (1/s)
    A_max: float = 1.0
    act_stress_scale: float = 100.0  # peak active contraction stress (expansion bounded by 0.45*mu)
    ramp_time: float = 0.05
    periodic_x: bool = False         # infinite periodic-X runway without side-wall hits
    device: str = "cuda:0"

    @property
    def dx(self) -> float:
        return self.domain_x / float(self.nx)

    @property
    def inv_dx(self) -> float:
        return float(self.nx) / self.domain_x

    @property
    def duration(self) -> float:
        return float(self.n_steps) * self.dt


class MPMSubstepState3D:
    """Particle + 3D grid arrays for one substep (never overwritten during a rollout)."""

    def __init__(self, n_particles: int, nx: int, ny: int, nz: int, device: str, requires_grad: bool):
        self.x = wp.zeros(n_particles, dtype=wp.vec3, device=device, requires_grad=requires_grad)
        self.v = wp.zeros(n_particles, dtype=wp.vec3, device=device, requires_grad=requires_grad)
        self.C = wp.zeros(n_particles, dtype=wp.mat33, device=device, requires_grad=requires_grad)
        self.F = wp.zeros(n_particles, dtype=wp.mat33, device=device, requires_grad=requires_grad)

        self.grid_m = wp.zeros((nx, ny, nz), dtype=wp.float32, device=device, requires_grad=requires_grad)
        self.grid_v_in = wp.zeros((nx, ny, nz), dtype=wp.vec3, device=device, requires_grad=requires_grad)
        self.grid_v_out = wp.zeros((nx, ny, nz), dtype=wp.vec3, device=device, requires_grad=requires_grad)

    def zero_grid(self):
        self.grid_m.zero_()
        self.grid_v_in.zero_()
        self.grid_v_out.zero_()


@wp.func
def cofactor_3d(F: wp.mat33) -> wp.mat33:
    """Cofactor matrix J * F^{-T} for 3x3 matrix F via column cross products."""
    c0 = wp.vec3(F[0, 0], F[1, 0], F[2, 0])
    c1 = wp.vec3(F[0, 1], F[1, 1], F[2, 1])
    c2 = wp.vec3(F[0, 2], F[1, 2], F[2, 2])
    r0 = wp.cross(c1, c2)
    r1 = wp.cross(c2, c0)
    r2 = wp.cross(c0, c1)
    return wp.mat33(
        r0[0], r1[0], r2[0],
        r0[1], r1[1], r2[1],
        r0[2], r1[2], r2[2],
    )


@wp.kernel
def init_deformation_gradient_3d_kernel(F: wp.array(dtype=wp.mat33)):
    p = wp.tid()
    F[p] = wp.mat33(
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    )


@wp.kernel
def p2g_diff_3d_kernel(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    C: wp.array(dtype=wp.mat33),
    F: wp.array(dtype=wp.mat33),
    alpha: wp.array(dtype=wp.float32),
    E: wp.array(dtype=wp.float32),
    bone: wp.array(dtype=wp.float32),
    fiber_dir: wp.array(dtype=wp.vec3),
    c1: wp.array(dtype=wp.float32),
    s1: wp.array(dtype=wp.float32),
    c2: wp.array(dtype=wp.float32),
    s2: wp.array(dtype=wp.float32),
    omega_arr: wp.array(dtype=wp.float32),
    grid_m: wp.array3d(dtype=wp.float32),
    grid_v_in: wp.array3d(dtype=wp.vec3),
    dx: float,
    inv_dx: float,
    dt: float,
    vol0: float,
    rho: float,
    nu: float,
    A_max: float,
    act_stress_scale: float,
    t_now: float,
    ramp: float,
    nx: int,
    ny: int,
    nz: int,
    periodic_x: int,
):
    p = wp.tid()

    xp = x[p]
    vp = v[p]
    Cp = C[p]
    Fp = F[p]
    ap = alpha[p]
    Ep = E[p]
    bp = bone[p]
    dp = fiber_dir[p]

    # Lame parameters
    mu = Ep / (2.0 * (1.0 + nu))
    lam = (Ep * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu))

    # Smith et al. (2018) Stable Neo-Hookean 1st Piola-Kirchhoff stress:
    # 100% SVD-free, polynomial in F, zero 1/J or log(J) singularity, smoothly restores J <= 0.
    J = wp.determinant(Fp)
    J_safe = wp.clamp(J, -0.5, 2.5)
    cofF = cofactor_3d(Fp)
    lam_snh = lam + mu
    P_elastic = mu * (Fp - cofF) + (lam_snh * (J_safe - 1.0)) * cofF

    # Dual-harmonic actuation with learnable omega & elliptic-stability-safe asymmetric stress:
    # Full contraction (+act_stress_scale), bounded expansion (>= -0.45 * mu) so
    # effective fiber stiffness (mu + act_stress >= 0.55 * mu > 0) can never go negative.
    w = omega_arr[0]
    wt = w * t_now
    wt2 = 2.0 * wt
    phase_val = (
        c1[p] * wp.sin(wt)
        + s1[p] * wp.cos(wt)
        + c2[p] * wp.sin(wt2)
        + s2[p] * wp.cos(wt2)
    )
    act_p = ramp * A_max * ap * (1.0 - bp) * wp.tanh(phase_val)
    act_mag = wp.sqrt(act_p * act_p + 1.0e-4)
    pos_act = 0.5 * (act_p + act_mag)
    neg_act = 0.5 * (act_p - act_mag)
    expand_scale = wp.min(act_stress_scale, 0.45 * mu)
    act_stress = pos_act * act_stress_scale + neg_act * expand_scale
    S_act = act_stress * wp.outer(dp, dp)

    # SIMP continuous relaxation
    ap2 = ap * ap
    P_total = ap2 * (P_elastic + Fp @ S_act)

    mp = ap * rho * vol0
    PFt = P_total @ wp.transpose(Fp)
    stress_factor = -dt * vol0 * 4.0 * inv_dx * inv_dx
    affine = stress_factor * PFt + mp * Cp

    # Quadratic B-spline weights
    if periodic_x != 0:
        base_x = int(wp.floor(xp[0] * inv_dx - 0.5))
    else:
        base_x = wp.clamp(int(xp[0] * inv_dx - 0.5), 0, nx - 3)
    base_y = wp.clamp(int(xp[1] * inv_dx - 0.5), 0, ny - 3)
    base_z = wp.clamp(int(xp[2] * inv_dx - 0.5), 0, nz - 3)
    fx = xp[0] * inv_dx - float(base_x)
    fy = xp[1] * inv_dx - float(base_y)
    fz = xp[2] * inv_dx - float(base_z)

    wx = wp.vec3(
        0.5 * (1.5 - fx) * (1.5 - fx),
        0.75 - (fx - 1.0) * (fx - 1.0),
        0.5 * (fx - 0.5) * (fx - 0.5),
    )
    wy = wp.vec3(
        0.5 * (1.5 - fy) * (1.5 - fy),
        0.75 - (fy - 1.0) * (fy - 1.0),
        0.5 * (fy - 0.5) * (fy - 0.5),
    )
    wz = wp.vec3(
        0.5 * (1.5 - fz) * (1.5 - fz),
        0.75 - (fz - 1.0) * (fz - 1.0),
        0.5 * (fz - 0.5) * (fz - 0.5),
    )

    for i in range(3):
        for j in range(3):
            for k in range(3):
                weight = wx[i] * wy[j] * wz[k]
                dpos = wp.vec3(
                    (float(i) - fx) * dx,
                    (float(j) - fy) * dx,
                    (float(k) - fz) * dx,
                )
                momentum = weight * (mp * vp + affine @ dpos)
                gx = base_x + i
                if periodic_x != 0:
                    gx = gx % nx
                    if gx < 0:
                        gx = gx + nx
                wp.atomic_add(grid_m, gx, base_y + j, base_z + k, weight * mp)
                wp.atomic_add(grid_v_in, gx, base_y + j, base_z + k, momentum)


@wp.kernel
def grid_op_diff_3d_kernel(
    grid_m: wp.array3d(dtype=wp.float32),
    grid_v_in: wp.array3d(dtype=wp.vec3),
    grid_v_out: wp.array3d(dtype=wp.vec3),
    dx: float,
    dt: float,
    gravity_y: float,
    ground_y: float,
    ground_friction: float,
    damping: float,
    nx: int,
    ny: int,
    nz: int,
    periodic_x: int,
):
    i, j, k = wp.tid()
    m = grid_m[i, j, k]
    if m > 1e-12:
        v0 = grid_v_in[i, j, k] / (m + 1.0e-9)
        damp_factor = wp.max(0.0, 1.0 - damping * dt)
        vx = v0[0] * damp_factor
        vy = (v0[1] + dt * gravity_y) * damp_factor
        vz = v0[2] * damp_factor

        # Isotropic C^0-continuous Coulomb friction on flat ground y <= ground_y
        y_node = float(j) * dx
        if y_node <= ground_y and vy < 0.0:
            vt_norm = wp.sqrt(vx * vx + vz * vz + 1e-12)
            fric = ground_friction * (-vy)
            if vt_norm <= fric:
                vx = 0.0
                vz = 0.0
            else:
                scale = (vt_norm - fric) / vt_norm
                vx = vx * scale
                vz = vz * scale
            vy = 0.0

        # Domain side & top walls
        if periodic_x == 0:
            if i < 2 and vx < 0.0:
                vx = 0.0
            if i > nx - 3 and vx > 0.0:
                vx = 0.0
        if j > ny - 3 and vy > 0.0:
            vy = 0.0
        if k < 2 and vz < 0.0:
            vz = 0.0
        if k > nz - 3 and vz > 0.0:
            vz = 0.0

        grid_v_out[i, j, k] = wp.vec3(vx, vy, vz)
    else:
        grid_v_out[i, j, k] = wp.vec3(0.0, 0.0, 0.0)


@wp.kernel
def g2p_diff_3d_kernel(
    x_in: wp.array(dtype=wp.vec3),
    F_in: wp.array(dtype=wp.mat33),
    grid_v_out: wp.array3d(dtype=wp.vec3),
    x_out: wp.array(dtype=wp.vec3),
    v_out: wp.array(dtype=wp.vec3),
    C_out: wp.array(dtype=wp.mat33),
    F_out: wp.array(dtype=wp.mat33),
    dx: float,
    inv_dx: float,
    dt: float,
    domain_x: float,
    domain_y: float,
    domain_z: float,
    ground_y: float,
    nx: int,
    ny: int,
    nz: int,
    periodic_x: int,
):
    p = wp.tid()
    xp = x_in[p]

    if periodic_x != 0:
        base_x = int(wp.floor(xp[0] * inv_dx - 0.5))
    else:
        base_x = wp.clamp(int(xp[0] * inv_dx - 0.5), 0, nx - 3)
    base_y = wp.clamp(int(xp[1] * inv_dx - 0.5), 0, ny - 3)
    base_z = wp.clamp(int(xp[2] * inv_dx - 0.5), 0, nz - 3)
    fx = xp[0] * inv_dx - float(base_x)
    fy = xp[1] * inv_dx - float(base_y)
    fz = xp[2] * inv_dx - float(base_z)

    wx = wp.vec3(
        0.5 * (1.5 - fx) * (1.5 - fx),
        0.75 - (fx - 1.0) * (fx - 1.0),
        0.5 * (fx - 0.5) * (fx - 0.5),
    )
    wy = wp.vec3(
        0.5 * (1.5 - fy) * (1.5 - fy),
        0.75 - (fy - 1.0) * (fy - 1.0),
        0.5 * (fy - 0.5) * (fy - 0.5),
    )
    wz = wp.vec3(
        0.5 * (1.5 - fz) * (1.5 - fz),
        0.75 - (fz - 1.0) * (fz - 1.0),
        0.5 * (fz - 0.5) * (fz - 0.5),
    )

    new_v = wp.vec3(0.0, 0.0, 0.0)
    new_C = wp.mat33(
        0.0, 0.0, 0.0,
        0.0, 0.0, 0.0,
        0.0, 0.0, 0.0,
    )
    scale = 4.0 * inv_dx * inv_dx

    for i in range(3):
        for j in range(3):
            for k in range(3):
                weight = wx[i] * wy[j] * wz[k]
                gx = base_x + i
                if periodic_x != 0:
                    gx = gx % nx
                    if gx < 0:
                        gx = gx + nx
                gv = grid_v_out[gx, base_y + j, base_z + k]
                dpos = wp.vec3(
                    (float(i) - fx) * dx,
                    (float(j) - fy) * dx,
                    (float(k) - fz) * dx,
                )
                new_v = new_v + weight * gv
                new_C = new_C + (scale * weight) * wp.outer(gv, dpos)

    margin = 1.5 * dx
    y_min = wp.max(margin, ground_y)
    new_x = xp + dt * new_v
    if periodic_x != 0:
        new_x = wp.vec3(
            wp.clamp(new_x[0], -50.0, 200.0),
            wp.clamp(new_x[1], y_min, domain_y - margin),
            wp.clamp(new_x[2], margin, domain_z - margin),
        )
    else:
        new_x = wp.vec3(
            wp.clamp(new_x[0], margin, domain_x - margin),
            wp.clamp(new_x[1], y_min, domain_y - margin),
            wp.clamp(new_x[2], margin, domain_z - margin),
        )

    I3 = wp.mat33(
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    )
    raw_F = (I3 + dt * new_C) @ F_in[p]
    new_F = wp.mat33(
        wp.clamp(raw_F[0, 0], -2.5, 2.5), wp.clamp(raw_F[0, 1], -2.5, 2.5), wp.clamp(raw_F[0, 2], -2.5, 2.5),
        wp.clamp(raw_F[1, 0], -2.5, 2.5), wp.clamp(raw_F[1, 1], -2.5, 2.5), wp.clamp(raw_F[1, 2], -2.5, 2.5),
        wp.clamp(raw_F[2, 0], -2.5, 2.5), wp.clamp(raw_F[2, 1], -2.5, 2.5), wp.clamp(raw_F[2, 2], -2.5, 2.5),
    )

    x_out[p] = new_x
    v_out[p] = new_v
    C_out[p] = new_C
    F_out[p] = new_F


class DiffMLSMPM3DSim:
    """Trajectory-buffered differentiable 3D MLS-MPM simulator."""

    def __init__(
        self,
        cfg: DiffMPMConfig3D,
        x0: np.ndarray,
        vol0: float,
        allocate_tape_states: bool = True,
        max_tape_steps: int = 0,
    ):
        self.cfg = cfg
        self.device = cfg.device
        self.n_particles = int(len(x0))
        self.vol0 = float(vol0)
        self.x0_np = np.asarray(x0, dtype=np.float32).copy()
        self.x0_wp = wp.array(self.x0_np, dtype=wp.vec3, device=self.device)

        self.t_schedule = [s * cfg.dt for s in range(cfg.n_steps)]
        if cfg.ramp_time > 0.0:
            self.ramp_schedule = [min(1.0, (s * cfg.dt) / cfg.ramp_time) for s in range(cfg.n_steps)]
        else:
            self.ramp_schedule = [1.0 for _ in range(cfg.n_steps)]

        self.tape_steps = int(max_tape_steps) if max_tape_steps > 0 else int(cfg.n_steps)
        self.states: List[MPMSubstepState3D] = []
        if allocate_tape_states:
            self.states = [
                MPMSubstepState3D(self.n_particles, cfg.nx, cfg.ny, cfg.nz, self.device, requires_grad=True)
                for _ in range(self.tape_steps + 1)
            ]
        self.fwd_a = MPMSubstepState3D(self.n_particles, cfg.nx, cfg.ny, cfg.nz, self.device, requires_grad=False)
        self.fwd_b = MPMSubstepState3D(self.n_particles, cfg.nx, cfg.ny, cfg.nz, self.device, requires_grad=False)
        self.last_v_np = np.zeros((self.n_particles, 3), dtype=np.float32)

    def _reset_initial_and_grids(self):
        s0 = self.states[0]
        wp.copy(s0.x, self.x0_wp)
        s0.v.zero_()
        s0.C.zero_()
        wp.launch(init_deformation_gradient_3d_kernel, dim=self.n_particles, inputs=[s0.F], device=self.device)
        for s in range(self.tape_steps):
            self.states[s].zero_grid()

    def _launch_substep(
        self,
        state_in: MPMSubstepState3D,
        state_out: MPMSubstepState3D,
        alpha_wp: wp.array,
        E_wp: wp.array,
        bone_wp: wp.array,
        fiber_wp: wp.array,
        c1_wp: wp.array,
        s1_wp: wp.array,
        c2_wp: wp.array,
        s2_wp: wp.array,
        omega_wp: wp.array,
        t_now: float,
        ramp: float,
    ):
        cfg = self.cfg
        wp.launch(
            p2g_diff_3d_kernel,
            dim=self.n_particles,
            inputs=[
                state_in.x,
                state_in.v,
                state_in.C,
                state_in.F,
                alpha_wp,
                E_wp,
                bone_wp,
                fiber_wp,
                c1_wp,
                s1_wp,
                c2_wp,
                s2_wp,
                omega_wp,
                state_in.grid_m,
                state_in.grid_v_in,
                cfg.dx,
                cfg.inv_dx,
                cfg.dt,
                self.vol0,
                cfg.rho,
                cfg.nu,
                cfg.A_max,
                cfg.act_stress_scale,
                t_now,
                ramp,
                cfg.nx,
                cfg.ny,
                cfg.nz,
                1 if cfg.periodic_x else 0,
            ],
            device=self.device,
        )
        wp.launch(
            grid_op_diff_3d_kernel,
            dim=(cfg.nx, cfg.ny, cfg.nz),
            inputs=[
                state_in.grid_m,
                state_in.grid_v_in,
                state_in.grid_v_out,
                cfg.dx,
                cfg.dt,
                cfg.gravity_y,
                cfg.ground_y,
                cfg.ground_friction,
                cfg.damping,
                cfg.nx,
                cfg.ny,
                cfg.nz,
                1 if cfg.periodic_x else 0,
            ],
            device=self.device,
        )
        wp.launch(
            g2p_diff_3d_kernel,
            dim=self.n_particles,
            inputs=[
                state_in.x,
                state_in.F,
                state_in.grid_v_out,
                state_out.x,
                state_out.v,
                state_out.C,
                state_out.F,
                cfg.dx,
                cfg.inv_dx,
                cfg.dt,
                cfg.domain_x,
                cfg.domain_y,
                cfg.domain_z,
                cfg.ground_y,
                cfg.nx,
                cfg.ny,
                cfg.nz,
                1 if cfg.periodic_x else 0,
            ],
            device=self.device,
        )

    def rollout_record(
        self,
        alpha_np: np.ndarray,
        E_np: np.ndarray,
        bone_np: np.ndarray,
        fiber_np: np.ndarray,
        c1_np: np.ndarray,
        s1_np: np.ndarray,
        c2_np: np.ndarray,
        s2_np: np.ndarray,
        omega_val: float,
        n_frames: int = 90,
    ) -> Dict[str, object]:
        """Fast non-differentiable 3D rollout for evaluation & video rendering."""
        cfg = self.cfg
        alpha_wp = wp.array(np.asarray(alpha_np, dtype=np.float32), dtype=wp.float32, device=self.device)
        E_wp = wp.array(np.asarray(E_np, dtype=np.float32), dtype=wp.float32, device=self.device)
        bone_wp = wp.array(np.asarray(bone_np, dtype=np.float32), dtype=wp.float32, device=self.device)
        fiber_wp = wp.array(np.asarray(fiber_np, dtype=np.float32), dtype=wp.vec3, device=self.device)
        c1_wp = wp.array(np.asarray(c1_np, dtype=np.float32), dtype=wp.float32, device=self.device)
        s1_wp = wp.array(np.asarray(s1_np, dtype=np.float32), dtype=wp.float32, device=self.device)
        c2_wp = wp.array(np.asarray(c2_np, dtype=np.float32), dtype=wp.float32, device=self.device)
        s2_wp = wp.array(np.asarray(s2_np, dtype=np.float32), dtype=wp.float32, device=self.device)
        omega_wp = wp.array(np.array([omega_val], dtype=np.float32), dtype=wp.float32, device=self.device)

        st_a = MPMSubstepState3D(self.n_particles, cfg.nx, cfg.ny, cfg.nz, self.device, requires_grad=False)
        st_b = MPMSubstepState3D(self.n_particles, cfg.nx, cfg.ny, cfg.nz, self.device, requires_grad=False)
        wp.copy(st_a.x, self.x0_wp)
        wp.launch(init_deformation_gradient_3d_kernel, dim=self.n_particles, inputs=[st_a.F], device=self.device)

        steps_per_frame = max(1, cfg.n_steps // n_frames)
        frames_x = [self.x0_np.copy()]
        frames_act = [np.zeros(self.n_particles, dtype=np.float32)]
        frames_t = [0.0]

        for step in range(cfg.n_steps):
            st_a.zero_grid()
            t_now = self.t_schedule[step]
            ramp = self.ramp_schedule[step]
            self._launch_substep(
                st_a, st_b, alpha_wp, E_wp, bone_wp, fiber_wp, c1_wp, s1_wp, c2_wp, s2_wp, omega_wp, t_now, ramp
            )
            st_a, st_b = st_b, st_a

            if (step + 1) % steps_per_frame == 0 or (step + 1) == cfg.n_steps:
                t_rec = (step + 1) * cfg.dt
                x_now = st_a.x.numpy().copy()
                wt = omega_val * t_now
                act_now = (
                    ramp
                    * cfg.A_max
                    * alpha_np
                    * (1.0 - bone_np)
                    * np.tanh(
                        c1_np * math.sin(wt)
                        + s1_np * math.cos(wt)
                        + c2_np * math.sin(2.0 * wt)
                        + s2_np * math.cos(2.0 * wt)
                    )
                ).astype(np.float32)
                frames_x.append(x_now)
                frames_act.append(act_now)
                frames_t.append(t_rec)

        return {
            "frames_x": frames_x,
            "frames_act": frames_act,
            "frames_t": frames_t,
            "x_final": st_a.x.numpy().copy(),
        }


class _DiffMPM3DAutograd(torch.autograd.Function):
    """Zero-copy PyTorch <-> Warp autograd bridge for 3D MLS-MPM returning x_T (N, 3)."""

    @staticmethod
    def forward(
        ctx,
        alpha: torch.Tensor,
        E: torch.Tensor,
        bone: torch.Tensor,
        fiber_dir: torch.Tensor,
        c1: torch.Tensor,
        s1: torch.Tensor,
        c2: torch.Tensor,
        s2: torch.Tensor,
        omega: torch.Tensor,
        sim: DiffMLSMPM3DSim,
    ) -> torch.Tensor:
        alpha_c = alpha.detach().contiguous()
        E_c = E.detach().contiguous()
        bone_c = bone.detach().contiguous()
        fiber_c = fiber_dir.detach().contiguous()
        c1_c = c1.detach().contiguous()
        s1_c = s1.detach().contiguous()
        c2_c = c2.detach().contiguous()
        s2_c = s2.detach().contiguous()
        omega_c = omega.detach().contiguous()

        alpha_wp = wp.from_torch(alpha_c, dtype=wp.float32, requires_grad=True)
        E_wp = wp.from_torch(E_c, dtype=wp.float32, requires_grad=True)
        bone_wp = wp.from_torch(bone_c, dtype=wp.float32, requires_grad=True)
        fiber_wp = wp.from_torch(fiber_c, dtype=wp.vec3, requires_grad=True)
        c1_wp = wp.from_torch(c1_c, dtype=wp.float32, requires_grad=True)
        s1_wp = wp.from_torch(s1_c, dtype=wp.float32, requires_grad=True)
        c2_wp = wp.from_torch(c2_c, dtype=wp.float32, requires_grad=True)
        s2_wp = wp.from_torch(s2_c, dtype=wp.float32, requires_grad=True)
        omega_wp = wp.from_torch(omega_c, dtype=wp.float32, requires_grad=True)

        sim._reset_initial_and_grids()

        tape = wp.Tape()
        with tape:
            for step in range(sim.cfg.n_steps):
                sim._launch_substep(
                    sim.states[step],
                    sim.states[step + 1],
                    alpha_wp,
                    E_wp,
                    bone_wp,
                    fiber_wp,
                    c1_wp,
                    s1_wp,
                    c2_wp,
                    s2_wp,
                    omega_wp,
                    sim.t_schedule[step],
                    sim.ramp_schedule[step],
                )

        final_x_wp = sim.states[sim.cfg.n_steps].x
        x_final_torch = wp.to_torch(final_x_wp).clone()

        ctx.tape = tape
        ctx.alpha_wp = alpha_wp
        ctx.E_wp = E_wp
        ctx.bone_wp = bone_wp
        ctx.fiber_wp = fiber_wp
        ctx.c1_wp = c1_wp
        ctx.s1_wp = s1_wp
        ctx.c2_wp = c2_wp
        ctx.s2_wp = s2_wp
        ctx.omega_wp = omega_wp
        ctx.final_x_wp = final_x_wp
        ctx.keep_alive = (alpha_c, E_c, bone_c, fiber_c, c1_c, s1_c, c2_c, s2_c, omega_c)

        return x_final_torch

    @staticmethod
    def backward(ctx, grad_x_final: torch.Tensor):
        grad_x_c = grad_x_final.detach().contiguous()
        grad_x_wp = wp.from_torch(grad_x_c, dtype=wp.vec3)

        tape: wp.Tape = ctx.tape
        tape.zero()
        wp.copy(ctx.final_x_wp.grad, grad_x_wp)
        tape.backward()

        grad_alpha = wp.to_torch(ctx.alpha_wp.grad).clone()
        grad_E = wp.to_torch(ctx.E_wp.grad).clone()
        grad_bone = wp.to_torch(ctx.bone_wp.grad).clone()
        grad_fiber = wp.to_torch(ctx.fiber_wp.grad).clone()
        grad_c1 = wp.to_torch(ctx.c1_wp.grad).clone()
        grad_s1 = wp.to_torch(ctx.s1_wp.grad).clone()
        grad_c2 = wp.to_torch(ctx.c2_wp.grad).clone()
        grad_s2 = wp.to_torch(ctx.s2_wp.grad).clone()
        grad_omega = wp.to_torch(ctx.omega_wp.grad).clone()

        tape.zero()
        tape.reset()

        return (
            grad_alpha,
            grad_E,
            grad_bone,
            grad_fiber,
            grad_c1,
            grad_s1,
            grad_c2,
            grad_s2,
            grad_omega,
            None,
        )


def run_diff_mpm3d(
    alpha: torch.Tensor,
    E: torch.Tensor,
    bone: torch.Tensor,
    fiber_dir: torch.Tensor,
    c1: torch.Tensor,
    s1: torch.Tensor,
    c2: torch.Tensor,
    s2: torch.Tensor,
    omega: torch.Tensor,
    sim: DiffMLSMPM3DSim,
) -> torch.Tensor:
    """Differentiable 3D MLS-MPM rollout returning final particle positions x_T (N, 3)."""
    return _DiffMPM3DAutograd.apply(alpha, E, bone, fiber_dir, c1, s1, c2, s2, omega, sim)


def _clip_and_decay_grad(arr_wp: wp.array, decay: float, max_norm: float) -> torch.Tensor:
    t = wp.to_torch(arr_wp).clone()
    if not bool(torch.isfinite(t).all().item()):
        return torch.zeros_like(t)
    t.mul_(decay)
    norm = float(torch.linalg.norm(t).item())
    if norm > max_norm:
        t.mul_(max_norm / (norm + 1e-12))
    return t


class _DiffMPM3DChunkedAutograd(torch.autograd.Function):
    """
    Memory-bounded gradient-checkpointed PyTorch <-> Warp autograd for long 3D MLS-MPM rollouts
    (e.g. 10.0 s = 40,000 substeps in < 8 GB VRAM). Returns particle positions at every chunk end:
    x_ckpts of shape (n_chunks, N, 3).
    """

    @staticmethod
    def forward(
        ctx,
        alpha: torch.Tensor,
        E: torch.Tensor,
        bone: torch.Tensor,
        fiber_dir: torch.Tensor,
        c1: torch.Tensor,
        s1: torch.Tensor,
        c2: torch.Tensor,
        s2: torch.Tensor,
        omega: torch.Tensor,
        sim: DiffMLSMPM3DSim,
        chunk_steps: int,
        carry_decay: float,
    ) -> torch.Tensor:
        alpha_c = alpha.detach().contiguous()
        E_c = E.detach().contiguous()
        bone_c = bone.detach().contiguous()
        fiber_c = fiber_dir.detach().contiguous()
        c1_c = c1.detach().contiguous()
        s1_c = s1.detach().contiguous()
        c2_c = c2.detach().contiguous()
        s2_c = s2.detach().contiguous()
        omega_c = omega.detach().contiguous()

        alpha_wp = wp.from_torch(alpha_c, dtype=wp.float32)
        E_wp = wp.from_torch(E_c, dtype=wp.float32)
        bone_wp = wp.from_torch(bone_c, dtype=wp.float32)
        fiber_wp = wp.from_torch(fiber_c, dtype=wp.vec3)
        c1_wp = wp.from_torch(c1_c, dtype=wp.float32)
        s1_wp = wp.from_torch(s1_c, dtype=wp.float32)
        c2_wp = wp.from_torch(c2_c, dtype=wp.float32)
        s2_wp = wp.from_torch(s2_c, dtype=wp.float32)
        omega_wp = wp.from_torch(omega_c, dtype=wp.float32)

        total_steps = sim.cfg.n_steps
        assert chunk_steps <= sim.tape_steps, f"chunk_steps={chunk_steps} > sim.tape_steps={sim.tape_steps}"

        st_a, st_b = sim.fwd_a, sim.fwd_b
        wp.copy(st_a.x, sim.x0_wp)
        st_a.v.zero_()
        st_a.C.zero_()
        wp.launch(init_deformation_gradient_3d_kernel, dim=sim.n_particles, inputs=[st_a.F], device=sim.device)

        # Save particle-only boundary states (x, v, C, F) before each chunk
        boundaries = []
        x_ckpts_list = []
        step = 0
        while step < total_steps:
            k_len = min(chunk_steps, total_steps - step)
            boundaries.append((
                step,
                k_len,
                wp.to_torch(st_a.x).clone(),
                wp.to_torch(st_a.v).clone(),
                wp.to_torch(st_a.C).clone(),
                wp.to_torch(st_a.F).clone(),
            ))
            for s in range(k_len):
                st_a.zero_grid()
                idx = step + s
                sim._launch_substep(
                    st_a, st_b,
                    alpha_wp, E_wp, bone_wp, fiber_wp, c1_wp, s1_wp, c2_wp, s2_wp, omega_wp,
                    sim.t_schedule[idx], sim.ramp_schedule[idx],
                )
                st_a, st_b = st_b, st_a
            x_ckpts_list.append(wp.to_torch(st_a.x).clone())
            step += k_len

        sim.last_v_np = st_a.v.numpy().copy()
        x_ckpts = torch.stack(x_ckpts_list, dim=0)

        ctx.sim = sim
        ctx.boundaries = boundaries
        ctx.carry_decay = float(carry_decay)
        ctx.params = (alpha_c, E_c, bone_c, fiber_c, c1_c, s1_c, c2_c, s2_c, omega_c)
        return x_ckpts

    @staticmethod
    def backward(ctx, grad_x_ckpts: torch.Tensor):
        sim: DiffMLSMPM3DSim = ctx.sim
        boundaries = ctx.boundaries
        carry_decay = ctx.carry_decay
        alpha_c, E_c, bone_c, fiber_c, c1_c, s1_c, c2_c, s2_c, omega_c = ctx.params
        grad_x_ckpts_c = grad_x_ckpts.detach().contiguous()

        alpha_wp = wp.from_torch(alpha_c, dtype=wp.float32, requires_grad=True)
        E_wp = wp.from_torch(E_c, dtype=wp.float32, requires_grad=True)
        bone_wp = wp.from_torch(bone_c, dtype=wp.float32, requires_grad=True)
        fiber_wp = wp.from_torch(fiber_c, dtype=wp.vec3, requires_grad=True)
        c1_wp = wp.from_torch(c1_c, dtype=wp.float32, requires_grad=True)
        s1_wp = wp.from_torch(s1_c, dtype=wp.float32, requires_grad=True)
        c2_wp = wp.from_torch(c2_c, dtype=wp.float32, requires_grad=True)
        s2_wp = wp.from_torch(s2_c, dtype=wp.float32, requires_grad=True)
        omega_wp = wp.from_torch(omega_c, dtype=wp.float32, requires_grad=True)

        acc_alpha = torch.zeros_like(alpha_c)
        acc_E = torch.zeros_like(E_c)
        acc_bone = torch.zeros_like(bone_c)
        acc_fiber = torch.zeros_like(fiber_c)
        acc_c1 = torch.zeros_like(c1_c)
        acc_s1 = torch.zeros_like(s1_c)
        acc_c2 = torch.zeros_like(c2_c)
        acc_s2 = torch.zeros_like(s2_c)
        acc_omega = torch.zeros_like(omega_c)

        carry_gx = None
        carry_gv = None
        carry_gC = None
        carry_gF = None

        for chunk_idx in range(len(boundaries) - 1, -1, -1):
            step_start, k_len, bx, bv, bC, bF = boundaries[chunk_idx]

            # Load saved boundary particle state into sim.states[0] and zero chunk grids
            s0 = sim.states[0]
            wp.copy(s0.x, wp.from_torch(bx, dtype=wp.vec3))
            wp.copy(s0.v, wp.from_torch(bv, dtype=wp.vec3))
            wp.copy(s0.C, wp.from_torch(bC, dtype=wp.mat33))
            wp.copy(s0.F, wp.from_torch(bF, dtype=wp.mat33))
            for s in range(k_len):
                sim.states[s].zero_grid()

            tape = wp.Tape()
            with tape:
                for s in range(k_len):
                    idx = step_start + s
                    sim._launch_substep(
                        sim.states[s],
                        sim.states[s + 1],
                        alpha_wp, E_wp, bone_wp, fiber_wp,
                        c1_wp, s1_wp, c2_wp, s2_wp, omega_wp,
                        sim.t_schedule[idx], sim.ramp_schedule[idx],
                    )

            tape.zero()
            # Seed end-of-chunk adjoints (loss grad at this checkpoint + carried grad from next chunk)
            gx_end = grad_x_ckpts_c[chunk_idx].contiguous()
            if carry_gx is not None:
                gx_end = (gx_end + carry_gx).contiguous()
            wp.copy(sim.states[k_len].x.grad, wp.from_torch(gx_end, dtype=wp.vec3))
            if carry_gv is not None:
                wp.copy(sim.states[k_len].v.grad, wp.from_torch(carry_gv.contiguous(), dtype=wp.vec3))
                wp.copy(sim.states[k_len].C.grad, wp.from_torch(carry_gC.contiguous(), dtype=wp.mat33))
                wp.copy(sim.states[k_len].F.grad, wp.from_torch(carry_gF.contiguous(), dtype=wp.mat33))

            tape.backward()

            # Accumulate parameter gradients (guard against any single-chunk overflow)
            ga = wp.to_torch(alpha_wp.grad)
            gE = wp.to_torch(E_wp.grad)
            gb = wp.to_torch(bone_wp.grad)
            gf = wp.to_torch(fiber_wp.grad)
            gc1 = wp.to_torch(c1_wp.grad)
            gs1 = wp.to_torch(s1_wp.grad)
            gc2 = wp.to_torch(c2_wp.grad)
            gs2 = wp.to_torch(s2_wp.grad)
            gw = wp.to_torch(omega_wp.grad)
            if (
                bool(torch.isfinite(ga).all().item())
                and bool(torch.isfinite(gE).all().item())
                and bool(torch.isfinite(gb).all().item())
                and bool(torch.isfinite(gf).all().item())
                and bool(torch.isfinite(gc1).all().item())
                and bool(torch.isfinite(gs1).all().item())
                and bool(torch.isfinite(gc2).all().item())
                and bool(torch.isfinite(gs2).all().item())
                and bool(torch.isfinite(gw).all().item())
            ):
                acc_alpha.add_(ga)
                acc_E.add_(gE)
                acc_bone.add_(gb)
                acc_fiber.add_(gf)
                acc_c1.add_(gc1)
                acc_s1.add_(gs1)
                acc_c2.add_(gc2)
                acc_s2.add_(gs2)
                acc_omega.add_(gw)

            # Carry damped & norm-capped state adjoints to previous chunk (prevents 40k-step BPTT blowup)
            if chunk_idx > 0 and carry_decay > 0.0:
                carry_gx = _clip_and_decay_grad(sim.states[0].x.grad, carry_decay, max_norm=50.0)
                carry_gv = _clip_and_decay_grad(sim.states[0].v.grad, carry_decay, max_norm=50.0)
                carry_gC = _clip_and_decay_grad(sim.states[0].C.grad, carry_decay, max_norm=50.0)
                carry_gF = _clip_and_decay_grad(sim.states[0].F.grad, carry_decay, max_norm=50.0)
            else:
                carry_gx = carry_gv = carry_gC = carry_gF = None

            tape.zero()
            tape.reset()

        return (
            acc_alpha, acc_E, acc_bone, acc_fiber,
            acc_c1, acc_s1, acc_c2, acc_s2, acc_omega,
            None, None, None,
        )


def run_diff_mpm3d_chunked(
    alpha: torch.Tensor,
    E: torch.Tensor,
    bone: torch.Tensor,
    fiber_dir: torch.Tensor,
    c1: torch.Tensor,
    s1: torch.Tensor,
    c2: torch.Tensor,
    s2: torch.Tensor,
    omega: torch.Tensor,
    sim: DiffMLSMPM3DSim,
    chunk_steps: int = 4000,
    carry_decay: float = 0.5,
) -> torch.Tensor:
    """Chunked gradient-checkpointed 3D MLS-MPM rollout returning x_ckpts (n_chunks, N, 3)."""
    return _DiffMPM3DChunkedAutograd.apply(
        alpha, E, bone, fiber_dir, c1, s1, c2, s2, omega, sim, int(chunk_steps), float(carry_decay)
    )
