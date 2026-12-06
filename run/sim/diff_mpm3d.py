"""
End-to-end differentiable 3D MLS-MPM physics engine on NVIDIA Warp + PyTorch.

Features:
- SVD-free smooth 3D Neo-Hookean elasticity using cofactor(F) and clamped det(F)
  for 100% smooth, exact wp.Tape() reverse-mode differentiation.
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
    act_stress_scale: float = 135.0  # peak active muscle stress
    ramp_time: float = 0.05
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

    # SVD-free 3D Neo-Hookean 1st Piola-Kirchhoff stress with safe det(F) protection
    J = wp.determinant(Fp)
    J_safe = wp.max(J, 0.2)
    cofF = cofactor_3d(Fp)
    FinvT = cofF * (1.0 / J_safe)
    P_elastic = mu * (Fp - FinvT) + (lam * wp.log(J_safe)) * FinvT

    # Dual-harmonic actuation with learnable omega
    w = omega_arr[0]
    wt = w * t_now
    wt2 = 2.0 * wt
    phase_val = (
        c1[p] * wp.sin(wt)
        + s1[p] * wp.cos(wt)
        + c2[p] * wp.sin(wt2)
        + s2[p] * wp.cos(wt2)
    )
    act_p = ramp * A_max * (1.0 - bp) * wp.tanh(phase_val)
    act_stress = act_p * act_stress_scale
    S_act = act_stress * wp.outer(dp, dp)

    # SIMP continuous relaxation
    ap2 = ap * ap
    P_total = ap2 * (P_elastic + Fp @ S_act)

    mp = ap * rho * vol0
    PFt = P_total @ wp.transpose(Fp)
    stress_factor = -dt * vol0 * 4.0 * inv_dx * inv_dx
    affine = stress_factor * PFt + mp * Cp

    # Quadratic B-spline weights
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
                wp.atomic_add(grid_m, base_x + i, base_y + j, base_z + k, weight * mp)
                wp.atomic_add(grid_v_in, base_x + i, base_y + j, base_z + k, momentum)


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
):
    i, j, k = wp.tid()
    m = grid_m[i, j, k]
    if m > 1e-10:
        v0 = grid_v_in[i, j, k] / m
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
    nx: int,
    ny: int,
    nz: int,
):
    p = wp.tid()
    xp = x_in[p]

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
                gv = grid_v_out[base_x + i, base_y + j, base_z + k]
                dpos = wp.vec3(
                    (float(i) - fx) * dx,
                    (float(j) - fy) * dx,
                    (float(k) - fz) * dx,
                )
                new_v = new_v + weight * gv
                new_C = new_C + (scale * weight) * wp.outer(gv, dpos)

    margin = 1.5 * dx
    new_x = xp + dt * new_v
    new_x = wp.vec3(
        wp.clamp(new_x[0], margin, domain_x - margin),
        wp.clamp(new_x[1], margin, domain_y - margin),
        wp.clamp(new_x[2], margin, domain_z - margin),
    )

    I3 = wp.mat33(
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    )
    new_F = (I3 + dt * new_C) @ F_in[p]

    x_out[p] = new_x
    v_out[p] = new_v
    C_out[p] = new_C
    F_out[p] = new_F


class DiffMLSMPM3DSim:
    """Trajectory-buffered differentiable 3D MLS-MPM simulator."""

    def __init__(self, cfg: DiffMPMConfig3D, x0: np.ndarray, vol0: float, allocate_tape_states: bool = True):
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

        self.states: List[MPMSubstepState3D] = []
        if allocate_tape_states:
            self.states = [
                MPMSubstepState3D(self.n_particles, cfg.nx, cfg.ny, cfg.nz, self.device, requires_grad=True)
                for _ in range(cfg.n_steps + 1)
            ]

    def _reset_initial_and_grids(self):
        s0 = self.states[0]
        wp.copy(s0.x, self.x0_wp)
        s0.v.zero_()
        s0.C.zero_()
        wp.launch(init_deformation_gradient_3d_kernel, dim=self.n_particles, inputs=[s0.F], device=self.device)
        for s in range(self.cfg.n_steps):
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
                cfg.nx,
                cfg.ny,
                cfg.nz,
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
