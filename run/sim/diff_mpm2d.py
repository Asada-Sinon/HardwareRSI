"""
End-to-end differentiable 2D MLS-MPM physics engine on NVIDIA Warp + PyTorch.

Design highlights:
- SIMP continuous relaxation:
    m_p = alpha_p * (rho * vol0)
    P_p = (alpha_p ** 2) * (P_elastic(F_p, E_p) + F_p @ S_act(act_p))
- Fixed Corotated elastic constitutive model with exact closed-form 2D polar
  decomposition (no SVD, no division by det(F), smooth & wp.Tape()-exact).
- Harmonic muscle actuation computed directly in P2G:
    act_p(t) = ramp(t) * A_max * (1 - bone_p) * tanh(c_p * sin(omega * t) + s_p * cos(omega * t))
- Per-substep trajectory state buffers (zero in-place overwrites) for exact
  wp.Tape() reverse-mode differentiation.
- Zero-copy PyTorch <-> Warp autograd bridge via torch.autograd.Function.
"""

from dataclasses import dataclass
import math
from typing import Dict, List, Tuple
import numpy as np
import torch
import warp as wp


@dataclass
class DiffMPMConfig2D:
    domain_x: float = 1.0
    domain_y: float = 0.5
    nx: int = 64
    ny: int = 32
    dt: float = 2.5e-4
    n_steps: int = 3600              # 3600 * 2.5e-4 = 0.90 s
    gravity_y: float = -9.8
    rho: float = 1.0
    nu: float = 0.3
    ground_y: float = 0.08
    ground_friction: float = 1.5     # high-friction Coulomb mu (continuous across lift-off vn=0)
    sticky_ground: bool = False      # False => continuous Coulomb friction (differentiable!)
    damping: float = 1.5             # viscous damping (1/s) for smooth forward & adjoint
    A_max: float = 1.0               # max dimensionless actuation amplitude
    act_stress_scale: float = 140.0  # peak active muscle stress (Pa-equivalent)
    freq_hz: float = 2.5             # harmonic driving frequency (Hz)
    ramp_time: float = 0.05          # smooth actuation ramp-in duration (s)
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

    @property
    def omega(self) -> float:
        return 2.0 * math.pi * self.freq_hz


class MPMSubstepState:
    """Particle + grid arrays for one substep (never overwritten during a rollout)."""

    def __init__(self, n_particles: int, nx: int, ny: int, device: str, requires_grad: bool):
        self.x = wp.zeros(n_particles, dtype=wp.vec2, device=device, requires_grad=requires_grad)
        self.v = wp.zeros(n_particles, dtype=wp.vec2, device=device, requires_grad=requires_grad)
        self.C = wp.zeros(n_particles, dtype=wp.mat22, device=device, requires_grad=requires_grad)
        self.F = wp.zeros(n_particles, dtype=wp.mat22, device=device, requires_grad=requires_grad)

        self.grid_m = wp.zeros((nx, ny), dtype=wp.float32, device=device, requires_grad=requires_grad)
        self.grid_v_in = wp.zeros((nx, ny), dtype=wp.vec2, device=device, requires_grad=requires_grad)
        self.grid_v_out = wp.zeros((nx, ny), dtype=wp.vec2, device=device, requires_grad=requires_grad)

    def zero_grid(self):
        self.grid_m.zero_()
        self.grid_v_in.zero_()
        self.grid_v_out.zero_()


@wp.func
def polar_rotation_2d(F: wp.mat22) -> wp.mat22:
    """Exact closed-form 2D polar decomposition rotation R (smooth & differentiable)."""
    a = F[0, 0] + F[1, 1]
    b = F[1, 0] - F[0, 1]
    r = wp.sqrt(a * a + b * b + 1e-12)
    c = a / r
    s = b / r
    return wp.mat22(c, -s, s, c)


@wp.func
def cofactor_2d(F: wp.mat22) -> wp.mat22:
    """Cofactor matrix J * F^{-T} for 2x2 matrix F."""
    return wp.mat22(F[1, 1], -F[1, 0], -F[0, 1], F[0, 0])


@wp.kernel
def init_deformation_gradient_kernel(F: wp.array(dtype=wp.mat22)):
    p = wp.tid()
    F[p] = wp.mat22(1.0, 0.0, 0.0, 1.0)


@wp.kernel
def p2g_diff_kernel(
    x: wp.array(dtype=wp.vec2),
    v: wp.array(dtype=wp.vec2),
    C: wp.array(dtype=wp.mat22),
    F: wp.array(dtype=wp.mat22),
    alpha: wp.array(dtype=wp.float32),
    E: wp.array(dtype=wp.float32),
    bone: wp.array(dtype=wp.float32),
    c_p: wp.array(dtype=wp.float32),
    s_p: wp.array(dtype=wp.float32),
    grid_m: wp.array2d(dtype=wp.float32),
    grid_v_in: wp.array2d(dtype=wp.vec2),
    dx: float,
    inv_dx: float,
    dt: float,
    vol0: float,
    rho: float,
    nu: float,
    A_max: float,
    act_stress_scale: float,
    sin_wt: float,
    cos_wt: float,
    ramp: float,
    nx: int,
    ny: int,
):
    p = wp.tid()

    xp = x[p]
    vp = v[p]
    Cp = C[p]
    Fp = F[p]
    ap = alpha[p]
    Ep = E[p]
    bp = bone[p]
    cp = c_p[p]
    sp = s_p[p]

    # Lame parameters
    mu = Ep / (2.0 * (1.0 + nu))
    lam = (Ep * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu))

    # Fixed Corotated elastic 1st Piola-Kirchhoff stress
    R = polar_rotation_2d(Fp)
    J = Fp[0, 0] * Fp[1, 1] - Fp[0, 1] * Fp[1, 0]
    cofF = cofactor_2d(Fp)
    P_elastic = (2.0 * mu) * (Fp - R) + (lam * (J - 1.0)) * cofF

    # Harmonic muscle actuation (bone cannot contract strongly; muscle contracts along x)
    phase_val = cp * sin_wt + sp * cos_wt
    act_p = ramp * A_max * (1.0 - bp) * wp.tanh(phase_val)
    act_stress = act_p * act_stress_scale
    S_act = wp.mat22(act_stress, 0.0, 0.0, 0.0)

    # SIMP continuous relaxation: m_p = alpha * m0, P_p = alpha^2 * (P_elastic + F @ S_act)
    ap2 = ap * ap
    P_total = ap2 * (P_elastic + Fp @ S_act)

    mp = ap * rho * vol0
    PFt = P_total @ wp.transpose(Fp)
    stress_factor = -dt * vol0 * 4.0 * inv_dx * inv_dx
    affine = stress_factor * PFt + mp * Cp

    # Quadratic B-spline weights
    base_x = wp.clamp(int(xp[0] * inv_dx - 0.5), 0, nx - 3)
    base_y = wp.clamp(int(xp[1] * inv_dx - 0.5), 0, ny - 3)
    fx = xp[0] * inv_dx - float(base_x)
    fy = xp[1] * inv_dx - float(base_y)

    wx0 = 0.5 * (1.5 - fx) * (1.5 - fx)
    wx1 = 0.75 - (fx - 1.0) * (fx - 1.0)
    wx2 = 0.5 * (fx - 0.5) * (fx - 0.5)

    wy0 = 0.5 * (1.5 - fy) * (1.5 - fy)
    wy1 = 0.75 - (fy - 1.0) * (fy - 1.0)
    wy2 = 0.5 * (fy - 0.5) * (fy - 0.5)

    wx = wp.vec3(wx0, wx1, wx2)
    wy = wp.vec3(wy0, wy1, wy2)

    for i in range(3):
        for j in range(3):
            w = wx[i] * wy[j]
            dpos = wp.vec2((float(i) - fx) * dx, (float(j) - fy) * dx)
            momentum = w * (mp * vp + affine @ dpos)
            wp.atomic_add(grid_m, base_x + i, base_y + j, w * mp)
            wp.atomic_add(grid_v_in, base_x + i, base_y + j, momentum)


@wp.kernel
def grid_op_diff_kernel(
    grid_m: wp.array2d(dtype=wp.float32),
    grid_v_in: wp.array2d(dtype=wp.vec2),
    grid_v_out: wp.array2d(dtype=wp.vec2),
    dx: float,
    dt: float,
    gravity_y: float,
    ground_y: float,
    ground_friction: float,
    sticky_ground: int,
    damping: float,
    nx: int,
    ny: int,
):
    i, j = wp.tid()
    m = grid_m[i, j]
    if m > 1e-9:
        v0 = grid_v_in[i, j] / m
        damp_factor = wp.max(0.0, 1.0 - damping * dt)
        vx = v0[0] * damp_factor
        vy = (v0[1] + dt * gravity_y) * damp_factor

        # High-friction flat ground at y <= ground_y
        y_node = float(j) * dx
        if y_node <= ground_y and vy < 0.0:
            if sticky_ground != 0:
                vx = 0.0
                vy = 0.0
            else:
                # Continuous Coulomb friction: as vy -> 0-, fric -> 0, so vx is C^0 continuous
                abs_vt = wp.abs(vx)
                fric = ground_friction * (-vy)
                if abs_vt <= fric:
                    vx = 0.0
                else:
                    if vx > 0.0:
                        vx = vx - fric
                    else:
                        vx = vx + fric
                vy = 0.0

        # Domain side & top boundaries
        if i < 2 and vx < 0.0:
            vx = 0.0
        if i > nx - 3 and vx > 0.0:
            vx = 0.0
        if j > ny - 3 and vy > 0.0:
            vy = 0.0

        grid_v_out[i, j] = wp.vec2(vx, vy)
    else:
        grid_v_out[i, j] = wp.vec2(0.0, 0.0)


@wp.kernel
def g2p_diff_kernel(
    x_in: wp.array(dtype=wp.vec2),
    F_in: wp.array(dtype=wp.mat22),
    grid_v_out: wp.array2d(dtype=wp.vec2),
    x_out: wp.array(dtype=wp.vec2),
    v_out: wp.array(dtype=wp.vec2),
    C_out: wp.array(dtype=wp.mat22),
    F_out: wp.array(dtype=wp.mat22),
    dx: float,
    inv_dx: float,
    dt: float,
    domain_x: float,
    domain_y: float,
    nx: int,
    ny: int,
):
    p = wp.tid()
    xp = x_in[p]

    base_x = wp.clamp(int(xp[0] * inv_dx - 0.5), 0, nx - 3)
    base_y = wp.clamp(int(xp[1] * inv_dx - 0.5), 0, ny - 3)
    fx = xp[0] * inv_dx - float(base_x)
    fy = xp[1] * inv_dx - float(base_y)

    wx0 = 0.5 * (1.5 - fx) * (1.5 - fx)
    wx1 = 0.75 - (fx - 1.0) * (fx - 1.0)
    wx2 = 0.5 * (fx - 0.5) * (fx - 0.5)

    wy0 = 0.5 * (1.5 - fy) * (1.5 - fy)
    wy1 = 0.75 - (fy - 1.0) * (fy - 1.0)
    wy2 = 0.5 * (fy - 0.5) * (fy - 0.5)

    wx = wp.vec3(wx0, wx1, wx2)
    wy = wp.vec3(wy0, wy1, wy2)

    new_v = wp.vec2(0.0, 0.0)
    new_C = wp.mat22(0.0, 0.0, 0.0, 0.0)
    scale = 4.0 * inv_dx * inv_dx

    for i in range(3):
        for j in range(3):
            w = wx[i] * wy[j]
            gv = grid_v_out[base_x + i, base_y + j]
            dpos = wp.vec2((float(i) - fx) * dx, (float(j) - fy) * dx)
            new_v = new_v + w * gv
            new_C = new_C + (scale * w) * wp.outer(gv, dpos)

    margin = 1.5 * dx
    new_x = xp + dt * new_v
    new_x = wp.vec2(
        wp.clamp(new_x[0], margin, domain_x - margin),
        wp.clamp(new_x[1], margin, domain_y - margin),
    )

    I2 = wp.mat22(1.0, 0.0, 0.0, 1.0)
    new_F = (I2 + dt * new_C) @ F_in[p]

    x_out[p] = new_x
    v_out[p] = new_v
    C_out[p] = new_C
    F_out[p] = new_F


class DiffMLSMPM2DSim:
    """
    Trajectory-buffered differentiable 2D MLS-MPM simulator.
    Pre-allocates (n_steps + 1) states so wp.Tape() backward is exact with zero
    in-place state overwrites.
    """

    def __init__(self, cfg: DiffMPMConfig2D, x0: np.ndarray, vol0: float):
        self.cfg = cfg
        self.device = cfg.device
        self.n_particles = int(len(x0))
        self.vol0 = float(vol0)
        self.x0_np = np.asarray(x0, dtype=np.float32).copy()
        self.x0_wp = wp.array(self.x0_np, dtype=wp.vec2, device=self.device)

        # Precompute trigonometric schedule on host
        self.sin_schedule = [math.sin(cfg.omega * (s * cfg.dt)) for s in range(cfg.n_steps)]
        self.cos_schedule = [math.cos(cfg.omega * (s * cfg.dt)) for s in range(cfg.n_steps)]
        if cfg.ramp_time > 0.0:
            self.ramp_schedule = [min(1.0, (s * cfg.dt) / cfg.ramp_time) for s in range(cfg.n_steps)]
        else:
            self.ramp_schedule = [1.0 for _ in range(cfg.n_steps)]

        # Pre-allocate full differentiable trajectory states
        self.states: List[MPMSubstepState] = [
            MPMSubstepState(self.n_particles, cfg.nx, cfg.ny, self.device, requires_grad=True)
            for _ in range(cfg.n_steps + 1)
        ]

    def _reset_initial_and_grids(self):
        # Reset step 0 state
        s0 = self.states[0]
        wp.copy(s0.x, self.x0_wp)
        s0.v.zero_()
        s0.C.zero_()
        wp.launch(init_deformation_gradient_kernel, dim=self.n_particles, inputs=[s0.F], device=self.device)
        # Zero all grid buffers before recording tape
        for s in range(self.cfg.n_steps):
            self.states[s].zero_grid()

    def _launch_substep(
        self,
        state_in: MPMSubstepState,
        state_out: MPMSubstepState,
        alpha_wp: wp.array,
        E_wp: wp.array,
        bone_wp: wp.array,
        c_wp: wp.array,
        s_wp: wp.array,
        sin_wt: float,
        cos_wt: float,
        ramp: float,
    ):
        cfg = self.cfg
        wp.launch(
            p2g_diff_kernel,
            dim=self.n_particles,
            inputs=[
                state_in.x,
                state_in.v,
                state_in.C,
                state_in.F,
                alpha_wp,
                E_wp,
                bone_wp,
                c_wp,
                s_wp,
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
                sin_wt,
                cos_wt,
                ramp,
                cfg.nx,
                cfg.ny,
            ],
            device=self.device,
        )
        wp.launch(
            grid_op_diff_kernel,
            dim=(cfg.nx, cfg.ny),
            inputs=[
                state_in.grid_m,
                state_in.grid_v_in,
                state_in.grid_v_out,
                cfg.dx,
                cfg.dt,
                cfg.gravity_y,
                cfg.ground_y,
                cfg.ground_friction,
                1 if cfg.sticky_ground else 0,
                cfg.damping,
                cfg.nx,
                cfg.ny,
            ],
            device=self.device,
        )
        wp.launch(
            g2p_diff_kernel,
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
                cfg.nx,
                cfg.ny,
            ],
            device=self.device,
        )

    def rollout_record(
        self,
        alpha_np: np.ndarray,
        E_np: np.ndarray,
        bone_np: np.ndarray,
        c_np: np.ndarray,
        s_np: np.ndarray,
        n_frames: int = 90,
    ) -> Dict[str, object]:
        """
        Non-differentiable fast forward rollout for visualization & evaluation.
        Uses 2 ping-pong states (no tape) and records particle positions + activations.
        """
        cfg = self.cfg
        alpha_wp = wp.array(np.asarray(alpha_np, dtype=np.float32), dtype=wp.float32, device=self.device)
        E_wp = wp.array(np.asarray(E_np, dtype=wp.float32), dtype=wp.float32, device=self.device)
        bone_wp = wp.array(np.asarray(bone_np, dtype=wp.float32), dtype=wp.float32, device=self.device)
        c_wp = wp.array(np.asarray(c_np, dtype=np.float32), dtype=wp.float32, device=self.device)
        s_wp = wp.array(np.asarray(s_np, dtype=np.float32), dtype=wp.float32, device=self.device)

        st_a = MPMSubstepState(self.n_particles, cfg.nx, cfg.ny, self.device, requires_grad=False)
        st_b = MPMSubstepState(self.n_particles, cfg.nx, cfg.ny, self.device, requires_grad=False)
        wp.copy(st_a.x, self.x0_wp)
        wp.launch(init_deformation_gradient_kernel, dim=self.n_particles, inputs=[st_a.F], device=self.device)

        steps_per_frame = max(1, cfg.n_steps // n_frames)
        frames_x = [self.x0_np.copy()]
        frames_act = [np.zeros(self.n_particles, dtype=np.float32)]
        frames_t = [0.0]

        for step in range(cfg.n_steps):
            st_a.zero_grid()
            sin_wt = self.sin_schedule[step]
            cos_wt = self.cos_schedule[step]
            ramp = self.ramp_schedule[step]
            self._launch_substep(st_a, st_b, alpha_wp, E_wp, bone_wp, c_wp, s_wp, sin_wt, cos_wt, ramp)
            st_a, st_b = st_b, st_a

            if (step + 1) % steps_per_frame == 0 or (step + 1) == cfg.n_steps:
                t_now = (step + 1) * cfg.dt
                x_now = st_a.x.numpy().copy()
                act_now = (
                    ramp
                    * cfg.A_max
                    * (1.0 - bone_np)
                    * np.tanh(c_np * sin_wt + s_np * cos_wt)
                ).astype(np.float32)
                frames_x.append(x_now)
                frames_act.append(act_now)
                frames_t.append(t_now)

        return {
            "frames_x": frames_x,
            "frames_act": frames_act,
            "frames_t": frames_t,
            "x_final": st_a.x.numpy().copy(),
        }


class _DiffMPM2DAutograd(torch.autograd.Function):
    """Zero-copy PyTorch <-> Warp autograd bridge returning final positions x_T (N, 2)."""

    @staticmethod
    def forward(
        ctx,
        alpha: torch.Tensor,
        E: torch.Tensor,
        bone: torch.Tensor,
        c_p: torch.Tensor,
        s_p: torch.Tensor,
        sim: DiffMLSMPM2DSim,
    ) -> torch.Tensor:
        alpha_c = alpha.detach().contiguous()
        E_c = E.detach().contiguous()
        bone_c = bone.detach().contiguous()
        c_c = c_p.detach().contiguous()
        s_c = s_p.detach().contiguous()

        alpha_wp = wp.from_torch(alpha_c, dtype=wp.float32, requires_grad=True)
        E_wp = wp.from_torch(E_c, dtype=wp.float32, requires_grad=True)
        bone_wp = wp.from_torch(bone_c, dtype=wp.float32, requires_grad=True)
        c_wp = wp.from_torch(c_c, dtype=wp.float32, requires_grad=True)
        s_wp = wp.from_torch(s_c, dtype=wp.float32, requires_grad=True)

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
                    c_wp,
                    s_wp,
                    sim.sin_schedule[step],
                    sim.cos_schedule[step],
                    sim.ramp_schedule[step],
                )

        final_x_wp = sim.states[sim.cfg.n_steps].x
        x_final_torch = wp.to_torch(final_x_wp).clone()

        ctx.sim = sim
        ctx.tape = tape
        ctx.alpha_wp = alpha_wp
        ctx.E_wp = E_wp
        ctx.bone_wp = bone_wp
        ctx.c_wp = c_wp
        ctx.s_wp = s_wp
        ctx.final_x_wp = final_x_wp
        # Keep refs to contiguous backing tensors alive until backward finishes
        ctx.keep_alive = (alpha_c, E_c, bone_c, c_c, s_c)

        return x_final_torch

    @staticmethod
    def backward(ctx, grad_x_final: torch.Tensor):
        grad_x_c = grad_x_final.detach().contiguous()
        grad_x_wp = wp.from_torch(grad_x_c, dtype=wp.vec2)

        tape: wp.Tape = ctx.tape
        tape.zero()
        wp.copy(ctx.final_x_wp.grad, grad_x_wp)
        tape.backward()

        grad_alpha = wp.to_torch(ctx.alpha_wp.grad).clone()
        grad_E = wp.to_torch(ctx.E_wp.grad).clone()
        grad_bone = wp.to_torch(ctx.bone_wp.grad).clone()
        grad_c = wp.to_torch(ctx.c_wp.grad).clone()
        grad_s = wp.to_torch(ctx.s_wp.grad).clone()

        tape.zero()
        tape.reset()

        return grad_alpha, grad_E, grad_bone, grad_c, grad_s, None


def run_diff_mpm2d(
    alpha: torch.Tensor,
    E: torch.Tensor,
    bone: torch.Tensor,
    c_p: torch.Tensor,
    s_p: torch.Tensor,
    sim: DiffMLSMPM2DSim,
) -> torch.Tensor:
    """Differentiable 2D MLS-MPM rollout returning final particle positions x_T of shape (N, 2)."""
    return _DiffMPM2DAutograd.apply(alpha, E, bone, c_p, s_p, sim)
