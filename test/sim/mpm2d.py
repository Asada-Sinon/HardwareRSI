"""
Differentiable-friendly 2D MLS-MPM physics engine on NVIDIA Warp (GPU).

Features:
- Fixed Corotated elastic constitutive model with exact closed-form 2D polar decomposition
  (no matrix inversion, smooth and wp.Tape()-friendly).
- Active muscle stress: P_total = alpha * (P_elastic + F @ S_act),
  where S_act = (actuation * act_strength) * (fiber_dir @ fiber_dir^T).
- Per-particle material arrays: alpha, E, nu, act_group, fiber_dir.
- High-friction ground boundary at y <= ground_y (default 0.08) with sticky/Coulomb friction.
- Non-destructive double-buffered state transitions (state_in -> state_out) for wp.Tape().
"""

from dataclasses import dataclass
import math
import numpy as np
import warp as wp


@dataclass
class MPMConfig2D:
    domain_x: float = 1.0
    domain_y: float = 0.5
    nx: int = 64
    ny: int = 32
    dt: float = 1.5e-4
    gravity_y: float = -9.8
    rho: float = 1.0
    ground_y: float = 0.08
    ground_friction: float = 1.0       # 1.0 => sticky (tangential v -> 0); <1 => Coulomb mu
    sticky_ground: bool = True         # True => zero tangential velocity on downward contact
    damping: float = 0.5               # light velocity damping (1/s) for numerical smoothness
    act_strength_ratio: float = 0.6    # active stress scale relative to particle E
    device: str = "cuda:0"

    @property
    def dx(self) -> float:
        return self.domain_x / float(self.nx)

    @property
    def inv_dx(self) -> float:
        return float(self.nx) / self.domain_x


class MPMMaterials2D:
    """Per-particle material properties (differentiable-ready)."""

    def __init__(
        self,
        alpha: np.ndarray,
        E: np.ndarray,
        nu: np.ndarray,
        act_group: np.ndarray,
        fiber_dir: np.ndarray,
        vol0: float,
        rho: float = 1.0,
        device: str = "cuda:0",
        requires_grad: bool = False,
    ):
        self.n_particles = int(len(alpha))
        self.vol0 = float(vol0)
        self.rho = float(rho)
        self.device = device

        # Normalize fiber directions safely
        fd = np.asarray(fiber_dir, dtype=np.float32)
        norms = np.linalg.norm(fd, axis=-1, keepdims=True)
        fd = np.where(norms > 1e-8, fd / np.maximum(norms, 1e-8), np.array([1.0, 0.0], dtype=np.float32))

        self.alpha = wp.array(np.asarray(alpha, dtype=np.float32), dtype=wp.float32, device=device, requires_grad=requires_grad)
        self.E = wp.array(np.asarray(E, dtype=np.float32), dtype=wp.float32, device=device, requires_grad=requires_grad)
        self.nu = wp.array(np.asarray(nu, dtype=np.float32), dtype=wp.float32, device=device, requires_grad=requires_grad)
        self.act_group = wp.array(np.asarray(act_group, dtype=np.int32), dtype=wp.int32, device=device)
        self.fiber_dir = wp.array(fd, dtype=wp.vec2, device=device, requires_grad=requires_grad)


class MPMState2D:
    """Complete particle + grid state for one substep (no in-place overwrites)."""

    def __init__(self, n_particles: int, nx: int, ny: int, device: str = "cuda:0", requires_grad: bool = False):
        self.n_particles = n_particles
        self.nx = nx
        self.ny = ny
        self.device = device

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
    """Cofactor matrix J * F^{-T} for 2x2 matrix F (no division by J)."""
    return wp.mat22(F[1, 1], -F[1, 0], -F[0, 1], F[0, 0])


@wp.kernel
def init_deformation_gradient(F: wp.array(dtype=wp.mat22)):
    p = wp.tid()
    F[p] = wp.mat22(1.0, 0.0, 0.0, 1.0)


@wp.kernel
def compute_group_actuation(
    act_group: wp.array(dtype=wp.int32),
    group_signals: wp.array(dtype=wp.float32),
    actuation_out: wp.array(dtype=wp.float32),
):
    p = wp.tid()
    g = act_group[p]
    if g > 0:
        actuation_out[p] = group_signals[g]
    else:
        actuation_out[p] = 0.0


@wp.kernel
def p2g_kernel(
    x: wp.array(dtype=wp.vec2),
    v: wp.array(dtype=wp.vec2),
    C: wp.array(dtype=wp.mat22),
    F: wp.array(dtype=wp.mat22),
    alpha: wp.array(dtype=wp.float32),
    E: wp.array(dtype=wp.float32),
    nu: wp.array(dtype=wp.float32),
    fiber_dir: wp.array(dtype=wp.vec2),
    actuation: wp.array(dtype=wp.float32),
    grid_m: wp.array2d(dtype=wp.float32),
    grid_v_in: wp.array2d(dtype=wp.vec2),
    dx: float,
    inv_dx: float,
    dt: float,
    vol0: float,
    rho: float,
    act_strength_ratio: float,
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
    nup = nu[p]
    dp = fiber_dir[p]
    act_p = actuation[p]

    # Lame parameters
    mu = Ep / (2.0 * (1.0 + nup))
    lam = (Ep * nup) / ((1.0 + nup) * (1.0 - 2.0 * nup))

    # Fixed Corotated elastic 1st Piola-Kirchhoff stress:
    # P_elastic = 2*mu*(F - R) + lam*(J - 1)*cof(F)
    R = polar_rotation_2d(Fp)
    J = Fp[0, 0] * Fp[1, 1] - Fp[0, 1] * Fp[1, 0]
    cofF = cofactor_2d(Fp)
    P_elastic = (2.0 * mu) * (Fp - R) + (lam * (J - 1.0)) * cofF

    # Active muscle 2nd Piola-Kirchhoff stress:
    # S_act = (act_p * act_strength) * (d @ d^T)
    # Positive act_p -> tensile/contractile along fiber_dir
    act_stress = act_p * (act_strength_ratio * Ep)
    S_act = wp.mat22(
        act_stress * dp[0] * dp[0], act_stress * dp[0] * dp[1],
        act_stress * dp[1] * dp[0], act_stress * dp[1] * dp[1],
    )
    P_total = ap * (P_elastic + Fp @ S_act)

    # MLS-MPM affine momentum contribution
    # stress_term = -dt * vol0 * (4 * inv_dx^2) * (P_total @ F^T)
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
def grid_op_kernel(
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
    if m > 1e-10:
        v = grid_v_in[i, j] / m
        # Gravity + light viscous damping
        v = wp.vec2(v[0], v[1] + dt * gravity_y)
        damp_factor = wp.max(0.0, 1.0 - damping * dt)
        v = v * damp_factor

        # Ground boundary at y <= ground_y
        y_node = float(j) * dx
        if y_node <= ground_y and v[1] < 0.0:
            vn = v[1]
            vt = v[0]
            if sticky_ground != 0:
                v = wp.vec2(0.0, 0.0)
            else:
                # Coulomb friction
                abs_vt = wp.abs(vt)
                fric = ground_friction * (-vn)
                if abs_vt <= fric:
                    v = wp.vec2(0.0, 0.0)
                else:
                    sign_vt = 1.0 if vt > 0.0 else -1.0
                    v = wp.vec2(vt - sign_vt * fric, 0.0)

        # Domain side & top walls (2-cell margin for B-spline stencil)
        if i < 2 and v[0] < 0.0:
            v = wp.vec2(0.0, v[1])
        if i > nx - 3 and v[0] > 0.0:
            v = wp.vec2(0.0, v[1])
        if j > ny - 3 and v[1] > 0.0:
            v = wp.vec2(v[0], 0.0)

        grid_v_out[i, j] = v
    else:
        grid_v_out[i, j] = wp.vec2(0.0, 0.0)


@wp.kernel
def g2p_kernel(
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

    # Advect position (clamped safely inside B-spline domain)
    margin = 1.5 * dx
    new_x = xp + dt * new_v
    new_x = wp.vec2(
        wp.clamp(new_x[0], margin, domain_x - margin),
        wp.clamp(new_x[1], margin, domain_y - margin),
    )

    # Update deformation gradient F_{n+1} = (I + dt * C_{n+1}) @ F_n
    I2 = wp.mat22(1.0, 0.0, 0.0, 1.0)
    new_F = (I2 + dt * new_C) @ F_in[p]

    x_out[p] = new_x
    v_out[p] = new_v
    C_out[p] = new_C
    F_out[p] = new_F


class MLSMPM2D:
    """2D MLS-MPM solver with differentiable-friendly state_in -> state_out stepping."""

    def __init__(self, config: MPMConfig2D, materials: MPMMaterials2D):
        self.cfg = config
        self.mat = materials
        self.device = config.device
        self.n_particles = materials.n_particles

    def create_state(self, x0: np.ndarray = None, requires_grad: bool = False) -> MPMState2D:
        state = MPMState2D(self.n_particles, self.cfg.nx, self.cfg.ny, device=self.device, requires_grad=requires_grad)
        if x0 is not None:
            wp.copy(state.x, wp.array(np.asarray(x0, dtype=np.float32), dtype=wp.vec2, device=self.device))
        wp.launch(init_deformation_gradient, dim=self.n_particles, inputs=[state.F], device=self.device)
        return state

    def compute_actuation(self, group_signals: wp.array, actuation_out: wp.array):
        wp.launch(
            compute_group_actuation,
            dim=self.n_particles,
            inputs=[self.mat.act_group, group_signals, actuation_out],
            device=self.device,
        )

    def substep(self, state_in: MPMState2D, state_out: MPMState2D, actuation: wp.array):
        """Advance one substep from state_in to state_out (tape-safe, no in-place overwrites)."""
        cfg = self.cfg
        state_in.zero_grid()

        wp.launch(
            p2g_kernel,
            dim=self.n_particles,
            inputs=[
                state_in.x,
                state_in.v,
                state_in.C,
                state_in.F,
                self.mat.alpha,
                self.mat.E,
                self.mat.nu,
                self.mat.fiber_dir,
                actuation,
                state_in.grid_m,
                state_in.grid_v_in,
                cfg.dx,
                cfg.inv_dx,
                cfg.dt,
                self.mat.vol0,
                self.mat.rho,
                cfg.act_strength_ratio,
                cfg.nx,
                cfg.ny,
            ],
            device=self.device,
        )

        wp.launch(
            grid_op_kernel,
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
            g2p_kernel,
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
