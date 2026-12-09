"""
End-to-end differentiable 3D underwater Fluid-Structure Interaction (FSI) engine
on NVIDIA Warp + PyTorch, inspired by NVIDIA/Disney/DeepMind Newton's MPM viscous
fluid & two-way coupling formulation.

Architecture:
- Shared-grid two-phase coupled 3D MLS-MPM (Water particles + Soft-body muscle particles):
  1. Water phase: Weakly-compressible Tait EOS pressure p(J) = kappa * (J^-gamma - 1)
     + Newtonian deviatoric viscous stress tau = 2 * mu_visc * dev(sym(C)), mapped onto
     the shared Eulerian 3D grid.
  2. Soft-body muscle phase: SVD-free Smith et al. (2018) Stable Neo-Hookean elasticity
     + SIMP continuous relaxation (alpha) + learnable 3D fiber direction field d_p in S^2
     + dual-harmonic (omega + 2*omega) active contraction stress, mapped onto the same grid.
  3. Automatic two-way FSI: Oncoming water current (-0.5 m/s) applies form drag, skin
     friction, and added-mass forces on the soft body; soft-body undulation sheds vortices
     and transfers momentum into the water to generate upstream (+x) hydrodynamic thrust.
  4. Periodic-X Water Tunnel with COM-opposite C^1 cosine sponge zone:
     Continuously maintains a clean, steady constant -0.5 m/s reverse flow while damping
     the swimmer's wake before periodic wrap-around, enabling infinite upstream swimming.
- Supports both single-tape exact autodiff and chunked gradient-checkpointed BPTT.
"""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import warp as wp


@dataclass
class DiffSwimMPMConfig3D:
    # Water tunnel domain & grid (dx = 0.04 m)
    domain_x: float = 2.4
    domain_y: float = 0.8
    domain_z: float = 0.8
    nx: int = 60
    ny: int = 20
    nz: int = 20
    dt: float = 2.5e-4
    n_steps: int = 4000               # 4000 * 2.5e-4 = 1.00 s

    # Ambient underwater reverse current (m/s): -0.5 m/s in x -> swimmer swims upstream (+x)
    flow_vel_x: float = -0.5
    flow_vel_y: float = 0.0
    flow_vel_z: float = 0.0

    # Fluid (water) physical parameters (Newton-style MPM viscous fluid)
    fluid_rho: float = 1.0
    fluid_bulk_modulus: float = 60.0  # c_s = sqrt(gamma * kappa / rho) ~ 13.4 m/s (M < 0.04)
    fluid_gamma: float = 3.0
    fluid_viscosity: float = 0.0025   # Newtonian dynamic viscosity mu_visc (Re ~ 50)
    fluid_ppc_1d: int = 2             # 2x2x2 = 8 fluid particles per interior cell

    # Sponge zone (COM-opposite periodic inflow/outflow relaxation)
    sponge_half_width: float = 0.36   # meters on each side of sponge center
    sponge_strength: float = 60.0     # relaxation rate (1/s)

    # Soft-body muscle parameters (neutrally buoyant by default: buoyancy_g = 0.0)
    solid_rho: float = 1.0
    buoyancy_g: float = 0.0           # effective reduced gravity on solid (0 = neutral buoyancy)
    nu: float = 0.3
    damping: float = 0.2              # tiny numerical background damping (1/s)
    A_max: float = 1.0
    act_stress_scale: float = 120.0   # peak active contraction stress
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


def build_fluid_particles_3d(cfg: DiffSwimMPMConfig3D) -> Tuple[np.ndarray, float]:
    """
    Fill the periodic-X water tunnel interior (y in [2*dx, domain_y-2*dx],
    z in [2*dx, domain_z-2*dx], x in [0, domain_x)) with uniform fluid particles.

    Returns:
        xf0:   (Nf, 3) float32 initial fluid particle coordinates
        vol0f: float initial fluid particle volume
    """
    dx = cfg.dx
    ppc = cfg.fluid_ppc_1d
    spacing = dx / float(ppc)
    vol0f = spacing ** 3

    nx_p = cfg.nx * ppc
    ny_p = (cfg.ny - 4) * ppc
    nz_p = (cfg.nz - 4) * ppc

    xs = (np.arange(nx_p, dtype=np.float32) + 0.5) * spacing
    ys = 2.0 * dx + (np.arange(ny_p, dtype=np.float32) + 0.5) * spacing
    zs = 2.0 * dx + (np.arange(nz_p, dtype=np.float32) + 0.5) * spacing

    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    xf0 = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1).astype(np.float32)
    return xf0, float(vol0f)


class SwimMPMSubstepState3D:
    """Coupled fluid + solid particle & 3D Eulerian grid arrays for one substep."""

    def __init__(
        self,
        n_fluid: int,
        n_solid: int,
        nx: int,
        ny: int,
        nz: int,
        device: str,
        requires_grad: bool,
    ):
        # Fluid particle states
        self.xf = wp.zeros(n_fluid, dtype=wp.vec3, device=device, requires_grad=requires_grad)
        self.vf = wp.zeros(n_fluid, dtype=wp.vec3, device=device, requires_grad=requires_grad)
        self.Cf = wp.zeros(n_fluid, dtype=wp.mat33, device=device, requires_grad=requires_grad)
        self.Jf = wp.zeros(n_fluid, dtype=wp.float32, device=device, requires_grad=requires_grad)

        # Solid (muscle) particle states
        self.xs = wp.zeros(n_solid, dtype=wp.vec3, device=device, requires_grad=requires_grad)
        self.vs = wp.zeros(n_solid, dtype=wp.vec3, device=device, requires_grad=requires_grad)
        self.Cs = wp.zeros(n_solid, dtype=wp.mat33, device=device, requires_grad=requires_grad)
        self.Fs = wp.zeros(n_solid, dtype=wp.mat33, device=device, requires_grad=requires_grad)

        # Shared Eulerian 3D grid
        self.grid_m = wp.zeros((nx, ny, nz), dtype=wp.float32, device=device, requires_grad=requires_grad)
        self.grid_v_in = wp.zeros((nx, ny, nz), dtype=wp.vec3, device=device, requires_grad=requires_grad)
        self.grid_v_out = wp.zeros((nx, ny, nz), dtype=wp.vec3, device=device, requires_grad=requires_grad)

    def zero_grid(self):
        self.grid_m.zero_()
        self.grid_v_in.zero_()
        self.grid_v_out.zero_()


@wp.func
def cofactor_3d(F: wp.mat33) -> wp.mat33:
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


@wp.func
def sponge_weight_1d(x_val: float, sponge_center_x: float, domain_x: float, half_width: float) -> float:
    """Smooth C^1 cosine bell in [0, 1] centered at sponge_center_x on periodic [0, domain_x)."""
    # Wrap x_val into [0, domain_x)
    xw = x_val - domain_x * wp.floor(x_val / domain_x)
    sc = sponge_center_x - domain_x * wp.floor(sponge_center_x / domain_x)
    d = wp.abs(xw - sc)
    if d > 0.5 * domain_x:
        d = domain_x - d
    if d < half_width:
        return 0.5 * (1.0 + wp.cos(3.14159265 * d / half_width))
    return 0.0


@wp.kernel
def init_fluid_state_kernel(
    vf: wp.array(dtype=wp.vec3),
    Jf: wp.array(dtype=wp.float32),
    flow_vx: float,
    flow_vy: float,
    flow_vz: float,
):
    p = wp.tid()
    vf[p] = wp.vec3(flow_vx, flow_vy, flow_vz)
    Jf[p] = 1.0


@wp.kernel
def init_solid_F_kernel(Fs: wp.array(dtype=wp.mat33)):
    p = wp.tid()
    Fs[p] = wp.mat33(
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    )


@wp.kernel
def p2g_fluid_3d_kernel(
    xf: wp.array(dtype=wp.vec3),
    vf: wp.array(dtype=wp.vec3),
    Cf: wp.array(dtype=wp.mat33),
    Jf: wp.array(dtype=wp.float32),
    grid_m: wp.array3d(dtype=wp.float32),
    grid_v_in: wp.array3d(dtype=wp.vec3),
    dx: float,
    inv_dx: float,
    dt: float,
    vol0f: float,
    fluid_rho: float,
    bulk_modulus: float,
    gamma: float,
    viscosity: float,
    nx: int,
    ny: int,
    nz: int,
):
    """
    Fluid P2G kernel (Newton-inspired weakly-compressible viscous MPM fluid):
      sigma_f = -p(J) * I + 2 * mu_visc * dev(sym(C))
      p(J)    = kappa * (J^(-gamma) - 1)
    """
    p = wp.tid()
    xp = xf[p]
    vp = vf[p]
    Cp = Cf[p]
    J_safe = wp.clamp(Jf[p], 0.65, 1.50)

    # Weakly-compressible Tait EOS pressure
    # For gamma = 3.0, J^-3 = 1 / (J*J*J) (exact, fast, smooth gradient)
    inv_J = 1.0 / J_safe
    if gamma == 3.0:
        press = bulk_modulus * (inv_J * inv_J * inv_J - 1.0)
    else:
        press = bulk_modulus * (wp.pow(inv_J, gamma) - 1.0)

    # Newtonian deviatoric viscous stress from APIC velocity gradient C ~ grad(v)
    D = 0.5 * (Cp + wp.transpose(Cp))
    trD_third = (D[0, 0] + D[1, 1] + D[2, 2]) / 3.0
    I3 = wp.mat33(
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    )
    D_dev = D - trD_third * I3
    sigma = (-press) * I3 + (2.0 * viscosity) * D_dev

    # Kirchhoff stress tau = J * sigma
    tau = J_safe * sigma
    mp = fluid_rho * vol0f
    stress_factor = -dt * vol0f * 4.0 * inv_dx * inv_dx
    affine = stress_factor * tau + mp * Cp

    base_x = int(wp.floor(xp[0] * inv_dx - 0.5))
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
        gx = (base_x + i) % nx
        if gx < 0:
            gx = gx + nx
        for j in range(3):
            for k in range(3):
                weight = wx[i] * wy[j] * wz[k]
                dpos = wp.vec3(
                    (float(i) - fx) * dx,
                    (float(j) - fy) * dx,
                    (float(k) - fz) * dx,
                )
                momentum = weight * (mp * vp + affine @ dpos)
                wp.atomic_add(grid_m, gx, base_y + j, base_z + k, weight * mp)
                wp.atomic_add(grid_v_in, gx, base_y + j, base_z + k, momentum)


@wp.kernel
def p2g_solid_3d_kernel(
    xs: wp.array(dtype=wp.vec3),
    vs: wp.array(dtype=wp.vec3),
    Cs: wp.array(dtype=wp.mat33),
    Fs: wp.array(dtype=wp.mat33),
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
    vol0s: float,
    solid_rho: float,
    buoyancy_g: float,
    nu: float,
    A_max: float,
    act_stress_scale: float,
    t_now: float,
    ramp: float,
    nx: int,
    ny: int,
    nz: int,
):
    """Soft-body muscle P2G kernel (Stable Neo-Hookean + SIMP + active fiber stress)."""
    p = wp.tid()
    xp = xs[p]
    vp = vs[p]
    Cp = Cs[p]
    Fp = Fs[p]
    ap = alpha[p]
    Ep = E[p]
    bp = bone[p]
    dp = fiber_dir[p]

    mu = Ep / (2.0 * (1.0 + nu))
    lam = (Ep * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu))

    J = wp.determinant(Fp)
    J_safe = wp.clamp(J, -0.5, 2.5)
    cofF = cofactor_3d(Fp)
    lam_snh = lam + mu
    P_elastic = mu * (Fp - cofF) + (lam_snh * (J_safe - 1.0)) * cofF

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

    ap2 = ap * ap
    P_total = ap2 * (P_elastic + Fp @ S_act)

    mp = ap * solid_rho * vol0s
    PFt = P_total @ wp.transpose(Fp)
    stress_factor = -dt * vol0s * 4.0 * inv_dx * inv_dx
    affine = stress_factor * PFt + mp * Cp

    # Optional reduced gravity / buoyancy mismatch force on solid
    vp_eff = wp.vec3(vp[0], vp[1] + dt * buoyancy_g, vp[2])

    base_x = int(wp.floor(xp[0] * inv_dx - 0.5))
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
        gx = (base_x + i) % nx
        if gx < 0:
            gx = gx + nx
        for j in range(3):
            for k in range(3):
                weight = wx[i] * wy[j] * wz[k]
                dpos = wp.vec3(
                    (float(i) - fx) * dx,
                    (float(j) - fy) * dx,
                    (float(k) - fz) * dx,
                )
                momentum = weight * (mp * vp_eff + affine @ dpos)
                wp.atomic_add(grid_m, gx, base_y + j, base_z + k, weight * mp)
                wp.atomic_add(grid_v_in, gx, base_y + j, base_z + k, momentum)


@wp.kernel
def grid_op_swim_3d_kernel(
    grid_m: wp.array3d(dtype=wp.float32),
    grid_v_in: wp.array3d(dtype=wp.vec3),
    grid_v_out: wp.array3d(dtype=wp.vec3),
    dx: float,
    dt: float,
    domain_x: float,
    flow_vx: float,
    flow_vy: float,
    flow_vz: float,
    sponge_center_x: float,
    sponge_half_width: float,
    sponge_strength: float,
    damping: float,
    nx: int,
    ny: int,
    nz: int,
):
    """
    Shared Eulerian grid update:
      - Momentum-to-velocity division
      - COM-opposite periodic sponge zone relaxing wake back to constant reverse flow
      - Free-slip water tunnel walls on y (top/bottom) and z (front/back)
    """
    i, j, k = wp.tid()
    m = grid_m[i, j, k]
    if m > 1e-12:
        v0 = grid_v_in[i, j, k] / (m + 1.0e-9)
        # Damp only velocity perturbation relative to ambient flow so free stream never decays
        damp_factor = wp.max(0.0, 1.0 - damping * dt)
        vx = flow_vx + (v0[0] - flow_vx) * damp_factor
        vy = flow_vy + (v0[1] - flow_vy) * damp_factor
        vz = flow_vz + (v0[2] - flow_vz) * damp_factor

        # Smooth C^1 sponge zone opposite to swimmer on the periodic tunnel
        x_node = float(i) * dx
        sw = sponge_weight_1d(x_node, sponge_center_x, domain_x, sponge_half_width)
        if sw > 0.0:
            relax = 1.0 - wp.exp(-sponge_strength * sw * dt)
            vx = vx + relax * (flow_vx - vx)
            vy = vy + relax * (flow_vy - vy)
            vz = vz + relax * (flow_vz - vz)

        # Free-slip water tunnel walls (no penetration on y and z; tangential x unobstructed)
        if j < 2 and vy < 0.0:
            vy = 0.0
        if j > ny - 3 and vy > 0.0:
            vy = 0.0
        if k < 2 and vz < 0.0:
            vz = 0.0
        if k > nz - 3 and vz > 0.0:
            vz = 0.0

        grid_v_out[i, j, k] = wp.vec3(vx, vy, vz)
    else:
        grid_v_out[i, j, k] = wp.vec3(flow_vx, flow_vy, flow_vz)


@wp.kernel
def g2p_fluid_3d_kernel(
    xf_in: wp.array(dtype=wp.vec3),
    Jf_in: wp.array(dtype=wp.float32),
    grid_v_out: wp.array3d(dtype=wp.vec3),
    xf_out: wp.array(dtype=wp.vec3),
    vf_out: wp.array(dtype=wp.vec3),
    Cf_out: wp.array(dtype=wp.mat33),
    Jf_out: wp.array(dtype=wp.float32),
    dx: float,
    inv_dx: float,
    dt: float,
    domain_x: float,
    domain_y: float,
    domain_z: float,
    sponge_center_x: float,
    sponge_half_width: float,
    sponge_strength: float,
    nx: int,
    ny: int,
    nz: int,
):
    p = wp.tid()
    xp = xf_in[p]

    base_x = int(wp.floor(xp[0] * inv_dx - 0.5))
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
        gx = (base_x + i) % nx
        if gx < 0:
            gx = gx + nx
        for j in range(3):
            for k in range(3):
                weight = wx[i] * wy[j] * wz[k]
                gv = grid_v_out[gx, base_y + j, base_z + k]
                dpos = wp.vec3(
                    (float(i) - fx) * dx,
                    (float(j) - fy) * dx,
                    (float(k) - fz) * dx,
                )
                new_v = new_v + weight * gv
                new_C = new_C + (scale * weight) * wp.outer(gv, dpos)

    margin = 1.75 * dx
    nx_pos = xp[0] + dt * new_v[0]
    # Periodic wrap in x into [0, domain_x)
    nx_pos = nx_pos - domain_x * wp.floor(nx_pos / domain_x)
    new_x = wp.vec3(
        nx_pos,
        wp.clamp(xp[1] + dt * new_v[1], margin, domain_y - margin),
        wp.clamp(xp[2] + dt * new_v[2], margin, domain_z - margin),
    )

    # Update scalar volume ratio J using divergence tr(C)
    div_v = new_C[0, 0] + new_C[1, 1] + new_C[2, 2]
    new_J = Jf_in[p] * (1.0 + dt * div_v)
    # Relax J -> 1.0 inside far-field sponge zone to prevent cumulative pressure drift
    sw = sponge_weight_1d(new_x[0], sponge_center_x, domain_x, sponge_half_width)
    if sw > 0.0:
        relax = 1.0 - wp.exp(-sponge_strength * sw * dt)
        new_J = new_J + relax * (1.0 - new_J)
    new_J = wp.clamp(new_J, 0.65, 1.50)

    xf_out[p] = new_x
    vf_out[p] = new_v
    Cf_out[p] = new_C
    Jf_out[p] = new_J


@wp.kernel
def g2p_solid_3d_kernel(
    xs_in: wp.array(dtype=wp.vec3),
    Fs_in: wp.array(dtype=wp.mat33),
    grid_v_out: wp.array3d(dtype=wp.vec3),
    xs_out: wp.array(dtype=wp.vec3),
    vs_out: wp.array(dtype=wp.vec3),
    Cs_out: wp.array(dtype=wp.mat33),
    Fs_out: wp.array(dtype=wp.mat33),
    dx: float,
    inv_dx: float,
    dt: float,
    domain_y: float,
    domain_z: float,
    nx: int,
    ny: int,
    nz: int,
):
    p = wp.tid()
    xp = xs_in[p]

    base_x = int(wp.floor(xp[0] * inv_dx - 0.5))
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
        gx = (base_x + i) % nx
        if gx < 0:
            gx = gx + nx
        for j in range(3):
            for k in range(3):
                weight = wx[i] * wy[j] * wz[k]
                gv = grid_v_out[gx, base_y + j, base_z + k]
                dpos = wp.vec3(
                    (float(i) - fx) * dx,
                    (float(j) - fy) * dx,
                    (float(k) - fz) * dx,
                )
                new_v = new_v + weight * gv
                new_C = new_C + (scale * weight) * wp.outer(gv, dpos)

    margin = 1.75 * dx
    new_x = xp + dt * new_v
    # Unwrapped infinite x for swimmer; clamped within water tunnel in y and z
    new_x = wp.vec3(
        wp.clamp(new_x[0], -100.0, 200.0),
        wp.clamp(new_x[1], margin, domain_y - margin),
        wp.clamp(new_x[2], margin, domain_z - margin),
    )

    I3 = wp.mat33(
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    )
    raw_F = (I3 + dt * new_C) @ Fs_in[p]
    new_F = wp.mat33(
        wp.clamp(raw_F[0, 0], -2.5, 2.5), wp.clamp(raw_F[0, 1], -2.5, 2.5), wp.clamp(raw_F[0, 2], -2.5, 2.5),
        wp.clamp(raw_F[1, 0], -2.5, 2.5), wp.clamp(raw_F[1, 1], -2.5, 2.5), wp.clamp(raw_F[1, 2], -2.5, 2.5),
        wp.clamp(raw_F[2, 0], -2.5, 2.5), wp.clamp(raw_F[2, 1], -2.5, 2.5), wp.clamp(raw_F[2, 2], -2.5, 2.5),
    )

    xs_out[p] = new_x
    vs_out[p] = new_v
    Cs_out[p] = new_C
    Fs_out[p] = new_F


class DiffSwimMPM3DSim:
    """Coupled two-phase differentiable 3D MLS-MPM underwater swimming simulator."""

    def __init__(
        self,
        cfg: DiffSwimMPMConfig3D,
        xs0: np.ndarray,
        vol0s: float,
        allocate_tape_states: bool = True,
        max_tape_steps: int = 0,
    ):
        self.cfg = cfg
        self.device = cfg.device
        self.n_solid = int(len(xs0))
        self.vol0s = float(vol0s)
        self.xs0_np = np.asarray(xs0, dtype=np.float32).copy()
        self.xs0_wp = wp.array(self.xs0_np, dtype=wp.vec3, device=self.device)

        xf0, vol0f = build_fluid_particles_3d(cfg)
        self.n_fluid = int(len(xf0))
        self.vol0f = float(vol0f)
        self.xf0_np = xf0
        self.xf0_wp = wp.array(self.xf0_np, dtype=wp.vec3, device=self.device)

        # Default sponge center directly opposite initial swimmer COM on periodic ring
        self.init_sponge_x = float((float(self.xs0_np[:, 0].mean()) + 0.5 * cfg.domain_x) % cfg.domain_x)

        self.t_schedule = [s * cfg.dt for s in range(cfg.n_steps)]
        if cfg.ramp_time > 0.0:
            self.ramp_schedule = [min(1.0, (s * cfg.dt) / cfg.ramp_time) for s in range(cfg.n_steps)]
        else:
            self.ramp_schedule = [1.0 for _ in range(cfg.n_steps)]

        self.tape_steps = int(max_tape_steps) if max_tape_steps > 0 else int(cfg.n_steps)
        self.states: List[SwimMPMSubstepState3D] = []
        if allocate_tape_states:
            self.states = [
                SwimMPMSubstepState3D(
                    self.n_fluid, self.n_solid, cfg.nx, cfg.ny, cfg.nz, self.device, requires_grad=True
                )
                for _ in range(self.tape_steps + 1)
            ]
        self.fwd_a = SwimMPMSubstepState3D(
            self.n_fluid, self.n_solid, cfg.nx, cfg.ny, cfg.nz, self.device, requires_grad=False
        )
        self.fwd_b = SwimMPMSubstepState3D(
            self.n_fluid, self.n_solid, cfg.nx, cfg.ny, cfg.nz, self.device, requires_grad=False
        )
        self.last_vs_np = np.zeros((self.n_solid, 3), dtype=np.float32)

    def _init_state0(self, st: SwimMPMSubstepState3D):
        cfg = self.cfg
        wp.copy(st.xf, self.xf0_wp)
        st.Cf.zero_()
        wp.launch(
            init_fluid_state_kernel,
            dim=self.n_fluid,
            inputs=[st.vf, st.Jf, cfg.flow_vel_x, cfg.flow_vel_y, cfg.flow_vel_z],
            device=self.device,
        )
        wp.copy(st.xs, self.xs0_wp)
        st.vs.zero_()
        st.Cs.zero_()
        wp.launch(init_solid_F_kernel, dim=self.n_solid, inputs=[st.Fs], device=self.device)

    def _reset_initial_and_grids(self):
        self._init_state0(self.states[0])
        for s in range(self.tape_steps):
            self.states[s].zero_grid()

    def _launch_substep(
        self,
        state_in: SwimMPMSubstepState3D,
        state_out: SwimMPMSubstepState3D,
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
        sponge_center_x: float,
    ):
        cfg = self.cfg
        # 1. Fluid P2G
        wp.launch(
            p2g_fluid_3d_kernel,
            dim=self.n_fluid,
            inputs=[
                state_in.xf,
                state_in.vf,
                state_in.Cf,
                state_in.Jf,
                state_in.grid_m,
                state_in.grid_v_in,
                cfg.dx,
                cfg.inv_dx,
                cfg.dt,
                self.vol0f,
                cfg.fluid_rho,
                cfg.fluid_bulk_modulus,
                cfg.fluid_gamma,
                cfg.fluid_viscosity,
                cfg.nx,
                cfg.ny,
                cfg.nz,
            ],
            device=self.device,
        )
        # 2. Solid (muscle) P2G on the SAME grid
        wp.launch(
            p2g_solid_3d_kernel,
            dim=self.n_solid,
            inputs=[
                state_in.xs,
                state_in.vs,
                state_in.Cs,
                state_in.Fs,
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
                self.vol0s,
                cfg.solid_rho,
                cfg.buoyancy_g,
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
        # 3. Shared Grid Op (constant -0.5 m/s reverse flow sponge + free-slip tunnel walls)
        wp.launch(
            grid_op_swim_3d_kernel,
            dim=(cfg.nx, cfg.ny, cfg.nz),
            inputs=[
                state_in.grid_m,
                state_in.grid_v_in,
                state_in.grid_v_out,
                cfg.dx,
                cfg.dt,
                cfg.domain_x,
                cfg.flow_vel_x,
                cfg.flow_vel_y,
                cfg.flow_vel_z,
                sponge_center_x,
                cfg.sponge_half_width,
                cfg.sponge_strength,
                cfg.damping,
                cfg.nx,
                cfg.ny,
                cfg.nz,
            ],
            device=self.device,
        )
        # 4. Fluid G2P
        wp.launch(
            g2p_fluid_3d_kernel,
            dim=self.n_fluid,
            inputs=[
                state_in.xf,
                state_in.Jf,
                state_in.grid_v_out,
                state_out.xf,
                state_out.vf,
                state_out.Cf,
                state_out.Jf,
                cfg.dx,
                cfg.inv_dx,
                cfg.dt,
                cfg.domain_x,
                cfg.domain_y,
                cfg.domain_z,
                sponge_center_x,
                cfg.sponge_half_width,
                cfg.sponge_strength,
                cfg.nx,
                cfg.ny,
                cfg.nz,
            ],
            device=self.device,
        )
        # 5. Solid G2P
        wp.launch(
            g2p_solid_3d_kernel,
            dim=self.n_solid,
            inputs=[
                state_in.xs,
                state_in.Fs,
                state_in.grid_v_out,
                state_out.xs,
                state_out.vs,
                state_out.Cs,
                state_out.Fs,
                cfg.dx,
                cfg.inv_dx,
                cfg.dt,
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
        n_tracers: int = 600,
    ) -> Dict[str, object]:
        """
        Non-differentiable 3D underwater rollout recording:
          - Solid particle positions & activations
          - Eulerian midplane 2D fluid velocity slices (X-Y at z_mid, X-Z at y_mid)
          - Selected fluid tracer particle positions (for streamline/particle visualization)
          - Ambient free-stream flow telemetry
        """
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

        st_a, st_b = self.fwd_a, self.fwd_b
        self._init_state0(st_a)

        # Pick fluid tracer indices near midplanes for clear flow visualization
        rng = np.random.default_rng(1234)
        z_mid_val = 0.5 * cfg.domain_z
        y_mid_val = 0.5 * cfg.domain_y
        near_xy = np.where(np.abs(self.xf0_np[:, 2] - z_mid_val) < 1.2 * cfg.dx)[0]
        near_xz = np.where(np.abs(self.xf0_np[:, 1] - y_mid_val) < 1.2 * cfg.dx)[0]
        tracer_xy_idx = rng.choice(near_xy, size=min(n_tracers, len(near_xy)), replace=False)
        tracer_xz_idx = rng.choice(near_xz, size=min(n_tracers, len(near_xz)), replace=False)

        z_mid_idx = cfg.nz // 2
        y_mid_idx = cfg.ny // 2

        steps_per_frame = max(1, cfg.n_steps // n_frames)
        w_sum = float(np.sum(alpha_np)) + 1e-8

        def _extract_grid_slices(grid_v_np: np.ndarray):
            # grid_v_np shape: (nx, ny, nz, 3)
            vel_xy = grid_v_np[:, :, z_mid_idx, :2].copy()   # (nx, ny, 2) -> (vx, vy)
            vel_xz = grid_v_np[:, y_mid_idx, :, :][:, :, [0, 2]].copy()  # (nx, nz, 2) -> (vx, vz)
            return vel_xy, vel_xz

        init_grid_v = np.zeros((cfg.nx, cfg.ny, cfg.nz, 3), dtype=np.float32)
        init_grid_v[..., 0] = cfg.flow_vel_x
        vxy0, vxz0 = _extract_grid_slices(init_grid_v)

        frames_xs = [self.xs0_np.copy()]
        frames_act = [np.zeros(self.n_solid, dtype=np.float32)]
        frames_t = [0.0]
        frames_vel_xy = [vxy0]
        frames_vel_xz = [vxz0]
        frames_tracer_xy = [self.xf0_np[tracer_xy_idx].copy()]
        frames_tracer_xz = [self.xf0_np[tracer_xz_idx].copy()]
        frames_ambient_vx = [cfg.flow_vel_x]
        frames_sponge_x = [self.init_sponge_x]

        sponge_x = self.init_sponge_x
        for step in range(cfg.n_steps):
            st_a.zero_grid()
            t_now = self.t_schedule[step]
            ramp = self.ramp_schedule[step]
            self._launch_substep(
                st_a, st_b,
                alpha_wp, E_wp, bone_wp, fiber_wp,
                c1_wp, s1_wp, c2_wp, s2_wp, omega_wp,
                t_now, ramp, sponge_x,
            )

            # Update COM-opposite sponge center every 40 steps
            if (step + 1) % 40 == 0:
                xs_cur = st_b.xs.numpy()
                com_x = float(np.sum(alpha_np * xs_cur[:, 0]) / w_sum)
                sponge_x = float((com_x + 0.5 * cfg.domain_x) % cfg.domain_x)

            if (step + 1) % steps_per_frame == 0 or (step + 1) == cfg.n_steps:
                t_rec = (step + 1) * cfg.dt
                xs_now = st_b.xs.numpy().copy()
                xf_now = st_b.xf.numpy()
                gv_now = st_a.grid_v_out.numpy()
                vxy, vxz = _extract_grid_slices(gv_now)

                # Measure ambient free-stream vx away from swimmer (interior y, z)
                ambient_vx = float(gv_now[:, 3:cfg.ny - 3, 3:cfg.nz - 3, 0].mean())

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

                frames_xs.append(xs_now)
                frames_act.append(act_now)
                frames_t.append(t_rec)
                frames_vel_xy.append(vxy)
                frames_vel_xz.append(vxz)
                frames_tracer_xy.append(xf_now[tracer_xy_idx].copy())
                frames_tracer_xz.append(xf_now[tracer_xz_idx].copy())
                frames_ambient_vx.append(ambient_vx)
                frames_sponge_x.append(sponge_x)

            st_a, st_b = st_b, st_a

        return {
            "frames_xs": frames_xs,
            "frames_act": frames_act,
            "frames_t": frames_t,
            "frames_vel_xy": frames_vel_xy,
            "frames_vel_xz": frames_vel_xz,
            "frames_tracer_xy": frames_tracer_xy,
            "frames_tracer_xz": frames_tracer_xz,
            "frames_ambient_vx": frames_ambient_vx,
            "frames_sponge_x": frames_sponge_x,
            "xs_final": st_a.xs.numpy().copy(),
            "vs_final": st_a.vs.numpy().copy(),
        }


class _DiffSwimMPM3DAutograd(torch.autograd.Function):
    """Single-tape exact PyTorch <-> Warp autograd bridge returning solid xs_T (Ns, 3)."""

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
        sim: DiffSwimMPM3DSim,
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
        sponge_x = sim.init_sponge_x

        tape = wp.Tape()
        with tape:
            for step in range(sim.cfg.n_steps):
                sim._launch_substep(
                    sim.states[step],
                    sim.states[step + 1],
                    alpha_wp, E_wp, bone_wp, fiber_wp,
                    c1_wp, s1_wp, c2_wp, s2_wp, omega_wp,
                    sim.t_schedule[step], sim.ramp_schedule[step], sponge_x,
                )

        final_xs_wp = sim.states[sim.cfg.n_steps].xs
        xs_final_torch = wp.to_torch(final_xs_wp).clone()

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
        ctx.final_xs_wp = final_xs_wp
        ctx.keep_alive = (alpha_c, E_c, bone_c, fiber_c, c1_c, s1_c, c2_c, s2_c, omega_c)
        return xs_final_torch

    @staticmethod
    def backward(ctx, grad_xs_final: torch.Tensor):
        grad_xs_c = grad_xs_final.detach().contiguous()
        grad_xs_wp = wp.from_torch(grad_xs_c, dtype=wp.vec3)

        tape: wp.Tape = ctx.tape
        tape.zero()
        wp.copy(ctx.final_xs_wp.grad, grad_xs_wp)
        tape.backward()

        grads = (
            wp.to_torch(ctx.alpha_wp.grad).clone(),
            wp.to_torch(ctx.E_wp.grad).clone(),
            wp.to_torch(ctx.bone_wp.grad).clone(),
            wp.to_torch(ctx.fiber_wp.grad).clone(),
            wp.to_torch(ctx.c1_wp.grad).clone(),
            wp.to_torch(ctx.s1_wp.grad).clone(),
            wp.to_torch(ctx.c2_wp.grad).clone(),
            wp.to_torch(ctx.s2_wp.grad).clone(),
            wp.to_torch(ctx.omega_wp.grad).clone(),
            None,
        )
        tape.zero()
        tape.reset()
        return grads


def run_diff_swim_mpm3d(
    alpha: torch.Tensor,
    E: torch.Tensor,
    bone: torch.Tensor,
    fiber_dir: torch.Tensor,
    c1: torch.Tensor,
    s1: torch.Tensor,
    c2: torch.Tensor,
    s2: torch.Tensor,
    omega: torch.Tensor,
    sim: DiffSwimMPM3DSim,
) -> torch.Tensor:
    """Single-tape differentiable 3D underwater MLS-MPM rollout returning xs_T (Ns, 3)."""
    return _DiffSwimMPM3DAutograd.apply(alpha, E, bone, fiber_dir, c1, s1, c2, s2, omega, sim)


def _clip_and_decay_grad(arr_wp: wp.array, decay: float, max_norm: float) -> torch.Tensor:
    t = wp.to_torch(arr_wp).clone()
    if not bool(torch.isfinite(t).all().item()):
        return torch.zeros_like(t)
    t.mul_(decay)
    norm = float(torch.linalg.norm(t).item())
    if norm > max_norm:
        t.mul_(max_norm / (norm + 1e-12))
    return t


class _DiffSwimMPM3DChunkedAutograd(torch.autograd.Function):
    """
    Memory-bounded gradient-checkpointed PyTorch <-> Warp autograd for long 3D underwater
    rollouts. Saves particle-only boundary states (fluid + solid) before each chunk and
    returns solid positions at every chunk end: xs_ckpts of shape (n_chunks, Ns, 3).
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
        sim: DiffSwimMPM3DSim,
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
        sim._init_state0(st_a)

        boundaries = []
        xs_ckpts_list = []
        step = 0
        alpha_sum = float(alpha_c.sum().item()) + 1e-8

        while step < total_steps:
            k_len = min(chunk_steps, total_steps - step)
            xs_cur_t = wp.to_torch(st_a.xs).clone()
            com_x = float((alpha_c * xs_cur_t[:, 0]).sum().item()) / alpha_sum
            sponge_x = float((com_x + 0.5 * sim.cfg.domain_x) % sim.cfg.domain_x)

            boundaries.append((
                step, k_len, sponge_x,
                wp.to_torch(st_a.xf).clone(),
                wp.to_torch(st_a.vf).clone(),
                wp.to_torch(st_a.Cf).clone(),
                wp.to_torch(st_a.Jf).clone(),
                xs_cur_t,
                wp.to_torch(st_a.vs).clone(),
                wp.to_torch(st_a.Cs).clone(),
                wp.to_torch(st_a.Fs).clone(),
            ))
            for s in range(k_len):
                st_a.zero_grid()
                idx = step + s
                sim._launch_substep(
                    st_a, st_b,
                    alpha_wp, E_wp, bone_wp, fiber_wp,
                    c1_wp, s1_wp, c2_wp, s2_wp, omega_wp,
                    sim.t_schedule[idx], sim.ramp_schedule[idx], sponge_x,
                )
                st_a, st_b = st_b, st_a
            xs_ckpts_list.append(wp.to_torch(st_a.xs).clone())
            step += k_len

        sim.last_vs_np = st_a.vs.numpy().copy()
        xs_ckpts = torch.stack(xs_ckpts_list, dim=0)

        ctx.sim = sim
        ctx.boundaries = boundaries
        ctx.carry_decay = float(carry_decay)
        ctx.params = (alpha_c, E_c, bone_c, fiber_c, c1_c, s1_c, c2_c, s2_c, omega_c)
        return xs_ckpts

    @staticmethod
    def backward(ctx, grad_xs_ckpts: torch.Tensor):
        sim: DiffSwimMPM3DSim = ctx.sim
        boundaries = ctx.boundaries
        carry_decay = ctx.carry_decay
        alpha_c, E_c, bone_c, fiber_c, c1_c, s1_c, c2_c, s2_c, omega_c = ctx.params
        grad_xs_ckpts_c = grad_xs_ckpts.detach().contiguous()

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

        carry_gxs = carry_gvs = carry_gCs = carry_gFs = None
        carry_gxf = carry_gvf = carry_gCf = carry_gJf = None

        for chunk_idx in range(len(boundaries) - 1, -1, -1):
            (
                step_start, k_len, sponge_x,
                bxf, bvf, bCf, bJf,
                bxs, bvs, bCs, bFs,
            ) = boundaries[chunk_idx]

            s0 = sim.states[0]
            wp.copy(s0.xf, wp.from_torch(bxf, dtype=wp.vec3))
            wp.copy(s0.vf, wp.from_torch(bvf, dtype=wp.vec3))
            wp.copy(s0.Cf, wp.from_torch(bCf, dtype=wp.mat33))
            wp.copy(s0.Jf, wp.from_torch(bJf, dtype=wp.float32))
            wp.copy(s0.xs, wp.from_torch(bxs, dtype=wp.vec3))
            wp.copy(s0.vs, wp.from_torch(bvs, dtype=wp.vec3))
            wp.copy(s0.Cs, wp.from_torch(bCs, dtype=wp.mat33))
            wp.copy(s0.Fs, wp.from_torch(bFs, dtype=wp.mat33))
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
                        sim.t_schedule[idx], sim.ramp_schedule[idx], sponge_x,
                    )

            tape.zero()
            gxs_end = grad_xs_ckpts_c[chunk_idx].contiguous()
            if carry_gxs is not None:
                gxs_end = (gxs_end + carry_gxs).contiguous()
            wp.copy(sim.states[k_len].xs.grad, wp.from_torch(gxs_end, dtype=wp.vec3))
            if carry_gvs is not None:
                wp.copy(sim.states[k_len].vs.grad, wp.from_torch(carry_gvs.contiguous(), dtype=wp.vec3))
                wp.copy(sim.states[k_len].Cs.grad, wp.from_torch(carry_gCs.contiguous(), dtype=wp.mat33))
                wp.copy(sim.states[k_len].Fs.grad, wp.from_torch(carry_gFs.contiguous(), dtype=wp.mat33))
            if carry_gxf is not None:
                wp.copy(sim.states[k_len].xf.grad, wp.from_torch(carry_gxf.contiguous(), dtype=wp.vec3))
                wp.copy(sim.states[k_len].vf.grad, wp.from_torch(carry_gvf.contiguous(), dtype=wp.vec3))
                wp.copy(sim.states[k_len].Cf.grad, wp.from_torch(carry_gCf.contiguous(), dtype=wp.mat33))
                wp.copy(sim.states[k_len].Jf.grad, wp.from_torch(carry_gJf.contiguous(), dtype=wp.float32))

            tape.backward()

            ga = wp.to_torch(alpha_wp.grad)
            gE = wp.to_torch(E_wp.grad)
            gb = wp.to_torch(bone_wp.grad)
            gf = wp.to_torch(fiber_wp.grad)
            gc1 = wp.to_torch(c1_wp.grad)
            gs1 = wp.to_torch(s1_wp.grad)
            gc2 = wp.to_torch(c2_wp.grad)
            gs2 = wp.to_torch(s2_wp.grad)
            gw = wp.to_torch(omega_wp.grad)

            if all(
                bool(torch.isfinite(g).all().item())
                for g in (ga, gE, gb, gf, gc1, gs1, gc2, gs2, gw)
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

            if chunk_idx > 0 and carry_decay > 0.0:
                carry_gxs = _clip_and_decay_grad(sim.states[0].xs.grad, carry_decay, max_norm=50.0)
                carry_gvs = _clip_and_decay_grad(sim.states[0].vs.grad, carry_decay, max_norm=50.0)
                carry_gCs = _clip_and_decay_grad(sim.states[0].Cs.grad, carry_decay, max_norm=50.0)
                carry_gFs = _clip_and_decay_grad(sim.states[0].Fs.grad, carry_decay, max_norm=50.0)
                carry_gxf = _clip_and_decay_grad(sim.states[0].xf.grad, carry_decay, max_norm=50.0)
                carry_gvf = _clip_and_decay_grad(sim.states[0].vf.grad, carry_decay, max_norm=50.0)
                carry_gCf = _clip_and_decay_grad(sim.states[0].Cf.grad, carry_decay, max_norm=50.0)
                carry_gJf = _clip_and_decay_grad(sim.states[0].Jf.grad, carry_decay, max_norm=50.0)
            else:
                carry_gxs = carry_gvs = carry_gCs = carry_gFs = None
                carry_gxf = carry_gvf = carry_gCf = carry_gJf = None

            tape.zero()
            tape.reset()

        return (
            acc_alpha, acc_E, acc_bone, acc_fiber,
            acc_c1, acc_s1, acc_c2, acc_s2, acc_omega,
            None, None, None,
        )


def run_diff_swim_mpm3d_chunked(
    alpha: torch.Tensor,
    E: torch.Tensor,
    bone: torch.Tensor,
    fiber_dir: torch.Tensor,
    c1: torch.Tensor,
    s1: torch.Tensor,
    c2: torch.Tensor,
    s2: torch.Tensor,
    omega: torch.Tensor,
    sim: DiffSwimMPM3DSim,
    chunk_steps: int = 500,
    carry_decay: float = 0.5,
) -> torch.Tensor:
    """Chunked gradient-checkpointed 3D underwater MLS-MPM rollout returning xs_ckpts (n_chunks, Ns, 3)."""
    return _DiffSwimMPM3DChunkedAutograd.apply(
        alpha, E, bone, fiber_dir, c1, s1, c2, s2, omega, sim, int(chunk_steps), float(carry_decay)
    )
