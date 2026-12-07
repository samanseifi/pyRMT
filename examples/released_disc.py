"""Minimal sharp-interface simulation: a stretched neo-Hookean disc released in a periodic box.

The disc starts stretched by 15% along x (area preserved), recoils towards a circle and oscillates
while the fluid damps it. Every step of pyRMT's sharp-interface scheme appears once:
transport of the reference map, stress, interface jumps, and the sharp momentum/pressure step.
Usage: python examples/released_disc.py [N=64] [t_end=0.6]
"""
import sys
import numpy as np
from pyRMT.mac import poisson_eigs_periodic, lap_eigs_periodic, momentum_predictor_periodic_imex
from pyRMT.functions import extrapolate_reference_map, advect_reference_map, solid_cauchy_stress, smoothed_heaviside
from pyRMT.iim import sharp_step_per, solid_side_velocity
from pyRMT.sharp import NL, SCHEME, extend, interior_mask, interface_jumps

N = int(sys.argv[1]) if len(sys.argv) > 1 else 64
t_end = float(sys.argv[2]) if len(sys.argv) > 2 else 0.6
rho, nu, mu_s, R, c, stretch = 1.0, 0.05, 0.5, 0.15, (0.5, 0.5), 1.15

h = 1.0 / N
xc = (np.arange(N) + 0.5) * h; X, Y = np.meshgrid(xc, xc)                 # cell centres
Xg, Yg = np.meshgrid(np.arange(N) * h, np.arange(N) * h)                  # index coordinates (transport)
phi0 = lambda a, b: np.hypot(a - c[0], b - c[1]) - R                     # the solid in the reference configuration

# reference map of the stretched disc, extended NL layers beyond the solid
X1 = c[0] + (X - c[0]) / stretch; X2 = c[1] + (Y - c[1]) * stretch
phi = phi0(X1, X2); m = (phi <= 0).astype(float)
X1, X2 = extrapolate_reference_map(X1 * m, X2 * m, phi, h, h, NL)

u = np.zeros((N, N)); v = np.zeros((N, N))                               # periodic MAC faces
leig, peig = lap_eigs_periodic(N, N, h, h), poisson_eigs_periodic(N, N, h, h)
dt = 0.25 * h / np.sqrt(mu_s / rho); nstep = int(round(t_end / dt)); dt = t_end / nstep
G = (np.zeros((N, N)), np.zeros((N, N)))                                  # pressure gradient (incremental form)
J = J2 = None

for k in range(nstep):
    # 1. transport the reference map with the velocity continued from the solid side
    if J is None:
        uc = 0.5 * (u + np.roll(u, -1, 1)); vc = 0.5 * (v + np.roll(v, -1, 0))
    else:
        uc, vc = solid_side_velocity(u, v, phi, J, h, J2=J2, periodic=True)
    phi = phi0(X1, X2); m = (phi <= 0).astype(float)
    X1 = advect_reference_map(X1, uc, vc, Xg, Yg, dt, h, h, phi, SCHEME) * m
    X2 = advect_reference_map(X2, uc, vc, Xg, Yg, dt, h, h, phi, SCHEME) * m
    X1, X2 = extrapolate_reference_map(X1, X2, phi, h, h, NL)
    phi = phi0(X1, X2)

    # 2. solid stress from the cells whose stencil is inside the solid, extended smoothly
    sxx, sxy, syy, _ = solid_cauchy_stress(X1, X2, h, h, mu_s, 0.0, phi, isochoric=True, detg_clamp=3.0)
    S1, S2, S3 = extend([sxx, sxy, syy], interior_mask(phi <= 0), h)

    # 3. interface jumps, then the sharp step: explicit advection, implicit viscosity, projection
    J, (fu, fv), J2 = interface_jumps(phi, S1, S2, S3, rho * nu, h)
    ua, va = momentum_predictor_periodic_imex(u, v, 0.0, h, h, dt, leig)
    sweeps = 4 if k == 0 else 1                                           # settle the initial pressure gradient
    for _ in range(sweeps):
        un, vn, p, G = sharp_step_per(ua, va, h, h, dt, nu, rho, leig, peig, phi, J, f_u=fu, f_v=fv, J2=J2, G_old=G)
    u, v = un, vn

    if (k + 1) % max(1, nstep // 6) == 0 or k == nstep - 1:
        w = 1.0 - smoothed_heaviside(phi, 1.5 * h)                        # smooth solid indicator
        mx, my = (w * X).sum() / w.sum(), (w * Y).sum() / w.sum()
        Ixx, Iyy, Ixy = (w * (X - mx) ** 2).sum(), (w * (Y - my) ** 2).sum(), (w * (X - mx) * (Y - my)).sum()
        l1 = 0.5 * (Ixx + Iyy) + np.sqrt(0.25 * (Ixx - Iyy) ** 2 + Ixy ** 2); l2 = Ixx + Iyy - l1
        D = (np.sqrt(l1) - np.sqrt(l2)) / (np.sqrt(l1) + np.sqrt(l2))     # Taylor deformation (a-b)/(a+b)
        ke = 0.5 * np.mean(u ** 2 + v ** 2)
        print(f"t = {(k + 1) * dt:5.3f}   kinetic energy {ke:.3e}   deformation D {D:.4f}   area {w.sum() * h * h:.6f}")
