"""Hollow disc (ring) in plane shear flow -- the benchmark of Casquero et al. (2018), Sec. 5.3.

Channel Lx x Ly = 0.0032 x 0.0016, periodic in x, no-slip walls moving at +-0.08 (shear rate 100).
Ring of inner diameter 0.0009 and outer diameter 0.0015 centred at (0.0016, 0.0008); fluid inside
the hole and outside. rho = 1, mu = 0.012 in both phases, incompressible neo-Hookean solid with
shear modulus G = 20 (sigma = G dev(F F^T)). Fluid and solid start at rest. Sharp interface
(pyRMT.iim.sharp_step_per, bc = "channel"); the stress comes from the reference map (the elastic
limit of pyRMT.refconf). Momentum advection is neglected: the particle Reynolds number is 9.4e-3.
The step is the explicit elastic limit dt = 0.25 h / c_s, c_s = sqrt(G / rho).

Records t, inclination angle (degrees; minor principal axis of inertia of the solid against the
horizontal, as in Casquero et al.), Taylor deformation of the outer boundary, kinetic energy and
solid area; cached in outputs/iim_ring/ring_Ny<Ny>_t<t>.npy.
Usage: python benchmarks/iim_ring_shear.py <Ny> [t_end = 0.3]
"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from pyRMT.functions import extrapolate_reference_map, advect_reference_map, smoothed_heaviside
from pyRMT.iim import traction_jumps, sharp_step_per, bulk_solid_force_per, second_order_jumps
from pyRMT import refconf as RC
import pyRMT.iim as _I
# Near a wall the fluid film between the interface and the wall is not resolved when the interface is
# within about a cell of it (no normal-velocity unknown in the film), and a sharp pressure jump there is
# unstable. Within two cells of a y-wall the pressure jump is not imposed sharply (local fallback).
_I.NEAR_WALL_OFF = {"pj"}; _I.NEAR_WALL_ROWS = 2
from pyRMT.sharp import extend as _extend, interior_mask as _nb, NL, SCHEME

LX, LY, RI, RO, XC, YC = 0.0032, 0.0016, 0.00045, 0.00075, 0.0016, 0.0008
U, MU, G, RHO = 0.08, 0.012, 20.0, 1.0
OUT = os.path.join(ROOT, "outputs", "iim_ring")


def phi0(a, b):
    r = np.hypot(a - XC, b - YC)
    return np.maximum(r - RO, RI - r)            # < 0 in the ring, > 0 in the hole and outside


def inclination(w, Xc, Yc):
    """Angle (degrees) between the minor principal axis of inertia of the solid and the horizontal."""
    m = w.sum(); mx = (w * Xc).sum() / m; my = (w * Yc).sum() / m
    Jxx = (w * (Yc - my) ** 2).sum(); Jyy = (w * (Xc - mx) ** 2).sum(); Jxy = -(w * (Xc - mx) * (Yc - my)).sum()
    lam, vec = np.linalg.eigh(np.array([[Jxx, Jxy], [Jxy, Jyy]]))
    ax = vec[:, 0]                                    # axis of the SMALLEST moment of inertia
    ang = np.degrees(np.arctan2(ax[1], ax[0]))
    return (ang + 90.0) % 180.0 - 90.0


def run(Ny, t_end=0.3, dt_scale=1.0):
    Nx = 2 * Ny; h = LY / Ny
    xc = (np.arange(Nx) + 0.5) * h; yc = (np.arange(Ny) + 0.5) * h; Xc, Yc = np.meshgrid(xc, yc)
    Xg, Yg = np.meshgrid(np.arange(Nx) * h, np.arange(Ny) * h)
    u = np.zeros((Ny, Nx)); v = np.zeros((Ny, Nx))      # u: face i left of cell i (periodic); v: row 0 = wall face
    phi = phi0(Xc, Yc); sm = (phi <= 0).astype(float)
    X1, X2 = extrapolate_reference_map(Xc * sm, Yc * sm, phi, h, h, NL)
    zero = np.zeros((Ny, Nx)); nu = MU / RHO
    dt = 0.25 * h / np.sqrt(G / RHO) * dt_scale; n = int(np.ceil(t_end / dt - 1e-9)); dt = t_end / n
    Gp = (zero.copy(), zero.copy()); wc = 4.0 * h; hist = []; t0 = time.perf_counter()
    for k in range(n):
        uc = 0.5 * (u + np.roll(u, -1, 1)); vup = np.vstack([v[1:], np.zeros((1, Nx))]); vc = 0.5 * (v + vup)
        phi = phi0(X1, X2); sm = (phi <= 0).astype(float)
        X1 = advect_reference_map(X1, uc, vc, Xg, Yg, dt, h, h, phi, SCHEME, wc) * sm
        X2 = advect_reference_map(X2, uc, vc, Xg, Yg, dt, h, h, phi, SCHEME, wc) * sm
        X1, X2 = extrapolate_reference_map(X1, X2, phi, h, h, NL)
        phi = phi0(X1, X2); ins = phi <= 0; near = np.abs(phi) < (NL - 1) * h
        b11, b12, b22 = RC.finger(zero, zero, zero, X1, X2, h)              # b = F F^T (elastic limit)
        tr = 0.5 * (b11 + b22)
        S = _extend([G * (b11 - tr), G * b12, G * (b22 - tr)], _nb(ins, False), h)
        S1, S2, S3 = (np.where(near, a, 0.0) for a in S)
        Jm = traction_jumps(phi, S1, S2, S3, MU)
        fb = bulk_solid_force_per(phi, S1, S2, S3, h, h, mode="face")
        dsx = np.gradient(S1, h, axis=1) + np.gradient(S2, h, axis=0)
        dsy = np.gradient(S2, h, axis=1) + np.gradient(S3, h, axis=0)
        J2 = second_order_jumps(phi, Jm, dsx, dsy, mu=MU, h=h)
        kw = dict(f_u=fb[0], f_v=fb[1], J2=J2, bc="channel", U_lid=U, conserve=False)
        if k == 0:
            for _ in range(3):
                _, _, _, Gp = sharp_step_per(u, v, h, h, dt, nu, RHO, None, None, phi, Jm, G_old=Gp, **kw)
        u, v, p, Gp = sharp_step_per(u, v, h, h, dt, nu, RHO, None, None, phi, Jm, G_old=Gp, **kw)
        v[0, :] = 0.0
        if not np.all(np.isfinite(u)):
            print(f"  [ring Ny={Ny}: non-finite at t={(k + 1) * dt:.4f}]", flush=True); break
        if k % 10 == 0 or k == n - 1:
            w = 1.0 - smoothed_heaviside(phi, 1.5 * h)
            r = np.hypot(Xc - XC, Yc - YC); wo = 1.0 - smoothed_heaviside(np.hypot(X1 - XC, X2 - YC) - RO, 1.5 * h)
            Io = [(wo * (Xc - (wo * Xc).sum() / wo.sum()) ** 2).sum(), (wo * (Yc - (wo * Yc).sum() / wo.sum()) ** 2).sum()]
            hist.append(((k + 1) * dt, inclination(w, Xc, Yc), 0.5 * np.sum(uc ** 2 + vc ** 2) * h * h, w.sum() * h * h))
    print(f"  ring Ny={Ny}: {n} steps, {time.perf_counter() - t0:.0f}s", flush=True)
    return np.array(hist)


def cached(Ny, t_end=0.3):
    os.makedirs(OUT, exist_ok=True); fn = os.path.join(OUT, f"ring_Ny{Ny}_t{t_end:g}_nwfb.npy")
    if os.path.isfile(fn):
        return np.load(fn)
    r = run(Ny, t_end); np.save(fn, r); return r


if __name__ == "__main__":
    Ny = int(sys.argv[1]); T = float(sys.argv[2]) if len(sys.argv) > 2 else 0.3
    r = cached(Ny, T)
    print(f"ring Ny={Ny}: t_end {r[-1, 0]:.4f}  final angle {r[-1, 1]:.2f} deg  area drift {r[-1, 3] / r[0, 3] - 1:+.2e}")
