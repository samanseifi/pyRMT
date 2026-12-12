"""Diagnostics for the conformation-stress instability of the sharp scheme at mu_f = 1e-3
(Jain disc-in-TG, N = 64). Variants of iim_tg_cases.run (conformation branch, G = 1, tau = inf):
  base     : as in the paper driver (stretch only where the 3x3 neighbourhood is solid, extend)
  allsolid : stretch every solid cell, extend from all solid cells
  five     : stretch/extend from cells whose 5-point stencil is solid
  passive  : stress from the reference map (mu_s = 1); psi advanced alongside but not used
  kinkL    : stretch every solid cell with a solid-side velocity gradient: at fluid points within
             3 cells of the interface the velocity is replaced by its continuation from the solid,
             u_s = u - d [du/dn] (d = phi/|grad phi|, the jump from the previous step's traction)
Records per step: KE, W, max|psi| in the interior (phi < -3h) and in the band (-3h <= phi),
the grid-scale content of psi (max |psi - 3x3 mean| over the solid) and |psi - log(FF^T)|.
Usage: python scripts/diag/conf_instability.py <variant> [N=64] [t_end=0.4]
"""
import os, sys
import numpy as np
from scipy import ndimage as ndi
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); B = os.path.join(ROOT, "benchmarks")
sys.path.insert(0, ROOT); sys.path.insert(0, B)
from pyRMT.mac import momentum_predictor_freeslip, poisson_eigs_neumann, cell_velocity_gradient
from pyRMT.functions import extrapolate_reference_map, advect_reference_map, advance_conformation, solid_cauchy_stress
from pyRMT.viscoelastic import logconf_local_step_strang, sym_exp
from pyRMT.iim import traction_jumps, sharp_step_per, bulk_solid_force_per, second_order_jumps
from pyRMT.sharp import extend as _extend, interior_mask as _nb, NL, SCHEME
from iim_tg_cases import _FFt


def solid_side_velocity(u, v, phi, Jm, h):
    """Face velocities with the fluid-side values within 3 cells of the interface replaced by the
    continuation of the solid-side velocity, u_s = u - d [du/dn], d the distance into the fluid."""
    gy, gx = np.gradient(phi, h); g = np.sqrt(gx ** 2 + gy ** 2) + 1e-12; nx, ny = gx / g, gy / g
    d = phi / g
    an_u = Jm["ux"] * nx + Jm["uy"] * ny; an_v = Jm["vx"] * nx + Jm["vy"] * ny   # [du/dn], [dv/dn]
    us, vs = u.copy(), v.copy()
    fa = lambda f, ax: 0.5 * (f + np.roll(f, 1, ax))           # centre -> face left/below
    for F, a, ax in ((us, an_u, 1), (vs, an_v, 0)):
        df = fa(d, ax); af = fa(a, ax); m = (df > 0) & (df < 3 * h)
        if ax == 1: F[:, :-1] = np.where(m, F[:, :-1] - df * af, F[:, :-1])
        else:       F[:-1, :] = np.where(m, F[:-1, :] - df * af, F[:-1, :])
    return us, vs


def logm2(a, b, c):
    """matrix log of the symmetric 2x2 [[a,b],[b,c]] (SPD)"""
    tr = 0.5 * (a + c); d = np.sqrt(0.25 * (a - c) ** 2 + b * b); l1, l2 = tr + d, tr - d
    th = 0.5 * np.arctan2(2 * b, a - c); co, si = np.cos(th), np.sin(th)
    L1, L2 = np.log(np.maximum(l1, 1e-12)), np.log(np.maximum(l2, 1e-12))
    return L1 * co * co + L2 * si * si, (L1 - L2) * co * si, L1 * si * si + L2 * co * co


def run(var, N, t_end, R=0.2, mu_f=1e-3, psi0=0.05, kw=2, G=1.0):
    rho = 1.0; nu = mu_f; h = 1.0 / N; xc = (np.arange(N) + 0.5) * h; Xc, Yc = np.meshgrid(xc, xc)
    Xg, Yg = np.meshgrid(np.arange(N) * h, np.arange(N) * h)
    xf = np.arange(N + 1) * h; Xu, Yu = np.meshgrid(xf, xc); Xv, Yv = np.meshgrid(xc, xf); k = kw * np.pi
    u = psi0 * k * np.sin(k * Xu) * np.cos(k * Yu); v = -psi0 * k * np.cos(k * Xv) * np.sin(k * Yv)
    u[:, 0] = u[:, -1] = 0.0; v[0, :] = v[-1, :] = 0.0
    phi0 = lambda a, b: np.hypot(a - 0.5, b - 0.5) - R
    phi = phi0(Xc, Yc); sm = (phi <= 0).astype(float)
    X1, X2 = extrapolate_reference_map(Xc * sm, Yc * sm, phi, h, h, NL)
    p11 = np.zeros((N, N)); p12 = np.zeros((N, N)); p22 = np.zeros((N, N)); eig = poisson_eigs_neumann(N, N, h, h)
    dt0 = min(0.25 * h / (psi0 * k), 0.25 * h / np.sqrt(G)); n = int(np.ceil(t_end / dt0 - 1e-9)); dt = t_end / n
    Gp = (np.zeros((N, N)), np.zeros((N, N))); wc = 4.0 * h; rec = []
    for s in range(n):
        uc = 0.5 * (u[:, :-1] + u[:, 1:]); vc = 0.5 * (v[:-1, :] + v[1:, :])
        phi = phi0(X1, X2); sm = (phi <= 0).astype(float)
        X1 = advect_reference_map(X1, uc, vc, Xg, Yg, dt, h, h, phi, SCHEME, wc) * sm
        X2 = advect_reference_map(X2, uc, vc, Xg, Yg, dt, h, h, phi, SCHEME, wc) * sm
        X1, X2 = extrapolate_reference_map(X1, X2, phi, h, h, NL)
        phi = phi0(X1, X2); ins = phi <= 0; near = phi < (NL - 1) * h
        p11, p12, p22 = advance_conformation(p11, p12, p22, uc, vc, Xg, Yg, dt, h, h, phi, SCHEME, wc, NL)
        if var == "extU":                         # gradient of the solid velocity extended by least squares
            ucx = 0.5 * (u[:, :-1] + u[:, 1:]); vcx = 0.5 * (v[:-1, :] + v[1:, :])
            ue, ve = _extend([ucx, vcx], _nb(ins, False), h)
            L11 = np.gradient(ue, h, axis=1); L12 = np.gradient(ue, h, axis=0)
            L21 = np.gradient(ve, h, axis=1); L22 = np.gradient(ve, h, axis=0)
            dv = 0.5 * (L11 + L22); L11 = L11 - dv; L22 = L22 - dv          # keep tr L = 0
        elif var == "kinkL" and s > 0:
            us, vs = solid_side_velocity(u, v, phi, Jm, h); L11, L12, L21, L22 = cell_velocity_gradient(us, vs, h, h)
        else:
            L11, L12, L21, L22 = cell_velocity_gradient(u, v, h, h)
        p11, p12, p22 = logconf_local_step_strang(p11, p12, p22, L11, L12, L21, L22, np.inf, dt)
        keep = {"base": _nb(ins, True), "passive": _nb(ins, True), "allsolid": ins, "five": _nb(ins, False), "kinkL": ins, "extU": ins}[var]
        p11, p12, p22 = _extend([p11, p12, p22], keep, h)
        if var == "passive":
            sxx, sxy, syy, _ = solid_cauchy_stress(X1, X2, h, h, G, 0.0, phi, isochoric=True, detg_clamp=3.0)
            trs = 0.5 * (sxx + syy); S1, S2, S3 = _extend([sxx - trs, sxy, syy - trs], _nb(ins, False), h)
        else:
            b11, b12, b22 = sym_exp(p11, p12, p22); tr = 0.5 * (b11 + b22)
            S1, S2, S3 = G * (b11 - tr), G * b12, G * (b22 - tr)
        S1 = np.where(near, S1, 0.0); S2 = np.where(near, S2, 0.0); S3 = np.where(near, S3, 0.0)
        Jm = traction_jumps(phi, S1, S2, S3, rho * nu); fb = bulk_solid_force_per(phi, S1, S2, S3, h, h, mode="face")
        dsx = np.gradient(S1, h, axis=1) + np.gradient(S2, h, axis=0); dsy = np.gradient(S2, h, axis=1) + np.gradient(S3, h, axis=0)
        J2 = second_order_jumps(phi, Jm, dsx, dsy, mu=rho * nu, h=h)
        ua, va = momentum_predictor_freeslip(u, v, 0.0, h, h, dt); kw_ = dict(f_u=fb[0], f_v=fb[1], J2=J2, bc="freeslip")
        if s == 0:
            for _ in range(3):
                _, _, _, Gp = sharp_step_per(ua[:, :-1], va[:-1, :], h, h, dt, nu, rho, None, eig, phi, Jm, G_old=Gp, **kw_)
        un, vn, p, Gp = sharp_step_per(ua[:, :-1], va[:-1, :], h, h, dt, nu, rho, None, eig, phi, Jm, G_old=Gp, **kw_)
        u[:, :-1] = un; v[:-1, :] = vn
        if not np.all(np.isfinite(un)) or np.abs(un).max() > 10:
            print(f"  [{var}: blew up at t={(s + 1) * dt:.3f}]", flush=True); break
        pm = np.sqrt(p11 ** 2 + 2 * p12 ** 2 + p22 ** 2); inner = phi < -3 * h; band = ins & ~inner
        hf = np.abs(p11 - ndi.uniform_filter(p11, 3)) + np.abs(p12 - ndi.uniform_filter(p12, 3))
        f11, f12, f22, J = _FFt(X1, X2, h); q11, q12, q22 = logm2(f11, f12, f22)
        dpsi = np.sqrt((p11 - q11) ** 2 + 2 * (p12 - q12) ** 2 + (p22 - q22) ** 2)
        uc = 0.5 * (u[:, :-1] + u[:, 1:]); vc = 0.5 * (v[:-1, :] + v[1:, :])
        # grid-scale content of the velocity in the solid (odd-even mode)
        uhf = np.abs(uc - ndi.uniform_filter(uc, 3)) + np.abs(vc - ndi.uniform_filter(vc, 3))
        rec.append(((s + 1) * dt, 0.5 * np.sum(uc ** 2 + vc ** 2) * h * h, pm[inner].max(), pm[band].max(),
                    hf[inner].max(), hf[band].max(), dpsi[inner].max(), dpsi[band].max(),
                    uhf[inner].max(), uhf[band].max(), uhf[~ins & (phi < 3 * h)].max()))
    return np.array(rec)


if __name__ == "__main__":
    var = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 64; T = float(sys.argv[3]) if len(sys.argv) > 3 else 0.4
    r = run(var, N, T); os.makedirs(os.path.join(ROOT, "outputs", "diag"), exist_ok=True)
    np.save(os.path.join(ROOT, "outputs", "diag", f"conf_{var}_N{N}.npy"), r)
    print(f"{var} N={N}: reached t={r[-1, 0]:.3f}")
    for i in np.linspace(0, len(r) - 1, 9).astype(int):
        print("  t=%.3f KE %.4f |psi| in %.3f band %.3f | hf psi in %.2e band %.2e | psi-logFF in %.2e band %.2e | hf u in %.2e band %.2e fluid %.2e" % tuple(r[i]))
