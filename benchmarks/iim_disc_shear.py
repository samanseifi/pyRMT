"""Soft (visco)elastic disc in plane shear flow, sharp interface.

Channel Lx x Ly = 2 x 1, periodic in x, walls moving at -+U (shear rate gdot = 2U / Ly = 1). A disc of
radius R = 0.125 at the centre, same density and viscosity as the fluid (rho = 1, mu_f = 0.1; particle
Reynolds number rho gdot R^2 / mu_f = 0.16, momentum advection neglected). The flow starts from the
linear shear profile. The disc deforms to a steady inclined shape while its material tank-treads.
Reported: Taylor deformation D = (a - b) / (a + b) and inclination theta of the major axis, from the
second moments of the solid, against the elastic capillary number Ca = mu_f gdot / G_total.

  elastic : neo-Hookean, sigma = mu_s dev(F F^T), mu_s = mu_f gdot / Ca
  sls     : standard linear solid, sigma = mu_s dev(F F^T) + G dev(b_e); mu_s = mu_f gdot / Ca_eq and
            G = mu_s, relaxation time tau = Wi / gdot (relaxing branch in the reference configuration,
            pyRMT.refconf). Wi -> 0: the elastic disc at Ca_eq.

theory(Ca, Wi) gives the exact steady state in unbounded Stokes shear (uniform stress in an ellipse,
Eshelby), for both solids; the channel adds a confinement effect of the walls (2R / Ly = 0.25).

Sharp interface (pyRMT.iim.sharp_step_per, bc = "channel"); the solid fields are transported with the
solid-side velocity (pyRMT.iim.solid_side_velocity). Cached in outputs/iim_shear/.
Usage: python benchmarks/iim_disc_shear.py elastic <Ca> [N = 96] [t_end]
       python benchmarks/iim_disc_shear.py sls <Ca_eq> <Wi> [N = 96] [t_end]
"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from pyRMT.functions import extrapolate_reference_map, advect_reference_map, smoothed_heaviside
from pyRMT.iim import traction_jumps, sharp_step_per, bulk_solid_force_per, second_order_jumps, solid_side_velocity
from pyRMT import refconf as RC
from pyRMT.sharp import extend as _extend, interior_mask as _nb, gform_update, NL, SCHEME

LX, LY, R, XC, YC = 2.0, 1.0, 0.125, 1.0, 0.5
U, MU, RHO = 0.5, 0.1, 1.0; GDOT = 2.0 * U / LY
OUT = os.path.join(ROOT, "outputs", "iim_shear")


def shape(w, Xc, Yc):
    """Taylor deformation and inclination (degrees) of the major axis from the second moments."""
    m = w.sum(); mx = (w * Xc).sum() / m; my = (w * Yc).sum() / m
    Ixx = (w * (Xc - mx) ** 2).sum(); Iyy = (w * (Yc - my) ** 2).sum(); Ixy = (w * (Xc - mx) * (Yc - my)).sum()
    l1 = 0.5 * (Ixx + Iyy) + np.sqrt(0.25 * (Ixx - Iyy) ** 2 + Ixy ** 2); l2 = Ixx + Iyy - l1
    D = (np.sqrt(l1) - np.sqrt(l2)) / (np.sqrt(l1) + np.sqrt(l2))
    return D, np.degrees(0.5 * np.arctan2(2.0 * Ixy, Ixx - Iyy)), mx, my


def run(N, mu_s, G=0.0, tau=np.inf, t_end=6.0, dt_scale=1.0, snap_times=()):
    Ny, Nx, h = N, int(round(LX / LY * N)), LY / N
    xc = (np.arange(Nx) + 0.5) * h; yc = (np.arange(Ny) + 0.5) * h; Xc, Yc = np.meshgrid(xc, yc)
    Xg, Yg = np.meshgrid(np.arange(Nx) * h, np.arange(Ny) * h)
    phi0 = lambda a, b: np.hypot(a - XC, b - YC) - R
    u = GDOT * (Yc - 0.5 * LY); v = np.zeros((Ny, Nx))          # u: face left of cell i (periodic); v: row 0 = wall face
    phi = phi0(Xc, Yc); sm = (phi <= 0).astype(float)
    X1, X2 = extrapolate_reference_map(Xc * sm, Yc * sm, phi, h, h, NL)
    zero = np.zeros((Ny, Nx)); p11, p12, p22 = zero.copy(), zero.copy(), zero.copy()
    nu = MU / RHO; cs = np.sqrt((mu_s + G) / RHO)
    dt = dt_scale * min(0.25 * h / cs, 0.4 * h / U); n = int(np.ceil(t_end / dt - 1e-9)); dt = t_end / n
    Gp = (zero.copy(), zero.copy()); wc = 4.0 * h; hist = []; snaps = []; sq = sorted(snap_times); Jm = J2 = None
    A0 = None; t0 = time.perf_counter()
    for k in range(n):
        uc = 0.5 * (u + np.roll(u, -1, 1)); vw = np.vstack([v, np.zeros((1, Nx))]); vc = 0.5 * (vw[:-1] + vw[1:])
        phi = phi0(X1, X2); sm = (phi <= 0).astype(float); X1o, X2o = X1.copy(), X2.copy()
        if Jm is not None:                                      # solid-side velocity for the transport
            uc, vc = solid_side_velocity(np.hstack([u, u[:, :1]]), vw, phi, Jm, h, J2=J2)
        X1 = advect_reference_map(X1, uc, vc, Xg, Yg, dt, h, h, phi, SCHEME, wc) * sm
        X2 = advect_reference_map(X2, uc, vc, Xg, Yg, dt, h, h, phi, SCHEME, wc) * sm
        X1, X2 = extrapolate_reference_map(X1, X2, phi, h, h, NL)
        phi = phi0(X1, X2); ins = phi <= 0; near = phi < (NL - 1) * h; kp = _nb(ins, False)
        f11, f12, f22 = RC.finger(zero, zero, zero, X1, X2, h); trf = 0.5 * (f11 + f22)
        S = [mu_s * (f11 - trf), mu_s * f12, mu_s * (f22 - trf)]
        if G > 0:
            p11, p12, p22, _, braw = gform_update(p11, p12, p22, X1o, X2o, X1, X2, uc, vc, Xg, Yg, dt, h, phi, tau, wc)
            trb = 0.5 * (braw[0] + braw[2])
            S = [S[0] + G * (braw[0] - trb), S[1] + G * braw[1], S[2] + G * (braw[2] - trb)]
        S1, S2, S3 = (np.where(near, a, 0.0) for a in _extend(S, kp, h))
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
            print(f"  [shear N={N}: non-finite at t={(k + 1) * dt:.4f}]", flush=True); break
        if k % 5 == 0 or k == n - 1 or (sq and (k + 1) * dt >= sq[0] - 1e-12):
            w = 1.0 - smoothed_heaviside(phi, 1.5 * h); D, th, mx, my = shape(w, Xc, Yc); A0 = A0 or w.sum()
            det = np.gradient(X1, h, axis=1) * np.gradient(X2, h, axis=0) - np.gradient(X1, h, axis=0) * np.gradient(X2, h, axis=1)
            mi = phi < -2 * h; Jc = 1.0 / np.where(np.abs(det) > 1e-12, det, 1e-12)
            hist.append(((k + 1) * dt, D, th, w.sum() / A0 - 1.0, mx, my, Jc[mi].min(), Jc[mi].max()))
            while sq and (k + 1) * dt >= sq[0] - 1e-12:
                snaps.append(dict(t=sq.pop(0), phi=phi.copy(), X1=X1.copy(), X2=X2.copy(), uc=0.5 * (u + np.roll(u, -1, 1)),
                                  vc=0.5 * (np.vstack([v, np.zeros((1, Nx))])[:-1] + np.vstack([v, np.zeros((1, Nx))])[1:]), p=p.copy()))
    print(f"  shear N={N} mu_s={mu_s:g} G={G:g} tau={tau:g}: {n} steps, {time.perf_counter() - t0:.0f}s", flush=True)
    return (np.array(hist), snaps) if snap_times else np.array(hist)


def set_geometry(radius, lx):
    """Disc radius and channel length (channel height 1); the default is R = 0.125, Lx = 2."""
    global R, LX, XC
    R, LX, XC = radius, lx, 0.5 * lx


def cached(kind, Ca, Wi=None, N=96, t_end=None):
    os.makedirs(OUT, exist_ok=True); gt = "" if (R, LX) == (0.125, 2.0) else f"_R{R:g}_L{LX:g}"
    if kind == "elastic":
        fn = os.path.join(OUT, f"elastic_Ca{Ca:g}_N{N}{gt}.npy"); t_end = t_end or 6.0
        args = dict(mu_s=MU * GDOT / Ca)
    else:
        fn = os.path.join(OUT, f"sls_Ca{Ca:g}_Wi{Wi:g}_N{N}{gt}.npy"); t_end = t_end or max(8.0, 5.0 * Wi / GDOT)
        args = dict(mu_s=MU * GDOT / Ca, G=MU * GDOT / Ca, tau=Wi / GDOT)
    if os.path.isfile(fn):
        return np.load(fn)
    r = run(N, t_end=t_end, **args); np.save(fn, r); return r


def theory(Ca, Wi=None, g_ratio=1.0):
    """Exact steady state in unbounded Stokes shear (equal viscosities): D, theta (degrees), and the
    tank-treading rate nu / gdot.

    The steady particle is an ellipse (semi-axes a > b, r = a / b, inclination theta) whose material
    circulates with the uniform velocity gradient L = [[0, -nu r], [nu / r, 0]] in the frame of its
    axes. The solid stress is then uniform: mu_s dev(B) with B = diag(r, 1 / r) for the equilibrium
    branch, plus G dev(b_e) with b_e the steady solution of the upper-convected Maxwell equation
    L b + b L^T = (b - I) / tau. A uniform stress in an ellipse is an Eshelby inclusion with
    eigen-strain-rate e* = -dev(sigma_s) / (2 mu); in the incompressible plane problem the interior
    strain rate and spin are
        D11 = Dinf11 + 2 r / (1 + r)^2 e*11,   D12 = Dinf12 + (1 + r^2) / (1 + r)^2 e*12,
        w   = winf - (r - 1) / (r + 1) e*12,
    and they must equal those of L. For the neo-Hookean disc this reduces to
        sin(2 theta) = D / Ca,   cos(2 theta) = 2 D / (1 + D^2),   D = (r - 1) / (r + 1)
    (the plane analogue of Roscoe's solution). Ca = mu gdot / mu_s; Wi = gdot tau; G = g_ratio mu_s."""
    from scipy.optimize import fsolve
    mu, gd = 1.0, 1.0; mu_s = mu * gd / Ca; G = 0.0 if Wi is None else g_ratio * mu_s; tau = None if Wi is None else Wi / gd

    def res(x):
        r, th, nu = x; L = np.array([[0.0, -nu * r], [nu / r, 0.0]])
        sig = mu_s * np.array([[0.5 * (r - 1 / r), 0.0], [0.0, -0.5 * (r - 1 / r)]])
        if G > 0:
            # unknowns b11, b12, b22 of  L b + b L^T - (b - I) / tau = 0
            M = np.array([[-1 / tau, 2 * L[0, 1], 0.0], [L[1, 0], -1 / tau, L[0, 1]], [0.0, 2 * L[1, 0], -1 / tau]])
            b11, b12, b22 = np.linalg.solve(M, [-1 / tau, 0.0, -1 / tau])
            sig = sig + G * np.array([[0.5 * (b11 - b22), b12], [b12, -0.5 * (b11 - b22)]])
        e11, e12 = -sig[0, 0] / (2 * mu), -sig[0, 1] / (2 * mu)
        return [0.5 * gd * np.sin(2 * th) + 2 * r / (1 + r) ** 2 * e11,
                0.5 * gd * np.cos(2 * th) + (1 + r * r) / (1 + r) ** 2 * e12 - 0.5 * nu * (1 / r - r),
                -0.5 * gd - (r - 1) / (r + 1) * e12 - 0.5 * nu * (1 / r + r)]
    r, th, nu = fsolve(res, [1.0 + 2 * Ca, np.pi / 4 - 0.3 * Ca, -0.5], xtol=1e-13)
    return (r - 1) / (r + 1), np.degrees(th), nu


def steady(h, frac=0.2):
    """Mean and half-range of D and theta over the last `frac` of the run."""
    m = h[:, 0] >= (1 - frac) * h[-1, 0]
    return h[m, 1].mean(), 0.5 * np.ptp(h[m, 1]), h[m, 2].mean(), 0.5 * np.ptp(h[m, 2])


if __name__ == "__main__":
    if "--small" in sys.argv:                 # half the radius in a channel of length 1: confinement check
        sys.argv.remove("--small"); set_geometry(0.0625, 1.0)
    kind = sys.argv[1]; Ca = float(sys.argv[2])
    if kind == "elastic":
        N = int(sys.argv[3]) if len(sys.argv) > 3 else 96; T = float(sys.argv[4]) if len(sys.argv) > 4 else None
        h = cached(kind, Ca, N=N, t_end=T); lab = f"elastic Ca={Ca:g}"
    else:
        Wi = float(sys.argv[3]); N = int(sys.argv[4]) if len(sys.argv) > 4 else 96; T = float(sys.argv[5]) if len(sys.argv) > 5 else None
        h = cached(kind, Ca, Wi, N=N, t_end=T); lab = f"sls Ca_eq={Ca:g} Wi={Wi:g}"
    D, dD, th, dth = steady(h)
    Dt, tht, _ = theory(Ca, None if kind == "elastic" else Wi)
    print(f"shear {lab} N={N} R={R:g}: unbounded theory D {Dt:.4f} theta {tht:.2f} | t_end {h[-1, 0]:.2f}  D {D:.4f} (+-{dD:.1e})  theta {th:.2f} deg (+-{dth:.1e})  area {100 * h[-1, 3]:+.3f}%  "
          f"J [{h[:, 6].min():.3f}, {h[:, 7].max():.3f}]  centroid drift {np.hypot(h[-1, 4] - XC, h[-1, 5] - YC):.1e}")
