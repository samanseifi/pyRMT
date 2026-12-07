"""Sharp-interface (RM-IIM) runs of the four-cell Taylor-Green disc cases of the paper.

Free-slip unit box, stream function psi0 sin(k x) sin(k y), k = kw*pi, disc of radius R at the
extensional centre (0.5, 0.5). The solid stress is
    sigma_s = mu_s dev(F F^T)      (equilibrium branch, from the reference map; omitted if mu_s = 0)
            + G dev(b_e)           (log-conformation branch, relaxation time tau)
imposed through the interface jump conditions of pyRMT.iim (bc = "freeslip"), as in
iim_vortex_disc.run_sharp. Cases:
    jain : Jain, Kamrin & Mani (2019) disc in TG -- R=0.2, mu_f=1e-3, psi0=0.05, kw=2,
           conformation branch only, G=1, tau=inf, t<=1
    sls  : standard linear solid -- R=0.2, mu_f=0.01, psi0=0.2, kw=2, mu_s=0.5, G=1.5, tau given, t<=2
    jain_rm : the jain case with the stress from the reference map (neo-Hookean mu_s=1). With the
           conformation stress the sharp scheme is unstable at this viscosity (blow-up at t~0.33 at
           N=64 and t~0.2 at N=128, independent of the step; stable at mu_f=1e-2).
    neo  : the sls flow with a neo-Hookean solid mu_s=2 (the tau->inf check of the sls case)
History columns: t, KE, W, area, Taylor D, dissipation rate (smoothed off-diagonal gradients), dissipation
rate (compact MAC form, use this one; caches without it predate 2026-12-04).
Energies: KE over the box; stored elastic energy W = sum of (mu/2)(tr b - 2 - ln det b) per branch,
weighted by the smooth solid indicator 1 - H(phi, 2h). Also the smooth-weight solid area.
Runs are cached in outputs/iim_tg/<case>[_tau<tau>]_N<N>.npz (history + snapshots).

Usage: python benchmarks/iim_tg_cases.py <case> <N> [tau]
"""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pyRMT.mac import momentum_predictor_freeslip, poisson_eigs_neumann, cell_velocity_gradient
from pyRMT.functions import (extrapolate_reference_map, advect_reference_map, advance_conformation, transport_keep_mask,
                             solid_cauchy_stress, smoothed_heaviside)
from pyRMT.viscoelastic import logconf_local_step_strang, sym_exp, sym_log
from pyRMT.iim import traction_jumps, sharp_step_per, bulk_solid_force_per, second_order_jumps
from pyRMT.sharp import extend as _extend, interior_mask as _nb, NL, SCHEME

CASES = dict(
    jain=dict(R=0.2, mu_f=1e-3, psi0=0.05, kw=2, mu_s=0.0, G=1.0, t_end=1.0, snaps=()),
    sls=dict(R=0.2, mu_f=0.01, psi0=0.2, kw=2, mu_s=0.5, G=1.5, t_end=2.0, snaps=(0.15, 0.3, 0.5, 1.0, 2.0)),
    jain_rm=dict(R=0.2, mu_f=1e-3, psi0=0.05, kw=2, mu_s=1.0, G=0.0, t_end=1.0, snaps=()),
    jain_sls=dict(R=0.2, mu_f=1e-3, psi0=0.05, kw=2, mu_s=0.5, G=0.5, t_end=1.0, snaps=()),
    neo=dict(R=0.2, mu_f=0.01, psi0=0.2, kw=2, mu_s=2.0, G=0.0, t_end=2.0, snaps=(0.15, 0.3, 0.5, 1.0, 2.0)),
)
OUT = os.path.join(ROOT, "outputs", "iim_tg")
KINK_BAND, KINK_SECOND = 3.0, True
# ablation switches for diagnostics; the defaults are the method of the paper (and of every cache)
#   J2          second-order jump conditions (False: first-order jumps only)
#   stress_keep cells whose stress is kept before the extension: "nb5" (5-point stencil inside the
#               solid), "nb9" (9-point), "solid" (every solid cell)
#   xi_order    order of the band extension of the reference map (None = quadratic, 1 = plane)
#   scheme      transport scheme of the reference map
#   bulk        bulk-force mode of pyRMT.iim.bulk_solid_force_per
#   isochoric   stress from the isochoric part of b
ABL = dict(J2=True, stress_keep="nb5", xi_order=None, scheme=None, bulk="face", isochoric=True)
# stabilisation of the explicit elastic coupling (off by default):
#   SOLID_VISC alpha: artificial solid viscosity eta_a = alpha rho c_s h, the stress 2 eta_a D added to the
#             solid stress (explicit; its traction enters the jump conditions), as in Rycroft et al. (2020)
SOLID_VISC = float(os.environ.get("PYRMT_SOLID_VISC", "0"))
#   ELASTIC_IMP theta: semi-implicit elastic step, nu_imp = theta dt (mu_s + G) / rho (pyRMT.iim.sharp_step_per)
ELASTIC_IMP = float(os.environ.get("PYRMT_ELASTIC_IMP", "0"))
# transport velocity of xi, psi used by cached(): "grid" or "kink"; cached under separate names
XI_VELOCITY = os.environ.get("PYRMT_XI_VELOCITY", "kink")
# advected band layers of the reference map kept each step (pyRMT.functions.transport_keep_mask); 0 = re-extend
XI_KEEP = int(os.environ.get("PYRMT_XI_KEEP", "0"))
# departure points of the reference map: "cell" (bicubic of the cell-averaged velocity) or "psi" (exactly
# divergence-free velocity of the stream function of the projected faces, pyRMT.functions.psi_velocity)
XI_TRANSPORT = os.environ.get("PYRMT_XI_TRANSPORT", "cell")


def _FFt(X1, X2, h):
    g11 = np.gradient(X1, h, axis=1); g12 = np.gradient(X1, h, axis=0)
    g21 = np.gradient(X2, h, axis=1); g22 = np.gradient(X2, h, axis=0)
    det = g11 * g22 - g12 * g21; det = np.where(np.abs(det) > 1e-12, det, 1e-12)
    # F = (grad xi)^{-1}; b = F F^T; J = 1/det
    i11, i12, i21, i22 = g22 / det, -g12 / det, -g21 / det, g11 / det
    return i11 * i11 + i12 * i12, i11 * i21 + i12 * i22, i21 * i21 + i22 * i22, 1.0 / det


def run(case, N, tau=np.inf, dt_scale=1.0, branch="conf", xi_velocity=None):
    xi_velocity = XI_VELOCITY if xi_velocity is None else xi_velocity
    c = CASES[case]; R, mu_f, psi0, kw, mu_s, G, t_end = (c[k] for k in ("R", "mu_f", "psi0", "kw", "mu_s", "G", "t_end"))
    rho = 1.0; nu = mu_f / rho; x0 = y0 = 0.5
    h = 1.0 / N; xc = (np.arange(N) + 0.5) * h; Xc, Yc = np.meshgrid(xc, xc)
    Xg, Yg = np.meshgrid(np.arange(N) * h, np.arange(N) * h)
    xf = np.arange(N + 1) * h; Xu, Yu = np.meshgrid(xf, xc); Xv, Yv = np.meshgrid(xc, xf)
    k = kw * np.pi
    u = psi0 * k * np.sin(k * Xu) * np.cos(k * Yu); v = -psi0 * k * np.cos(k * Xv) * np.sin(k * Yv)
    u[:, 0] = u[:, -1] = 0.0; v[0, :] = v[-1, :] = 0.0
    phi0 = lambda a, b: np.hypot(a - x0, b - y0) - R
    phi = phi0(Xc, Yc); sm = (phi <= 0).astype(float)
    X1, X2 = extrapolate_reference_map(Xc * sm, Yc * sm, phi, h, h, NL)
    p11 = np.zeros((N, N)); p12 = np.zeros((N, N)); p22 = np.zeros((N, N))
    eig = poisson_eigs_neumann(N, N, h, h)
    cs = np.sqrt((mu_s + G) / rho)
    dt0 = min(0.25 * h / (psi0 * k), 0.25 * h / cs) * dt_scale
    nstep = int(np.ceil(t_end / dt0 - 1e-9)); dt = t_end / nstep
    Gp = (np.zeros((N, N)), np.zeros((N, N))); wc = 4.0 * h
    hist = []; snaps = {}; snap_steps = {int(round(s / dt)): s for s in c["snaps"]}
    for n in range(nstep):
        uc = 0.5 * (u[:, :-1] + u[:, 1:]); vc = 0.5 * (v[:-1, :] + v[1:, :])
        phi = phi0(X1, X2); sm = (phi <= 0).astype(float)
        if xi_velocity == "solid":
            # the solid fields are transported with the SOLID velocity continued smoothly across the
            # interface (least-squares extension from the cells whose stencil lies in the solid): the
            # grid velocity has a kink at the interface, and interpolating through it gives the
            # interface a first-order velocity error proportional to the kink
            uc, vc = _extend([uc, vc], _nb(phi <= 0, False), h)
        elif xi_velocity == "kink" and n > 0:
            from pyRMT.iim import solid_side_velocity
            uc, vc = solid_side_velocity(u, v, phi, Jm, h, band=KINK_BAND, J2=(J2 if KINK_SECOND else None))
        if G > 0 and branch == "gform":            # C^{-1} at the start of the step, carried with the material
            h11 = np.gradient(X1, h, axis=1); h12 = np.gradient(X1, h, axis=0); h21 = np.gradient(X2, h, axis=1); h22 = np.gradient(X2, h, axis=0)
            C0 = [h11 * h11 + h12 * h12 + 1e-12, h11 * h21 + h12 * h22, h21 * h21 + h22 * h22 + 1e-12]
        scheme = ABL["scheme"] or SCHEME
        if XI_KEEP:
            # two maps: XT is transported with XI_KEEP advected band layers kept (accurate interpolation at
            # the edge); X1, X2 -- what the rest of the step sees (level set, stress, jumps) -- is the solid
            # part of XT re-extended smoothly, as in the former method (kept layers in the geometry are
            # unstable: the curvature of a partly advected band is too rough for the jump conditions)
            if n == 0:
                XT1, XT2 = X1.copy(), X2.copy()
            smk = transport_keep_mask(phi, XI_KEEP)
            XT1 = advect_reference_map(XT1, uc, vc, Xg, Yg, dt, h, h, phi, scheme, wc) * smk
            XT2 = advect_reference_map(XT2, uc, vc, Xg, Yg, dt, h, h, phi, scheme, wc) * smk
            XT1, XT2 = extrapolate_reference_map(XT1, XT2, np.where(smk > 0, -1.0, 1.0), h, h, NL - XI_KEEP, order=ABL["xi_order"])
            sol = (phi0(XT1, XT2) <= 0).astype(float)
            X1, X2 = extrapolate_reference_map(XT1 * sol, XT2 * sol, np.where(sol > 0, -1.0, 1.0), h, h, NL, order=ABL["xi_order"])
        elif XI_TRANSPORT == "psi":
            from pyRMT.functions import streamfunction_walled, advect_semilagrangian_psi
            from pyRMT.mac import project
            if xi_velocity == "kink" and n > 0:
                from pyRMT.iim import solid_side_velocity
                fu, fv = solid_side_velocity(u, v, phi, Jm, h, band=KINK_BAND, J2=(J2 if KINK_SECOND else None), faces=True)
                fu, fv, _ = project(fu, fv, h, h, 1.0, 1.0, eig)
            else:
                fu, fv = u, v
            pp = streamfunction_walled(fu, fv, h, wall="freeslip")
            X1 = advect_semilagrangian_psi(X1, pp, Xg, Yg, dt, h) * sm
            X2 = advect_semilagrangian_psi(X2, pp, Xg, Yg, dt, h) * sm
            X1, X2 = extrapolate_reference_map(X1, X2, phi, h, h, NL, order=ABL["xi_order"])
        else:
            X1 = advect_reference_map(X1, uc, vc, Xg, Yg, dt, h, h, phi, scheme, wc) * sm
            X2 = advect_reference_map(X2, uc, vc, Xg, Yg, dt, h, h, phi, scheme, wc) * sm
            X1, X2 = extrapolate_reference_map(X1, X2, phi, h, h, NL, order=ABL["xi_order"])
        phi = phi0(X1, X2); ins = phi <= 0; near = phi < (NL - 1) * h
        S1 = np.zeros((N, N)); S2 = np.zeros((N, N)); S3 = np.zeros((N, N))
        if mu_s > 0:
            sxx, sxy, syy, _ = solid_cauchy_stress(X1, X2, h, h, mu_s, 0.0, phi, isochoric=ABL["isochoric"], detg_clamp=3.0)
            keep = {"nb5": _nb(ins, False), "nb9": _nb(ins, True), "solid": ins}[ABL["stress_keep"]]
            trs = 0.5 * (sxx + syy); e1, e2, e3 = _extend([sxx - trs, sxy, syy - trs], keep, h)
            S1 += np.where(near, e1, 0.0); S2 += np.where(near, e2, 0.0); S3 += np.where(near, e3, 0.0)
        if G > 0 and branch == "gform":
            # relaxing branch in the reference configuration: b_e = F G F^T, DG/Dt = -(G - C^{-1})/tau,
            # C^{-1} = grad(xi) grad(xi)^T. psi = log G is advected passively (no velocity gradient),
            # then relaxed exactly toward C^{-1} with the updated map.
            p11, p12, p22 = advance_conformation(p11, p12, p22, uc, vc, Xg, Yg, dt, h, h, phi, SCHEME, wc, NL)
            g11 = np.gradient(X1, h, axis=1); g12 = np.gradient(X1, h, axis=0)
            g21 = np.gradient(X2, h, axis=1); g22 = np.gradient(X2, h, axis=0)
            c11 = g11 * g11 + g12 * g12; c12 = g11 * g21 + g12 * g22; c22 = g21 * g21 + g22 * g22   # C^{-1}
            if np.isfinite(tau):
                # exact exponential integral with C^{-1} linear over the step (second order); the
                # weights e, w0, w1 are non-negative and sum to one, so G stays SPD for any dt/tau
                # carried as log C^{-1}: component-wise interpolation of C^{-1} itself need not stay SPD
                lq = sym_log(*C0); lq = [advect_reference_map(c, uc, vc, Xg, Yg, dt, h, h, phi, SCHEME, wc) for c in lq]
                C0 = list(sym_exp(*lq))
                e = np.exp(-dt / tau); x = dt / tau; w1 = 1 - (1 - e) / x; w0 = (1 - e) / x - e
                G11, G12, G22 = sym_exp(p11, p12, p22)
                G11 = e * G11 + w0 * C0[0] + w1 * c11; G12 = e * G12 + w0 * C0[1] + w1 * c12; G22 = e * G22 + w0 * C0[2] + w1 * c22
                kp = _nb(ins, False)
                q11, q12, q22 = sym_log(G11, G12, G22)
                p11 = np.where(kp, q11, p11); p12 = np.where(kp, q12, p12); p22 = np.where(kp, q22, p22)
            p11, p12, p22 = _extend([p11, p12, p22], _nb(ins, False), h)
            G11, G12, G22 = sym_exp(p11, p12, p22)
            det = g11 * g22 - g12 * g21; det = np.where(np.abs(det) > 1e-12, det, 1e-12)
            f11, f12, f21, f22 = g22 / det, -g12 / det, -g21 / det, g11 / det                   # F = (grad xi)^{-1}
            a11 = f11 * G11 + f12 * G12; a12 = f11 * G12 + f12 * G22; a21 = f21 * G11 + f22 * G12; a22 = f21 * G12 + f22 * G22
            b11 = a11 * f11 + a12 * f12; b12 = a11 * f21 + a12 * f22; b22 = a21 * f21 + a22 * f22
            okb = ins & (b11 > 0) & (b22 > 0) & (b11 * b22 - b12 * b12 > 0)
            pb11, pb12, pb22 = sym_log(np.where(okb, b11, 1.0), np.where(okb, b12, 0.0), np.where(okb, b22, 1.0))
            Wg = np.where(okb, (b11 + b22) - 2.0 - (pb11 + pb22), 0.0)          # energy density, unextended b
            e11, e12, e22 = _extend([b11, b12, b22], _nb(ins, False), h)
            tr = 0.5 * (e11 + e22)
            S1 += np.where(near, G * (e11 - tr), 0.0); S2 += np.where(near, G * e12, 0.0); S3 += np.where(near, G * (e22 - tr), 0.0)
        elif G > 0:
            p11, p12, p22 = advance_conformation(p11, p12, p22, uc, vc, Xg, Yg, dt, h, h, phi, SCHEME, wc, NL)
            L11, L12, L21, L22 = cell_velocity_gradient(u, v, h, h)
            p11, p12, p22 = logconf_local_step_strang(p11, p12, p22, L11, L12, L21, L22, tau, dt)
            p11, p12, p22 = _extend([p11, p12, p22], _nb(ins, True), h)
            b11, b12, b22 = sym_exp(p11, p12, p22); tr = 0.5 * (b11 + b22)
            S1 += np.where(near, G * (b11 - tr), 0.0); S2 += np.where(near, G * b12, 0.0); S3 += np.where(near, G * (b22 - tr), 0.0)
        if SOLID_VISC > 0:
            L11, L12, L21, L22 = cell_velocity_gradient(u, v, h, h)
            eta = SOLID_VISC * rho * cs * h; d12 = L12 + L21
            e1, e2, e3 = _extend([eta * (L11 - L22), eta * d12, eta * (L22 - L11)], _nb(ins, False), h)
            S1 += np.where(near, e1, 0.0); S2 += np.where(near, e2, 0.0); S3 += np.where(near, e3, 0.0)
        Jm = traction_jumps(phi, S1, S2, S3, rho * nu)
        fb = bulk_solid_force_per(phi, S1, S2, S3, h, h, mode=ABL["bulk"])
        dsx = np.gradient(S1, h, axis=1) + np.gradient(S2, h, axis=0)
        dsy = np.gradient(S2, h, axis=1) + np.gradient(S3, h, axis=0)
        J2 = second_order_jumps(phi, Jm, dsx, dsy, mu=rho * nu, h=h) if ABL["J2"] else None
        ua, va = momentum_predictor_freeslip(u, v, 0.0, h, h, dt)
        kw_ = dict(f_u=fb[0], f_v=fb[1], J2=J2, bc="freeslip")
        if ELASTIC_IMP > 0:
            kw_.update(nu_imp=ELASTIC_IMP * dt * (mu_s + G) / rho, uv_prev=(u[:, :-1].copy(), v[:-1, :].copy()))
        if n == 0:
            for _ in range(3):
                _, _, _, Gp = sharp_step_per(ua[:, :-1], va[:-1, :], h, h, dt, nu, rho, None, eig, phi, Jm, G_old=Gp, **kw_)
        un, vn, p, Gp = sharp_step_per(ua[:, :-1], va[:-1, :], h, h, dt, nu, rho, None, eig, phi, Jm, G_old=Gp, **kw_)
        u[:, :-1] = un; v[:-1, :] = vn
        if not np.all(np.isfinite(un)):
            print(f"  [{case} N={N}: non-finite at t={(n + 1) * dt:.3f}]", flush=True); break
        # diagnostics
        uc = 0.5 * (u[:, :-1] + u[:, 1:]); vc = 0.5 * (v[:-1, :] + v[1:, :])
        KE = 0.5 * np.sum(uc ** 2 + vc ** 2) * h * h
        w = 1.0 - smoothed_heaviside(phi, 2 * h); W = 0.0
        if mu_s > 0:
            f11, f12, f22, J = _FFt(X1, X2, h); ok = (w > 0) & (J > 0.2)
            W += 0.5 * mu_s * np.sum(np.where(ok, w * (f11 + f22 - 2.0 - np.log(np.where(ok, J * J, 1.0))), 0.0)) * h * h
        if G > 0:
            if branch == "gform":
                W += 0.5 * G * np.sum(w * Wg) * h * h
            else:
                W += 0.5 * G * np.sum(w * ((b11 + b22) - 2.0 - (p11 + p22))) * h * h
        wa = 1.0 - smoothed_heaviside(phi, 1.5 * h); area = np.sum(wa) * h * h
        mx, my = (wa * Xc).sum() / wa.sum(), (wa * Yc).sum() / wa.sum()          # Taylor deformation from
        Ixx = (wa * (Xc - mx) ** 2).sum(); Iyy = (wa * (Yc - my) ** 2).sum(); Ixy = (wa * (Xc - mx) * (Yc - my)).sum()
        l1 = 0.5 * (Ixx + Iyy) + np.sqrt(0.25 * (Ixx - Iyy) ** 2 + Ixy ** 2); l2 = Ixx + Iyy - l1
        Dt = (np.sqrt(l1) - np.sqrt(l2)) / (np.sqrt(l1) + np.sqrt(l2))          # the second moments
        G11, G12, G21, G22 = cell_velocity_gradient(u, v, h, h)               # viscous dissipation rate
        disr = mu_f * np.sum(G11 ** 2 + G12 ** 2 + G21 ** 2 + G22 ** 2) * h * h # mu int |grad u|^2 (div-free)
        # compact (MAC) dissipation rate mu |grad_h u|^2: du/dx, dv/dy at the cell centres, du/dy, dv/dx at
        # the interior corners (zero at the free-slip walls) -- the dissipation of the 5-point viscous
        # operator. disr above takes the off-diagonal terms from central differences of the averaged
        # velocity, which smooth the kink of the velocity at the interface and under-count the
        # dissipation in the viscous layer there (half of the energy-budget residual of jain_rm).
        disc = mu_f * (np.sum(G11 ** 2) + np.sum(G22 ** 2) + np.sum(((u[1:, :] - u[:-1, :]) / h) ** 2)
                       + np.sum(((v[:, 1:] - v[:, :-1]) / h) ** 2)) * h * h
        hist.append(((n + 1) * dt, KE, W, area, Dt, disr, disc))
        if (n + 1) in snap_steps:
            snaps[snap_steps[n + 1]] = dict(phi=phi.copy(), uc=uc.copy(), vc=vc.copy(), X1=X1.copy(), X2=X2.copy(),
                                            u=u.copy(), v=v.copy())
    return np.array(hist), snaps


def cached(case, N, tau=np.inf, branch="conf"):
    os.makedirs(OUT, exist_ok=True)
    tg = ("" if np.isinf(tau) else f"_tau{tau:g}") + ("" if branch == "conf" else f"_{branch}")
    tg += "" if XI_VELOCITY == "grid" else f"_{XI_VELOCITY}"
    tg += f"_keep{XI_KEEP}" if XI_KEEP else ""
    tg += "_psi" if XI_TRANSPORT == "psi" else ""
    tg += f"_sv{SOLID_VISC:g}" if SOLID_VISC > 0 else ""
    tg += f"_ei{ELASTIC_IMP:g}" if ELASTIC_IMP > 0 else ""
    fn = os.path.join(OUT, f"{case}{tg}_N{N}.npz")
    if os.path.isfile(fn):
        d = np.load(fn, allow_pickle=True); return d["hist"], d["snaps"].item()
    import time; t0 = time.perf_counter()
    hist, snaps = run(case, N, tau, branch=branch, xi_velocity=XI_VELOCITY)
    print(f"  {case}{tg} N={N}: {len(hist)} steps, {time.perf_counter() - t0:.0f}s", flush=True)
    np.savez(fn, hist=hist, snaps=np.array(snaps, dtype=object)); return hist, snaps


if __name__ == "__main__":
    case, N = sys.argv[1], int(sys.argv[2]); tau = float(sys.argv[3]) if len(sys.argv) > 3 else np.inf
    branch = sys.argv[4] if len(sys.argv) > 4 else "conf"
    hist, _ = cached(case, N, tau, branch)
    t, KE, W, A = hist.T[:4]
    print(f"{case} tau={tau:g} N={N}: t_end {t[-1]:.2f}  KE0 {KE[0]:.4e}  Wmax {W.max():.4e} at t={t[W.argmax()]:.3f}"
          f"  area drift {A[-1] / A[0] - 1:+.2e}")
