"""Soft disc in a lid-driven cavity on the MAC grid (FSI) — vs Sugiyama (2011).

Reference map (X1,X2) lives at cell centres and is advected semi-Lagrangian with
the cell-centre velocity (faces interpolated to centres) -- the cell-centred RMT
machinery (phi rebuild, extrapolation, neo-Hookean stress) is reused from the
collocated solver. The blended solid stress divergence is added to the face
momentum. Equal density (rho_s=rho_f) -> constant-density MAC projection.

Usage: python benchmarks/mac_soft_disc_lid.py [N] [t_end]
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pyRMT.mac import (mac_grid, momentum_predictor, momentum_predictor_lid_imex,
                       momentum_predictor_lid_semilag, project, poisson_eigs_neumann,
                       divergence, advect_xi_conservative, resolve_integrator,
                       cell_velocity_gradient, solid_force_faces)
from pyRMT.functions import (extrapolate_reference_map, advect_reference_map, advance_conformation,
    rebuild_phi_from_reference_map, solid_cauchy_stress, smoothed_heaviside,
    grad_central_x_2nd, grad_central_y_2nd, reinitialize_phi_fmm)
from pyRMT.viscoelastic import logconf_local_step_strang, sym_exp



# Bug 1 fix: build the strain-update velocity gradient so that tr(L) is the MAC divergence.
TRACE_FREE_L = True

# Bug fixes 2-4 (see tests/test_solid_force.py, tests/test_conformation_transport.py).
BAND_STRESS = False       # bug 2 fix: evaluate the reference-map stress across the blend band.
                          # Off: with the layer-by-layer extrapolation the band reference map is
                          # too noisy in deforming flows (J -> 0.12 in the lid case); it needs a
                          # well-defined band field (see material_band in viscoelastic_disc_tg).
COMPACT_FORCE = True      # compact face divergence of the stress (bug 3)
CONSISTENT_MASK = True    # cut and extrapolate psi with the same level set (bug 4)
BAND_CELLS = 2.0
EXTRA_DIAG = False   # True: traj also records area, smooth-weight centroid (iim_lid_disc *_area runs)          # half-width of the blend band in cells (the paper's value)
DETG_CLAMP = 3.0          # with COMPACT_FORCE: bound the local J = 1/det(grad xi) to [1/3, 3]. The compact
                          # force no longer averages away isolated interface cells with a corrupt
                          # extrapolated gradient (J spiked 1.6 -> 23 in one step at t~19.9, N=128);
                          # the clamp is active in ~1% of steps and leaves the trajectory unchanged.

def run(N=128, t_end=8.0, scheme="semilagrangian_cubic", w_cut_fac=0.0, detg_clamp=0.0,
        reinit=False, isochoric=False, out_root="outputs", imex=False, dt=None, write=True,
        integrator=None, mu_s=0.1, viscoelastic=False, G_ve=None, tau=np.inf, snap_times=None,
        stab=True):
    dx, dy = mac_grid(N, N)
    xc = (np.arange(N) + 0.5) * dx
    Xc, Yc = np.meshgrid(xc, xc)
    # 0-based index grid for semi-Lagrangian backtrace (bilinear maps x/dx -> cell
    # index, so departure points must be measured from 0, not the 0.5dx centre).
    Xg, Yg = np.meshgrid(np.arange(N) * dx, np.arange(N) * dy)
    x0, y0, R = 0.6, 0.5, 0.2
    phi_init = lambda X, Y: np.sqrt((X - x0)**2 + (Y - y0)**2) - R
    phi = phi_init(Xc, Yc); sm = (phi <= 0).astype(float)

    kappa, rho = 0.0, 1.0             # mu_s from the argument (default 0.1 = Sugiyama case)
    mu_f = 0.01; nu = mu_f / rho; w_t = BAND_CELLS * dx; U_lid = 1.0
    nl = 3
    # central2/weno5 advect the band, so their stencils need a buffer of
    # extrapolated values; auto-set one. The conservative (Jain Eq.26) scheme
    # advects strictly the solid (w_cut=0) with the band filled by extrapolation,
    # and relies on per-step level-set reinitialization -> enable it.
    if scheme in ("central2", "weno5") and w_cut_fac == 0.0:
        w_cut_fac = 4.0
        print(f"[MAC FSI] scheme={scheme}: auto-setting w_cut_fac={w_cut_fac}")
    if scheme == "conservative":
        reinit = True
        if detg_clamp == 0.0:
            detg_clamp = 5.0
        print(f"[MAC FSI] scheme=conservative (Jain Eq.26): w_cut=0 + FMM reinit + detg_clamp={detg_clamp}")
    X1, X2 = extrapolate_reference_map(Xc * sm, Yc * sm, phi, dx, dy, nl)
    if viscoelastic:                     # psi = log(b_e), b_e = I initially (unstressed)
        G_ve = mu_s if G_ve is None else G_ve
        p11 = np.zeros((N, N)); p12 = np.zeros((N, N)); p22 = np.zeros((N, N))

    u = np.zeros((N, N + 1)); v = np.zeros((N + 1, N))
    eig = poisson_eigs_neumann(N, N, dx, dy)
    cs = np.sqrt(mu_s / rho)
    # "-sl" suffix adds semi-Lagrangian momentum advection (2c) on top of the base strategy
    istr = str(integrator).lower().replace("_", "-") if integrator is not None else ""
    use_semilag = istr.endswith("-sl")
    base = (istr[:-3] or "imex") if use_semilag else integrator
    name, use_imex, use_elastic = resolve_integrator(base, imex=imex, supports_elastic=True)
    if use_semilag:
        use_imex = True; name = name + "-sl"
    dt_adv = 0.3 * dx / U_lid; dt_visc = 0.2 * dx * dx / nu; dt_elastic = 0.3 * dx / (cs + 1e-9)
    if dt is None:
        if use_semilag and use_elastic:    # every explicit CFL lifted -> accuracy-limited
            dt = 2.0 * dt_adv
        elif use_semilag:                  # advection + viscous lifted; elastic remains
            dt = min(2.0 * dt_adv, dt_elastic)
        elif use_elastic:                  # viscous + elastic-wave limits lifted
            dt = dt_adv
        elif use_imex:                     # viscous limit lifted (not the elastic wave)
            dt = min(dt_adv, dt_elastic)
        else:
            dt = min(dt_adv, dt_visc, dt_elastic)
    out_dir = os.path.join(out_root, f"mac_soft_disc_N{N}"); os.makedirs(out_dir, exist_ok=True)
    print(f"[MAC FSI] N={N} mu_s={mu_s} mu_f={mu_f} dt={dt:.2e} t_end={t_end} integrator={name}")

    t = 0.0; step = 0; traj = []; snaps = []; snap_q = list(snap_times) if snap_times else []
    while t < t_end:
        step += 1
        # face velocity -> cell centres for advecting the reference map
        u_c = 0.5 * (u[:, :-1] + u[:, 1:])
        v_c = 0.5 * (v[:-1, :] + v[1:, :])
        phi = rebuild_phi_from_reference_map(X1, X2, phi_init)
        if reinit:
            phi = reinitialize_phi_fmm(phi, dx, dy)   # clean signed-distance band
        sm = (phi <= 0).astype(float)
        wc = w_cut_fac * dx
        if not use_elastic:
            # explicit / imex: advect the reference map with the current velocity first
            if scheme == "conservative":
                # Jain Eq.26 with the divergence-free MAC face velocity (u,v)
                X1 = advect_xi_conservative(X1, u, v, dx, dy, dt, phi, wc) * sm
                X2 = advect_xi_conservative(X2, u, v, dx, dy, dt, phi, wc) * sm
            else:
                X1 = advect_reference_map(X1, u_c, v_c, Xg, Yg, dt, dx, dy, phi, scheme, wc) * sm
                X2 = advect_reference_map(X2, u_c, v_c, Xg, Yg, dt, dx, dy, phi, scheme, wc) * sm
            X1, X2 = extrapolate_reference_map(X1, X2, phi, dx, dy, nl)
            phi = rebuild_phi_from_reference_map(X1, X2, phi_init)
            if reinit:
                phi = reinitialize_phi_fmm(phi, dx, dy)

        sxx, sxy, syy, J = solid_cauchy_stress(X1, X2, dx, dy, mu_s, kappa, phi,
                                               detg_clamp=(detg_clamp if (detg_clamp > 0.0 or not COMPACT_FORCE)
                                                           else DETG_CLAMP),
                                               isochoric=isochoric,
                                               w_cut=(w_t if (BAND_STRESS and w_cut_fac == 0.0) else 0.0))
        if viscoelastic:
            # transport psi=log(b_e), stretch + relax, then use sigma = G dev(b_e).
            # tau->inf recovers the neo-Hookean stress (b_e -> F F^T); finite tau relaxes.
            if CONSISTENT_MASK:
                p11, p12, p22 = advance_conformation(p11, p12, p22, u_c, v_c, Xg, Yg, dt, dx, dy,
                                                     phi, scheme, wc, nl)
            else:
                p11 = advect_reference_map(p11, u_c, v_c, Xg, Yg, dt, dx, dy, phi, scheme, wc) * sm
                p12 = advect_reference_map(p12, u_c, v_c, Xg, Yg, dt, dx, dy, phi, scheme, wc) * sm
                p22 = advect_reference_map(p22, u_c, v_c, Xg, Yg, dt, dx, dy, phi, scheme, wc) * sm
                p11, p12 = extrapolate_reference_map(p11, p12, phi, dx, dy, nl)
                p22, _ = extrapolate_reference_map(p22, np.zeros((N, N)), phi, dx, dy, nl)
            if TRACE_FREE_L:     # tr(L) = MAC divergence = 0 (bug 1 fix)
                L11, L12, L21, L22 = cell_velocity_gradient(u, v, dx, dy)
            else:                # former construction: trace not zero, det(b_e) drifts
                L11 = grad_central_x_2nd(u_c, dx); L12 = grad_central_y_2nd(u_c, dy)
                L21 = grad_central_x_2nd(v_c, dx); L22 = grad_central_y_2nd(v_c, dy)
            p11, p12, p22 = logconf_local_step_strang(p11, p12, p22, L11, L12, L21, L22, tau, dt)
            be11, be12, be22 = sym_exp(p11, p12, p22)
            trbe = 0.5 * (be11 + be22)
            sxx = G_ve * (be11 - trbe); sxy = G_ve * be12; syy = G_ve * (be22 - trbe)
        H = smoothed_heaviside(phi, w_t)
        Sxx = (1 - H) * sxx; Sxy = (1 - H) * sxy; Syy = (1 - H) * syy
        if COMPACT_FORCE:
            fu, fv = solid_force_faces(Sxx, Sxy, Syy, dx, dy)
        else:
            divx = grad_central_x_2nd(Sxx, dx) + grad_central_y_2nd(Sxy, dy)
            divy = grad_central_x_2nd(Sxy, dx) + grad_central_y_2nd(Syy, dy)
            fu = np.zeros((N, N + 1)); fu[:, 1:-1] = 0.5 * (divx[:, 1:] + divx[:, :-1])
            fv = np.zeros((N + 1, N)); fv[1:-1, :] = 0.5 * (divy[1:, :] + divy[:-1, :])

        u_old, v_old = u, v
        cs2_arg = cs * cs if (use_elastic and stab) else 0.0
        if use_semilag:
            # 2c: semi-Lagrangian advection (no advection CFL) + implicit viscosity
            # (+ trapezoidal elastic when use_elastic).
            ustar, vstar = momentum_predictor_lid_semilag(u, v, nu, dx, dy, dt, U_lid,
                                                          fu=fu, fv=fv, rho=rho, cs2=cs2_arg)
        elif use_elastic:
            # trapezoidal implicit-elastic (#14.4 stage 2b): elastic force inside the
            # implicit solve + the (dt^2/4)cs^2 wave stabilizer -> energy-conserving.
            ustar, vstar = momentum_predictor_lid_imex(u, v, nu, dx, dy, dt, U_lid,
                                                       fu=fu, fv=fv, rho=rho, cs2=cs2_arg)
        elif use_imex:
            ustar, vstar = momentum_predictor_lid_imex(u, v, nu, dx, dy, dt, U_lid, fu=fu, fv=fv, rho=rho)
        else:
            ustar, vstar = momentum_predictor(u, v, nu, dx, dy, dt, U_lid, fu=fu, fv=fv, rho=rho)
        u, v, p = project(ustar, vstar, dx, dy, dt, rho, eig)

        if use_elastic:
            # advance the reference map with the IMPLICIT-MIDPOINT velocity (required for
            # the trapezoidal coupling to be stable and undamped -- see the wave analysis)
            um = 0.5 * (u_old + u); vm = 0.5 * (v_old + v)
            umc = 0.5 * (um[:, :-1] + um[:, 1:]); vmc = 0.5 * (vm[:-1, :] + vm[1:, :])
            X1 = advect_reference_map(X1, umc, vmc, Xg, Yg, dt, dx, dy, phi, scheme, wc) * sm
            X2 = advect_reference_map(X2, umc, vmc, Xg, Yg, dt, dx, dy, phi, scheme, wc) * sm
            X1, X2 = extrapolate_reference_map(X1, X2, phi, dx, dy, nl)

        msk = phi <= 0
        # honest divergence detection. The masking/reinit guards (and the J^{-2}
        # isochoric damping) can otherwise let a blown-up run limp along looking
        # "survived" -- so also reject a FOLDED map (minJ<0) or absurd inflation.
        if (not msk.any() or not (np.all(np.isfinite(u)) and np.all(np.isfinite(v)))
                or J.min() < 0.0 or J.max() > 20.0):
            print(f"  [DIVERGED at step {step}, t={t:.3f}: disc lost / non-finite / "
                  f"folded map (minJ={J.min():.2f}, maxJ={J.max():.2f})]")
            break
        cx = Xc[msk].mean(); cy = Yc[msk].mean()
        t += dt
        if EXTRA_DIAG:   # area (smoothed indicator, width 1.5 dx) and the smooth-weight centroid of iim_lid_disc
            wa = 1.0 - smoothed_heaviside(phi, 1.5 * dx); w2 = 1.0 - smoothed_heaviside(phi, 2.0 * dx)
            traj.append((t, cx, cy, J.min(), J.max(), wa.sum() * dx * dy,
                         (w2 * Xc).sum() / w2.sum(), (w2 * Yc).sum() / w2.sum()))
        else:
            traj.append((t, cx, cy, J.min(), J.max()))
        while snap_q and t >= snap_q[0]:
            uc2 = 0.5 * (u[:, :-1] + u[:, 1:]); vc2 = 0.5 * (v[:-1, :] + v[1:, :])
            snaps.append(dict(t=t, phi=phi.copy(), speed=np.sqrt(uc2**2 + vc2**2),
                              uc=uc2.copy(), vc=vc2.copy(), X1=X1.copy(), X2=X2.copy(),
                              Xc=Xc, Yc=Yc)); snap_q.pop(0)
        if step % 200 == 0 or t >= t_end:
            print(f"  step {step:5d} t={t:6.3f} centroid=({cx:.3f},{cy:.3f}) "
                  f"minJ={J.min():.3f} maxJ={J.max():.3f} max|div|={np.max(np.abs(divergence(u,v,dx,dy))):.1e}")

    traj = np.array(traj)
    if snap_times is not None:
        return traj, snaps
    if not write:
        return traj
    np.savetxt(os.path.join(out_dir, "centroid.csv"), traj, delimiter=",",
               header="t,cx,cy,minJ,maxJ", comments="")
    data = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        plt.figure(figsize=(5.5, 5.5))
        plt.plot(traj[:, 1], traj[:, 2], "-", lw=2, label=f"MAC (N={N})")
        for nm, fn in (("Sugiyama 1024^2", "Sugiyama_1024x1024.csv"), ("Kolahduz", "Kolahduz_2023.csv")):
            pth = os.path.join(data, fn)
            if os.path.isfile(pth):
                d = np.loadtxt(pth, delimiter=","); plt.plot(d[:, 0], d[:, 1], "o", ms=3, label=nm)
        plt.xlabel("centroid x"); plt.ylabel("centroid y"); plt.legend(); plt.axis("equal"); plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "centroid_compare.png"), dpi=130)
        print(f"  saved {out_dir}/centroid_compare.png")
    except Exception as e:
        print(f"  (plot skipped: {e})")
    return traj


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 128
    t_end = float(sys.argv[2]) if len(sys.argv) > 2 else 8.0
    scheme = sys.argv[3] if len(sys.argv) > 3 else "semilagrangian"
    run(N=N, t_end=t_end, scheme=scheme)
