"""Oscillatory shear of a viscoelastic solid layer between two fluid layers: exact solution.

Channel 0 <= y <= 1, periodic in x, walls moving at -+U0 cos(w t) (bottom, top). A solid layer
A < y < B (standard linear solid: equilibrium modulus mu_s, relaxing branch G with relaxation time
tau, plus the uniform viscosity mu_f) lies between two layers of Newtonian fluid of the same density
and viscosity. In simple shear the neo-Hookean and upper-convected Maxwell shear stresses are linear
in the shear strain for any amplitude, so the time-periodic solution u(y, t) = Re[U(y) exp(i w t)] is
exact:  U = a exp(k y) + b exp(-k y) in each layer,  k^2 = i w rho / eta,  eta = mu_f in the fluid and
eta = mu_f + M / (i w),  M = mu_s + G i w tau / (1 + i w tau)  in the solid, with U and eta U'
continuous at the two interfaces. The run starts from the exact periodic state (velocity, reference
map and internal variable), so the error against the exact solution is the error of the coupled
scheme: the viscous kink at the interface, the explicit elastic force, the relaxing branch.

Sharp interface (pyRMT.iim.sharp_step_per, bc = "channel"), relaxing branch in the reference
configuration (pyRMT.refconf). Nx = 16 columns (the solution does not depend on x). The solid spans
the periodic direction, where xi_1 = x - d(y, t) is not periodic: the band extensions are done on
arrays padded periodically in x (xi_1 shifted by the period). Nothing varies along x and v = 0, so the
internal variable psi = log G, which depends on y only, is not advected (its advection is the
identity); the reference map is transported by the usual semi-Lagrangian step.
Usage: python benchmarks/iim_layer_shear.py conv|sweep
"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from pyRMT.functions import extrapolate_reference_map, advect_reference_map
from pyRMT.iim import traction_jumps, sharp_step_per, bulk_solid_force_per, second_order_jumps
from pyRMT import refconf as RC
from pyRMT.viscoelastic import sym_log
from pyRMT.viscoelastic import sym_exp
from pyRMT.sharp import interior_mask as _nb, NL, SCHEME

A, B, RHO, MU_F, U0, OMEGA, NX = 0.23, 0.77, 1.0, 0.1, 1.0, 2.0 * np.pi, 16
CASES = dict(elastic=dict(mu_s=0.5, G=0.0, tau=np.inf),                    # neo-Hookean
             sls=dict(mu_s=0.1, G=0.4, tau=1.0 / (2.0 * np.pi)))           # same instantaneous modulus, De = w tau = 1
PAD = 6


def _padx(q, shift=0.0):
    return np.concatenate([q[:, -PAD:] - shift, q, q[:, :PAD] + shift], axis=1)


def extend_map(X1, X2, phi, h):
    """Band extension of the reference map of a solid that spans the periodic x-direction."""
    sm = _padx((phi <= 0).astype(float))
    e1, e2 = extrapolate_reference_map(_padx(X1, NX * h) * sm, _padx(X2) * sm, _padx(phi), h, h, NL)
    return e1[:, PAD:-PAD], e2[:, PAD:-PAD]


def extend_fields(fields, keep, h):
    """Band extension of periodic cell fields from the cells in `keep`."""
    kp = _padx(keep.astype(float)); pg = np.where(kp > 0.5, -1.0, 1.0); out = []
    for k in range(0, len(fields), 2):
        a = fields[k]; b = fields[k + 1] if k + 1 < len(fields) else np.zeros_like(a)
        ea, eb = extrapolate_reference_map(_padx(a) * kp, _padx(b) * kp, pg, h, h, NL)
        out += [ea[:, PAD:-PAD], eb[:, PAD:-PAD]]
    return out[:len(fields)]
OUT = os.path.join(ROOT, "outputs", "iim_layer")


def exact(mu_s, G, tau, mu_f=MU_F, w=OMEGA):
    """Complex amplitude U(y) and U'(y) of the periodic solution; returns callables and eta_s."""
    M = mu_s + (G if not np.isfinite(tau) else G * 1j * w * tau / (1.0 + 1j * w * tau))
    eta = [mu_f, mu_f + M / (1j * w), mu_f]; k = [np.sqrt(1j * w * RHO / e) for e in eta]
    # unknowns (a1, b1, a2, b2, a3, b3); exponentials centred in each layer for conditioning
    yc = [0.5 * A, 0.5 * (A + B), 0.5 * (B + 1.0)]
    E = lambda j, y, s: np.exp(s * k[j] * (y - yc[j]))
    Mx = np.zeros((6, 6), complex); r = np.zeros(6, complex)
    Mx[0, 0], Mx[0, 1] = E(0, 0.0, 1), E(0, 0.0, -1); r[0] = -U0
    Mx[1, 4], Mx[1, 5] = E(2, 1.0, 1), E(2, 1.0, -1); r[1] = U0
    for row, (y, jl, jr) in zip((2, 4), ((A, 0, 1), (B, 1, 2))):
        Mx[row, 2 * jl], Mx[row, 2 * jl + 1] = E(jl, y, 1), E(jl, y, -1)
        Mx[row, 2 * jr], Mx[row, 2 * jr + 1] = -E(jr, y, 1), -E(jr, y, -1)
        Mx[row + 1, 2 * jl], Mx[row + 1, 2 * jl + 1] = eta[jl] * k[jl] * E(jl, y, 1), -eta[jl] * k[jl] * E(jl, y, -1)
        Mx[row + 1, 2 * jr], Mx[row + 1, 2 * jr + 1] = -eta[jr] * k[jr] * E(jr, y, 1), eta[jr] * k[jr] * E(jr, y, -1)
    c = np.linalg.solve(Mx, r)
    lay = lambda y: np.where(y < A, 0, np.where(y <= B, 1, 2))

    def U(y):
        y = np.asarray(y, float); j = lay(y); out = np.zeros(y.shape, complex)
        for q in range(3):
            m = j == q; out[m] = c[2 * q] * E(q, y[m], 1) + c[2 * q + 1] * E(q, y[m], -1)
        return out

    def dU(y):
        y = np.asarray(y, float); j = lay(y); out = np.zeros(y.shape, complex)
        for q in range(3):
            m = j == q; out[m] = k[q] * (c[2 * q] * E(q, y[m], 1) - c[2 * q + 1] * E(q, y[m], -1))
        return out
    return U, dU


def run(N, case="elastic", periods=1.0, dt_power=1, tau=None, probe=0.6):
    """Returns dict: y, u (x-mean at the end), u_exact, max and L2 error, x-nonuniformity, probe history."""
    c = dict(CASES[case]);
    if tau is not None: c["tau"] = tau
    mu_s, G, tau = c["mu_s"], c["G"], c["tau"]; w = OMEGA
    U, dU = exact(mu_s, G, tau)
    Ny, Nx, h = N, NX, 1.0 / N
    xc = (np.arange(Nx) + 0.5) * h; yc = (np.arange(Ny) + 0.5) * h; Xc, Yc = np.meshgrid(xc, yc)
    Xg, Yg = np.meshgrid(np.arange(Nx) * h, np.arange(Ny) * h)
    phi0 = lambda a, b: np.abs(b - 0.5 * (A + B)) - 0.5 * (B - A)         # < 0 in the solid layer
    u_ex = lambda t: np.real(U(yc) * np.exp(1j * w * t))
    gam = dU(yc) / (1j * w)                                              # complex shear-strain amplitude
    # exact periodic state at t = 0
    u = np.tile(u_ex(0.0)[:, None], (1, Nx)); v = np.zeros((Ny, Nx))
    d0 = np.real(U(yc) / (1j * w))
    phi = phi0(Xc, Yc); sm = (phi <= 0).astype(float)
    X1, X2 = extend_map(Xc - d0[:, None], Yc, phi, h)
    zero = np.zeros((Ny, Nx))
    if np.isfinite(tau):
        g12 = np.real(-gam / (1.0 + 1j * w * tau)); g11 = 1.0 + 0.5 * np.abs(gam) ** 2 + np.real(gam ** 2 / (2.0 * (1.0 + 2j * w * tau)))
        ins1 = (phi[:, 0] <= 0)
        g11 = np.where(ins1, g11, 1.0); g12 = np.where(ins1, g12, 0.0)
        p11, p12, p22 = sym_log(np.tile(g11[:, None], (1, Nx)), np.tile(g12[:, None], (1, Nx)), np.ones((Ny, Nx)))
        p11, p12, p22 = extend_fields([p11, p12, p22], _nb(phi <= 0, False), h)
    else:
        p11, p12, p22 = zero.copy(), zero.copy(), zero.copy()
    nu = MU_F / RHO; cs = np.sqrt((mu_s + G) / RHO)
    dt = 0.25 * h / cs * (1.0 if dt_power == 1 else 32.0 / N); t_end = periods * 2 * np.pi / w
    n = int(np.ceil(t_end / dt - 1e-9)); dt = t_end / n
    Gp = (zero.copy(), zero.copy()); wc = 4.0 * h; hist = []
    jp = int(probe / h - 0.5); fp = probe / h - 0.5 - jp                  # probe row and weight (linear in y)
    for k in range(n):
        t1 = (k + 1) * dt
        uc = 0.5 * (u + np.roll(u, -1, 1)); vup = np.vstack([v[1:], np.zeros((1, Nx))]); vc = 0.5 * (v + vup)
        phi = phi0(X1, X2); sm = (phi <= 0).astype(float); X1o, X2o = X1.copy(), X2.copy()
        X1 = advect_reference_map(X1, uc, vc, Xg, Yg, dt, h, h, phi, SCHEME, wc)
        X2 = advect_reference_map(X2, uc, vc, Xg, Yg, dt, h, h, phi, SCHEME, wc)
        X1, X2 = extend_map(X1, X2, phi, h)
        phi = phi0(X1, X2); ins = phi <= 0; near = np.abs(phi) < (NL - 1) * h
        kp = _nb(ins, False)
        f11, f12, f22 = RC.finger(zero, zero, zero, X1, X2, h); trf = 0.5 * (f11 + f22)       # F F^T
        S = [mu_s * (f11 - trf), mu_s * f12, mu_s * (f22 - trf)]
        if G > 0:
            q = RC.relax(p11, p12, p22, RC.cinv(X1o, X2o, h), RC.cinv(X1, X2, h), tau, dt)
            p11, p12, p22 = extend_fields([np.where(kp, a, b_) for a, b_ in zip(q, (p11, p12, p22))], kp, h)
            braw = RC.finger(p11, p12, p22, X1, X2, h)
            trb = 0.5 * (braw[0] + braw[2])
            S = [S[0] + G * (braw[0] - trb), S[1] + G * braw[1], S[2] + G * (braw[2] - trb)]
        S = extend_fields(S, kp, h)
        S1, S2, S3 = (np.where(near | ins, a, 0.0) for a in S)
        Jm = traction_jumps(phi, S1, S2, S3, MU_F)
        fb = bulk_solid_force_per(phi, S1, S2, S3, h, h, mode="face")
        dsx = np.gradient(S1, h, axis=1) + np.gradient(S2, h, axis=0)
        dsy = np.gradient(S2, h, axis=1) + np.gradient(S3, h, axis=0)
        J2 = second_order_jumps(phi, Jm, dsx, dsy, mu=MU_F, h=h)
        kw = dict(f_u=fb[0], f_v=fb[1], J2=J2, bc="channel", U_lid=U0 * np.cos(w * t1), conserve=False)
        if k == 0:
            for _ in range(3):
                _, _, _, Gp = sharp_step_per(u, v, h, h, dt, nu, RHO, None, None, phi, Jm, G_old=Gp, **kw)
        u, v, p, Gp = sharp_step_per(u, v, h, h, dt, nu, RHO, None, None, phi, Jm, G_old=Gp, **kw)
        v[0, :] = 0.0
        if not np.all(np.isfinite(u)):
            print(f"  [layer N={N} {case}: non-finite at t={t1:.4f}]", flush=True); break
        um = u.mean(axis=1); hist.append((t1, (1 - fp) * um[jp] + fp * um[jp + 1]))
    um = u.mean(axis=1); ue = u_ex(n * dt); e = um - ue
    return dict(y=yc, u=um, u_exact=ue, emax=float(np.abs(e).max()), el2=float(np.sqrt(np.mean(e ** 2))),
                xvar=float(np.abs(u - um[:, None]).max()), vmax=float(np.abs(v).max()), hist=np.array(hist),
                steps=n, probe_exact=complex(U(np.array([probe]))[0]))


def response(hist, w=OMEGA):
    """Complex amplitude of the probe velocity over the last period (least squares on cos, sin)."""
    t, q = hist[:, 0], hist[:, 1]; m = t > t[-1] - 2 * np.pi / w + 1e-12
    Am = np.column_stack([np.cos(w * t[m]), -np.sin(w * t[m])]); c = np.linalg.lstsq(Am, q[m], rcond=None)[0]
    return complex(c[0], c[1])


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); what = sys.argv[1] if len(sys.argv) > 1 else "conv"
    if what == "conv":
        for case in ("elastic", "sls"):
            for dtp, NS in ((1, (32, 64, 128, 256)), (2, (32, 64, 128))):
                E = []
                for N in NS:
                    t0 = time.perf_counter(); r = run(N, case, dt_power=dtp); E.append((r["emax"], r["el2"]))
                    np.savez(os.path.join(OUT, f"{case}_dt{dtp}_N{N}.npz"), **{k: v for k, v in r.items() if k != "probe_exact"})
                    print(f"layer {case} dt~h^{dtp} N={N}: max err {r['emax']:.3e} L2 {r['el2']:.3e} | x-variation {r['xvar']:.1e} |v| {r['vmax']:.1e} "
                          f"| {r['steps']} steps {time.perf_counter() - t0:.0f}s", flush=True)
                E = np.array(E)
                print(f"layer {case} dt~h^{dtp} orders: max " + " ".join(f"{np.log2(E[i, 0] / E[i + 1, 0]):.2f}" for i in range(len(E) - 1))
                      + " | L2 " + " ".join(f"{np.log2(E[i, 1] / E[i + 1, 1]):.2f}" for i in range(len(E) - 1)), flush=True)
    elif what == "sweep":
        N = int(sys.argv[2]) if len(sys.argv) > 2 else 128; rows = []
        for De in (0.1, 0.3, 1.0, 3.0, 10.0, 30.0):
            r = run(N, "sls", periods=2.0, tau=De / OMEGA); z = response(r["hist"]); ze = r["probe_exact"]
            rows.append((De, abs(z), np.angle(z), abs(ze), np.angle(ze), r["emax"]))
            print(f"layer sweep N={N} De={De:5.1f}: probe amplitude {abs(z):.5f} (exact {abs(ze):.5f}), phase {np.degrees(np.angle(z)):+7.2f} deg "
                  f"(exact {np.degrees(np.angle(ze)):+7.2f}) | max err {r['emax']:.2e}", flush=True)
        np.save(os.path.join(OUT, f"sweep_N{N}.npy"), np.array(rows))
