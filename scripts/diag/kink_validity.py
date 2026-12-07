"""Is the kink-aware transport velocity u_s = u - d a - d^2 b / 2 a valid continuation of the solid
velocity in the fluid band? Oscillating disc (jain_rm settings, viscosity mu given), baseline run.

At saved times: (1) per band layer (distance d from the interface in cells) the size of the applied
correction against the flow speed, and the largest corrected speed; (2) the tangential velocity along
the interface normal at the 45-degree point (largest shear traction), raw and corrected, with the
imposed slope jump a = [du_t/dn] and the viscous length sqrt(nu t).
Usage: python scripts/diag/kink_validity.py N mu [mu ...]"""
import os, sys, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'benchmarks')); sys.path.insert(0, ROOT)
import numpy as np, iim_tg_cases as T
from scipy.ndimage import map_coordinates
from pyRMT.functions import solid_cauchy_stress
from pyRMT.iim import traction_jumps, second_order_jumps, solid_side_velocity
from pyRMT.sharp import extend as _extend, interior_mask as _nb, NL
N = int(sys.argv[1])
for mu in [float(a) for a in sys.argv[2:]]:
    c = dict(T.CASES['jain_rm'], mu_f=mu, t_end=0.2, snaps=(0.025, 0.05, 0.1, 0.2)); T.CASES['probe'] = c
    _, sn = T.run('probe', N); h = 1.0 / N; xc = (np.arange(N) + 0.5) * h; X, Y = np.meshgrid(xc, xc)
    for ts, d_ in sorted(sn.items()):
        u, v, phi, X1, X2 = d_['u'], d_['v'], d_['phi'], d_['X1'], d_['X2']
        ins = phi <= 0; near = phi < (NL - 1) * h
        sxx, sxy, syy, _ = solid_cauchy_stress(X1, X2, h, h, c['mu_s'], 0.0, phi, isochoric=True, detg_clamp=3.0)
        trs = 0.5 * (sxx + syy); e1, e2, e3 = _extend([sxx - trs, sxy, syy - trs], _nb(ins, False), h)
        S1, S2, S3 = (np.where(near, e, 0.0) for e in (e1, e2, e3))
        J = traction_jumps(phi, S1, S2, S3, mu)
        dsx = np.gradient(S1, h, axis=1) + np.gradient(S2, h, axis=0); dsy = np.gradient(S2, h, axis=1) + np.gradient(S3, h, axis=0)
        J2 = second_order_jumps(phi, J, dsx, dsy, mu=mu, h=h)
        uc = 0.5 * (u[:, :-1] + u[:, 1:]); vc = 0.5 * (v[:-1, :] + v[1:, :])
        us, vs = solid_side_velocity(u, v, phi, J, h, band=3.0, J2=J2)
        gy, gx = np.gradient(phi, h); g = np.hypot(gx, gy) + 1e-12; nx, ny = gx / g, gy / g; d = phi / g
        a_mag = np.hypot(J['ux'] * nx + J['uy'] * ny, J['vx'] * nx + J['vy'] * ny)
        U = np.hypot(uc, vc).max(); corr = np.hypot(us - uc, vs - vc)
        ring = np.abs(d) < h
        print(f"mu={mu:g} N={N} t={ts}: flow speed max {U:.3f}; |a| = |[du/dn]| on the interface: mean {a_mag[ring].mean():.1f} max {a_mag[ring].max():.1f}"
              f"  -> a*h = {a_mag[ring].max() * h:.3f};  viscous length sqrt(nu t) = {np.sqrt(mu * ts) / h:.2f} cells")
        for k in range(3):
            m = (d > k * h) & (d <= (k + 1) * h)
            print(f"     fluid layer {k + 1}: correction rms {np.sqrt(np.mean(corr[m] ** 2)):.3f} max {corr[m].max():.3f}"
                  f" | corrected speed max {np.hypot(us, vs)[m].max():.3f} (raw {np.hypot(uc, vc)[m].max():.3f})")
        # normal profile at the 45-degree point
        th = np.pi / 4; rr = np.linspace(0.1, 0.35, 2001); px = 0.5 + rr * np.cos(th); py = 0.5 + rr * np.sin(th)
        f = lambda q, x, y: map_coordinates(q, [np.atleast_1d(y) / h - 0.5, np.atleast_1d(x) / h - 0.5], order=1)
        r0 = rr[np.argmin(np.abs(f(phi, px, py)))]; x0, y0 = 0.5 + r0 * np.cos(th), 0.5 + r0 * np.sin(th)
        n0 = np.array([f(nx, x0, y0)[0], f(ny, x0, y0)[0]]); n0 /= np.linalg.norm(n0); t0 = np.array([-n0[1], n0[0]])
        s = np.arange(-3, 3.01, 0.5) * h; xs, ys = x0 + s * n0[0], y0 + s * n0[1]
        ut = f(uc, xs, ys) * t0[0] + f(vc, xs, ys) * t0[1]; ust = f(us, xs, ys) * t0[0] + f(vs, xs, ys) * t0[1]
        at = (f(J['ux'], x0, y0)[0] * n0[0] + f(J['uy'], x0, y0)[0] * n0[1]) * t0[0] + (f(J['vx'], x0, y0)[0] * n0[0] + f(J['vy'], x0, y0)[0] * n0[1]) * t0[1]
        gs = (ut[2] - ut[0]) / h                                   # solid-side slope, from s = -3h .. -2h
        print(f"     45-deg normal profile (s/h: tangential velocity raw | corrected), imposed slope jump a_t = {at:.1f} (a_t*h = {at * h:.3f}), solid-side slope {gs:.1f}")
        print("       " + "  ".join(f"{si / h:+.1f}: {a_:+.3f}|{b_:+.3f}" for si, a_, b_ in zip(s, ut, ust)))
