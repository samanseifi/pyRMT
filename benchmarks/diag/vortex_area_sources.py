"""Single vortex (T = 2): which part of the reference-map transport changes the area of the solid?

The departure points are computed either as in the solver (RK4 through the bicubic-interpolated
cell velocity) or exactly (RK4 on the analytic velocity, 20 substeps); xi is interpolated at them by
Catmull-Rom with or without the clamp to the stencil range, or bilinearly; the band extension is
quadratic or plane. Area of phi0(xi) <= 0 measured as in iim_transport_tests (8x subgrid, ramp).
Usage: ... N variant [variant ...]; variants: base, exact, exact_noclamp, exact_plane, exact_bilinear"""
import os, sys, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'benchmarks')); sys.path.insert(0, ROOT)
import numpy as np
from numba import njit, prange
import iim_transport_tests as T
from pyRMT.functions import advect_reference_map, extrapolate_reference_map
from pyRMT.interpolators import bicubic_interpolate, bilinear_interpolate, cubic_convolution


@njit(cache=True, parallel=True)
def cr_noclamp(u, xq, yq, dx, dy, Nx, Ny):
    out = np.zeros_like(xq)
    for j in prange(xq.shape[0]):
        for i in range(xq.shape[1]):
            x = min(max(xq[j, i] / dx, 0.0), Nx - 1.0); y = min(max(yq[j, i] / dy, 0.0), Ny - 1.0)
            ix = int(np.floor(x)); iy = int(np.floor(y)); fx = x - ix; fy = y - iy
            r = np.zeros(4)
            for m in range(4):
                yg = min(max(iy - 1 + m, 0), Ny - 1); c = np.zeros(4)
                for n in range(4):
                    c[n] = u[yg, min(max(ix - 1 + n, 0), Nx - 1)]
                r[m] = cubic_convolution(c[0], c[1], c[2], c[3], fx)
            out[j, i] = cubic_convolution(r[0], r[1], r[2], r[3], fy)
    return out


def exact_departure(X, Y, t1, dt, TT, sub=20):
    """Cell centres X, Y (physical) at t1 traced back to t1 - dt on the analytic velocity."""
    x, y = X.copy(), Y.copy(); d = -dt / sub; s = t1
    f = lambda a, b, tt: T.velocity("vortex", a, b, tt, TT)
    for _ in range(sub):
        k1 = f(x, y, s); k2 = f(x + .5 * d * k1[0], y + .5 * d * k1[1], s + .5 * d)
        k3 = f(x + .5 * d * k2[0], y + .5 * d * k2[1], s + .5 * d); k4 = f(x + d * k3[0], y + d * k3[1], s + d)
        x = x + d / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]); y = y + d / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]); s += d
    return x, y


import pyRMT.functions as FN
EXT = {"q2_ls": dict(order=2, direct=False, rad=4, wr=3.0, force_ls=True), "q2_direct": dict(order=2, direct=True),
       "cubic": dict(order=3, direct=False), "cubic_direct": dict(order=3, direct=True),
       "cubic_r5": dict(order=3, direct=False, rad=5, wr=4.0), "q2_r5": dict(order=2, direct=False, rad=5, wr=4.0)}


def run(N, variant, TT=2.0):
    FN.EXTRAP_ORDER, FN.EXTRAP_DIRECT, FN.EXTRAP_RAD, FN.EXTRAP_WR = 2, False, 4, 3.0
    if variant in EXT:
        e = EXT[variant]; FN.EXTRAP_ORDER = e["order"]; FN.EXTRAP_DIRECT = e["direct"]
        FN.EXTRAP_RAD = e.get("rad", 4); FN.EXTRAP_WR = e.get("wr", 3.0)
        if e.get("force_ls"): FN.EXTRAP_WR = 3.0 + 1e-15          # route through extrapolate_fields_ls
        variant = "base"
    oracle = variant == "oracle"
    if oracle: variant = "base"
    reext = variant.endswith("_reext")
    if reext: variant = variant[:-len("_reext")]
    keep = int(variant[4:]) if variant.startswith("keep") else 0
    if keep: variant = "base"
    from scipy.ndimage import binary_dilation
    h = 1.0 / N; xc = (np.arange(N) + 0.5) * h; X, Y = np.meshgrid(xc, xc); Xg, Yg = np.meshgrid(np.arange(N) * h, np.arange(N) * h)
    order = 1 if "plane" in variant else None
    phi = T.phi_disc(X, Y); m = (phi <= 0).astype(float); X1, X2 = extrapolate_reference_map(X * m, Y * m, phi, h, h, T.NL, order=order)
    p, _, da = T.chi_sub(X1, X2, T.phi_disc, N); A0 = T.area(p, da)
    nstep = int(np.ceil(TT / (0.25 * h))); dt = TT / nstep; hist = []
    for n in range(nstep):
        phi = T.phi_disc(X1, X2); m = (phi <= 0).astype(float)
        if keep:      # keep the advected values in `keep` layers around the solid; extend only beyond
            m = binary_dilation(phi <= 0, np.ones((3, 3), bool), iterations=keep).astype(float)
        if variant == "base":
            uc, vc = T.velocity("vortex", X, Y, (n + 0.5) * dt, TT)
            X1 = advect_reference_map(X1, uc, vc, Xg, Yg, dt, h, h, phi, "semilagrangian_cubic", 0.0) * m
            X2 = advect_reference_map(X2, uc, vc, Xg, Yg, dt, h, h, phi, "semilagrangian_cubic", 0.0) * m
        else:
            xd, yd = exact_departure(X, Y, (n + 1) * dt, dt, TT)
            xq, yq = xd - 0.5 * h + 2 * h, yd - 0.5 * h + 2 * h          # index coordinates on the padded field
            P1 = np.pad(X1, 2, mode="reflect", reflect_type="odd"); P2 = np.pad(X2, 2, mode="reflect", reflect_type="odd")
            f = {"exact": bicubic_interpolate, "exact_plane": bicubic_interpolate, "exact_noclamp": cr_noclamp,
                 "exact_bilinear": bilinear_interpolate}[variant]
            X1 = f(P1, xq, yq, h, h, N + 4, N + 4) * m; X2 = f(P2, xq, yq, h, h, N + 4, N + 4) * m
        if oracle:
            # band filled with the exact map (cell centres traced back to t = 0 on the analytic flow)
            ex1, ex2 = exact_departure(X, Y, (n + 1) * dt, (n + 1) * dt, TT, sub=4 * (n + 1))
            sol = T.phi_disc(X1, X2) <= 0
            band = (T.phi_disc(ex1, ex2) < T.NL * h * 2) & ~sol
            X1 = np.where(band, ex1, X1); X2 = np.where(band, ex2, X2)
        elif keep and reext:   # kept values decide the new solid; the band is re-extended from it
            X1, X2 = extrapolate_reference_map(X1, X2, np.where(m > 0, -1.0, 1.0), h, h, T.NL - keep, order=order)
            sol = (T.phi_disc(X1, X2) <= 0).astype(float)
            X1, X2 = extrapolate_reference_map(X1 * sol, X2 * sol, np.where(sol > 0, -1.0, 1.0), h, h, T.NL, order=order)
        elif keep:
            X1, X2 = extrapolate_reference_map(X1, X2, np.where(m > 0, -1.0, 1.0), h, h, T.NL - keep, order=order)
        else:
            X1, X2 = extrapolate_reference_map(X1, X2, T.phi_disc(X1, X2), h, h, T.NL, order=order)
        if n % max(1, nstep // 20) == 0 or n == nstep - 1:
            p, _, _ = T.chi_sub(X1, X2, T.phi_disc, N); hist.append(((n + 1) * dt, T.area(p, da) / A0 - 1))
    p, pe, da = T.chi_sub(X1, X2, T.phi_disc, N)
    E = np.abs((p <= 0).astype(float) - (pe <= 0)).sum() * da * da / T.perimeter("vortex")
    return np.array(hist), E


if __name__ == "__main__":
    N = int(sys.argv[1])
    for v in sys.argv[2:]:
        hh, E = run(N, v); a = hh[:, 1]
        print(f'N={N} {v:15s}: area change max {100 * np.abs(a).max():.3f}% (at t={hh[np.abs(a).argmax(), 0]:.2f}), end {100 * a[-1]:+.3f}% | shape error {E:.2e}', flush=True)
