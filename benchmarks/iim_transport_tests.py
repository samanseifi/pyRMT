"""Transport of the reference map alone, in prescribed flows (no momentum, no stress).

The scheme of the FSI drivers: the reference map xi is advected by the RK4 semi-Lagrangian backtrace
with monotone bicubic interpolation, multiplied by the solid indicator, and re-extended by the
quadratic least-squares fit (NL = 5 layers); the interface is the zero level of phi = phi0(xi).

  zalesak : slotted disc (centre (0.5, 0.75), R = 0.15, slot 0.05 wide reaching y = 0.85) in rigid
            rotation about the box centre, one revolution (T = 1). xi stays affine, so every step
            of the scheme is exact up to the backtrace; the test checks that nothing else adds error.
            Reported: Jain et al. (2019) metric ||xi_end - xi_0||_2 over the solid cells.
  vortex  : disc (centre (0.5, 0.75), R = 0.15) in the time-reversed single vortex,
            psi = sin^2(pi x) sin^2(pi y) cos(pi t / T) / pi, T = 2 or 8 (LeVeque 1996; Rider & Kothe
            1998). The map becomes strongly nonlinear; the disc is stretched into a filament and
            returns to its initial shape at t = T. T = 2 (largest stretch 4.9) converges at second
            order; T = 8 (stretch 20) fails: past a stretch of ~5 at N = 64 (6.7 at N = 128) the
            extension errors, magnified by the stretch, put solid values of xi in fluid cells and
            the solid spreads (scripts/diag/vortex_breakdown.py, vortex_xi_error.py,
            vortex_stretch.py; a guard that admits new solid cells only next to the old ones,
            vortex_guard.py, does not help).
Shape error after the cycle: E = int |chi - chi_exact| dA divided by the exact perimeter, chi from
phi0(xi) evaluated on a subgrid 8x finer (xi interpolated bicubically); area change dA/A0 from the
same subgrid with a 1.5-subcell linear ramp, at the end and as the largest change during the cycle.
Usage: python benchmarks/iim_transport_tests.py <zalesak|vortex2|vortex8> N [N ...]
Results are cached in outputs/iim_transport/.
"""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from pyRMT.functions import advect_reference_map, extrapolate_reference_map
from pyRMT.interpolators import bicubic_interpolate

OUT = os.path.join(ROOT, "outputs", "iim_transport")
NL, C, R = 5, (0.5, 0.75), 0.15
SLOT_W, SLOT_TOP = 0.05, 0.85
SUB = 8


def phi_disc(a, b):
    return np.hypot(a - C[0], b - C[1]) - R


def phi_zalesak(a, b):
    """Slotted disc: disc minus the slot rectangle |x - 0.5| <= W/2, y <= SLOT_TOP (CSG, exact sign)."""
    dx = np.abs(a - C[0]) - 0.5 * SLOT_W; dy = b - SLOT_TOP              # slot = {dx <= 0, dy <= 0}
    out = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)); ins = np.minimum(np.maximum(dx, dy), 0)
    slot = out + ins                                                     # signed distance to the slot
    return np.maximum(phi_disc(a, b), -slot)


def velocity(case, x, y, t, T):
    if case == "zalesak":
        w = 2 * np.pi
        return -w * (y - 0.5), w * (x - 0.5)
    c = np.cos(np.pi * t / T)
    u = -2 * np.sin(np.pi * x) ** 2 * np.sin(np.pi * y) * np.cos(np.pi * y) * c
    v = 2 * np.sin(np.pi * y) ** 2 * np.sin(np.pi * x) * np.cos(np.pi * x) * c
    return u, v


def chi_sub(X1, X2, phi0, N):
    """Solid indicator on the SUB-times finer subgrid, from xi interpolated by the local bicubic
    (Catmull-Rom) of the transport, exact for an affine map. (A global spline, scipy map_coordinates
    order 3, rings from the edge of the extension band into the interface: 1e-3 errors in xi.)"""
    h = 1.0 / N; n = N * SUB; s = (np.arange(n) + 0.5) / n
    xs, ys = np.meshgrid(s, s)
    a = bicubic_interpolate(X1, xs - 0.5 * h, ys - 0.5 * h, h, h, N, N)
    b = bicubic_interpolate(X2, xs - 0.5 * h, ys - 0.5 * h, h, h, N, N)
    # only points whose cell lies within 3h of the interface: their 4x4 stencil is then inside the
    # NL = 5 band; beyond it xi is zero and the interpolant can map a point back into the shape
    pc = phi0(X1, X2); i = np.minimum((xs / h).astype(int), N - 1); j = np.minimum((ys / h).astype(int), N - 1)
    near = pc[j, i] < 3 * h
    return np.where(near, phi0(a, b), np.inf), phi0(xs, ys), 1.0 / n


def area(p, da):
    """Area of {p <= 0} on the subgrid with a linear ramp of half-width 1.5 subcells (second order;
    counting points instead leaves a pixel noise of ~1e-3 at N = 50 for a rotated shape)."""
    eps = 1.5 * da
    return float(np.clip(0.5 - 0.5 * p / eps, 0.0, 1.0).sum() * da * da)


def perimeter(case):
    if case == "zalesak":
        th = np.arcsin(0.5 * SLOT_W / R); ybot = C[1] - R * np.cos(th)
        return R * (2 * np.pi - 2 * th) + 2 * (SLOT_TOP - ybot) + SLOT_W
    return 2 * np.pi * R


def run(case, N, T, snap=None):
    """snap: a time at which xi is also returned (X1s, X2s), for figures; does not change the run."""
    h = 1.0 / N; xc = (np.arange(N) + 0.5) * h; X, Y = np.meshgrid(xc, xc)
    Xg, Yg = np.meshgrid(np.arange(N) * h, np.arange(N) * h)
    phi0 = phi_zalesak if case == "zalesak" else phi_disc
    phi = phi0(X, Y); m = (phi <= 0).astype(float)
    X1, X2 = extrapolate_reference_map(X * m, Y * m, phi, h, h, NL)
    X10, X20, ins0 = X1.copy(), X2.copy(), phi <= 0
    umax = 2 * np.pi * 0.5 if case == "zalesak" else 1.0
    nstep = int(np.ceil(T / (0.25 * h / umax))); dt = T / nstep
    p, _, da = chi_sub(X1, X2, phi0, N); A0 = area(p, da)
    amax = 0.0; ks = None if snap is None else int(round(snap / dt)) - 1; S = {}
    for n in range(nstep):
        uc, vc = velocity(case, X, Y, (n + 0.5) * dt, T)              # frozen at the mid-step
        phi = phi0(X1, X2); m = (phi <= 0).astype(float)
        X1 = advect_reference_map(X1, uc, vc, Xg, Yg, dt, h, h, phi, "semilagrangian_cubic", 0.0) * m
        X2 = advect_reference_map(X2, uc, vc, Xg, Yg, dt, h, h, phi, "semilagrangian_cubic", 0.0) * m
        X1, X2 = extrapolate_reference_map(X1, X2, phi0(X1, X2), h, h, NL)
        if n % max(1, nstep // 40) == 0 or n == nstep - 1:
            p, _, _ = chi_sub(X1, X2, phi0, N); amax = max(amax, abs(area(p, da) / A0 - 1))
        if n == ks: S = dict(X1s=X1.copy(), X2s=X2.copy())
    p, pe, da = chi_sub(X1, X2, phi0, N)
    E = np.abs((p <= 0).astype(float) - (pe <= 0)).sum() * da * da / perimeter(case)
    dA = area(p, da) / A0 - 1
    ins = ins0 & (phi0(X1, X2) <= 0)
    Exi = (np.sqrt(np.sum((X1 - X10)[ins] ** 2)), np.sqrt(np.sum((X2 - X20)[ins] ** 2)))
    return dict(E=E, dA=dA, amax=amax, Exi=Exi, nstep=nstep, X1=X1, X2=X2, **S)


def cached(case, N):
    os.makedirs(OUT, exist_ok=True)
    fn = os.path.join(OUT, f"{case}_N{N}.npz")
    if os.path.isfile(fn):
        return dict(np.load(fn, allow_pickle=True))
    kind, T = ("zalesak", 1.0) if case == "zalesak" else ("vortex", float(case[len("vortex"):]))
    r = run(kind, N, T); np.savez(fn, **r); return r


if __name__ == "__main__":
    case = sys.argv[1]; prev = None
    for N in [int(a) for a in sys.argv[2:]]:
        r = cached(case, N); E = float(r["E"])
        rate = "" if prev is None or E == 0 or prev == 0 else f"  rate {np.log(prev / E) / np.log(N / pN):.2f}"
        print(f"{case} N={N}: shape error {E:.3e} ({E * N:.3f} cells){rate} | area change end {100 * float(r['dA']):+.4f}%"
              f"  max during {100 * float(r['amax']):.4f}% | ||dxi||_2 = {float(r['Exi'][0]):.2e}, {float(r['Exi'][1]):.2e}", flush=True)
        prev, pN = E, N
