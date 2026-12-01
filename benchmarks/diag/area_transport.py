"""Area loss under strong stretching: pure kinematics (no flow solve).

A disc (R = 0.2, centre of the unit box) is carried by the frozen four-cell Taylor-Green velocity
psi = psi0 sin(2 pi x) sin(2 pi y), psi0 = 0.2, for a time T/2 and then by the reversed velocity for
T/2, so the exact final state is the initial disc. T is chosen so that the stretch at T/2 is `lam`.
The reference map is advanced exactly as in the solvers (advect solid cells, zero the rest, extend).
Variants:
  solver   : as in the solvers (mask from the level set BEFORE the step, quadratic extension)
  plane    : the same with the plane-fit extension
  nocut    : xi transported everywhere, never masked or extended (the transport alone)
Reports the area change at T/2 and T, and the final shape error (max |phi| on the initial interface).
Usage: python benchmarks/diag/area_transport.py [lam=1.8]
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import pyRMT.functions as F
from pyRMT.functions import extrapolate_reference_map, advect_reference_map, smoothed_heaviside

R, PSI0, NL, SCHEME = 0.2, 0.2, 5, "semilagrangian_cubic"


def run(N, lam, variant, cfl=0.25):
    h = 1.0 / N; xc = (np.arange(N) + 0.5) * h; Xc, Yc = np.meshgrid(xc, xc)
    Xg, Yg = np.meshgrid(np.arange(N) * h, np.arange(N) * h); k = 2 * np.pi
    uc = PSI0 * k * np.sin(k * Xc) * np.cos(k * Yc); vc = -PSI0 * k * np.cos(k * Xc) * np.sin(k * Yc)
    T2 = np.log(lam) / (PSI0 * k * k)                          # stretch lam at the stagnation point
    n = int(np.ceil(T2 / (cfl * h / (PSI0 * k)))); dt = T2 / n
    phi0 = lambda a, b: np.hypot(a - 0.5, b - 0.5) - R
    area = lambda p: np.sum(1.0 - smoothed_heaviside(p, 1.5 * h)) * h * h
    F.EXTRAP_ORDER = 1 if variant == "plane" else 2
    if variant == "nocut":
        X1, X2 = Xc.copy(), Yc.copy()
    else:
        phi = phi0(Xc, Yc); sm = (phi <= 0).astype(float)
        X1, X2 = extrapolate_reference_map(Xc * sm, Yc * sm, phi, h, h, NL)
    A0 = area(phi0(X1, X2)); out = {}
    for leg, sgn in (("half", 1.0), ("full", -1.0)):
        for _ in range(n):
            phi = phi0(X1, X2)
            if variant == "nocut":
                X1 = advect_reference_map(X1, sgn * uc, sgn * vc, Xg, Yg, dt, h, h, phi, SCHEME, 4 * h)
                X2 = advect_reference_map(X2, sgn * uc, sgn * vc, Xg, Yg, dt, h, h, phi, SCHEME, 4 * h)
            else:
                sm = (phi <= 0).astype(float)
                X1 = advect_reference_map(X1, sgn * uc, sgn * vc, Xg, Yg, dt, h, h, phi, SCHEME, 4 * h) * sm
                X2 = advect_reference_map(X2, sgn * uc, sgn * vc, Xg, Yg, dt, h, h, phi, SCHEME, 4 * h) * sm
                X1, X2 = extrapolate_reference_map(X1, X2, phi, h, h, NL)
        out[leg] = area(phi0(X1, X2)) / A0 - 1.0
    phi = phi0(X1, X2); ring = np.abs(phi0(Xc, Yc)) < 0.5 * h
    out["shape"] = np.abs(phi[ring]).max()
    F.EXTRAP_ORDER = 2
    return out


if __name__ == "__main__":
    lam = float(sys.argv[1]) if len(sys.argv) > 1 else 1.8
    for variant in ("solver", "plane", "nocut"):
        for N in (64, 128, 256):
            r = run(N, lam, variant)
            print(f"{variant:7s} N={N:3d}: area at max stretch {100 * r['half']:+.3f}%  after return {100 * r['full']:+.3f}%  shape error {r['shape']:.2e}", flush=True)
