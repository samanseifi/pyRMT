"""Single vortex T = 8 with a guard on the solid indicator: a cell is solid only if phi0(xi) <= 0 AND it
is the previous solid set or one of its 8 neighbours (the interface moves 1/4 cell per step).
The indicator is carried separately; xi and its extension are unchanged. Cell-level diagnostics:
solid cells / initial during the cycle, and cells differing from the exact disc at t = T.
Usage: ... N [guard 0|1]"""
import os, sys, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'benchmarks')); sys.path.insert(0, ROOT)
import numpy as np, iim_transport_tests as T
from scipy.ndimage import binary_dilation
from pyRMT.functions import advect_reference_map, extrapolate_reference_map
N = int(sys.argv[1]); guard = int(sys.argv[2]) if len(sys.argv) > 2 else 1; TT = float(sys.argv[3]) if len(sys.argv) > 3 else 8.0
h = 1.0 / N; xc = (np.arange(N) + 0.5) * h; X, Y = np.meshgrid(xc, xc); Xg, Yg = np.meshgrid(np.arange(N) * h, np.arange(N) * h)
S = T.phi_disc(X, Y) <= 0; X1, X2 = extrapolate_reference_map(X * S, Y * S, np.where(S, -1.0, 1.0), h, h, T.NL)
n0 = S.sum(); nstep = int(np.ceil(TT / (0.25 * h))); dt = TT / nstep; mx = 0.0
for n in range(nstep):
    uc, vc = T.velocity("vortex", X, Y, (n + 0.5) * dt, TT)
    X1 = advect_reference_map(X1, uc, vc, Xg, Yg, dt, h, h, None, "semilagrangian_cubic", 0.0) * S
    X2 = advect_reference_map(X2, uc, vc, Xg, Yg, dt, h, h, None, "semilagrangian_cubic", 0.0) * S
    Snew = T.phi_disc(X1, X2) <= 0                       # advected cells that are still solid
    X1, X2 = extrapolate_reference_map(X1, X2, np.where(Snew, -1.0, 1.0), h, h, T.NL)
    cand = T.phi_disc(X1, X2) <= 0
    S = cand & binary_dilation(S, np.ones((3, 3), bool)) if guard else cand
    mx = max(mx, abs(S.sum() / n0 - 1))
    if n % (nstep // 8) == 0: print(f'  t={(n + 1) * dt:.2f} solid/initial {S.sum() / n0:.3f}', flush=True)
ex = T.phi_disc(X, Y) <= 0
print(f'N={N} T={TT:g} guard={guard}: end solid/initial {S.sum() / n0:.4f}, max change {100 * mx:.2f}%, cells differing from exact {(S != ex).sum()} (perimeter ~{2 * np.pi * 0.15 * N:.0f} cells)')
