"""Single vortex, T = 8: when does the transport start creating spurious solid, and how thick is the
filament then? Thickness in cells ~ 2 * (solid cells) / (boundary cells). Usage: ... N"""
import os, sys, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'benchmarks')); sys.path.insert(0, ROOT)
import numpy as np, iim_transport_tests as T
from pyRMT.functions import advect_reference_map, extrapolate_reference_map
N = int(sys.argv[1]); TT = 8.0; h = 1.0 / N; xc = (np.arange(N) + 0.5) * h; X, Y = np.meshgrid(xc, xc)
Xg, Yg = np.meshgrid(np.arange(N) * h, np.arange(N) * h)
phi = T.phi_disc(X, Y); m = (phi <= 0).astype(float); X1, X2 = extrapolate_reference_map(X * m, Y * m, phi, h, h, T.NL)
n0 = (phi <= 0).sum(); nstep = int(np.ceil(TT / (0.25 * h))); dt = TT / nstep
for n in range(nstep // 2):
    uc, vc = T.velocity("vortex", X, Y, (n + 0.5) * dt, TT)
    phi = T.phi_disc(X1, X2); m = (phi <= 0).astype(float)
    X1 = advect_reference_map(X1, uc, vc, Xg, Yg, dt, h, h, phi, "semilagrangian_cubic", 0.0) * m
    X2 = advect_reference_map(X2, uc, vc, Xg, Yg, dt, h, h, phi, "semilagrangian_cubic", 0.0) * m
    X1, X2 = extrapolate_reference_map(X1, X2, T.phi_disc(X1, X2), h, h, T.NL)
    s = T.phi_disc(X1, X2) <= 0
    b = s & ~(np.roll(s, 1, 0) & np.roll(s, -1, 0) & np.roll(s, 1, 1) & np.roll(s, -1, 1))
    if n % (nstep // 80) == 0 or s.sum() > 1.05 * n0:
        print(f't={(n + 1) * dt:.3f} solid cells/initial {s.sum() / n0:.3f} thickness ~{2 * s.sum() / max(b.sum(), 1):.2f} cells', flush=True)
    if s.sum() > 1.05 * n0: break
# where are the spurious cells? compare with the previous solid set
sp = s & ~(phi <= 0)
j, i = np.nonzero(sp)
d = np.where(phi <= 0, 0, 1)
from scipy.ndimage import distance_transform_edt
dist = distance_transform_edt(~(phi <= 0))
print('new solid cells this step:', sp.sum(), ' distance to previous solid (cells): max', dist[sp].max(), ' rows', sorted(set(j.tolist()))[:12], ' cols', sorted(set(i.tolist()))[:12])
