"""Lid case: variants of the cell-centred transport velocity built from the kink-corrected face field.
  kink     face average (the method of the paper)
  divfree  face average, then [1,2,1]/4 along the other direction: zero centred divergence
  p4       4th-order face-to-centre interpolation
  p4s5     p4, then [-1,8,18,8,-1]/32 along the other direction: zero centred divergence
Prints the distance to Casquero, the area change and where in the reference disc it sits.
Usage: python benchmarks/diag/lid_transport_velocity_variants.py <N> <mode> <out.npy> [band = 3] [t_end = 8]
Result at N = 128, t <= 24 (2026-12-03): kink 3.97e-4 / +0.31%; divfree 6.98e-4 / +0.07%; p4 3.36e-4 /
+0.45%; p4s5 4.57e-4 / +0.38%. No variant improves both; the paper keeps the face average.
"""
import os, sys, warnings; warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, 'benchmarks')); sys.path.insert(0, ROOT)
import numpy as np, iim_lid_disc as L, pyRMT.iim as I
from scipy.spatial import cKDTree
N = int(sys.argv[1]); mode = sys.argv[2]; h = 1.0 / N; A = np.pi * L.R ** 2
ssv = I.solid_side_velocity
def sm(uc, vc):
    u2 = uc.copy(); u2[1:-1, :] = 0.25 * (uc[2:, :] + 2 * uc[1:-1, :] + uc[:-2, :])
    v2 = vc.copy(); v2[:, 1:-1] = 0.25 * (vc[:, 2:] + 2 * vc[:, 1:-1] + vc[:, :-2])
    return u2, v2
BAND = float(sys.argv[4]) if len(sys.argv) > 4 else 3.0; TEND = float(sys.argv[5]) if len(sys.argv) > 5 else 8.0
if mode == 'divfree':
    I.solid_side_velocity = lambda *a, **k: sm(*ssv(*a, **dict(k, band=BAND)))
def p4x(us):      # faces (Ny, Nx+1) -> centres, 4th order along x; walls: odd reflection of the normal velocity
    g = np.pad(us, ((0, 0), (1, 1)), mode='reflect', reflect_type='odd')
    return (-g[:, :-3] + 9 * g[:, 1:-2] + 9 * g[:, 2:-1] - g[:, 3:]) / 16.0
def s5(q, ax):    # [-1, 8, 18, 8, -1]/32 along ax (= centred difference of the 4th-order centred stream function)
    g = np.pad(q, [(2, 2) if a == ax else (0, 0) for a in (0, 1)], mode='edge'); n = q.shape[ax]
    sl = lambda k: tuple(slice(k, k + n) if a == ax else slice(None) for a in (0, 1))
    return (-g[sl(0)] + 8 * g[sl(1)] + 18 * g[sl(2)] + 8 * g[sl(3)] - g[sl(4)]) / 32.0
def hi(*a, **k):
    us, vs = ssv(*a, **dict(k, band=BAND, faces=True)); uc = p4x(us); vc = p4x(vs.T).T
    return (s5(uc, 0), s5(vc, 1)) if mode == 'p4s5' else (uc, vc)
if mode in ('p4', 'p4s5'):
    I.solid_side_velocity = hi
TS = [t for t in (0.02, 3.0, 4.5, 5.0, 5.5, 6.0, 8.0, 12.0, 18.0, 24.0) if t <= TEND]
tr, snaps = L.run_sharp(N, 4.0, TEND, snap_times=TS)
cq = np.loadtxt('data/Casquero2018_fig2f_dcib1024.csv', delimiter=',', skiprows=1)
m8 = tr[:, 0] <= 8.0
print('dftest %s band %g N=%d: to Casquero t<=8 %.2e, t<=%g %.2e, J [%.3f, %.3f], W peak %.5f' % (mode, BAND, N, cKDTree(cq).query(tr[m8, 1:3])[0].mean(), TEND, cKDTree(cq).query(tr[:, 1:3])[0].mean(), tr[:, 3].min(), tr[:, 4].max(), tr[:, 8].max()))
e = 1.5 * h; W = lambda p: 1 - np.where(p < -e, 0.0, np.where(p > e, 1.0, 0.5 * (1 + p / e + np.sin(np.pi * p / e) / np.pi)))
A0 = W(snaps[0]['phi']).sum() * h * h
for s in snaps[1:]:
    X1, X2 = s['X1'], s['X2']; r = np.hypot(X1 - L.X0, X2 - L.Y0) / L.R; w = W(s['phi'])
    det = np.gradient(X1, h, axis=1) * np.gradient(X2, h, axis=0) - np.gradient(X1, h, axis=0) * np.gradient(X2, h, axis=1)
    dil = 100 * w * (1 - det) * h * h / A
    print('dftest %s t=%.1f: area %+.3f%% | interior (r<0.8) %+.3f  ring 0.8-0.9 %+.3f  edge (r>0.9) %+.3f' % (mode, s['t'], 100 * (w.sum() * h * h / A0 - 1),
          dil[r < 0.8].sum(), dil[(r >= 0.8) & (r < 0.9)].sum(), dil[r >= 0.9].sum()), flush=True)
np.save(sys.argv[3], tr)
