"""Lid, N=128, kink transport: is the interior dilation of the disc the divergence of the cell-centred
transport velocity (face velocities averaged to the centres)? Integrate that divergence over the material
interior in time and compare with the measured dilation 1 - det(grad xi)."""
import os, sys, warnings; warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, 'benchmarks')); sys.path.insert(0, ROOT)
import numpy as np, iim_lid_disc as L
N = int(sys.argv[1]); h = 1.0 / N; TS = list(np.round(np.arange(0.1, 8.001, 0.1), 3)); A = np.pi * L.R ** 2
tr, snaps = L.run_sharp(N, 4.0, 8.0, snap_times=TS)
bins = [(0, .5), (.5, .8), (.8, .9)]
rate = []; dil = []
for s in snaps:
    X1, X2 = s['X1'], s['X2']; r = np.hypot(X1 - L.X0, X2 - L.Y0) / L.R
    div = np.gradient(s['uc'], h, axis=1) + np.gradient(s['vc'], h, axis=0)           # of the transport field
    det = np.gradient(X1, h, axis=1) * np.gradient(X2, h, axis=0) - np.gradient(X1, h, axis=0) * np.gradient(X2, h, axis=1)
    ins = s['phi'] <= 0
    rate.append([100 * div[ins & (r >= a) & (r < b)].sum() * h * h / A for a, b in bins])
    dil.append([100 * (1 - det)[ins & (r >= a) & (r < b)].sum() * h * h / A for a, b in bins])
rate = np.array(rate); dil = np.array(dil); t = np.array([s['t'] for s in snaps])
cum = np.cumsum(rate, axis=0) * 0.1
np.savez(sys.argv[2], t=t, rate=rate, dil=dil, cum=cum)
print('intdiv N=%d   t | measured dilation (%% of disc area) r<0.5, 0.5-0.8, 0.8-0.9 | time integral of div(cell-centred velocity) over the same material' % N)
for T in (2, 3, 4, 4.5, 5, 5.5, 6, 7, 8):
    i = np.argmin(abs(t - T)); print('intdiv  %4.1f | %+.3f %+.3f %+.3f | %+.3f %+.3f %+.3f' % (t[i], *dil[i], *cum[i]), flush=True)
