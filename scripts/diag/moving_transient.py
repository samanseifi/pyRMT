"""Moving pre-stretched disc, sharp: velocity order during the transient (t = 0.2), dt ~ h^2."""
import os, sys, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, os.path.join(ROOT, 'benchmarks')); sys.path.insert(0, ROOT)
import numpy as np, iim_moving_disc as T
T.T_END = 0.2; F = {}
for N, f in ((32, 1.0), (64, 0.5), (128, 0.25)):
    T.DT_FACTOR = f; F[N] = T.run(N, 'sharp', fields=True)[1]
R = lambda f: 0.25 * (f[0::2, 0::2] + f[1::2, 0::2] + f[0::2, 1::2] + f[1::2, 1::2])
d = []
for a in (32, 64):
    dv = np.hypot(F[a]['uc'] - R(F[2 * a]['uc']), F[a]['vc'] - R(F[2 * a]['vc'])); d.append((np.sqrt(np.mean(dv ** 2)), dv.max()))
print('transient %s: vel L2 %.2e %.2e order %.2f | max %.2e %.2e order %.2f' % (T.XI_VELOCITY, d[0][0], d[1][0], np.log2(d[0][0] / d[1][0]), d[0][1], d[1][1], np.log2(d[0][1] / d[1][1])))
