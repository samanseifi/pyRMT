"""Jain disc, N = 128: energy-budget residual at the standard step and at half of it."""
import os, sys, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, os.path.join(ROOT, 'benchmarks')); sys.path.insert(0, ROOT)
import numpy as np, iim_tg_cases as T
for sc in (1.0, 0.5):
    h, _ = T.run('jain_rm', 128, dt_scale=sc, xi_velocity=T.XI_VELOCITY); t, KE, W, A, D, dis = h.T[:6]
    tot = KE + W + np.cumsum(dis * np.diff(t, prepend=0.0)); E0 = KE[0] + W[0]
    print('jaindt %s dt x%g: residual at t=0.1 %+.2f%%, t=0.5 %+.2f%%, t=1 %+.2f%% | KE(1) %.5f W(1) %.5f area %+.2f%%' % (T.XI_VELOCITY, sc,
          100 * (tot[np.argmin(abs(t - 0.1))] / E0 - 1), 100 * (tot[np.argmin(abs(t - 0.5))] / E0 - 1), 100 * (tot[-1] / E0 - 1), KE[-1], W[-1], 100 * (A[-1] / A[0] - 1)), flush=True)
