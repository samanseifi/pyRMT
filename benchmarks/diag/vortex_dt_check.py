"""Vortex case: strain/kinetic energy and centroid at t = 0.6 for the standard step and half of it, fixed grid.
Shows how much of the grid-to-grid difference on the fine grids is time error."""
import os, sys, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, os.path.join(ROOT, 'benchmarks')); sys.path.insert(0, ROOT)
import numpy as np, iim_vortex_disc as V
for N in [int(a) for a in sys.argv[1:]]:
    a = V.cached('sharp', N, model='gform')
    b = V.run_sharp(N, 0.6, model='gform', tau=np.inf, dt_scale=0.5, history=True)
    print('dtcheck %s N=%d: |dW| %.2e  |dKE| %.2e  centroid %.2e   (W %.6e, KE %.6e)' % (V.XI_VELOCITY, N, abs(float(a['W']) - float(b['W'])),
          abs(float(a['KE']) - float(b['KE'])), float(np.hypot(a['cx'] - b['cx'], a['cy'] - b['cy'])), float(a['W']), float(a['KE'])), flush=True)
