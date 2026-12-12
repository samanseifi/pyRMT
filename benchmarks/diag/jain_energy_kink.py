"""Oscillating disc (jain_rm): energy-budget residual against the parameters of the kink-aware
transport velocity (band width in cells, second-derivative term). Usage: ... N"""
import os, sys, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'benchmarks')); sys.path.insert(0, ROOT)
import numpy as np, iim_tg_cases as T
N = int(sys.argv[1])
for band, second in ((3.0, True), (3.0, False), (1.5, True), (2.0, True), (5.0, True)):
    T.KINK_BAND, T.KINK_SECOND = band, second
    h, _ = T.run('jain_rm', N, xi_velocity="kink"); t, KE, W, A, D, dis = h.T[:6]
    e = (KE + W + np.cumsum(dis * np.diff(t, prepend=0.0))) / (KE[0] + W[0]) - 1
    print(f'N={N} band {band:g} second {second!s:5s}: t_end {t[-1]:.2f} residual max {100 * abs(e).max():.2f}%  t=1 {100 * e[-1]:+.2f}%  area {100 * (A[-1] / A[0] - 1):+.2f}%', flush=True)
