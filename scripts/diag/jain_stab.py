"""Oscillating disc (jain_rm) with a stabilisation of the elastic coupling and a transport variant.
Settings by environment (PYRMT_SOLID_VISC, PYRMT_ELASTIC_IMP, PYRMT_XI_TRANSPORT, PYRMT_XI_KEEP).
Reports area, strain-energy peak, KE/W at t=1 and the energy residual (compact dissipation; the
artificial solid viscosity's own dissipation is NOT counted, so with it e_E includes that loss)."""
import os, sys, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'benchmarks')); sys.path.insert(0, ROOT)
import numpy as np, iim_tg_cases as T
tag = ' '.join(f'{k[6:]}={os.environ[k]}' for k in sorted(os.environ) if k.startswith('PYRMT_') and k != 'PYRMT_XI_VELOCITY')
for N in [int(a) for a in sys.argv[1:]]:
    h, _ = T.run('jain_rm', N); t, KE, W, A, D, _, dis = h.T[:7]
    e = (KE + W + np.cumsum(dis * np.diff(t, prepend=0.0))) / (KE[0] + W[0]) - 1; a = A / A[0] - 1
    print(f'[{tag}] N={N}: t_end {t[-1]:.2f} area min {100 * a.min():+.3f}% end {100 * a[-1]:+.3f}% | W peak {W.max():.5f} KE(1) {KE[-1]:.5f} W(1) {W[-1]:.5f} | e_E max {100 * np.abs(e).max():.2f}%', flush=True)
