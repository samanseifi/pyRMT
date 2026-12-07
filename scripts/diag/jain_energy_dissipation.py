"""Oscillating disc (jain_rm) and the fluid-only control: energy-budget residual with the dissipation
measured two ways -- cell-centred central differences of the averaged velocity (the paper's diagnostic)
and the compact MAC form, the exact dissipation of the 5-point viscous operator. Usage: ... N [N ...]"""
import os, sys, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'benchmarks')); sys.path.insert(0, ROOT)
import numpy as np, iim_tg_cases as T
T.CASES['fluid'] = dict(T.CASES['jain_rm'], mu_s=0.0, G=0.0)
for N in [int(a) for a in sys.argv[1:]]:
    for case in ('jain_rm', 'fluid'):
        h, _ = T.run(case, N); t, KE, W, A, D, dis, dc = h.T[:7]; dt = np.diff(t, prepend=0.0); E0 = KE[0] + W[0]
        e1 = (KE + W + np.cumsum(dis * dt)) / E0 - 1; e2 = (KE + W + np.cumsum(dc * dt)) / E0 - 1
        i5 = np.argmin(abs(t - 0.5))
        print(f'N={N} {case:8s}: central-avg diss: max {100 * abs(e1).max():.2f}% t=1 {100 * e1[-1]:+.2f}% | compact diss: max {100 * abs(e2).max():.2f}%'
              f' t=0.5 {100 * e2[i5]:+.2f}% t=1 {100 * e2[-1]:+.2f}% | dissipated {100 * np.sum(dc * dt) / E0:.1f}% vs {100 * np.sum(dis * dt) / E0:.1f}% of E0', flush=True)
