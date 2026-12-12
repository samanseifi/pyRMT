"""How much does the velocity change across the cells next to the interface? 'Slip' = raw cell velocity
at fluid cells 1-2 cells outside the interface minus the smooth (least-squares) continuation of the
solid velocity, as a fraction of the largest solid speed. Lid snapshots (N = 192, mu = 0.01) and the
oscillating disc at mu = 1e-3 and 1e-2 (N = 128) for calibration."""
import os, sys, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'benchmarks')); sys.path.insert(0, ROOT)
import numpy as np, iim_tg_cases as T
from pyRMT.sharp import extend as _extend, interior_mask as _nb
def slip(uc, vc, phi, h):
    ins = phi <= 0; e1, e2 = _extend([uc, vc], _nb(ins, False), h)
    gy, gx = np.gradient(phi, h); d = phi / (np.hypot(gx, gy) + 1e-12)
    m = (d > 0.5 * h) & (d < 2.0 * h); s = np.hypot(uc - e1, vc - e2); Us = np.hypot(uc, vc)[ins].max()
    j, i = np.unravel_index(np.argmax(np.where(m, s, 0)), s.shape)
    return s[m].mean() / Us, s[m].max() / Us, Us, ((i + .5) * h, (j + .5) * h)
print('lid-driven cavity, N = 192, mu = 0.01:')
S = np.load(os.path.join(ROOT, 'outputs', 'iim_lid', 'snaps_gform_kink_N192.npz'), allow_pickle=True)['snaps']
for d in S:
    a, b, Us, xy = slip(d['uc'], d['vc'], d['phi'], 1.0 / 192)
    print(f"   t={float(d['t']):5.2f}: slip mean {100 * a:5.1f}% max {100 * b:5.1f}% of the solid speed {Us:.3f}; largest at ({xy[0]:.2f}, {xy[1]:.2f}); top of disc y = {d['Yc'][d['phi'] <= 0].max():.3f}")
for mu in (1e-3, 1e-2):
    T.CASES['probe'] = dict(T.CASES['jain_rm'], mu_f=mu, t_end=0.2, snaps=(0.05, 0.1, 0.2)); _, sn = T.run('probe', 128)
    print(f'oscillating disc, N = 128, mu = {mu:g}:')
    for ts, d in sorted(sn.items()):
        a, b, Us, xy = slip(d['uc'], d['vc'], d['phi'], 1.0 / 128)
        print(f"   t={ts:5.2f}: slip mean {100 * a:5.1f}% max {100 * b:5.1f}% of the solid speed {Us:.3f}")
