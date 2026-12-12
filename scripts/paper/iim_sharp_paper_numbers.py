"""Numbers quoted in the sharp-interface paper (lid, vortex convergence, disc-in-vortex cases), from the
cached runs of the transport set by PYRMT_XI_VELOCITY (default kink; grid = the uncorrected velocity).
Run scripts/runs/reruns_kink.sh first. Usage: python scripts/paper/iim_sharp_paper_numbers.py
"""
import os, sys, warnings; warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
HERE = os.path.join(ROOT, "benchmarks"); sys.path[:0] = [ROOT, HERE]; os.chdir(ROOT)
import numpy as np
from scipy.spatial import cKDTree
import iim_lid_disc as L, iim_vortex_disc as V, iim_tg_cases as T
xv = '' if L.XI_VELOCITY == 'grid' else '_' + L.XI_VELOCITY
OD = lambda e: " ".join(f"{np.log2(e[i] / e[i + 1]):.2f}" for i in range(len(e) - 1))
print('=== transport:', L.XI_VELOCITY)
# ---- lid
ld = lambda N, f, t: np.load(os.path.join(L.OUT, f'sharp_N{N}_f{f}_t{t}_gform{xv}.npy'))
rd = lambda f: np.loadtxt(os.path.join('data', f), delimiter=',', skiprows=1)
cq = rd('Casquero2018_fig2f_dcib1024.csv'); Tr = cKDTree(cq); E = rd('Casquero2018_fig2d_energy256.csv')
R = {N: ld(N, 4, 50) for N in (128, 192)}
for N, a in R.items():
    m = a[:, 0] <= 24.0
    ar = a[:, 5] / a[0, 5] - 1
    Ei = np.interp(a[:, 0], E[:, 0], E[:, 1]); mm = (a[:, 0] >= E[0, 0]) & (a[:, 0] <= min(50, E[-1, 0]))
    print(f'lid N={N}: to Casquero t<=24 {Tr.query(a[m, 1:3])[0].mean():.2e}, t<=50 {Tr.query(a[:, 1:3])[0].mean():.2e} | '
          f'area max |change| {100 * np.abs(ar).max():.2f}%, at t=24 {100 * ar[m][-1]:+.2f}%, at t=50 {100 * ar[-1]:+.2f}% | '
          f'J [{a[:, 3].min():.3f}, {a[:, 4].max():.3f}] | energy peak {a[:, 8].max():.5f} (ref {E[:, 1].max():.5f}), rms diff {100 * np.sqrt(np.mean((a[mm, 8] - Ei[mm]) ** 2)) / E[:, 1].max():.2f}% of peak')
a, b = R[128], R[192]; m = a[:, 0] <= 24
d = np.hypot(a[m, 1] - np.interp(a[m, 0], b[:, 0], b[:, 1]), a[m, 2] - np.interp(a[m, 0], b[:, 0], b[:, 2]))
print(f'lid 128 vs 192 (t<=24, equal times): mean {d.mean():.2e} max {d.max():.2e}')
f1 = ld(128, 1, 24); d = np.hypot(a[m, 1] - np.interp(a[m, 0], f1[:, 0], f1[:, 1]), a[m, 2] - np.interp(a[m, 0], f1[:, 0], f1[:, 2]))
print(f'lid 128 f4 vs f1: mean {d.mean():.2e} max {d.max():.2e}; f1 to Casquero {Tr.query(f1[:, 1:3])[0].mean():.2e}; f1 area at 24 {100 * (f1[-1, 5] / f1[0, 5] - 1):+.2f}%  J [{f1[:, 3].min():.3f}, {f1[:, 4].max():.3f}]')
fs = [8, 4, 2, 1, 0.5]; Q = {f: ld(96, f'{f:g}', 1.5) for f in fs}; dd = []
for p, q in zip(fs[:-1], fs[1:]):
    A, B = Q[p], Q[q]; dd.append(np.hypot(A[:, 1] - np.interp(A[:, 0], B[:, 0], B[:, 1]), A[:, 2] - np.interp(A[:, 0], B[:, 0], B[:, 2])).max())
dd = np.array(dd); print('lid temporal N=96: successive max differences', dd, 'orders', np.log2(dd[:-1] / dd[1:]))
# ---- vortex convergence
NS = [32, 64, 128, 256, 512]; F = {N: V.cached('sharp', N, model='gform') for N in NS}
D = [V.differences(F[n], F[2 * n], n) for n in NS[:-1]]; d = {q: np.array([x[q] for x in D]) for q in D[0]}
for q in ('vel_L2', 'vel_bulk', 'p_off', 'p_bulk', 'KE', 'W', 'centroid'):
    print(f'vortex {q:9s} ' + ' '.join(f'{x:.2e}' for x in d[q]) + '  orders ' + OD(d[q]))
for k, nm in ((1, 'KE'), (2, 'W')):
    e = [np.sqrt(np.mean((F[n]['hist'][:, k] - np.interp(F[n]['hist'][:, 0], F[2 * n]['hist'][:, 0], F[2 * n]['hist'][:, k])) ** 2)) for n in NS[:-1]]
    print(f'vortex energy {nm} time-L2 ' + ' '.join(f'{x:.2e}' for x in e) + '  orders ' + OD(np.array(e)))
F2 = {N: V.cached('sharp', N, model='gform', tau=0.25) for N in (32, 64, 128)}
D = [V.differences(F2[n], F2[2 * n], n) for n in (32, 64)]
print('vortex tau=0.25: ' + '; '.join(f'{q} ' + ' '.join(f'{x[q]:.2e}' for x in D) + ' order ' + f'{np.log2(D[0][q] / D[1][q]):.2f}' for q in ('vel_L2', 'p_off', 'KE', 'W', 'centroid')))
print('vortex hist columns:', F[128]['hist'].shape, [k for k in F[128].keys()])
# ---- TG cases
CASES = (('jain_rm', 64, np.inf, 'conf'), ('jain_rm', 128, np.inf, 'conf'), ('jain_rm', 256, np.inf, 'conf'), ('neo', 128, np.inf, 'conf'),
         ('sls', 128, 1.0, 'gform'), ('sls', 128, 0.25, 'gform'))
for case, N, tau, br in CASES:
    h, _ = T.cached(case, N, tau, br)
    if h.shape[1] < 6: print(f'TG {case} N={N} tau={tau:g}: history without the dissipation column (old cache)'); continue
    t, KE, W, A, Dt, dis = h.T[:6]
    if h.shape[1] > 6: dis = h[:, 6]          # compact dissipation (smoothed one under-counts at the interface)
    else: print(f'  (TG {case} N={N}: old cache, dissipation from smoothed gradients -- budget not reliable)')
    ar = A / A[0] - 1
    # energy budget: KE + W + integral of dissipation against the initial total
    dt = np.diff(t, prepend=0.0); Dint = np.cumsum(dis * dt); tot = KE + W + Dint
    Dsum = np.sum(dis * np.diff(t, prepend=0.0)) / (KE[0] + W[0])
    print(f'TG {case:8s} N={N:3d} tau={tau:<5g}: dissipated {100 * Dsum:.1f}% of E0 | area min {100 * ar.min():+.2f}% max {100 * ar.max():+.2f}% final {100 * ar[-1]:+.2f}% | W max {W.max():.4e} at t={t[W.argmax()]:.3f} | KE min {KE.min():.4e} | KE(end) {KE[-1]:.4e} W(end) {W[-1]:.4e} | D max {Dt.max():.4f} | budget drift max {100 * np.abs(tot / tot[0] - 1).max():.2f}%')
# ---- the metrics of Casquero et al. (2018), for their comparison tables
# lid: e_VC(t) = (A(t) - A0)/A0 over 0 <= t <= 10 (their Table 1); area from the smoothed indicator (column 5)
for N in (128, 192):
    a = np.load(L.cache_file('sharp', N, 4, 50.0)); t, A = a[:, 0], a[:, 5]; m = t <= 10.0 + 1e-9
    e = A[m] / A[0] - 1
    print(f'Casquero e_VC lid N={N}: max|e_VC| on [0,10] {np.abs(e).max():.3e} (at t={t[m][np.abs(e).argmax()]:.2f}), e_VC(10) {e[-1]:+.3e}')
# oscillating disc (their Sec. 5.2 = the jain_rm case): e_E = |E(t) - E(0)|/E(0), E = KE + W + int dissipation, 0 <= t <= 1
for N in (64, 128, 256):
    h, _ = T.cached('jain_rm', N); t, KE, W, A, Dt, _, dis = h.T[:7]
    tot = KE + W + np.cumsum(dis * np.diff(t, prepend=0.0)); e = np.abs(tot / tot[0] - 1)
    print(f'Casquero e_E oscillating disc N={N}: max on [0,1] {e.max():.3e} (at t={t[e.argmax()]:.2f}), at t=1 {e[-1]:.3e}')
# ---- vortex convergence with dt ~ dx^2 (removes the first-order time error from the finest pairs)
NS2 = [32, 64, 128, 256]; F2 = {N: V.cached('sharp', N, model='gform', dt_power=2) for N in NS2}
D2 = [V.differences(F2[n], F2[2 * n], n) for n in NS2[:-1]]; d2 = {q: np.array([x[q] for x in D2]) for q in D2[0]}
for q in ('vel_L2', 'vel_bulk', 'p_off', 'p_bulk'):
    print(f'vortex dt~dx^2 {q:9s} ' + ' '.join(f'{x:.2e}' for x in d2[q]) + '  orders ' + OD(d2[q]))
for k, nm in ((1, 'KE'), (2, 'W')):
    e = [np.sqrt(np.mean((F2[n]['hist'][:, k] - np.interp(F2[n]['hist'][:, 0], F2[2 * n]['hist'][:, 0], F2[2 * n]['hist'][:, k])) ** 2)) for n in NS2[:-1]]
    print(f'vortex dt~dx^2 energy {nm} time-L2 ' + ' '.join(f'{x:.2e}' for x in e) + '  orders ' + OD(np.array(e)))
