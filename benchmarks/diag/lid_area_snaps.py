"""Save lid snapshots (phi, X1, X2) through the first lid passage, for the area measurement of
lid_area_outline.py. Run from the repository root:
    python benchmarks/diag/lid_area_snaps.py <N> <output dir> grid kink
    python benchmarks/diag/lid_area_outline.py <output dir>/lid<N>_grid.npz <output dir>/lid<N>_kink.npz
"""
import sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'benchmarks')
import numpy as np, iim_lid_disc as L
N = int(sys.argv[1]); OUT = sys.argv[2]
TS = [0.02, 2.0, 3.0, 3.5, 4.0, 4.5, 4.7, 4.8, 4.9, 5.0, 5.1, 5.2, 5.3, 5.5, 6.0, 7.0, 8.0]
for xv in sys.argv[3:]:
    L.XI_VELOCITY = xv; tr, snaps = L.run_sharp(N, 4.0, TS[-1], snap_times=TS)
    np.savez(f'{OUT}/lid{N}_{xv}.npz', t=np.array([s['t'] for s in snaps]), phi=np.array([s['phi'] for s in snaps]),
             X1=np.array([s['X1'] for s in snaps]), X2=np.array([s['X2'] for s in snaps]), tr=tr)
    print('saved', N, xv, flush=True)
