"""Snapshots of the soft disc in the lid-driven cavity with the sharp interface (Jain et al. 2019,
Fig. 16 times): interface, deformed reference-map grid and streamlines, rendered by
soft_disc_lid_snapshots._render. Snapshots cached in outputs/iim_lid/snaps_sharp_N<N>.npz.
Usage: python scripts/paper/iim_lid_snapshots.py <N> <output png>
"""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
HERE = os.path.join(ROOT, "benchmarks"); sys.path[:0] = [ROOT, HERE]
from iim_lid_disc import run_sharp, OUT, XI_VELOCITY

TIMES = [1.17, 2.34, 3.52, 4.69, 5.86, 7.03, 8.20]

if __name__ == "__main__":
    N, png = int(sys.argv[1]), sys.argv[2]
    fn = os.path.join(OUT, f"snaps_gform{'' if XI_VELOCITY == 'grid' else '_' + XI_VELOCITY}_N{N}.npz")
    if os.path.isfile(fn):
        d = np.load(fn, allow_pickle=True); snaps = list(d["snaps"])
    else:
        _, snaps = run_sharp(N, 4.0, TIMES[-1] + 0.05, snap_times=TIMES)
        os.makedirs(OUT, exist_ok=True); np.savez(fn, snaps=np.array(snaps, dtype=object))
    import matplotlib; matplotlib.use("Agg")
    import benchmarks.soft_disc_lid_snapshots as S
    import matplotlib.pyplot as plt
    _save = plt.Figure.savefig
    def _redirect(self, path, *a, **k):        # _render writes to the paper path; send it to png
        return _save(self, png, *a, **k)
    plt.Figure.savefig = _redirect
    S._render(snaps); print("saved", png)
