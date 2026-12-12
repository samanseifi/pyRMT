"""Snapshots of the Jain et al. (2019) disc in the four-cell Taylor-Green vortex (case jain_rm, N = 128,
the run of the paper's energy figure) at t = 0.2, 0.4, ..., 1.0. Checks that the history matches the
cached run of the energy figure, then writes outputs/iim_tg/jain_rm_kink_snaps_N128.npz.
Usage: python scripts/runs/tg_snapshots.py"""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
import iim_tg_cases as T

T.CASES["jain_rm"]["snaps"] = (0.2, 0.4, 0.6, 0.8, 1.0)
hist, snaps = T.run("jain_rm", 128, xi_velocity=T.XI_VELOCITY)
ref = os.path.join(T.OUT, "jain_rm_kink_N128.npz")
if os.path.isfile(ref):
    h0 = np.load(ref, allow_pickle=True)["hist"]; n = min(len(h0), len(hist))
    print("max |history - cached| / max:", float(np.abs(hist[:n, :5] - h0[:n, :5]).max() / np.abs(h0[:, 1:3]).max()))
np.savez(os.path.join(T.OUT, "jain_rm_kink_snaps_N128.npz"), hist=hist, snaps=np.array(snaps, dtype=object))
print("saved", sorted(snaps))
