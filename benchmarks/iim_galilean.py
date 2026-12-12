"""Galilean invariance of the sharp scheme: a pre-stretched disc released in a periodic box, at rest
and carried by a uniform flow U.

The problem of iim_moving_disc.py (neo-Hookean disc, R = 0.15, stretch 1.15, mu_s = 0.5, nu = 0.05),
started at (0.3, 0.3) and run to t = 0.9, by when the oscillation has decayed (K below 1e-2 of its
peak). In exact arithmetic the solution in the frame moving with U is the one at U = 0, so the
differences below measure how far the discretisation breaks Galilean invariance: the interface
crosses grid cells and the reference map is advected through the grid only when U != 0. The step is
the same for every U (0.25 h / |U_fast|). Compared: the stored elastic energy W(t), the perturbation
kinetic energy K(t) = <|u - U|^2>/2 and the centroid, corrected by U t.
The transport and extension of the reference map in this driver are not periodic, so the disc and
its extension band are kept away from the box edge (the fast frame ends at (0.71, 0.71)).
Runs are cached in outputs/iim_galilean/. Usage: python benchmarks/iim_galilean.py [N ...]
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import iim_moving_disc as M

OUT = os.path.join(ROOT, "outputs", "iim_galilean")
FRAMES = {"rest": (0.0, 0.0), "slow": (0.2, 0.08), "fast": (0.457, 0.457)}
DT_REF = float(np.hypot(*FRAMES["fast"]))  # the step is 0.25 h / DT_REF for every frame (advective CFL 0.25 in the fast frame)
M.C0, M.T_END = (0.3, 0.3), 0.9


def cached(N, frame):
    os.makedirs(OUT, exist_ok=True)
    xv = "" if M.XI_VELOCITY == "grid" else f"_{M.XI_VELOCITY}"
    fn = os.path.join(OUT, f"{frame}{xv}_N{N}.npz")
    if os.path.isfile(fn):
        d = np.load(fn, allow_pickle=True); return d["hist"], d["end"].item()
    U = FRAMES[frame]; M.U = U
    M.DT_FACTOR = max(np.hypot(*U), 0.215) / DT_REF
    hist, end = M.run(N, "sharp", fields=True)
    np.savez(fn, hist=hist, end=np.array(end, dtype=object)); return hist, end


def compare(N):
    h0, e0 = cached(N, "rest"); T = h0[-1, 0]
    W0, K0 = h0[:, 5], h0[:, 2]
    rows = []
    for fr in ("slow", "fast"):
        h1, e1 = cached(N, fr); U = FRAMES[fr]
        n = min(len(h0), len(h1)); W1, K1 = h1[:n, 5], h1[:n, 2]
        dW = np.abs(W1 - W0[:n]).max() / W0.max()
        dK = np.abs(K1 - K0[:n]).max() / K0.max()
        cx = (e1["cx"] - U[0] * T) % 1.0; cy = (e1["cy"] - U[1] * T) % 1.0
        dc = np.hypot(cx - e0["cx"], cy - e0["cy"])
        rows.append((fr, np.hypot(*U), dW, dK, dc, h1[n - 1, 0]))
    return rows, (W0.max(), K0.max(), e0["cx"], e0["cy"])


if __name__ == "__main__":
    Ns = [int(a) for a in sys.argv[1:]] or [64, 128]
    for N in Ns:
        rows, (Wm, Km, cx, cy) = compare(N)
        print(f"N={N}: rest frame W max {Wm:.4e}, K max {Km:.4e}, centroid ({cx:.5f}, {cy:.5f})")
        for fr, Um, dW, dK, dc, te in rows:
            print(f"   {fr:4s} |U|={Um:.3f} (t_end {te:.2f}): max|dW|/max W {dW:.2e}   max|dK|/max K {dK:.2e}"
                  f"   centroid offset {dc:.2e} = {dc * N:.3f} cells", flush=True)
