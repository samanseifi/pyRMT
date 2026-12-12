"""Homogeneous check of the reference-configuration form of the upper-convected Maxwell branch.

b_e = F G F^T, dG/dt = -(G - C^{-1})/tau, C^{-1} = F^{-1} F^{-T}. Two exact-exponential updates:
  order 1: C^{-1} frozen at the end of the step,  G <- C1 + (G - C1) e
  order 2: C^{-1} linear over the step,           G <- e G + w0 C0 + w1 C1,
           e = exp(-dt/tau), w1 = 1 - (1 - e)/x, w0 = (1 - e)/x - e, x = dt/tau
Both are convex combinations of SPD tensors (weights >= 0, summing to one), so G stays SPD for any
dt/tau. Checked against the analytic UCM solutions: startup of simple shear (sigma_xy and N1),
step-strain relaxation, and the transient of planar extension.
Usage: python benchmarks/diag/gform_constitutive.py
"""
import numpy as np


def Cinv(F):
    Fi = np.linalg.inv(F)
    return Fi @ Fi.T


def run(Ffun, T, dt, tau, order):
    G = np.eye(2); out = []
    if np.isinf(tau):                                   # elastic limit: G = I, b_e = F F^T
        return [((n + 1) * dt, Ffun((n + 1) * dt) @ Ffun((n + 1) * dt).T) for n in range(int(round(T / dt)))]
    e = np.exp(-dt / tau); x = dt / tau
    w1 = 1 - (1 - e) / x; w0 = (1 - e) / x - e
    for n in range(int(round(T / dt))):
        t = (n + 1) * dt; F = Ffun(t); C1 = Cinv(F); C0 = Cinv(Ffun(t - dt))
        G = C1 + (G - C1) * e if order == 1 else e * G + w0 * C0 + w1 * C1
        out.append((t, F @ G @ F.T))
    return out


def errors(dt, tau, order):
    gd = 1.0                                                   # startup of shear, Wi = gd tau
    r = run(lambda t: np.array([[1.0, gd * t], [0.0, 1.0]]), 3.0, dt, tau, order)
    sxy = max(abs(b[0, 1] - tau * gd * (1 - np.exp(-t / tau))) for t, b in r)
    N1 = max(abs(b[0, 0] - b[1, 1] - 2 * gd ** 2 * tau ** 2 * (1 - np.exp(-t / tau) * (1 + t / tau))) for t, b in r)
    g0 = 0.5                                                   # step strain, then held
    r = run(lambda t: np.array([[1.0, g0], [0.0, 1.0]]), 3.0, dt, tau, order)
    step = max(abs(b[0, 1] - g0 * np.exp(-t / tau)) for t, b in r)
    ed = 0.25; Wi = ed * tau                                   # planar extension
    r = run(lambda t: np.diag([np.exp(ed * t), np.exp(-ed * t)]), 12.0, dt, tau, order)
    bxx = lambda t: 1 / (1 - 2 * Wi) + (1 - 1 / (1 - 2 * Wi)) * np.exp(-(1 - 2 * Wi) * t / tau)
    ext = max(abs(b[0, 0] - bxx(t)) for t, b in r)
    return sxy, N1, step, ext


if __name__ == "__main__":
    tau = 1.0
    for order in (1, 2):
        print(f"order {order}")
        for dt in (0.1, 0.05, 0.025):
            print("  dt=%.3f: startup sxy %.2e  N1 %.2e | step strain %.2e | extension b_xx %.2e" % ((dt,) + errors(dt, tau, order)))
    print("large steps, order 2 (dt/tau = 1, 4): bounded")
    for dt in (1.0, 4.0):
        print("  dt=%.1f: " % dt + " ".join("%.2e" % e for e in errors(dt, tau, 2)))


def table(dt=0.01, tau=1.0):
    """Rows of the constitutive-verification table (G = tau = 1), order-2 update at the given dt."""
    rows = {}
    gd = 0.5                                                      # steady shear, Wi = 0.5
    r = run(lambda t: np.array([[1.0, gd * t], [0.0, 1.0]]), 30.0, dt, tau, 2); b = r[-1][1]
    rows["steady shear"] = max(abs(b[0, 1] - tau * gd), abs(b[0, 0] - b[1, 1] - 2 * tau ** 2 * gd ** 2))
    r = run(lambda t: np.array([[1.0, gd * t], [0.0, 1.0]]), 30.0, dt, np.inf, 2)   # elastic limit
    rows["elastic limit"] = max(np.abs(b - np.array([[1 + (gd * t) ** 2, gd * t], [gd * t, 1.0]])).max() for t, b in r)
    gd = 1.0
    r = run(lambda t: np.array([[1.0, gd * t], [0.0, 1.0]]), 5.0, dt, tau, 2)
    rows["startup"] = max(max(abs(b[0, 1] - tau * gd * (1 - np.exp(-t / tau))),
                              abs(b[0, 0] - b[1, 1] - 2 * gd ** 2 * tau ** 2 * (1 - np.exp(-t / tau) * (1 + t / tau)))) for t, b in r)
    r = run(lambda t: np.array([[1.0, 0.5], [0.0, 1.0]]), 5.0, dt, tau, 2)
    rows["step strain"] = max(abs(b[0, 1] - 0.5 * np.exp(-t / tau)) for t, b in r)
    err = 0.0                                                     # SAOS, three decades of frequency
    for w in (0.1, 1.0, 10.0):
        g0 = 1e-3; T = 2 * np.pi / w; dtw = min(dt, T / 400); nper = 8
        r = run(lambda t: np.array([[1.0, g0 * np.sin(w * t)], [0.0, 1.0]]), nper * T, dtw, tau, 2)
        t = np.array([q[0] for q in r]); s = np.array([q[1][0, 1] for q in r]); m = t > (nper - 2) * T
        A = np.c_[np.sin(w * t[m]), np.cos(w * t[m])]; c = np.linalg.lstsq(A, s[m] / g0, rcond=None)[0]
        Gp, Gpp = (w * tau) ** 2 / (1 + (w * tau) ** 2), w * tau / (1 + (w * tau) ** 2)
        err = max(err, abs(c[0] - Gp) / max(Gp, Gpp), abs(c[1] - Gpp) / max(Gp, Gpp))
    rows["SAOS"] = err
    for Wi in (0.125, 0.25, 0.4):                                 # steady planar extension plateau
        r = run(lambda t: np.diag([np.exp(Wi * t), np.exp(-Wi * t)]), 60.0, dt, tau, 2)
        rows[f"extension Wi={Wi}"] = abs(r[-1][1][0, 0] - 1 / (1 - 2 * Wi)) * (1 - 2 * Wi)
    return rows


if __name__ == "__main__":
    print("table (dt = 0.01):")
    for k, v in table().items():
        print(f"  {k:20s} {v:.1e}")
