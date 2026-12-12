"""Relaxing (Maxwell) branch in the reference configuration.

The elastic Finger tensor of the upper-convected Maxwell branch is written as

    b_e = F G F^T,        F = (grad xi)^{-1},

with G a symmetric positive-definite internal variable attached to the material. Substituting into
D b_e/Dt - L b_e - b_e L^T = -(b_e - I)/tau gives exactly

    DG/Dt = -(G - C^{-1})/tau,     C^{-1} = F^{-1} F^{-T} = grad(xi) grad(xi)^T,

so G is advected passively, like the reference map, and relaxes locally toward C^{-1}, which is
built from the smooth reference map. No velocity gradient is needed, which is what makes the branch
compatible with a sharp interface (the velocity gradient jumps there). In the elastic limit
tau -> inf, G = I and b_e = F F^T exactly.

G is carried as psi = log G (positive-definite by construction under interpolation). The local
update integrates the relaxation exactly with C^{-1} linear over the step:

    G^{n+1} = e G^n + w0 C0^{-1} + w1 C1^{-1},   e = exp(-dt/tau), x = dt/tau,
    w1 = 1 - (1 - e)/x,   w0 = (1 - e)/x - e,

second order in dt; e, w0, w1 >= 0 and sum to one, so G stays SPD for any dt/tau. C0^{-1} (start of
the step, carried with the material as its logarithm) and C1^{-1} (end of the step) are evaluated
from the reference map.
"""
import numpy as np
from pyRMT.viscoelastic import sym_exp, sym_log


def cinv(X1, X2, h):
    """C^{-1} = grad(xi) grad(xi)^T at the cell centres (central differences)."""
    g11 = np.gradient(X1, h, axis=1); g12 = np.gradient(X1, h, axis=0)
    g21 = np.gradient(X2, h, axis=1); g22 = np.gradient(X2, h, axis=0)
    return (g11 * g11 + g12 * g12 + 1e-12, g11 * g21 + g12 * g22, g21 * g21 + g22 * g22 + 1e-12)


def relax(p11, p12, p22, c0, c1, tau, dt):
    """Exact-exponential relaxation of G = exp(psi) toward C^{-1}, linear over the step.
    c0, c1: C^{-1} at the start (carried with the material) and at the end of the step."""
    if not np.isfinite(tau):
        return p11, p12, p22
    e = np.exp(-dt / tau); x = dt / tau; w1 = 1.0 - (1.0 - e) / x; w0 = (1.0 - e) / x - e
    G11, G12, G22 = sym_exp(p11, p12, p22)
    G11 = e * G11 + w0 * c0[0] + w1 * c1[0]
    G12 = e * G12 + w0 * c0[1] + w1 * c1[1]
    G22 = e * G22 + w0 * c0[2] + w1 * c1[2]
    return sym_log(G11, G12, G22)


def finger(p11, p12, p22, X1, X2, h):
    """b_e = F G F^T with F = (grad xi)^{-1} and G = exp(psi)."""
    g11 = np.gradient(X1, h, axis=1); g12 = np.gradient(X1, h, axis=0)
    g21 = np.gradient(X2, h, axis=1); g22 = np.gradient(X2, h, axis=0)
    det = g11 * g22 - g12 * g21; det = np.where(np.abs(det) > 1e-12, det, 1e-12)
    f11, f12, f21, f22 = g22 / det, -g12 / det, -g21 / det, g11 / det
    G11, G12, G22 = sym_exp(p11, p12, p22)
    a11 = f11 * G11 + f12 * G12; a12 = f11 * G12 + f12 * G22
    a21 = f21 * G11 + f22 * G12; a22 = f21 * G12 + f22 * G22
    return a11 * f11 + a12 * f12, a11 * f21 + a12 * f22, a21 * f21 + a22 * f22


def energy_density(b11, b12, b22, mask):
    """tr b - 2 - ln det b (>= 0) where mask holds and b is SPD; 0 elsewhere."""
    ok = mask & (b11 > 0) & (b22 > 0) & (b11 * b22 - b12 * b12 > 0)
    d = np.where(ok, b11 * b22 - b12 * b12, 1.0)
    return np.where(ok, b11 + b22 - 2.0 - np.log(d), 0.0)
