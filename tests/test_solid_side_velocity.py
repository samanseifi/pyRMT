"""pyRMT.iim.solid_side_velocity: removal of the velocity kink for the transport of the solid fields."""
import numpy as np
from pyRMT.iim import solid_side_velocity


def _planar(N=32, a=0.7, b=0.0, x0=0.47):
    """Solid x < x0, fluid x > x0; u = 1 + a d + b d^2 / 2 in the fluid (d = x - x0), 1 in the solid."""
    h = 1.0 / N; xc = (np.arange(N) + 0.5) * h; Xc = np.tile(xc, (N, 1)); phi = Xc - x0
    xf = np.arange(N + 1) * h; d = np.maximum(xf - x0, 0.0)
    u = np.tile(1.0 + a * d + 0.5 * b * d ** 2, (N, 1)); v = np.zeros((N + 1, N))
    one = np.ones((N, N)); zero = np.zeros((N, N))
    J = dict(ux=a * one, uy=zero, vx=zero, vy=zero); J2 = dict(unn=b * one, vnn=zero)
    return u, v, phi, J, J2, h


def test_linear_kink_removed():
    u, v, phi, J, _, h = _planar()
    uc, vc = solid_side_velocity(u, v, phi, J, h, band=3.0)
    d = phi / h
    near = d < 2.0                       # cells whose two faces are both corrected (or in the solid)
    assert np.allclose(uc[near], 1.0, atol=1e-13) and np.allclose(vc, 0.0)
    far = d > 4.0                        # beyond the band the grid velocity is used unchanged
    assert np.allclose(uc[far], 0.5 * (u[:, :-1] + u[:, 1:])[far])


def test_quadratic_term_removed():
    u, v, phi, J, J2, h = _planar(b=5.0)
    uc, _ = solid_side_velocity(u, v, phi, J, h, band=3.0, J2=J2)
    assert np.allclose(uc[phi / h < 2.0], 1.0, atol=1e-13)
    uc1, _ = solid_side_velocity(u, v, phi, J, h, band=3.0)          # first-order term only: O(d^2) left
    assert np.abs(uc1[phi / h < 2.0] - 1.0).max() > 1e-4


def test_periodic_layout_matches_walled():
    u, v, phi, J, J2, h = _planar()
    uc, vc = solid_side_velocity(u, v, phi, J, h, J2=J2)
    up, vp = solid_side_velocity(u[:, :-1], v[:-1, :], phi, J, h, J2=J2, periodic=True)
    inner = (slice(None), slice(2, -2))  # away from the wrap of the periodic layout
    assert np.allclose(uc[inner], up[inner]) and np.allclose(vc[inner], vp[inner])
