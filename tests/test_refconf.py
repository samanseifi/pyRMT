"""Relaxing branch in the reference configuration (pyRMT.refconf) and this week's solver pieces."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pyRMT import refconf as RC
from pyRMT.viscoelastic import sym_exp, sym_log
from pyRMT.functions import advect_semilagrangian_cubic_rk4
from pyRMT.iim import channel_helm_u, channel_helm_v, channel_poisson, laplacian_freeslip, _helm_freeslip


def _homog(Ffun, T, dt, tau):
    """b_e(T) for a homogeneous deformation with RC.relax (fields of shape (1, 1))."""
    one = np.ones((1, 1)); p = [0 * one, 0 * one, 0 * one]
    cinv = lambda F: (lambda Fi: [x * one for x in ((Fi @ Fi.T)[0, 0], (Fi @ Fi.T)[0, 1], (Fi @ Fi.T)[1, 1])])(np.linalg.inv(F))
    for n in range(int(round(T / dt))):
        p = RC.relax(*p, cinv(Ffun(n * dt)), cinv(Ffun((n + 1) * dt)), tau, dt)
    G = sym_exp(*p); F = Ffun(T); Gm = np.array([[G[0][0, 0], G[1][0, 0]], [G[1][0, 0], G[2][0, 0]]])
    return F @ Gm @ F.T


def test_step_strain_exact_any_dt():
    F = lambda t: np.array([[1.0, 0.5], [0.0, 1.0]])
    for dt in (0.01, 1.0, 5.0):
        b = _homog(F, 5.0, dt, 1.0)
        assert abs(b[0, 1] - 0.5 * np.exp(-5.0)) < 1e-12


def test_startup_shear_second_order():
    F = lambda t: np.array([[1.0, t], [0.0, 1.0]])
    N1 = lambda t: 2 * (1 - np.exp(-t) * (1 + t))
    e = [abs((lambda b: b[0, 0] - b[1, 1])(_homog(F, 2.0, dt, 1.0)) - N1(2.0)) for dt in (0.1, 0.05)]
    assert abs(_homog(F, 2.0, 0.1, 1.0)[0, 1] - (1 - np.exp(-2.0))) < 1e-12      # shear stress exact
    assert 3.5 < e[0] / e[1] < 4.5                                                # N1 second order


def test_spd_for_large_steps_and_elastic_limit():
    F = lambda t: np.diag([np.exp(0.25 * t), np.exp(-0.25 * t)])
    b = _homog(F, 8.0, 4.0, 1.0)
    assert np.all(np.linalg.eigvalsh(b) > 0)
    one = np.ones((1, 1)); p = RC.relax(0 * one, 0 * one, 0 * one, None, None, np.inf, 0.1)
    assert all(np.all(q == 0) for q in p)                                         # tau = inf: G = I


def test_finger_reduces_to_FFt():
    N = 16; h = 1.0 / N; x = (np.arange(N) + 0.5) * h; X, Y = np.meshgrid(x, x)
    lam = 1.3; X1, X2 = X / lam, Y * lam                         # xi for F = diag(lam, 1/lam)
    z = np.zeros((N, N)); b11, b12, b22 = RC.finger(z, z, z, X1, X2, h)
    assert np.allclose(b11, lam ** 2) and np.allclose(b22, lam ** -2) and np.allclose(b12, 0, atol=1e-12)
    assert np.allclose(RC.energy_density(b11, b12, b22, np.ones((N, N), bool)), lam ** 2 + lam ** -2 - 2)


def test_cubic_transport_exact_for_linear_field_at_edges():
    N = 24; h = 1.0 / N; X, Y = np.meshgrid(np.arange(N) * h, np.arange(N) * h)
    q = 0.3 + 0.7 * Y + 0.2 * X; a = 0.3 * np.ones_like(q); b = 0.5 * np.ones_like(q); dt = 0.01
    r = advect_semilagrangian_cubic_rk4(q, a, b, X, Y, dt, h, h)
    assert np.abs(r - (0.3 + 0.7 * (Y - 0.5 * dt) + 0.2 * (X - 0.3 * dt))).max() < 1e-13


def test_channel_solvers_invert_their_operators():
    rng = np.random.default_rng(0); Nx, Ny = 32, 16; h = 1.0 / Nx; c, U = 0.3, 0.7
    r = rng.random((Ny, Nx)); u = channel_helm_u(r, c, h, h, U_top=U, U_bot=-U)
    g = np.vstack([2 * (-U) - u[:1], u, 2 * U - u[-1:]])
    lap = (np.roll(u, 1, 1) - 2 * u + np.roll(u, -1, 1)) / h ** 2 + (g[:-2] - 2 * u + g[2:]) / h ** 2
    assert np.abs(u - c * lap - r).max() < 1e-10
    r = rng.random((Ny, Nx)); v = channel_helm_v(r, c, h, h); vi = v[1:]
    ve = np.vstack([np.zeros((1, Nx)), vi, np.zeros((1, Nx))])
    lap = (np.roll(vi, 1, 1) - 2 * vi + np.roll(vi, -1, 1)) / h ** 2 + (ve[:-2] - 2 * vi + ve[2:]) / h ** 2
    assert np.abs(vi - c * lap - r[1:]).max() < 1e-10 and np.all(v[0] == 0)
    r = rng.random((Ny, Nx)); r -= r.mean(); p = channel_poisson(r, h, h); pe = np.vstack([p[:1], p, p[-1:]])
    lap = (np.roll(p, 1, 1) - 2 * p + np.roll(p, -1, 1)) / h ** 2 + (pe[:-2] - 2 * p + pe[2:]) / h ** 2
    assert np.abs(lap - r).max() < 1e-10


def test_freeslip_laplacian_matches_the_solve():
    rng = np.random.default_rng(1); N = 24; h = 1.0 / N; x = rng.random((N, N)); x[:, 0] = 0
    y = _helm_freeslip(x, 0.02, h, h, 1)
    assert np.abs(y - 0.02 * laplacian_freeslip(y, h, h, 1) - x)[:, 1:].max() < 1e-11
