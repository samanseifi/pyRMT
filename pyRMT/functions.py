# pyRMT.py
#
# Copyright (c) 2025 Saman Seifi, PhD
#
# This code contains all the functionalities needed to deveklop simulations 
# using Reference Map Technique (RMT).
#

import numpy as np
from numba import njit, prange
import pyamg
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import LinearOperator, cg
from scipy.fft import dctn, idctn

from pyRMT.interpolators import bilinear_interpolate, bicubic_interpolate
from pyRMT.utils import (
    diff_upwind_3rd,
    grad_central_x_2nd,
    grad_central_y_2nd,
    lap_2nd,
    fast_solve_3x3,
)

def create_grid(Nx, Ny, Lx, Ly):
    x = np.linspace(0, Lx, Nx)
    y = np.linspace(0, Ly, Ny)
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    X, Y = np.meshgrid(x, y)
    return X, Y, dx, dy

def apply_phi_BCs(phi):
    """
    Apply periodic boundary conditions to phi (3-cell periodic BCs).
    """
    phi[0:3, :] = phi[-6:-3, :]
    phi[-3:, :] = phi[3:6, :]
    phi[:, 0:3] = phi[:, -6:-3]
    phi[:, -3:] = phi[:, 3:6]
    
    # phi[0, :] = phi[1, :]
    # phi[-1, :] = phi[-2, :]
    # phi[:, 0] = phi[:, 1]
    # phi[:, -1] = phi[:, -2]
    return phi

@njit(cache=True)
def extrapolate_fields(F, phi, max_layers, order, rad, wr):
    """Layer-by-layer weighted least-squares extension of the fields F (nf, Ny, Nx) from the cells
    phi < 0. order 1: plane; order 2: quadratic (6 terms) when enough data, else plane.
    rad: half-width of the data window in cells; wr: Gaussian weight radius in cells."""
    nf, Ny, Nx = F.shape
    E = F.copy(); known = phi < 0
    for layer in range(max_layers):
        tgt = np.zeros((Ny, Nx), dtype=np.bool_)
        for j in range(1, Ny - 1):
            for i in range(1, Nx - 1):
                if not known[j, i]:
                    for dj in range(-1, 2):
                        for di in range(-1, 2):
                            if known[j + dj, i + di]:
                                tgt[j, i] = True
        new = np.zeros((nf, Ny, Nx)); any_t = False
        for j in range(1, Ny - 1):
            for i in range(1, Nx - 1):
                if not tgt[j, i]:
                    continue
                any_t = True
                cnt = 0
                for jj in range(max(0, j - rad), min(Ny, j + rad + 1)):
                    for ii in range(max(0, i - rad), min(Nx, i + rad + 1)):
                        if known[jj, ii]:
                            cnt += 1
                nb = 6 if (order == 2 and cnt >= 15) else 3
                A = np.zeros((nb, nb)); B = np.zeros((nb, nf)); b = np.zeros(nb)
                for jj in range(max(0, j - rad), min(Ny, j + rad + 1)):
                    for ii in range(max(0, i - rad), min(Nx, i + rad + 1)):
                        if known[jj, ii]:
                            x = float(ii - i); y = float(jj - j)
                            w = np.exp(-(x * x + y * y) / (wr * wr))
                            b[0] = 1.0; b[1] = x; b[2] = y
                            if nb == 6:
                                b[3] = x * x; b[4] = x * y; b[5] = y * y
                            for p in range(nb):
                                for q in range(nb):
                                    A[p, q] += w * b[p] * b[q]
                                for f in range(nf):
                                    B[p, f] += w * b[p] * E[f, jj, ii]
                ok = True
                if cnt < 3:
                    ok = False
                if ok:
                    for p in range(nb):
                        A[p, p] += 1e-12
                    C = np.linalg.solve(A, B)
                    for f in range(nf):
                        new[f, j, i] = C[0, f]
                else:
                    tgt[j, i] = False
        if not any_t:
            break
        for j in range(1, Ny - 1):
            for i in range(1, Nx - 1):
                if tgt[j, i]:
                    for f in range(nf):
                        E[f, j, i] = new[f, j, i]
                    known[j, i] = True
    return E


@njit(cache=True)
def extrapolate_fields_ls(F, phi, max_layers, order, rad, wr, direct):
    """Generalised layer-by-layer least-squares extension (see extrapolate_fields).

    order 2 or 3 (quadratic, 6 terms / cubic, 10 terms; falls back to the next lower order when the
    window holds too few data). direct=False: each layer is fitted to the solid cells AND the layers
    already extended (as extrapolate_fields), so the extension errors of a layer enter the data of the
    next. direct=True: every layer is fitted to the original solid cells only, in a window of radius
    rad + layer around the target cell."""
    nf, Ny, Nx = F.shape
    E = F.copy(); known0 = phi < 0; known = known0.copy()
    for layer in range(max_layers):
        tgt = np.zeros((Ny, Nx), dtype=np.bool_)
        for j in range(1, Ny - 1):
            for i in range(1, Nx - 1):
                if not known[j, i]:
                    for dj in range(-1, 2):
                        for di in range(-1, 2):
                            if known[j + dj, i + di]:
                                tgt[j, i] = True
        new = np.zeros((nf, Ny, Nx)); any_t = False
        R = rad + layer if direct else rad
        for j in range(1, Ny - 1):
            for i in range(1, Nx - 1):
                if not tgt[j, i]:
                    continue
                any_t = True
                cnt = 0
                for jj in range(max(0, j - R), min(Ny, j + R + 1)):
                    for ii in range(max(0, i - R), min(Nx, i + R + 1)):
                        if (known0[jj, ii] if direct else known[jj, ii]):
                            cnt += 1
                nb = 3
                if order >= 2 and cnt >= 15:
                    nb = 6
                if order >= 3 and cnt >= 25:
                    nb = 10
                A = np.zeros((nb, nb)); B = np.zeros((nb, nf)); b = np.zeros(nb)
                for jj in range(max(0, j - R), min(Ny, j + R + 1)):
                    for ii in range(max(0, i - R), min(Nx, i + R + 1)):
                        if (known0[jj, ii] if direct else known[jj, ii]):
                            x = float(ii - i); y = float(jj - j)
                            w = np.exp(-(x * x + y * y) / (wr * wr))
                            b[0] = 1.0; b[1] = x; b[2] = y
                            if nb >= 6:
                                b[3] = x * x; b[4] = x * y; b[5] = y * y
                            if nb == 10:
                                b[6] = x * x * x; b[7] = x * x * y; b[8] = x * y * y; b[9] = y * y * y
                            for p in range(nb):
                                for q in range(nb):
                                    A[p, q] += w * b[p] * b[q]
                                for f in range(nf):
                                    B[p, f] += w * b[p] * E[f, jj, ii]
                if cnt >= 3:
                    for p in range(nb):
                        A[p, p] += 1e-12
                    C = np.linalg.solve(A, B)
                    for f in range(nf):
                        new[f, j, i] = C[0, f]
                else:
                    tgt[j, i] = False
        if not any_t:
            break
        for j in range(1, Ny - 1):
            for i in range(1, Nx - 1):
                if tgt[j, i]:
                    for f in range(nf):
                        E[f, j, i] = new[f, j, i]
                    known[j, i] = True
    return E


EXTRAP_ORDER = 2     # order of the least-squares extension: 2 = quadratic (default), 1 = plane (former), 3 = cubic
EXTRAP_DIRECT = False  # True: fit every layer to the solid cells only (extrapolate_fields_ls)
EXTRAP_RAD, EXTRAP_WR = 4, 3.0   # data-window half-width and Gaussian weight radius, in cells


def transport_keep_mask(phi, keep):
    """Cells whose advected reference map is kept after a transport step: the solid (phi <= 0) and
    `keep` layers of cells around it (3x3 dilation). keep = 0 is the solid alone, i.e. the band is
    re-extended from the solid every step (the former method).

    The band cells next to the interface are advected with the transport velocity, which on the fluid
    side is the smooth continuation of the solid velocity (pyRMT.iim.solid_side_velocity, band 3
    cells); their advected values are then a material continuation of the solid map, more accurate
    than a one-sided least-squares extrapolation. Re-extending them every step was the source of
    nearly all the area error of the transport in a prescribed vortex (with the band replaced by the
    exact map the area error falls from 1.5% to 0.03%, N = 64). keep = 3 leaves two extended layers for
    the interpolation stencil; keep = 4 lets the outer values corrupt the kept ones."""
    from scipy.ndimage import binary_dilation
    ins = phi <= 0
    if keep <= 0:
        return ins.astype(float)
    return binary_dilation(ins, np.ones((3, 3), bool), iterations=keep).astype(float)


def extrapolate_reference_map(X1, X2, phi, dx, dy, max_layers, order=None):
    """Extend two cell fields (the reference map, or components of psi) from the solid cells
    (phi < 0) into `max_layers` layers of cells outside it.

    order 2 (default): weighted least-squares QUADRATIC fit (extrapolate_fields). order 1: the
    former plane fit (_extrapolate_plane). The order matters for the transport as a whole, not
    just for the band: every cell the solid moves into receives its value from this extension,
    and from then on carries it as material data. A plane fit leaves an O(dx^2 * curvature)
    error in each newly covered layer of cells; the layers add up to an O(dx) error in the
    labels at the advancing edge, i.e. a first-order lag of the interface (about half a cell
    for the disc in the vortex at t = 0.6, independent of the time step). The quadratic fit makes
    the per-layer error O(dx^3) and the transport second order: in a frozen vortex the centroid
    error of a transported disc drops from 0.19 cells to 0.01 cells (N = 64, 128, t = 0.6), the
    same as transporting the map everywhere without cutting."""
    order = EXTRAP_ORDER if order is None else order
    if order == 1:
        return _extrapolate_plane(X1, X2, phi, dx, dy, max_layers)
    F = np.stack((X1, X2)).astype(np.float64)
    if order == 2 and not EXTRAP_DIRECT and EXTRAP_RAD == 4 and EXTRAP_WR == 3.0:
        E = extrapolate_fields(F, phi, max_layers, 2, 4, 3.0)              # the default (unchanged)
    else:
        E = extrapolate_fields_ls(F, phi, max_layers, order, EXTRAP_RAD, EXTRAP_WR, EXTRAP_DIRECT)
    return E[0], E[1]


@njit(cache=True)
def _extrapolate_plane(X1, X2, phi, dx, dy, max_layers):
    """
    Extrapolate solid reference maps (X1, X2) into fluid region.
    Iteratively extrapolates layer-by-layer near the interface; the band width is
    set by `max_layers` (number of cell layers grown beyond the interface).
    
    Seed known values:
        1.  Copy solid data (phi < 0) into X_ext and mark those cells as “known.”
    Identify frontier cells:
        2.  Find unknown cells adjacent (3×3 neighborhood) to any known cell—these form the next “layer.”
    Weighted local fit:
        3.  For each frontier cell, gather known neighbors within a radius, weight them by distance,
            and fit a plane f(x,y) = a + b*x + c*y. Assign f at the cell’s (x, y).
    Iterate layers:
        4.  Repeat “identify → fit → mark known” up to max_layers, stopping early if no new cells appear.
    
    Result:
        A smooth extension of your solid’s reference map into the fluid region.
    
    """
    Ny, Nx = X1.shape
    X1_ext = X1.copy()
    X2_ext = X2.copy()

    solid_flag = phi < 0
    known_flag = solid_flag.copy()

    stencil_radius_sq = (4 * np.sqrt(dx**2 + dy**2))**2

    for layer in range(max_layers):
        target_flag = np.zeros((Ny, Nx), dtype=np.bool_)

        for j in range(1, Ny - 1):
            for i in range(1, Nx - 1):
                if not known_flag[j, i]:
                    for dj in range(-1, 2):
                        for di in range(-1, 2):
                            if known_flag[j + dj, i + di]:
                                target_flag[j, i] = True
                                break
                        if target_flag[j, i]:
                            break

        if not np.any(target_flag):
            break

        for j in prange(1, Ny - 1):
            for i in range(1, Nx - 1):
                if target_flag[j, i]:
                    x0 = dx * i
                    y0 = dy * j

                    A = np.zeros((100, 3))
                    b1 = np.zeros(100)
                    b2 = np.zeros(100)
                    w = np.zeros(100)
                    count = 0

                    for jj in range(max(0, j - 4), min(Ny, j + 5)):
                        for ii in range(max(0, i - 4), min(Nx, i + 5)):
                            if known_flag[jj, ii]:
                                xi = dx * ii
                                yi = dy * jj
                                dist_sq = (xi - x0)**2 + (yi - y0)**2

                                if dist_sq <= stencil_radius_sq:
                                    A[count, 0] = 1.0
                                    A[count, 1] = xi
                                    A[count, 2] = yi
                                    b1[count] = X1_ext[jj, ii]
                                    b2[count] = X2_ext[jj, ii]
                                    w[count] = np.exp(-dist_sq / stencil_radius_sq)
                                    count += 1

                    if count >= 3:
                        Aw = np.zeros((3, 3))
                        Bw1 = np.zeros(3)
                        Bw2 = np.zeros(3)

                        for n in range(count):
                            a0 = A[n, 0]
                            a1 = A[n, 1]
                            a2 = A[n, 2]
                            wgt = w[n]
                            Bw1[0] += wgt * a0 * b1[n]
                            Bw1[1] += wgt * a1 * b1[n]
                            Bw1[2] += wgt * a2 * b1[n]
                            Bw2[0] += wgt * a0 * b2[n]
                            Bw2[1] += wgt * a1 * b2[n]
                            Bw2[2] += wgt * a2 * b2[n]

                            Aw[0, 0] += wgt * a0 * a0
                            Aw[0, 1] += wgt * a0 * a1
                            Aw[0, 2] += wgt * a0 * a2
                            Aw[1, 1] += wgt * a1 * a1
                            Aw[1, 2] += wgt * a1 * a2
                            Aw[2, 2] += wgt * a2 * a2

                        Aw[1, 0] = Aw[0, 1]
                        Aw[2, 0] = Aw[0, 2]
                        Aw[2, 1] = Aw[1, 2]

                        det = (Aw[0,0]*(Aw[1,1]*Aw[2,2] - Aw[1,2]*Aw[2,1])
                             - Aw[0,1]*(Aw[1,0]*Aw[2,2] - Aw[1,2]*Aw[2,0])
                             + Aw[0,2]*(Aw[1,0]*Aw[2,1] - Aw[1,1]*Aw[2,0]))

                        if np.abs(det) > 1e-10:
                            coeffs1 = fast_solve_3x3(Aw, Bw1)
                            coeffs2 = fast_solve_3x3(Aw, Bw2)

                            X1_ext[j, i] = coeffs1[0] + coeffs1[1] * x0 + coeffs1[2] * y0
                            X2_ext[j, i] = coeffs2[0] + coeffs2[1] * x0 + coeffs2[2] * y0
                            known_flag[j, i] = True

    return X1_ext, X2_ext

def compute_timestep(a, b, dx, dy, CFL, dt_min_cap, mu_s, rho_s, gamma, rho_f, mu_f=0.0, eta_s=0.0, kappa=0.0):
    # 1. Solid Wave Speed (P-wave: includes bulk modulus contribution)
    cs_solid = np.sqrt((kappa + mu_s * 4.0 / 3.0) / (rho_s + 1e-12))
    dt_solid = CFL * dx / (cs_solid + 1e-14)

    # 2. Fluid Advection Speed
    u_max = np.max(np.sqrt(a**2 + b**2))
    dt_fluid = CFL * dx / (u_max + 1e-6)

    # 3. Surface Tension Capillary Wave Speed
    dt_st = 1.0
    if gamma > 1e-12:
        # Approximate capillary timestep constraint (Brackbill)
        # dt < sqrt( (rho * dx^3) / (2 * pi * gamma) )
        rho_avg = 0.5 * (rho_s + rho_f)
        dt_st = np.sqrt( (rho_avg * dx**3) / (2 * np.pi * gamma) ) * 0.5 # Safety factor 0.5

    # 4. Viscous Diffusion Constraint
    # dt < rho_min * dx^2 / (2 * d * mu_max), where d = number of dimensions
    dt_visc = 1.0
    mu_max = max(mu_f, eta_s)
    rho_min = min(rho_s, rho_f)
    if mu_max > 1e-12 and rho_min > 1e-12:
        dt_visc = CFL * rho_min * dx**2 / (4.0 * mu_max)  # 4 = 2*d for 2D

    dt = min(dt_solid, dt_fluid, dt_st, dt_visc, dt_min_cap)

    return dt

@njit(cache=True)
def advect_semilagrangian_rk4(q, a, b, X, Y, dt, dx, dy):
    Ny, Nx = q.shape

    def interp(u, xq, yq):
        return bilinear_interpolate(u, xq, yq, dx, dy, Nx, Ny)
        # return bicubic_interpolate(u, xq, yq, dx, dy, Nx, Ny)

    # RK4 stages
    k1x = interp(a, X, Y)
    k1y = interp(b, X, Y)

    X2 = X - 0.5 * dt * k1x
    Y2 = Y - 0.5 * dt * k1y
    k2x = interp(a, X2, Y2)
    k2y = interp(b, X2, Y2)

    X3 = X - 0.5 * dt * k2x
    Y3 = Y - 0.5 * dt * k2y
    k3x = interp(a, X3, Y3)
    k3y = interp(b, X3, Y3)

    X4 = X - dt * k3x
    Y4 = Y - dt * k3y
    k4x = interp(a, X4, Y4)
    k4y = interp(b, X4, Y4)

    X_back = X - (dt / 6.0) * (k1x + 2*k2x + 2*k3x + k4x)
    Y_back = Y - (dt / 6.0) * (k1y + 2*k2y + 2*k3y + k4y)

    # Interpolate q at backtracked positions
    q_new = interp(q, X_back, Y_back)

    return q_new


SL_EDGE_LINEAR = True        # linear (odd-reflection) ghost layers at the domain edges, see below


@njit(cache=True)
def _cubic_backtrace_rk4(a, b, X, Y, dt, dx, dy):
    """RK4 departure points through the velocity (a, b), interpolated by monotone bicubic."""
    Ny, Nx = a.shape
    k1x = bicubic_interpolate(a, X, Y, dx, dy, Nx, Ny); k1y = bicubic_interpolate(b, X, Y, dx, dy, Nx, Ny)
    X2 = X - 0.5 * dt * k1x; Y2 = Y - 0.5 * dt * k1y
    k2x = bicubic_interpolate(a, X2, Y2, dx, dy, Nx, Ny); k2y = bicubic_interpolate(b, X2, Y2, dx, dy, Nx, Ny)
    X3 = X - 0.5 * dt * k2x; Y3 = Y - 0.5 * dt * k2y
    k3x = bicubic_interpolate(a, X3, Y3, dx, dy, Nx, Ny); k3y = bicubic_interpolate(b, X3, Y3, dx, dy, Nx, Ny)
    X4 = X - dt * k3x; Y4 = Y - dt * k3y
    k4x = bicubic_interpolate(a, X4, Y4, dx, dy, Nx, Ny); k4y = bicubic_interpolate(b, X4, Y4, dx, dy, Nx, Ny)
    return (X - (dt / 6.0) * (k1x + 2 * k2x + 2 * k3x + k4x), Y - (dt / 6.0) * (k1y + 2 * k2y + 2 * k3y + k4y))


def advect_semilagrangian_cubic_rk4(q, a, b, X, Y, dt, dx, dy):
    """Semi-Lagrangian RK4 backtrace with monotone bicubic (Catmull-Rom) interpolation.

    Departure points within two cells of the domain edge need stencil values beyond it. Clamping the
    stencil (constant extrapolation) is wrong for the reference map, which is linear across the
    edge: within two cells of a wall it corrupted xi, hence F and the stress, every step once a solid
    came near the wall. With SL_EDGE_LINEAR the field gets two ghost layers by odd reflection (linear
    extrapolation, exact for a linear field)."""
    Ny, Nx = q.shape
    Xb, Yb = _cubic_backtrace_rk4(a, b, X, Y, dt, dx, dy)
    if SL_EDGE_LINEAR:
        qp = np.pad(q, 2, mode="reflect", reflect_type="odd")
        return bicubic_interpolate(qp, Xb + 2 * dx, Yb + 2 * dy, dx, dy, Nx + 4, Ny + 4)
    return bicubic_interpolate(q, Xb, Yb, dx, dy, Nx, Ny)


# ── WENO5 + SSP-RK3 Eulerian advection ───────────────────────────────────────

@njit(cache=True)
def _weno5_left(vm2, vm1, v0, vp1, vp2):
    """Left-biased WENO5 reconstruction at i+1/2 (upwind for u > 0).
    Uses stencil {q_{i-2}, q_{i-1}, q_i, q_{i+1}, q_{i+2}}.
    Returns the reconstructed value at i+1/2."""
    eps = 1.0e-6

    # Three candidate polynomials
    r0 = (2.0*vm2 - 7.0*vm1 + 11.0*v0) / 6.0
    r1 = (-vm1 + 5.0*v0 + 2.0*vp1) / 6.0
    r2 = (2.0*v0 + 5.0*vp1 - vp2) / 6.0

    # Smoothness indicators (Jiang-Shu 1996)
    b0 = (13.0/12.0)*(vm2 - 2.0*vm1 + v0)**2 + (1.0/4.0)*(vm2 - 4.0*vm1 + 3.0*v0)**2
    b1 = (13.0/12.0)*(vm1 - 2.0*v0 + vp1)**2 + (1.0/4.0)*(vm1 - vp1)**2
    b2 = (13.0/12.0)*(v0 - 2.0*vp1 + vp2)**2 + (1.0/4.0)*(3.0*v0 - 4.0*vp1 + vp2)**2

    # Ideal weights
    d0, d1, d2 = 0.1, 0.6, 0.3

    # Non-linear weights
    a0 = d0 / (eps + b0)**2
    a1 = d1 / (eps + b1)**2
    a2 = d2 / (eps + b2)**2
    a_sum = a0 + a1 + a2

    w0 = a0 / a_sum
    w1 = a1 / a_sum
    w2 = a2 / a_sum

    return w0*r0 + w1*r1 + w2*r2


@njit(cache=True)
def _weno5_right(vm1, v0, vp1, vp2, vp3):
    """Right-biased WENO5 reconstruction at i+1/2 (upwind for u < 0).
    Uses stencil {q_{i-1}, q_i, q_{i+1}, q_{i+2}, q_{i+3}}.
    Returns the reconstructed value at i+1/2."""
    eps = 1.0e-6

    # Three candidate polynomials (mirror of left-biased)
    r0 = (2.0*vp3 - 7.0*vp2 + 11.0*vp1) / 6.0
    r1 = (-vp2 + 5.0*vp1 + 2.0*v0) / 6.0
    r2 = (2.0*vp1 + 5.0*v0 - vm1) / 6.0

    # Smoothness indicators (mirrored)
    b0 = (13.0/12.0)*(vp3 - 2.0*vp2 + vp1)**2 + (1.0/4.0)*(3.0*vp1 - 4.0*vp2 + vp3)**2
    b1 = (13.0/12.0)*(vp2 - 2.0*vp1 + v0)**2 + (1.0/4.0)*(vp2 - v0)**2
    b2 = (13.0/12.0)*(vp1 - 2.0*v0 + vm1)**2 + (1.0/4.0)*(vp1 - 4.0*v0 + 3.0*vm1)**2

    # Ideal weights (mirrored)
    d0, d1, d2 = 0.1, 0.6, 0.3

    a0 = d0 / (eps + b0)**2
    a1 = d1 / (eps + b1)**2
    a2 = d2 / (eps + b2)**2
    a_sum = a0 + a1 + a2

    w0 = a0 / a_sum
    w1 = a1 / a_sum
    w2 = a2 / a_sum

    return w0*r0 + w1*r1 + w2*r2


@njit(parallel=True, cache=True)
def _weno5_rhs(q, a, b, dx, dy, phi, w_cut):
    """Compute RHS = -(u ∂q/∂x + v ∂q/∂y) using upwind WENO5.

    Only computes the RHS for cells where phi[j,i] <= w_cut (i.e. inside the
    solid + a thin buffer).  Fluid cells beyond the extrapolation band are
    left at zero so the scheme never sees the artificial zero-padding that
    results from the `* solid_mask` operation in the caller.

    The stencil from any solid cell (phi ≤ 0) extends at most 2 cells into
    the fluid.  As long as the caller extrapolates at least 2 layers beyond
    the interface, those stencil values are smooth continuations of the
    reference map and WENO5 operates correctly.
    """
    Ny, Nx = q.shape
    rhs = np.zeros_like(q)

    for j in prange(2, Ny - 2):
        for i in range(2, Nx - 2):
            # Only advect inside the solid (+ optional thin buffer)
            if phi[j, i] > w_cut:
                continue

            u_ij = a[j, i]
            v_ij = b[j, i]

            # ── x-direction ──────────────────────────────────────────────────
            # Face i+1/2
            if u_ij >= 0.0:
                qx_p = _weno5_left(q[j, i-2], q[j, i-1], q[j, i], q[j, i+1], q[j, i+2])
            else:
                if i + 3 < Nx:
                    qx_p = _weno5_right(q[j, i-1], q[j, i], q[j, i+1], q[j, i+2], q[j, i+3])
                else:
                    qx_p = _weno5_left(q[j, i-2], q[j, i-1], q[j, i], q[j, i+1], q[j, i+2])

            # Face i-1/2
            if u_ij >= 0.0:
                if i >= 3:
                    qx_m = _weno5_left(q[j, i-3], q[j, i-2], q[j, i-1], q[j, i], q[j, i+1])
                else:
                    qx_m = _weno5_left(q[j, i-2], q[j, i-1], q[j, i], q[j, i+1], q[j, i+2])
            else:
                qx_m = _weno5_right(q[j, i-1], q[j, i], q[j, i+1], q[j, i+2],
                                     q[j, i+3] if i+3 < Nx else q[j, Nx-1])

            dqdx = (qx_p - qx_m) / dx

            # ── y-direction ──────────────────────────────────────────────────
            # Face j+1/2
            if v_ij >= 0.0:
                qy_p = _weno5_left(q[j-2, i], q[j-1, i], q[j, i], q[j+1, i], q[j+2, i])
            else:
                if j + 3 < Ny:
                    qy_p = _weno5_right(q[j-1, i], q[j, i], q[j+1, i], q[j+2, i], q[j+3, i])
                else:
                    qy_p = _weno5_left(q[j-2, i], q[j-1, i], q[j, i], q[j+1, i], q[j+2, i])

            # Face j-1/2
            if v_ij >= 0.0:
                if j >= 3:
                    qy_m = _weno5_left(q[j-3, i], q[j-2, i], q[j-1, i], q[j, i], q[j+1, i])
                else:
                    qy_m = _weno5_left(q[j-2, i], q[j-1, i], q[j, i], q[j+1, i], q[j+2, i])
            else:
                qy_m = _weno5_right(q[j-1, i], q[j, i], q[j+1, i], q[j+2, i],
                                     q[j+3, i] if j+3 < Ny else q[Ny-1, i])

            dqdy = (qy_p - qy_m) / dy

            rhs[j, i] = -(u_ij * dqdx + v_ij * dqdy)

    return rhs


def advect_weno5_rk3(q, a, b, dx, dy, dt, phi, w_cut=0.0):
    """Advect scalar field q using WENO5 spatial discretisation
    and SSP-RK3 (Shu-Osher) time integration.

    phi   : level-set field (same shape as q); only cells with phi <= w_cut
            are advected.  w_cut=0.0 restricts advection to the solid interior.
    w_cut : cutoff phi value for the active advection region.  The stencil
            from any active cell extends at most 2 cells into the fluid, so
            the extrapolation buffer must be at least 2 layers wide.
    """
    # Stage 1
    q1 = q + dt * _weno5_rhs(q, a, b, dx, dy, phi, w_cut)

    # Stage 2
    q2 = 0.75 * q + 0.25 * (q1 + dt * _weno5_rhs(q1, a, b, dx, dy, phi, w_cut))

    # Stage 3
    q_new = (1.0/3.0) * q + (2.0/3.0) * (q2 + dt * _weno5_rhs(q2, a, b, dx, dy, phi, w_cut))

    return q_new


# ── 2nd-order central difference + SSP-RK3 advection ─────────────────────────

@njit(parallel=True, cache=True)
def _central2_rhs(q, a, b, dx, dy, phi, w_cut):
    """Compute RHS = -(u ∂q/∂x + v ∂q/∂y) using 2nd-order central differences.

    Only evaluates at cells where phi[j,i] <= w_cut.  Stencil width is ±1,
    so a single extrapolation layer beyond the interface is sufficient.
    """
    Ny, Nx = q.shape
    rhs = np.zeros_like(q)
    inv_2dx = 0.5 / dx
    inv_2dy = 0.5 / dy

    for j in prange(1, Ny - 1):
        for i in range(1, Nx - 1):
            if phi[j, i] > w_cut:
                continue
            dqdx = (q[j, i+1] - q[j, i-1]) * inv_2dx
            dqdy = (q[j+1, i] - q[j-1, i]) * inv_2dy
            rhs[j, i] = -(a[j, i] * dqdx + b[j, i] * dqdy)

    return rhs


def advect_central2_rk3(q, a, b, dx, dy, dt, phi, w_cut=0.0):
    """Advect scalar field q using 2nd-order central differences in space
    and SSP-RK3 (Shu-Osher) in time.

    phi   : level-set field; only cells with phi <= w_cut are advected.
    w_cut : 0.0 restricts advection to the solid interior.
    """
    # Stage 1
    q1 = q + dt * _central2_rhs(q, a, b, dx, dy, phi, w_cut)

    # Stage 2
    q2 = 0.75 * q + 0.25 * (q1 + dt * _central2_rhs(q1, a, b, dx, dy, phi, w_cut))

    # Stage 3
    q_new = (1.0/3.0) * q + (2.0/3.0) * (q2 + dt * _central2_rhs(q2, a, b, dx, dy, phi, w_cut))

    return q_new


@njit(parallel=True, cache=True)
def _conservative_rhs(q, a, b, dx, dy, phi, w_cut):
    """RHS = -div(u q) -- the CONSERVATIVE, Heaviside-gated flux form of the
    reference-map advection (Jain, Kamrin & Mani 2019, Eq. 26):

        d(xi)/dt + H(x) div[u xi] = 0,   H = 1 in the solid (phi<=w_cut), else 0.

    Computed with 2nd-order central differences. The H-gating clips xi to the
    solid in the advection step itself, which "eliminates the high-frequency
    content in the xi field" so central differences stay stable without the
    artificial diffusion of a TVD scheme (which the paper shows corrupts the
    level-set reconstruction). Stencil width is +/-1 (one extrapolation layer).
    """
    Ny, Nx = q.shape
    rhs = np.zeros_like(q)
    inv_2dx = 0.5 / dx
    inv_2dy = 0.5 / dy
    for j in prange(1, Ny - 1):
        for i in range(1, Nx - 1):
            if phi[j, i] > w_cut:
                continue
            d_uq_dx = (a[j, i+1] * q[j, i+1] - a[j, i-1] * q[j, i-1]) * inv_2dx
            d_vq_dy = (b[j+1, i] * q[j+1, i] - b[j-1, i] * q[j-1, i]) * inv_2dy
            rhs[j, i] = -(d_uq_dx + d_vq_dy)
    return rhs


def advect_conservative_rk3(q, a, b, dx, dy, dt, phi, w_cut=0.0):
    """Jain 2019 Eq. 26: conservative, Heaviside-gated reference-map advection
    (central differences + SSP-RK3). w_cut=0 advects strictly the solid; the band
    is filled by extrapolation. Pairs with per-step level-set reinitialization."""
    q1 = q + dt * _conservative_rhs(q, a, b, dx, dy, phi, w_cut)
    q2 = 0.75 * q + 0.25 * (q1 + dt * _conservative_rhs(q1, a, b, dx, dy, phi, w_cut))
    q_new = (1.0/3.0) * q + (2.0/3.0) * (q2 + dt * _conservative_rhs(q2, a, b, dx, dy, phi, w_cut))
    return q_new


# ── Switchable reference-map advection dispatcher ────────────────────────────

def advect_reference_map(q, a, b, X, Y, dt, dx, dy, phi,
                         scheme='semilagrangian', w_cut=0.0):
    """Advect a reference-map component ``q`` with a selectable scheme.

    Parameters
    ----------
    scheme : {'semilagrangian', 'central2', 'weno5'}
        'semilagrangian' : RK4 semi-Lagrangian backtrace (bilinear interp).
                           Robust and keeps the reconstructed level set
                           well-behaved; this is the DEFAULT.  The caller is
                           expected to mask/extrapolate the fluid side.
        'central2'       : 2nd-order central + SSP-RK3, Eulerian, only updates
                           cells with phi <= w_cut (solid + thin buffer).
        'weno5'          : WENO5 + SSP-RK3, Eulerian, only updates cells with
                           phi <= w_cut.
    w_cut : float
        Cutoff level-set value for the Eulerian schemes (ignored by the
        semi-Lagrangian branch).
    """
    # Guard: a diverged (non-finite) velocity field fed into the compiled
    # semi-Lagrangian backtrace can segfault (float->int on garbage indices).
    # Convert that into a clean, catchable error so a blow-up is debuggable
    # rather than crashing the process.
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise FloatingPointError(
            "advect_reference_map: non-finite velocity (the simulation diverged)")

    if scheme == 'semilagrangian':
        return advect_semilagrangian_rk4(q, a, b, X, Y, dt, dx, dy)
    elif scheme == 'semilagrangian_cubic':
        return advect_semilagrangian_cubic_rk4(q, a, b, X, Y, dt, dx, dy)
    elif scheme == 'central2':
        return advect_central2_rk3(q, a, b, dx, dy, dt, phi, w_cut)
    elif scheme == 'weno5':
        return advect_weno5_rk3(q, a, b, dx, dy, dt, phi, w_cut)
    elif scheme == 'conservative':
        return advect_conservative_rk3(q, a, b, dx, dy, dt, phi, w_cut)
    else:
        raise ValueError(
            "Unknown advection scheme %r (expected 'semilagrangian', "
            "'central2', 'weno5' or 'conservative')" % (scheme,)
        )


@njit(parallel=True, cache=True)
def solid_cauchy_stress(X1, X2, dx, dy, mu_s, kappa, phi, w_cut=0.0, detg_clamp=0.0,
                        isochoric=False):
    """Neo-Hookean Cauchy stress sigma = mu_s*b + kappa*(J-1)*I from the
    reference map.

    w_cut : band cutoff. Stress is computed for every cell with phi < w_cut so
            that it is defined over the WHOLE smoothed-Heaviside blend region
            (1-H) > 0 (i.e. out to phi = w_t), not just the sharp interior
            phi <= 0.  This removes the O(dx) stress discontinuity at phi=0 that
            otherwise caps the velocity/pressure convergence at 1st order.
            The reference map is extrapolated num_layers >= ceil(w_t/dx)+1 cells
            into the fluid, so the CENTRAL stencils below see valid (smooth)
            neighbours throughout the band.  w_cut <= 0 reproduces the legacy
            phi <= 0 interior-only behaviour.
    """
    Ny, Nx = X1.shape
    sxx = np.zeros((Ny, Nx))
    sxy = np.zeros((Ny, Nx))
    syy = np.zeros((Ny, Nx))
    J = np.ones((Ny, Nx))

    inv_2dx = 1.0 / (2.0 * dx)
    inv_2dy = 1.0 / (2.0 * dy)

    for j in prange(1, Ny - 1):
        for i in range(1, Nx - 1):
            in_band = (phi[j, i] < w_cut) if w_cut > 0.0 else (phi[j, i] <= 0.0)
            if in_band:
                # 1. Gradients of Reference Map X (G = grad_x X).
                if w_cut > 0.0:
                    # BAND mode: central everywhere. The reference map is
                    # extrapolated through the band, so neighbours are valid
                    # smooth continuations (Jain et al. 2019 use central).
                    g11 = (X1[j, i+1] - X1[j, i-1]) * inv_2dx
                    g21 = (X2[j, i+1] - X2[j, i-1]) * inv_2dx
                    g12 = (X1[j+1, i] - X1[j-1, i]) * inv_2dy
                    g22 = (X2[j+1, i] - X2[j-1, i]) * inv_2dy
                else:
                    # LEGACY interior mode (robust default): one-sided stencil
                    # when a neighbour is fluid, to avoid mixing solid and
                    # extrapolated fluid-side values.
                    left_fluid  = phi[j, i-1] > 0.0
                    right_fluid = phi[j, i+1] > 0.0
                    if left_fluid and not right_fluid:
                        g11 = (X1[j, i+1] - X1[j, i]) / dx
                        g21 = (X2[j, i+1] - X2[j, i]) / dx
                    elif right_fluid and not left_fluid:
                        g11 = (X1[j, i] - X1[j, i-1]) / dx
                        g21 = (X2[j, i] - X2[j, i-1]) / dx
                    else:
                        g11 = (X1[j, i+1] - X1[j, i-1]) * inv_2dx
                        g21 = (X2[j, i+1] - X2[j, i-1]) * inv_2dx

                    bot_fluid = phi[j-1, i] > 0.0
                    top_fluid = phi[j+1, i] > 0.0
                    if bot_fluid and not top_fluid:
                        g12 = (X1[j+1, i] - X1[j, i]) / dy
                        g22 = (X2[j+1, i] - X2[j, i]) / dy
                    elif top_fluid and not bot_fluid:
                        g12 = (X1[j, i] - X1[j-1, i]) / dy
                        g22 = (X2[j, i] - X2[j-1, i]) / dy
                    else:
                        g12 = (X1[j+1, i] - X1[j-1, i]) * inv_2dy
                        g22 = (X2[j+1, i] - X2[j-1, i]) * inv_2dy

                # 2. Deformation Gradient F = inv(G)
                detG = g11 * g22 - g12 * g21
                if abs(detG) < 1e-10:
                    continue
                # Localized detG clamp: bounds J = 1/detG to [1/C, C] so a single
                # corrupt/folded cell (common in the extrapolated band on coarse
                # grids) cannot drive a stress blow-up. Off when detg_clamp <= 0.
                if detg_clamp > 0.0:
                    lo = 1.0 / detg_clamp
                    if detG < lo:
                        detG = lo
                    elif detG > detg_clamp:
                        detG = detg_clamp

                # F components
                f11, f12 =  g22 / detG, -g12 / detG
                f21, f22 = -g21 / detG,  g11 / detG

                # 3. Left Cauchy-Green B = F * F.T
                b11 = f11*f11 + f12*f12
                b12 = f11*f21 + f12*f22
                b22 = f21*f21 + f22*f22

                # 4. Jacobian J = det(F) = 1/det(G)
                j_val = 1.0 / detG
                J[j, i] = j_val

                # 5. Neo-Hookean Cauchy stress.
                vol_term = kappa * (j_val - 1.0)
                if isochoric:
                    # 2D isochoric (volume-corrected) neo-Hookean, matching the
                    # compressible RMT papers (Kamrin-Rycroft-Nave 2015, Rycroft
                    # FSI): sigma_dev = mu_s J^{-2}(b - 1/2 tr(b) I). The J^{-2}
                    # damps the stress when the map spuriously inflates (J>1),
                    # self-correcting numerical J-drift (no clamp needed).
                    tr_half = 0.5 * (b11 + b22)
                    jm2 = 1.0 / (j_val * j_val)
                    sxx[j, i] = mu_s * jm2 * (b11 - tr_half) + vol_term
                    sxy[j, i] = mu_s * jm2 * b12
                    syy[j, i] = mu_s * jm2 * (b22 - tr_half) + vol_term
                else:
                    # legacy incompressible form (Rycroft 2018 convention):
                    # sigma = mu_s b (+ kappa(J-1)I); pressure handles the rest.
                    sxx[j, i] = mu_s * b11 + vol_term
                    sxy[j, i] = mu_s * b12
                    syy[j, i] = mu_s * b22 + vol_term

    return sxx, sxy, syy, J

def smoothed_heaviside(x, w_t):
    inv_wt = 1.0 / w_t
    inv_pi = 1.0 / np.pi

    # Compute transition formula for all points (will be masked later)
    H = 0.5 * (1.0 + x * inv_wt + inv_pi * np.sin(np.pi * x * inv_wt))

    # Apply masks using np.where (more efficient than boolean indexing)
    H = np.where(x > w_t, 1.0, H)
    H = np.where(x < -w_t, 0.0, H)

    return H

def momentum_step_rk4(u, v, p, X1, X2, velocity_bc, mu_s, kappa, eta_s , dx, dy, dt, rho_s, rho_f, phi, mu_f, w_t, gamma=0.0,
                 stress_band=False, detg_clamp=3.0):
    """
    RK4 integration using stress divergence from blended stress field.

    stress_band : if True, compute the solid stress over the whole smoothed-
        Heaviside blend region (phi < w_t) with central grad(xi) and a localized
        detG clamp (detg_clamp). This improves pressure/velocity convergence but
        needs a clean reference map; it can destabilise very coarse grids, so it
        is OFF by default (legacy one-sided, interior-only stress -- robust).
    detg_clamp : J=1/detG bound used only when stress_band is True.
    """

    # PRE-COMPUTE ELASTIC STRESS (independent of velocity during RK4 stages).
    # Default (stress_band=False): legacy interior-only one-sided stress (robust).
    # stress_band=True: banded central stress over phi < w_t (higher order).
    w_cut_stress = w_t if stress_band else 0.0
    clamp = detg_clamp if stress_band else 0.0
    sigma_sxx_elastic, sigma_sxy_elastic, sigma_syy_elastic, J = solid_cauchy_stress(
        X1, X2, dx, dy, mu_s, kappa, phi, w_cut=w_cut_stress, detg_clamp=clamp)

    # PRE-COMPUTE HEAVISIDE AND GRADIENTS (constant during RK4)
    H = smoothed_heaviside(phi, w_t)
    dH_dx = grad_central_x_2nd(H, dx)
    dH_dy = grad_central_y_2nd(H, dy)
    rho_local = (1 - H) * rho_s + H * rho_f

    # PRE-COMPUTE SURFACE TENSION FORCE (if needed)
    if gamma > 1e-12:
        kappa_curv = compute_curvature(phi, dx, dy)
        st_force_x = -gamma * kappa_curv * dH_dx
        st_force_y = -gamma * kappa_curv * dH_dy
    else:
        st_force_x = 0.0
        st_force_y = 0.0

    solid_mask = (phi <= 0.0)

    def rhs(u_stage, v_stage):
        # Apply BCs to intermediate stage velocities so that Laplacian,
        # upwind, and gradient operators see correct boundary values
        u_stage, v_stage = apply_velocity_BCs(velocity_bc, u_stage, v_stage)

        # Start with elastic stress
        if eta_s > 0.0 and np.any(solid_mask):
            # Add viscous damping contribution (Kelvin-Voigt)
            sigma_sxx = sigma_sxx_elastic.copy()
            sigma_sxy = sigma_sxy_elastic.copy()
            sigma_syy = sigma_syy_elastic.copy()

            du_dx = grad_central_x_2nd(u_stage, dx)
            dv_dy = grad_central_y_2nd(v_stage, dy)
            du_dy = grad_central_y_2nd(u_stage, dy)
            dv_dx = grad_central_x_2nd(v_stage, dx)

            sigma_sxx[solid_mask] += eta_s * du_dx[solid_mask]
            sigma_syy[solid_mask] += eta_s * dv_dy[solid_mask]
            sigma_sxy[solid_mask] += eta_s * 0.5 * (du_dy[solid_mask] + dv_dx[solid_mask])
        else:
            # No viscous damping, use pre-computed elastic stress
            sigma_sxx = sigma_sxx_elastic
            sigma_sxy = sigma_sxy_elastic
            sigma_syy = sigma_syy_elastic

        return velocity_rhs_blended_optimized(
            u_stage, v_stage, p, sigma_sxx, sigma_sxy, sigma_syy,
            dx, dy, phi, mu_f, H, dH_dx, dH_dy, rho_local,
            st_force_x, st_force_y
        )

    k1u, k1v = rhs(u, v)

    u1 = u + 0.5 * dt * k1u
    v1 = v + 0.5 * dt * k1v
    k2u, k2v = rhs(u1, v1)

    u2 = u + 0.5 * dt * k2u
    v2 = v + 0.5 * dt * k2v
    k3u, k3v = rhs(u2, v2)

    u3 = u + dt * k3u
    v3 = v + dt * k3v
    k4u, k4v = rhs(u3, v3)

    u_new = u + (dt / 6.0) * (k1u + 2*k2u + 2*k3u + k4u)
    v_new = v + (dt / 6.0) * (k1v + 2*k2v + 2*k3v + k4v)

    u_new, v_new = apply_velocity_BCs(velocity_bc, u_new, v_new)

    return u_new, v_new, sigma_sxx_elastic, sigma_sxy_elastic, sigma_syy_elastic, J


def momentum_step_rk4_2solids(u, v, p, X1a, X2a, X1b, X2b, velocity_bc,
                              mu_s, kappa, eta_s, dx, dy, dt, rho_s, rho_f,
                              phi_a, phi_b, mu_f, w_t, k_rep=0.0, w_c=None,
                              detg_clamp=4.0):
    """RK4 momentum step for TWO neo-Hookean solids sharing one velocity/pressure
    field, with a repulsive solid-solid contact force.

    Two reference maps (X1a,X2a), (X1b,X2b) give two solid stresses; they are
    combined with the fluid stress via the n=2 one-fluid mixture (Jain 2019 Eq. 29):

        sigma = (Ha+Hb-1) sigma_f + (1-Ha) sigma_sA + (1-Hb) sigma_sB
        rho   = (Ha+Hb-1) rho_f   + (1-Ha) rho_s    + (1-Hb) rho_s

    A short-range repulsion `compute_contact_force(phi_a,phi_b,k_rep,w_c)` is added
    as a body force (k_rep<=0 disables it). Returns (u_new, v_new, min(Ja,Jb)).
    """
    if w_c is None:
        w_c = 2.0 * w_t

    # elastic stresses (constant during the RK4 stages). The detG clamp bounds J
    # away from 0/negative so a hard collision cannot invert the reference map
    # into a blow-up (essential for contact, where strong overlap is possible).
    sAxx, sAxy, sAyy, Ja = solid_cauchy_stress(X1a, X2a, dx, dy, mu_s, kappa, phi_a,
                                               detg_clamp=detg_clamp)
    sBxx, sBxy, sByy, Jb = solid_cauchy_stress(X1b, X2b, dx, dy, mu_s, kappa, phi_b,
                                               detg_clamp=detg_clamp)

    Ha = smoothed_heaviside(phi_a, w_t)
    Hb = smoothed_heaviside(phi_b, w_t)
    Hf = Ha + Hb - 1.0                                  # fluid fraction
    rho_local = Hf * rho_f + (1.0 - Ha) * rho_s + (1.0 - Hb) * rho_s

    if k_rep > 0.0:
        fcx, fcy = compute_contact_force(phi_a, phi_b, k_rep, w_c, dx, dy)
    else:
        fcx = fcy = 0.0

    def rhs(u_stage, v_stage):
        u_stage, v_stage = apply_velocity_BCs(velocity_bc, u_stage, v_stage)
        du_dx = grad_central_x_2nd(u_stage, dx)
        dv_dy = grad_central_y_2nd(v_stage, dy)
        du_dy = grad_central_y_2nd(u_stage, dy)
        dv_dx = grad_central_x_2nd(v_stage, dx)
        sfxx = 2.0 * mu_f * du_dx
        sfyy = 2.0 * mu_f * dv_dy
        sfxy = mu_f * (du_dy + dv_dx)
        # n=2 blended Cauchy stress
        sig_xx = Hf * sfxx + (1.0 - Ha) * sAxx + (1.0 - Hb) * sBxx
        sig_yy = Hf * sfyy + (1.0 - Ha) * sAyy + (1.0 - Hb) * sByy
        sig_xy = Hf * sfxy + (1.0 - Ha) * sAxy + (1.0 - Hb) * sBxy
        div_x = grad_central_x_2nd(sig_xx, dx) + grad_central_y_2nd(sig_xy, dy)
        div_y = grad_central_x_2nd(sig_xy, dx) + grad_central_y_2nd(sig_yy, dy)
        u_adv = -u_stage * diff_upwind_3rd(u_stage, u_stage, dx, 1) \
                - v_stage * diff_upwind_3rd(u_stage, v_stage, dy, 0)
        v_adv = -u_stage * diff_upwind_3rd(v_stage, u_stage, dx, 1) \
                - v_stage * diff_upwind_3rd(v_stage, v_stage, dy, 0)
        dp_dx = grad_central_x_2nd(p, dx)
        dp_dy = grad_central_y_2nd(p, dy)
        rhs_u = u_adv + (div_x + fcx - dp_dx) / (rho_local + 1e-12)
        rhs_v = v_adv + (div_y + fcy - dp_dy) / (rho_local + 1e-12)
        return rhs_u, rhs_v

    k1u, k1v = rhs(u, v)
    k2u, k2v = rhs(u + 0.5 * dt * k1u, v + 0.5 * dt * k1v)
    k3u, k3v = rhs(u + 0.5 * dt * k2u, v + 0.5 * dt * k2v)
    k4u, k4v = rhs(u + dt * k3u, v + dt * k3v)
    u_new = u + (dt / 6.0) * (k1u + 2 * k2u + 2 * k3u + k4u)
    v_new = v + (dt / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)
    u_new, v_new = apply_velocity_BCs(velocity_bc, u_new, v_new)
    return u_new, v_new, np.minimum(Ja, Jb)


@njit(cache=True)
def compute_curvature(phi, dx, dy) -> np.ndarray:
    """
    Computes curvature kappa = div(grad(phi) / |grad(phi)|)
    """
    # 1. Compute gradients of Phi
    phi_x = grad_central_x_2nd(phi, dx)
    phi_y = grad_central_y_2nd(phi, dy)
    
    # 2. Compute Normal Vector n = grad(phi) / |grad(phi)|
    grad_mag = np.sqrt(phi_x**2 + phi_y**2) + 1e-12 # Prevent div by zero
    
    nx = phi_x / grad_mag
    ny = phi_y / grad_mag
    
    # 3. Compute Curvature kappa = div(n)
    # Using 2nd order central difference is usually sufficient/stable for normals
    # but since we have 4th order available, we can use it, 
    # provided phi is smooth (reinitialized).
    dnx_dx = grad_central_x_2nd(nx, dx)
    dny_dy = grad_central_y_2nd(ny, dy)
    
    kappa = dnx_dx + dny_dy

    return kappa


def compute_contact_force(phi1, phi2, k_rep, w_c, dx, dy):
    """Repulsive solid-solid contact body force (Valkov 2015 / Jain 2019 Sec. 3.6).

    Defines the mid-surface level set phi12 = (phi1 - phi2)/2 (phi12=0 is midway
    between the two solids) and applies a short-range repulsion that pushes each
    solid away from that mid-surface:

        f = k_rep * delta_s(phi12) * sign(phi12) * n12,   in cells inside either
            solid (phi1<0 or phi2<0),

    where n12 = grad(phi12)/|grad(phi12)| and delta_s is a compactly-supported
    influence function of half-width w_c:

        delta_s(x) = (1 + cos(pi x / w_c)) / (2 w_c)   for |x| < w_c, else 0.

    Returns (fx, fy) body-force-density fields (zero where not in contact).
    """
    phi12 = 0.5 * (phi1 - phi2)
    aphi = np.abs(phi12)
    delta = np.where(aphi < w_c, (1.0 + np.cos(np.pi * phi12 / w_c)) / (2.0 * w_c), 0.0)

    g12x = grad_central_x_2nd(phi12, dx)
    g12y = grad_central_y_2nd(phi12, dy)
    gmag = np.sqrt(g12x**2 + g12y**2) + 1e-12
    n12x = g12x / gmag
    n12y = g12y / gmag

    active = ((phi1 < 0.0) | (phi2 < 0.0)).astype(float)
    s = np.sign(phi12)
    fx = k_rep * delta * s * n12x * active
    fy = k_rep * delta * s * n12y * active
    return fx, fy

def velocity_rhs_blended_optimized(u, v, p,
                                   sigma_sxx_s_elastic, sigma_sxy_s_elastic, sigma_syy_s_elastic,
                                   dx, dy, phi, mu_f,
                                   H, dH_dx, dH_dy, rho_local,
                                   st_force_x, st_force_y):
    """
    CONSERVATIVE BLENDING: Blends stress tensors before taking divergence.
    Reference: Jain et al. (2019), Section 4.3
    """
    # 1. Compute Fluid Viscous Stress components (excluding pressure)
    du_dx = grad_central_x_2nd(u, dx)
    dv_dy = grad_central_y_2nd(v, dy)
    du_dy = grad_central_y_2nd(u, dy)
    dv_dx = grad_central_x_2nd(v, dx)

    sigma_fxx = 2 * mu_f * du_dx
    sigma_fyy = 2 * mu_f * dv_dy
    sigma_fxy = mu_f * (du_dy + dv_dx)

    # 2. Blend the Stress Tensors (Global Cauchy Stress)
    # sigma_global = H * sigma_f + (1 - H) * sigma_s
    # Note: Pressure is handled separately as -grad(P) in the RHS
    sig_xx = H * sigma_fxx + (1 - H) * sigma_sxx_s_elastic
    sig_yy = H * sigma_fyy + (1 - H) * sigma_syy_s_elastic
    sig_xy = H * sigma_fxy + (1 - H) * sigma_sxy_s_elastic

    # 3. Compute Divergence of the BLENDED stress
    dsxx_dx = grad_central_x_2nd(sig_xx, dx)
    dsxy_dy = grad_central_y_2nd(sig_xy, dy)
    dsxy_dx = grad_central_x_2nd(sig_xy, dx)
    dsyy_dy = grad_central_y_2nd(sig_yy, dy)

    div_sigma_x = dsxx_dx + dsxy_dy
    div_sigma_y = dsxy_dx + dsyy_dy

    # 4. Advection (3rd order upwind)
    u_adv = -u * diff_upwind_3rd(u, u, dx, 1) - v * diff_upwind_3rd(u, v, dy, 0)
    v_adv = -u * diff_upwind_3rd(v, u, dx, 1) - v * diff_upwind_3rd(v, v, dy, 0)

    # 5. Pressure Gradient
    dp_dx = grad_central_x_2nd(p, dx)
    dp_dy = grad_central_y_2nd(p, dy)

    # 6. Final RHS using the conservative divergence
    rhs_u = u_adv + (div_sigma_x + st_force_x - dp_dx) / (rho_local + 1e-12)
    rhs_v = v_adv + (div_sigma_y + st_force_y - dp_dy) / (rho_local + 1e-12)

    return rhs_u, rhs_v

def apply_velocity_BCs(bc, u, v):
    return bc(u, v)

def build_poisson_matrix(Nx, Ny, dx, dy):
    N = Nx * Ny
    A = lil_matrix((N, N))
    
    # Pre-compute coefficients
    cx = 1.0 / dx**2
    cy = 1.0 / dy**2

    def idx(i, j):
        return i + j * Nx

    for j in range(Ny):
        for i in range(Nx):
            k = idx(i, j)

            # 1. Initialize diagonal with standard interior stencil value
            #    (This remains constant: -2/dx^2 - 2/dy^2)
            A[k, k] = -2 * cx - 2 * cy

            # 2. X-Direction Neighbors
            # ------------------------
            # Check West (i-1)
            if i > 0:
                A[k, idx(i - 1, j)] += cx
            else:
                # Boundary! Ghost point p[-1] == p[1].
                # We add the missing contribution to the EXISTING neighbor (p[1]).
                A[k, idx(i + 1, j)] += cx

            # Check East (i+1)
            if i < Nx - 1:
                A[k, idx(i + 1, j)] += cx
            else:
                # Boundary! Ghost point p[N] == p[N-2].
                A[k, idx(i - 1, j)] += cx

            # 3. Y-Direction Neighbors
            # ------------------------
            # Check South (j-1)
            if j > 0:
                A[k, idx(i, j - 1)] += cy
            else:
                # Boundary! Ghost point p[-1] == p[1].
                A[k, idx(i, j + 1)] += cy

            # Check North (j+1)
            if j < Ny - 1:
                A[k, idx(i, j + 1)] += cy
            else:
                # Boundary! Ghost point p[N] == p[N-2].
                A[k, idx(i, j - 1)] += cy

    # Note: Matrix A is singular (all Neumann). 
    # You must pin a node or enforce mean(p)=0 during the solve.
    return A.tocsr()

def _compute_divergence(a_star, b_star, dx, dy):
    """Compute velocity divergence using 2nd-order central differences.
    Boundary cells are zero — consistent with Neumann BC (dp/dn=0) in the Poisson solve.
    """
    divU = np.zeros_like(a_star)
    divU[1:-1, 1:-1] = (
        (a_star[1:-1, 2:] - a_star[1:-1, :-2]) / (2 * dx) +
        (b_star[2:,   1:-1] - b_star[:-2, 1:-1]) / (2 * dy)
    )
    return divU

def _compute_divergence_rc(a_star, b_star, p_prev, dt, rho, dx, dy):
    """Compute velocity divergence using Rhie-Chow interpolated face velocities.

    Eliminates odd-even pressure decoupling on collocated grids by replacing
    the naive wide central-difference divergence with face-velocity divergence
    that includes a pressure correction term.
    """
    Ny, Nx = a_star.shape
    divU = np.zeros((Ny, Nx))

    is_variable_rho = isinstance(rho, np.ndarray) and rho.ndim == 2 and np.ptp(rho) > 1e-10

    # Cell-center pressure gradients (same stencil as grad_central_x_2nd / grad_central_y_2nd)
    dpdx_cc = np.zeros((Ny, Nx))
    dpdy_cc = np.zeros((Ny, Nx))

    dpdx_cc[:, 1:-1] = (p_prev[:, 2:] - p_prev[:, :-2]) / (2.0 * dx)
    dpdx_cc[:, 0]  = (-3.0*p_prev[:, 0]  + 4.0*p_prev[:, 1]  - p_prev[:, 2])  / (2.0*dx)
    dpdx_cc[:, -1] = ( 3.0*p_prev[:, -1] - 4.0*p_prev[:, -2] + p_prev[:, -3]) / (2.0*dx)

    dpdy_cc[1:-1, :] = (p_prev[2:, :] - p_prev[:-2, :]) / (2.0 * dy)
    dpdy_cc[0, :]  = (-3.0*p_prev[0, :]  + 4.0*p_prev[1, :]  - p_prev[2, :])  / (2.0*dy)
    dpdy_cc[-1, :] = ( 3.0*p_prev[-1, :] - 4.0*p_prev[-2, :] + p_prev[-3, :]) / (2.0*dy)

    # --- X-direction: face velocities at (j, i+1/2) for i=0..Nx-2 ---
    u_face = 0.5 * (a_star[:, :-1] + a_star[:, 1:])                     # (Ny, Nx-1)
    face_dpdx = (p_prev[:, 1:] - p_prev[:, :-1]) / dx                   # compact
    avg_dpdx  = 0.5 * (dpdx_cc[:, :-1] + dpdx_cc[:, 1:])               # interpolated wide

    if is_variable_rho:
        inv_rho = 1.0 / rho
        d_f_x = dt * 0.5 * (inv_rho[:, :-1] + inv_rho[:, 1:])
    else:
        d_f_x = dt / float(np.mean(rho))   # scalar: rho may be a constant 2D array

    u_face_rc = u_face - d_f_x * (face_dpdx - avg_dpdx)

    # --- Y-direction: face velocities at (j+1/2, i) for j=0..Ny-2 ---
    v_face = 0.5 * (b_star[:-1, :] + b_star[1:, :])                     # (Ny-1, Nx)
    face_dpdy = (p_prev[1:, :] - p_prev[:-1, :]) / dy                   # compact
    avg_dpdy  = 0.5 * (dpdy_cc[:-1, :] + dpdy_cc[1:, :])               # interpolated wide

    if is_variable_rho:
        d_f_y = dt * 0.5 * (inv_rho[:-1, :] + inv_rho[1:, :])
    else:
        d_f_y = dt / float(np.mean(rho))   # scalar: rho may be a constant 2D array

    v_face_rc = v_face - d_f_y * (face_dpdy - avg_dpdy)

    # --- Compact divergence from face velocities (interior cells only) ---
    divU[1:-1, 1:-1] = (
        (u_face_rc[1:-1, 1:] - u_face_rc[1:-1, :-1]) / dx +
        (v_face_rc[1:, 1:-1] - v_face_rc[:-1, 1:-1]) / dy
    )

    return divU

def _compute_pressure_gradient(p, dx, dy):
    """Compute pressure gradient with 2nd-order central (interior) and one-sided (boundary) stencils."""
    dpdx = np.zeros_like(p)
    dpdy = np.zeros_like(p)

    dpdx[1:-1, 1:-1] = (p[1:-1, 2:]   - p[1:-1, :-2]) / (2 * dx)
    dpdy[1:-1, 1:-1] = (p[2:,   1:-1] - p[:-2, 1:-1]) / (2 * dy)

    # left/right boundaries in x
    dpdx[:, 0]  = (-3.0*p[:, 0]  + 4.0*p[:, 1]  - p[:, 2])   / (2.0 * dx)
    dpdx[:, -1] = ( 3.0*p[:, -1] - 4.0*p[:, -2] + p[:, -3]) / (2.0 * dx)

    # bottom/top boundaries in y
    dpdy[0, :]  = (-3.0*p[0, :]  + 4.0*p[1, :]  - p[2, :])   / (2.0 * dy)
    dpdy[-1, :] = ( 3.0*p[-1, :] - 4.0*p[-2, :] + p[-3, :]) / (2.0 * dy)

    return dpdx, dpdy

def _precompute_poisson_eigenvalues(Nx, Ny, dx, dy):
    """
    Precompute eigenvalues of the discrete Laplacian with Neumann BCs.
    The matrix uses ghost-point mirroring p[-1]=p[1], p[N]=p[N-2], which
    corresponds to DCT-I: λ = -2(1-cos(πk/(N-1)))/h².
    """
    kx = np.arange(Nx)
    ky = np.arange(Ny)
    lam_x = -2.0 * (1.0 - np.cos(np.pi * kx / (Nx - 1))) / dx**2
    lam_y = -2.0 * (1.0 - np.cos(np.pi * ky / (Ny - 1))) / dy**2
    eigenvalues = lam_x[np.newaxis, :] + lam_y[:, np.newaxis]
    # Pin the (0,0) mode to avoid division by zero (mean is removed separately)
    eigenvalues[0, 0] = 1.0
    return eigenvalues


def _solve_poisson_dct(rhs_2d, eigenvalues):
    """
    Direct Poisson solve using DCT-I (type=1, unnormalized).
    O(N log N) — no iteration needed.
    Matches build_poisson_matrix ghost-cell convention: p[-1]=p[1], p[N]=p[N-2].
    DCT-I diagonalizes the asymmetric Neumann Poisson matrix exactly.
    Do NOT use norm='ortho' — it changes the transform matrix and breaks diagonalization.
    """
    rhs_hat = dctn(rhs_2d, type=1)
    p_hat = rhs_hat / eigenvalues
    p = idctn(p_hat, type=1)
    p -= np.mean(p)
    return p


def _apply_variable_poisson(p_flat, Nx, Ny, dx, dy, inv_rho):
    """
    Matrix-free application of ∇·((1/ρ)∇p) using face-averaged 1/ρ.
    Avoids building an explicit sparse matrix every step.
    """
    p = p_flat.reshape((Ny, Nx))
    result = np.zeros_like(p)
    cx = 1.0 / dx**2
    cy = 1.0 / dy**2

    # Interior + boundary via padded arrays with Neumann ghost points
    # Pad p with ghost values: p[-1]=p[1], p[N]=p[N-2]
    p_padx = np.empty((Ny, Nx + 2))
    p_padx[:, 1:-1] = p
    p_padx[:, 0] = p[:, 1]      # ghost left = mirror of col 1
    p_padx[:, -1] = p[:, -2]    # ghost right = mirror of col N-2

    p_pady = np.empty((Ny + 2, Nx))
    p_pady[1:-1, :] = p
    p_pady[0, :] = p[1, :]      # ghost bottom = mirror of row 1
    p_pady[-1, :] = p[-2, :]    # ghost top = mirror of row N-2

    # Face-averaged inv_rho in x-direction
    inv_rho_padx = np.empty((Ny, Nx + 2))
    inv_rho_padx[:, 1:-1] = inv_rho
    inv_rho_padx[:, 0] = inv_rho[:, 1]
    inv_rho_padx[:, -1] = inv_rho[:, -2]

    # East face: beta_{i+1/2} = 0.5*(inv_rho[i] + inv_rho[i+1])
    beta_e = 0.5 * (inv_rho_padx[:, 1:-1] + inv_rho_padx[:, 2:])
    # West face: beta_{i-1/2} = 0.5*(inv_rho[i-1] + inv_rho[i])
    beta_w = 0.5 * (inv_rho_padx[:, 0:-2] + inv_rho_padx[:, 1:-1])

    result += cx * (beta_e * (p_padx[:, 2:] - p) - beta_w * (p - p_padx[:, :-2]))

    # Face-averaged inv_rho in y-direction
    inv_rho_pady = np.empty((Ny + 2, Nx))
    inv_rho_pady[1:-1, :] = inv_rho
    inv_rho_pady[0, :] = inv_rho[1, :]
    inv_rho_pady[-1, :] = inv_rho[-2, :]

    beta_n = 0.5 * (inv_rho_pady[1:-1, :] + inv_rho_pady[2:, :])
    beta_s = 0.5 * (inv_rho_pady[0:-2, :] + inv_rho_pady[1:-1, :])

    result += cy * (beta_n * (p_pady[2:, :] - p) - beta_s * (p - p_pady[:-2, :]))

    return result.ravel()


# ── Periodic (FFT) Poisson solver ─────────────────────────────────────────────
# For doubly-periodic domains (e.g. Taylor-Green) the pressure must satisfy
# periodic BCs, NOT the homogeneous-Neumann BCs assumed by the DCT solver.  The
# grid carries an overlap column/row (x[-1] == x[0] physically), so the unique
# periodic field lives on the reduced (Ny-1, Nx-1) sub-grid with period L.

def _precompute_poisson_eigenvalues_periodic(Nx, Ny, dx, dy):
    """Fourier symbol of div(grad(.)) for the WIDE 2nd-order central operators
    used here (``(f[i+1]-f[i-1])/2h`` applied twice) on the reduced
    (Ny-1) x (Nx-1) periodic sub-grid.

    The symbol is ``-sin(2*pi*k/m)**2 / h**2`` per direction, which is the exact
    eigenvalue of div∘grad for the wide central stencil.  Matching the solver's
    eigenvalues to the *actual* discrete operators (rather than the compact
    Laplacian) makes the projection exact for all resolved modes.

    Two families of modes have a (near-)zero eigenvalue and are unprojectable:
    the constant mode (k=0) and the checkerboard / Nyquist mode (k=m/2, where
    sin=0).  Both are pinned to 1.0 here and their corrections are zeroed in
    `_solve_poisson_fft`; a `mask` of the pinned entries is returned alongside.
    """
    mx = Nx - 1
    my = Ny - 1
    kx = np.arange(mx)
    ky = np.arange(my)
    lam_x = -(np.sin(2.0 * np.pi * kx / mx) / dx) ** 2
    lam_y = -(np.sin(2.0 * np.pi * ky / my) / dy) ** 2
    eig = lam_x[np.newaxis, :] + lam_y[:, np.newaxis]
    null = np.abs(eig) < 1e-12       # constant + Nyquist/checkerboard modes
    eig = eig.copy()
    eig[null] = 1.0
    return eig, null


def _tile_overlap(field_reduced, Ny, Nx):
    """Pad a reduced (Ny-1, Nx-1) periodic field back to the full (Ny, Nx)
    overlap grid by wrapping row/col 0 onto the last row/col."""
    out = np.empty((Ny, Nx))
    out[:-1, :-1] = field_reduced
    out[-1, :-1] = field_reduced[0, :]
    out[:-1, -1] = field_reduced[:, 0]
    out[-1, -1] = field_reduced[0, 0]
    return out


def _solve_poisson_fft(rhs_full, eigenvalues_periodic):
    """Direct periodic Poisson solve via 2D FFT on the reduced sub-grid.

    `eigenvalues_periodic` is the (eig, null) pair from
    `_precompute_poisson_eigenvalues_periodic`; corrections at the pinned null
    modes (constant + checkerboard) are set to zero.
    """
    eig, null = eigenvalues_periodic
    Ny, Nx = rhs_full.shape
    r = rhs_full[:-1, :-1].copy()
    r -= np.mean(r)
    rhat = np.fft.fft2(r)
    phat = rhat / eig
    phat[null] = 0.0
    p_reduced = np.real(np.fft.ifft2(phat))
    p = _tile_overlap(p_reduced, Ny, Nx)
    p -= np.mean(p)
    return p


def _compute_divergence_periodic(a_star, b_star, dx, dy):
    """2nd-order central velocity divergence with periodic wrap."""
    Ny, Nx = a_star.shape
    au = a_star[:-1, :-1]
    bv = b_star[:-1, :-1]
    dudx = (np.roll(au, -1, axis=1) - np.roll(au, 1, axis=1)) / (2.0 * dx)
    dvdy = (np.roll(bv, -1, axis=0) - np.roll(bv, 1, axis=0)) / (2.0 * dy)
    return _tile_overlap(dudx + dvdy, Ny, Nx)


def _compute_pressure_gradient_periodic(p, dx, dy):
    """2nd-order central pressure gradient with periodic wrap."""
    Ny, Nx = p.shape
    pr = p[:-1, :-1]
    dpdx_r = (np.roll(pr, -1, axis=1) - np.roll(pr, 1, axis=1)) / (2.0 * dx)
    dpdy_r = (np.roll(pr, -1, axis=0) - np.roll(pr, 1, axis=0)) / (2.0 * dy)
    return _tile_overlap(dpdx_r, Ny, Nx), _tile_overlap(dpdy_r, Ny, Nx)


def pressure_projection_amg(a_star, b_star, dx, dy, dt, rho, velocity_bc, A=None, ml=None,
                            p_prev=None, eigenvalues=None, bc_type='neumann'):
    """
    Pressure projection step. Handles both uniform and variable density and
    keeps the pressure BC consistent with the velocity BC.

    bc_type='neumann'  : walls (no-slip / free-slip).  Constant density uses a
                         DCT-I direct solve — O(N log N); variable density uses
                         matrix-free CG with a DCT/AMG preconditioner.
    bc_type='periodic' : doubly-periodic domain (e.g. Taylor-Green).  Uses a
                         direct FFT solve.  `eigenvalues` must come from
                         `_precompute_poisson_eigenvalues_periodic`.  Density is
                         treated as (near-)constant in the Poisson operator; the
                         velocity correction still uses the local rho.

    Pass `eigenvalues` (matching `bc_type`) to enable the direct solver; if not
    provided, the Neumann path falls back to an AMG iterative solve.
    """
    Ny, Nx = a_star.shape
    N = Nx * Ny

    # ── Periodic branch (consistent with periodic velocity BCs) ──────────────
    if bc_type == 'periodic':
        if eigenvalues is None:
            eigenvalues = _precompute_poisson_eigenvalues_periodic(Nx, Ny, dx, dy)
        divU = _compute_divergence_periodic(a_star, b_star, dx, dy)
        rho_bar = float(np.mean(rho)) if isinstance(rho, np.ndarray) else float(rho)
        rhs_2d = rho_bar * divU / dt
        p_correction = _solve_poisson_fft(rhs_2d, eigenvalues)
        dpdx, dpdy = _compute_pressure_gradient_periodic(p_correction, dx, dy)
        a = a_star - (dt / rho) * dpdx
        b = b_star - (dt / rho) * dpdy
        a, b = apply_velocity_BCs(velocity_bc, a, b)
        p = (p_prev + p_correction) if p_prev is not None else p_correction
        p -= np.mean(p)
        return a, b, p, A, ml

    if p_prev is not None:
        divU = _compute_divergence_rc(a_star, b_star, p_prev, dt, rho, dx, dy)
    else:
        divU = _compute_divergence(a_star, b_star, dx, dy)

    # Determine if density is variable
    is_variable_rho = isinstance(rho, np.ndarray) and rho.ndim == 2 and np.ptp(rho) > 1e-10

    if is_variable_rho:
        # Variable-density projection: ∇·((1/ρ)∇φ) = (1/dt) ∇·u*
        # φ is the pressure correction (Poisson solution)
        rhs = (divU / dt).ravel()
        rhs -= np.mean(rhs)

        inv_rho = 1.0 / rho

        # Matrix-free operator (avoids rebuilding sparse matrix every step)
        matvec = lambda v: _apply_variable_poisson(v, Nx, Ny, dx, dy, inv_rho)
        A_op = LinearOperator((N, N), matvec=matvec)

        # Preconditioner: DCT (fast) if eigenvalues available, else AMG
        if eigenvalues is not None:
            def dct_precond_matvec(r):
                return _solve_poisson_dct(r.reshape((Ny, Nx)), eigenvalues).ravel()
            precond = LinearOperator((N, N), matvec=dct_precond_matvec)
        else:
            if A is None:
                A = build_poisson_matrix(Nx, Ny, dx, dy)
            if ml is None:
                ml = pyamg.ruge_stuben_solver(A)
            precond = ml.aspreconditioner()

        x0 = np.zeros(N)
        p_flat, info = cg(A_op, rhs, x0=x0, tol=1e-6, maxiter=200, M=precond)

        p_correction = p_flat.reshape((Ny, Nx))
        p_correction -= np.mean(p_correction)
    else:
        # Constant-density projection: ∇²φ = (ρ/dt) ∇·u*
        rhs_2d = rho * divU / dt

        if eigenvalues is not None:
            # DCT direct solve — O(N log N), exact to machine precision
            p_correction = _solve_poisson_dct(rhs_2d, eigenvalues)
        else:
            # Fallback: AMG iterative solve
            if A is None:
                A = build_poisson_matrix(Nx, Ny, dx, dy)
            if ml is None:
                ml = pyamg.ruge_stuben_solver(A)

            rhs = rhs_2d.ravel()
            rhs -= np.mean(rhs)
            p_flat = ml.solve(rhs, tol=1e-6, maxiter=100, x0=None)
            p_correction = p_flat.reshape((Ny, Nx))
            p_correction -= np.mean(p_correction)

    # Velocity correction uses gradient of the CORRECTION only
    dpdx, dpdy = _compute_pressure_gradient(p_correction, dx, dy)

    a = a_star - (dt / rho) * dpdx
    b = b_star - (dt / rho) * dpdy

    a, b = apply_velocity_BCs(velocity_bc, a, b)

    # Accumulate pressure: p_new = p_prev + correction (incremental projection)
    if p_prev is not None:
        p = p_prev + p_correction
    else:
        p = p_correction
    p -= np.mean(p)

    return a, b, p, A, ml

def rebuild_phi_from_reference_map(X1, X2, phi_init_func):
    return phi_init_func(X1, X2)


def advance_conformation(p11, p12, p22, uc, vc, Xg, Yg, dt, dx, dy, phi_new, scheme, w_cut,
                         n_layers):
    """Transport psi = log(b_e): advect, keep the solid values, extrapolate into the band.

    The solid mask and the extrapolation use the SAME level set, the one rebuilt from the
    already-advected reference map (phi_new). The drivers used to cut psi with the start-of-step
    mask but extrapolate it with phi_new, so cells the interface had just moved into were
    treated as known while holding psi = 0 (unstrained): a strip of spurious zero strain at the
    advancing edge every step (bug 4). The stretch/relaxation step is applied separately."""
    m = (phi_new <= 0).astype(float)
    p11 = advect_reference_map(p11, uc, vc, Xg, Yg, dt, dx, dy, phi_new, scheme, w_cut) * m
    p12 = advect_reference_map(p12, uc, vc, Xg, Yg, dt, dx, dy, phi_new, scheme, w_cut) * m
    p22 = advect_reference_map(p22, uc, vc, Xg, Yg, dt, dx, dy, phi_new, scheme, w_cut) * m
    p11, p12 = extrapolate_reference_map(p11, p12, phi_new, dx, dy, n_layers)
    p22, _ = extrapolate_reference_map(p22, np.zeros_like(p22), phi_new, dx, dy, n_layers)
    return p11, p12, p22

def reinitialize_phi_PDE(phi_in, dx, dy, num_iters, apply_phi_BCs_func, dt_reinit_factor=0.5):
    phi = phi_in.copy()
    phi_initial_sign = phi_in / np.sqrt(phi_in**2 + dx**2)  # Avoid division by zero, ensure no NaNs.
    dt_reinit = dt_reinit_factor * min(dx, dy)

    for _ in range(num_iters):
        phi_padded = np.pad(phi, 1, mode='edge') 
        
        # Calculate forward and backward differences from the padded array.       
        Dx_m = (phi_padded[1:-1, 1:-1] - phi_padded[1:-1, 0:-2]) / dx # (Backward difference in x at point i,j)
        Dx_p = (phi_padded[1:-1, 2:]   - phi_padded[1:-1, 1:-1]) / dx # (Forward difference in x at point i,j)
        Dy_m = (phi_padded[1:-1, 1:-1] - phi_padded[0:-2, 1:-1]) / dy # (Backward difference in y at point i,j)
        Dy_p = (phi_padded[2:,   1:-1] - phi_padded[1:-1, 1:-1]) / dy # (Forward difference in y at point i,j)

        # Calculate upwinded squared gradients based on S(phi_initial)
        # These are (phi_x)^2 and (phi_y)^2 in the PDE, chosen with upwinding
        # to ensure information propagates from the interface.
        grad_phi_x_sq = np.zeros_like(phi)
        grad_phi_y_sq = np.zeros_like(phi)

        # --- Upwind scheme based on Sussman, Smereka, Osher (1994) ---
        # Mask for S(phi_initial) > 0 (points outside the solid, phi should be positive)
        mask_pos = (phi_initial_sign > 0)
        grad_phi_x_sq[mask_pos] = np.maximum( np.maximum(Dx_m[mask_pos], 0.)**2,  np.minimum(Dx_p[mask_pos], 0.)**2 )
        grad_phi_y_sq[mask_pos] = np.maximum( np.maximum(Dy_m[mask_pos], 0.)**2,  np.minimum(Dy_p[mask_pos], 0.)**2 )

        # Mask for S(phi_initial) < 0 (points inside the solid, phi should be negative)
        mask_neg = (phi_initial_sign < 0)
        grad_phi_x_sq[mask_neg] = np.maximum( np.minimum(Dx_m[mask_neg], 0.)**2,  np.maximum(Dx_p[mask_neg], 0.)**2 )
        grad_phi_y_sq[mask_neg] = np.maximum( np.minimum(Dy_m[mask_neg], 0.)**2,  np.maximum(Dy_p[mask_neg], 0.)**2 )
        
        grad_phi_mag = np.sqrt(grad_phi_x_sq + grad_phi_y_sq)
        
        # PDE term: S(phi_initial) * ( |grad(phi)| - 1 )
        dphi_dtau = phi_initial_sign * (grad_phi_mag - 1.0)
        
        # Update phi using Forward Euler in pseudo-time tau
        phi = phi - dt_reinit * dphi_dtau

        if apply_phi_BCs_func is not None:
            phi = apply_phi_BCs_func(phi)

    return phi


def reinitialize_phi_fmm(phi, dx, dy):
    """Reinitialize the level set to a signed-distance field via the Fast
    Marching Method (scikit-fmm).

    O(N log N), single pass, no pseudo-time iteration or tuning -- more accurate
    near the front than the iterative PDE scheme.  Requires `scikit-fmm`
    (``pip install scikit-fmm``).  `phi` is (Ny, Nx), so the per-axis spacing is
    [dy, dx] (axis 0 = y, axis 1 = x).
    """
    try:
        import skfmm
    except ImportError as exc:   # pragma: no cover - optional dependency
        raise ImportError(
            "reinitialize_phi_fmm requires scikit-fmm (pip install scikit-fmm)"
        ) from exc
    # skfmm needs a finite field with a zero crossing; if phi has gone non-finite
    # or the front left the domain, keep phi rather than crash.
    if not np.all(np.isfinite(phi)) or phi.min() > 0.0 or phi.max() < 0.0:
        return phi
    return skfmm.distance(phi, dx=[float(dy), float(dx)])


def reinitialize_level_set(phi, dx, dy, method='none', num_iters=20,
                           dt_reinit_factor=0.2, apply_phi_BCs_func=None):
    """Reinitialize ``phi`` to (approximately) signed distance — switchable.

    method:
      'none' : return phi unchanged (e.g. when phi is rebuilt analytically from
               the reference map each step via the compatibility condition).
      'pde'  : Sussman-Smereka-Osher iterative upwind PDE (reinitialize_phi_PDE).
      'fmm'  : Fast Marching Method (reinitialize_phi_fmm) -- accurate, O(N log N).
    """
    if method == 'none':
        return phi
    elif method == 'pde':
        return reinitialize_phi_PDE(phi, dx, dy, num_iters, apply_phi_BCs_func,
                                    dt_reinit_factor)
    elif method == 'fmm':
        return reinitialize_phi_fmm(phi, dx, dy)
    else:
        raise ValueError(
            "Unknown reinit method %r (expected 'none', 'pde' or 'fmm')" % (method,)
        )


# ── Deprecated name aliases ───────────────────────────────────────────────────
# Kept so existing notebooks / external scripts using the old names still work.
# Prefer the new names in new code.
velocity_RK4 = momentum_step_rk4
heaviside_smooth_alt = smoothed_heaviside
compute_solid_stress = solid_cauchy_stress
extrapolate_transverse_layers_2field = extrapolate_reference_map
advect_semi_lagrangian_rk4 = advect_semilagrangian_rk4


# ── Divergence-free transport through a stream function ─────────────────────
# On the MAC grid a discretely divergence-free velocity is the discrete curl of a stream function psi at
# the cell corners: u = dpsi/dy, v = -dpsi/dx (face differences). Interpolating psi with a C1 tensor
# Catmull-Rom patch and differentiating it exactly gives a velocity that is continuous, divergence-free at
# every point (the mixed derivatives of a tensor polynomial commute) and has exactly the MAC face fluxes.
# Backtracing the reference map through it makes the departure map area-preserving up to the time error,
# where the centred average of the face velocities has an O(dx^2) divergence that the solid integrates
# into a slow area change (about +0.1% over the lid-driven cavity run).

PSI_FILTER = 0      # passes of a [1,2,1] x [1,2,1] filter on the interior corners of psi (0 = none)


def streamfunction_walled(u, v, h, wall="noslip", U_top=0.0, U_bot=0.0):
    """psi at the corners of a walled MAC grid (u (Ny, Nx+1), v (Ny+1, Nx), divergence-free), with one
    ghost layer: returns psi_p (Ny+3, Nx+3), corner (j, i) at psi_p[j+1, i+1]. psi = 0 on the walls.
    Ghosts: wall="noslip" -- psi_{-1} = psi_1 - 2h U_wall (tangential wall velocity U_top/U_bot at the
    top/bottom, 0 at the side walls); wall="freeslip" -- odd reflection (psi = psi_nn = 0)."""
    Ny, Nx = v.shape[0] - 1, u.shape[1] - 1
    psi = np.zeros((Ny + 1, Nx + 1))
    psi[1:, :] = h * np.cumsum(u, axis=0)                 # integrate u = dpsi/dy up each corner column
    for _ in range(PSI_FILTER):       # smoothing psi keeps the velocity exactly divergence-free; walls fixed
        q = psi.copy()
        q[1:-1, 1:-1] = (4 * psi[1:-1, 1:-1] + 2 * (psi[:-2, 1:-1] + psi[2:, 1:-1] + psi[1:-1, :-2] + psi[1:-1, 2:])
                         + psi[:-2, :-2] + psi[:-2, 2:] + psi[2:, :-2] + psi[2:, 2:]) / 16.0
        psi = q
    p = np.zeros((Ny + 3, Nx + 3)); p[1:-1, 1:-1] = psi
    if wall == "noslip":
        p[0, 1:-1] = psi[1, :] - 2 * h * U_bot; p[-1, 1:-1] = psi[-2, :] + 2 * h * U_top
        p[1:-1, 0] = psi[:, 1]; p[1:-1, -1] = psi[:, -2]
    else:
        p[0, 1:-1] = -psi[1, :]; p[-1, 1:-1] = 2 * psi[-1, :] - psi[-2, :]
        p[1:-1, 0] = -psi[:, 1]; p[1:-1, -1] = 2 * psi[:, -1] - psi[:, -2]
    p[0, 0] = p[0, 1]; p[0, -1] = p[0, -2]; p[-1, 0] = p[-1, 1]; p[-1, -1] = p[-1, -2]
    return p


@njit(cache=True)
def _cr_w(t):
    return (-0.5 * t ** 3 + t ** 2 - 0.5 * t, 1.5 * t ** 3 - 2.5 * t ** 2 + 1.0,
            -1.5 * t ** 3 + 2.0 * t ** 2 + 0.5 * t, 0.5 * t ** 3 - 0.5 * t ** 2)


@njit(cache=True)
def _cr_dw(t):
    return (-1.5 * t ** 2 + 2 * t - 0.5, 4.5 * t ** 2 - 5 * t, -4.5 * t ** 2 + 4 * t + 0.5, 1.5 * t ** 2 - t)


@njit(cache=True)
def psi_velocity(pp, xq, yq, h):
    """Velocity (dpsi/dy, -dpsi/dx) of the Catmull-Rom interpolant of psi_p (streamfunction_walled) at
    points given in the cell-index convention of the semi-Lagrangian routines (cell i at x = i h)."""
    Nyc, Nxc = pp.shape[0] - 3, pp.shape[1] - 3          # corners 0..N in each direction
    uo = np.zeros_like(xq); vo = np.zeros_like(xq)
    for j in range(xq.shape[0]):
        for i in range(xq.shape[1]):
            x = xq[j, i] / h + 0.5; y = yq[j, i] / h + 0.5   # corner coordinates
            x = min(max(x, 0.0), Nxc - 1e-9); y = min(max(y, 0.0), Nyc - 1e-9)
            ix = int(np.floor(x)); iy = int(np.floor(y)); fx = x - ix; fy = y - iy
            wx = _cr_w(fx); wy = _cr_w(fy); dx_ = _cr_dw(fx); dy_ = _cr_dw(fy)
            sx = 0.0; sy = 0.0
            for m in range(4):
                for n in range(4):
                    val = pp[iy + m, ix + n]                # psi_p index = corner index - 1 + 1
                    sx += dx_[n] * wy[m] * val; sy += wx[n] * dy_[m] * val
            uo[j, i] = sy / h; vo[j, i] = -sx / h
    return uo, vo


def advect_semilagrangian_psi(q, pp, X, Y, dt, h):
    """advect_semilagrangian_cubic_rk4 with the departure points traced through the divergence-free
    velocity of the stream function psi_p (velocity frozen over the step, RK4)."""
    Ny, Nx = q.shape
    k1 = psi_velocity(pp, X, Y, h)
    k2 = psi_velocity(pp, X - 0.5 * dt * k1[0], Y - 0.5 * dt * k1[1], h)
    k3 = psi_velocity(pp, X - 0.5 * dt * k2[0], Y - 0.5 * dt * k2[1], h)
    k4 = psi_velocity(pp, X - dt * k3[0], Y - dt * k3[1], h)
    Xb = X - dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]); Yb = Y - dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    qp = np.pad(q, 2, mode="reflect", reflect_type="odd")
    return bicubic_interpolate(qp, Xb + 2 * h, Yb + 2 * h, h, h, Nx + 4, Ny + 4)
