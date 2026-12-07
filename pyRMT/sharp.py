"""Building blocks of the sharp-interface time step shared by the drivers.

The jump conditions themselves are in pyRMT.iim; this module holds what the drivers repeated around
them: the smooth extension of solid fields beyond the solid, the stencil masks that select the cells
whose stencil lies in the solid, and the update of the relaxing branch in the reference configuration.
"""
import numpy as np

from pyRMT.functions import extrapolate_reference_map, advect_reference_map, advance_conformation

NL = 5                                  # layers of the extension band beyond the solid
SCHEME = "semilagrangian_cubic"         # transport scheme of the solid fields


def extend(fields, keep, h, layers=NL):
    """Smooth extension of cell fields from the cells in `keep` to `layers` layers around them.
    fields: list of 2-D arrays (processed in pairs); returns the extended fields in the same order."""
    pg = np.where(keep, -1.0, 1.0); out = []
    for k in range(0, len(fields), 2):
        a = fields[k]; b = fields[k + 1] if k + 1 < len(fields) else np.zeros_like(a)
        ea, eb = extrapolate_reference_map(a * keep, b * keep, pg, h, h, layers)
        out += [ea, eb]
    return out[:len(fields)]


def interior_mask(ins, corners=False):
    """Cells of `ins` whose 5-point stencil (corners=False) or 3x3 stencil (corners=True) lies in `ins`
    (periodic wrap at the box edges)."""
    g = ins & np.roll(ins, 1, 0) & np.roll(ins, -1, 0) & np.roll(ins, 1, 1) & np.roll(ins, -1, 1)
    if corners:
        for sj in (1, -1):
            for si in (1, -1):
                g &= np.roll(np.roll(ins, sj, 0), si, 1)
    return g


def gform_update(p11, p12, p22, X1o, X2o, X1, X2, uc, vc, Xg, Yg, dt, h, phi, tau, wc):
    """One step of the relaxing branch in the reference configuration (pyRMT.refconf): advect
    psi = log G (and log C^{-1} of the start of the step), relax exactly toward C^{-1}, extend from
    the cells whose 5-point stencil is solid, and return psi and the extended b_e = F G F^T.
    X1o, X2o: the reference map before this step's advection; X1, X2, phi: after it.
    Returns p11, p12, p22, (b11, b12, b22) extended, (b11, b12, b22) unextended."""
    from pyRMT import refconf as RC
    from pyRMT.viscoelastic import sym_exp, sym_log
    ins = phi <= 0; kp = interior_mask(ins, False)
    p11, p12, p22 = advance_conformation(p11, p12, p22, uc, vc, Xg, Yg, dt, h, h, phi, SCHEME, wc, NL)
    if np.isfinite(tau):
        lc = sym_log(*RC.cinv(X1o, X2o, h))
        lc = [advect_reference_map(c, uc, vc, Xg, Yg, dt, h, h, phi, SCHEME, wc) for c in lc]
        q11, q12, q22 = RC.relax(p11, p12, p22, sym_exp(*lc), RC.cinv(X1, X2, h), tau, dt)
        p11 = np.where(kp, q11, p11); p12 = np.where(kp, q12, p12); p22 = np.where(kp, q22, p22)
    p11, p12, p22 = extend([p11, p12, p22], kp, h)
    b11, b12, b22 = RC.finger(p11, p12, p22, X1, X2, h)
    braw = (b11, b12, b22)
    b11, b12, b22 = extend([b11, b12, b22], kp, h)
    return p11, p12, p22, (b11, b12, b22), braw


def interface_jumps(phi, S1, S2, S3, mu, h, bulk_mode="face", second=True):
    """Everything the sharp step needs from the solid stress (S1, S2, S3) = (sxx, sxy, syy), smoothly
    extended beyond the solid: the traction jumps, the bulk solid force on the faces, and the
    second-order jumps (None with second=False). Returns (J, (f_u, f_v), J2) for pyRMT.iim.sharp_step_per."""
    from pyRMT.iim import traction_jumps, bulk_solid_force_per, second_order_jumps
    J = traction_jumps(phi, S1, S2, S3, mu)
    fb = bulk_solid_force_per(phi, S1, S2, S3, h, h, mode=bulk_mode)
    if not second:
        return J, fb, None
    dsx = np.gradient(S1, h, axis=1) + np.gradient(S2, h, axis=0)
    dsy = np.gradient(S2, h, axis=1) + np.gradient(S3, h, axis=0)
    return J, fb, second_order_jumps(phi, J, dsx, dsy, mu=mu, h=h)
