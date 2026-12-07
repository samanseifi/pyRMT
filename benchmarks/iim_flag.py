"""Elastic flag behind a rigid cylinder in a channel (Turek-Hron geometry), sharp interface.

Channel height H = 0.41, cylinder of diameter D = 0.1 centred at (0.2, 0.2), parabolic inflow of mean
velocity Ubar = 1 (Re = Ubar D / nu = 100 with nu = 1e-3, rho = 1), as in Schafer & Turek (1996) 2D-2
and Turek & Hron (2006). Elastic bar of length 0.35 and thickness 0.02 behind the cylinder, tip
point A = (0.6, 0.2). Here the bar is an incompressible neo-Hookean solid of the fluid's density and
viscosity ("soft flag": shear modulus G, default 20, instead of the stiff compressible bars of
FSI2/FSI3), so the explicit elastic step stays affordable.

Discretisation:
  * channel periodic in x, no-slip walls in y (pyRMT.iim.sharp_step_per, bc = "channel"): direct solves
  * inflow/outflow by a fringe region at the end of the domain (Nordstrom et al. 1999), where the
    velocity relaxes exactly toward the inflow profile (ramped in time over t_r = 2, Turek-Hron);
  * rigid cylinder by direct forcing (intermediate velocity zero on faces inside the cylinder);
  * the body is the cylinder and the bar together (smooth fillet at the junction): one interface,
    nothing hidden inside the cylinder. The reference map is held at its reference value inside the
    cylinder, which clamps the bar, and the velocity there is set to zero (direct forcing). The free
    end has rounded corners (radius RC_TIP): the jump conditions assume a smooth interface;
  * momentum advection: explicit central differences in divergence form.
Force on the cylinder: the momentum removed by the direct forcing per unit time (drag and lift
coefficients C = 2 F / (rho Ubar^2 D)). The bar's share of the force is not included.

Usage: python benchmarks/iim_flag.py cylinder <Ny> [t_end]      (Schafer-Turek 2D-2 check)
       python benchmarks/iim_flag.py flag <Ny> [t_end] [G]
"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from pyRMT.functions import extrapolate_reference_map, advect_reference_map, smoothed_heaviside
from pyRMT.iim import traction_jumps, sharp_step_per, bulk_solid_force_per, second_order_jumps, solid_side_velocity
from pyRMT import refconf as RC
import pyRMT.iim as I
from pyRMT.sharp import extend as _extend, interior_mask as _nb, NL, SCHEME

H, XCY, YCY, RCY, UBAR, NU, RHO = 0.41, 0.2, 0.2, 0.05, 1.0, 1e-3, 1.0
LX, LF, LAM, TR = 1.6, 0.3, 60.0, 2.0          # domain length, fringe length, fringe rate, inflow ramp
X0F, X1F, Y0F, Y1F, RC_TIP = XCY, 0.6, 0.19, 0.21, 0.01
OUT = os.path.join(ROOT, "outputs", "iim_flag")
ELASTIC_IMP = float(os.environ.get("PYRMT_ELASTIC_IMP", "0"))   # theta of the semi-implicit elastic step (0 = off)
SOLID_VISC = float(os.environ.get("PYRMT_SOLID_VISC", "0"))     # alpha of the artificial solid viscosity (0 = off)


def inflow(y, t):
    r = 0.5 * (1.0 - np.cos(np.pi * t / TR)) if t < TR else 1.0
    return 1.5 * UBAR * 4.0 * y * (H - y) / H ** 2 * r


KINK = True        # kink-aware transport velocity (pyRMT.iim.solid_side_velocity)
CE = 0.25          # elastic step factor: dt <= CE h / c_s
KJ = 0.02           # rounding of the junction between cylinder and bar (smooth minimum)


def flag_phi(a, b):
    """Level set of the body = rigid cylinder + elastic bar in reference coordinates (< 0 inside):
    smooth minimum of the cylinder and the bar (rounded box), so the junction is a smooth fillet and
    no part of the bar's boundary lies hidden inside the cylinder."""
    pb = bar_phi(a, b); pc = np.hypot(a - XCY, b - YCY) - RCY
    hh = np.clip(0.5 + 0.5 * (pc - pb) / KJ, 0.0, 1.0)
    return pc * (1 - hh) + pb * hh - KJ * hh * (1 - hh)


def bar_phi(a, b):
    """Signed distance of the bar (rounded box) in reference coordinates; < 0 inside."""
    cx, cy = 0.5 * (X0F + X1F), 0.5 * (Y0F + Y1F); bx, by = 0.5 * (X1F - X0F), 0.5 * (Y1F - Y0F)
    qx = np.abs(a - cx) - bx + RC_TIP; qy = np.abs(b - cy) - by + RC_TIP
    return np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0) - RC_TIP


def advect_channel(u, v, h):
    """-(div(u u)) on the MAC faces of the channel (periodic x; no-slip walls at y = 0, H).
    u[j, i] at (i h, (j + 1/2) h); v[j, i] at ((i + 1/2) h, j h), v[0] = 0 (wall)."""
    Ny, Nx = u.shape
    uc = 0.5 * (u + np.roll(u, -1, 1))                                   # cell centres
    vup = np.vstack([v[1:], np.zeros((1, Nx))]); vc = 0.5 * (v + vup)
    uk = np.zeros((Ny + 1, Nx)); uk[1:-1] = 0.5 * (u[:-1] + u[1:])        # corners (i h, j h)
    vf = np.vstack([v, np.zeros((1, Nx))]); vk = 0.5 * (vf + np.roll(vf, 1, 1))
    F = uk * vk                                                          # uv at corners, 0 on walls
    au = -((uc ** 2 - np.roll(uc, 1, 1) ** 2) / h + (F[1:] - F[:-1]) / h)
    av = np.zeros_like(v)
    av[1:] = -((np.roll(F, -1, 1)[1:-1] - F[1:-1]) / h + (vc[1:] ** 2 - vc[:-1] ** 2) / h)
    return au, av


def run(Ny, mode="flag", G=4.0, t_end=8.0, cfl=0.3, log_every=0.5):
    h = H / Ny; Nx = int(round(LX / h))
    xc = (np.arange(Nx) + 0.5) * h; yc = (np.arange(Ny) + 0.5) * h; Xc, Yc = np.meshgrid(xc, yc)
    Xg, Yg = np.meshgrid(np.arange(Nx) * h, np.arange(Ny) * h)
    xu, yu = np.meshgrid(np.arange(Nx) * h, yc); xv, yv = np.meshgrid(xc, np.arange(Ny) * h)
    cyl_u = np.hypot(xu - XCY, yu - YCY) <= RCY; cyl_v = np.hypot(xv - XCY, yv - YCY) <= RCY
    cyl_c = np.hypot(Xc - XCY, Yc - YCY) <= RCY                           # cells held at the reference map
    lam_u = LAM * np.clip(np.sin(0.5 * np.pi * np.clip((xu - (LX - LF)) / (0.5 * LF), 0, 1)) ** 2, 0, 1)
    lam_v = LAM * np.clip(np.sin(0.5 * np.pi * np.clip((xv - (LX - LF)) / (0.5 * LF), 0, 1)) ** 2, 0, 1)
    u = np.zeros((Ny, Nx)); v = np.zeros((Ny, Nx)); zero = np.zeros((Ny, Nx))
    flag = mode == "flag"
    if flag:
        phi = flag_phi(Xc, Yc); sm = (phi <= 0).astype(float)
        X1, X2 = extrapolate_reference_map(Xc * sm, Yc * sm, phi, h, h, NL)
        cs = np.sqrt(G / RHO)
    else:
        cs = 0.0
    umax = 1.5 * UBAR
    dt = min(cfl * h / umax, CE * h / cs if cs > 0 else 1e9, 0.4 * h * h / NU)
    n = int(np.ceil(t_end / dt - 1e-9)); dt = t_end / n
    Gp = (zero.copy(), zero.copy()); wc = 4.0 * h; Jm = J2 = None; hist = []; nxt = log_every
    tipx = np.array([X1F, 0.5 * (Y0F + Y1F)]); t0 = time.perf_counter()
    for k in range(n):
        t1 = (k + 1) * dt
        if flag:
            uc = 0.5 * (u + np.roll(u, -1, 1)); vw = np.vstack([v, np.zeros((1, Nx))]); vc = 0.5 * (vw[:-1] + vw[1:])
            phi = flag_phi(X1, X2); sm = (phi <= 0).astype(float)
            if Jm is not None and KINK:
                uc, vc = solid_side_velocity(np.hstack([u, u[:, :1]]), vw, phi, Jm, h, J2=J2)
            X1 = advect_reference_map(X1, uc, vc, Xg, Yg, dt, h, h, phi, SCHEME, wc) * sm
            X2 = advect_reference_map(X2, uc, vc, Xg, Yg, dt, h, h, phi, SCHEME, wc) * sm
            X1, X2 = extrapolate_reference_map(X1, X2, phi, h, h, NL)
            X1 = np.where(cyl_c, Xc, X1); X2 = np.where(cyl_c, Yc, X2)       # the cylinder is rigid: clamp
            phi = flag_phi(X1, X2); ins = phi <= 0; near = phi < (NL - 1) * h; kp = _nb(ins, False)
            f11, f12, f22 = RC.finger(zero, zero, zero, X1, X2, h); trf = 0.5 * (f11 + f22)
            s1, s2, s3 = G * (f11 - trf), G * f12, G * (f22 - trf)
            if SOLID_VISC > 0:            # artificial solid viscosity eta = alpha rho c_s h (Rycroft et al. 2020)
                from pyRMT.mac import cell_velocity_gradient
                L11, L12, L21, L22 = cell_velocity_gradient(u, v, h, h, periodic=True)
                eta = SOLID_VISC * RHO * cs * h
                s1 = s1 + eta * (L11 - L22); s2 = s2 + eta * (L12 + L21); s3 = s3 + eta * (L22 - L11)
            S1, S2, S3 = (np.where(near, a, 0.0) for a in _extend([s1, s2, s3], kp, h))
            Jm = traction_jumps(phi, S1, S2, S3, RHO * NU)
            fb = bulk_solid_force_per(phi, S1, S2, S3, h, h, mode="face")
            dsx = np.gradient(S1, h, axis=1) + np.gradient(S2, h, axis=0)
            dsy = np.gradient(S2, h, axis=1) + np.gradient(S3, h, axis=0)
            J2 = second_order_jumps(phi, Jm, dsx, dsy, mu=RHO * NU, h=h)
        else:
            phi = np.ones((Ny, Nx)); Jm = dict(ux=zero, uy=zero, vx=zero, vy=zero, jp=zero); fb = (None, None); J2 = None
        au, av = advect_channel(u, v, h)
        ua = u + dt * au; va = v + dt * av; va[0] = 0.0
        e = np.exp(-dt * lam_u); ua = inflow(yu, t1) + (ua - inflow(yu, t1)) * e        # fringe: relax to the
        va = va * np.exp(-dt * lam_v)                                                  # inflow profile
        kw = dict(f_u=fb[0], f_v=fb[1], J2=J2, bc="channel", U_lid=0.0, conserve=False, zero_faces=(cyl_u, cyl_v))
        if ELASTIC_IMP > 0 and flag:          # semi-implicit elastic step (pyRMT.iim.sharp_step_per)
            kw.update(nu_imp=ELASTIC_IMP * dt * G / RHO, uv_prev=(u.copy(), v.copy()))
        if k == 0:
            for _ in range(3):
                _, _, _, Gp = sharp_step_per(ua, va, h, h, dt, NU, RHO, None, None, phi, Jm, G_old=Gp, **kw)
        un, vn, p, Gp = sharp_step_per(ua, va, h, h, dt, NU, RHO, None, None, phi, Jm, G_old=Gp, **kw)
        u, v = un, vn; v[0] = 0.0
        if not np.all(np.isfinite(u)):
            print(f"  [{mode} Ny={Ny}: non-finite at t={t1:.4f}]", flush=True); break
        # force on the cylinder = momentum removed by the direct forcing per unit time
        Fx = RHO * I.ZERO_FORCE[0] * h * h / dt; Fy = RHO * I.ZERO_FORCE[1] * h * h / dt
        row = [t1, Fx, Fy]
        if flag:
            # tip point A followed as a material point: solve xi(x) = A_ref by Newton (bilinear xi)
            for _ in range(3):
                i = int(np.clip(tipx[0] / h - 0.5, 0, Nx - 2)); j = int(np.clip(tipx[1] / h - 0.5, 0, Ny - 2))
                fx_ = tipx[0] / h - 0.5 - i; fy_ = tipx[1] / h - 0.5 - j
                bil = lambda q: (q[j, i] * (1 - fx_) * (1 - fy_) + q[j, i + 1] * fx_ * (1 - fy_) + q[j + 1, i] * (1 - fx_) * fy_ + q[j + 1, i + 1] * fx_ * fy_)
                g11 = ((X1[j, i + 1] - X1[j, i]) * (1 - fy_) + (X1[j + 1, i + 1] - X1[j + 1, i]) * fy_) / h
                g12 = ((X1[j + 1, i] - X1[j, i]) * (1 - fx_) + (X1[j + 1, i + 1] - X1[j, i + 1]) * fx_) / h
                g21 = ((X2[j, i + 1] - X2[j, i]) * (1 - fy_) + (X2[j + 1, i + 1] - X2[j + 1, i]) * fy_) / h
                g22 = ((X2[j + 1, i] - X2[j, i]) * (1 - fx_) + (X2[j + 1, i + 1] - X2[j, i + 1]) * fx_) / h
                r1 = bil(X1) - X1F; r2 = bil(X2) - 0.5 * (Y0F + Y1F); det = g11 * g22 - g12 * g21
                if not np.isfinite(det) or abs(det) < 1e-6: break
                tipx = tipx - np.array([(g22 * r1 - g12 * r2) / det, (-g21 * r1 + g11 * r2) / det])
            w = 1.0 - smoothed_heaviside(phi, 1.5 * h)
            row += [tipx[0] - X1F, tipx[1] - 0.5 * (Y0F + Y1F), w.sum() * h * h]
        hist.append(row)
        if t1 >= nxt - 1e-12:
            extra = f"  tip ({row[3]:+.4f},{row[4]:+.4f})" if flag else ""
            print(f"  {mode} Ny={Ny} t={t1:.2f}  Fx {Fx:.4f} Fy {Fy:+.4f}{extra}  [{time.perf_counter() - t0:.0f}s]", flush=True); nxt += log_every
    return np.array(hist), dict(u=u, v=v, p=p, phi=phi if flag else None, X1=X1 if flag else None, X2=X2 if flag else None, h=h)


if __name__ == "__main__":
    mode, Ny = sys.argv[1], int(sys.argv[2]); T = float(sys.argv[3]) if len(sys.argv) > 3 else 8.0
    G = float(sys.argv[4]) if len(sys.argv) > 4 else 4.0
    os.makedirs(OUT, exist_ok=True)
    hist, fin = run(Ny, mode, G=G, t_end=T)
    tag = f"{mode}_Ny{Ny}_t{T:g}" + (f"_G{G:g}" if mode == "flag" else "")
    np.save(os.path.join(OUT, tag + ".npy"), hist); np.savez(os.path.join(OUT, tag + "_final.npz"), **{k: v for k, v in fin.items() if v is not None})
    print("saved", tag)
