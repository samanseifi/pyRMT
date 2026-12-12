"""Area of the solid in the lid case from snapshots saved by lid_area_snaps.py, three ways:
polygon of the outline phi0(xi) = 0 on the grid (reference measure), the same on a 4x cubic refinement
of xi (NOT reliable when the interface is within about three cells of the lid), and the smoothed
indicator used in the drivers. The first and the third agree to about 0.05%."""
import sys, numpy as np, contourpy
from scipy import ndimage as ndi
X0, Y0, R = 0.6, 0.5, 0.2

def poly_area(phi, h):
    g = contourpy.contour_generator(z=phi); tot = 0.0
    for ln in g.lines(0.0):
        x, y = ln[:, 0], ln[:, 1]; tot += 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return tot * h * h

def smoothed(phi, h, eps=1.5):
    e = eps * h; H = np.where(phi < -e, 0.0, np.where(phi > e, 1.0, 0.5 * (1 + phi / e + np.sin(np.pi * phi / e) / np.pi)))
    return (1.0 - H).sum() * h * h

for fn in sys.argv[1:]:
    d = np.load(fn); N = d['phi'].shape[1]; h = 1.0 / N; rows = []
    for t, phi, X1, X2 in zip(d['t'], d['phi'], d['X1'], d['X2']):
        k = 4
        near = np.abs(phi) < 2.5 * h
        # fine outline: xi refined by cubic interpolation, phi0 evaluated on the fine grid (only meaningful in the band)
        F1 = ndi.zoom(X1, k, order=3, mode='nearest', grid_mode=True); F2 = ndi.zoom(X2, k, order=3, mode='nearest', grid_mode=True)
        pc = ndi.zoom(phi, k, order=1, mode='nearest', grid_mode=True)
        pf = np.where(np.abs(pc) < 2.0 * h, np.hypot(F1 - X0, F2 - Y0) - R, pc)
        ins = phi <= 0; jtop = np.where(ins.any(axis=1))[0].max(); col = np.argmin(phi[jtop]); a, b = phi[jtop, col], phi[min(jtop + 1, N - 1), col]
        gap = (1.0 - (jtop + 0.5 + (a / (a - b) if b > a else 0.5)) * h) / h
        rows.append((t, poly_area(phi, h), poly_area(pf, h / k), smoothed(phi, h), gap))
    r = np.array(rows); print(fn.split('/')[-1], ' pi R^2 = %.6f' % (np.pi * R * R))
    print('    t    gap/h   coarse outline   fine outline   smoothed indicator   (change from first snapshot, %)')
    for q in r:
        print('  %4.2f  %5.1f   %+8.3f         %+8.3f       %+8.3f' % (q[0], q[4], 100 * (q[1] / r[0, 1] - 1), 100 * (q[2] / r[0, 2] - 1), 100 * (q[3] / r[0, 3] - 1)))
    print('  start areas: coarse %.6f fine %.6f smoothed %.6f' % tuple(r[0, 1:4]))
