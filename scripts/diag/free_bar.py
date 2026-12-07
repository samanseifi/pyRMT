"""Free unstressed neo-Hookean bar in still fluid (the flag geometry without cylinder or inflow): any
motion is spurious. Ny = 82 (h = 0.005), nu = 1e-3. Explicit coupling: G = 20 (c_s h / nu = 22) grows
from round-off and diverges at t = 0.43. Usage: ... G t_end [dt_factor]; PYRMT_ELASTIC_IMP sets theta."""
import os, sys, time, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'benchmarks')); sys.path.insert(0, ROOT)
import numpy as np, iim_flag as F
G = float(sys.argv[1]); T = float(sys.argv[2]); F.CE = F.CE * (float(sys.argv[3]) if len(sys.argv) > 3 else 1.0)
F.inflow = lambda y, t: 0.0 * y; F.XCY = -5.0; F.X0F = 0.25
t0 = time.perf_counter(); h, fin = F.run(82, 'flag', G=G, t_end=T, log_every=10)
print(f"free bar G={G:g} c_s h/nu={np.sqrt(G) * 0.005 / 1e-3:.0f} theta={F.ELASTIC_IMP:g} alpha={F.SOLID_VISC:g} CE={F.CE:g}: reached t={h[-1, 0]:.3f} "
      f"max speed {np.hypot(fin['u'], fin['v']).max():.2e} [{time.perf_counter() - t0:.0f}s]", flush=True)
