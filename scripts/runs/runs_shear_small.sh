#!/bin/bash
# Disc in plane shear with half the radius (R = 0.0625, channel 1 x 1, N = 192: 12 cells across the radius,
# confinement 2R/H = 0.125): the full sweep, to replace the R = 0.125 data in the paper's figure (wall
# offset 10-12% there, ~1.5% here). One run at a time, low priority. Existing points are cached.
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=2
r() { echo "[$(date +%H:%M)] $*"; nice -n 19 "$@" 2>&1 | grep -v -i warn; }
for ca in 0.05 0.1 0.2 0.3 0.4 0.6; do r python3 benchmarks/iim_disc_shear.py --small elastic $ca 192; done
for wi in 0.1 0.3 1 3 10; do r python3 benchmarks/iim_disc_shear.py --small sls 0.4 $wi 192; done
echo "[$(date +%H:%M)] ALL DONE"
