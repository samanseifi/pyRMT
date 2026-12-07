#!/bin/bash
# Disc in plane shear, standard linear solid at a second Ca_eq = 0.2 (half radius, N = 192, as
# runs_shear_small.sh). Waits for the SLS lid runs (one job at a time on the shared machine).
cd "$(dirname "$0")/../.."
while pgrep -f "runs_shear_small.sh|runs_lid_sls.sh" > /dev/null; do sleep 120; done
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=2
r() { echo "[$(date +%H:%M)] $*"; nice -n 19 "$@" 2>&1 | grep -v -i warn; }
for wi in 0.1 0.3 1 3 10; do r python3 benchmarks/iim_disc_shear.py --small sls 0.2 $wi 192; done
echo "[$(date +%H:%M)] ALL DONE"
