#!/bin/bash
# Soft disc in the lid-driven cavity as a standard linear solid: mu_s = G = 0.05 (total modulus 0.1, as the
# paper's elastic disc), N = 128, t <= 24. Limits: tau -> inf must reproduce the elastic disc of modulus
# 0.1 (the paper's run); tau -> 0 the elastic disc of modulus 0.05 (equilibrium branch only).
# Waits for the half-radius shear sweep to finish (one job at a time on the shared machine).
cd "$(dirname "$0")/../.."
while pgrep -f runs_shear_small.sh > /dev/null; do sleep 120; done
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=2
r() { echo "[$(date +%H:%M)] $*"; nice -n 19 "$@" 2>&1 | grep -v -i warn | tail -2; }
for sls in "0.05,0.05,inf" "0.05,0,inf" "0.05,0.05,10" "0.05,0.05,3" "0.05,0.05,1" "0.05,0.05,0.3"; do
  echo "[$(date +%H:%M)] PYRMT_LID_SLS=$sls"; PYRMT_LID_SLS=$sls r python3 benchmarks/iim_lid_disc.py 128 4 sharp 24
done
echo "[$(date +%H:%M)] ALL DONE"
