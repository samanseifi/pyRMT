#!/bin/bash
# New examples of the sharp paper (2026-12-03): layered oscillatory shear (exact solution) and the
# (visco)elastic disc in plane shear. One job at a time, low priority; every run is cached.
cd "$(dirname "$0")/../.." || exit 1
export NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2
LOG=${LOG:-outputs/runs_new_examples.log}; mkdir -p outputs
r() { echo "[$(date +%H:%M)] $*" >> "$LOG"; nice -n 19 "$@" 2>&1 | grep -E "^shear|^layer|non-finite|Error|Traceback" >> "$LOG"; }
r python3 benchmarks/iim_layer_shear.py conv
r python3 benchmarks/iim_layer_shear.py sweep 128
for Ca in 0.2 0.1 0.4 0.05 0.3 0.6; do r python3 benchmarks/iim_disc_shear.py elastic $Ca 96; done
for N in 64 128; do r python3 benchmarks/iim_disc_shear.py elastic 0.2 $N; done
for Wi in 1 0.3 3 0.1 10; do r python3 benchmarks/iim_disc_shear.py sls 0.4 $Wi 96; done
echo "[$(date +%H:%M)] ALL DONE" >> "$LOG"
# confinement check (2026-12-04): half the radius, channel length 1, same resolution across the disc
for a in "elastic 0.2 192" "elastic 0.4 192" "sls 0.4 1 192"; do r python3 benchmarks/iim_disc_shear.py --small $a; done
