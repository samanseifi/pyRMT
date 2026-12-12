#!/bin/bash
# Lid reruns after the edge fix of the cubic transport (2026-11-29). One job at a time, low priority.
cd "$(dirname "$0")/.." || exit 1
export NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2
LOG=${LOG:-outputs/reruns_edgefix.log}
r() { echo "[$(date +%H:%M)] $*" >> "$LOG"; nice -n 19 "$@" 2>&1 | grep -v -i warn | tail -2 >> "$LOG"; }
r python3 benchmarks/iim_lid_disc.py 128 4 sharp 50
r python3 benchmarks/iim_lid_disc.py 128 1 sharp 24
for f in 8 4 2 1 0.5; do r python3 benchmarks/iim_lid_disc.py 96 $f sharp 1.5; done
r python3 benchmarks/iim_lid_disc.py 192 4 sharp 50
r python3 benchmarks/iim_lid_snapshots.py 192 outputs/lid_snapshots_edgefix.png
echo "[$(date +%H:%M)] ALL DONE" >> "$LOG"
