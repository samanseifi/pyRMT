#!/bin/bash
# Reruns for the reference-configuration (G-form) relaxing branch, adopted 2026-11-28.
# One job at a time, low priority (shared machine). Resumable: every run is cached.
cd "$(dirname "$0")/.." || exit 1
export NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2
LOG=${LOG:-outputs/reruns_gform.log}; mkdir -p outputs
r() { echo "[$(date +%H:%M)] $*" >> "$LOG"; nice -n 19 "$@" 2>&1 | grep -v -i warn | tail -2 >> "$LOG"; }
r python3 benchmarks/iim_lid_disc.py 128 4 sharp
for N in 32 64 128 256; do r python3 -c "import sys; sys.path.insert(0,'benchmarks'); import iim_vortex_disc as V; d=V.cached('sharp',$N,model='gform'); print('vortex gform N=$N KE',float(d['KE']))"; done
for N in 32 64 128; do r python3 -c "import sys; sys.path.insert(0,'benchmarks'); import iim_vortex_disc as V; d=V.cached('sharp',$N,model='gform',tau=0.25); print('vortex gform tau0.25 N=$N KE',float(d['KE']))"; done
for f in 8 4 2 1 0.5; do r python3 benchmarks/iim_lid_disc.py 96 $f sharp 1.5; done
r python3 benchmarks/iim_lid_disc.py 192 4 sharp
r python3 benchmarks/iim_lid_snapshots.py 192 outputs/lid_snapshots_gform.png
r python3 -c "import sys; sys.path.insert(0,'benchmarks'); import iim_vortex_disc as V; d=V.cached('sharp',512,model='gform'); print('vortex gform N=512 KE',float(d['KE']))"
echo "[$(date +%H:%M)] ALL DONE" >> "$LOG"
# P1 viscosity contrast: eta_s = 10 mu_f convergence (appended 2026-11-28)
for N in 32 64 128 256; do r python3 -c "import sys; sys.path.insert(0,'benchmarks'); import iim_vortex_disc as V; d=V.cached('sharp',$N,model='gform',eta_s=0.1); print('vortex eta0.1 N=$N KE',float(d['KE']))"; done
echo "[$(date +%H:%M)] P1 DONE" >> "$LOG"
