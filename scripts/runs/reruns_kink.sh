#!/bin/bash
# Reruns of every example of the sharp paper with the kink-aware transport velocity
# (pyRMT.iim.solid_side_velocity, PYRMT_XI_VELOCITY=kink, the default since 2026-12-02). Results are cached under
# separate names (suffix _kink), so the grid-velocity results stay untouched.
# One job at a time, low priority (shared machine). Resumable: every run is cached.
cd "$(dirname "$0")/../.." || exit 1
export NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2 PYRMT_XI_VELOCITY=kink
LOG=${LOG:-outputs/reruns_kink.log}; mkdir -p outputs
r() { echo "[$(date +%H:%M)] $*" >> "$LOG"; nice -n 19 "$@" 2>&1 | grep -v -i warn | tail -2 >> "$LOG"; }
vx() { r python3 -c "import sys; sys.path.insert(0,'benchmarks'); import iim_vortex_disc as V; d=V.cached('sharp',$1,model='gform'$2); print('vortex kink N=$1 $2 KE',float(d['KE']))"; }
r python3 benchmarks/iim_lid_disc.py 128 4 sharp 50
for N in 32 64 128 256; do vx $N; done
r python3 benchmarks/iim_tg_cases.py neo 128
r python3 benchmarks/iim_tg_cases.py sls 128 1 gform
r python3 benchmarks/iim_tg_cases.py sls 128 0.25 gform
r python3 benchmarks/iim_tg_cases.py jain_rm 128
for f in 8 4 2 1 0.5; do r python3 benchmarks/iim_lid_disc.py 96 $f sharp 1.5; done
r python3 benchmarks/iim_lid_disc.py 128 1 sharp 24
for N in 32 64 128; do vx $N ",tau=0.25"; done
r python3 benchmarks/iim_tg_cases.py jain_rm 64
r python3 benchmarks/iim_lid_disc.py 192 4 sharp 50
r python3 scripts/paper/iim_lid_snapshots.py 192 outputs/lid_snapshots_kink.png
r python3 benchmarks/iim_tg_cases.py jain_rm 256
vx 512
echo "[$(date +%H:%M)] ALL DONE" >> "$LOG"
# appended 2026-12-02: low-viscosity relaxing disc, and the transported-b_e runs the paper compares with
r python3 benchmarks/iim_tg_cases.py jain_sls 128 1 gform
r python3 benchmarks/iim_tg_cases.py sls 128 1 conf
r python3 benchmarks/iim_tg_cases.py sls 128 0.25 conf
