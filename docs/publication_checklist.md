# Publication checklist (sharp-interface RMT paper)

Target: JCP; fallback Computers & Fluids. Started 2026-11-28. Each item is closed with the
evidence (script, numbers, commit) that closes it.

## Tier 1 (needed for either journal)

| # | item | status |
|---|---|---|
| 1 | Conformation-stress instability at mu_f = 1e-3 (Jain disc-in-TG) | **resolved** (G-form adopted 2026-11-28; reruns of lid/vortex/temporal running) |
| 2 | Area loss under strong stretching (0.75% at N = 128, SLS / neo-Hookean in TG) | **resolved** 2026-12-02: kink-aware transport velocity adopted (default in the drivers), every example rerun, paper updated. Left: +0.4% / +0.2% on the lid (N = 128 / 192), cause not identified |
| 3 | Quantitative viscoelastic validation (disc in shear: D(Ca) vs Gao & Hu, SLS D(Wi) limits) | open |
| 4 | Derivation appendix (second-order jumps with bulk force; 2D correction formulas) | **resolved** 2026-11-28 |
| 5 | Timings on an idle machine (cost per step vs N, cut-cell share, step-size gain) | open |
| 6 | Reproducibility: merge feat/rm-iim, tag release, archive code + data | open |
| 7 | Literature check 2024-26 (citations of Kamrin 2012, Rycroft 2020) | **resolved** 2026-11-28 |

## Tier 2 (for JCP)

| # | item | status |
|---|---|---|
| 8 | Second-order time integration | open |
| 9 | Several bodies without contact (two-crossing stencil) | open |
| 10 | Stability / energy argument for the coupled sharp step | open |
| 11 | A harder demonstration case | open |

## Requested 2026-11-28 (second round)

| # | item | status |
|---|---|---|
| R1 | Abstract: method and high-level achievements only, no comparisons | **resolved** |
| R2 | Remove DOIs from the references | **resolved** (doi/url fields stripped from refs.bib; 0 in PDF) |
| R3 | Remove the boundary-condition contradiction (momentum step written as if periodic only) | **resolved** |
| R4 | Less over-explanation | in progress (neo-Hookean, Jain, constitutive sections rewritten shorter; convergence section after N=512) |
| R5 | Figure 4: one more grid (N = 512) | **resolved**: G-form N = 32-512; finest pair shows the first-order time floor (dt ~ dx) |
| R6 | More examples (sharp corners, flapping filament, ...) | plan proposed; ring in shear deferred to contact (near-wall contact) |

## Requested 2026-11-28 (third round): property contrasts

| # | item | status |
|---|---|---|
| P1 | Viscosity contrast (solid viscosity eta_s != mu_f), keeping the direct solves | open: lagged coupling unstable on fine grids; needs the augmented IIM (implicit kink via interface GMRES + FFT solves) |
| P2 | Density contrast (rho_s != rho_f), keeping the direct solves | design below; after P1 |

Design P1 (viscosity). Write the stress on each side as 2 mu0 D + sigma_extra, with mu0 = max(mu_f, eta_s)
in the implicit Helmholtz solve (constant coefficient, direct transform) and the remainders
2(eta_s - mu0) D (solid) and 2(mu_f - mu0) D (fluid) explicit. For constant coefficients the split
(implicit mu0, explicit mu - mu0, mu0 >= max mu) is unconditionally stable. The remainders enter
exactly like the solid stress: bulk divergence on each side, and their jump [sigma_extra] n in the
traction jumps (generalizing sigma_s -> sigma_s + sigma_extra^- - sigma_extra^+). D on each side is taken
from cells whose stencil stays on that side and extended across (as for the solid stress), since
grad u jumps at the interface. Tests: lid/vortex runs with eta_s/mu_f = 1 reproduce the current
results; convergence with eta_s/mu_f = 10; energy dissipation consistent.

Design P2 (density). Projection div((1/rho) grad p) = div u*/dt with the Dodd-Ferrante (2014)
splitting (1/rho) grad p ~ (1/rho0) grad p^{n+1} + (1/rho - 1/rho0) grad p_hat, p_hat = 2p^n - p^{n-1},
rho0 = min rho: the Poisson operator stays constant-coefficient. Jump conditions change: [p] is
unchanged (traction), but the derivative jumps follow from continuity of the material
acceleration, (1/rho)(-grad p + mu Lap u + f) continuous, instead of [grad p] = mu[Lap u] - [f].
Viscous term: nu = mu/rho jumps -> same constant-plus-explicit split as P1. Gravity as a body force.
Validation: a heavy (nearly rigid) disc settling in a closed channel, against the 2D sedimentation
benchmark (Glowinski et al. 2001; Wan & Turek 2006): terminal velocity and trajectory.

## Resolved

- **#4 Derivation appendix** (2026-11-28). paper/main.tex Appendix A (first- and second-derivative
  jumps with the bulk force, including n.Lap u = -d_s omega and the interface-frame identities) and
  Appendix B (corrected Laplacian, face pressure gradient and cut-cell divergence formulas). Each
  formula checked against pyRMT/iim.py (laplacian_jump_correction, _pressure_face_jumps_per,
  divergence_jump_correction_per, second_order_jumps).

- **#7 Literature check** (2026-11-28). Semantic Scholar citers of Kamrin 2012 (107) and Rycroft 2020
  (48), 2023+, plus web/arXiv search. No prior work imposes a reference-map solid traction through
  IIM jump conditions; no log-conformation viscoelastic solid in Eulerian FSI; every RMT extension
  found is linear or a PDE. All three claims stand, claim 1 worded as "imposed through
  immersed-interface jump conditions" (not merely "sharp": KRN 2012 ghost-fluid, Prajapati 2025
  geometric VOF). Added (Crossref/arXiv verified): Nishiguchi 2024 C&F, Qiao-Riaz-Balaras 2026 PoF,
  Lara & Kamrin 2025 CMAME, Sun & Rycroft 2025 JCP, Prajapati 2025, Millet & Liberge 2026,
  Blomquist 2025, Aznaran 2026 (arXiv). Limits: no Google Scholar access; abstracts only for paywalled hits.

- **#1 Conformation instability** (2026-11-28). User chose to adopt the reference-configuration form
  throughout. Paper: constitutive section rewritten (b_e = F G F^T, eq. for G, exact second-order
  SPD update); verification table recomputed with the new update (diag/gform_constitutive.py);
  stretching-step text, velocity-gradient paragraph and algorithm updated; SLS section shows the
  low-viscosity case (G-form to t=1, transported b_e diverges at t=0.30). Code d584ca0.

## Log

- 2026-11-28, #1: benchmarks/diag/conf_instability.py (N = 64, Jain case, t <= 0.4). Interior psi agrees
  with log(FF^T) to ~1e-2; in the outer ~3 solid cells it departs at once (5e-2 by t = 0.05, O(1) by
  0.18) and grid-scale velocity grows next to the interface. Variants: stretch all solid cells (L
  across the kink) blows up sooner (t = 0.29); 5-point interior rule delays it (t = 0.68); passive psi
  with reference-map stress is stable but psi itself drifts in the band; solid-side continuation with
  the previous step's jump (kinkL) closes a feedback loop and blows up at t = 0.07. Cause: the stretch
  step near the interface integrates a velocity gradient corrupted by the kink. Candidate fix extU:
  velocity gradient of the solid velocity extended by least squares; stable to t = 0.4, running to t = 1.

- 2026-11-28, #1 fix: reference-configuration form of the relaxing branch, b_e = F G F^T,
  DG/Dt = -(G - grad(xi) grad(xi)^T)/tau (exact rewrite of UCM; no velocity gradient anywhere).
  log G advected passively; exact-exponential update with C^{-1} linear over the step (weights >= 0,
  sum 1 => SPD for any dt/tau); C^{-1} at the step start carried as log C^{-1}.
  benchmarks/diag/gform_constitutive.py: step strain and startup sxy exact to round-off; N1 and planar
  extension second order (1.6e-3/4.0e-4/9.9e-5; 4.2e-4/1.0e-4/2.6e-5). iim_tg_cases.py branch "gform":
  tau=inf reproduces the reference-map run (KE to 2e-6); SLS TG peaks 0.1078/0.0839 vs 0.1080/0.0839
  (log-conformation). Low-viscosity SLS (mu_f=1e-3, mu_s=G=0.5, tau=1, N=128): G-form runs to t=1,
  log-conformation blows up at t=0.30. Remaining limit: a Maxwell FLUID (mu_s=0) at mu_f=1e-3 still
  fails at N=128 (t=0.48) -- the F-folding limit of any F-based form; outside the viscoelastic-solid scope.

- 2026-11-28, G-form reruns done: lid N=128/192 to Casquero 1.23e-3 / 8.7e-4 (transported b_e had
  5.4e-4 / 3.3e-4); area -0.06%, J [0.92,1.06]. Vortex N=32-512 (gform): KE time-L2 orders 2.0/2.1/2.1;
  velocity 1.8/1.4/1.5, pressure off cut cells 3.3/1.8/0.9 (finest pair at the dt~dx time floor).
  tau=0.25 N=32-128: velocity 1.9, bulk 2.3, pressure bulk 2.9, KE 2.1. Temporal N=96: 1.3/1.0/1.0.

- 2026-11-29, P1 diagnosis (eta_s = 10 mu_f, vortex case): without the interface traction of the
  viscosity jump the run is stable (but inconsistent); with it, any lagged form fails on fine grids.
  Exact jump written with the solid strain and divided by mu_f: lag gain (eta_s-mu_f)/mu_f = 9,
  diverges on all grids. Written with the fluid strain and divided by mu0 = eta_s: gain 0.9, stable at
  N = 32, 64, diverges at N = 128 (step 229); Picard sub-iterations (4) diverge sooner (step 37), i.e.
  the fixed point is not contractive for grid-scale interface modes. Conclusion: the viscosity jump must
  be coupled implicitly. Route: augmented IIM (Li & Ito) -- unknown kink along the interface solved
  by GMRES, each iteration one direct transform solve. Code kept behind eta_s (experimental);
  eta_s = mu_f reproduces the reference runs bit for bit.

- 2026-11-29, #3a energy budget (Jain disc, jain_rm, dissipation mu int|grad u|^2 now in the history):
  KE + W + accumulated dissipation within 1.3% of E0 over t <= 1 on N = 128, 256 (37-39% dissipated);
  residual negative (numerical dissipation), halving with dx during the first oscillation
  (-0.31% / -0.17% at t = 0.1), ~1% later; N = 64 +15% is the cut-cell dissipation measurement.
  Added to the Jain section. RESOLVED.

- 2026-11-29, #3b/#3c set-up. Casquero Fig. 2(d) elastic energy (256/512 agree; peak 0.00742 at t=4.8)
  and Fig. 5(a) ring inclination (512/1024 agree; min 7.3 deg at t=0.049, steady 10.0 deg) extracted.
  Lid driver records the elastic energy; runs to t=50 at N=128, 192 in progress. Channel solvers
  (periodic x, moving no-slip walls y; residuals <= 4e-13) and benchmarks/iim_ring_shear.py: 32 rows
  lose the ring (1 cell from the wall); 64 rows match Casquero's early transient (31.7 vs 31.5 deg at
  t=0.01). Cost: explicit elastic step (c_s = 4.5): 64 rows to t=0.15 ~3.5 h, 96 rows ~11 h (queued).

- 2026-11-29, #3b RESOLVED: lid to t=50 (G-form) N=128/192: elastic-energy peak 0.00732/0.00734 at t=4.8
  vs Casquero 0.00741; rms |W - W_Casquero| over 0<=t<=50 0.3%/0.2% of the peak; trajectory over t<=50
  7.2e-4/5.9e-4 from Casquero; final centroid (0.543, 0.722). Figure lid_energy.png in the lid section.

- 2026-11-29, #3c ring in shear: BLOCKED by a near-wall limit. Early transient matches Casquero
  (31.7 vs 31.5 deg at t=0.01, 64 rows), but the ring's vertical extent grows as it tilts and the gap to
  the moving walls falls from 2 cells to 1 cell by t~0.0148 (64 rows); the run then blows up within a
  few steps (96 rows: starts 3 cells away, fails at t=0.019). Casquero's geometry leaves 0.00005 (3% of
  Ly) between ring and wall. Options: (a) fix the near-wall treatment (likely the extension band and
  one-sided gradients truncated at the wall when the interface is within a cell of it), (b) run at 256
  rows (8 cells; days with the explicit elastic step), (c) drop the case.

- 2026-11-29, near-wall diagnosis (benchmarks/diag/near_wall.py; disc in the sheared channel):
  fails whenever the interface comes within ONE cell of a moving wall, on any grid (32, 64 rows), and
  independently of the step (dt/4, dt/16 fail at the same time); survives with a 2-cell gap. Driven by
  the kink: survives at larger viscosity or slower walls, fails sooner at lower viscosity. Two real
  defects fixed on the way, neither the cause: (1) the cubic semi-Lagrangian stencil was clamped at
  domain edges (constant extrapolation; 3.5e-3 error on a linear field) -> odd-reflection ghost layers,
  exact for linear fields (pyRMT/functions.py, SL_EDGE_LINEAR); (2) wall-face averages in the sharp step
  wrapped from the opposite wall -> extrapolated, and no spurious crossings at wall-face pairs
  (pyRMT/iim.py). The remaining failure is the two-boundary stencil (wall + interface within one
  cell), the same situation as near contact: needs the multi-crossing treatment (#9).
  NOTE: (1) changes the transport next to domain edges, so the lid runs (disc passes near the lid)
  should be rerun for consistency.

- 2026-11-30, lid reruns with the edge fix: essentially unchanged (traj to Casquero 1.23e-3/8.8e-4 t<=24,
  7.2e-4/5.9e-4 t<=50; energy peak 0.00732/0.00734; rms energy diff 0.38%/0.27% of the peak; f4 vs f1
  5.5e-4; temporal orders 1.3/1.0/1.0; area -0.07% at N=192, J [0.91,1.08]). Paper numbers and the
  four lid figures updated. The lid disc comes within 4 cells of the lid at N=192, outside the near-wall
  fallback zone.

- 2026-11-30, ring with the near-wall fallback: still fails, at nearly the same physical time on 64 and
  96 rows (t = 0.017, 0.019). The ring's gap to the moving walls shrinks physically as it tilts (64 rows:
  2 -> 1 cell by t = 0.0148), i.e. the benchmark brings the ring into near contact with the walls. Needs a
  wall lubrication / contact model -> moved to the contact work (#9). #3c deferred; the near-wall
  fallback stays as a robustness measure (no effect when no interface is within two cells of a wall).

- 2026-12-01, review pass. Paper: stale statements after the G-form switch fixed (scope, table caption,
  lid set-up, conclusions, limitations, highlights); near-wall scope ("about three cells from a wall"),
  edge treatment of the transport, property-contrast limitation with the augmented-IIM route
  (Li, Ito & Lai 2007; Dodd & Ferrante 2014, verified). Code: 117 existing tests pass; 7 new tests
  (tests/test_refconf.py: G-form limits, SPD, finger, edge-exact transport, channel solvers, free-slip
  Laplacian). Reproducibility: wall static tests identical after the wall-face fix; vortex N=32/64
  reproduce the cached runs to 1e-14.
- 2026-12-01, #2 area loss. benchmarks/diag/area_transport.py (pure kinematics, stretch 1.8 and back):
  transport + quadratic extension keep the area to +0.02% at N=128 (plane fit: -0.72%), so the
  transport is not the cause. Cause: xi was backtraced through the grid velocity interpolated across
  the interface kink (first-order interface-velocity error ~ kink). Fix: pyRMT.iim.solid_side_velocity,
  u_s = u - d a - d^2 [u_nn]/2 on the fluid side (a, [u_nn] from the same step's jumps). neo (stretch
  1.8): area -1.90% -> +0.10% (N=64), -0.75% -> +0.02% (N=128), energy peak unchanged. Jain (mu_f=1e-3):
  -1.76% -> -0.66% (N=64), -1.06% -> -0.26% (N=128); KE and W at t=1 on N=128 now equal the old N=256
  values. Plain extension of the solid velocity overshoots (+2.7%). Lid and budget checks running.
- 2026-12-01/02, #2 lid validation of the kink-aware transport (N=128 unless stated, t<=24, G-form).
  Area measured from the outline phi0(xi)=0 (benchmarks/diag/lid_area_outline.py; agrees with the
  smoothed indicator to 0.05%; the 8x cubic-refinement measure used first is wrong within ~3 cells of
  the lid and is not used). Distance to Casquero: grid 1.23e-3, kink 4.03e-4; N=192 kink 2.66e-4 (grid
  8.7e-4). J range [0.93,1.05] -> [0.97,1.02]. Area: grid -0.2% while the disc is squeezed toward the
  lid (t=3-5.3), back to 0 by t=8, then within +-0.04% (final -0.06%): two errors cancelling. Kink: flat
  (<0.02%) to t=4.5, +0.13% during the lid passage (gap 2.3-3.1 cells), +0.19% at t=8, +0.31% at t=18,
  flat afterwards; N=192: +0.17% at t=24. Not a time-step error (f=1: +0.21% at t=8 against +0.19%), not
  the second-order term or the band width (band 1.5/3, first/second order: identical). Time-step
  sensitivity of the trajectory is the same for both transports (f4 vs f1, t<=8: 8.8e-4 kink, 9.1e-4 grid).
  Worst area error over all examples at N=128: 1.1% (grid, Jain) -> 0.3% (kink, lid).
  Smallest gap disc-lid: 0.018 = 2.3 cells at N=128, stable; scope statement in the paper corrected from
  "about three cells" to "at least two cells".
  Drivers: PYRMT_XI_VELOCITY=kink, caches with suffix _kink (grid results untouched).
- 2026-12-02, #2 adoption. All examples rerun with PYRMT_XI_VELOCITY=kink (benchmarks/reruns_kink.sh, caches
  *_kink*); numbers by benchmarks/iim_sharp_paper_numbers.py (grid -> kink, N = 128 unless stated):
  lid to Casquero t<=24 1.23e-3 -> 3.97e-4 (N=192: 8.76e-4 -> 2.67e-4), t<=50 at N=192 5.9e-4 -> 3.0e-4;
  128 vs 192 7.5e-4 -> 4.7e-4; energy peak 0.00732/0.00734 -> 0.00738/0.00738 (ref 0.00741), rms 0.38/0.27%
  -> 0.27/0.20% of the peak; J [0.91,1.07] -> [0.97,1.02]; area max |change| 0.23/0.15% -> 0.37/0.22% (worse);
  f4 vs f1 5.5e-4 -> 5.7e-4, temporal orders unchanged (1.33, 0.99, 0.99).
  Vortex convergence: velocity, pressure, KE orders unchanged; strain-energy differences 1.2e-5, 1.1e-6,
  3.4e-7, 2.1e-7 (grid 1.5e-5, 2.6e-6, 1.9e-7, 6.7e-8): smaller on coarse pairs, on the fine pairs they are
  the time error (dt -> dt/2 at N=128 changes W(0.6) by 4.9e-7 for both transports,
  benchmarks/diag/vortex_dt_check.py). Paper no longer claims second order for the strain energy.
  Jain: area -1.06% -> -0.26% (64: -1.76 -> -0.66, 256: -0.44 -> -0.08); W first max 0.00665 -> 0.00657;
  KE(1), W(1) at N=128 within 0.1% / 1.6% of N=256 (grid: 1.3% / 8.6%). Energy-budget residual at t=1:
  -0.7% / -1.3% -> -4.9% / -2.7% (N = 128 / 256): numerical dissipation, halves with dx, independent of dt
  (-4.8% at dt/2, benchmarks/diag/jain_budget_dt.py). With the grid velocity the small residual was a
  cancellation: W inflated by the area error (W(1) 0.00328 against a converged ~0.0029) against an
  under-resolved measured dissipation (37% of E0 against ~40%). Paper states the kink numbers.
  SLS/neo (stretch 1.8): area -0.7..-0.8% -> < 0.1%; peaks unchanged (0.120, 0.108, 0.084); gform vs
  transported b_e peaks 0.2% (tau=1), 0.05% (tau=0.25), both with kink. jain_sls (mu_f=1e-3) runs to t=1.
  Moving-interface tests rerun with kink (periodic form of solid_side_velocity): pressure-level jitter
  3.5e-4, 2.3e-4, 2.7e-4 (unchanged), energy decreasing in every step, energy orders 2.3 / 2.3, transient
  velocity orders 2.2 (L2) / 2.0 (max) (benchmarks/diag/moving_transient.py).
  Paper: new subsection "Transport velocity at the interface" (eq. kink-velocity), algorithm line 1,
  contributions, all example numbers and 8 figures, conclusions; one-sentence comparisons with the
  uncorrected transport in the Jain, lid and SLS sections. Previous paper state: paper/archive_grid_transport/.
- 2026-12-03, lid area gain with the kink-aware transport (+0.31% at t=24, N=128): two parts.
  (i) Interior (r < 0.8 R, > 5 cells from the interface): +0.10% by t=8 with BOTH transports; equals the
  time integral of the centred divergence of the cell-centred transport velocity (face average), which
  is O(dx^2), not zero (benchmarks/diag/lid_interior_divergence.py). With the old transport it was
  cancelled by an edge loss of -0.17% (kink interpolation), hence its ~0 net.
  (ii) Edge (outer 10% of the radius): builds up from the lid passage on, +0.07% at t=8, about +0.3% by
  t=18-24 in the higher-order variants; cause not identified (insensitive to band width and to the
  second-order term).
  Variants of the centred velocity (benchmarks/diag/lid_transport_velocity_variants.py), N=128, t<=24,
  distance to Casquero / area change / energy peak: face average (paper) 3.97e-4 / +0.31% / 0.00738;
  [1,2,1] smoothing (zero centred divergence) 6.98e-4 / +0.07% / 0.00734; 4th-order average 3.36e-4 /
  +0.45% / 0.00739; 4th-order + 5-point filter (zero centred divergence) 4.57e-4 / +0.38% / 0.00738.
  None improves both trajectory and area; the paper keeps the face average. solid_side_velocity has a
  faces=True option returning the corrected face fields.
- 2026-12-04, flag test (benchmarks/iim_flag.py: Turek-Hron channel, fringe inflow/outflow, direct-forcing
  cylinder, body = cylinder + bar with a smooth fillet, xi held fixed in the cylinder = clamp).
  Finding: the explicit elastic coupling is unstable at low viscous damping, independently of dt
  (dt x0.4 gives the same blow-up time) and of the jump order, extension order, kink transport, grid
  alignment. Free unstressed bar in still fluid, h = 0.005, nu = 1e-3: G = 20 (c_s h / nu = 22) blows up
  from round-off by t = 0.43 (growth ~1e3 per 0.1, starting at the rounded ends); G = 4 (10) and G = 1 (5)
  stay at 1e-12 to t = 1.5; G = 20 with nu = 1e-2 (2.2) stays at 1e-12. A disc of R = 8 cells with
  G = 20, nu = 1e-3 grows too (4.9e-4 at t = 0.8). Paper cases: lid 0.25, Jain disc ~8, all stable.
  To add to the paper: stability needs c_s h / nu below roughly 10-20 (a measured bound; analysis open).
  Also: interface radii of 1-2 cells (fillet, tip corners) are unstable at any damping tested.
- 2026-12-04, flag dropped from the sharp paper. G = 4 (c_s h/nu = 5 at Ny = 164): the clamped bar fails
  at the root at t = 0.68 (Ny = 164) and 0.74 (Ny = 82): not resolution, the clamp construction
  (rigid cylinder + elastic bar, xi held fixed in the cylinder) is unstable under load. G = 1 stretches
  the bar by 25% before failing. Paper: the stability bound (c_s h/nu below 10-20, body-dependent) and
  the curvature-resolution requirement are stated in Scope and in the conclusions, with the implicit
  elastic step as the next development (it also enables Turek-Hron FSI3). Flag infrastructure kept in
  benchmarks/iim_flag.py for that follow-up.

- 2026-12-04, literature metrics and cheap mechanics tests (CMAME plan, item 1).
  Casquero e_VC (lid, max |A/A0 - 1| on [0,10]): 2.1e-3 (N=128), 1.2e-3 (N=192); Casquero 4.6e-5/1.0e-5
  (128/256), Griffith & Luo 1.5e-3/2.9e-4 (64/256, mu = 0.02), IFEM 25%, 8.7-1.9%. Casquero e_E
  (oscillating disc = jain_rm): 5.4%, 4.9%, 2.7% (N=64/128/256) vs Zhao 1.2% (128), Casquero 0.86/0.45/0.25%
  (80/160/320). The energy residual is a coupling loss: fluid-only budget closes to 0.19% (diag/
  tg_budget_fluid.py); the loss accrues at 0.2<t<0.5 (first unloading) and does not recover.
  Galilean invariance (iim_galilean.py): differences from the rest frame O(1e-3) or less, decreasing
  with N; centroid 0.006-0.02 cells. The moving-disc driver's xi transport/extension is not periodic:
  a disc crossing the seam blows up (kept away from it). Transport alone (iim_transport_tests.py):
  Zalesak exact (affine); single vortex T=2 second order (0.016 cells at N=256); T=8 fails past a
  stretch of ~5 (N=64) / 6.7 (N=128). Lid stretch <= 2.3 at the snapshot times. Measurement pitfall:
  scipy map_coordinates(order=3) rings from the band edge (1e-3 in xi) -- use the local bicubic.
  Open: the e_E gap to the literature (4-10x); a cure for the stretch limit (reinitialisation of xi?).
- 2026-12-04, energy-loss diagnosis (oscillating disc, jain_rm). Half of the budget residual was the
  diagnostic: the dissipation took off-diagonal gradients from central differences of cell-averaged
  velocity, which smooths the velocity kink at the interface (viscous layer ~2 cells at N=128). With the
  compact MAC dissipation (now history column 7 of iim_tg_cases; caches without it are older) the
  residual is 4.0/2.5/1.4% (N=64/128/256; was 5.4/4.9/2.7%), dt-independent (2.4% at dt/2, N=128);
  fluid-only control 0.2/0.1/0.05%. Still an upper bound (compact differences also average over the kink
  in cut cells). Casquero e_E now ~2x Zhao, ~5x Casquero at equal grid size. Ablations at N=128
  (diag/jain_energy_ablation.py): bilinear 5.6, central2 4.5, plane extension 4.0, stress stencil /
  isochoric no effect (old measure, base 4.9); grid velocity 1.3% but +15% at N=64 (cancellation);
  kink band width and second-derivative term no effect (diag/jain_energy_kink.py). First-order jumps,
  9-point stress stencil, "cells" bulk force and the fully extended solid velocity blow up. A fluid/solid
  split of the residual (via a no-stress re-solve, or via stress power) was inconclusive (the two splits
  disagree) and was removed. Paper updated. Old jain_rm caches in outputs/iim_tg/pre_compact/.
- 2026-12-05, area conservation, first pass (all options opt-in, defaults unchanged, caches bit-identical).
  Transport alone (single vortex T=2, benchmarks/diag/vortex_area_sources.py): departure points and the
  cubic clamp do not matter; the band extension is the source -- with the exact map in the band the
  area change falls 1.47% -> 0.034% (N=64). Higher-order / wider / direct extensions
  (extrapolate_fields_ls: cubic, direct fit to the solid only, rad 5) all blow up (outer layers map
  into the solid). Keeping the advected values in 3 band layers (transport_keep_mask): shape error
  1.8e-3 -> 1.9e-4 (N=64), 2.8e-4 -> 5.9e-5 (128), 6.1e-5 -> 1.7e-5 (256); largest area change during
  the cycle 1.47 -> 0.24% (64) but 0.19 -> 0.15% (128), 0.099 -> 0.091% (256). Keep 4 fails.
  Coupled (oscillating disc, mu_f = 1e-3): keep 1-3 blows up by t ~ 0.1 on all grids, also with the
  geometry taken from a smooth re-extension (two maps, PYRMT_XI_KEEP) and with the grid velocity: the
  kept band diverges exponentially from step 1 (the kink-corrected fluid-side velocity is too rough for
  persistent band values). Divergence-free transport through a stream function (PYRMT_XI_TRANSPORT=psi;
  pyRMT.functions.streamfunction_walled / psi_velocity / advect_semilagrangian_psi; pointwise div ~1e-7):
  blows up on the oscillating disc (t ~ 0.08 with the kink faces, 0.25 with the grid faces); on the
  viscous neo case (mu_f = 1e-2) it is stable and at N=128 cuts e_E 2.39% -> 0.85% (area max 0.07 ->
  0.11%, W peak 0.1203 -> 0.1213), but degrades at N=64. Finding: at mu_f = 1e-3 the explicit elastic
  coupling relies on the numerical dissipation of the xi transport near the interface; every less
  dissipative transport (keep, psi) destabilises it, the more dissipative bilinear does not. Improving
  the transport (area, energy) therefore needs a coupling that is stable without it.
- 2026-12-05, stabilisation of the elastic coupling (both opt-in; defaults bit-identical).
  (1) Artificial solid viscosity eta = alpha rho c_s h, stress 2 eta D added to the solid stress
  (PYRMT_SOLID_VISC; iim_tg_cases, iim_flag). Free bar (G=20, c_s h/nu = 22, Ny=82; diag/free_bar.py):
  alpha 0.4 quiet to t=0.8 (speed 2.6e-12), alpha 0.1 diverges at 0.557 (none: 0.43). Clamped flag G=4
  with alpha 0.4 still fails at t=0.7425 (none: 0.74): the clamp (xi held in the cylinder) is a separate
  failure. Oscillating disc: alpha 0.1/0.4 stable, e_E 3.5/6.0% at N=128 (its own dissipation not counted).
  (2) Semi-implicit elastic step: dt nu_imp Lap(u^{n+1} - u^n), nu_imp = theta dt (mu_s+G)/rho, applied
  uniformly so the direct solves stay (pyRMT.iim.sharp_step_per nu_imp/uv_prev; PYRMT_ELASTIC_IMP).
  Consistent (oscillating disc N=128/256: area -0.24/-0.08%, e_E 2.6/1.4%, as without), but the free
  bar still diverges (t=0.447): the instability is spatial (dt-independent), which an implicit time
  treatment cannot cure. Neither (1) nor (2) stabilises the psi or kept-band transports on the
  oscillating disc (fail at t ~ 0.08-0.11 regardless). The psi transport is correct alone (vortex N=128:
  shape 2.86e-4 vs 2.82e-4, area max 0.18 vs 0.19%; N=64 is at the stretch limit and fails for both).
  Velocity second differences near the interface are 20-50x the bulk at mu_f=1e-3 and grow in time
  (snapshots now store the face velocities); cause of the psi/keep coupled failure open.
- 2026-12-05, reassessment of the low-viscosity failures (oscillating disc, mu_f = 1e-3). Root: the
  viscous shear layer on the fluid side of the interface is not resolved. diag/kink_validity.py, N=128,
  t=0.1, tangential velocity along the normal at 45 deg (s in cells): solid side smooth (-0.095 at -2,
  -0.083 at -0.5), fluid -0.116 (0), -0.161 (+0.5), -0.209 (+1), -0.266 (+2), -0.273 (+3): 60% of the
  flow speed (0.30) within two cells, layer ~ sqrt(nu t) = 1.3 cells; imposed slope jump a_t = -30.6
  (a h = 0.24, up to 0.4-0.56 elsewhere). The kink-aware velocity u - d a - d^2 [u_nn]/2 is a Taylor
  continuation valid only inside the layer: [u_nn] ~ -a/delta ~ 1e4, so beyond ~1 cell it gives -0.338
  (+1), -0.908 (+2), -0.763 (+3) where the solid's continuation is ~ -0.07: errors of 3x the flow speed
  in fluid layers 2-3 (rms 0.22 / 0.44). At mu_f = 1e-2 (layer 4 cells) it is right to ~1 cell and half
  right at 2. The baseline uses only the first cell (band 1.5 = band 5), so it survives; consequences:
  (a) kept band: its cells are advected with those velocities; deviation grows as t^2 (7.9e-3, 2.0e-2,
  4.6e-2, 8.1e-2 at steps 5, 8, 12, 16 -- NOT exponential as first read), fails at t ~ 0.1; at
  mu_f = 1e-2 fails at t ~ 0.5 (diag/jain_viscosity_transport.py). (b) psi with kink faces: the
  projection spreads the divergence of the bad band into the solid; with grid faces the Catmull-Rom
  derivative of psi at a cell centre is 1.25 u0 - 0.125 (u-1 + u+1) across rows, which sharpens the
  kink by ~a h / 8 in the first solid row. At mu_f = 1e-2 psi is stable and equals the baseline at
  N=128 (e_E 1.10 vs 1.12%, area max 0.017 vs 0.009%), worse at N=64 (W peak 0.0060 vs 0.0071).
  (c) Same disc, baseline, mu_f 1e-3 -> 1e-2: area error 0.26% -> 0.009% (N=128), 0.66% -> 0.06%
  (N=64); e_E 2.5% -> 1.1%. So on this benchmark the area and energy errors are set by the unresolved
  layer (~ traction h / mu), not by the transport or extension as such.
  Not established: that the lid's edge area gain is the same thing (diag/interface_slip.py does not
  discriminate a resolved kink from an unresolved layer); the link to the free-bar instability (same
  number, c_s h/nu = (h/delta_e)^2 with delta_e the layer formed in one elastic cell-crossing time, but
  the bar is at rest). Earlier readings withdrawn: "hidden transport damping", "rough band curvature".
- 2026-12-05, divergence-free (stream-function) transport on the lid (PYRMT_XI_TRANSPORT=psi in
  iim_lid_disc; t <= 10, f = 4). Casquero e_VC / distance to Casquero / J range / W peak (ref 0.00741):
  N=128 kink+cell (paper) 0.210% / 5.5e-4 / [0.97,1.02] / 0.00738; grid+cell 0.234% / 1.2e-3; kink+psi
  0.194% / 4.7e-3 / 0.00752 (projecting the kink-corrected faces spreads the band correction over the
  box); grid+psi 0.151% / 5.9e-4 / [0.92,1.04] / 0.00735. N=192: paper 0.118% / 3.7e-4 / [0.97,1.02] /
  0.00738; grid+psi 0.074% / 4.8e-4 / [0.93,1.05] / 0.00736 (centroids within 7.5e-4 of the paper's).
  grid+psi: area error 30-37% lower and converging faster (order 1.8 vs 1.4), sign flips (loss, not
  gain); trajectory 10-30% further from Casquero; local J error twice as large. A trade-off, still
  ~25x Casquero's area error. Not adopted (would need every example rerun). Paper: Scope now states
  the interfacial-layer resolution requirement (oscillating disc mu_f 1e-3 vs 1e-2).
- 2026-12-06, CMAME test 2a: vortex convergence with dt ~ dx^2 (N=32-256; N=256 took 52 min). On the
  pair 128/256 (dt ~ dx -> dt ~ dx^2): velocity 9.4e-5 -> 8.8e-5 (order 1.42 -> 1.51), bulk 3.8e-5 ->
  3.0e-5 (1.62 -> 1.93), KE time-L2 order 2.06 -> 2.00, W time-L2 2.1e-7 (0.69) -> 1.6e-7 (2.91): the
  finest-pair stall was the time error. Pressure off the cut cells 1.3e-4 -> 3.5e-4 (order -0.19):
  at N=128 the t=0.6 pressure moves 4.0e-4 (dt vs dt/4), 2.6e-4 (dt/4 vs dt/8), 2.3e-4 (dt vs dt/8),
  non-monotone, smooth over the bulk -- the cut-cell crossing fluctuation (~3e-4, as in the moving-disc
  test), which limits instantaneous pressure comparisons from N=128 on. Paper updated (convergence
  section); numbers in iim_sharp_paper_numbers.py.
