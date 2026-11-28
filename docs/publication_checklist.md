# Publication checklist (sharp-interface RMT paper)

Target: JCP; fallback Computers & Fluids. Started 2026-11-28. Each item is closed with the
evidence (script, numbers, commit) that closes it.

## Tier 1 (needed for either journal)

| # | item | status |
|---|---|---|
| 1 | Conformation-stress instability at mu_f = 1e-3 (Jain disc-in-TG) | **resolved** (G-form adopted 2026-11-28; reruns of lid/vortex/temporal running) |
| 2 | Area loss under strong stretching (0.75% at N = 128, SLS / neo-Hookean in TG) | open |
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
| R5 | Figure 4: one more grid (N = 512) | running (queued after the G-form runs) |
| R6 | More examples (sharp corners, flapping filament, ...) | plan proposed |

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
