# Benchmarks

One driver per case. Each driver's docstring gives the setup, the parameters and its usage; results
are cached under `outputs/`. Run from the repository root, e.g. `python benchmarks/iim_tg_cases.py jain_rm 64`.

## Sharp interface: validation

| Driver | Case |
|---|---|
| `iim_eigenstress_pressure.py` | steady Stokes flow driven by a stressed ellipse: velocity and pressure against the exact solution |
| `iim_nonuniform_stress.py` | non-uniform isotropic stress in a disc: the bulk force, exact solution `u = 0` |
| `iim_wall_static.py` | the same static tests next to a no-slip wall |
| `iim_layer_shear.py` | viscoelastic layer in oscillatory shear: exact time-periodic solution |
| `iim_vortex_disc.py` | soft disc in a single Taylor–Green vortex: spatial convergence |
| `iim_tg_cases.py` | discs in the four-cell Taylor–Green vortex: Jain et al. (2019) benchmark, SLS discs |
| `iim_lid_disc.py` | soft disc in a lid-driven cavity: Sugiyama et al. (2011), Casquero et al. (2018) |
| `iim_disc_shear.py` | elastic and viscoelastic disc in plane shear: steady-state theory |
| `iim_transport_tests.py` | transport of the reference map in prescribed flows (rotation, single vortex) |
| `iim_galilean.py` | Galilean invariance: a released disc at rest and in moving frames |
| `iim_moving_disc.py`, `iim_moving_convergence.py`, `iim_pressure_jitter.py` | a stressed disc carried across the grid: pressure noise, convergence |

## Sharp interface: other studies

| Driver | Case |
|---|---|
| `iim_eigenstress.py` | the exact eigenstress test, velocity only (used by the pressure version) |
| `iim_ring_shear.py` | hollow disc in shear (Casquero et al. 2018); the ring comes close to the walls |
| `iim_flag.py` | flag behind a cylinder in a channel (Turek–Hron geometry); fails at the clamp, kept for follow-up work |

## Blended interface (MAC solver)

| Driver | Case |
|---|---|
| `mac_lid_driven.py` | lid-driven cavity, pure fluid, against Ghia et al. (1982) |
| `mac_taylor_green_convergence.py` | decaying Taylor–Green vortex, convergence |
| `mac_soft_disc_lid.py` | soft disc in a lid-driven cavity (used by `iim_lid_disc.py` for the blended comparison) |
| `mac_disc_in_tg_convergence.py` | soft disc in a Taylor–Green vortex, convergence |
| `mac_viscoelastic_extension.py` | viscoelastic blob at an extensional stagnation point |
| `viscoelastic_disc_tg.py` | Maxwell-branch disc in a Taylor–Green vortex (log-conformation) |
| `soft_disc_lid_snapshots.py` | snapshots of the lid-driven disc |
| `implicit_elastic_wave.py` | implicit elastic-wave integrator |

## Constitutive tests

| Driver | Case |
|---|---|
| `viscoelastic_validation.py` | log-conformation update: startup shear, oscillatory moduli, planar extension against UCM |
| `viscoelastic_taylor_green.py` | constitutive integrator on a prescribed Taylor–Green strain field |

The reference-configuration update of the current method is checked by `scripts/diag/gform_constitutive.py`.
Reference curves digitised from the literature are in `benchmarks/data/` and `data/`.
