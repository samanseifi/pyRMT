# pyRMT

[![CI](https://github.com/samanseifi/pyRMT/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/samanseifi/pyRMT/actions/workflows/ci.yml)
[![License: BSD-3-Clause](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](LICENSE)
[![Python 3.10 | 3.11](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue.svg)](https://www.python.org/)

A Python code for two-dimensional incompressible fluid–structure interaction with soft, finite-strain
and viscoelastic solids, using the reference map technique with a sharp interface.

<p align="center">
<img src="docs/img/lid_snapshots.png" width="860"/><br/>
<em>A soft disc carried through a lid-driven cavity: the solid, its deformed reference-map grid, and the
streamlines of the flow.</em>
</p>

## Method

- **One grid, one velocity, one pressure.** Fluid and solid share a staggered (MAC) grid. The solid is
  described by a transported reference map ξ(x, t), the position each material point had in the
  reference configuration; the interface, its normal and curvature, and the solid stress all follow
  from ξ.
- **Sharp interface.** The solid traction enters through immersed-interface jump conditions on the
  pressure, the velocity gradient and their next derivatives, including the bulk divergence of the
  solid stress. The corrections act on right-hand sides only.
- **Direct solves.** The pressure projection and the implicit viscous step are fast sine/cosine/Fourier
  transform solves, for periodic, free-slip and no-slip walls, a moving lid, or a channel between
  moving walls.
- **Viscoelastic solids.** A standard linear solid: neo-Hookean equilibrium branch plus a relaxing
  branch written in the reference configuration, so it needs no velocity gradient, with an exact,
  positivity-preserving relaxation step.
- **Accurate transport.** Cubic semi-Lagrangian transport of ξ, a quadratic least-squares extension of
  ξ beyond the solid, and a transport velocity continued across the interface from the solid side.

[`docs/method.md`](docs/method.md) describes the scheme and its limitations in more detail; the
[technical manual](docs/technical_manual.tex) gives the equations and the discretisation, and the
[user manual](docs/user_manual.tex) covers running the cases and building new ones from
[`examples/released_disc.py`](examples/released_disc.py).

## Install

```bash
git clone https://github.com/samanseifi/pyRMT.git
cd pyRMT
pip install -e ".[test]"
```

Python 3.10 or newer; dependencies are `numpy`, `scipy`, `numba`, `matplotlib`, `h5py` and `pyamg`.

## Quick start

```bash
# minimal example: a stretched disc released in a periodic box, N = 64: about 15 s
python examples/released_disc.py 64 0.6

# soft disc in a decaying Taylor–Green vortex (Jain et al. 2019), N = 64: about 30 s
python benchmarks/iim_tg_cases.py jain_rm 64

# exact steady Stokes flow driven by a stressed elliptical inclusion, N = 32 to 256
python benchmarks/iim_eigenstress_pressure.py

# soft disc in a lid-driven cavity (Sugiyama et al. 2011), N = 128, to t = 24: tens of minutes
python benchmarks/iim_lid_disc.py 128 4 sharp 24
```

Results are cached under `outputs/`; a second call with the same arguments reads the cache.

## Validation cases

| Case | Compared with | Driver |
|---|---|---|
| Stressed inclusion in steady Stokes flow, also next to a wall | exact solution | `iim_eigenstress_pressure.py`, `iim_nonuniform_stress.py`, `iim_wall_static.py` |
| Viscoelastic layer in oscillatory shear | exact solution | `iim_layer_shear.py` |
| Constitutive update of the relaxing branch | upper-convected Maxwell solutions | `scripts/diag/gform_constitutive.py` |
| Spatial convergence: disc in a Taylor–Green vortex | successive grids | `iim_vortex_disc.py` |
| Transport of the reference map (rotation, single vortex) | exact shapes | `iim_transport_tests.py` |
| Galilean invariance | frame at rest | `iim_galilean.py` |
| Soft disc in a four-cell Taylor–Green vortex | Jain et al. (2019), Zhao et al. (2008) | `iim_tg_cases.py` |
| Soft disc in a lid-driven cavity | Sugiyama et al. (2011), Casquero et al. (2018) | `iim_lid_disc.py` |
| Elastic and viscoelastic disc in plane shear | steady-state theory | `iim_disc_shear.py` |

All drivers are in [`benchmarks/`](benchmarks/README.md).

## Results

<table>
<tr>
<td width="50%"><img src="docs/img/lid_trajectory.png"/><br/><b>Lid-driven cavity.</b> Centroid path of the
soft disc against Sugiyama et al. (2011) and the converged curve of Casquero et al. (2018).</td>
<td width="50%"><img src="docs/img/tg_disc_energy.png"/><br/><b>Disc in a Taylor–Green vortex.</b> Kinetic and
strain energy against Jain et al. (2019), Zhao et al. (2008) and Robinson-Mosher et al. (2011).</td>
</tr>
<tr>
<td><img src="docs/img/static_exact.png"/><br/><b>Exact Stokes solution.</b> A stressed ellipse: velocity and pressure
errors fall at second order, and the pressure jump is sharp.</td>
<td><img src="docs/img/convergence.png"/><br/><b>Spatial convergence.</b> Velocity, pressure and energies of a disc
in a vortex, from successive grids.</td>
</tr>
<tr>
<td><img src="docs/img/layer_shear.png"/><br/><b>Viscoelastic layer in oscillatory shear.</b> Against the exact
solution, over Deborah numbers from 0.1 to 30.</td>
<td><img src="docs/img/disc_shear.png"/><br/><b>Disc in plane shear.</b> Deformation and inclination of an elastic
and a viscoelastic disc against the steady-state theory.</td>
</tr>
<tr>
<td colspan="2" align="center"><img src="docs/img/sls_disc_snapshots.png" width="70%"/><br/><b>Elastic and
viscoelastic discs in a vortex.</b> A shorter relaxation time damps the rebound and slows the shape recovery.</td>
</tr>
</table>

## Tests

```bash
pytest
```

The suite covers the operators, the solvers, the stress, the transport and the viscoelastic update.
GitHub Actions runs it on Python 3.10 and 3.11 for every push and pull request; the badge at the top
shows the status of `main`.

## Limitations

Two-dimensional, one body, and the same density and viscosity in solid and fluid. The time integration
is first order. The elastic force is explicit: the step is limited by the elastic wave speed, and the
coupling needs some viscous damping at the grid scale. The grid has to resolve the interface, its
curvature, and the viscous layer at it. See [`docs/method.md`](docs/method.md#limitations).

## Citation

```bibtex
@software{pyrmt,
  author = {Seifi, Saman},
  title  = {pyRMT: a sharp-interface reference map technique for fluid--structure interaction},
  year   = {2026},
  url    = {https://github.com/samanseifi/pyRMT}
}
```

The reference-map papers the code builds on are listed in [`refs/README.md`](refs/README.md).

## License

BSD 3-Clause; see [`LICENSE`](LICENSE).
