# Development

## Layout

| Path | Contents |
|---|---|
| `pyRMT/` | the library: grid operators and solvers (`mac.py`), sharp-interface corrections (`iim.py`), transport, extension and stress (`functions.py`), relaxing branch (`refconf.py`, `viscoelastic.py`), interpolation |
| `examples/` | a minimal, self-contained simulation (printed in the user manual and run by the tests) |
| `docs/` | `method.md`, this page, and the technical and user manuals (LaTeX: `latexmk -pdf <name>.tex`) |
| `benchmarks/` | case drivers, one per validation problem (see `benchmarks/README.md`); `_plotstyle.py` and reference curves in `benchmarks/data/` |
| `data/` | digitised reference curves from the literature |
| `scripts/paper/` | figure and number scripts for the accompanying paper |
| `scripts/runs/` | queues of long runs (shell; one run at a time, low priority) |
| `scripts/diag/` | diagnostics behind specific findings; each states its purpose in its docstring |
| `tests/` | the unit and regression tests |
| `outputs/` | cached results, not tracked |

## Tests

```bash
pip install -e ".[test]"
pytest
```

`pytest.ini` puts the repository root on the path, so the tests can import the drivers. CI runs the
suite on Python 3.10 and 3.11 for every push and pull request.

## Runs and caches

The drivers cache their results under `outputs/<case>/` and read the cache when called again with the
same arguments. In the main drivers the cache name includes the optional settings below, so changing
one never returns a stale result; `iim_flag.py` writes its results without caching. Long runs go through `scripts/runs/*.sh`. Each queue runs one job at a
time at low priority, and some wait for an earlier queue to finish.

## Settings

The defaults reproduce the validated results. Optional settings are environment variables, read by
the drivers that support them (see each driver's header).

| Variable | Default | Effect |
|---|---|---|
| `PYRMT_XI_VELOCITY` | `kink` | transport velocity of the solid fields: `kink` (continued from the solid side) or `grid` |
| `PYRMT_XI_TRANSPORT` | `cell` | departure points: `cell` (bicubic cell velocity) or `psi` (divergence-free stream-function velocity) |
| `PYRMT_XI_KEEP` | `0` | number of advected band layers kept instead of re-extended (experimental; unstable at low viscosity) |
| `PYRMT_SOLID_VISC` | `0` | artificial solid viscosity α ρ c_s Δx (α = 0.4 stabilises stiff solids at low viscosity) |
| `PYRMT_ELASTIC_IMP` | `0` | semi-implicit elastic increment, θ Δt μ_s ∇²(uⁿ⁺¹ − uⁿ) |
| `PYRMT_LID_SLS` | unset | lid-driven case with a standard linear solid, `"mu_s,G,tau"` |

## Archive

Removed subsystems and retired branches are kept as tags:

- `archive/pre-cleanup-2026-12-06`: the repository before the cleanup, with the monolithic
  (JFNK) solver, contact, surface tension and their studies;
- `archive/feat-monolithic-jfnk`, `archive/paper-method-draft` and `archive/fix-solver-bugs`: the
  retired branches.

## Open work

- One sharp-interface solver class in place of the time steps repeated across the drivers, guarded
  by bit-identical regression tests.
- Second-order time integration.
- An implicit elastic force, to lift the elastic time-step limit.
- Several bodies and contact.
- Viscosity and density contrast.
- Three dimensions.
