# Method

pyRMT solves incompressible flow of a fluid and an embedded solid of the same density and viscosity on
one staggered grid, with one velocity field and one pressure. This page summarises the scheme; the code
references point to where each part lives.

## Governing equations

Momentum and incompressibility hold in the whole domain,

    ρ (∂u/∂t + u·∇u) = −∇p + μ ∇²u + ∇·(χ σ_s),      ∇·u = 0,

with χ the indicator of the solid and σ_s the deviatoric solid stress.

**The solid** is tracked by the reference map ξ(x, t), the reference position of the material at x.
It is advected with the flow, ∂ξ/∂t + u·∇ξ = 0, and gives the deformation gradient F = (∇ξ)⁻¹ and
the level set φ(x) = φ₀(ξ(x)) of the interface. The stress has two branches:

- **Equilibrium branch:** neo-Hookean, μ_s dev(F Fᵀ).
- **Relaxing branch:** G dev(b_e). The elastic left Cauchy–Green tensor is written in the reference
  configuration, b_e = F 𝒢 Fᵀ, where 𝒢 relaxes toward C⁻¹ with time τ. This needs no velocity
  gradient, unlike the upper-convected form of b_e. The update is an exact exponential step whose
  weights are non-negative and sum to one, so 𝒢 stays positive-definite for any step
  (`pyRMT/refconf.py`).

Either branch can be switched off: G = 0 is a neo-Hookean solid, and μ_s = 0 with τ → ∞ is a
neo-Hookean solid of modulus G.

## Discretisation

- **Grid** (`pyRMT/mac.py`): MAC grid, velocity on faces, pressure and solid fields at cell centres.
  The projection is exact: the divergence of the projected velocity vanishes to round-off.
- **Direct solves:** the pressure Poisson equation and the implicit viscous Helmholtz equation are
  solved by fast transforms:
  - FFT for periodic directions;
  - DCT for Neumann directions;
  - DST-I and DST-II for no-slip walls and a moving lid, whose inhomogeneity goes to the right-hand
    side.
- **Time stepping:** implicit–explicit. The viscosity and the relaxation are implicit; advection and
  the elastic force are explicit. Momentum advection is central differencing, with a
  semi-Lagrangian fallback where central differencing would be unstable. The scheme is first order in time.

## Sharp interface (`pyRMT/iim.py`)

The solid traction is imposed as jump conditions at the interface Γ instead of a force spread over a
band:

- **Traction balance.** The pressure jumps by [p] = −n·σ_s n, and the normal derivative of the
  velocity jumps by the tangential traction divided by μ.
- **Second order.** The jumps of the second derivatives and of the pressure gradient are included too,
  among them the bulk divergence of the solid stress.
- **Corrected stencils.** Difference stencils that cross Γ get these jumps as known right-hand-side
  corrections. The Laplacian, the divergence and the face pressure gradient are corrected, so both
  solves stay direct.
- **Incremental projection.** The old pressure gradient sits inside the viscous solve, so the
  intermediate velocity stays continuous across Γ.
- **Side assignment.** Each cell's side of the interface is decided once, from the level set at its
  centre. Deciding it separately in x and y makes a moving interface produce pressure noise.

The derivation is in the appendix of the accompanying paper.

## Transport of the solid fields (`pyRMT/functions.py`)

- **Advection.** ξ and 𝒢 are advected by an RK4 semi-Lagrangian step with bicubic interpolation.
- **Extension.** After each step they are extended five cell layers beyond the solid by a weighted
  least-squares fit. The fit must be quadratic: a plane fit makes the interface lag at first order.
- **Transport velocity.** The velocity used for the transport is continued across Γ from the solid
  side, u − d [∂u/∂n] − ½d² [∂²u/∂n²] within three cells outside the solid
  (`pyRMT.iim.solid_side_velocity`). The grid velocity has a kink at Γ, and interpolating through it
  makes a strongly strained solid lose area.

## Limitations

- **Scope.** Two-dimensional, one body, equal density and viscosity in solid and fluid. A viscosity or
  density contrast makes the interface conditions implicit in the velocity and needs an augmented
  formulation.
- **Time accuracy.** First order in time.
- **Explicit elasticity.** The elastic force is explicit, so the step is limited by the elastic wave
  speed, Δt ≲ Δx / c_s. The coupling also needs viscous damping at the grid scale: the grid elastic
  number c_s Δx / ν must stay below a threshold of order 10. An artificial solid viscosity
  proportional to ρ c_s Δx removes that restriction (opt-in, see `docs/development.md`).
- **Resolution.** The grid must resolve:
  - the gap between the interface and a wall, at least two cells;
  - the curvature of the interface: corners or tips of one or two cells are unstable;
  - the viscous layer that carries the shear traction into the fluid. When this layer is thinner
    than a cell, it sets the area and energy errors.
- **Stretch.** Very large stretches, a principal stretch of about five or more on coarse grids, defeat
  the extension of ξ.
- **Area conservation.** The solid's area is not conserved exactly. It drifts slowly, at a rate that
  decreases with the grid.
