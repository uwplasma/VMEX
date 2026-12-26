# Ideal-MHD stability: global modes and infinite-n ballooning

This page covers the two models `vmex --stability` solves, how they are
checked and when each is the right tool. How to run the command and read its
output is in {doc}`/howto/global-stability`.

## Global modes (AGNI)

AGNI solves the ideal-MHD energy principle (Bernstein et al. 1958) for the
displacement `ξ` with `ξ·n = 0` on a conducting wall at the plasma boundary.
The squared growth rate is the largest eigenvalue of

$$
\gamma^2 = \max_{\boldsymbol\xi} \frac{-\delta W(\boldsymbol\xi)}{K(\boldsymbol\xi)},\qquad
K = \frac12\int \rho_m |\boldsymbol\xi|^2\,dV ,
$$

with `δW` the ideal potential energy of the equilibrium. The command reports
`gamma^2` in units of `(v_A/a)^2`, `v_A` from `B = |Psi|/(pi a^2)` and unit
mass density; positive is unstable. Each toroidal mode family is solved
separately on a finite radial and Fourier basis.

## The current density

AGNI's drive is the equilibrium current. The energy principle assumes
`J x B = grad p`; the parallel current then follows from `div J = 0`, a magnetic
differential equation on each surface (Newcomb, Phys. Fluids 2, 362, 1959).
VMEX builds the current that way: `J^rho = 0`, `J x B = grad p` and
`div J = 0` give the Pfirsch-Schlueter current mode by mode within the
equilibrium's Fourier range, and the net current per surface comes from the
deck's current profile (`NCURR = 1`) or from the solved field (`NCURR = 0`).
TERPSICHORE reconstructs its parallel current the same way by default
(`LCURRF = 1`), and CAS3D compares this current with the one from the metric as
a test of the equilibrium. The alternative, `curl B` of the solved equilibrium
(what AGNI's own DESC path uses, through DESC's spectral `curl B`), carries the
truncation error of a VMEC-type equilibrium, largest near the axis; it remains
available as `make_agni_map(..., force_balance=False)`.

Cross-check against DESC with AGNI's own DESC path, on the same basis and
eigensolver unless a row says otherwise (`gamma^2` per family; equilibria solved independently in both codes
from the same boundary and profiles):

| case | DESC | VMEX, force balance | VMEX, `curl B` |
|---|---|---|---|
| AGNI's DSHAPE tokamak, `n = 1, 2, 3` | `8.3e-6`, `2.72e-4`, `2.81e-4` | `6.4e-6`, `2.77e-4`, `2.89e-4` | `1.6e-4`, `4.1e-4`, `6.4e-4` |
| AGNI's QH (`iota` prescribed), families 0, 1, 2, not converged, family 0 unstable in the model | `3.2e-5`, `6.6e-5`, `6.8e-5` (earlier run, basis not recorded) | `4.2e-5`, `7.3e-5`, `8.7e-5` (basis `10 5 4`); `8.7e-5`, `8.7e-5`, `9.9e-5` (basis `12 8 5`) | `4.1e-6`, `4.8e-5`, `4.7e-5` (earlier run, basis not recorded) |
| QI, NFP 2, beta 5 %, zero current, family 1 | `1.9e-4`, `2.4e-4`, `2.2e-4` (`M = 9`, `10`, `12`) | `1.8e-4` (`MPOL = 6`), `2.2e-4` (`MPOL = 9`) | `1.9e-4`, `1.6e-4` |
| QI, NFP 4, twice its pressure, families 0, 1 | `5.8e-4`, `4.9e-4` (`M = 8`; `1.8e-3`, `1.7e-3` at `M = 5`) | `5.5e-4`, `7.7e-4` | `4.7e-4`, `4.3e-4` |

On the DSHAPE and QH cases the equilibria agree (`iota`, `<|B|>` and `a` to four
digits, the Pfirsch-Schlueter amplitude to 0.5 %). On DSHAPE both codes are
converged: the force-balance current is within 2 to 24 % of DESC, and `curl B` is
off by up to a factor of nineteen for `n = 1`, where its modes sit next to the axis.

The QH values are not converged in the displacement basis, so none of them is a
reference value. A basis is given as `NRHO MPOL NTOR`. From `10 5 4` to `12 8 5`, on one
equilibrium (`ns = 129`, `MPOL = 7`, `NTOR = 6`, volume-averaged beta 1.5 %), family 0
doubles and families 1 and 2 rise by 19 % and 14 %. For family 0 almost all of the rise
comes from the poloidal modes: `10 8 4` gives `8.4e-5`. On AGNI's own 24 x 12 x 8 nodal
basis the same equilibrium gives `1.33e-4`, `1.43e-4` and `1.47e-4`.

Family 0 of this equilibrium is unstable in the model. AGNI takes the energy and its radial
derivatives on the shells of the basis itself, which is not accurate enough to settle the
sign: its family 0 mode of `10 5 4`, interpolated to 20 shells, gives `-4.7e-2` there
instead of `4.2e-5`. So the eigenvalue problem was also solved for the same displacements
with the energy, its radial derivatives and the mass taken on more shells. The largest
`gamma^2` is then

| basis | on its own shells | on more shells |
|---|---|---|
| `10 5 4` | `4.24e-5` | `3.52e-5` (20), `3.50e-5` (28) |
| `12 8 5` | `8.65e-5` | `8.56e-5` (20), `8.56e-5` (28) |
| `16 8 4` | not run | `8.71e-5` (32), `8.71e-5` (44) |

Adding displacements to a basis can only raise these values, so `8.7e-5` is a lower bound for
family 0 of this equilibrium with a fixed boundary, up to the accuracy of the sums. How fast
the mode grows on a converged basis is not known. Twice the angular nodes change the value of
`16 8 4` on 32 shells by 0.004 % and that of `10 5 4` on 20 shells by 0.5 %; `12 8 5` was not
checked for this.

The error of the equilibrium itself is not in these numbers, and its effect on `8.7e-5` is
not known. Two differences on the shells of the basis give an idea of its size. An
equilibrium with `MPOL = NTOR = 9` lowers `gamma^2` of `10 5 4` by 11 %, to `3.8e-5`.
Taking the current from `curl B` instead of force balance lowered it by `3.3e-5` in the
earlier run. The force residuals of the solver, at or below `1e-13`, measure the discrete
equations and not this error. Between the 129 surfaces the equilibrium is interpolated: 32
and 44 shells sample it at different radii and agree to 0.01 %, but an error common to both
would not show.

DSHAPE `n = 2`, solved in the same way with its default basis `32 12 0`, gives `2.64e-4` on 64
and 90 shells, 4.9 % below the Zernike value `2.77e-4`. Families 1 and 2 of the QH and the
other cases in the table were not solved with more shells. `vmex --stability` uses the shells
of the basis.

On `10 5 4`, the default, VMEX is 11 to 33 % above the DESC values, whose basis
is not recorded and was probably the same default. The `curl B` values and the
comparison of the two equilibria come from an earlier VMEX equilibrium of this case;
they were not recomputed on this one.

On the QI NFP 2 case DESC itself moves by 25 %
between `M = 9` and `10` (edge `iota` 0.470 and 0.431, against 0.464 in VMEX) and
gives `2.15e-4` at `M = 12`, within 3 % of the force-balance value at `MPOL = 9`.

VMEX checks the range of `m iota + n` over the sampled shells for each
harmonic. A sign change or contact with zero selects the equilibrium's
`curl B` coefficient on every shell for that harmonic. The contact tolerance
is four times machine epsilon times `abs(n)`, so it vanishes for `n = 0`.
For other represented harmonics the force-balance reconstruction divides
by `m iota + n`. A small nonzero denominator can still produce a large
current. Check the sampled detuning and repeat with more radial points
before interpreting a growth rate near a rational surface. On
the QI NFP 2 case at `MPOL = 9` the `(m, n) = (6, -2)` harmonic is resonant on the
`iota = 1/3` surface; solving it there gives a current spike forty to two hundred times the
`curl B` value and a family-1 growth rate of `7e-7` instead of `2.2e-4`.
The QI NFP 4 case is not converged in DESC at `M = 8`. A difference of a factor of
two that appears on AGNI's own 24 x 12 x 8 basis comes from that basis: 12 x 8
angular nodes alias the equilibrium coefficients, and DESC itself gives
`4.8e-5` on it for QH family 0, against the `3.2e-5` of the table.

## Infinite-n ballooning

A ballooning mode has a large toroidal mode number and is localized along a
field line. In the limit `n -> infinity` the ideal-MHD energy principle reduces
to an ordinary differential equation along each line (Connor, Hastie and
Taylor 1978, 1979; for three-dimensional equilibria, Dewar and Glasser 1983).
VMEX solves it in the form of Gaur et al. (2023), with the inertia of Gaur et
al. (2025):

$$
\frac{d}{d\eta}\Big(g\,\frac{dX}{d\eta}\Big) + c\,X = \lambda\,f\,X,
\qquad X(\pm\eta_b) = 0 .
$$

Here `η = θ* - α` is the straight-field-line (PEST) poloidal angle along the
line `α = θ* - ι (φ - ζ0)`, and `η_b = 20π` (20 poloidal turns) by default. With `b = B/B` the unit
vector along the field, `s = ρ²` the normalized toroidal flux,
`B_N = 2|ψ_edge|/a_N²` and `a_N` the effective minor radius (`Aminor_p`), the
code builds

- `g = |b·∇η| s |∇α|² a_N³ B_N / B`, field-line bending,
- `c`, the pressure-curvature drive, proportional to `-dp/dρ` times the
  curvature drift across the line; it vanishes when `p' = 0`,
- `f = s |∇α|² a_N B_N³ / (B³ |b·∇η|) > 0`, inertia.

The factor `s |∇α|² a_N²` is the normalized `|∇α|²` that flux-tube codes call
`gds2`.

`∇α` contains the secular shear term `-ι'(s) (φ - ζ0) ∇s`, so `ζ0` is the
toroidal angle where the radial wavenumber of the mode vanishes (the ballooning
parameter). In an axisymmetric equilibrium `ζ0` drops out, and `α`, the poloidal
angle where the radial wavenumber vanishes, is the ballooning angle `θ_k`. The
largest eigenvalue is

$$
\lambda = \left(\frac{\gamma\,a_N}{v_A}\right)^2,\qquad v_A = \frac{B_N}{\sqrt{\mu_0 \rho_m}},
$$

so a line is unstable when `λ > 0`; a stable line has `λ < 0`, and its value
tends to `0⁻` as the domain grows. The equation is discretized with the
three-point stencil, which gives a symmetric tridiagonal eigenproblem, and the
largest eigenvalue is extrapolated in the step as `(4 λ_h - λ_2h)/3`, as in
COBRAVMEC (Sanchez et al. 2000). Geometry and profiles come from the converged
spectra, read at any `s` from a degree-4 local polynomial in the radius.

## Accuracy and cost

The stencil error is second order in the step and the extrapolated
eigenvalue fourth order (observed orders 2.0 and 4.0 on the s-α model). At 64
points per poloidal turn the extrapolated `λ` is within 1.5e-3 of the grid
limit on the unstable lines measured; below 32 points per turn the
extrapolation is worse than the raw grid.

The length of the line matters more than the grid. A mode where the shear is
low spreads over many poloidal turns, and the boundary condition at `±η_b`
stabilizes it artificially. The table compares three settings with a
60-turn, 128-points-per-turn solve on the two decks of the figures above
(18 surfaces, 8 lines each at `ζ0 = 0`). The error is on the largest `λ` of
the deck and, in brackets, on the worst unstable surface; the time is the
ballooning stage of `vmex --stability` on an Apple M4, fastest of three runs
with the compile cache warm, on a machine under other load.

| `nturns`, `npoints` | DSHAPE error | QI error | DSHAPE time | QI time |
| --- | --- | --- | --- | --- |
| 5, 321 | 30 % (84 %) | 1.2e-3 (54 %) | 3.6 s | 3.5 s |
| 20, 1281 (default) | 4.7e-4 (1.9 %) | 1.2e-3 (1.7 %) | 4.8 s | 5.2 s |
| 40, 5121 | 2e-11 (1.9e-4) | 2e-12 (9.4e-5) | 9.9 s | 7.6 s |

With 5 turns every unstable surface keeps its sign on these decks, but the
growth rates of the low-shear DSHAPE band are read 30 % to 84 % low, and the
s-α first stability boundary moves from 0.611 to 0.628. `ballooning_lambda`
and `run_ballooning` take `nturns` and `npoints` for the accurate setting.

Stable lines have no converged value: `λ` tends to `0⁻` roughly as
`nturns⁻²`, so the magnitude of a negative `λ` is not a stability margin.

Near the axis the result depends on the radial resolution of the
equilibrium. On the NFP 4 QI at `s = 0.16` (`α = π/2`), `λ` is 10 % above its
`ns = 201` value at `ns = 51` and 4 % above at `ns = 101` with the default
degree-4 radial polynomials; with the three-point radial difference of
COBRAVMEC (`radial_order=2`) it is 66 % and 15 % low. Away from the axis the
two agree, and at `ns = 51` the equilibrium itself carries about 4 % at
`s = 0.7`.

For scans in normalized flux, try `ballooning_lambda(..., radial_order="spline")`.
The local polynomials switch stencils halfway between adjacent nodes. Their
radial derivatives can jump there, even changing the sign of the eigenvalue.
The spline option uses cubic splines in flux for the profiles and quintic
splines in its square root for geometry. The drive uses second derivatives
of position, so cubic geometry would leave kinks at the knots. The spline
extends each harmonic across the axis with parity
$(-1)^m$ and converts the live lambda coefficients to the same half mesh as
the wout. The spline weights depend only on the mesh and requested surface,
so gradients with respect to the equilibrium still pass through the tables.

**Checking near-axis scans.** With `ns` radial nodes uniform in flux the first
half-mesh sample is at `s = 0.5/(ns - 1)`. Below it, lambda and the half-mesh
profiles rely on extrapolation or reflection. A smooth curve there can still
have the wrong sign. The field gradient uses second derivatives of the
geometry, so sensitivity can extend beyond the first sample.

1. Record the number of radial intervals from the axis, `s * (ns - 1)`.
   Treat the first few intervals with particular caution.
2. Refine the equilibrium at **fixed physical flux fraction** `s`. Comparing
   the same row number across grids instead compares different surfaces.
3. Increase field-line length at fixed points per turn, then increase the
   points per turn separately. If the changes are comparable to the distance
   from zero, report the sign as unresolved. No fixed row count guarantees
   convergence.

The sampled flux is a static input.
Pass the same option to `ballooning_residual` or `ballooning_growth_rate`
when using these objectives in a radial scan. The default stays at
degree four for comparison with existing calculations.

## Checks

- **COBRAVMEC, three-dimensional.**
  `test_ballooning_matches_frozen_cobravmec_on_3d_qa_seed` compares `λ` on the
  finite-beta QA seed (`ns = 71`, four lines on three surfaces) with COBRAVMEC
  growth rates stored in the test, within `rtol = 2e-2`, using COBRA's
  three-point radial stencil. It runs without the binary.
- **COBRAVMEC, Solovev.** On a VMEX WOUT of the Solovev deck at
  `pres_scale = 3e4` (ns = 49, five surfaces, `α = 60°`), four surfaces agree
  within `rtol = 3e-3`; the innermost, where COBRA's near-axis radial
  differencing dominates, within `6e-2`. The COBRA values are stored in
  `test_ballooning_matches_frozen_cobravmec_on_solovev`, which runs in every
  test run and fails if a geometry coefficient or the normalization is off by
  a factor of two. `test_ballooning_matches_cobravmec` reruns COBRAVMEC with
  `xcobravmec` on `PATH` and `RUN_FULL=1`, checks that it reproduces the stored
  values, and checks that `run_ballooning` returns the compared array.
- **COBRAVMEC on the decks of the figures.** COBRAVMEC was run on VMEX WOUTs of
  `input.DSHAPE_iota_axis_098` (`ns = 201`) and `input.nfp4_QI_finite_beta`
  (`ns = 51`) on the 18 default surfaces, `α = 0` and `π/2`, `ζ0 = 0`. To match
  COBRA, VMEX used its domain (`k_w = 4` and `16`, so
  `nturns = (2 k_w - 1)/(2 NFP)` = 3.5 and 3.875) and its three-point radial
  stencil (`radial_order=2`); the command's default is the five-point stencil.
  On DSHAPE the two codes agree within 0.7 % for `s >= 0.35` and within 3.5 %
  at `s = 0.1`, and both find the same unstable band, `s = 0.2` to `0.25`. On
  QI they agree within 0.5 % (`α = 0`, `s >= 0.36`) and 0.6 % (`α = π/2`,
  `s >= 0.5`). For `s <= 0.3`, where `λ` is about `1e-5`, the relative
  differences are of order one, and VMEX's own three- and five-point values
  differ by as much. COBRA writes no eigenfunction, so the eigenfunction
  shapes are not compared. Five of these rows are stored in
  `test_ballooning_matches_frozen_cobravmec_on_the_stability_decks`
  (`RUN_FULL=1`): DSHAPE at `s = 0.2` and `0.5`, the QI `α = 0` line on both
  sides of its marginal crossing (`s = 0.24` and `0.30`), and the QI peak at
  `s = 0.74`, `α = π/2`.
- **Conversion.** COBRA writes a signed growth rate `g` (positive when
  unstable) normalized as `g² = γ² μ0 ρ R0² / B0²`, so
  `λ = sign(g) g² (a_N B0 / (R0 B_N))²`, with `R0` the mean of `rmax_surf` and
  `rmin_surf` and `B0` from `betaxis` and the axis pressure, as COBRA computes
  it. Nothing is fitted; the factor is `7.0773e-2` on DSHAPE and `4.5341e-2`
  on QI.
- **Mercier.** Mercier's criterion is the long-line limit of the ballooning
  criterion (Dewar and Glasser 1983), so a Mercier-unstable surface has
  `λ ≥ 0` on an unbounded line.
  `test_mercier_unstable_surfaces_are_ballooning_unstable_on_long_lines`
  checks this on `input.li383_low_res` (ns = 16): the clearly Mercier-unstable
  surfaces `s = 0.867` and `0.933` are ballooning-unstable on any line length.
  At the marginal surface `s = 0.2` the mode decays slowly, and a finite line
  and the radial stencil decide the sign: with the default stencil `λ` is
  negative at 6 turns and `+1.3e-6` at 48, with `radial_order=2` it is
  `-4e-6` at 48. The converse does not hold: ballooning modes can be unstable
  where Mercier is stable.
- **s-α model.** `test_s_alpha_stability_boundaries_match_a_shooting_code`
  solves the Connor-Hastie-Taylor equation at shear `s = 1` with the same
  stencil and extrapolation. The second stability boundary is at
  `α = 2.6041` against 2.605 from a shooting code (Bierwage and Chen 2008,
  Table 2), within `rtol = 2e-3`. The first is at 0.611 against 0.608,
  within `rtol = 1e-2`: its marginal mode decays slowly along the line, and the
  boundary falls from 0.628 to 0.611 as the domain grows from 5 to 40 turns.
  This checks the eigensolver and the extrapolation, not the VMEC geometry.
- **Gradients.** `jax.grad` of `ballooning_growth_rate` works through the
  state and the pressure profile and matches central differences to
  `rtol = 1e-6` (`test_grad_wrt_pressure_scale_matches_finite_differences`);
  the s-α test checks `dλ/dα` the same way.

## When to use which

The ballooning check is local and cheap: it tests one high-n mode family on
each surface, needs no wall, and its `λ` and gradient are what the
optimization objectives `ballooning_residual` and `ballooning_growth_rate`
use. It does not see low-n kinks or modes that couple surfaces. AGNI finds
global modes of a given toroidal family, with a conducting wall at the
boundary, but at a bandwidth that cannot represent large `n`. The two answer
different questions, so their growth rates are not comparable in value
(different `n`, different normalizations: `a_N` and `B_N` here, `a` and
`|Psi|/(pi a²)` in AGNI). A configuration should pass both.

## References

- I. B. Bernstein, E. A. Frieman, M. D. Kruskal and R. M. Kulsrud, "An energy
  principle for hydromagnetic stability problems", Proc. R. Soc. Lond. A 244,
  17 (1958), doi:10.1098/rspa.1958.0023.
- J. W. Connor, R. J. Hastie and J. B. Taylor, "Shear, periodicity, and plasma
  ballooning modes", Phys. Rev. Lett. 40, 396 (1978),
  doi:10.1103/PhysRevLett.40.396.
- J. W. Connor, R. J. Hastie and J. B. Taylor, "High mode number stability of
  an axisymmetric toroidal plasma", Proc. R. Soc. Lond. A 365, 1 (1979),
  doi:10.1098/rspa.1979.0001.
- W. A. Newcomb, "Magnetic differential equations", Phys. Fluids 2, 362
  (1959), doi:10.1063/1.1724405.
- R. L. Dewar and A. H. Glasser, "Ballooning mode spectrum in general toroidal
  systems", Phys. Fluids 26, 3038 (1983), doi:10.1063/1.864028.
- R. Sanchez, S. P. Hirshman, J. C. Whitson and A. S. Ware, "COBRA: an
  optimized code for fast analysis of ideal ballooning stability of
  three-dimensional magnetic equilibria", J. Comput. Phys. 161, 576 (2000),
  doi:10.1006/jcph.2000.6514.
- R. Gaur, S. Buller, M. E. Ruth, M. Landreman, I. G. Abel and W. D. Dorland,
  "An adjoint-based method for optimizing MHD equilibria against the infinite-n,
  ideal ballooning mode", J. Plasma Phys. 89, 905890518 (2023),
  doi:10.1017/S0022377823000995; R. Gaur et al., Plasma Phys. Control. Fusion
  67, 125015 (2025), arXiv:2410.04576.
- A. Bierwage and L. Chen, "AWECS: a linear gyrokinetic δf particle-in-cell
  simulation code for the study of Alfvénic instabilities in high-β tokamak
  plasmas", Commun. Comput. Phys. 4, 457 (2008), doi:10.4208/cicp.2008.v4.p457.
