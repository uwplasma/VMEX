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
eigensolver (`gamma^2` per family; equilibria solved independently in both codes
from the same boundary and profiles):

| case | DESC | VMEX, force balance | VMEX, `curl B` |
|---|---|---|---|
| AGNI's DSHAPE tokamak, `n = 1, 2, 3` | `8.3e-6`, `2.72e-4`, `2.81e-4` | `6.4e-6`, `2.77e-4`, `2.89e-4` | `1.6e-4`, `4.1e-4`, `6.4e-4` |
| AGNI's QH (`iota` prescribed), families 0, 1, 2 | `3.2e-5`, `6.6e-5`, `6.8e-5` | `3.7e-5`, `7.0e-5`, `7.8e-5` (`ns = 129`) | `4.1e-6`, `4.8e-5`, `4.7e-5` |
| QI, NFP 2, beta 5 %, zero current, family 1 | `1.9e-4`, `2.4e-4`, `2.2e-4` (`M = 9`, `10`, `12`) | `1.8e-4` (`MPOL = 6`), `2.2e-4` (`MPOL = 9`) | `1.9e-4`, `1.6e-4` |
| QI, NFP 4, twice its pressure, families 0, 1 | `5.8e-4`, `4.9e-4` (`M = 8`; `1.8e-3`, `1.7e-3` at `M = 5`) | `5.5e-4`, `7.7e-4` | `4.7e-4`, `4.3e-4` |

On the DSHAPE and QH cases both codes are converged and the equilibria agree
(`iota`, `<|B|>` and `a` to four digits, the Pfirsch-Schlueter amplitude to
0.5 %): the force-balance current is within 2 to 24 % of DESC; `curl B` is off by
up to a factor of eight on the QH case and nineteen on DSHAPE `n = 1`, where its
modes sit next to the axis. On the QI NFP 2 case DESC itself moves by 25 %
between `M = 9` and `10` (edge `iota` 0.470 and 0.431, against 0.464 in VMEX) and
gives `2.15e-4` at `M = 12`, within 3 % of the force-balance value at `MPOL = 9`.

A harmonic whose `m iota + n` changes sign inside the plasma is resonant: its
force-balance Pfirsch-Schlueter amplitude goes as `1/(m iota + n)`, and an
equilibrium with nested surfaces cannot carry that singularity (Newcomb 1959;
it would need a current sheet on the rational surface). VMEX keeps the
equilibrium's own `curl B` value for those harmonics and solves the others. On
the QI NFP 2 case at `MPOL = 9` the `(m, n) = (6, -2)` harmonic is resonant on the
`iota = 1/3` surface; solving it there gives a current spike forty to two hundred times the
`curl B` value and a family-1 growth rate of `7e-7` instead of `2.2e-4`.
The QI NFP 4 case is not converged in DESC at `M = 8`. A difference of a factor of
two that appears on AGNI's own 24 x 12 x 8 basis comes from that basis: 12 x 8
angular nodes alias the equilibrium coefficients, and DESC itself moves from
`3.2e-5` to `4.8e-5` between it and the default basis.

## Infinite-n ballooning

A ballooning mode has a large toroidal mode number and is localized along a
field line. In the limit `n -> infinity` the ideal-MHD energy principle reduces
to an ordinary differential equation along each line (Connor, Hastie and
Taylor 1978, 1979; for three-dimensional equilibria, Dewar and Glasser 1983).
VMEX solves it in the form of Gaur et al. (2023, 2025):

$$
\frac{d}{d\eta}\Big(g\,\frac{dX}{d\eta}\Big) + c\,X = \lambda\,f\,X,
\qquad X(\pm\eta_b) = 0 .
$$

Here `η = θ* - α` is the straight-field-line (PEST) poloidal angle along the
line `α = θ* - ι (φ - ζ0)`, and `η_b = 20π` (20 poloidal turns) by default. With `B_N = 2|ψ_edge|/a_N²`
and `a_N` the effective minor radius,

- `g = |b·∇η| |∇α|² a_N³ B_N / B²` is field-line bending,
- `c` is the pressure-curvature drive, proportional to `-dp/dρ` times the
  curvature drift across the line; it vanishes when `p' = 0`,
- `f = |∇α|² a_N B_N³ / (B² |B·∇η| B) > 0` is inertia.

`|∇α|²` contains the secular shear term `-ι'(s) (φ - ζ0) ∇s`, so `ζ0` is the
toroidal angle where the radial wavenumber of the mode vanishes (the ballooning
parameter; `θ_k` in a tokamak, where it is the same as shifting `α`). The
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

## Checks

- **COBRAVMEC.** `tests/test_stability.py::test_ballooning_matches_cobravmec`
  runs COBRAVMEC on a VMEX WOUT of the Solovev deck at `pres_scale = 3e4` and
  converts its growth rates to this normalization with no fitted factor. Four
  of five surfaces agree within `rtol = 3e-3`; the innermost, where COBRA's
  near-axis radial differencing dominates, within `6e-2`. The test also checks
  that the array in the figure is the one compared. It needs `xcobravmec` on
  `PATH` and `RUN_FULL=1`.
- **s-α model.** `test_s_alpha_stability_boundaries_match_a_shooting_code`
  solves the Connor-Hastie-Taylor equation at shear `s = 1` with the same
  stencil and extrapolation. The second stability boundary is at
  `α = 2.6041` against 2.605 from a shooting code (Bierwage and Chen 2008,
  Table 2), within `rtol = 2e-3`. The first is at 0.611 against 0.608, within
  `rtol = 1e-2`: its marginal mode decays slowly along the line, and the
  boundary falls from 0.628 to 0.611 as the domain grows from 5 to 40 turns.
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
