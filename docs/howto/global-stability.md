# Run an ideal-MHD stability analysis

`vmex --stability` runs two ideal-MHD checks on a solved equilibrium:

- the infinite-n ballooning check of VMEX itself (`vmex.core.stability`), one
  eigenproblem along each field line, on a scan of flux surfaces;
- a global check with [AGNI](https://github.com/rahulgaur104/AGNI), a finite-n
  stability solver that minimizes the energy principle with a conducting wall
  at the plasma boundary and returns, for each toroidal mode family, the most
  unstable displacement.

The command needs Python 3.12 or newer and AGNI:

```console
pip install "vmex[stability]"                       # agnimhd from PyPI
pip install "agnimhd @ git+https://github.com/rahulgaur104/AGNI@8ce24d787b8737db3e17631670ec5d3144522d38"
```

The second line installs the AGNI commit that VMEX's CI tests. On Python 3.10
and 3.11 the command stops with a message before solving anything; the
ballooning check alone runs from Python on any version (see the end of this
page).

## Run it

```console
vmex wout_case.nc --stability                           # every family
vmex input.case --stability                             # solve first
vmex wout_case.nc --stability --stability-families 0 1  # some families
vmex wout_case.nc --stability --stability-resolution 10 6 5
vmex wout_case.nc --stability --stability-ballooning scan  # add the field-line scan
vmex wout_case.nc --stability --stability-ballooning off   # AGNI only
```

A WOUT is first re-converged at its own `ns` (a few iterations for a WOUT
written by VMEX; `--stability-no-reconverge` skips this). The ballooning check
runs next and prints one row per surface (below). Each AGNI stage then prints a
line: the re-convergence with its force residual before and after, the
resolution with a memory estimate, the mapping to AGNI's nodes, the size and
eigenvalue of each family's operator, and the figure. The output ends with one
row per family and `case_finite_n.png` beside the WOUT, or in `--outdir`:

```text
 family                                   gamma^2  residual  rho_peak  result
 family 0 (n = 0 + 4k)                +5.5092e-04   1.1e-11      0.61  unstable
 families 1 and 3 (n = ±1 + 4k)       +7.6798e-04   1.6e-11      0.68  unstable
 family 2 (n = 2 + 4k)                -8.3633e-08   5.0e-12      0.13  no instability in the represented space
```

The figure has one row per family. Each row shows the radial displacement
`xi^rho` of that family's most unstable mode at three toroidal planes of a
field period (`phi = 0`, `pi/(2 NFP)` and `pi/NFP`; for a tokamak, a quarter
and half a toroidal wavelength apart), titled with the family and `gamma^2`.
Each row is normalized to its own maximum, since an eigenvector's amplitude and
phase are arbitrary.

## What the numbers mean

- **Families.** A stellarator with `NFP` field periods couples the harmonics
  `n = q + NFP k`. Family `NFP - q` is the complex conjugate of family `q`,
  with the same `gamma^2`, so the distinct families are `q = 0 ... NFP/2` and
  each conjugate pair is one row. An axisymmetric equilibrium (`NTOR = 0`)
  decouples every `n`; there a family is one toroidal mode number, default
  `n = 1, 2, 3`. AGNI writes perturbations as `exp(i(m v + n phi))`; WOUT
  harmonics use `exp(i(m u - n v))`, the opposite sign of `n`.
- **`gamma^2`** is the squared growth rate in units of `(v_A / a)^2`, with
  `B = |Psi| / (pi a^2)` and unit mass density. Positive is unstable; below
  `1e-9` in magnitude it is round-off. `a` is the effective radius
  `sqrt(<A>/pi)` of the cross-section, not `Aminor_p`.
- **residual** is `||H y + gamma^2 y||` of the unit eigenvector of the dense
  eigensolve of the whitened operator `H`.
- **result.** A mode whose `xi^rho` peaks on the innermost shell is reported as
  `not resolved near the axis`, with a hint to rerun with more radial shells and
  a WOUT solved at higher `ns`. For an axisymmetric equilibrium each unstable
  mode is solved again with 1.5 times the shells; when `gamma^2` falls below
  0.6 of its value (a continuum mode falls to 0.44) the result is
  `not converged in radial resolution (continuum)`.

## The infinite-n ballooning check

### Model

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
line `α = θ* - ι (φ - ζ0)`, and `η_b = 5π` by default. With `B_N = 2|ψ_edge|/a_N²`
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

### Outputs

The command evaluates 18 surfaces, `s = 0.10, 0.15, ..., 0.95`, with eight
field lines each at `ζ0 = 0` (`α` uniform in `[0, π]`, which covers every line
under stellarator symmetry; `[0, 2π)` for `LASYM = T`). It prints `λ_max`, the
line that reaches it and `stable` or `unstable` for each surface, and writes
`case_ballooning.png` and `case_ballooning.npz` next to the AGNI figure:

| array in `.npz` | shape | meaning |
|---|---|---|
| `s` | `(18,)` | normalized toroidal flux of each surface |
| `alpha` | `(8,)` | field-line labels `α` [rad] |
| `lambda` | `(18, 8)` | `λ` per surface and line, in `(v_A/a_N)²` |
| `lambda_max` | `(18,)` | largest `λ` over the lines of each surface |
| `s_top`, `alpha_top` | scalars | the most unstable line |
| `eta`, `X` | `(321,)` | `η` [rad] and `X(η)/max|X|` on that line |
| `scan_alpha`, `scan_zeta0`, `scan_lambda` | with `scan` | `λ(α, ζ0)` on `s_top`, `ζ0` [rad] |
| `nfp` | scalar | field periods |

The figure shows `λ_max` against `s` with the marginal line `λ = 0` and the
unstable side shaded, and the eigenfunction of the most unstable line.
`--stability-ballooning scan` adds a third panel on that surface: `λ` on 17 x 17
lines in `α` and in `ζ0` over one field period, or `λ` on 33 lines in `α` for an
axisymmetric equilibrium, where `ζ0` drops out. On a laptop (Apple M3 Max)
the check takes 5.1 s on the DSHAPE WOUT below and 6.6 s on the QI one, and
10.6 s and 15.2 s with `scan`. The scan is off by default because on the QI
case it would take the whole command from 25 s to 46 s.

```{figure} ../_static/figures/readme_stability_ballooning_tokamak.webp
:alt: DSHAPE tokamak: lambda per surface, eigenfunction at s = 0.2 and lambda against field line

AGNI's DSHAPE tokamak (`q(0) = 1.02`) is ballooning-unstable for `0.15 <= s <= 0.3`. The
eigenfunction at `s = 0.2` spreads over several poloidal turns because the shear is low there.
```

```{figure} ../_static/figures/readme_stability_ballooning_stellarator.webp
:alt: NFP 4 QI at finite beta: lambda per surface, eigenfunction at s = 0.8 and lambda against field line and zeta0

The finite-beta NFP 4 QI is unstable on every surface scanned, most at `s = 0.8`. On that surface
`λ` is positive for every `(α, ζ0)` and peaks along diagonal bands.
```

Both are drawn by
[make_stability_ballooning_figures.py](https://github.com/uwplasma/VMEX/blob/main/docs/_static/figures/sources/make_stability_ballooning_figures.py)
from `examples/data`, the decks of the README's AGNI figures.

### Checks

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

### When to use which

The ballooning check is local and cheap: it tests one high-n mode family on
each surface, needs no wall, and its `λ` and gradient are what the
optimization objectives `ballooning_residual` and `ballooning_growth_rate`
use. It does not see low-n kinks or modes that couple surfaces. AGNI finds
global modes of a given toroidal family, with a conducting wall at the
boundary, but at a bandwidth that cannot represent large `n`. The two answer
different questions, so their growth rates are not comparable in value
(different `n`, different normalizations: `a_N` and `B_N` here, `a` and
`|Psi|/(pi a²)` in AGNI). A configuration should pass both.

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

## Resolution and cost

`--stability-resolution NRHO MPOL NTOR` sets the radial Legendre-Lobatto shells
over `0.02 <= rho <= 1` and the Fourier bandwidth of the displacement, which is
restricted to the represented space; the angular nodes are `2 MPOL + 16` and
about `2 NTOR + 14` per period, since fewer alias the equilibrium coefficients
into spurious growth. Defaults are `10 5 4` for stellarators and `32 12 0` when
`NTOR = 0`. The inner cutoff 0.02 is measured: at AGNI's default of 0.001 the
vacuum QH gives `gamma^2` of about `1e-8` in every family on the innermost
interior shell, the circular tokamak's `n = 1` continuum mode gives way to a mode
at `rho = 0.045`, and DSHAPE `n = 2, 3` rise to `2.94e-4` at 48 shells, 5 to 6 %
above AGNI's benchmark, while the QI families move by less than 0.4 %. The
near-axis lobe of the DSHAPE `n = 2` mode stays at `rho = 0.04` for every cutoff
from 0.01 down to 0.0003. Measured on a 10-core laptop, from the WOUT:

| case | `gamma^2` | time | peak memory |
|---|---|---|---|
| quick-start vacuum QH (`vmex --test --stability`, solve and `--plot` figures included) | below `1e-10` | 20 s | 3.0 GB |
| `input.nfp4_QI_finite_beta` at twice its pressure, from the WOUT | the table above | 17 s | 2.0 GB |
| AGNI's DSHAPE case, `n = 1, 2, 3`, from the WOUT, with the continuum check | `6.4e-6`, `2.771e-4`, `2.886e-4` | 79 s | 1.6 GB |

Of these, the dense eigensolves take 3 to 7 s per family, the mapping to AGNI's
nodes 1 to 4 s and re-converging a VMEX WOUT under 2 s; the rest is start-up
and compilation.

Each family's operator is built column by column from AGNI's matrix-free
operator on the represented space and diagonalized as a dense `r x r` matrix,
`r = 3 NRHO (2 MPOL + 1)(2 NTOR + 1)`; it takes `16 r^2` bytes when complex. With
the AGNI commit above the represented basis itself is never formed (a release that
writes it out more than doubles the memory at `(8, 7)`). On the QI case at
twice its pressure, one family at `(8, 7)` peaks at 3.8 GB and 81 s and at
`(10, 9)` (`r = 11970`) at 6.0 GB and 4 min on a 36-core Linux workstation, so the
cubic cost of the eigensolve, not memory, limits the bandwidth. AGNI's matrix-free
Jacobi-Davidson solver (`eigensolver="jd"`) needs a shift above `gamma^2` and a
penalty instead of the restriction to the represented space; on the default
basis it gave `7.68e-4` with a penalty of 100, as the dense solve does, in 19 s
and 1.8 GB on the laptop against 10 s and 1.3 GB for the dense solve.

`gamma^2` depends on the resolution. On the QI case it rises with the bandwidth
(families 0 and 1: `5.5e-4`, `7.7e-4` at `(5, 4)`; `6.4e-4`, `8.5e-4` at
`(6, 5)`, 32 s and 2.1 GB; `7.8e-4`, `1.4e-3` at `(7, 6)`, about 75 s) and changes by 3 % from
10 to 20 shells and by 1 % from `ns = 45` to `91`. On DSHAPE, `n = 2` and
`n = 3` change by 1 % and 3 % from 32 to 48 shells; at 48 shells and `ns = 201`
they are `2.797e-4` and `2.801e-4`, against `2.7706e-4` and `2.7911e-4` in AGNI's
own benchmark on a 96 x 96 Zernike grid. Before relying on a growth rate, rerun
at a higher bandwidth and with more shells.

## Limits

- **No instability found is not a proof of stability.** It means none in the
  represented space: the bandwidth and shells used, `rho >= 0.02`, and a
  conducting wall at the boundary, so external modes are not covered.
- **Marginal modes at rational surfaces.** Ideal MHD has a continuous spectrum
  that accumulates at `gamma^2 = 0` on each rational surface, and a radial
  discretization can push it slightly positive. A mode localized at a rational
  surface whose `gamma^2` falls about fourfold when the shells double is this
  discretization error, not an instability. The zero-pressure circular tokamak
  `input.circular_tokamak` (`q` from 1.11 to 4) is an example: its `n = 1` mode
  at `q = 2` gives `2.6e-4`, `6.0e-5` and `1.6e-5` at 16, 32 and 64 shells, as
  expected of a zero-pressure tokamak with `q > 1` and a wall at the boundary,
  which ideal theory predicts stable. The command checks this itself for
  axisymmetric equilibria; for stellarators, where a second solve would double
  the cost, rerun with more shells by hand.
- AGNI supports only `LASYM = F`, `LFLIP = F` and the identity `APHI` map. The
  mass density is uniform and the adiabatic index is 5/3.
- The ballooning check needs `ι ≠ 0` and `ns >= 5`. Without `scan` it samples
  `ζ0 = 0` only, which can under-report `λ_max` on a three-dimensional
  equilibrium. Surfaces near the axis carry the radial noise of the
  equilibrium; `λ` there converges with `ns`. Its domain is 5 poloidal turns:
  an unstable mode is converged by about three, while a low-shear mode such as
  the DSHAPE one above reaches the domain ends and moves with `nturns`.

## From Python

`vmex.core.ballooning_run.run_ballooning(state, runtime, path, scan=False)`
is the ballooning check of the command, with no AGNI needed; `path` is the
file stem of the figure and arrays.
`vmex.core.stability.ballooning_lambda` returns `λ` on any surfaces and lines
and is traceable, and `ballooning_eigenfunction` returns `(η, X, λ)` for one
line.

`vmex.core.agni.run_stability` is the command as a function and returns one
record per family. `vmex.core.agni.make_agni_map` maps a converged
`(state, runtime)` pair to an `agnimhd.EquilibriumData` on AGNI's nodes, in the
PEST coordinates AGNI expects (`rho = sqrt(s)`, the straight-field-line poloidal
angle and the geometric toroidal angle). It is
traceable and differentiable, so it can be passed to
`agnimhd.growth_rate(..., equilibrium_map=...)` for gradients of `gamma^2`;
`force_balance=True` selects the force-balance current, which needs uniform
angular nodes.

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
