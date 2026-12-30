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
and 3.11 the command solves, runs the ballooning check and writes its output,
then stops with a message naming agnimhd; with `--stability-ballooning off` it
stops before solving. The ballooning check also runs from Python on any version
(see the end of this page).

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
eigenvalue of each family's operator, and the figure. The output ends with one row per family and `case_finite_n.png` beside the
WOUT, or in `--outdir` (shown below for `--stability-resolution 10 5 4`, where
QI family 2 misses the instability and prints the larger-basis note):

```text
 family                                   gamma^2  residual  rho_peak  result
 family 0 (n = 0 + 4k)                +5.5092e-04   1.1e-11      0.61  unstable
 families 1 and 3 (n = ±1 + 4k)       +7.6798e-04   1.6e-11      0.68  unstable
 family 2 (n = 2 + 4k)                -8.3633e-08   5.0e-12      0.13  no instability in the represented space
   No instability found is not a proof of stability. A larger basis may hold one.
   Repeat with more shells and a larger bandwidth, for example --stability-resolution 16 8 4.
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

The equations, normalizations, checks against COBRAVMEC and the s-α model,
and when to use this check or AGNI are in
{doc}`/explanation/ideal-mhd-stability`.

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
| `eta`, `X` | `(1281,)` | `η` [rad] and `X(η)/max|X|` on that line |
| `scan_alpha`, `scan_zeta0`, `scan_lambda` | with `scan` | `λ(α, ζ0)` on `s_top`, `ζ0` [rad] |
| `nfp` | scalar | field periods |

The figure shows `λ_max` against `s` with the marginal line `λ = 0` and the
unstable side shaded, and the eigenfunction of the most unstable line.
`--stability-ballooning scan` adds a third panel on that surface: `λ` on 17 x 17
lines in `α` and in `ζ0` over one field period, or `λ` on 33 lines in `α` for an
axisymmetric equilibrium, where `ζ0` drops out. On a laptop (Apple M4, fastest
of three runs on a machine under other load) the check takes 4.8 s on the
DSHAPE WOUT below and 5.2 s on the QI one, and 5.1 s and 9.4 s with `scan`.
The scan is off by default because on three-dimensional equilibria it about
doubles the cost of the check.

```{figure} ../_static/figures/readme_stability_ballooning_tokamak.webp
:alt: DSHAPE tokamak: lambda per surface, eigenfunction at s = 0.2 on a linear and a log scale, and lambda against the ballooning angle

AGNI's DSHAPE tokamak (`q(0) = 1.02`) is ballooning-unstable for `0.15 <= s <= 0.3`. The
eigenfunction at `s = 0.2` spreads over about eight poloidal turns on each side because the shear is low there,
and is still near `1e-2` within two turns of the ends of the 20-turn line (lower left), which is why it needs a long line. The tokamak is axisymmetric, so `λ` does not
depend on the ballooning angle `θ_k` (lower right).
`λ` is normalized to `a_N` and `B_N`, AGNI's `gamma^2` to `a` and `|Psi|/(pi a^2)`, and they
describe different modes, so the two numbers are not directly comparable.
```

```{figure} ../_static/figures/readme_stability_ballooning_stellarator.webp
:alt: NFP 4 QI at finite beta: lambda per surface, eigenfunction at s = 0.8 on a linear and a log scale, and lambda against field line and zeta0

The finite-beta NFP 4 QI is unstable on every surface scanned, most at `s = 0.8`. Its eigenfunction is localized
within about one poloidal turn on each side (upper right, shown where `|X| > 1e-3`; lower left, the whole line). On that surface
`λ` is positive for every `(α, ζ0)` and peaks along diagonal bands.
```

Both are drawn by
[make_stability_ballooning_figures.py](https://github.com/uwplasma/VMEX/blob/main/docs/_static/figures/sources/make_stability_ballooning_figures.py)
from `examples/data`, the decks of the README's AGNI figures.

## Resolution and cost

`--stability-resolution NRHO MPOL NTOR` sets the radial Legendre-Lobatto shells
over `0.02 <= rho <= 1` and the Fourier bandwidth of the displacement, which is
restricted to the represented space; the angular nodes are `2 MPOL + 16` and
about `2 NTOR + 14` per period, since fewer alias the equilibrium coefficients
into spurious growth. Defaults are `16 8 4` for stellarators and `32 12 0` when
`NTOR = 0`. On `input.nfp4_QI_finite_beta` at twice its pressure, `10 8 4` misses
family 2 (`-6.16e-8`), `12 8 4` gives `1.232e-6` (`-98.7 %`), and `16 8 4` gives
`8.419e-5` (`-9.43 %` vs the `9.296e-5` finer-shell reference on `16 8 4`), within
`15 %` across all three QI families (`8.924e-4`, `2.018e-3`, `8.419e-5`) and AGNI's
QH (`8.491e-5`, `-2.47 %` vs `8.706e-5`), with the vacuum quick-start QH `<= 2.50e-10`.
Because that reference is `16 8 4` on finer energy shells across two unstable
stellarators and one vacuum, matching it within `15 %` is not proof of basis
convergence. The inner cutoff 0.02 is measured: at 0.001 the vacuum QH gives
`gamma^2 ~ 1e-8` on the innermost shell, circular tokamak `n = 1` shifts to
`rho = 0.045`, and DSHAPE `n = 2, 3` rise 5 to 6 % to `2.94e-4` at 48 shells while QI
moves under 0.4 %. On 4 CPU threads, three QI families at `16 8 4` take 74 to 139 s
each (`315 s`, ~5.3 min total, `2.40 GiB` peak RSS); measured WOUT runs:

| case | `gamma^2` | time | peak memory |
|---|---|---|---|
| quick-start vacuum QH (`ns = 16`, `16 8 4`, 4 CPU threads) | `<= 2.50e-10` | part of 668 s 7-family sweep | 2.40 GiB |
| `input.nfp4_QI_finite_beta` at twice its pressure (`16 8 4`, 4 CPU threads) | `8.924e-4`, `2.018e-3`, `8.419e-5` | 315 s (~5.3 min) | 2.40 GiB |
| AGNI's DSHAPE case, `n = 1, 2, 3` (`32 12 0`, 10-core laptop, continuum check) | `6.4e-6`, `2.771e-4`, `2.886e-4` | 79 s | 1.6 GB |

For a quick exploratory pass, `--stability-resolution 10 5 4` takes 17 to 20 s
on a 10-core laptop (3 to 7 s per family), at the risk of missing modes like QI family 2.

Each family's operator is built column by column from AGNI's matrix-free
operator on the represented space and diagonalized as a dense `r x r` matrix,
`r = 3 NRHO (2 MPOL + 1)(2 NTOR + 1)`; it takes `16 r^2` bytes when complex. With
the AGNI commit above the represented basis itself is never formed (a release that
writes it out more than doubles the memory at `(8, 7)`). On the QI case at
twice its pressure, one family at `(8, 7)` peaks at 3.8 GB and 81 s and at
`(10, 9)` (`r = 11970`) at 6.0 GB and 4 min on a 36-core Linux workstation, so the
cubic cost of the eigensolve, not memory, limits the bandwidth. AGNI's matrix-free
Jacobi-Davidson solver (`eigensolver="jd"`) needs a shift above `gamma^2` and a
penalty instead of the restriction to the represented space; at `10 5 4`
it gave `7.68e-4` with a penalty of 100, as the dense solve does, in 19 s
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
  represented space (`rho >= 0.02`, conducting wall, chosen shells and bandwidth).
  Smaller bases can miss modes (`10 5 4` and `10 8 4` miss QI family 2, `8.419e-5`
  at `16 8 4`), and the default uses a finite-basis reference, not a converged limit.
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
  equilibrium; `λ` there converges with `ns`. Its domain is 20 poloidal
  turns, which reads the largest `λ` of both decks above within 1.2e-3 and
  every unstable surface within 2 %; a low-shear mode such as the DSHAPE one
  spreads over many turns, and 5 turns read it up to 84 % low. The accuracy
  section of {doc}`/explanation/ideal-mhd-stability` gives the error and
  cost of each setting.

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
angular nodes. `density=` takes a function of `s`, such as `n_e(s) / n_e(0)`, and weights
AGNI's kinetic energy with it; it changes the size of an unstable `gamma^2`, not
the marginal point.

The map solves for the VMEC angle of each PEST node and certifies the chart:
the root residual must be at most `1e-9` and a lower bound of
`1 + d(lambda)/du` on every surface must exceed `1e-2`. With
`map(pair, extras=True)`, `extras["valid"]` says whether both hold, and
`extras["root_residual"]` and `extras["chart_margin"]` give the numbers. When
`valid` is false, every field of the returned `EquilibriumData` is NaN, so a
growth rate computed from it is NaN rather than finite and wrong; `vmex
--stability` stops with an error instead. `extras["valid"]` is what decides
whether a map was refused. The NaN pattern of a gradient is not: an entry
that does not depend on the map stays 0. The first and second derivatives
through the root are the implicit-function ones at a converged root.
