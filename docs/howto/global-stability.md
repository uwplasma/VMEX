# Run a global ideal-MHD stability analysis

`vmex --stability` runs [AGNI](https://github.com/rahulgaur104/AGNI), a
finite-n ideal-MHD stability solver, on a solved equilibrium. AGNI minimizes
the energy principle with a conducting wall at the plasma boundary (fixed
boundary) and returns, for each toroidal mode family, the most unstable
displacement. It needs Python 3.12 or newer and AGNI:

```console
pip install "vmex[stability]"                       # agnimhd 0.3.1 or later from PyPI
pip install "agnimhd @ git+https://github.com/rahulgaur104/AGNI@8ce24d787b8737db3e17631670ec5d3144522d38"
```

The second line installs the AGNI commit that VMEX's CI tests. On Python 3.10
and 3.11 the command stops with a message before solving anything.

## Run it

```console
vmex wout_case.nc --stability                           # every family
vmex input.case --stability                             # solve first
vmex wout_case.nc --stability --stability-families 0 1  # some families
vmex wout_case.nc --stability --stability-resolution 10 6 5
```

A WOUT is first re-converged at its own `ns` (a few iterations for a WOUT
written by VMEX; `--stability-no-reconverge` skips this). Each stage prints a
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

## The current density

AGNI's drive is the equilibrium current. VMEX builds it from force balance on
each flux surface: `J^rho = 0`, `J x B = grad p` and `div J = 0` fix the
Pfirsch-Schlueter current from the pressure gradient and the geometry, mode by
mode within the equilibrium's Fourier range, and the net current per surface
comes from the deck's current profile (`NCURR = 1`) or from the solved field
(`NCURR = 0`). The pointwise `curl B` of a truncated equilibrium carries
truncation error, largest near the axis, which AGNI reads as a drive: the
quick-start vacuum QH deck of `vmex --test` gave `gamma^2` of about `2e-3` in
every family with `curl B` and gives below `1e-10` with the force-balance
current. On the DSHAPE tokamak the two currents agree to `1e-3` away from the
axis and the edge.

In three dimensions the force-balance current is the better of the two but not
exact. On AGNI's QH case (its DESC export, `qh_lowres_24x12x8`), solved by VMEX
from the same boundary and profiles at `MPOL = NTOR = 9`:

| | `ns = 65` | `ns = 129` | DESC |
|---|---|---|---|
| rms of the surface-varying `sqrtg J^phi`, force balance | `5.03e4` | `5.06e4` | `5.06e4` |
| same, `curl B` | `6.26e4` | `5.09e4` | |
| `gamma^2` on AGNI's 24 x 12 x 8 basis, force balance | `6.3e-5` | `9.2e-5` | `4.8e-5` |
| same, `curl B` | `1.2e-5` | `7.6e-6` | |
| `gamma^2` of families 0 and 1 at the default resolution, force balance | `4.0e-5`, `7.03e-5` | `3.8e-5`, `7.03e-5` | |
| same, `curl B` | `2.3e-5`, `4.9e-5` | `6.9e-6`, `4.9e-5` | |

The force-balance current reproduces DESC's Pfirsch-Schlueter amplitude at
both `ns` and its growth rates change little with `ns`; `curl B` reaches that
amplitude only at the higher `ns` and its growth rates move by factors of three.
Neither reproduces DESC's `gamma^2` on that case better than within a factor of
two: this mode sits near the shearless `iota = 1` surface, where the
Pfirsch-Schlueter current is close to resonant. On the finite-beta QI case at
`MPOL = NTOR = 5` the two currents differ by 85 % of the largest value and
`gamma^2` of family 0 is `5.5e-4` with force balance against `4.1e-4` (`ns = 45`)
and `4.7e-4` (`ns = 91`) with `curl B`.

## Resolution and cost

`--stability-resolution NRHO MPOL NTOR` sets the radial Legendre-Lobatto shells
over `0.02 <= rho <= 1` and the Fourier bandwidth of the displacement, which is
restricted to the represented space; the angular nodes are `2 MPOL + 16` and
about `2 NTOR + 14` per period, since fewer alias the equilibrium coefficients
into spurious growth. Defaults are `10 5 4` for stellarators and `32 12 0` when
`NTOR = 0`. Measured on a 10-core laptop, from the WOUT:

| case | `gamma^2` | time | peak memory |
|---|---|---|---|
| quick-start vacuum QH (`vmex --test --stability`, solve and `--plot` figures included) | below `1e-10` | 20 s | 4.5 GB |
| `input.nfp4_QI_finite_beta` at twice its pressure, from the WOUT | the table above | 17 s | 4.2 GB |
| AGNI's DSHAPE case, `n = 1, 2, 3`, from the WOUT, with the continuum check | `6.4e-6`, `2.771e-4`, `2.886e-4` | 79 s | 2.0 GB |

Of these, the dense eigensolves take 3 to 7 s per family, the mapping to AGNI's
nodes 1 to 4 s and re-converging a VMEX WOUT under 2 s; the rest is start-up
and compilation.

`gamma^2` depends on the resolution. On the QI case it rises with the bandwidth
(families 0 and 1: `5.5e-4`, `7.7e-4` at `(5, 4)`; `6.4e-4`, `8.5e-4` at
`(6, 5)`, 32 s and 6.1 GB; `7.8e-4`, `1.4e-3` at `(7, 6)`, about 75 s) and changes by 3 % from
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
- Only `LASYM = F`, `LFLIP = F` and the identity `APHI` map are supported. The
  mass density is uniform and the adiabatic index is 5/3.

## From Python

`vmex.core.agni.run_stability` is the command as a function and returns one
record per family. `vmex.core.agni.make_agni_map` maps a converged
`(state, runtime)` pair to an `agnimhd.EquilibriumData` on AGNI's nodes. It is
traceable and differentiable, so it can be passed to
`agnimhd.growth_rate(..., equilibrium_map=...)` for gradients of `gamma^2`;
`force_balance=True` selects the force-balance current, which needs uniform
angular nodes.
