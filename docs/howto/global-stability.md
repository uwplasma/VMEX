# Run a global ideal-MHD stability analysis

`vmex --stability` runs [AGNI](https://github.com/rahulgaur104/AGNI), a
finite-n ideal-MHD stability solver, on a solved equilibrium. AGNI minimizes
the energy principle with a conducting wall at the plasma boundary (fixed
boundary) and returns, for each toroidal mode family, the most unstable
displacement. It needs the `stability` extra and Python 3.12 or newer
(`pip install "vmex[stability]"`, agnimhd 0.3.1 or later); on older Pythons the
command stops with a message before solving anything.

## Run it

```console
vmex wout_case.nc --stability                           # every family
vmex input.case --stability                             # solve first
vmex wout_case.nc --stability --stability-families 0 1  # some families
vmex wout_case.nc --stability --stability-resolution 10 6 5
```

It prints one row per family and writes `case_finite_n.png` beside the WOUT,
or in `--outdir`:

```text
 family  toroidal modes      gamma^2  residual  rho_peak  result
      0  n = 0 + 4k      +4.0781e-04   4.9e-12      0.61  unstable
      1  n = 1 + 4k      +4.1209e-04   6.2e-12      0.68  unstable
      2  n = 2 + 4k      -8.3642e-08   3.3e-12      0.30  no instability in the represented space
      3  n = 3 + 4k      +4.1209e-04   6.2e-12      0.68  unstable
```

The figure has one row per family. Each row shows the radial displacement
`xi^rho` of that family's most unstable mode at three toroidal planes of a
field period (`phi = 0`, `pi/(2 NFP)` and `pi/NFP`), and its title gives the
family and its `gamma^2`. The amplitude and phase of an eigenvector are
arbitrary, so each row is normalized to its own maximum.

## What the numbers mean

- **Families.** A stellarator with `NFP` field periods couples the toroidal
  harmonics `n = q + NFP k`, so it has `NFP` independent families
  `q = 0 ... NFP-1`. Family `NFP - q` is the complex conjugate of family `q`
  and has the same `gamma^2`, so only `q <= NFP/2` is solved. An axisymmetric
  equilibrium (`NTOR = 0`) decouples every `n`: there a family is one toroidal
  mode number, and the default is `n = 1, 2, 3`. AGNI writes perturbations as
  `exp(i(m v + n phi))`; WOUT harmonics use `exp(i(m u - n v))`, the opposite
  sign of `n`.
- **`gamma^2`** is the squared growth rate in units of `(v_A / a)^2`, with
  `B = |Psi| / (pi a^2)` and unit mass density. Positive is unstable. `a` is the
  effective radius `sqrt(<A>/pi)` of the cross-section area, not `Aminor_p`.
  Values below `1e-9` in magnitude are round-off.
- **residual** is `||H y + gamma^2 y||` of the unit eigenvector of the dense
  eigensolve; it should be far below `|gamma^2|`.
- **`rho_peak`** is where `|xi^rho|` peaks. A stellarator mode that peaks on the
  innermost shell is flagged `at the inner cutoff` (see the limits).

## Resolution and cost

`--stability-resolution NRHO MPOL NTOR` sets the radial shells and the Fourier
bandwidth of the displacement. Stellarators default to `10 5 4` on
Legendre-Lobatto shells over `0.02 <= rho <= 1`, restricted to the represented
Fourier space, with `2 MPOL + 16` poloidal and about `2 NTOR + 14` toroidal
nodes per period; fewer nodes alias the equilibrium coefficients into spurious
growth. Axisymmetric equilibria default to `32 12 0` on AGNI's Zernike basis,
which includes the axis. Measured on a 10-core laptop:

| case | `gamma^2` | time | peak memory |
|---|---|---|---|
| `vmex --test --stability` (solve included) | see the limits | 20 s | 5.3 GB |
| `input.nfp4_QI_finite_beta` at twice its pressure, from the WOUT | the table above | 16 s | 5.4 GB |
| AGNI's DSHAPE case at `ns = 201` (`n = 1, 2, 3`) | `2.77e-5`, `1.17e-4`, `1.86e-4` | 21 s | 1.3 GB |

Memory grows with the represented dimension, about `3 NRHO (2 MPOL + 1)(2 NTOR + 1)`,
and the complex families need twice the real ones.

## Checks

- AGNI ships a DSHAPE tokamak with `q(0) = 1.02` and records `gamma^2 = 2.855e-5`
  for `n = 1`. VMEX solves the same boundary and profiles and gives `2.816e-5`
  at `ns = 128` (`3.36e-5` at `ns = 64`). Evaluated on AGNI's own 64 x 48 Zernike
  grid, the VMEX equilibrium gives `3.10e-5`, `2.10e-4` and `2.52e-4` for
  `n = 1, 2, 3` against AGNI's `2.86e-5`, `2.01e-4` and `2.62e-4`.
- On the NFP = 4 QI case above at `--stability-resolution 10 6 5` (38 s,
  7.7 GB), the dense eigensolve gives `4.494e-4`, `4.899e-4` and `-5.9e-8` for
  families 0, 1 and 2, against `4.507e-4`, `4.877e-4` and `-5.9e-8` from
  shift-invert ARPACK on 32 x 28 nodes.

## Limits

- **No instability found is not a proof of stability.** It means none in the
  represented space: the chosen bandwidth and shells, the families solved,
  `rho >= 0.02` for stellarators, and a conducting wall at the boundary, so
  external modes are not covered. Growth rates usually rise with the
  bandwidth; repeat at a higher `MPOL NTOR` before relying on a result.
- **The equilibrium's current density drives the result.** AGNI takes
  `J = curl B / mu0` of the solved equilibrium, which carries its truncation
  and near-axis error. The quick-start deck of `vmex --test` (a vacuum QH at
  `MPOL = NTOR = 2`) reports `gamma^2` of about `2e-3` in every family, all at
  the inner cutoff: the vacuum has no current, so these come from the
  equilibrium. The same vacuum at `MPOL = NTOR = 6` gives `5.8e-3` at
  `ns = 51` and below `1e-10` in every family at `ns = 201`. On the DSHAPE case
  `gamma^2` moves by 20 % between `ns = 64` and `ns = 128`. Converge the
  equilibrium in `ns` and `MPOL`, `NTOR` before trusting a growth rate.
- Only `LASYM = F`, `LFLIP = F` and the identity `APHI` map are supported. The
  mass density is uniform and the adiabatic index is 5/3.

## From Python

`vmex.core.agni.run_stability` is the command as a function and returns one
record per family. `vmex.core.agni.make_agni_map` maps a converged
`(state, runtime)` pair to an `agnimhd.EquilibriumData` on AGNI's nodes. The
map is traceable and differentiable, so it can be passed to
`agnimhd.growth_rate(..., equilibrium_map=...)` for gradients of `gamma^2`
with respect to the equilibrium.
