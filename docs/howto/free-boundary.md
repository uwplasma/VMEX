# Run a free-boundary equilibrium

Set `LFREEB = T` and supply the external field, a MAKEGRID `mgrid` file
with `EXTCUR` currents, or ESSOS coils directly, and VMEC finds the plasma
boundary that balances against it: the last closed flux surface is an
output, not an input.

## From an mgrid file

```text
&INDATA
  LFREEB = T
  MGRID_FILE = 'mgrid_case.nc'
  EXTCUR = 1.0e5  1.0e5  ...     ! one current per coil group
  NVACSKIP = 6                   ! full NESTOR solve cadence
  ...
```

```console
vmex input.case
```

The console shows the VMEC2000 free-boundary output (`In VACUUM` block,
`VACUUM PRESSURE TURNED ON` banner), and the wout gains the free-boundary
metadata (`nextcur`/`extcur`/`curlabel`/`mgrid_mode`) plus the NESTOR
potential and surface fields (`potsin`/`xmpot`/`xnpot`/`*_sur`). A missing
mgrid file is an input error (exit code 5), not a silent fixed-boundary run. The end-to-end example below reads the CTH-like
`mgrid_cth_like.nc`, which is not stored in git; from a source checkout,
fetch it first with `python tools/fetch_assets.py --bundle reference-nc`:

```{literalinclude} ../../examples/free_boundary_mgrid.py
:language: python
```

## From ESSOS coils (no mgrid file)

The solver consumes only a magnetic field. Set
`MGRID_FILE = 'DIRECT_COILS'` and pass an ESSOS coils file:

```console
vmex input.case --coils coils.json
```

The coils' Biot-Savart field is tabulated once into an in-memory
{class}`~vmex.core.mgrid.MgridField` via
{meth}`~vmex.core.mgrid.MgridField.from_coils`, no temporary mgrid file.
In Python the same call takes an `essos.coils.Coils` object directly
({doc}`use-essos-fields-and-coils`). The underlying
{meth}`~vmex.core.mgrid.MgridField.from_cartesian_field` adapter also accepts
ESSOS' `B(points)` protocol, SIMSOPT's `set_points(points); B()` protocol, or
any plain Cartesian callable, and the tabulated field is reused across every
radial stage and hot restart.
`examples/free_boundary_essos_coils.py` runs a beta scan against the
Landreman-Paul precise-QA coil set this way:

```{literalinclude} ../../examples/free_boundary_essos_coils.py
:language: python
```

## Interpolation order of the tabulated field

Every tabulated field ({meth}`~vmex.core.mgrid.MgridField.from_file`,
{meth}`~vmex.core.mgrid.MgridField.from_mgrid_data`,
{meth}`~vmex.core.mgrid.MgridField.from_coils`,
{meth}`~vmex.core.mgrid.MgridField.from_cartesian_field` and
{meth}`~vmex.core.mgrid.MgridField.from_input`) takes `order`:

| `order` | Kernel | Smoothness | Use |
|---|---|---|---|
| `1` (default) | trilinear | C0 value, piecewise-constant gradient | VMEC2000 / MAKEGRID parity; reproduces reference wouts |
| `3` | tricubic Catmull-Rom | C1, third-order accurate | coarse tables, coil optimization, tracing that needs a continuous grad B |

The table is the same; only the kernel changes. On the Landreman-Paul QA
coils tabulated on a 181 x 201 x 64 grid, the error inside the plasma against
direct Biot-Savart is rms 1.8e-5 (max 1.1e-4) trilinear and about 8e-8
tricubic; on a 1 cm tokamak table the trilinear kink gave two converged
boundaries 7 mm apart ({class}`~vmex.core.mgrid.MgridField`). On the
CTH-like deck a tricubic free-boundary solve converges in the same iterations
and takes about 12 % longer.

The CLI and `solve_file` use `order=1`. For the tricubic kernel, build the
field and pass it as `external_field`:

```python
import vmex as vj

inp = vj.VmecInput.from_file("input.case")
field = vj.MgridField.from_input(inp, order=3)   # MGRID_FILE scaled by EXTCUR
result = vj.solve_free_boundary(inp, external_field=field)
coil_field = vj.MgridField.from_coils(coils, order=3)   # ESSOS coils
```

`MgridField.from_input` applies the deck's `EXTCUR` to each coil group's
table, as VMEC2000 does in every `mgrid_mode`.

## Key knobs

- `EXTCUR`, coil-group currents scaling the mgrid field. Entries missing
  for the mgrid's coil groups count as zero, as in VMEC2000; a nonzero entry
  beyond them (a deck written for another mgrid) stops the run, where
  VMEC2000 would silently ignore it. When the first NESTOR update finds the
  vacuum field's circulation differing from the toroidal current by more than
  1 % of R*BTOR (VMEC++'s `I_TOR` check), VMEX warns: the boundary may enclose
  a coil, or the table is not a pure vacuum field.
- `NVACSKIP`, iterations between full NESTOR solves; between them, cheap
  incremental updates reuse the factored potential matrix, and the cadence
  adapts toward convergence ({doc}`/explanation/nestor-vacuum`).
- `--jacobian-retries`, free-boundary recovery after the 75-reset condition
  rebuilds the axis filament and NESTOR structures before continuing
  ({doc}`troubleshoot`).

## Position control for radially unstable coil sets

A plasma carrying net toroidal current has no stable position in a vertical
field that is the wrong size or has too steep a decay index; the iteration then
drifts and never settles. Tokamak codes close the loop with a vertical-field
coil, and VMEX does the same as an opt-in, from the deck or from Python
({doc}`/explanation/position-control` has the physics and the equations).

From a deck, with no Python:

```fortran
  LPOSITION_CONTROL = T     ! VMEX extension; VMEC2000 rejects unknown keys
  POSITION_TARGET   = 1.7199   ! axis radius to hold [m]; <= 0 keeps the initial axis
```

```bash
python examples/free_boundary_position_control.py   # writes the deck's mgrid
vmex output_position_control/input.DIII-D_position_control
```

That deck is the DIII-D-like tokamak whose coil field is 40 mT short of
vertical field. Without control the solve fails (fsq 1.1e-5 after 8000
iterations, axis 23 cm inboard); with `LPOSITION_CONTROL = T` it converges in
3855 iterations and the log reports `B_Z^ctrl = 39.8 mT`. The deck keys are
`LPOSITION_CONTROL` (default `F`), `POSITION_TARGET` (default `0`),
`POSITION_INTERVAL` (default `20`), `POSITION_GAIN` (default `4`) and
`POSITION_NMAX` (default `0`); see {doc}`/reference/vmec2000-compatibility`.

From Python the call is the same, and an explicit argument wins over the deck
(`position_control=False` turns a deck's control off):

```python
from vmex import PositionControl

result = vj.solve_free_boundary_multigrid(
    inp, external_field=field,
    position_control=PositionControl(target=0.98))   # metres; None keeps the initial axis
print(result.position_control.vertical_field)         # the converged B_Z correction [T]
```

```{image} /_static/figures/position_control_deck.webp
:alt: Axis position, feedback vertical field and force residual with and without position control on the 40 mT deficit deck
```

`PositionControl` also takes `integral_gain`, `derivative_gain`, `max_step`,
`deadband` and `measure="boundary"`. `nmax >= 1` adds helical vacuum
harmonics driven by the axis coefficients `R_0n` and `Z_0n`; treat them as
experimental. `result.position_control` holds the amplitudes, targets and the
per-update history (`iteration, fsq, bz..., br..., measured...`).

```{image} /_static/figures/position_control.webp
:alt: Axis position, convergence and recovered vertical field with and without position control
```

`examples/free_boundary_position_control.py` sweeps the offset: a 40 mT
deficit makes the uncontrolled solve fail and a 40 mT excess carries the axis
58 cm outboard, while with control the axis stays within 3.5 mm of its target,
every solve converges, and `B_Z^ctrl` reports the missing field to 0.7 mT.

Control is off by default. A coil set that needs a large correction is a
poor coil set, not a solved one.

## Convergence differences from fixed boundary

The vacuum solve activates only once `fsqr + fsqz <= 1e-3`, so early
iterations run effectively fixed-boundary; expect the residual trace to
change character at the `VACUUM PRESSURE TURNED ON` banner. Free-boundary
ladders carry the active-vacuum state and adaptive `NVACSKIP` across
`NS_ARRAY` stages ({doc}`/explanation/iteration`). On GPUs, the dense NESTOR
factor runs on CPU by design ({doc}`run-on-gpu`).

## Compare finite-pressure equilibria at the same boundary

1. Replay the final free solution as a fixed-boundary solve. Use all signed
   Fourier coefficients of the last closed flux surface, including asymmetric
   terms. Check the normal displacement after aligning angles. Copy the final
   `PHIEDGE`, pressure profile, `NCURR` and current or transform profile.
   Matching `CURTOR` alone leaves the edge current gradient undetermined.
2. Check the plasma and vacuum fields separately. Both must be tangent to
   the surface, with $B_{out}^2-B_{in}^2=2\mu_0 p_{edge}$. At zero edge
   pressure the magnitudes can agree while the tangential directions differ.
   For a comparison without a surface current, check the vector jump too:
   `vj.PlasmaVacuumInterface.from_wout(wout).report(field)` gives the RMS of
   $\mathbf B_{out}\cdot\mathbf n$, the pressure-balance jump and the sheet
   current $\mathbf n\times(\mathbf B_{out}-\mathbf B_{in})$, each relative
   to $|\mathbf B_{in}|$. A NESTOR boundary satisfies the first two but may
   carry a sheet current.
3. Keep the same resolution and start from the free state. Compare the
   interior force residuals before iterating. Fixed boundary normally uses
   the edge spectral constraint scaled by normalized flux $s$ as its
   reference. Active vacuum updates damp the reference by 0.9 per update.
   Equal `TCON0` therefore need not give equal forces. Check a cold start
   too. Repeat with smaller positive `TCON0` on both sides and refine the
   radial and angular grids separately. Record convergence for every solve.
4. Compare shear, well, current and geodesic contributions to Mercier at
   common interior $s$ before taking minima or band averages. The last
   interior full node moves with `NS`. For quasisymmetry and quasi-isodynamic
   objectives, use the same evaluator, angular resolution, harmonic cutoffs
   and flux nodes. Compare at the last shared interior sample before using
   an edge extrapolation.

## Test a weaker spectral constraint (opt-in)
A converged LCFS balances VMEC's spectral-condensation force as well as the vacuum pressure, so `|B|` differs from the coil field by 1e-3 to 1e-2 in VMEC2000, VMEC++ and VMEX alike. `vmex.relax_free_boundary_constraint(inp, result, external_field=field)` restarts a converged state once with `tcon0 = 1e-3`. For an unconverged run with a recorded history, it replays to the minimum only if the final summed force residual exceeds ten times the minimum. Check the returned convergence flag and the field error separately (see `examples/free_boundary_relax_constraint.py`). On vacuum mgrids of simsopt or ESSOS coils the largest `|B|` error against the table at `s = 0.25` falls 1.4e-3 to 1.5e-4 (LP-QA 7 / 12), 1.7e-3 to 5.5e-4 (W7-X 10 / 12) and 2.2e-3 to 5.7e-4 (NCSX 10 / 12), and the LCFS moves 1-8 mm. It stays opt-in: it gives up VMEC2000 parity and `ftol`, and needs `mpol` and `ntor` that resolve the coils. Rms force error `|J x B - grad p| / (B^2 / mu0 a)` from each wout alone at `s = 0.25 / 0.9`:

| case (`mpol` / `ntor`) | VMEC2000 | VMEC++ | VMEX | VMEX relaxed |
|---|---|---|---|---|
| W7-X vacuum, 10 / 12 | 1.2e-2 / 1.7e-2 | 1.2e-2 / 1.8e-2 | 1.2e-2 / 1.7e-2 | 8.1e-4 / 4.5e-3 |
| NCSX deck, 7 / 6 | 3.3e-2 / 6.0e-2 | 3.5e-2 / 6.8e-2 | 3.3e-2 / 6.0e-2 | 4.5e-3 / 2.7e-2 |
| CTH-like deck, 5 / 4 (worse) | 3.3e-3 / 5.6e-3 | 3.2e-3 / 5.7e-3 | 3.3e-3 / 5.6e-3 | 3.6e-3 / 2.9e-2 |

## Differentiability scope

Coil/`extcur` gradients on a specified boundary use the virtual-casing
residual. The coupled NESTOR fixed point is differentiated by
{func}`vmex.core.freeboundary_implicit.solve_free_boundary_implicit`, which
Newton-anchors each converged solve on the coupled plasma--vacuum root
(`refine_tol=1e-10`) and reverse-differentiates there against plasma profiles
and direct coil variables. With `device="auto"` on a GPU host, eager values
and gradients run on the GPU when the solve size favours it and on the CPU
otherwise; under `jax.jit` they run on the CPU. The support contract grades
the path `limited` (no forward JVP; cold compile time, GPU memory and
failed-trial recovery are not ready for routine use): see
{doc}`/reference/capabilities`, and {doc}`/explanation/nestor-vacuum` for the
mechanism.

## Model and references

Outside the plasma the field is $\mathbf{B} = \mathbf{B}_{\rm ext} + \nabla\Phi$ with $\nabla^2\Phi = 0$
and $\mathbf{B}\cdot\mathbf{n} = 0$ on the plasma boundary. NESTOR solves this Neumann problem with a
Green's-function integral equation on the boundary, and the pressure balance
$[\![\,B^2/2\mu_0 + p\,]\!] = 0$ across the boundary moves the plasma surface. Derivation and the
numerical choices: {doc}`/explanation/nestor-vacuum`.

- P. Merkel, *J. Comput. Phys.* 66, 83 (1986): the Green's-function method for the vacuum field.
- S. P. Hirshman, W. I. van Rij and P. Merkel, *Comput. Phys. Commun.* 43, 143 (1986).
