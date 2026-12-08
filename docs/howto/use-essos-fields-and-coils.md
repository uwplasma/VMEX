# Use ESSOS fields, coils and alpha tracing

VMEX and [ESSOS](https://github.com/uwplasma/ESSOS) meet at two Python seams,
each in one direction: the equilibrium crosses as a wout, the coil field as a
tabulated grid. Neither package requires the other; install ESSOS with
`pip install "vmex[coils]"`.

| Direction | Call | Crosses as |
| --- | --- | --- |
| VMEX equilibrium to ESSOS | {func}`~vmex.core.tracing.essos_vmec_field` | wout tables |
| ESSOS coils to VMEX | {meth}`~vmex.core.mgrid.MgridField.from_coils` | cylindrical field grid |

There is no third seam. VMEX owns fixed and free-boundary equilibrium
physics and its diagnostics; ESSOS owns coil geometry, Biot-Savart fields,
particle and field-line tracing and loss diagnostics.

## Hand an equilibrium to ESSOS

```python
import vmex as vj

field = vj.essos_vmec_field("wout_case.nc")   # essos.fields.Vmec
print(field.nfp, field.AbsB([0.5, 0.0, 0.0]), field.surface.gamma.shape)
```

`essos_vmec_field` takes either an in-memory
{class}`~vmex.core.wout.WoutData` or a path to a `wout_*.nc`. An in-memory
equilibrium goes straight to `essos.fields.Vmec.from_arrays`: no file is
written, and gradients flow through the handoff. Keyword arguments pass
through to `essos.fields.Vmec` (`ntheta`, `nphi`, `close`, `range_torus`),
which set the resolution of the `field.surface` ESSOS builds alongside the
field. Non-symmetric (`lasym`) equilibria carry their sine tables across.

ESSOS interpolates the half-mesh tables linearly in `s`, so its two
independent `|B|` channels (`AbsB` from `bmnc`, and `norm(B)` built from
`bsub*`, `gmnc` and the geometry) agree better on finer radial grids. Solve
on the radial grid your diagnostic needs.

The tables themselves cross unchanged: `tests/test_tracing.py` requires the
file and in-memory routes to give identical fields.

## Bring an ESSOS coil field back

VMEX keeps no coil code, and its free-boundary solver consumes only a
magnetic field, so an ESSOS coil set enters through one tabulation:

```python
from essos.coils import Coils

coils = Coils.from_json("coils.json")
coil_field = vj.MgridField.from_coils(coils)          # or pass a BiotSavart
# order=3 gives a tricubic (C1) interpolant, e.g. for guiding-center tracing
res = vj.solve_free_boundary(inp, external_field=coil_field)
```

Unset bounds default to the coil bounding box grown by 10%, and `nfp`
defaults to the coil set's own period count; the CLI equivalent is
`vmex input.case --coils coils.json` ({doc}`free-boundary`). Pass `rmin`/`rmax`/`zmin`/`zmax`
to bracket the plasma more tightly than the coils do, and `ir`/`jz`/`kp` to
set the grid (96, 96, 32 by default). The result is the same in-memory
{class}`~vmex.core.mgrid.MgridField` the mgrid-file lane produces, no
temporary file, and it is reused across every radial stage and hot restart.
`NZETA` must divide `kp`, which is VMEC2000's `mgrid_mod` pairing rule.

Judge the grid where NESTOR uses it, on the plasma boundary:
`examples/vmex_essos_workflow.py` prints the tabulated field's median and
maximum relative error against direct Biot-Savart there. Trilinear
interpolation degrades close to a filament, so a bounding box taken from the
coils is a sampling region, not an accuracy claim.

Tabulation is host-side and keeps no derivative with respect to coil shape.
For coil-shape gradients use
{meth}`~vmex.core.mgrid.MgridField.from_parameterized_cartesian_field`, which
stays inside JAX, or the virtual-casing residual
({doc}`free-boundary`). The reverse of this seam (recovering coils from a
field grid) is a coil-design inverse problem and belongs in ESSOS, not
here.

## Fields inside and outside the plasma

The live equilibrium exposes Cartesian `B()`, `gradB()`, `gradgradB()` and
`gradgradgradB()`, with corresponding VJPs in the originating problem's degrees
of freedom. Use `set_points_xyz(...)` or `set_points_flux(...)` to select
interior evaluation points.

This interior field is also the most accurate way to read an equilibrium. Against an exact
finite-pressure solution, it gives the current 10 to 70 times more accurately than the WOUT file
between s = 0.25 and 0.75, for equilibria from VMEX, VMEC2000 or VMEC++ alike (any WOUT can be
loaded with `vmex.state_from_wout`). Within the first few surfaces of the axis the WOUT current
is better. See {doc}`/explanation/interior-field`.

Tabulated coil and mgrid fields (`MgridField.from_coils`, `from_cartesian_field`, `from_file`,
`from_input`) take `order=1` (trilinear, the VMEC2000-parity default) or `order=3` (tricubic,
C1); see {doc}`free-boundary`.

For an exterior field (`vmex[freeb]`), `vj.VmecExtender.from_file("wout_my_case.nc",
external_field=coils.B)` combines the plasma's virtual-casing contribution with
the supplied coil field. The plasma part is a quadrature over a source grid on
the plasma surface, sized from the boundary's aspect ratio, field periods and
requested digits. Its error grows rapidly near that surface, so where its error
estimate misses the requested digits the call switches to a target-graded
quadrature from virtual-casing-jax ({doc}`/tutorials/exterior-field`);
`with_graded_quadrature()` uses it everywhere. Targets
must also stay away from coil filaments, and an MGRID field has a finite
tabulated domain. The exterior field-line example
(`examples/vmex_fieldline_tracing_finite_beta.py`) traces through the graded
field; a finite trace does not by itself establish magnetic topology. See
{doc}`/explanation/nestor-vacuum` for the derivation.

![Poincare sections of the extended field around finite-beta free-boundary QA equilibria, one with an iota = 1/2 island chain](../_static/figures/readme_extender_islands.webp)

VMEX and ESSOS build the README figure from inputs in `examples/data`.
Install the `vmex[coils,freeb]` extras to regenerate the arrays.
`python docs/_static/figures/sources/make_extender_islands_figure.py --record`
solves `input.LandremanPaul2021_QA_lowres` as a free boundary held by
`ESSOS_biot_savart_LandremanPaulQA.json` at fixed coil currents, with
`p = PRES_SCALE (1 - s)` as in `examples/free_boundary_essos_coils.py`, at
volume-averaged beta 0, 1.02% and 2.18%, and at 1.02% with a 4 kA net toroidal
current (`CURTOR`, current density proportional to `1 - s`). The current lifts
iota from 0.410 to 0.514 at the edge (0.617 on axis), so the iota = 1/2 surface
of the exterior field falls just outside the LCFS. Outside the plasma the field is the
coil Biot-Savart field plus the `VmecExtender` virtual-casing field of the
plasma currents. The plasma part is tabulated once on a 1 cm cylindrical grid
(half a field period, completed by stellarator symmetry) and read through a
tricubic `MgridField`. Table nodes inside the plasma, within 3 mm of it, or
where the quadrature error estimate exceeds 1e-5 carry a neighbour-averaged
continuation of the exterior field.
Field lines launched on the phi = 0 outboard midplane 4 mm to 4.5 cm outside
the LCFS are traced for 1500 m, about 220 toroidal transits.
The script saves the sections and VMEX flux surfaces as
`extender_islands_sections.npz` in `benchmarks/`. To redraw both figures from
the original measurements, download the archived cache there and run the
script without `--record`. [Archived island sections](https://github.com/uwplasma/VMEX/blob/bafc9bf2fa1d6a1f5ed524979f25295402648308/benchmarks/extender_islands_sections.npz)

![Poincare section of the coil field around the vacuum free-boundary QA](../_static/figures/extender_vacuum_islands.webp)

| Case | beta | closed surfaces outside the LCFS | first open seed |
|---|---|---|---|
| vacuum | 0 | to 2.7 cm | 2.9 cm |
| finite beta | 1.02% | to 3.1 cm | 3.3 cm |
| finite beta | 2.18% | to 1.5 cm | 1.6 cm |
| finite beta, 4 kA | 1.02% | island chain to 1.1 cm, surfaces to 2.9 cm | 3.1 cm |

With the current, the lines launched 4 to 11 mm outside the LCFS stay on the
iota = 1/2 chain: each alternates between the lobes on the outboard and inboard
midplane (poloidal positions 0 and 1/2 in the unrolled panel), and on the
inboard side spans 0.03 to 0.93 cm off the LCFS. With two field periods,
iota = 1/2 is resonant with the (m, n) = (4, 2) harmonic, a chain of four
islands; a line visits every other one, and the two not on the midplane launch
line are not seeded. Closed surfaces enclose the chain from 1.3 cm; the
separatrix lies between the seeds at 1.1 and 1.3 cm.

"Closed" means the line crossed phi = 0 on every transit of the 1500 m trace
without leaving the 10 cm neighbourhood of the LCFS; a finite trace does not by
itself prove a flux surface. Near the LCFS the tabulated field inherits the
continuation's error, so the first centimetre of each layer is qualitative:
that includes the width of the island chain, although the chain itself follows
from the edge iota of the VMEX solution crossing 1/2.
The zero-beta extended field equals the coil field and is traced directly.

Joint boundary/coil optimization and the boundary-Schur adjoint remain advanced
workflows with substantial solve costs; they require independent derivative and
final-constraint checks.

## Walk both seams

`examples/vmex_essos_workflow.py` runs the round trip end to end: solve a
fixed boundary, hand it to ESSOS, compare the rotational transform from an
ESSOS field-line trace with the wout's `iotaf`, tabulate the ESSOS coil set,
solve a vacuum free boundary with it, and hand that equilibrium back across
the same seam.

`examples/free_boundary_essos_coils.py` is the dedicated pressure scan on
the coil-held plasma, and `examples/vmex_get_B_outside_plasma.py` queries the
exterior field with coils and virtual casing.

## Trace alpha particles

`vmex --trace` and {func}`~vmex.core.tracing.trace_alphas` trace fusion alphas
in Boozer coordinates with `essos.boozer`; see {doc}`trace-alpha-particles`.

To trace past the LCFS to a wall, {func}`~vmex.core.tracing.essos_tracing_fields`
returns the VMEC field, the exterior field and the wall in one call; see
{doc}`trace-to-the-wall`. For anything else ESSOS does with an equilibrium
(field lines, surfaces, `|B|` queries), use the bare `essos.fields.Vmec` from
{func}`~vmex.core.tracing.essos_vmec_field` above.

## Model and references

The field outside a finite-beta plasma is the coil field plus the field of the plasma currents. By the
virtual-casing principle the latter equals the field of a surface current
$\mathbf{K} = \mathbf{n}\times\mathbf{B}/\mu_0$ on the plasma boundary, evaluated with a Biot–Savart
surface integral, so no volume integral over the plasma is needed. The integral is singular as the
evaluation point approaches the surface, which is why accuracy falls close to the boundary.

- V. D. Shafranov and L. E. Zakharov, *Nucl. Fusion* 12, 599 (1972): the virtual-casing principle.
- S. A. Lazerson, *Plasma Phys. Control. Fusion* 54, 122002 (2012): virtual casing for 3-D toroidal systems.
