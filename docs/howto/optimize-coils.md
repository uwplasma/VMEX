# Optimize coils for an equilibrium

`vmex --coils` optimizes modular coils for the boundary of an equilibrium. Given a
`wout_*.nc` it writes the coils, the normal field they leave on the boundary and
the checks a coil designer needs, with defaults that scale with the size of the
plasma. The coil
geometry, the Biot-Savart field and the penalty functions are ESSOS's; VMEX adds
the command, the scaled defaults, the report and the figures.

## Run it

```console
vmex wout_case.nc --coils              # 4 coils per half period, order 5, 500 evaluations
vmex input.case --coils                # solve first, then optimize
vmex wout_case.nc --coils --coils-count 3 --coils-order 6 --coils-max-evaluations 800
vmex wout_case.nc --scale --coils      # scale to ARIES-CS size first
```

`--coils` followed by a path keeps its older meaning: an ESSOS coils file that
supplies the external field of a free-boundary deck ({doc}`free-boundary`).

The terminal shows the starting radius, limits, weights and evaluation budget.
Long stages report elapsed time every five seconds. With an ESSOS version that
supports progress callbacks, accepted iterations also report the evaluation count
and objective, followed by the optimizer's reason for stopping. `--quiet` suppresses
these updates. A finite fit can still exhaust its budget or miss its targets.

The bundled Landreman-Paul QA deck on a 9 and 17 surface ladder gave
the following results on CPU. The fit reached its evaluation budget and
missed the requested plasma clearance by 1.2 mm. L-BFGS-B can finish a
line search beyond the requested budget.

```text
 |B.n|/|B| on the boundary: mean 0.00102, max 0.00897
 Coil length: 4.478 to 4.48 m (limit 4.712); max curvature 4.759 1/m (limit 5)
 Min coil-coil distance: 0.1042 m (limit 0.1); min coil-boundary distance: 0.2988 m (limit 0.3); linking number 0
 Coil penetration check: 0 of 16 coils have sampled points inside the plasma boundary.
 On-axis |B|: 1.006 T from the coils against 1.006 T in the wout (direction cosine 1.0000), from currents of up to 3.392e+05 A
```

## Options

Every threshold is a length or a curvature, so the defaults scale with the major
radius `R` of the boundary (its `m = n = 0` coefficient) and need no change at
another size.

| flag | default | what it sets | cost |
|---|---|---|---|
| `--coils-count N` | 4 | coils per half field period, `2 N_fp N` in all | pair terms grow as `(N N_fp)^2` |
| `--coils-initial-radius M` | automatic | radius of each starting circle [m], strictly between 0 and R | none |
| `--coils-order K` | 5 | Fourier order of each coil coordinate | small |
| `--coils-max-evaluations N` | 500 | L-BFGS-B evaluations of the objective and its gradient, about 1.1 per iteration | linear in `N` |
| `--coils-max-length L` | `3 pi R / 2` | coil length [m] target maximum | none |
| `--coils-max-curvature K` | `5 / R` | curvature [1/m] target maximum | none |
| `--coils-min-distance D` | `R / 10` | coil-coil distance [m] target minimum | none |
| `--coils-min-surface-distance D` | `0.3 R` | coil-boundary distance [m] target minimum | none |
| `--scale`, `--scale-target axis` | off, `volavgB` | scale the equilibrium first ({doc}`scale-a-configuration`) | none |
| `--outdir DIR` | next to the input | where the files go | none |

The `2 N_fp N` coils start as circles centered on a ring of radius `R`.
The default radius is `R / 2` when these circles enclose the sampled plasma sections.
Otherwise VMEX adds a margin of `0.05 R` to the largest sampled section radius,
capped at half the remaining distance to the toroidal axis. An explicit initial
radius overrides this choice. The length, curvature and spacing targets stay fixed.

For a wout input, `--scale` applies before any coil settings in metres. The equilibrium is scaled in
memory to ARIES-CS size (`<B> = 5.8646 T`, `a = 1.7044 m`, or two factors `B R`)
and the scaled wout is written beside the coils, so the coil currents and the
wout are consistent and the thresholds follow the new `R`.

## What is optimized

ESSOS's L-BFGS-B minimizes the sum of five dimensionless terms, with the weights
in the last column:

| term | definition | weight |
|---|---|---|
| normal field | mean `\|B.n\|/\|B\|` on the boundary, `30 x 30` points per half period | 1 |
| length | excess above 95% of the length target | 10 |
| curvature | excess above 95% of the curvature target | 10 |
| coil-coil distance | shortfall below 105% of the spacing target | 100 |
| coil-boundary distance | shortfall below 105% of the clearance target | 100 |

Here `B` is the coil field alone. The absolute normal error is invariant
under a common nonzero current multiplier. After fitting, ESSOS matches
the toroidal mean on-axis field magnitude to the wout. VMEX chooses the
common sign so the sampled field direction cosine is nonnegative. These
aggregate checks do not imply pointwise agreement along the axis.

The weights come from a sweep on the Landreman-Paul QA (200 iterations, 4 coils
per half period); the other two equilibria below behave the same way.

| weights (normal field, length, curvature, coil-coil, coil-boundary) | mean `\|B.n\|/\|B\|` | coil-coil [m] | coil-boundary [m] | linking number |
|---|---|---|---|---|
| 1, 1, 1, 1, 1 | 7.8e-4 | 0.090 | 0.286 | 0 |
| **1, 10, 10, 100, 100** | **8.0e-4** | **0.106** | **0.294** | **0** |
| 1, 1, 1, 100, 1000 | 2.5e-3 | 0.094 | 0.297 | 10 |
| 1, 1, 1, 1000, 1000 | 7.5e-4 | 0.101 | 0.301 | 0 (curvature 3 % over) |

With unit weights the coils end 10 % inside the coil-coil limit. On the QH and
QI equilibria below the same weights give linking numbers of 24 and 4: the optimization
passes coils through each other, which the report counts. Some weight sets give
linked coils even with large distance weights, so check the linking number of
every set of coils.

The same ingredients are in SIMSOPT (`SquaredFlux`, `CurveCurveDistance`,
`CurveSurfaceDistance`, `LpCurveCurvature`), DESC (`QuadraticFlux`,
`CoilSetMinDistance`) and FOCUS. The thresholds here are SIMSOPT's stage-two
values in units of `R`.

## Outputs

Next to the input (or in `--outdir`), named after the wout:

- `*_coils.json` is an ESSOS coils file (`essos.coils.Coils.from_json`, or
  `vmex input.case --coils *_coils.json` for a free-boundary run).
- `*_coils_summary.json` holds the settings and thresholds, the weights, the
  mean and maximum `|B.n|/|B|` on a `64 x 64 N_fp` grid, the length and largest
  curvature of each base coil, their currents, the minimum coil-coil distance
  (exact between the closed polylines, ESSOS `coil_separation`), the minimum
  coil-boundary distance (coil points against the boundary grid), the linking
  number, the on-axis field of the coils and of the wout, the optimizer's
  iterations and evaluations, the wall times and the versions.
- `*_coils.png` has four panels: `B.n/|B|` on the boundary over one period, the
  terms of the objective against the iteration, the length and curvature of each
  coil against their limits with the two minimum distances in the title, and a
  top view.
- `*_coils_3d.png` shows the assembly and the same boundary without coils.
  Both views use a sequential square-root scale for `|B.n|/|B|`. The tube
  width is illustrative. See also [Wechsung et al., Fig. 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC9060451/).
- `*_coils_boundary.vts` is the full plasma boundary in ParaView. Color by
  `B_dot_n_over_B` for the signed normal field divided by the field magnitude,
  or `B_coils_T` for the magnitude of the coil field in tesla.
- `*_coils.vtu` contains one closed polyline per physical coil, with its
  zero-based `coil_id` and signed `current_A` in amperes. `B_mutual_T` is the
  magnitude in tesla of the field from the other coils at each point. The
  receiving filament is excluded because its self-field is singular on its
  centerline. Use ParaView's **Tube** filter to give the polylines thickness.

Projected curves can overlap. Check `coils_with_samples_inside_boundary` in the
summary for coil points inside the plasma. A positive count warrants rejecting
the design. A zero count cannot exclude intersections between samples. The
reported distances refer to filaments and omit the winding pack.

![vmex --coils output for the Landreman-Paul QA: normal field, objective terms, coil limits and top view](../_static/figures/optimize_coils.webp)

## Quality and cost

Reference runs with the original `R / 2` seed on all three bundled decks (`examples/data`), 500 evaluations (400 to 450 iterations), 4 coils per half period,
ESSOS with JAX 0.12.1 on a Linux workstation. Warm and cold are the run time
with and without the persistent compilation cache on one RTX A4000; the CPU column is eight
cores of a loaded 36-core node, one JAX device, cold cache. Peak memory is 1.0 to 1.7 GB.

| equilibrium | coils | mean / max `\|B.n\|/\|B\|` | longest coil / limit [m] | max curvature / limit [1/m] | coil-coil / limit [m] | coil-boundary / limit [m] | A4000 warm / cold | 8 CPU cores |
|---|---|---|---|---|---|---|---|---|
| Landreman-Paul QA, `N_fp = 2`, aspect 6 | 16 | 6.6e-4 / 5.7e-3 | 4.71 / 4.71 | 4.66 / 5.00 | 0.103 / 0.100 | 0.293 / 0.300 | 13 s / 40 s | 99 s |
| Landreman-Paul QH, `N_fp = 4`, aspect 8 | 32 | 9.1e-3 / 7.1e-2 | 64.5 / 64.4 | 0.369 / 0.366 | 1.30 / 1.37 | 3.24 / 4.10 | 17 s / 55 s | 146 s |
| `nfp2_QI`, `N_fp = 2`, aspect 8 | 16 | 6.1e-3 / 5.1e-2 | 4.72 / 4.71 | 5.03 / 5.00 | 0.096 / 0.100 | 0.258 / 0.300 | 14 s / 38 s | 103 s |

The QI deck now starts with larger circles to clear its sampled boundary. Its row above is historical.
The QH wout is the reactor-scale deck (`R = 13.7 m`), so its lengths are in metres of that size; the
linking number is 0 in all three. One iteration costs about 0.2 s on eight CPU cores and 0.015 s on the GPU for the QA. VMEX asks
JAX for one CPU device: ESSOS's own default of one device per core took 174 s against 95 s on the QA, with twice
the memory, because an optimization runs on one device. Runs differ in the last digit between devices and between
repeats on a GPU.

SIMSOPT's `stage_two_optimization.py` on the same QA boundary (`input.LandremanPaul2021_QA`, 4 coils,
order 5, its weights, 400 iterations) leaves a mean `|B.n|/|B|` of
1.4e-3 and a maximum of 5.4e-3, coils of 4.1 to 4.5 m with curvature up to 4.84, a coil-coil
distance of 0.1000 and a coil-boundary distance of 0.2999. The optimization here spends the whole
length budget and ends with half the mean error (2.2 times lower) at the same maximum, with the coil-coil distance above its limit and the coil-boundary
distance 2 % below it. This run takes 99 s on eight CPU cores, and 13 s warm and 40 s cold on one A4000
(table above). On the QH boundary scaled to `R = 1`, the same SIMSOPT example with 2, 3 and 4 coils per half
period leaves 3.7e-2, 4.2e-2 and 4.5e-2 with curvature up to 12 to 18 against a threshold of 5; this optimization leaves 9.1e-3
within 1 % of the curvature limit.


The targets are soft. The QA fit meets all four within 2%. The QH and QI
fits trade clearance for lower field error and end `0.24 R` and `0.26 R` away.
Lowering `--coils-min-surface-distance` to `0.2 R` (2.7 m) takes the QH to a mean
error of 2.5e-3, and `0.15 R` to 2.2e-3. The coil length is saturated in all three cases (the limit `3 pi R / 2`
is 1.5 times a circle of radius `R / 2`), so a larger `--coils-max-length` buys normal field. The
QH carries 32 coils at the default count; with 16 (`--coils-count 2`) the optimization is as good
at the default distance (1.4e-2 against 1.5e-2 at 200 iterations) but less reliable at `0.15 R`.

The L-BFGS-B history converges slowly: on the QA the mean error is 1.3e-3, 8.0e-4,
6.5e-4 and 6.1e-4 after 100, 200, 400 and 800 iterations, and on the QI 1.7e-2,
8.7e-3, 6.2e-3 and 5.2e-3. 400 is the SIMSOPT example's budget. The summary records the evaluations and iterations used.

## Check the plasma the coils hold

The summary measures the field on the boundary, not the plasma the coils would
hold. Two commands close the loop: a free-boundary solve in the coil field, then a
trace of that equilibrium. Copy the deck of the equilibrium and set
`LFREEB = T`, `MGRID_FILE = 'DIRECT_COILS'`, `NZETA = 16` and the `PHIEDGE` of the
wout:

```console
vmex wout_case.nc --coils
vmex input.free_case --coils case_coils.json     # free-boundary solve in the coil field
vmex wout_free_case.nc --trace
```

On the QA above (`MPOL = NTOR = 6`, `NS_ARRAY = 31`, `FTOL_ARRAY = 1e-12`) the
free-boundary solve converges to `fsq` 1e-12 in 71 s on eight CPU cores. Its LCFS
lies 1.4 mm (mean) and 4.5 mm (maximum) from the cross-sections of the target
(`a = 16.8 cm`), the rotational transform is 0.4211 on axis and 0.4156 at the edge
against 0.4229 and 0.4158, and the volume differs by 0.03 %. Then 1,000 alphas born
at `s = 0.25`, scaled to ARIES-CS size and followed for 10 ms: 0 of 1,000 are lost in
the target wout and 24 (2.4 ± 0.5 %) in the equilibrium held by the coils. A mean
normal field of 6.5e-4 opens prompt losses in a QA that loses none, and the
resolution of the free-boundary wout adds to it ({doc}`trace-resolution`). Treat
the coils as a starting point for a design that is checked this way.

`--trace` follows the Boozer field of a wout, so it cannot trace in the coil field
itself, and `--coils` does not chain it. ESSOS can (`essos.dynamics.Tracing` on the
`BiotSavart` field of the coils, as in {doc}`trace-resolution`); it needs births on a
flux surface of the wout, and for alphas coils scaled to reactor size, with lengths
times `R_s` and currents times `B_s R_s`. The field-line check is not part of the
command either: use `essos.dynamics.Tracing` with a field-line model.


## From Python

```python
import vmex as vj

result = vj.optimize_coils("wout_case.nc", coils_per_half_period=4, max_evaluations=500)
print(result.summary["mean_abs_B_dot_n_over_B"], result.summary["linking_number"])
result.save("figs/case")                      # figs/case_coils.json, figs/case_coils_summary.json
result.save_vtk("figs/case")                  # figs/case_coils_boundary.vts, figs/case_coils.vtu
vj.plot_coils(result, "figs", name="case")    # the two figures
```

`optimize_coils` accepts a path or a {class}`~vmex.core.wout.WoutData` and returns
a {class}`~vmex.core.coils.CoilResult` with the ESSOS `Coils`, the summary, the
objective history and `B.n/|B|` on the report grid. The optimization is not differentiated
through the equilibrium: for single-stage design of plasma and coils see
{doc}`optimize-a-boundary` and the single-stage examples.
