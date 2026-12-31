# Solve a free boundary with all three interface conditions

At a plasma-vacuum interface three conditions hold on the boundary (Conlin et
al. 2024, arXiv:2412.05680, Section 3, Eqs. 2-4):

1. $\mathbf B_{out}\cdot\mathbf n = 0$,
2. $|\mathbf B_{out}|^2 = |\mathbf B_{in}|^2 + 2\mu_0 p$,
3. $\mathbf n\times(\mathbf B_{out}-\mathbf B_{in}) = \mu_0\mathbf K$,

with $\mathbf B_{out}$ the coil field plus the plasma's own field from virtual
casing. NESTOR satisfies the first two and may leave an edge sheet current
$\mathbf K$ (check one with `vj.PlasmaVacuumInterface.from_wout(wout).report(field)`).
`vj.solve_free_boundary_three_terms` minimizes all three with
$\mathbf K = 0$:

```python
import vmex as vj

result = vj.solve_free_boundary_three_terms(inp, external_field=field)
print(result.residuals)       # RMS B.n, pressure balance and sheet current, relative to |B|
wout = result.equilibrium.wout
```

`inp` is a free-boundary deck and `field` anything the free-boundary solvers
accept: an mgrid field, an ESSOS coil field or a `xyz -> B` callable. Without
`external_field` the deck's `MGRID_FILE` is read.

The free-boundary solvers take the same solve as an option:

```python
result = vj.solve_free_boundary_multigrid(inp, external_field=field, three_terms=True)
print(result.three_terms.residuals)
wout = vj.wout_from_result(inp, result)
```

A deck with `LTHREE_TERMS = T` needs no argument, so `vmex input.case` runs
it and prints the residuals. The result, and the CLI's wout, is the
equilibrium of the fitted boundary as a fixed-boundary deck at the interior's
resolution (`result.three_terms.input`). An mgrid table is interpolated
tricubically, whatever its `order`. `examples/free_boundary_three_terms.py`
runs it on the Landreman-Paul QA plasma in its ESSOS coils
(`examples/data/input.LandremanPaul2021_QA_three_terms`). The solve takes about
140 s on an RTX 5090, and about 290 s the first time, when it also compiles.

## What the solve does

Every trial boundary is a fixed-boundary equilibrium at the deck's toroidal
flux, pressure and current or iota. The unknowns are the deck's boundary
coefficients ($m \le$ `MPOL - 1`, $|n| \le$ `NTOR`, and `RBC(0,0)`), and the
interior is solved two modes finer in both. The rows are the three conditions
on a `grid x grid` interface over one field period, with exact implicit
Jacobians, and one row that matches the plasma's net poloidal current to that
of the coils around the magnetic axis, the one direction the normal condition
alone leaves open.

The conditions fix the boundary's shape but hardly its poloidal angle: about
half of the steps in the Fourier coefficients only slide points along the
surface. No extra rows fix the angle. The fit goes to a minimum of the squared
residual (the cost) in every coefficient near its start. This is the gauge-free
root: no choice of poloidal angle enters it.

The search is one loop of Newton steps:

1. Each step uses the exact Jacobian and stays in a trust region. It is tried
   straight and with its sliding part applied as an exact shift of the poloidal
   angle; the better one is taken if it lowers the cost, and the region shrinks
   if neither does. At a saddle of the cost the step goes along its negative
   curvature.
2. The curvature of the residuals is left out at first and measured when the
   steps no longer lower the cost as predicted. One measurement costs two
   equilibrium solves and adjoints per boundary coefficient, as much as 25 to
   105 Jacobians, so an outdated one is used for at least ten steps first.
3. Close to the root a step changes the cost by less than its rounding noise.
   The curvature is measured there, unless it was measured next to it, and the
   last steps go on until the next one is negligible, so the boundary follows a
   coil change of any size. A fit whose last boundary is not a minimum of the
   cost ends as not converged.

The fit finds a root near its start; `initial_boundary=` starts it from
another boundary. The cost can have several minima along the poloidal-angle
directions, with nearly the same surface: on the Landreman-Paul QA with a
boundary of `m <= 3`, `|n| <= 4`, those found from different starts lie within
0.5 mm of each other, with residuals within 3 %. `result.converged` says the
fit reached a minimum. At finite resolution the residuals stop at a
floor set by the resolution, so check `result.residuals` too.

## Optimize coils on the three-term free boundary

`vj.ThreeTermsDesign` gives an objective's value and exact gradient in coil
parameters `x`, through the gauge-free root of each trial:

```python
from scipy.optimize import minimize

def field_from_parameters(x):  # traceable in x
    return BiotSavart(coils.with_dofs(jnp.concatenate([x0 + scale * x, currents])))

def objective(state, runtime, x):  # traceable in the root's equilibrium and in x
    r = qs.residuals_state(state, runtime)
    return 0.5 * jnp.vdot(r, r)

design = vj.ThreeTermsDesign(inp, field_from_parameters, objective)
result = minimize(design.value_and_grad, np.zeros(n), jac=True, method="L-BFGS-B")
print(design.best.result.residuals)
```

The gradient keeps the fit's curvature, since the interface rows do not
vanish at finite resolution and the poloidal-angle directions are weak: the
Gauss-Newton gradient misses by percents. It reuses the Hessian measured at
the root, which also starts the next trial's fit, and a new coil set needs no
new compilation. A trial whose fit fails or runs out of steps, or whose
gradient is not finite, warns and returns a smooth penalty: a value above every
one so far that grows with the distance from the best trial. If the first
trial fails, `value_and_grad` raises, and so does any other error, such as the
GPU running out of memory. `design.best` holds the best trial's coil
parameters `x`, its `value` and its `result`, so its coils and wout can be saved
together. `examples/optimization/single_stage_free_boundary_three_terms.py`
runs it on the Landreman-Paul QA coils.

## Settings and limits

`vj.ThreeTermsConfig` has two settings:

- `grid` (48): interface points per direction over one field period. The
  virtual-casing quadrature is `(4 nfp grid, 2 grid)`.
- `max_steps` (100): passes of the search at most. If a fit needs more,
  `solve_free_boundary_three_terms` returns `converged` false, the free-boundary
  solvers raise as NESTOR does, and the command line ends with `MORE ITERATIONS
  REQUIRED` and exit code 2.

The edge pressure must vanish, since a nonzero edge pressure needs a sheet
current, and `lasym = T` decks are not supported. The fit finds the plasma's
position in the field as given, so `position_control=` and `LPOSITION_CONTROL`
are refused. `gamma` and `tcon0` are taken from the deck, not as arguments. The free-boundary implicit
differentiation (`vj.make_free_boundary_config`) covers NESTOR only and
refuses an `LTHREE_TERMS` deck; use `vj.ThreeTermsDesign` instead.
