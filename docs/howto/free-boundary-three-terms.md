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

The free-boundary solvers take the same solve as an option, as they take
`position_control=`:

```python
result = vj.solve_free_boundary_multigrid(inp, external_field=field, three_terms=True)
print(result.three_terms.residuals)
```

A deck with `LTHREE_TERMS = T` needs no argument, so `vmex input.case` runs
it and prints the residuals. The result, and the CLI's wout, is the
equilibrium of the fitted boundary as a fixed-boundary deck at the interior's
resolution (`result.three_terms.input`). `examples/free_boundary_three_terms.py`
runs it on the Landreman-Paul QA plasma in its ESSOS coils
(`examples/data/input.LandremanPaul2021_QA_three_terms`).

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
half of the Fourier coefficients slide points along the surface. No rows hold
the angle. The fit runs first in the normal subspace of the boundary, the
coefficient changes that move the surface along its normal
(`vmex.core.freeboundary_three_terms.normal_basis`), re-centred on each fit,
and then in every coefficient from there to a stationary point: the
gauge-free root, which depends on the coils and the deck and not on a choice
of poloidal angle. The cost is nearly flat along the relabelling directions,
so the fit ends with trust-region Newton steps on its full Hessian, each with
its relabelling part applied exactly as a shift of the poloidal angle, until no
step in a shrinking trust region lowers the cost: the noise floor that the
equilibrium solves' tolerance sets. The Hessian's curvature part costs two
equilibrium solves and adjoints per boundary coefficient, so it is kept for
the next step while it predicts the step's decrease, and measured again
otherwise and before the steps stop.

The fit finds the root nearest its start; `initial_boundary=` starts it from
another boundary. `result.converged` says the Newton steps reached that
floor. At finite resolution the residuals stop at a floor set by the
resolution, so check `result.residuals` too.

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

design = vj.ThreeTermsDesign(inp, field_from_parameters, np.zeros(n), objective)
result = minimize(design.value_and_grad, np.zeros(n), jac=True, method="L-BFGS-B")
print(design.last.residuals)
```

The gradient keeps the fit's curvature, since the interface rows do not
vanish at finite resolution and the poloidal-angle directions are weak: the
Gauss-Newton gradient misses by percents. It reuses the Hessian measured at
the root, and a new coil set needs no new compilation. A trial whose fit fails or
runs out of Newton steps, or whose gradient is not finite, returns a smooth wall
that rises from the last good trial; if the first trial fails, `value_and_grad`
raises. `examples/optimization/single_stage_free_boundary_three_terms.py`
runs it on the Landreman-Paul QA coils.

## Settings and limits

`vj.ThreeTermsConfig` has three settings:

- `grid` (48): interface points per direction over one field period. The
  virtual-casing quadrature is `(4 nfp grid, 2 grid)`.
- `ftol` (`1e-4`): the relative cost change that ends each least-squares fit,
  in the normal subspace and in every coefficient; the Newton steps (at most
  40) finish the root.
- `max_nfev` (60): evaluations per fit at most.

The edge pressure must vanish, since a nonzero edge pressure needs a sheet
current, and `lasym = T` decks are not supported. The free-boundary implicit
differentiation (`vj.make_free_boundary_config`) covers NESTOR only and
refuses an `LTHREE_TERMS` deck; use `vj.ThreeTermsDesign` instead.
