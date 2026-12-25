Optimization API
================

VMEX separates equilibrium physics and derivatives from the optimization
algorithm. :class:`vmex.core.problem.VmecProblem` contains a decision vector,
callables, metadata, and immutable input conversions; it does not own an
optimizer.

Problem construction
--------------------

Weighted objective tuples are the shortest interface:

.. code-block:: python

   problem = opt.VmecProblem.from_tuples(
       inp,
       [(qi, 0.0, 1.0),
        (opt.aspect_ratio, 5.0, 0.01),
        (iota_floor, 0.0, 10.0)],
       max_mode=5,
       use_ess=True,
   )

Each tuple is ``(function, target, weight)``. By default the row is
``sqrt(weight) * (function - target)``, so ``weight`` multiplies the squared
cost. Negative cost weights are rejected. Set
``weight_semantics="residual"`` only when importing a definition in which the
weight itself multiplies each residual row.

``weight`` may also be a one-dimensional array with one entry per residual
row. This is the general radial-weight interface: for a profile sampled on
``s``, an edge-emphasized cost can use, for example,
``weight = w0 * (1 + 9*s**4)``. The same mechanism applies to Mercier,
Glasser, magnetic-well, QS/QI, and user-defined vector objectives; no
objective-specific weighting class is needed.

Use :meth:`~vmex.core.problem.VmecProblem.from_loss` for one traceable scalar
``loss(equilibrium_state, solver_context)``. ``equilibrium_state`` contains
the solved VMEC spectral coefficients; ``solver_context`` contains its grids,
profiles, and transforms (it is not elapsed run time). Use
:meth:`~vmex.core.problem.FunctionProblem.from_functions` when the user already
has decision-vector-level functions and derivatives.

In implicit problems built from objective terms, a row that raises or is
not finite fails the whole residual. ``residual`` then returns penalty rows, the
scalar functions return the failed-solve penalty, and no derivative of the
rows is returned: ``residual_jac`` and ``residual_and_jac`` raise. A failure
on the first evaluation, or a scalar call that fails at the starting point,
raises instead, as does ``residual`` there when a host root search fails.
A later call at the same point can try again: a separate ``residual_jac``
computes the rows again before it differentiates them. Without host roots, a
derivative already computed at the same point is then reused, unless the rows
have failed there since. For terms with a host root search, VMEX reuses roots
only when both the decision vector and the equilibrium state match, so
``roots()`` must raise when a search fails: what it returns is used again. A
root that is not finite counts as failed and is not stored.

These problems use ``FunctionProblem(reuse_pairs=False)``. This disables
both one-entry caches and gives standalone residual and Jacobian
callables priority for separate calls. The default still prefers the
combined callable and reuses its result.

Vector least squares or one scalar adjoint
-------------------------------------------

The residual and scalar interfaces can represent the same mathematical cost
while asking for different derivatives. Let ``z`` be the converged equilibrium,
``x`` the boundary/current decision vector, and

.. math::

   g(z,x)=0, \qquad
   \Phi(z,x)=\tfrac12 r(z,x)^T r(z,x).

The residual/Jacobian route builds

.. math::

   J_r = \frac{d r}{d x}
       = r_x-r_z g_z^{-1}g_x,
   \qquad \nabla_x\Phi=J_r^T r.

This is what ``VmecProblem.from_tuples`` plus SciPy ``least_squares`` needs.
The optimizer receives every residual row and the complete
``n_residuals``-by-``n_dofs`` Jacobian. It can form a Gauss--Newton trust-region
model, report individual rows, and stop on residual/Jacobian criteria. VMEX
uses its block response algorithm to amortize the equilibrium linear algebra,
but the complete residual Jacobian is still computed and materialized.

When the optimizer only needs a scalar value and gradient, form ``Phi`` before
differentiating. The adjoint is

.. math::

   g_z^T\lambda=\Phi_z^T= r_z^T r,
   \qquad
   \nabla_x\Phi=\Phi_x-\lambda^T g_x.

There is one equilibrium-adjoint right-hand side per scalar gradient,
independent of the number of residual rows and decision variables. ``One``
describes the number of adjoint solves; its cost still depends on equilibrium
resolution, linear conditioning, and the work needed to evaluate the objective
VJP. VMEX does not tape the nonlinear equilibrium iterations.

The explicit scalar construction is:

.. code-block:: python

   def loss(state, runtime):
       rows = opt.residuals_from_tuples(state, runtime, terms)
       return 0.5 * jnp.vdot(rows, rows)

   problem = opt.VmecProblem.from_loss(
       inp, loss, max_mode=5, use_ess=True)
   problem.compile_value_and_gradient()

   result = scipy.optimize.minimize(
       problem.value_and_grad, problem.x0,
       jac=True, method="L-BFGS-B", bounds=problem.bounds)

For a single tuple-defined stage, :func:`vmex.core.optimize.minimize` is the
short form of the same route:

.. code-block:: python

   result = opt.minimize(
       terms, inp, max_mode=5, method="L-BFGS-B",
       options={"maxiter": 100})

The longer ``from_loss`` form is useful when the scalar is not a sum of tuple
rows, or when a script owns stage-specific scaled coordinates and monitoring.

The two constructions use the same rows, targets, weights, and scalar cost.
They do **not** use the same optimization algorithm. ``least_squares`` uses
the explicit residual Jacobian and Gauss--Newton curvature; L-BFGS-B sees only
``Phi`` and its gradient and builds limited-memory curvature from accepted
steps. Their iterates, stopping tests, and possibly the local minimum reached
can differ. Always compare final physical terms and held-out validation
metrics, not iteration counts alone.

Choose deliberately:

* Keep the vector route when residual-level diagnostics, a least-squares trust
  region, or Gauss--Newton curvature is valuable.
* Prefer the scalar route when a large pointwise objective makes cold Jacobian
  compilation or materialization the bottleneck and the optimizer only needs
  ``(value, gradient)``.
* A scalar loss must be fully JAX-traceable. Opaque WOUT/host callbacks require
  a traceable implementation or the finite-difference derivative lane.
* ``compile_value_and_gradient`` makes the first scalar compile explicit;
  it does not turn a cold timing into a warm timing.

The committed QA startup measurements (VMEX 0.7.0, JAX 0.11.1, Apple-silicon
CPU, a release without ``jacobian_batch_size="auto"``) make the tradeoff
concrete for 6,723 rows and 48 boundary degrees of freedom. Cold startup
took 44.7 s and 2,965 MiB peak RSS for the residual Jacobian and 32.2 s
and 2,574 MiB for the scalar adjoint. Warm value/gradient medians were 16.6 s
and 17.4 s, respectively, so the scalar path did not improve warm throughput
in that measurement. The raw records are
``benchmarks/qa_optimization_startup_least_squares_m4.json`` and
``benchmarks/qa_optimization_startup_scalar_m4.json``; neither
record is a GPU or persistent-cache claim.

``QA_optimization.py`` is the residual/Jacobian tutorial.  The eight ``{QA,QH,QP,QI}_optimization[_finite_beta]_scalar.py`` companions
show the scalar route in vacuum and at finite beta without replacing the
least-squares examples.

Callable contracts
------------------

.. list-table::
   :header-rows: 1

   * - Consumer
     - Value
     - Derivative
   * - ``scipy.optimize.least_squares``
     - ``problem.residual``
     - ``problem.residual_jac``
   * - ``scipy.optimize.minimize``
     - ``problem.fun``
     - ``problem.grad`` or ``problem.value_and_grad`` with ``jac=True``
   * - JAXopt / Optax
     - ``problem.jax_fun``
     - ``problem.jax_value_and_grad``
   * - SIMSOPT-style user code
     - ``problem.J``
     - ``problem.dJ``

For tuple problems, every scalar interface is defined by the certified
least-squares pair

.. math::

   \Phi(x) = \tfrac12 r(x)^T r(x), \qquad \nabla\Phi(x) = J(x)^T r(x).

The SciPy and JAX callables therefore return the same value and gradient.
VMEX maintains one exact-key host cache to avoid repeated work when an
optimizer requests the value and derivative separately.

For a custom vector diagnostic, use
:meth:`~vmex.core.problem.VmecProblem.jax_quantity_from_state`. It returns the
floating-point quantity and the equilibrium status from one implicit solve;
rejected trials return NaNs rather than a plausible value. Form only the
contraction an algorithm needs with ``jax.vjp`` instead of materializing a
full residual Jacobian.

``problem.dof_names`` is ordered exactly like ``problem.x0`` and every
optimizer vector passed to the problem. For example,
``dict(zip(problem.dof_names, result.x))`` labels an optimized SciPy result.

``RBC(0,0)`` is fixed by default because changing it mainly changes the major
radius. Pass ``vary_major_radius=True`` to release that coefficient explicitly;
VMEX does not add the identically-zero ``ZBS(0,0)`` direction.

Derivative methods
------------------

``derivative_method="implicit"`` is the default. It differentiates the
converged fixed point, requires traceable
``(equilibrium_state, solver_context)`` objectives, and
normally costs far less than one equilibrium solve per decision variable.
``implicit_jacobian_method="auto"`` uses a reverse adjoint for one residual row
and normally uses the block-tridiagonal forward response for a residual
vector. If any row needs a reverse-only JAX rule (``jax.custom_vjp``),
VMEX uses the reverse adjoint for the whole Jacobian. Leave the method
on ``"auto"`` or choose ``"reverse_adjoint"`` for these objectives. Forcing
``"block_tridiagonal"`` or ``"forward_gmres"`` requires every row to support
forward differentiation.

VMEX checks each Jacobian response against the linearized residual:

======================  ================================================
Interface               Failed response
======================  ================================================
``auto``                 recompute with the reverse adjoint
explicit host method    raise :class:`vmex.core.errors.AdjointSolveError`
``jax_residual_jac``     select the reverse branch inside the JAX graph
======================  ================================================

``jacobian_batch_size="auto"`` is the default. It sizes from the available
memory the batch of probe rows the block system assembles at once, which is
where a block Jacobian spends its time; the batch width changes the cost, not
the Jacobian. Set
``jacobian_batch_size=1`` for the serial pass when peak memory, not
throughput, is the binding constraint; ``None`` is the widest and the most
memory-hungry. ``adjoint_tol`` and ``adjoint_maxiter`` control the certified
Krylov solves.  The block adjoint is accepted when its residual is below
``10 * adjoint_tol * ||rhs||`` or at the round-off level of the residual
(10 eps ``|| |J|^T |mu| ||``), whichever is larger, so a right-hand side that
is small against the multiplier, such as the energy ``wb``, does not fall
through to the Krylov solve.
``adjoint_restart`` (default 30) is the restart length of that GMRES solve.
``adjoint_gcrot_m`` (default 100) and ``adjoint_gcrot_k`` (default 20) are the
inner cycle size and the number of deflation directions of the GCROT(m, k)
recycling solve used for the reverse adjoint at high mode number, where plain
restarted GMRES stalls. ``lconm1`` (default true) keeps VMEC2000's m=1 R/Z
constraint pair in the forward solve, and ``max_iterations`` caps its
iterations (default: the last ``NITER_ARRAY`` entry).

``derivative_method="finite_difference"`` accepts opaque host objectives. It
uses independent equilibrium probes and ``workers=None`` automatically uses
the CPUs available to the process. Select ``fd_method="2-point"`` or
``"3-point"`` and set ``workers=1`` for a serial reference.

Forward solves and FSQ certification
------------------------------------

The input's ``NS_ARRAY``, ``FTOL_ARRAY``, and ``NITER_ARRAY`` define the
multigrid solve. The same schedule is used by implicit and finite-difference
problems. ``forward_ftol`` and ``forward_max_iterations`` are concise
overrides for the final stage. :func:`vmex.core.optimize.solve_equilibrium`
accepts the same two names for one-off forward solves:

.. code-block:: python

   problem = opt.VmecProblem.from_tuples(
       inp, terms, max_mode=5,
       forward_ftol=1e-12,
       forward_max_iterations=5500,
       max_fsq_ratio=1e2,
   )

VMEC reports ``FSQ = fsqr + fsqz + fsql``. A converged trial is always
derivative-certified. If a trial exhausts its iteration budget, VMEX only
differentiates it when ``FSQ / forward_ftol <= max_fsq_ratio``; otherwise all
scalar interfaces return the same smooth rejection wall. The default
``1e2`` of the optimization factories (``make_problem``, ``least_squares``,
``minimize``) keeps the implicit derivative, which assumes ``F = 0``, away from
trials whose residual is far above the deck tolerance. Tighten it for stricter
studies.

Inspect the policy instead of guessing:

.. code-block:: python

   evaluation = problem.evaluate(x)
   print(evaluation.status, evaluation.diagnostics)

Diagnostics include ``fsq``, ``fsq_ratio``, ``max_fsq_ratio``,
``derivative_certified``, solve/iteration totals, rejected trials, and
derivative fallbacks.

SciPy
-----

.. code-block:: python

   result = scipy.optimize.least_squares(
       problem.residual, problem.x0,
       jac=problem.residual_jac,
       x_scale=problem.scales,
       max_nfev=50,
       verbose=2,
   )

   result = scipy.optimize.minimize(
       problem.value_and_grad, problem.x0,
       jac=True, method="L-BFGS-B",
       bounds=problem.bounds,
       options={"maxiter": 100},
   )

``BFGS`` and ``L-BFGS-B`` use the same smooth rejected-trial scalar pair as
the least-squares-derived objective. Bounds and line-search options remain
ordinary SciPy choices. :class:`vmex.core.monitoring.OptimizationMonitor`
records accepted iterations without changing the objective. For a tuple
problem it also separates the weighted cost by term; saving and plotting the
history needs only the callback plus two output calls:

The SciPy examples optimize normalized variables ``u`` with
``x = x0 + step * u``. A bound of ``[-1, 1]`` therefore means one declared
parameter step, not a universal physical limit. The QA/QP boundary examples
use that conservative box; the QI and coil-shape examples use ``[-3, 3]``
because the narrower box changed the line-search path or pinned necessary coil
motion in representative scans. Keep ``PARAMETER_BOUND`` next to the other
driver inputs and validate it for a new normalization.

.. code-block:: python

   monitor = opt.OptimizationMonitor(problem, stream=None)
   result = scipy.optimize.least_squares(
       problem.residual, problem.x0, jac=problem.residual_jac,
       callback=monitor)
   monitor.save("objectives.csv")
   monitor.plot("objectives.png")

``opt.StallStop(callback, patience=3, threshold=0.02, min_iterations=0)`` wraps
a callback and ends a stage whose cost falls by less than ``threshold`` (a
fraction) over ``patience`` accepted iterations, so ``max_nfev`` is a ceiling
that a stage still descending can use in full. Create one per stage.

Continuation stages may restart the optimizer iteration counter; the monitor
keeps the combined saved history strictly increasing. Exact-zero terms are
drawn at a relative numerical display floor instead of forcing a meaningless
``1e-308`` axis. For joint surface/coil objectives, accepted vectors are also
available as ``monitor.x_history``. For a joint normalized surface/coil driver,
the optional movie call applies ``x = x0 + step*u`` and can color the surface::

   monitor.movie_surface_coils(
       "optimization.gif", objects_from_x, x0=x0, scales=step,
       surface_color="B.n/B", plasma_problem=problem,
       external_field=lambda objects: coil_field(objects[1]), max_frames=50)

Pass ``color_factory=`` to color the first surface by a scalar field at every
accepted iterate. The single-stage examples expose one top-level choice:
``None``, ``"absB"``, ``"B.n/B"``, or a user callable (for example a
bootstrap diagnostic). The movie uses one color scale across all frames.

For a custom JAX scalar objective, keep differentiation visible in the driver.
Return ``(cost, {name: term_cost})`` as auxiliary data, call
``jax.value_and_grad`` directly, and cache that already-computed evaluation for
the plotting callback:

.. code-block:: python

   value_and_grad = jax.value_and_grad(objective, has_aux=True)

   def scipy_value_and_grad(x):
       (value, terms), gradient = value_and_grad(jnp.asarray(x))
       monitor.cache_evaluation(x, value, gradient, terms)
       return float(value), np.asarray(gradient)

   result = scipy.optimize.minimize(
       scipy_value_and_grad, x0, jac=True, method="BFGS", callback=monitor)

The objective, its exact derivative, and SciPy's ``jac=True`` contract are all
explicit. Rejected line-search evaluations remain outside the accepted-iterate
history because only SciPy calls ``monitor`` as the callback. Large VMEC,
virtual-casing, and coil terms may likewise be differentiated separately and
their values and gradients added before ``cache_evaluation``; this produces
smaller XLA executables without changing the optimizer contract.

Joint VMEX--ESSOS objectives
----------------------------

ESSOS owns coil geometry and its variable convention. ``coils.dofs`` and
``coils.dof_names`` have identical ordering, while ``coils.with_dofs(x)``
constructs a traceable trial set without mutation. The same package provides
``surfacerzfourier_from_boundary(rbc, zbs, nfp, ...)``,
``loss_coil_separation``, ``loss_coil_surface_distance``, and
``Coils.from_simsopt``. VMEX therefore needs no duplicate coil indexing or
distance implementation.

.. warning::

   The joint coil, exterior VJP, and field-line tracing examples use packages
   included in a standard VMEX install.

For a fixed-flux joint search, :class:`vmex.core.single_stage.SingleStageProblem`
combines any existing ``VmecProblem`` objective with coil geometry costs and
transform, aspect, and total normal-field limits. The plasma objective remains
explicit in the example; the helper does not select quasisymmetry or another
field target::

   from vmex.core.single_stage import CoilPenalty, SingleStageProblem

   penalties = CoilPenalty(length_target=5.5, curvature_limit=6.9,
                           coil_distance=0.19, surface_distance=0.16)
   joint = SingleStageProblem(
       problem, coils, penalties, nphi=37, ntheta=32,
       iota_floor=0.43, aspect_limit=5.97, normal_field_limit=0.008)
   result = scipy.optimize.minimize(
       joint.value_and_grad, np.zeros_like(joint.x0), jac=True,
       method="L-BFGS-B", callback=joint.monitor,
       bounds=[(-3, 3)] * joint.x0.size)

The optimizer varies ``u`` with ``x = joint.x0 + joint.scales*u``. Currents
stay fixed while coil shapes and boundary modes vary. The limits are penalties
with multipliers: after each bounded solve, ``joint.update_multipliers(u)``
takes one Powell-Hestenes-Rockafellar step, so the weights need no tuning per
seed. ``jump_limit`` adds the field-strength match ``|B_coil|^2/|B|^2 = 1`` on
the boundary, which stops a weak coil field from lowering ``B.n/|B|``. For a
vacuum boundary, ``coils_around_boundary`` places planar coils around the
boundary cross-sections and ``fit_vacuum_coils`` fits their shapes and a common
current to the frozen boundary without an equilibrium solve. Virtual-casing precision
is planned once on the seed and frozen throughout the search; uncertified
equilibrium trials receive a finite rejection cost above the normalized seed.
``toroidal_flux(inp, coils)`` measures the physical positive-phi flux for seed
calibration, independently of the poloidal traversal direction.

``verify_design(joint, result.x, prefix=...)`` saves the design, re-solves on a
finer fixed-boundary grid, and cold-solves NESTOR with unchanged flux, pressure,
and current profiles; ``free_mpol`` raises the mode numbers of that check
alone, because the coil field excites harmonics the optimized deck truncates.
It returns the equilibrium, surface, fixed-boundary
metrics, and free-boundary report. ``design_target_report`` checks those metrics
against explicit limits; failed solves and nonfinite values cannot pass.
``save_outputs`` writes the equilibrium, geometry, objective history, and plots.
See ``examples/optimization/single_stage_optimization_finite_beta.py`` for the
complete setup and reporting calls.

For a finite-beta prescribed boundary, virtual casing gives the field of the
enclosed plasma currents. The physical exterior field is that contribution
plus the actual ESSOS coil field. The two interface residuals used by the
example are

.. math::

   \mathbf B_{\rm out}\!\cdot\mathbf n,
   \qquad
   \frac{|\mathbf B_{\rm out}|^2-|\mathbf B_{\rm in}|^2
   -2\mu_0p_{\rm edge}}{B_{\rm ref}^2}.

The second is a normalized total-pressure jump, not a pressure-profile error.
It supplies the tangential-field magnitude condition that ``B.n/B`` alone
does not constrain, even when the input pressure vanishes at the LCFS. The
fixed-boundary searches vary boundary and coil variables together without
calling NESTOR on optimization trials; NESTOR can independently verify the
returned design. A coil-only free-boundary optimization must instead
differentiate the fully reconverged NESTOR root. The experimental public path
keeps the construction visible in the driver::

   from vmex.core import implicit as im

   params = im.params_from_input(inp)
   config = vj.make_free_boundary_config(
       inp, BiotSavart(coils0), field_from_parameters=field_from_u)
   solver_context = im.runtime_from_params(params, config.implicit)

   def objective(u):
       equilibrium_state, status, _, _ = vj.solve_free_boundary_implicit_status(
           params, u, config)

       def accepted(_):
           residual = opt.residuals_from_tuples(
               equilibrium_state, solver_context, tuples)
           return 0.5 * jnp.vdot(residual, residual)

       # This visible wall lets a line search backtrack from an invalid trial.
       rejected = lambda _: 1e3 * (1 + jnp.linalg.norm(u))**2
       return jax.lax.cond(status == 0, accepted, rejected, None)

   value_and_grad = jax.value_and_grad(objective)
   result = scipy.optimize.minimize(
       value_and_grad, u0, jac=True, method="L-BFGS-B")

NESTOR moves the LCFS and only the coil vector is optimized. The vacuum example
adds coil geometry terms; the finite-beta example adds beta and Redl bootstrap
terms. This path is reverse-mode only. Status 0 enters the adjoint; status 1
means a failed solve, status 2 an under-converged solve, and status 3 a solve
that met ``ftol`` but could not be Newton-anchored on the coupled
plasma--vacuum root. Every status-0 state is anchored there (to
``refine_tol``, 1e-10 by default), so its value and its adjoint refer to the
same point; VMEC's ``ftol`` alone leaves the state off that root along weakly
damped directions.
The default ``adjoint_solver="boundary_schur"`` needs no tuning: it
eliminates the block-tridiagonal radial bulk and solves only the evolved-edge
correction before checking the full coupled residual. Set
``"coupled_gcrot"`` only to cross-check a suspect gradient, or when the
default's banded factor of ``ns`` dense per-surface blocks does not fit host
memory: GCROT is matrix-free but may not converge on 3-D decks. The default is a
host lane: under an outer ``jax.jit`` the pullback runs it behind a
``jax.pure_callback`` on the saved root, so jit and eager calls take the same
solver and gradient. On a GPU host ``device="auto"`` runs eager calls on the
GPU when :func:`~vmex.core.device.recommended_device` picks it and on the
CPU otherwise; under ``jax.jit`` the host solve and adjoint run on the CPU.
An explicit ``device=`` or process-wide JAX placement overrides it.

Use :class:`vmex.core.monitoring.EquilibriumReporter` for the compact physics
summary shared by the examples.  Each entry accepts either VMEX's
``function(equilibrium_state, solver_context)`` convention or a host
``function(equilibrium)``;
the call prints one line and returns the same values by label::

   report = opt.EquilibriumReporter(
       ("QS total", qs.total, ".6e"),
       ("aspect", opt.aspect_ratio, ".4f"),
       ("mean iota", opt.mean_iota, ".4f"))
   values = report("final", equilibrium)

JAXopt and Optax
----------------

Install ``vmex[optimizers]`` and pass the JAX pair directly:

.. code-block:: python

   solver = jaxopt.LBFGS(
       problem.jax_value_and_grad,
       value_and_grad=True,
       jit=False,
       maxiter=100,
   )
   result = solver.run(jnp.asarray(problem.x0))

   transform = optax.adam(1e-2)
   x, state = jnp.asarray(problem.x0), transform.init(problem.x0)
   for _ in range(100):
       value, gradient = problem.jax_value_and_grad(x)
       updates, state = transform.update(gradient, state, x)
       x = optax.apply_updates(x, updates)

The equilibrium uses a host callback, so an outer JAXopt solver should use
``jit=False``; VMEX still JIT-compiles the numerical kernels. See the three
``QI_optimization_{scipy,jaxopt,optax}.py`` examples, which share one problem
definition.

Resolution, continuation, and ESS
---------------------------------

Optimization scripts should show their numerical resolution explicitly:

.. code-block:: python

   mpol = max(max_mode + 2, minimum_mpol)
   inp = replace(inp, delt=0.5).change_resolution(
       mpol=mpol, ntor=mpol,
       ntheta=2 * mpol + 6,
       nzeta=2 * mpol + 4,
   )

``max_mode`` selects decision variables; ``mpol`` and ``ntor`` select the
equilibrium representation. They are related but not interchangeable.
Real-space grids must resolve the retained spectrum. Converge representative
results in radial and angular resolution rather than treating one formula as
a proof of adequacy.

``use_ess=True`` supplies exponential spectral scales to the optimizer. It
allows high modes to be present while low modes take larger steps. ESS is a
scaling policy, not a global optimizer: a mode ladder can reach a different
basin because every stage solves a different restricted problem. Carry a
stage forward with ``inp = problem.input_from_x(result.x)`` and construct the
next problem from that input.

``ess_alpha`` controls that separation explicitly. A mode of level
``k=max(|m|, |n|)`` is scaled by ``exp(-ess_alpha*(k-1))``. The default
``ess_alpha=1.2`` is a conservative starting point for crude seeds; values near
``0.7``--``0.9`` allow modes 3--5 to move more during basin exploration, while
larger values suppress them more strongly. There is no configuration-independent
best value: compare candidates at equal solve budgets and recheck the winner at
the final VMEC resolution. ``QA_optimization_global.py`` shows bounded basin
hopping with ``ess_alpha=0.7`` followed by exact least-squares polishing.

Hot restart and final output
----------------------------

Optimization trials hot-restart by default. The exact accepted state is
available without another cold solve:

.. code-block:: python

   inp = problem.input_from_x(result.x)
   equilibrium = problem.equilibrium_from_x(result.x)

   final_input = replace(
       inp,
       ns_array=np.array([101]),
       ftol_array=np.array([1e-14]),
       niter_array=np.array([8000]),
   )
   final_equilibrium = opt.solve_equilibrium(
       final_input,
       initial_state=equilibrium.state,
       verbose=True,
       raise_on_max_iterations=True,
   )
   final_input.to_indata("input.optimized")
   vj.write_wout("wout_optimized.nc", final_equilibrium.wout)
   vj.plot_wout("wout_optimized.nc", "figures")

``verbose=True`` shows whether the final run needs a larger iteration budget.
The hot seed is especially important for strongly shaped boundaries whose
cold magnetic-axis guess may be poor.

Pointwise fields and VJPs
-------------------------

Use :func:`~vmex.core.optimize.solve_equilibrium` for ordinary field queries.
When parameter VJPs are needed,
:meth:`~vmex.core.problem.VmecProblem.from_input` supplies the boundary/current
parameterization without inventing an optimization objective, and
``problem.equilibrium_from_x`` retains it. Set Cartesian or VMEC flux points
once and evaluate the field inside the LCFS:

.. code-block:: python

   final_equilibrium = problem.equilibrium_from_x(result.x)
   final_equilibrium.set_points_xyz([[x, y, z]])
   # Or: final_equilibrium.set_points_flux([[s, theta, phi]])

   B = final_equilibrium.B()
   absB = final_equilibrium.absB()
   gradB = final_equilibrium.gradB()
   gradgradB = final_equilibrium.gradgradB()
   gradgradgradB = final_equilibrium.gradgradgradB()

   dBdx = final_equilibrium.B_vjp(jnp.ones_like(B))
   dgradBdx = final_equilibrium.gradB_vjp(jnp.ones_like(gradB))
   d2Bdx = final_equilibrium.gradgradB_vjp(jnp.ones_like(gradgradB))
   d3Bdx = final_equilibrium.gradgradgradB_vjp(
       jnp.ones_like(gradgradgradB))

``B`` and all derivative components/axes are Cartesian for either point-input
route: ``gradB[..., i, j] = d B_i / d x_j``. VJPs return one value per
``problem.dof_names`` and include selected current parameters as well as
boundary modes; a flux-coordinate point is first mapped to Cartesian space,
and that physical point is held fixed during the parameter VJP. VMEX inverts
Cartesian points to ``(s, theta, phi)`` with a differentiable Newton solve,
evaluates angular dependence spectrally, and interpolates the radial mesh.
Points outside the LCFS return NaNs; use ``problem.exterior_field`` or
``equilibrium.exterior_field`` there. Equilibria returned by
``problem.equilibrium_from_x`` retain the same exterior-field VJPs. High
spatial derivative orders are
substantially more expensive and radial derivatives are piecewise smooth at
the VMEC mesh surfaces, so converge them in ``NS_ARRAY``.

``examples/vmex_get_B_gradB.py`` demonstrates the stable interior field API,
including Cartesian and flux-coordinate queries, three spatial derivatives,
and parameter VJPs.

To include coil parameters in an exterior-field VJP, pass the same functional
ESSOS update used by an optimization:

.. code-block:: python

   field = problem.exterior_field(
       result.x,
       external_parameters=coils.dofs,
       external_field_from_parameters=lambda x: coil_field(coils.with_dofs(x)),
       external_dof_names=coils.dof_names,
   )

``field.dof_names`` then lists VMEX variables followed by ESSOS variables.
For unusually large surfaces or target arrays, ``chunk_size`` and
``target_chunk_size`` cap virtual-casing batches; keep the default ``"auto"``
unless memory measurements justify an override.
The factored reverse pass differentiates the equilibrium and coil data once,
rather than nesting the implicit equilibrium solve inside each Cartesian
spatial derivative. Third spatial derivatives and their parameter VJPs remain
expensive; the examples print progress before each order and use compact grids
for a bounded cold run.

.. _optimization-low-transport:

Low-transport optimization
--------------------------

Install ``vmex[neoclassical]`` and run the vacuum example::

   python examples/optimization/pwO_optimization.py

The script has the form of ``QA_optimization.py``: set ``NFP`` (default 3) and the
mode ladder (``MAX_MODES = [1, 2, 3]``) at the top, and the objective is a list of
``(function, target, weight)`` terms: the mapped pwO variance, the aspect ratio
(7), limits on ``|iota|`` (at least 0.42, at most 0.9), the mirror ratio (at most
0.16), the axis excursion, the edge-Jacobian ratio and the elongation (at most 5). The map parameters
``a, b, c, eta_min`` are optimized together with the boundary
(:class:`~vmex.core.pwo.FreeMapProblem`; see :ref:`objectives-mapped-pwo`).
The magnetic well is off by default; uncomment ``MAGNETIC_WELL_TARGET = 0.01`` to
add it. The verified boundary is re-solved on a finer radial grid and compared
with the seed by a matched NEO calculation of :math:`\epsilon_{\rm eff}^{3/2}`.
The pwO variance does not establish confinement; trace particles to qualify a
boundary. Two limits matter for the alpha losses: an elongation ceiling of 9
loses 5 % of the alphas born at ``s = 0.3`` and 5 loses under 1 %, and a profile
that crosses ``iota = 1`` at ``NFP = 3`` loses 2-5 % whatever its pwO residual,
so ``IOTA_CEILING = 0.9`` keeps it below.

Optimize at finite pressure from the plain seed with::

   python examples/optimization/pwO_optimization_finite_beta.py

The script needs no saved vacuum result: ``SEED_MODES`` perturbs one or two boundary
modes of the circular seed by a fraction of its minor radius (``{(-1, 1): 0.5}``, a
rotating ellipse; at a fraction of 0.25 the NFP 3 ladder sticks at its iota floor).
Each stage of the ladder names a boundary mode number and a volume-average beta
(``MAX_MODES``, ``BETA_FRACTIONS``, ``TARGET_BETA``): the first three run in vacuum,
as the vacuum example does, and the last three bring the zero-current pressure ``p``
proportional to ``1-s`` to the target. The pwO residual uses 8 x 8 Boozer modes, no
oversampling and a 16 x 16 quadrature in the loop and 16 x 16 modes, oversample 2 and
32 x 32 for the final design; the final solves reach ns 71 at ftol 1e-13.

The magnetic well and Mercier stability are limits that act at finite beta only;
``MAGNETIC_WELL_FLOOR = None`` or ``MERCIER_MARGIN = None`` removes one.
``BOOTSTRAP_TERM = "band"`` and ``DKX_FINAL_STAGES`` control the bootstrap current as
in the vacuum example, and ``GAMMA_C_FINAL_STAGES`` adds the GammaC proxy to the last
stages. The pwO rows weigh 1e3 in vacuum and ``BETA_PWO_WEIGHT`` at finite beta, and the
shape limits scale with it. The limits and the transport compete: at NFP 4 and 3 %
beta, a design with the well and Mercier limits off has pwO 6e-6 and loses 1.8 % of its
alphas, one with Mercier stability alone loses 24 % and one with both limits 37 %, so the
switches expose the trade rather than hide it. Holding the plasma volume
(``HOLD_VOLUME = True``) stalls the NFP 4 ladder. Each stage writes
``input.<name>_stage<k>``; set ``INPUT_FILE`` to one, ``SEED_MODES = None``,
``MAP_PARAMETERS`` to its printed map and trim the ladder lists to resume after an
interruption. The NEO baseline is the plain seed in vacuum, which cannot hold the
target pressure.

``single_stage_optimization_pwO.py`` reads the vacuum result, calibrates the
pressure, and runs one finite-beta plasma stage with the pwO map free and
limits on the boundary elongation and its smallest poloidal radius of curvature
(:func:`~vmex.core.optimize.min_boundary_curvature_radius`), which keep out the
sharp tips that coils cannot hold. The pressure is then rescaled to the target
beta. The coils (``12 // NFP`` shapes) are fitted to the fixed plasma with a
normal-field tolerance that tightens in two steps, and the pwO residual, with the
map held, joins the joint boundary/coil objective. Coil
length, curvature and distances are normalized by the seed minor radius and
enter as smooth worst-case (power-mean) measures, so L-BFGS keeps a gradient; dense geometry sampling checks
constraints between field quadrature nodes. The run ends with a cold
free-boundary solve of the held design and a NEO screen of both the fixed- and
the free-boundary equilibrium: the second is the transport the coils produce.
Run the vacuum example first (same ``NFP``; its plasma stage uses the same ``MAX_MODES`` ladder). Set ``COILS_INPUT`` to an ESSOS stage-2 coil file; ``COIL_FIT_MAXITER=0``
keeps an accepted fit. ``TARGET_BETA=0`` selects vacuum. The field checks
still apply to supplied coils. The script requires
``vmex[neoclassical]``. At finite pressure,
coil flux need not equal total
``PHIEDGE``: common current is fitted to the external boundary vector
``B_VMEC - B_plasma`` and pressure balance is verified separately.

Resources and reproducibility
-----------------------------

A single equilibrium uses XLA threading. Parallel finite differences and
ensembles use process-available CPUs by default, respecting scheduler
affinity; set ``workers`` explicitly when sharing a node. Device
selection is controlled by ``device=`` and the policies in
:doc:`/howto/run-on-gpu`.

JAX compilation is structural. A new resolution or objective shape compiles
new executables; repeated equal-shape stages reuse them and the persistent
machine-local cache. Optional ``compile_residual_and_jacobian`` and
``compile_value_and_gradient`` calls merely make the first compilation
visible with elapsed-time heartbeats.

API summary
-----------

The main entry points are :func:`vmex.core.optimize.make_problem`,
:class:`vmex.core.problem.FunctionProblem`,
:class:`vmex.core.problem.VmecProblem`,
:class:`vmex.core.problem.Evaluation`, and
:class:`vmex.core.monitoring.OptimizationMonitor`, and
:class:`vmex.core.monitoring.EquilibriumReporter`.

ESSOS supplies coil curves, Biot–Savart fields and integrated distance penalties.
``vmex.core.single_stage`` shares the VMEX adjoint and verification workflow
between the QA and pwO examples. Its normalized geometry option
penalizes the worst sampled gap and curvature through the p = 8 power mean of the
sampled violations (the maximum, but differentiable); ESSOS's integrated losses use
a different measure. Length is an upper bound here; ESSOS's length loss instead
penalizes deviations on both sides of its target. The flux quadrature retains VMEC's
positive-phi sign convention. Zero pressure and zero prescribed current use
the exact zero plasma field, avoiding virtual casing in the vacuum objective.
