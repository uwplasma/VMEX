Objectives library
==================

Everything you can put in front of the optimizer, in one place.  An
objective in ``vmex`` is an ordinary function (or a small class) of a
*converged* equilibrium. There is no objective base class to subclass, no
registration step.  This page catalogs the built-in objectives by physics
area, shows a minimal usage snippet for each, and ends with the one table
that matters in practice: which objectives support exact implicit gradients
(``jac="implicit"``) and which need finite differences (``jac=None``).  The
first-principles derivations of the metrics themselves, Boozer coordinates,
the quasisymmetry two-term residual, the constructed-QI target, Mercier and
the magnetic well, are on :doc:`/explanation/confinement`.

.. contents:: On this page
   :local:
   :depth: 1

How objectives plug in
----------------------

:func:`~vmex.core.optimize.least_squares` takes simsopt-style
``(function, target, weight)`` terms.  By default, ``weight`` multiplies the
least-squares *cost*, so each term contributes
``sqrt(weight) * (function(eq) - target)`` rows.  Two calling conventions are
recognized automatically:

- **one positional argument**, the term receives the converged
  :class:`~vmex.core.optimize.Equilibrium` (which carries ``state``,
  ``runtime``, ``wout``, and the input).  Residual-class instances
  (:class:`~vmex.core.optimize.QuasisymmetryRatioResidual`,
  :class:`~vmex.core.omnigenity.QIResidual`,
  :class:`~vmex.core.qi.ConstructedQIResidual`,
  :class:`~vmex.core.qi.JInvariantQIResidual`,
  :class:`~vmex.core.bootstrap.RedlBootstrapMismatch`) are callable this
  way, as is any user lambda;
- **two positional arguments**. The term is treated as a pure traceable
  ``(equilibrium_state, solver_context)`` function (the scalar targets below).

For ``jac="implicit"`` every term must be traceable: either a
two-positional ``(equilibrium_state, solver_context)`` callable, or an object
exposing a ``residuals_state(equilibrium_state, solver_context)`` method (the residual classes do, the
optimizer picks it up automatically, so the *same* term list works in both
gradient modes).  Terms that evaluate wout tables on host NumPy
(:func:`~vmex.core.optimize.d_merc`,
:func:`~vmex.core.optimize.l_grad_b`, the wout-lane QI residual) work
with ``jac=None`` only.
Use :func:`~vmex.core.optimize.mercier_stability_residual` for Mercier and
:func:`~vmex.core.optimize.l_grad_b_state` for ``L_grad_B`` with
``jac="implicit"``.

.. code-block:: python

   import numpy as np
   import vmex as vj
   from vmex import optimize as opt

   inp = vj.VmecInput.from_file("input.minimal_seed_nfp2")
   qs = opt.QuasisymmetryRatioResidual(np.linspace(0.1, 1.0, 10),
                                       helicity_m=1, helicity_n=0)
   result = opt.least_squares(
       [(qs, 0.0, 1.0),                    # residual class instance
        (opt.aspect_ratio, 6.0, 1.0),      # traceable scalar target
        (opt.mean_iota, 0.42, 1.0)],
       inp, max_mode=5, jac="implicit", use_ess=True)

.. _objective-limits:

Limits: ``at_least``, ``at_most``, ``between``
----------------------------------------------

A target ``(fun, 0.42, w)`` pulls ``fun`` to 0.42 from both sides.  Many
requirements are not targets but limits: the smallest ``|iota|`` should stay
above 0.42, the mirror ratio below 0.2, the aspect ratio below 8.  A two-sided
residual would push a metric that already satisfies its limit back toward it,
and that push competes with the main objective.  A limit is therefore
written in the ``target`` slot as

- ``opt.at_least(x)``: the row is ``max(x - fun, 0)``,
- ``opt.at_most(x)``: the row is ``max(fun - x, 0)``,
- ``opt.between(a, b)``: zero inside ``[a, b]``, the distance outside.

The row is exactly zero, with zero gradient, while the limit holds, so the
optimizer spends nothing on it; once the limit is violated the row is
``sqrt(weight)`` times the distance, a smooth restoring force of size
proportional to the violation.  ``fun`` may be a scalar or per-surface metric, and the
bounds may be arrays of the same shape::

    terms = [
        (opt.aspect_ratio, 6.0, 0.01),              # target: pulled from both sides
        (opt.min_abs_iota, opt.at_least(0.42), 100.0),   # limit: only below
        (opt.mirror_ratio, opt.at_most(0.2), 100.0),     # limit: only above
    ]

Choose a weight large enough that a violation costs more than the gain in the
main objective, and set the bound slightly inside the real requirement so
the optimum does not rest exactly on it.

Stability limits are the same construction applied to the Mercier and
resistive-interchange profiles.  :func:`~vmex.core.optimize.stability_terms`
returns both tuples, acting on ``PHIEDGE**2 * DMerc >= margin`` and
``PHIEDGE**2 * D_R <= -margin`` (the criteria scale as ``PHIEDGE**-2``) with a
radial weight that is zero inward of ``from_s`` and rises toward the edge::

    stability = opt.stability_terms(inp, margin=1e-3, weight=1e4, from_s=0.5, edge_factor=4.0)
    terms = qs_terms + [(f, band, stage_scale * w) for f, band, w in stability]

Quasisymmetry
-------------

:class:`~vmex.core.optimize.QuasisymmetryRatioResidual` is the
Landreman–Paul two-term quasisymmetry ratio residual, sampled pointwise on
the requested flux surfaces (full Gauss–Newton residual geometry, not a
pre-summed scalar).  The helicity pair selects the symmetry family:

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - family
     - ``(helicity_m, helicity_n)``
     - contours of ``|B|`` in Boozer coordinates
   * - QA (quasi-axisymmetric)
     - ``(1, 0)``
     - toroidally closed (tokamak-like)
   * - QH (quasi-helical)
     - ``(1, -1)`` or ``(1, 1)``
     - diagonal, pitch set by ``nfp``
   * - QP (quasi-poloidal)
     - ``(0, 1)``
     - poloidally closed, like QI contour topology

``helicity_n`` is in units of ``nfp`` (the simsopt convention). Runnable QA,
QH, and QP scripts are in ``examples/optimization/``.

Scalar geometry and profile targets
-----------------------------------

Here ``equilibrium_state`` contains VMEC's spectral equilibrium coefficients;
``solver_context`` contains the prepared grids, profiles, and transforms. It is
not elapsed run time. All of these are pure two-argument functions, traceable, cheap,
and composable with both gradient modes:

- :func:`~vmex.core.optimize.aspect_ratio`, the VMEC/simsopt effective
  aspect ratio;
- :func:`~vmex.core.optimize.volume`, plasma volume;
- :func:`~vmex.core.optimize.min_abs_iota`, the smallest ``|iota|`` over the
  half-mesh surfaces, and the default transform floor in the shipped
  optimization examples.  A floor on the profile *minimum* is what keeps the
  transform coming from shaping: a mean target is satisfiable while an
  interior surface sits near zero transform, which is exactly what a
  current-carried finite-beta profile does.
  :func:`~vmex.core.optimize.soft_min_abs_iota` is the smooth variant
  (``softmax``-weighted, so it stays within ``[min, max]``) for optimizers
  that stall on the ties of a hard minimum;
- :func:`~vmex.core.optimize.max_abs_iota`, the largest ``|iota|`` over the
  same surfaces, for capping the transform with ``opt.at_most(...)``;
- :func:`~vmex.core.optimize.mean_iota` /
  :func:`~vmex.core.optimize.edge_iota`, profile-average and boundary
  transform, for decks that genuinely want a target rather than a floor;
- :func:`~vmex.core.optimize.mirror_ratio`, ``(Bmax - Bmin)/(Bmax +
  Bmin)`` on one half-mesh surface (outermost by default), the practical QI
  knob.  It is the ``|B|`` *modulation depth*, not :math:`R_m = B_{\max}/B_{\min}`
  (they are related by :math:`R_m = (1+m)/(1-m)`); the open-mirror lane
  reports :math:`R_m` proper through :mod:`vmex.mirror.metrics`;
- :func:`~vmex.core.optimize.elongation_profile` /
  :func:`~vmex.core.optimize.max_elongation`, equivalent-ellipse boundary
  elongation from Fourier-exact area and perimeter line integrals over one
  field period;
- :func:`~vmex.core.optimize.min_boundary_curvature_radius`, the smallest
  poloidal radius of curvature of the boundary cross-sections, in metres; a
  floor keeps out tips sharper than coils can hold;
- :func:`~vmex.core.optimize.magnetic_well`, the standard vacuum-well
  measure (positive = well, stabilizing).

For an upper elongation bound, use ``opt.at_most`` rather than targeting
the threshold itself (see :ref:`objective-limits`).  This reproduces the usual
SIMSOPT QI constraint while remaining a pure traceable tuple term:

.. code-block:: python

   terms = [(opt.max_elongation, opt.at_most(8.0), 1.0)]

The default Fourier quadrature is resolved for optimization modes through
``max_mode=5``.  ``ntheta`` and ``nphi`` can be passed explicitly to
``elongation_profile`` or ``max_elongation`` for convergence studies.  The
hard maximum and the limit are nonsmooth only at exact ties or at the threshold;
away from those points their implicit derivatives are exact.

The surface convention matters when reproducing another workflow.  Goodman's
SIMSOPT helper evaluates mirror ratio near the axis, while the VMEX
default uses the outer half-mesh.  Select the former explicitly instead of
retuning an unexplained weight:

.. code-block:: python

   import functools

   near_axis_mirror = functools.partial(opt.mirror_ratio, s_index=1)

VMEX elongation uses constant-toroidal-angle boundary sections and an
equivalent ellipse reconstructed from exact Fourier area/perimeter
integrals.  The SIMSOPT helper intersects planes normal to the magnetic
axis and fits the same area/perimeter ellipse.  They agree closely on modest
shaping but are not identical; report the convention when a result sits on
the elongation threshold.

Two reporting diagnostics run on the host-side wout engine:
:func:`~vmex.core.optimize.d_merc` (Mercier interchange criterion) and
:func:`~vmex.core.optimize.l_grad_b` (the ``L_grad_B`` coil-complexity proxy).
Their live-state counterparts :func:`~vmex.core.stability.d_merc_state`,
:func:`~vmex.core.stability.jdotb_state`,
:func:`~vmex.core.stability.jdotb_residual`,
:func:`~vmex.core.stability.glasser_d_r_state`, and
:func:`~vmex.core.optimize.l_grad_b_state` are pure JAX and can be composed
with implicit differentiation.  ``jdotb_state`` reproduces the VMEC
``jdotb = <J.B>`` WOUT profile; ``jdotb_residual`` selects ``[2:-1]`` for a
least-squares current target.  ``glasser_d_r_state`` evaluates the
Glasser--Greene--Johnson resistive-interchange parameter, for which
``D_R <= 0`` is the necessary stability condition on nonzero-shear surfaces
provided the ideal prerequisite ``DMerc > 0`` also holds.
The convenience
:func:`~vmex.core.optimize.mercier_stability_residual` selects
``DMerc[2:-1]`` and returns
``smoothing * softplus((margin - DMerc) / smoothing)``.  Positive ``DMerc``
is stable, so target this residual to zero; the default ``margin=0`` and
``smoothing=1e-6`` give a smooth approximation to the instability limit
``max(-DMerc, 0)``.  Softplus is strictly positive at finite arguments, so a
stable surface approaches rather than reaches zero; its residual decreases
exponentially as ``DMerc - margin`` grows.

.. code-block:: python

   terms = [(opt.mercier_stability_residual, 0.0, 100.0)]
   result = opt.least_squares(terms, inp, max_mode=3, jac="implicit")

The analogous :func:`~vmex.core.optimize.glasser_stability_residual`
penalizes positive ``D_R[2:-1]``.  Exact zero-shear surfaces are physically
outside the GGJ criterion; the residual uses ``shear_epsilon=1e-8`` by
default so zero-shear seeds have finite optimization rows.  The reporting
profile keeps the strict zero default. Always include
:func:`~vmex.core.optimize.mercier_stability_residual` in the same objective
so ``DMerc > 0`` is enforced rather than treating ``D_R`` as a standalone
criterion. Then post-check
:func:`~vmex.core.optimize.mercier_shear_state` and require
``abs(S) >> shear_epsilon`` on every target surface; a regularized zero-shear
result is numerically defined but not a valid GGJ stability claim.

``L_grad_B`` has a fully traceable
``(equilibrium_state, solver_context)`` lane,
:func:`~vmex.core.optimize.l_grad_b_state`, same convention
(``L_grad_B = ``|B|`` sqrt(2 / ||grad B||_F^2)``, same sampling grid and radial
stencils, wout-lane parity to float round-off), rebuilt from the state-field
chain in pure JAX, so it works under ``jac="implicit"``.  The default hard
minimum over the surface grid is exact but has a jumping gradient when the
minimizing gridpoint switches; passing ``softmin_k=k`` selects the smooth
soft minimum ``-logsumexp(-k L)/k`` (a lower bound within
``log(ntheta*nphi)/k``), optimize with the smooth form, report the hard
minimum (gradient validated against the frozen-path FD to 1.7e-6):

.. code-block:: python

   import functools
   lgradb = functools.partial(opt.l_grad_b_state, softmin_k=50.0)
   result = opt.least_squares(
       [(qs, 0.0, 1.0), (lgradb, 0.35, 1.0)],
       inp, max_mode=3, jac="implicit")

Omnigenity and quasi-isodynamicity
----------------------------------

:class:`~vmex.core.omnigenity.QIResidual` is a smooth, lightweight QI
*surrogate*: bounce-distance uniformity, extremum alignment, and single-well
monotonicity evaluated on a pure-JAX Boozer ``|B|`` spectrum.  It is useful
for inexpensive scouting and exact-gradient tests, but an aggressive
high-mode optimization can reduce it without reducing the full Goodman
squash-and-shuffle distance.

:class:`~vmex.core.qi.ConstructedQIResidual` evaluates that fuller Goodman
construction on the same traceable spectrum.  It is the production QI target.
Use reduced angular and bounce sampling during optimization, then evaluate an
independent resolved grid for reporting:

.. code-block:: python

   from vmex.core.qi import ConstructedQIResidual

   surfaces = np.linspace(0.1, 1.0, 6)
   qi = ConstructedQIResidual(
       surfaces, mboz=12, nboz=12, nphi=61, nalpha=18, n_bounce=21
   )
   qi_report = ConstructedQIResidual(
       surfaces, mboz=14, nboz=14, nphi=101, nalpha=29, n_bounce=31
   )
   result = opt.least_squares(
       [(qi, 0.0, 10.0),
        (opt.aspect_ratio, 5.0, 0.005)],
       inp, max_mode=5, jac="implicit", use_ess=True)
   reported_qi = qi_report.total(result.equilibrium)

Sanity anchors, asserted for :class:`~vmex.core.omnigenity.QIResidual` in
``tests/test_omnigenity.py``: an analytically QI field scores ``< 1e-24``;
the bundled ``nfp1_QI`` deck scores at least 20x below a circular tokamak,
and lowest of the three when the (QA, deliberately non-QI) Landreman–Paul
configuration is added.  ``examples/optimization/QI_optimization.py``
starts from the circular ``input.minimal_seed_nfp2`` torus with a 0.05
rotating ellipse, spends one 15-evaluation stage with the shape terms
multiplied by 30 and then three 30-evaluation stages at ``max_mode`` 1, 2
and 3, and reaches constructed QI 1.4e-3 with the aspect, ι, mirror and
elongation limits met.  Stages of 15 evaluations stall near 5e-3: with the
grid argmin the constructed-QI rows are discontinuous in the boundary and
trust-region steps stay near 1e-4;
:doc:`/howto/optimize-a-boundary` describes the workflow.  The
Goodman-style *wout-lane* residual
(:func:`~vmex.core.qi.quasi_isodynamic_residual`, host NumPy,
``jac=None``) serves diagnostics and cross-checks.

The sampled value is part of the objective definition: always report the
surface set and discretization with a QI total.  For example, an outer-surface
diagnostic is not numerically interchangeable with a six-surface core-to-edge
objective.  The independent wout/Boozer implementation
(:func:`~vmex.core.qi.quasi_isodynamic_residual_from_wout`) remains the
cross-check for a finished configuration.

The branch matching, running extrema, and interpolation in the constructed
target are piecewise smooth. Changing ``nalpha``, ``nphi``, or ``n_bounce``
can therefore change the local optimization path even when the value at an
already-QI configuration is converged. For the common ``mboz=12`` optimization
lane, ``(nphi, nalpha, n_bounce)=(61, 18, 21)`` is a useful inexpensive grid;
the example above is the separate certification grid. At least
``nalpha >= 2*mboz + 1`` should be used for a resolved final check. No one
fixed grid guarantees the same basin across NFP and boundary mode number, so
use continuation or a short QP basin stage and verify the final ranking on the
certification grid.

.. note::

   Use ``QIResidual`` only as the explicitly named smooth surrogate.  For a
   production result, optimize ``ConstructedQIResidual`` and cross-check its
   resolved value against the wout/Boozer implementation.  See
   :ref:`confinement-qi-fidelity`.

For an action-based target, supply physical pitch values explicitly and
compose the QI and maximum-J terms like any other residuals.
``JInvariantQIResidual`` pools the actions of all complete wells at each
surface and pitch, without matching well families across field lines. Its
value can be positive in an :math:`\alpha`-independent field with distinct
well actions; it does not by itself quantify within-family omnigenity or
radial drift. It is a complementary orbit diagnostic, not a normalization-
equivalent replacement for the Goodman residual:

.. code-block:: python

   from vmex.core.maxj import MaximumJResidual
   from vmex.core.qi import JInvariantQIResidual

   surfaces = np.linspace(0.2, 0.9, 6)
   pitch = np.array([1.0 / 1.1, 1.0 / 1.0])
   qi_action = JInvariantQIResidual(surfaces, pitch)
   maximum_j = MaximumJResidual(surfaces, pitch)
   result = opt.least_squares(
       [(qi_action, 0.0, 1.0), (maximum_j, 0.0, 1.0)],
       inp, max_mode=6, jac="implicit")

For local within-well label dependence,
:func:`~vmex.core.qi.j_invariant_alpha_derivative_from_boozer` differentiates
each action at fixed physical pitch, including moving turning points and the
line element. Supply explicit ``alpha`` labels and the bounce-kernel inputs.
It returns ``action_alpha_derivative`` without matching or weighting wells;
unequal label-independent actions have zero derivative. Invalid wells give
NaN; complete interior wells remain usable in a cut trace. See the function
for topology, interpolation-cell, separatrix, and convergence limits.

The two classes do not impose a shared weight. ``MaximumJResidual`` evaluates
the outward slope ``dJ/ds`` at common pitch using matched wells;
invalid topology is NaN rather than a favorable zero. See
:doc:`/explanation/confinement` for the sign and matching contract.

For continuation from a rough QI seed, use
:class:`~vmex.core.maxj.ConstructedMaximumJResidual` first. It evaluates the
radial action slope in Goodman's differentiable squash-and-shuffle field;
finish with ``MaximumJResidual`` so the optimized, unmodified field supplies
the reported certificate.

When both terms use the same surfaces and pitch,
:class:`~vmex.core.maxj.JInvariantQIAndMaximumJResidual` concatenates their
cost-weighted rows after one shared Boozer transform.

The constructed-QI interpolation fixes the first well wall at its prescribed
maximum field. This removes roundoff amplification at nearly coincident nodes
and preserves its derivative; it does not change the QI target.

.. _objectives-mapped-pwo:

Mapped-field contour variance
-----------------------------

:class:`~vmex.core.pwo.MappedPwOResidual` evaluates a live Boozer spectrum on
fixed mapped coordinates and returns flattened least-squares rows. Its default
normalization uses the live Boozer mean field on each surface::

   from vmex.core.pwo import MappedPwOResidual

   mapped = MappedPwOResidual(
       [0.25, 0.5, 0.75],
       a=0.3, b=0.0, c=-2.0, eta_min=2.8, ngamma=32, neta=32)

``total`` is the sum of squared rows: the surface-weighted gamma variance
divided by live ``B00**2``, averaged over eta. This is invariant under field
rescaling and includes derivatives of the normalization. Supplying ``b_ref``
selects an explicit fixed positive field reference in tesla instead. Surface weights are normalized to sum to one; this is a coordinate
average, without a physical-area Jacobian factor.

``compute_state`` also returns the mapped field, branch means, Jacobian,
conservative Jacobian lower bound, toroidal-span upper bound and sampled
area fraction. The map rejects uncertified nonfolding domains, nonpositive
reference fields and nonpositive mapped fields. Full-surface field bounds,
geometry and transport remain separate checks. ``diagnostics_state`` reuses
the transform for sampled full-surface extrema; ``physical_metrics`` checks
these limits, signed iota, aspect ratio, oriented Jacobian and solver residuals.
The signed transform is live;
freeze the map parameters, cut and quadrature, not iota or the default field scale.
See :ref:`confinement-mapped-pwo` for the formula and its relation to bounce
action.

**Map validity.** ``limit_map=True`` clips ``(a, b, c, eta_min)`` on each surface
to the closest one-to-one map for the live ``iota``, so every parameter value
gives a valid residual. Without it, an invalid map makes the rows non-finite.

**Free map.** :class:`~vmex.core.pwo.FreeMapProblem` wraps a boundary stage whose
first residual rows are ``mapped.spectrum_state`` and adds the map parameters
to the least-squares variables. The map does not change the equilibrium, so its
Jacobian columns come from the kernel alone. Parameters move through a sigmoid
inside ``FreeMapProblem.MAP_BOUNDS``, and a penalty keeps the mapped area
fraction above ``area_floor``, so the fit cannot shrink the map to nothing.
``values(x)`` returns the optimized parameters.

**Constraints that the variance does not see.** Each is a function of the state used
as a limit, as in ``(opt.edge_jacobian_ratio, opt.at_least(0.25), 100.0)``
(see :ref:`objective-limits`).

- ``opt.edge_jacobian_ratio`` returns the min/max Jacobian ratio in each of
  the outermost three radial cells. A pinched outer cell passes on the
  optimizer's grid but flips the Jacobian sign when the boundary is re-solved on
  a finer ``ns``, so the final solve fails. A floor of 0.25 prevents this.
- ``opt.axis_excursion`` returns the RMS size of the magnetic axis' helical
  harmonics in metres. A ceiling keeps the axis from winding away from a circle
  as the boundary gains helicity.

``examples/optimization/pwO_optimization.py`` combines these with the aspect
ratio, an ``|iota|`` floor, a mirror-ratio ceiling and an optional magnetic well; see
:ref:`optimization-low-transport`.

Fast-ion confinement (Gamma_c, Gamma_alpha)
-------------------------------------------

:class:`~vmex.core.fastion.GammaC` returns one ``Gamma_c`` row per flux
surface (Velasco et al. 2021, eqs. 14-16, the Boozer-coordinate form of
Nemov et al. 2008, eq. 61), so the least-squares cost is the weighted sum
of ``Gamma_c**2``.  ``Gamma_c`` is a proxy rather than a loss law: Velasco
et al. 2021 (section 5.4) validate ``Gamma_alpha`` as the predictor of the
prompt-loss fraction, and :class:`~vmex.core.fastion.GammaAlpha` returns
a smoothed estimate of the fraction of all births on lost trapped orbits
(eq. 25, ripple wells ignored), between zero and the trapped fraction.
Both can be differentiated through the implicit solve, with the limit
:ref:`below <fast-ion-gradient-resolution>`; use
``forward_ftol=1e-14`` and ``adjoint_tol=1e-13`` so the adjoint is accepted
and accurate.  The numerical budget is a
:class:`neo_jax.fastion.FastIonBudget` (``budget=``); its definitions and
the convergence numbers are on :doc:`/explanation/confinement`:

.. code-block:: python

   from neo_jax.fastion import FastIonBudget
   from vmex.core.fastion import GammaAlpha, GammaC, fast_ion_from_state

   gamma_c = GammaC([0.35, 0.6, 0.85], budget=FastIonBudget())
   result = opt.least_squares(
       [(qs, 0.0, 1.0), (gamma_c, 0.0, 1.0)],
       inp, max_mode=6, jac="implicit", forward_ftol=1e-14, adjoint_tol=1e-13)
   eq = result.equilibrium
   report = fast_ion_from_state(eq.state, eq.runtime, [0.35, 0.6, 0.85])

Stellarator-symmetric states with ``iota != 0`` on the target surfaces
(surfaces through ``iota ~ 0`` return NaN rather than a plausible number).

A separate :class:`~vmex.core.fastion.DriftAlignment` term uses the optional
``neo_jax.fastion.drift_alignment`` kernel. It needs a build providing that
function. The older ``neo-jax==1.3.2`` still supports both Gamma terms.

.. code-block:: python

   from vmex.core.fastion import DriftAlignment
   term = DriftAlignment([0.35, 0.6, 0.85], floor=0.01, budget=FastIonBudget())
   rows = term(eq)
   diagnostics = term.compute_state(eq.state, eq.runtime)

This term integrates :math:`n^2/(n^2+d^2+\delta^2)` over trapped births,
where :math:`n,d` are the radial and precessional drift integrals divided
by the same bounce weight. The denominator is regular at joint zeros.
Vary the positive ``floor`` :math:`\delta` in those units independently
of the grid. The example value is illustrative. The cost is a weighted
sum of squared scores. Check the same-grid trapped fraction in
``diagnostics["f_trapped"]``. The score omits event order and distance to
the edge, so validate candidate improvements with orbit following.

.. _fast-ion-gradient-resolution:

.. warning::

   The measurements below use the two-cut rule of ``neo-jax==1.3.2``.
   They do not establish convergence for a different kernel or budget.
   With that rule both gradients were unresolved at 64 nodes per
   piece of a well (up to three pieces).  On that same grid
   the ``Gamma_c`` gradient agrees with differences of the value to 1 to 3 %
   where it was checked: it holds the points where wells are cut fixed.
   ``Gamma_alpha`` has corners, where the slope differs on the two sides.
   Measured on ``nfp4_QH_warm_start`` along one boundary coefficient, with 16
   field lines:

   .. list-table::
      :header-rows: 1

      * - Quantity
        - 64 nodes
        - 128
        - 256
        - 512
      * - ``Gamma_c`` slope, :math:`s=0.5167`
        - 0.960
        - 0.509
        - 0.475
        - 0.506
      * - ``Gamma_alpha`` slope, :math:`s=0.5167`, step 3e-8
        - 1.55
        - 1.27
        - 2.51
        - not run
      * - ``Gamma_alpha`` slope, :math:`s=0.5167`, step 1e-7
        - 1.37
        - -0.29
        - 2.39
        - 0.88
      * - ``Gamma_c`` slope, :math:`s=0.4833`
        - 0.704
        - 0.436
        - not run
        - not run
      * - ``Gamma_alpha`` slope, :math:`s=0.4833`
        - -4.27
        - 1.28
        - not run
        - not run

   The slopes are central differences over a coefficient step of 1e-7 unless the
   row names another.  The -0.29 at 128 nodes isn't the local slope: that step
   crosses a corner, and the gradient there is 1.27, as with the smaller step.
   At 512 nodes only the one step was run, so a corner inside it isn't ruled out.
   At :math:`s=0.4833` the two steps agree to 1 % on both grids.

   At the default budget the ``Gamma_c`` gradient is 1.6 to 2 times the slope on
   finer grids, with the same sign.  The ``Gamma_alpha`` gradient changes sign
   from 64 to 128 nodes at :math:`s=0.4833`, so don't optimize it.  The values
   are much less sensitive: from 64 to 128 nodes ``Gamma_c`` changes by 1.5 to
   2.1 % and ``Gamma_alpha`` by 2.2 to 2.3 %.
   No tested setting is confirmed as resolved, also in the number of field
   lines: at :math:`s=0.5167` with 64 nodes, going from 16 to 32 lines moves the
   slope over a step of 1e-5 from 0.967 to 1.084 for ``Gamma_c`` and from 0.31 to
   -1.07 for ``Gamma_alpha``.  At :math:`s=0.5167` the ``Gamma_c`` slope over
   steps of 3e-4 and 1e-3 changes by at most 3.1 % from 128 to 256 nodes and
   0.5 % from 16 to 32 lines; the gradient itself wasn't checked this way.  For
   ``Gamma_alpha`` the same slopes change by a factor of two to three from 128
   to 256 nodes.
   With the two-cut rule, use at least 128 nodes for ``Gamma_c`` (``FastIonBudget(n_well=128)``)
   and check the optimized boundary by comparing values on a finer grid.
   The first derivative taken through :class:`~vmex.core.fastion.GammaAlpha`
   gives a ``RuntimeWarning``.  One configuration and one direction were measured.

Bootstrap current (Redl)
------------------------

:mod:`vmex.core.bootstrap` implements the Redl (2021) analytic
bootstrap formula, differentiably, plus the machinery to make an
equilibrium's current profile self-consistent with it (reproducing the workflow of Landreman–Buller–Drevlak, arXiv:2205.02914):

- :class:`~vmex.core.bootstrap.KineticProfiles`, prescribed
  ``n_e/T_e/T_i/Z_eff`` polynomials in ``s`` (objective parameters, not
  VMEC inputs);
- :class:`~vmex.core.bootstrap.RedlBootstrapMismatch`, the paper's
  ``f_boot``: the normalized mismatch between the equilibrium's
  ``<J.B>`` (:func:`~vmex.core.bootstrap.vmec_j_dot_B`, via the MHD
  identity) and the Redl prediction
  (:func:`~vmex.core.bootstrap.j_dot_B_redl`).  Dual-lane: a
  wout-table lane with simsopt ``VmecRedlBootstrapMismatch`` parity, and a
  traceable ``residuals_state`` lane for ``jac="implicit"``.  Evaluated on
  the published optima of arXiv:2205.02914, ``f_boot`` lands at 2.5e-4 (QA,
  2.5% beta), 3.5e-5 (QH 2.5%), 1.3e-4 (QH 5%);
- ``least_squares(..., current_dofs=k)``, frees the first ``k`` current
  coefficients or ``I'(s)`` spline-knot values plus ``CURTOR`` alongside the
  boundary harmonics, in both gradient modes;
- :func:`~vmex.core.optimize.resample_current_profile`, resamples the
  represented enclosed-current profile onto a chosen number of spline knots,
  so continuation stages can add radial flexibility without changing their
  starting equilibrium;
- :func:`~vmex.core.bootstrap.self_consistent_bootstrap`, a
  fixed-boundary Picard loop that iterates the current profile to
  bootstrap consistency (hot-restarted solves; a tokamak test case
  converges in 9 iterations, ``f_boot`` 0.37 to 3.4e-3).

.. code-block:: python

   from vmex.core.bootstrap import KineticProfiles, RedlBootstrapMismatch

   profiles = KineticProfiles(                      # paper profiles:
       ne_coeffs=4.13e20 * np.array([1, 0, 0, 0, 0, -1]),  # n0 (1 - s^5)
       Te_coeffs=12.0e3 * np.array([1, -1]),               # T0 (1 - s)
       Ti_coeffs=12.0e3 * np.array([1, -1]))
   boot = RedlBootstrapMismatch(profiles, helicity_n=0)    # 0 = QA
   inp = opt.resample_current_profile(inp, 6)
   result = opt.least_squares(
       [(qs, 0.0, 1.0), (boot, 0.0, 1.0), (opt.aspect_ratio, 6.0, 1.0)],
       inp, max_mode=4, jac="implicit",
       current_dofs=5)          # five spline shapes + CURTOR; one knot is fixed

The complete runnable workflows are
``examples/optimization/QA_optimization_bootstrap.py``,
``QH_optimization_bootstrap.py`` and ``QI_optimization_bootstrap.py``
(the last continues the vacuum design of ``QI_optimization.py`` up a beta ladder,
with ``BOOTSTRAP``, ``MAGNETIC_WELL_FLOOR``, ``MERCIER`` and ``GAMMA_C_STAGES``
switching the current, magnetic-well, Mercier and Gamma_c rows independently);
``QA_optimization_low_bootstrap.py`` and ``optimize_bootstrap_current.py`` add a
row on the Redl ``<J.B>`` itself (target 0), and
``QI_optimization_bootstrap_dkx.py`` replaces the Redl mismatch row with DKX's
kinetic one (``dkx.bootstrap.KineticBootstrapMismatch``);
``QI_optimization_bootstrap_er.py`` evaluates it at the ambipolar ``E_r``
(``ambipolar=True``).  Their
setup has two distinct steps:

1. ``KineticProfiles`` describes the density and temperature seen by the
   Redl model.  Coefficients are in increasing powers of normalized toroidal
   flux ``s``; for example ``[1, 0, 0, 0, 0, -1]`` is ``1-s**5`` and
   ``[1, -1]`` is ``1-s``.  These profiles do not silently replace VMEC's
   pressure profile, so the examples explicitly give VMEC the matching
   ``p = e ne (Te + Ti)`` profile and calibrate its scale to the target beta.
2. ``self_consistent_bootstrap`` alternates a hot-restarted equilibrium solve,
   evaluation of the Redl ``<J.B>`` target, and a power-series refit of
   ``I'(s)``/``CURTOR``.  ``degree`` is the fitted current-polynomial degree,
   ``s_eval`` is the radial collocation grid, ``tol`` bounds the relative
   current-profile mismatch, and ``relax < 1`` damps difficult high-beta
   fixed points.  The returned input and equilibrium seed the differentiable
   optimization; the Picard loop itself is not differentiated.

Before each continuation stage the examples call
``resample_current_profile(inp, n_spline)`` and then use
``current_dofs=n_spline-1``. The uniform ``I'(s)`` knots preserve ``I(s)``
at the stage boundary; one ordinate stays fixed while the others and
``CURTOR`` become optimization variables. The fixed ordinate removes the
otherwise redundant profile scale. Increasing ``N_CURRENT_SPLINE`` adds radial
current flexibility; it does not change the VMEC boundary ``max_mode``.
ESS scales only boundary
Fourier modes, so current values use a separate parameter scale. In the examples,
``PARAMETER_STEP`` is the characteristic low-order boundary-coefficient step,
``CURRENT_PARAMETER_STEP`` is the characteristic normalized-current step,
and ``MAX_PARAMETER_CHANGE`` is a broad per-stage safety box measured in
those step units.  A safety box should not be active at the solution; exact
hits indicate an artificial optimization floor.  Passing
``restart_from=equilibrium`` when constructing the next
:class:`~vmex.core.problem.VmecProblem` remaps the converged state to its new
resolution and avoids a cold magnetic-axis guess.

The QA/QH examples also include
:func:`~vmex.core.stability.mercier_stability_residual` (stable ``DMerc > 0``)
and :func:`~vmex.core.stability.glasser_stability_residual` (stable ``DR <= 0``
where shear is nonzero). These dimensional VMEC values are much larger than
QS or beta residuals, so their weights must be calibrated explicitly. Their
live-state derivatives are checked in ``tests/test_implicit_grad.py`` against
frozen-path finite differences
(:func:`~vmex.core.implicit.frozen_path_directional_fd`), which Newton-solve
the same frozen residual at the perturbed parameters. That verifies the
linearization, not agreement with independently reconverged equilibria.

For a vacuum design, :func:`~vmex.core.stability.trial_pressure_d_merc_state`
and :func:`~vmex.core.stability.trial_pressure_glasser_d_r_state` replace the
explicit pressure-gradient term in the Mercier/Glasser expressions by a
chosen trial beta and pressure shape while freezing geometry and current.
Their ``*_stability_residual`` forms are AD-transparent objective rows. This
is a fast pressure-sensitivity proxy, not a finite-beta certificate: it omits
the pressure-driven geometry, current, and Shafranov-shift response, so the
candidate must be re-solved at finite pressure.
``QA_optimization_DMerc_vacuum.py`` exposes the workflow with ``TRIAL_BETA``
and ``USE_TRIAL_STABILITY = True``; ``QH_optimization.py`` carries the same
controls with the lane disabled by default. The stability
rows are introduced only after a QA basin exists, normalized to that stage's
incoming values, and increased in explicit continuation stages. Their
one-dimensional tuple weights are zero for ``s < 0.2``, where the criterion is
singular, and grow smoothly toward the edge, where stability is usually
hardest. The script prints this radial choice whenever it is active. A small
positive ``STABILITY_MARGIN`` avoids accepting a roundoff-level sign change.
The example then adds 0.1% pressure and polishes the *actual* finite-beta
``DMerc`` and ``DR`` on radial grids ending at ``NS=101``.  Only this resolved
finite-pressure equilibrium is reported as the physical stability certificate;
the vacuum and frozen-geometry curves remain useful screening diagnostics.

The QA/QH bootstrap examples write a separate
``*_bootstrap_current.png`` overlay of the equilibrium and Redl
``<J.B>`` profiles. :meth:`~vmex.core.bootstrap.RedlBootstrapMismatch.current_profiles`
returns the same three arrays for custom reporting.

MHD stability
-------------

:mod:`vmex.core.stability` provides the infinite-n ideal-ballooning
objective, a JAX port of the COBRA eigenproblem in the Gaur
*et al.* formulation (*Plasma Phys. Control. Fusion* **67**, 125015 (2025),
arXiv:2410.04576), with field-line coefficients per simsopt's
COBRA-validated ``vmec_fieldlines`` conventions and a batched
banded symmetric-tridiagonal solve (bisection for the top root, Hellmann--Feynman first derivative):

- :func:`~vmex.core.stability.ballooning_lambda`, the most-unstable
  eigenvalue per (surface, field line, ballooning parameter); ``λ > 0`` is
  unstable, with ``λ = (γ a_N/v_A)²``;
- :func:`~vmex.core.stability.ballooning_residual`, one limit row
  ``max(λ - threshold, 0)`` per line, the least-squares form of Gaur
  *et al.* (2025) and DESC's ``BallooningStability``.  Also exported as
  :func:`~vmex.core.optimize.ballooning_residual`.  ``worst_weight=w > 0``
  appends the row ``w max_lines max(λ - threshold, 0)``; the solver squares
  every row, so the objective is ``Σ max(λ - λ0, 0)² + w² m²`` with ``m``
  the largest ``max(λ - λ0, 0)`` over all surfaces and lines.  It is the
  least-squares counterpart of the worst-line term of DESC (``w1``, default
  10) and Gaur *et al.*, who take the maximum per surface and add the terms
  before squaring;
- :func:`~vmex.core.stability.ballooning_growth_rate`, the largest ``λ``
  over all lines (``reduction="softmax"`` gives the bound
  ``T log Σ exp(λ/T)``, within ``T log N`` above it).

.. code-block:: python

   from functools import partial
   from vmex.core.stability import ballooning_residual

   rows = partial(ballooning_residual, surfaces=[0.6, 0.8, 0.9, 0.95],
                  zeta0s=np.linspace(-0.5 * np.pi, 0.5 * np.pi, 5))
   terms = [(qs, 0.0, 1.0), (rows, 0.0, 30.0)]
   result = opt.least_squares(terms, inp, max_mode=2)

``examples/optimization/QA_optimization_ballooning.py`` runs this end to end
on a seed that is Mercier-stable and ballooning-unstable, the case the
objective exists for, since the interchange criteria see nothing to fix.

Three choices are worth making deliberately:

- **Scan** ``zeta0``, as Gaur *et al.* (2025, Sec. 4) do.  On a
  three-dimensional state ``λ`` depends on the ballooning parameter, so the
  single-point default ``zeta0s=(0.0,)`` can under-report its maximum.
- **Resolve the line.**  The default 1281 points over twenty turns is 64
  per poloidal turn.  The domain matters more than the grid: five turns
  read the largest ``λ`` of the DSHAPE deck of ``vmex --stability`` 30 %
  low, twenty within 1.2e-3.  An optimization may use a shorter line for
  speed, as the example does, but check the result at the default.
- **Name surfaces by** ``s``.  ``surfaces=`` evaluates the same flux surface
  on every radial grid; ``s_indices=`` picks grid nodes, which move when
  ``ns`` changes.

Asymmetric (``lasym``) states are supported: the sine-parity ``R``/``Z``/``λ``
spectra carry through the PEST angle map and the field-line geometry.  An
asymmetric equilibrium has no ``α -> -α`` parity, so the default field lines
span the full ``[0, 2π)`` there and ``zeta0`` should be scanned over both
signs.

Everything inside is JAX AD (geometry derivatives included), so it composes
with both gradient modes; ``d(growth)/d(pres_scale)`` matches a central
difference at ``h = 1e-4`` to 4.7e-9 relative, and the objective destabilizes
monotonically with pressure on the solovev family, in sign agreement with
Mercier.  For
interchange stability, combine with
:func:`~vmex.core.optimize.magnetic_well` (traceable) or
:func:`~vmex.core.optimize.mercier_stability_residual` (traceable); retain
:func:`~vmex.core.optimize.d_merc` for wout-lane reporting or ``jac=None``.

Turbulence proxies (GKX)
------------------------

:mod:`vmex.core.turbulence` wires the gyrokinetic proxies of
`GKX <https://github.com/uwplasma/GKX>`_ (uwplasma's
JAX-native Hermite–Laguerre flux-tube solver;
``pip install "vmex[turbulence]"``) into the objective protocol:

- :func:`~vmex.core.turbulence.gk_fieldline_geometry` /
  :func:`~vmex.core.turbulence.gk_fieldline_geometry_from_wout` /
  :func:`~vmex.core.turbulence.flux_tube_geometry`, sample one field
  line of the converged interior solution into GS2/GX-normalized flux-tube
  geometry (``bmag``, ``gds2/gds21/gds22``, curvature/grad-B drifts, …),
  pure JAX, no gkx import needed.  The WOUT route accepts an in-memory object
  or any VMEC-compatible file and evaluates the same spectral contract without
  reconstructing or re-solving an equilibrium;
- :func:`~vmex.core.turbulence.turbulent_growth_rate`, the dominant
  linear ITG/TEM growth rate on that flux tube.  Fully differentiable in
  *both* gradient modes.  ``r_over_lt``/``r_over_ln`` are ``R/L`` and are
  divided by the equilibrium's aspect ratio on the way in, since GKX's
  operator consumes ``a/L``; pass ``params_linear`` to give it ``a/L``
  directly.  Measured on the shaped tokamak deck with ``n_laguerre=3`` and
  ``n_hermite=8`` at the Cyclone-base drive ``R/L_Ti = 6.9`` (aspect 2.643, so
  ``a/L_Ti = 2.611``): 0.144 ``v_th/L``, and -0.005 (damped) at ``R/L_Ti = 1``.
  The default 2 x 3 moments give 0.188 and a spurious 0.005.  Reverse and
  forward AD are gated against finite differences to 1e-5 relative;
- :func:`~vmex.core.turbulence.quasilinear_flux_proxy`, the
  mixing-length heat-flux surrogate.  It weights the
  dominant *eigenvector*; GKX's implicit eigenpair rule differentiates it in
  both modes, so it takes ``jac="implicit"`` like the growth rate.

.. _gkx-drift-convention:

The arrays of ``gk_fieldline_geometry`` hold the magnetic drifts of GS2 and
SIMSOPT, which are twice GKX's for the same field line. The package that hands
the arrays to GKX halves them, once:

.. list-table::
   :header-rows: 1
   :widths: 46 30 24

   * - route
     - halved in
     - right from
   * - ``flux_tube_geometry``, ``turbulent_growth_rate``,
       ``quasilinear_flux_proxy``, ``turbulence_objective_vector``
     - VMEX
     - VMEX after 0.18.2, any GKX
   * - ``gkx.geometry.from_vmex``, ``from_vmex_wout``, ``from_vmex_mirror``
     - GKX
     - GKX after 2.12.1, any VMEX

Up to these versions the route used doubled drifts, and its growth rates and
heat fluxes are wrong. ``vmex --turbulence`` was never affected: GKX builds that
flux tube from the WOUT file.

.. code-block:: python

   from vmex.core.turbulence import turbulent_growth_rate

   terms = [(qs, 0.0, 1.0),
            (turbulent_growth_rate, 0.0, 0.5)]      # push gamma toward 0
   result = opt.least_squares(terms, inp, max_mode=3, jac="implicit")

Which objectives differentiate how
----------------------------------

.. list-table::
   :header-rows: 1
   :widths: 38 14 16 32

   * - objective
     - ``jac=None``
     - ``jac="implicit"``
     - why
   * - :class:`~vmex.core.optimize.QuasisymmetryRatioResidual`
     - yes
     - yes
     - traceable ``residuals_state`` lane
   * - scalar targets (aspect, volume, iota, mirror, elongation, well)
     - yes
     - yes
     - pure ``(equilibrium_state, solver_context)`` functions
   * - :class:`~vmex.core.omnigenity.QIResidual`
     - yes
     - yes
     - traceable Boozer transform + smooth level-space residual
   * - :class:`~vmex.core.qi.JInvariantQIResidual`
     - yes
     - yes
     - pooled physical-pitch action dispersion over complete wells
   * - :class:`~vmex.core.maxj.MaximumJResidual`
     - yes
     - yes
     - signed radial action slope with matched well identity
   * - :class:`~vmex.core.maxj.DriftConfinementResidual`
     - yes
     - yes
     - limit on the smooth maximum radius of bounce-averaged drift orbits
   * - :class:`~vmex.core.maxj.JInvariantQIAndMaximumJResidual`
     - yes
     - yes
     - shared-transform pooled action dispersion and maximum-J rows
   * - :class:`~vmex.core.fastion.GammaC`
     - yes
     - yes
     - Boozer-line Hermite bounce kernel, exact bounce points, drift integrals of J
   * - :class:`~vmex.core.bootstrap.RedlBootstrapMismatch`
     - yes
     - yes
     - dual lane (wout parity / traceable)
   * - :func:`~vmex.core.optimize.ballooning_residual`
     - yes
     - yes
     - all-JAX eigenproblem, one limit row per field line
   * - :func:`~vmex.core.turbulence.turbulent_growth_rate`
     - yes
     - yes
     - GKX implicit eigenpair rule: JVP + VJP
   * - :func:`~vmex.core.optimize.l_grad_b_state`
     - yes
     - yes
     - traceable ``L_grad_B`` lane (soft-min via ``softmin_k``)
   * - :func:`~vmex.core.optimize.l_grad_b_excess_state`
     - yes
     - yes
     - one-sided pointwise rows for a minimum gradient scale length
   * - :func:`~vmex.core.optimize.weighted_magnetic_well`
     - yes
     - yes
     - volume-derivative well between two user-chosen radial regions
   * - :func:`~vmex.core.optimize.d_merc_state`,
       :func:`~vmex.core.optimize.mercier_stability_residual`
     - yes
     - yes
     - traceable Mercier profile / smooth interior instability limit
   * - :func:`~vmex.core.optimize.jdotb_state`,
       :func:`~vmex.core.optimize.jdotb_residual`,
       :func:`~vmex.core.optimize.mercier_shear_state`,
       :func:`~vmex.core.optimize.glasser_d_r_state`,
       :func:`~vmex.core.optimize.glasser_stability_residual`
     - yes
     - yes
     - traceable VMEC ``<J.B>`` and GGJ resistive-interchange profile /
       smooth upper-bound residual
   * - :func:`~vmex.core.optimize.d_merc`,
       :func:`~vmex.core.optimize.l_grad_b`
     - yes
     - no
     - host-NumPy wout engine (``l_grad_b``: use
       :func:`~vmex.core.optimize.l_grad_b_state` instead)
   * - :func:`~vmex.core.qi.quasi_isodynamic_residual` (wout lane)
     - yes
     - no
     - host-NumPy Boozer tables (use
       :class:`~vmex.core.omnigenity.QIResidual` instead)
   * - :func:`~vmex.core.turbulence.quasilinear_flux_proxy`
     - yes
     - yes
     - GKX implicit eigenpair rule (bordered tangent): JVP + VJP

``jac="implicit"`` requires a fixed-boundary problem. Its boundary parameter
map supports both symmetric and ``LASYM = T`` equilibria. Traceable
quasisymmetry, quasi-isodynamicity, Mercier, Glasser and ``jdotb`` objectives
support both symmetry modes; individual objectives document any narrower
scope. The eight scripts in ``examples/optimization/stellarator_asymmetry``
pair QA/QH/QP/QI with vacuum/finite-beta runs. They copy the immutable input
arrays, set ``LASYM=True``, and add finite ``RBS(1,1)`` and ``ZBC(1,1)`` seed
coefficients so a local optimizer is not trapped in the symmetric subspace.
Twice as many boundary families enlarge the search space but do not by
themselves guarantee a lower minimum; compare equal solve budgets and inspect
the reported asymmetric norm. See
:doc:`/howto/optimize-a-boundary` for the gradient machinery and measured cost of each
piece.

Writing your own objective
--------------------------

Any function of the converged equilibrium is already an objective.  For
finite differences, one argument is enough:

.. code-block:: python

   terms = [(lambda eq: float(eq.wout.b0), 1.0, 1.0)]   # target B0 = 1 T

For implicit gradients, write it as a pure two-positional
``(equilibrium_state, solver_context)`` JAX function, the scalar targets in
:mod:`vmex.core.optimize` (~10 lines each) are the templates to copy.
If it returns a vector, each entry becomes a Gauss–Newton residual row;
give a class a ``residuals_state(equilibrium_state, solver_context)`` method and a
``J(eq)``/``__call__`` pair and it will work in both modes, like the
built-in residual classes.
