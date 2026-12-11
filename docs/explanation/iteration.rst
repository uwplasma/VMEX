The solver: iteration, preconditioning and multigrid
====================================================

Each VMEX iteration follows VMEC2000's ``funct3d`` ordering: synthesize the
geometry from the spectral state, form the fields and forces, project the
residuals back to Fourier space, precondition them, and advance with a damped
second-order Richardson step. ``NS_ARRAY`` repeats this on a ladder of radial
grids. This page documents the discretization, the update and its controller,
the restart rules, the two preconditioners, the multigrid ladder and hot
restart, and the two execution lanes. The equations being solved are in
:doc:`variational-problem`.

Discretization summary
----------------------

Radial grid
~~~~~~~~~~~

A uniform grid in :math:`s \in [0,1]` with ``ns`` points:

.. math::

   s_j = \frac{j}{ns-1},\qquad j=0,\dots,ns-1.

Following VMEC2000, quantities live on a mix of the *full mesh* (:math:`s_j`)
and the *half mesh* (:math:`s_{j-1/2}`): geometry derivatives, the Jacobian,
and ``|B|``-type quantities are half-mesh; R/Z coefficients and ``iotaf`` are
full-mesh. Odd-m coefficients are stored internally with the axis-regular
:math:`\sqrt{s}` factor removed (``scalxc``, see
:doc:`variational-problem`), and R/Z and :math:`\lambda`
evolution starts from the m-dependent ``jmin2``/``jlam`` radial indices
(``vmec_params.f``). These conventions are implemented in
:mod:`vmex.core.geometry` and :mod:`vmex.core.setup`.

Angular grids and Fourier transforms
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Uniform tensor-product grids in :math:`\theta` and :math:`\zeta` (one field
period) with VMEC's symmetry-reduced theta extent. The analysis transform
(``tomnsps``) is the two-stage weighted DFT of
:doc:`variational-problem`, built from precomputed trig tables
(``fixaray.f``) in :mod:`vmex.core.fourier`; the transforms
(``totzsps/totzspa`` synthesis, ``tomnsps/tomnspa`` analysis) are batched
``dot_general`` matmuls in :mod:`vmex.core.transforms`, GEMM-friendly
and XLA-fusable while matching VMEC2000 normalization exactly.

Geometry pipeline
~~~~~~~~~~~~~~~~~

Per iteration (:mod:`vmex.core.geometry`, VMEC2000 ``jacobian.f``):

1. synthesize :math:`(R,Z,\lambda)` and their angular derivatives on the
   ``(s,\theta,\zeta)`` grid from the spectral state;
2. form radial derivatives on the half mesh;
3. compute the half-mesh Jacobian :math:`\sqrt{g}` and the metric elements
   ``guu, guv, gvv``;
4. evaluate the Jacobian sign proxy :math:`\tau`; a sign change away from the
   axis flags a bad Jacobian (``irst = 2``).

The Richardson update
---------------------

VMEX evolves the stacked Fourier coefficients :math:`\mathbf{x}` of
:math:`(R,Z,\lambda)` with VMEC2000's preconditioned, damped second-order
Richardson ("momentum") iteration, a discretization of

.. math::

   \ddot{\mathbf{x}} + \frac{1}{\tau}\dot{\mathbf{x}} = P^{-1} F(\mathbf{x}),

with :math:`F` the spectral force residual and :math:`P` the preconditioner
described below. One step is

.. math::

   \mathbf{v}_{k+1} = \mathrm{fac}\,\bigl(b_1\,\mathbf{v}_k + \Delta t\,P^{-1}F(\mathbf{x}_k)\bigr),
   \qquad
   \mathbf{x}_{k+1} = \mathbf{x}_k + \Delta t\,\mathbf{v}_{k+1},

with :math:`b_1 = 1 - \Delta\tau`, :math:`\mathrm{fac} = 1/(1 + \Delta\tau)` and
the damping

.. math::

   \Delta\tau = \tfrac{1}{2}\,\Delta t\,\langle \mathrm{otau}\rangle,
   \qquad
   \mathrm{otau}_k = \min\!\left(\left|\ln\frac{\mathrm{fsq}_k}{\mathrm{fsq}_{k-1}}\right|,\; 0.15\right) \Big/ \Delta t,

averaged over the last ``ndamp = 10`` steps, where :math:`\mathrm{fsq}` is the
preconditioned residual sum (``evolve.f``). The window resets to the cap after
every restart. :func:`~vmex.core.step.damping_coefficients` advances the
window and returns ``(b1, fac)``, :func:`~vmex.core.step.momentum_update`
applies the update, and the traced controller scalars (``delt``, damping
history, best-residual trackers, ``iter1``, ``ijacob``) live in
:class:`~vmex.core.step.StepControl`. The controller tracks the minimum of the
preconditioned residual (``res0``) and of the physical residual (``res1``);
growth triggers the restart rules below.

The iteration is *not* a monotone descent on :math:`W`, and it does not test
for one. Hirshman and Whitson (1983) guarantee monotone decrease only for
first-order (:math:`\ddot{\mathbf{x}} = 0`) descent; the second-order term
trades that guarantee for a faster asymptotic rate. Every step is taken
unconditionally, with no line search and no energy comparison; the only
intervention is the restart test in the solver loop, a residual test.

Convergence is declared when the *physical* residuals satisfy
``fsqr, fsqz, fsql <= ftolv`` simultaneously; the residual norms and the m=1
constraint rotation follow ``residue.f90`` (:mod:`vmex.core.residuals`).

Restart control (``restart.f``)
-------------------------------

The loop keeps a checkpoint of the best state and applies VMEC2000's exact
back-off rules (the loop in :mod:`vmex.core.solver` classifies each step as
``STEP_OK``/``RESTART_JACOBIAN``/``RESTART_GROWTH`` and, on a restart,
restores the checkpoint, zeroes the velocity and rescales ``delt``):

- **bad Jacobian** (``irst = 2``): restore the checkpoint, zero the velocity,
  ``delt *= 0.90``; on the first bad Jacobian the axis guess is recomputed
  (``guess_axis``), and ``delt`` is reset at ``ijacob = 25, 50`` with a hard
  stop at 75 (``jac75_flag``).  VMEX then offers a bounded driver-level
  recovery (two attempts by default): restart the best finite checkpoint with
  zero velocity and half the preceding initial ``DELT`` (capped at 0.5).
  This is a continuation, not a fresh ``profil3d`` initialization: the
  first-pass ``LMOVE_AXIS`` transfer is disabled on the driver-level retry, so
  a still-large force cannot replace the checkpoint with a cold axis-derived
  state.
  The force equations and stopping tolerance do not change.  Set
  ``jacobian_retries=0`` (Python) or ``--jacobian-retries 0`` (CLI) for the
  exact VMEC2000 fatal-stop policy.  Free-boundary recovery rebuilds the
  axis-current filament and all resolution/geometry-dependent NESTOR
  structures before continuing;
- **residual blow-up** (``irst = 3``): if after more than 10 steps the
  residual exceeds :math:`10^4\times` the checkpoint value, restore and
  ``delt /= 1.03``.

Constraint strength (``tcon``)
------------------------------

The spectral-condensation constraint force of
:doc:`variational-problem` is scaled per surface by

.. math::

   \mathrm{tcon}(j) = \min\!\left(\left|\frac{a_{rd}}{a_{r,\mathrm{norm}}}\right|,
   \left|\frac{a_{zd}}{a_{z,\mathrm{norm}}}\right|\right)\cdot
   \mathrm{tcon}_0\text{-scaled}\cdot(32\,h_s)^2,
   \qquad \mathrm{tcon}(ns) = \tfrac{1}{2}\,\mathrm{tcon}(ns-1)

(``bcovar.f``). Implemented in :mod:`vmex.core.forces` (constraint force)
and :mod:`vmex.core.fields` (``tcon``). Preconditioner matrices, force
norms, and ``tcon`` are recomputed every ``ns4 = 25`` iterations and reused
in between — this cadence is parity-critical and is mirrored exactly.

Preconditioning
---------------

Two preconditioners make each step effective: the always-on 1D radial
tridiagonal preconditioner ported from ``precondn.f``/``scalfor.f``, and an
opt-in 2D block preconditioner (``precon2d.f`` analogue) that takes Newton
steps on stiff decks.

1D radial preconditioner (``precondn.f``, ``scalfor.f``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The 1D preconditioner approximates the diagonal (in ``(m,n)``) of the
linearized radial force operator: for each spectral column the R/Z force is
replaced by the solution of a radial tridiagonal system

.. math::

   \bigl[\,b_x(s),\; d_x(s),\; a_x(s)\,\bigr]\,X = F_{mn}(s), \qquad
   d_x(s) = -\bigl(a_{xd} + b_{xd}\,m^2 + c_x\,(n\,\mathrm{NFP})^2\bigr),

whose coefficients are flux-surface integrals over the half mesh
(``precondn.f``, :func:`~vmex.core.preconditioner.precondn`) of
:math:`p_\tau = -4\,r_{12}^2\,\mathrm{bsq}\,w/\sqrt{g}`-type quantities: the
poloidal-derivative couplings give :math:`a_x`, the radial-derivative
couplings :math:`b_x`, and
:math:`c_x = \langle \tfrac14 p_{\mathrm{factor}} (B^v)^2 \sqrt{g}\rangle`
the toroidal couplings, each with even-m and odd-m columns (the odd column
carries the internal :math:`\sqrt{s}` scalings). Assembly of the per-mode
system with the :math:`m^2` and :math:`(n\,\mathrm{NFP})^2` weights, the
``edge_pedestal = 0.05`` and ZC(0,0)(ns) ``fac = 0.25`` stabilizations of
``scalfor.f``, and the ``jmin`` axis-row rules is
:func:`~vmex.core.preconditioner.scalfor_matrices`; the application is
:func:`~vmex.core.preconditioner.scalfor`. The solve is a Thomas
algorithm vectorized over all spectral columns simultaneously, from the
shared SOLVAX linear-solver package. Production application uses ``solvax.tridiagonal_solve_checked``:
the unregularized Thomas pivots must pass VMEC2000's
``abs(pivot) > 1e-8*abs(diagonal)`` condition and a backward-residual check.
Rejected columns receive an identity preconditioner action and a typed
diagnostic instead of an amplified finite or NaN/Inf update. On the CPU the
iteration factors the systems once per preconditioner rebuild
(:func:`~vmex.core.preconditioner.scalfor_factor`) and runs both checks
there, the residual check against a unit right-hand side; each iteration
then applies the stored factors and the stored fallback columns. Other
platforms keep the checked solve every iteration. :math:`\lambda`
uses the diagonal ``faclam`` factors from
``lamcal.f90`` (:func:`~vmex.core.preconditioner.lamcal`):

.. math::

   \mathrm{faclam} \propto
   \frac{\sqrt{s}^{\,\min(m^2/16^2,\,8)}}
        {b_\lambda\,(n\,\mathrm{NFP})^2 \pm 2mn\,\mathrm{NFP}\,d_\lambda
         + c_\lambda\,m^2},

with :math:`b_\lambda = \langle g_{uu}/\sqrt{g}\rangle`,
:math:`c_\lambda = \langle g_{vv}/\sqrt{g}\rangle`,
:math:`d_\lambda = \langle g_{uv}/\sqrt{g}\rangle` (the :math:`\sqrt{s}`
damping only bites for :math:`m > 16`).

For :math:`m = 0`, :math:`n \ge 1` the diagonal is not the whole story.
:math:`\lambda` enters :math:`B^\theta` only through the half-mesh average
:math:`P\lambda = (\lambda_{j-1} + \lambda_j)/2`, so the exact block of the
energy Hessian is

.. math::

   M = P^{\mathsf T}\,\mathrm{diag}(A_h)\,P, \qquad
   A_h = (n\,\mathrm{NFP})^2 \langle g_{uu}/\sqrt{g}\rangle_h ,

a radial tridiagonal matrix with off-diagonals :math:`A/4` and diagonal
:math:`(A_\mathrm{in} + A_\mathrm{out})/4`. ``faclam`` keeps only its value
on smooth profiles, :math:`(A_\mathrm{in} + A_\mathrm{out})/2`. On the radial
checkerboard :math:`(-1)^j` the true eigenvalue is
:math:`A\cos^2(k\Delta s/2) = O(A/\mathrm{ns}^2)`, so that mode relaxes last and
shows up as surface-to-surface sign flips in :math:`\langle\mathbf J\cdot
\mathbf B\rangle`. VMEX solves the tridiagonal block instead
(:func:`~vmex.core.preconditioner.lamcal_m0_radial`), with
:math:`10^{-3}` of the diagonal added so the checkerboard step is at most
:math:`10^3` times the ``faclam`` step. The axis copy
:math:`\lambda_0 = \lambda_1` of ``totzsps`` adds :math:`A_{1/2}/4` to the
first row. It is opt-in (``lambda_m0_floor=1e-3`` in
:func:`~vmex.core.multigrid.solve_multigrid`, :func:`~vmex.core.solver.solve`
and ``prepare_runtime``), so the default keeps VMEC2000 iteration parity.
``tests/test_preconditioner.py`` checks that with a zero floor the
preconditioned force Jacobian on these columns is the identity to 1%, against
eigenvalues from 0.003 to 2 for the diagonal.

Measured iterations:

.. list-table::
   :header-rows: 1

   * - Deck
     - Iterations off / on
   * - ``LandremanPaul2021_QA_lowres``, ftol 1e-8, 1e-11, 1e-13
     - 1115 / 1017
   * - ``nfp3_QI_fixed_resolution_final``
     - 5636 / 5570
   * - ``nfp2_QA``, ``nfp2_QA_finite_beta``, ``li383_low_res``, ``nfp2_QA_highres``
     - equal (648, 757, 123, 1253 / 1254)
   * - ``nfp2_QA`` ladder 9, 17, 35; ``li383_low_res`` at ``ns`` = 99
     - equal (1513; 817)
   * - ``nfp4_QH_warm_start``
     - 450 / 454
   * - ``nfp4_QH_finite_beta``
     - 1785 / 1912
   * - ``cth_like_free_bdy``, ladder 7, 15 (free boundary)
     - 308 / 311

Use it for a fixed-boundary stellarator run to a very small ``ftol`` that shows
surface-to-surface sign flips of :math:`\langle\mathbf J\cdot\mathbf B\rangle`
or ``DMerc``: the checkerboard amplitude halves. It does not reduce the
iteration count in general (no 3-D deck gained more than 9%, one lost 7%), and
the floor does not change that: 0.1 to 0 on ``nfp4_QH_finite_beta`` gives 1813
to 1929 iterations. Switched on, it moves the trajectory, so the tests pinned
to VMEC2000 iterates after a fixed number of iterations, or to a converged
state to 5e-12, would fail. That is why it is not the default.

This term was introduced by VMEC++ (``lambda_precondition_checkerboard_terms``,
v0.9.0); VMEC2000 and PARVMEC use the diagonal only.

The matrices are refreshed on the ``ns4 = 25`` cadence above.

2D block preconditioner (``precon2d.f``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For stiff cases (high beta, high aspect ratio, high mode number) VMEC2000
optionally switches to its 2D preconditioner: a **Newton step** on the
``scalxc``-scaled spectral force :math:`F(\mathbf{x})`,

.. math::

   H\,\delta = -F(\mathbf{x}), \qquad
   H = \frac{\partial F}{\partial \mathbf{x}}
   \quad\text{(block-tridiagonal in radius)}.

The 1D radial and lambda preconditioners are linear with the ``ns4`` cache
frozen, so the same step solves :math:`J\delta = -g` for the 1D-preconditioned
force :math:`g`. VMEC2000 (``Sources/Hessian/precon2d.f``) assembles
:math:`H` from finite-difference jogs of every spectral column on every third
surface and factors it with BCYCLIC (Hirshman et al., J. Comput. Phys. 229,
6392, 2010). :func:`~vmex.core.preconditioner_2d.block_hessian_factors`
does the same with ``3 m`` exact ``jax.jvp`` probes (``m`` unknowns per
surface) and SOLVAX's block-Thomas factorization, with ``precon2d.f``'s
treatment of zero and lambda diagonals.
:func:`~vmex.core.preconditioner_2d.newton_direction` then runs GMRES on the
exact Jacobian-vector product with those factors as a right preconditioner;
each solve takes one to four iterations on the STELLOPT ``belt20`` and
``atf14_10X8`` decks, where unpreconditioned GMRES(40) stagnates. As in
``evolve.f``, the factors are computed once, at switch-on, and kept in the
loop carry. Activation mirrors the main ``evolve.f`` gates
(:class:`~vmex.core.preconditioner_2d.Prec2DConfig`): finest grid only,
``iter2 >= 10``, and ``fsqr + fsqz + fsql < prec2d_threshold``, latched like
``ictrl_prec2d`` until the next time-step restart, because the first Newton
step can raise the residual above the threshold; the wiring in
:mod:`vmex.core.solver` swaps the Newton direction for the 1D force
direction under a ``lax.cond``, leaving the default 1D-only path untouched.
The step holds the vacuum field fixed, so the 2D path is fixed-boundary only:
a free-boundary input warns and runs the 1D path.
It does **not** reproduce VMEC2000's distinct CG/GMRESR/TFQMR evolution
algorithms or its ``PRE_NITER`` budget mutation; see
:doc:`/reference/vmec2000-compatibility`.

On three stiff cases in ``benchmarks/preconditioner_2d_stiff_cases.json``
(VMEX 0.8.1) it took 5.4x, 10.9x and 7.7x fewer iterations than the 1D path
and reached the same ``wb`` to better than ``1e-5`` relative. That record
measures iterations, not wall time or memory, which is why the 2D path is
opt-in; the table is in :doc:`/reference/performance`.

The multigrid ladder
--------------------

``NS_ARRAY`` runs the solve as a ladder of radial resolutions: each stage
converges at its own ``ns`` with its own ``FTOL_ARRAY``/``NITER_ARRAY``
entry, and the converged coefficients seed the next finer grid through
VMEC2000's ``interp.f`` transfer.

A ladder is a convergence aid, not a requirement. A smooth optimized deck or
a hot restart can use one entry such as ``NS_ARRAY = 31`` and avoid the
coarse solves and their executable shapes. Keep a coarse-to-fine ladder for a
rough boundary, a poor axis guess, or a high-resolution cold start; VMEX also
prepends an emergency ``ns=3`` stage only when the first Jacobian is invalid
(below).

Stage transfer (``interp.f``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`vmex.core.multigrid.solve_multigrid` runs the ``NS_ARRAY``
ladder: each stage solves at its ``ns`` with its own
``FTOL_ARRAY``/``NITER_ARRAY`` entry, and the converged coefficients are
interpolated in :math:`\sqrt{s}`-internal form to the next finer grid
(``interp.f``): scale by ``scalxc``, extrapolate odd-m modes to the axis on
the scaled array, interpolate linearly in :math:`s`, unscale, and zero the
odd-m axis row (:func:`~vmex.core.multigrid.interpolate_coefficients` /
:func:`~vmex.core.multigrid.interpolate_state`). In equations, the staging
interpolates *scaled* coefficients between grids,

.. math::

   x_{\mathrm{scaled}} = x \cdot \mathrm{scalxc},

with odd-m extrapolation to the axis performed **before** interpolation;
after linear interpolation on a uniform radial grid, coefficients are
unscaled:

.. math::

   x_{\mathrm{new}} = \frac{x_{\mathrm{scaled,new}}}{\mathrm{scalxc}_{\mathrm{new}}}.

VMEX implements this exact pipeline so that stage-to-stage coefficient
transfer matches VMEC2000.

Each distinct stage structure compiles once; repeated
ladders with the same structures reuse those executables.
``--prefetch-compile`` controls whether upcoming stage executables are
compiled ahead of time or on first use (the CLI defaults to ahead of time; the
library functions default to the lower-memory on-demand path).

Carried module state
~~~~~~~~~~~~~~~~~~~~

The transfer includes VMEC2000's non-geometric module state.  In particular,
``initialize_radial.f`` resets ``fsq``, ``iter1``, ``iter2``, ``ijacob``,
and the time-step controller, but it does **not** reset
``fsqr/fsqz/fsql``.  VMEX therefore passes the previous stage's three
invariant residuals into the first force evaluation on the next grid.  This
matters in free boundary: ``residue.f90`` uses the retained
``fsqr + fsqz`` to decide whether the carried edge-force row belongs in the
first fine-grid norm.  Axis re-guess transfers and bounded JAC75 retries
retain the same residual state instead of silently becoming cold starts.

Free-boundary ladders
~~~~~~~~~~~~~~~~~~~~~

:func:`vmex.core.multigrid.solve_free_boundary_multigrid` implements
``runvmec.f``'s radial ladder.  Increasing grids interpolate ``xstore`` using
the same odd-m :math:`\sqrt{s}` scaling as fixed boundary; equal grids rerun
the current state and the ladder stops at the first decreasing entry.
``ivac``, adaptive ``nvacskip``, the exact ``rbsq`` edge product, and the
three invariant residual channels are carried.  Because the free-boundary
block is guarded by ``iter2 > 1``, a new stage uses that carried edge product
on iteration 1 and performs its first full update on iteration 2.  The
resolution-specific NESTOR basis, Green-function program, axis-current
filament program, cached potential matrix, and traced cadence loop are selected
or rebuilt for the new stage.  Vacuum activates only once across the ladder
(see :doc:`nestor-vacuum`).

If a first requested grid remains invalid after ``guess_axis``, the fixed- or
free-boundary driver retries the ladder once with an ``ns=3``, ``ftol=1e-4``
stage prepended.  The coarse equilibrium is then interpolated to the user's
first grid; free-boundary vacuum activation restarts cleanly.  This narrow
recovery follows the current VMEC++ driver; it fires only for
``bad_jacobian_flag`` and does not hide convergence, non-finite, or input
failures.  ``coarse_grid_retry=False`` disables it for strict failure studies.

Hot restart
~~~~~~~~~~~

The same interpolation seam provides hot restart
(:func:`vmex.core.solver.hot_restart_state`): a previous solution (e.g.
the previous point of a parameter scan) can seed the solve directly, at the
same or a different radial resolution, via ``solve(...,
initial_state=state)`` and ``solve_multigrid(..., initial_state=state)``;
``initial_state=`` seeds the first rung and skips none.
Restarting from a ``wout_*.nc`` file — including VMEC2000-written ones —
goes through :mod:`vmex.core.restart` (``restart_from`` / ``--restart`` /
the ``RESTART_WOUT`` deck key), which inverts the wout output maps back to
the internal spectral state, resamples radial/mode-table differences, and
drops every leading ``NS_ARRAY`` rung whose resolution the seed already
meets or exceeds. The recipe with measured iteration counts is
:doc:`/howto/restart-from-previous-run`.

Two execution lanes, one physics
--------------------------------

:mod:`vmex.core.solver` exposes the same jitted iteration through two
lanes (selected by ``vmex --mode cli|jit``): the default **CLI lane**, a
Python ``while`` loop around a jitted *N-iteration block* kernel with host
residual checks between blocks (exact-``ftol`` early exit, live
VMEC2000-format printing every ``NSTEP`` iterations, buffer donation, zero
autodiff bookkeeping), and the **JIT lane**, a single ``lax.while_loop``
over the same physics — fully traceable, the forward solver inside the
differentiable API. A regression test asserts per-block state agreement
between the lanes to machine precision. Which device (CPU or GPU) a lane
runs on is decided by the measured placement policy of
:mod:`vmex.core.device` — see :doc:`/howto/run-on-gpu` and
:doc:`architecture`.
