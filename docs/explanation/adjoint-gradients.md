# Adjoint gradients and SOLVAX

VMEX differentiates converged fixed-boundary equilibria by applying the
implicit function theorem at the converged fixed point, one linear solve per
scalar objective, O(1) memory in the iteration count, no unrolling, no
finite-difference step size. That linear algebra runs on
[SOLVAX](https://pypi.org/project/solvax/), a separate linear/adjoint solver
package; this page states the formulation and the solve classes as the code
uses them.

## The implicit function theorem on the fixed point

Write the equilibrium as $F(z, p) = 0$, where $z$ contains independent evolved
coordinates and the assembled spectral state $x(z,p)$ includes the prescribed
boundary and frozen components. The parameters $p$ are
({class}`~vmex.core.implicit.ImplicitParams`: boundary coefficients,
profiles, `phiedge`, `pres_scale`, `curtor`). If $\partial F/\partial z$ is
invertible at the root, the solution map $p \mapsto z^\star(p)$ is
differentiable with

$$
\frac{dz^\star}{dp}
= -\left(\frac{\partial F}{\partial z}\right)^{-1}
  \frac{\partial F}{\partial p},
$$

For the assembled scalar objective $J(z,p)=\mathcal{J}(x(z,p),p)$, the
reverse-mode (adjoint) form needs **one** linear solve regardless of the
number of parameters:

$$
\left(\frac{\partial F}{\partial z}\right)^{\!\top} \lambda
= \frac{\partial J}{\partial z},
\qquad
\frac{dJ}{dp}
= \frac{\partial J}{\partial p}
- \lambda^{\!\top}\,\frac{\partial F}{\partial p}.
$$

{func}`~vmex.core.implicit.solve_implicit` wraps this in `jax.custom_vjp`.
The forward pass runs the host solver through `jax.pure_callback`. The
backward pass first uses the raw-force block transpose and checks its linear
residual; a failed host-eager certificate falls back to preconditioned Krylov.
A failed staged scalar adjoint returns non-finite sensitivities. VJPs of
{func}`~vmex.core.implicit.residual_fn` and the state assembly supply the
implicit and direct parameter terms. The derivative describes the selected
root family, not the host iteration history.

The matrix-free lane uses the **self-consistently 1D-preconditioned force** `gc` of a
single fresh {func}`~vmex.core.solver.evaluate_forces` pass:
$F = M f$ on the evolved subspace, with $f$ the raw spectral force.
For nonsingular $M$, raw and preconditioned implicit derivatives agree at an
exact root: $dF=M\,df+(dM)f=M\,df$. At an approximate root the $(dM)f$ term
remains; its effect depends on the residual and conditioning, not on `ftol`
alone. Preconditioning can reduce Krylov work but does not guarantee a
near-identity operator or a fixed iteration count.

Implicit differentiation avoids storing the forward iteration history. Its
memory still depends on resolution, linearization, factors and Krylov workspace;
runtime includes root refinement and the measured linear-solve work. Host
multigrid and restart decisions are outside the AD tape. They can nevertheless
select different roots or frozen components, so their effect must be checked
by independent reconvergence rather than assumed absent.

## Where the derivative is taken

The theorem holds at a *root* of $F$. The host solver instead stops on native
normalized squared-force measures. These do not directly bound the residual
norm used by every derivative formulation, state error or observable error.
Near a root, state error depends on $(\partial F/\partial z)^{-1}F$; small
singular values can amplify an apparently small residual. For example, a
solve reported converged at `ftol = 1e-12` on the non-stellarator-symmetric
`basic_non_stellsym_simsopt` deck returned with a residual of 2.7e-07; where
$\partial F/\partial z$ carries a small singular value (the lasym $m = 1$
families: 1.5e-04) that residual is a 1.8e-03 displacement of the state, enough to move a solver-sensitive metric by more than the derivative being
measured.

VMEX therefore attempts Newton refinement inside the host callback before
derivative evaluation (`ImplicitConfig.refine_tol`, default
1e-10; `inf` disables it, and a refinement that fails to improve the residual
leaves the host state in place). When refinement succeeds, value, cotangent
and linearization use the refined root, as does a successfully reconverged
frozen-path finite-difference reference. Both have
to move together: on $d(\sum D_\mathrm{Merc})/d(\mathrm{RBS}(1,1))$ the
gradient agrees with that reference to rel 5.4e-07 when they do, against
4.2e-03 at the host stopping point and 5.7e-03 with the linearization alone
refined.

Nearby optimization trials start the Newton refinement from the previous
trial's displacement and continue it to the residual floor, so the anchored
state does not depend on which trial came before. If the refinement from that
guess does not reach `refine_tol`, VMEX discards it and replays the original
refinement.

A single refinement pass can stall above `refine_tol` when its first Newton
step is accurate but too long: the residual rises, and the pass keeps the best
iterate it saw. VMEX then restarts from that iterate, refactorizing there, for
at most two more passes and only while each pass still lowers the residual.
The restarted state is kept only when it reaches `refine_tol`; an uncertified
restart from a far line-search trial would otherwise become the next trial's
warm start and can stall an optimization. On
an exact integer-family deck (NS=65, TCON0=0) one pass stopped at 1.2e-07;
with the restart the same call reaches 6.2e-14. The returned state is never
worse than the host state. The measured case and its per-step trace are in the
[analytical benchmark](https://github.com/rogeriojorge/vmex-benchmark-analytical).

A fixed-boundary state whose anchor still ends above `refine_tol` has no
certified derivative: `solve_implicit` returns NaN for its reverse and forward
tangents, `solve_implicit_status` reports status 3, the optimizers treat the
trial as a failed one, and the anchor residual of the latest refinement is
`anchor_residual` in the solve statistics. The batched pullback
`implicit_state_pullback_multi_rhs` returns NaN in the same case. With
`refine_tol = numpy.inf` the refinement and this check are skipped. The free-boundary implicit lane has its own anchor and status and is
not gated by this check.

Public optimization factories expose the same `refine_tol`. Its default is
a refinement target, not a universal observable-accuracy certificate. Qualify
any change against nonlinear residuals and independently reconverged observable
derivatives; `numpy.inf` is for comparisons against the unrefined root.

## The solve classes

Every linear solve in the fixed-boundary gradient stack goes through SOLVAX;
the free-boundary Schur transpose adds LAPACK and SciPy. The inventory, with
the call site each class serves:

1. `solvax.gmres` / `solvax.gcrot` provide tangent solves, response corrections
   and the host-eager scalar-adjoint fallback in `vmex/core/implicit.py`.
   Tangents solve $(dF/dz)\, dz = -(dF/dp)\, t$ via the multi-RHS drivers
   {func}`~vmex.core.implicit.implicit_state_tangent_multi_rhs` /
   {func}`~vmex.core.implicit.implicit_state_pullback_multi_rhs`;
   every solve returns a {class}`~vmex.core.implicit.LinearResponseReport`
   (residual_norm, tolerance, iterations, converged).
2. `solvax.block_thomas_factor/solve` provide the default scalar reverse
   response and the amortized optimizer Jacobian. The raw-force radial blocks
   are assembled with 3-colored JVP probes and factored once. Transpose or
   per-parameter solves use these factors, with refinement/correction and
   certificates against the exact operator.
3. `solvax.tridiagonal_solve(_checked)` performs the per-mode radial 1D
   preconditioner solves (`vmex/core/preconditioner.py`; the `precondn.f` /
   `scalfor.f` analogue, see {doc}`iteration`).
4. `solvax.gmres`, preconditioned by `solvax.block_thomas_factor` /
   `block_thomas_solve` on the assembled radial Hessian, solves the 2D
   block-preconditioner Newton direction (`vmex/core/preconditioner_2d.py`;
   the `precon2d.f` analogue).
5. `solvax.chunk_map` / `auto_chunk_size` bound memory for Jacobian columns
   and multi-RHS batches (`vmex/core/optimize.py`).
6. The free-boundary Schur transpose (`vmex/core/freeboundary_implicit.py`)
   eliminates the radial bulk with LAPACK's banded LU (`gbtrf`, row partial
   pivoting) in O(ns b^2) memory for blocks of size b. VMEX supplies the
   physics-specific radial blocks and NESTOR edge response.

The mirror lane keeps its own adjoint solver (`vmex/mirror/implicit.py`).

## Certificates

Each tangent or adjoint solve reports its residual norm, tolerance, iteration
count, and convergence. VMEX then checks every block-response column against
the exact linearized operator.

- ``auto`` retries a failed block response with the reverse adjoint.
- An explicitly selected host solver raises
  {class}`~vmex.core.errors.AdjointSolveError` when the check fails.
- The JAX API selects the reverse branch inside the compiled graph, where a
  Python exception is unavailable.

## Validating the gradients

The implicit derivative describes the root of the selected discrete residual
$F$. Its evolved-dof projector and converged m=1 force branch are fixed;
non-evolved state components remain at their anchor values. The residual's
preconditioner is evaluated from the current state and parameters. A small
linear-response defect certifies that linear equation, not the accuracy of
the nonlinear root or the observable.

Use two complementary checks:

- {func}`~vmex.core.implicit.frozen_path_directional_fd` Newton-solves the
  same frozen residual at perturbed parameters. Agreement checks the implicit
  linearization; `tests/test_implicit_grad.py` exercises this contract.
- Independently reconverge perturbed equilibria over several step sizes and
  measure the same observable. Require admitted roots, consistent physical
  constraints and reference data, and a finite-difference agreement window.
  Also check repeated parameters after unrelated trials and in a new problem
  instance. This tests the parameter dependence used by an optimizer.

VMEC releases the m=1 constrained `Z_sin` pair combination (`Z_cos` on lasym)
while `fsqz >= 1e-6`, so the root has no equation for it and a solve lands
where its own path did, yet it moves the surfaces. Implicit solves never
release it: it stays on the input's `profil3d.f` guess, which the derivative
follows, so a cold re-solve is the differentiated map. On `li383_low_res`,
1 % from the first solve, they agree to 3e-6 on mean iota and 1e-4 on an
interior `Z_sin` objective, where the released family left 1-3 % and 140x
(`tests/test_implicit_grad_fd.py::test_li383_resolve_fd_matches_the_implicit_derivative`).
A plain `vmex` run still releases it, as VMEC2000 does; `solve(..., hold_m1=True)`
(also `solve_multigrid` and `solve_equilibrium`) holds it as the implicit solves do.
`ftol` does not count the force on this combination, which is zeroed before `fsqz`
is computed: released, once the previous `fsqz` is below 1e-6; held, always. On
`LandremanPaul2021_QA_lowres` (`mpol = ntor = 8`, `ns = 50`, `ftol = 1e-14`),
`fsqz` with it included is 1.5e-11 when released and 2.1e-12 when held, and
`R_cos` of a one-stage and a two-stage solve differ by 2.4e-4 when released and
2.2e-6 when held.

For quantities that depend on the magnetic shear (turbulence, ballooning), use
`ftol = 1e-14` with `hold_m1=True` (a Python keyword; the `vmex` command has
`--ftol` but no such option). Held, the shear of the two solves differed by up to 2.2 % at
`ftol = 1e-12`, 0.45 % at `1e-13` and 0.17 % at `1e-14` (this input and one
optimized from it, at `s` = 0.3, 0.5 and 0.7). Released, it was 2.3 % at `1e-12`
and 0.48 % at `1e-14`, so the tighter `ftol` brings most of the gain. This is
repeatability between two routes to one input, not accuracy or agreement with
VMEC2000, which releases; check `ns` and `mpol` as well.

A plain solve can depend on its starting state: on `li383_low_res` with 51
surfaces, two converged solves differ by 13 % in DMerc. `hold_m1=True` reduces
this to 0.7 % there; on other decks it may not help. The result then depends on
the first guess made from the input. Check DMerc at a second resolution before
using it.
The lasym `n = 0` entry is held too: at finite `mpol` it moves the surfaces (by
1e-3 m on `up_down_asymmetric_tokamak` at every `ns` from 9 to 65), and holding it
makes the 2-D asymmetric gradient equal re-solved differences to 1e-10
(`tests/test_implicit_grad.py::test_lasym_2d_gradient_matches_resolved_central_differences`).

For free-boundary solves, VMEC's `ftol` test does not put the state on the
root of the projected coupled residual, so differences of warm-started
re-solves do not measure the adjoint. The implicit free-boundary solve
Newton-anchors every certifiable state on that root (its own `refine_tol`,
default 1e-10) and returns the value and the derivative there; compare against
re-solves anchored the same way.

Mirror ratio, iota and Boozer/QI diagnostics can amplify root, sampling or
branch-selection differences. On `li383_low_res`,
$d(\iota_{\mathrm{edge}})/d(\mathrm{RBC}(-1,1))$ is $-0.773$ from the adjoint
but $+0.045$ from a naive central difference through the full host solver. If independent differences disagree or change
sign, inspect those causes rather than dismissing the check or assuming the
adjoint is wrong. Compare raw/projected residuals, frozen state components and
independently refined diagnostics. If no agreement window is resolved, report
that observable's derivative as unqualified; frozen-path agreement alone does
not close the gap. See the [validation record](validation.md) for the
measured scope.

## Measured accuracy

Measured in float64 on the host cores and one A100 of an HPC node, on a
shaped tokamak, a quasi-axisymmetric finite-beta stellarator, a W7-X-like
stellarator and a non-stellarator-symmetric 3-D equilibrium (ns 11 to 13), a
free-boundary equilibrium in a coil field, and the mirror spline lane:

- Gradients are derivatives of the discrete equilibrium equations at the
  Newton-refined root (`refine_tol = 1e-10`). Reverse mode (`jax.grad`) and
  forward mode (`implicit_state_tangent_multi_rhs`) agree with each other to
  1e-9 or better and satisfy the adjoint identity
  $\langle J v, w\rangle = \langle v, J^{\top} w\rangle$ to 1e-8 or better.
- Against Richardson-extrapolated central differences of re-solved
  equilibria they agree within the finite-difference uncertainty (1e-13 to
  1e-6 relative) for geometric, energy, iota, well, mirror-ratio,
  quasisymmetry, Mercier, Glasser, ballooning, Boozer, bootstrap and
  gyrokinetic-growth objectives, and for free-boundary equilibria with
  respect to coil shapes, coil currents, pressure and flux.
- Without the Newton anchor the error grows in proportion to the force
  residual (Christianson 1994; Griewank and Walther 2008, ch. 15): at
  $|F| = 3\times 10^{-7}$ it reaches 5e-3 on the quasisymmetry ratio, so
  `refine_tol = numpy.inf` is for comparison only.
- With the anchor the gradient does not depend on `ftol`: gradients at
  `ftol` 1e-9 and 1e-12 agree to 1e-11.
- Least-squares Jacobian columns are back-solved through one block
  factorization; they equal the tightly certified tangents to round-off in
  every case measured, although their certificate tolerance
  (`jacobian_adjoint_tol`) is 1e-4.
- CPU and GPU gradients agree to 1e-10 relative to the gradient norm, except
  for objectives whose value already differs between devices (the fast-ion
  $\Gamma_c$, 4e-9). Hard maxima and minima (elongation, curvature radius,
  iota extrema, edge Jacobian ratio, mirror ratio, $L_{\nabla B}$) are
  differentiated at the element they select; at an exact tie, for instance
  between mirror points of a stellarator-symmetric boundary, the derivative is
  one valid subgradient and differs from central differences along
  symmetry-breaking directions.
- Quasi-isodynamic, fast-ion and effective-ripple objectives are rough on the
  scale of a 1e-5 relative boundary change: their derivatives are exact for
  the discretized objective, but central differences of re-solved equilibria
  do not verify them. The `Gamma_c` derivative also holds the points where
  wells are cut fixed, which changes it by up to 3 % where it was checked.
- Second derivatives are not available: the forward solve is a host callback,
  and forward-over-reverse differentiation raises.

## Forward mode for least-squares Jacobians

The adjoint is the right tool for one scalar objective and many parameters.
Vector residuals need the full Jacobian over all boundary dofs, which
`jac_solver="auto"` computes in **forward** mode: per dof tangent $t_j$, the
state response is

$$
dz_j = -\left(\frac{\partial F}{\partial z}\right)^{-1}
       \frac{\partial F}{\partial p}\, t_j,
$$

one linear solve per dof. Rather than an independent GMRES per column, the
vector-residual path (`jac_solver="block"`, SOLVAX class 2 above) exploits a
structural fact: in the **raw** force formulation the radial coupling of
$\partial F/\partial z$ is exactly nearest-neighbor, so the operator is
*exactly* block-tridiagonal, `ns` dense $(3\,mn \times 3\,mn)$ blocks.
(The preconditioned scalar fallback is dense in radius,
because the 1D preconditioner's inverse is.) The block path factors those
blocks once, back-solves every dof right-hand side, and checks each column
against the exact raw operator, applying correction when necessary.
No committed record measures its cost against
the per-column GMRES fallback (`jac_solver="gmres"`), so this page quotes no
speedup. The same per-dof responses $dz_j$ double as a first-order
perturbation warm start for the optimizer's next trial solves, the
DESC-style `eq.perturb` pattern, and the default
`warm_start="perturbation"`. This supplies an initial guess; verify that
restarts preserve the selected root family and final observables. Its saving
has no committed record either. How these
plug into an optimization campaign is {doc}`/howto/optimize-a-boundary`.

## Free-boundary root

The free-boundary path differentiates the converged coupled VMEX--NESTOR root,
including direct coil-shape/current parameters, while keeping host iterations
off the AD tape. The default boundary-Schur transpose, its full-residual
certificate, and its current performance limits are documented in
{doc}`nestor-vacuum`. The supported scope of every AD path is one row of
{doc}`/reference/capabilities`.
