# Examples

`near_axis_initial_guess.py` uses the optional pyQSC or pyQIC VMEC writer and
a sign-aware lambda seed for a finite-radius VMEX solve. Its default is the
stellarator-symmetric first-order QA example; it does not constrain the
converged equilibrium to the near-axis expansion or differentiate the generator.

All runnable examples live under this single `examples/` tree. Running them needs Python 3.11 or newer (the optimization examples pass `callback=` to SciPy's `least_squares`, new in SciPy 1.16; `QA_optimization.py` and `pwO_optimization.py` call `vmex.optimize.scipy_least_squares`, which also passes it on SciPy 1.15); the package itself supports Python 3.10. The coil and
exterior-field examples need ESSOS 0.17 or newer: `pip install "vmex[coils]"`,
or `pip install "vmex[all]"` for everything the examples use.

`free_boundary_mgrid.py` and `free_boundary_beta_scan.py` also need
`data/mgrid_cth_like.nc`, a release asset rather than a tracked file; install it
once from the repository root with `python tools/fetch_assets.py --bundle reference-nc`.

With its default settings every script finishes in under five minutes on a
14-core laptop with a cold JAX cache, and prints progress the whole time
(optimizer monitors, solver iterations, and `progress=True` elapsed-time lines
around long compilations and solves). Where a longer run gives a better answer, the script keeps
that research budget as one commented set of constants next to the default.

- `machine_learning/` introduces design as a learning problem on six boundary
  coefficients of a vacuum QA seed (target: mean iota 0.45, aspect ratio 5);
  outputs go to `results/machine_learning/`.
  - `database_optimization.py` — sample a small equilibrium database, fit a
    quadratic surrogate with a held-out split, and verify its proposals with
    true solves.
  - `differentiable_optimization.py` — `jax.value_and_grad` through the
    equilibrium solve into L-BFGS-B, checked against finite differences. The
    compactness target degrades quasi-axisymmetry; the script reports it.
- Top-level scripts demonstrate common workflows (start with
  `fixed_boundary_run.py`):
  - `fixed_boundary_run.py` — read `&INDATA`, converge, write/plot the wout.
  - `plot_and_boozer.py` — every built-in `plot_wout` figure plus the Boozer
    transform (`run_booz_xform` + `plot_boozmn`) on one converged equilibrium.
  - `plot_optimized_families.py` — README composites for optimized QA/QH/QP
    outputs and the bundled NFP=1--4 QI inputs: four toroidal cuts, 3-D LCFS,
    and LCFS `|B|` in Boozer coordinates.
  - `profiles_power_and_spline.py` — the same equilibrium from power-series and
    cubic-spline pressure/iota profiles (they agree); `NCURR=0` vs `NCURR=1`.
  - `run_from_json.py` — read/convert structured JSON (`to_json` /
    `from_file`); the JSON and `&INDATA` forms describe one equilibrium.
  - `hot_restart_scan.py` — seed each scan point from the previous converged
    state; warm restarts converge in ~1 iteration and recompile nothing.
  - `finite_beta_scan.py` — ramp the pressure (hot-restarted) and read beta,
    the Shafranov shift (magnetic-axis motion), and Mercier `DMerc` stability.
  - `force_balance_polishing.py` — enable the optional, VMEC-safe polishing
    directive on the bundled shaped tokamak, inspect its independent
    certificate, and save/plot the WOUT before and after the correction.
  - `parallel_ensemble_scan.py` — solve an ensemble of independent equilibria
    concurrently on CPU (`vmex.parallel.solve_ensemble`); prints the measured
    strong-scaling curve and checks the results are bit-identical to serial.
  - `take_fixed_boundary_gradients.py` — exact fixed-boundary gradients of
    wout scalars (aspect, magnetic energy, ...) by implicit differentiation,
    checked against central finite differences; no step size to tune. The
    fixed-boundary companion to `take_free_boundary_gradients.py`.
  - `free_boundary_mgrid.py` — free-boundary equilibrium from coil currents and
    an mgrid vacuum field (NESTOR); the LCFS is solved for, not prescribed.
  - `free_boundary_beta_scan.py` — ramp the pressure of the free-boundary case
    (coil currents fixed); the LCFS is re-solved by NESTOR at each beta.
  - `free_boundary_essos_coils.py` — free-boundary beta scan directly from
    ESSOS coils (tabulated to a temporary mgrid); `PRES_SCALE` is calibrated per point so the
    *actual* wout `betatotal` hits 0/1/2/3 %.
  - `free_boundary_relax_constraint.py` — relax a free-boundary equilibrium in
    the ESSOS coils with the spectral constraint off; prints `|B|` against
    Biot-Savart before and after.
  - `free_boundary_position_control.py` — a DIII-D-like free-boundary tokamak
    with a mis-set vertical field, solved with and without
    `vj.PositionControl`: the uncontrolled axis drifts (and fails to converge
    for a field deficit) while the controlled one is held and reports the
    missing `B_Z`.
  - `free_boundary_tokamak_pf_response.py` — a shaped finite-beta tokamak held by
    eight circular ESSOS PF loops plus a toroidal field: implicit derivatives of volume, aspect
    and rotational transform with respect to a loop current, height and radius, checked against
    reconverged central differences.
  - `free_boundary_phiedge.py` — find the PHIEDGE whose free-boundary LCFS
    passes through a target outboard-midplane radius (`vj.solve_phiedge`), for
    comparing with codes pinned by an edge point instead of a flux.
  - `vmex_essos_workflow.py` — both Python seams in one round trip: a solved
    equilibrium becomes an `essos.fields.Vmec` (`vj.essos_vmec_field`) that
    ESSOS traces field lines through, and an ESSOS coil set becomes the
    external field of a free-boundary solve (`vj.MgridField.from_coils`).
    Runs against any released ESSOS; the seams are written up in
    `docs/howto/use-essos-fields-and-coils.md`.
  - `take_free_boundary_gradients.py` *(preview)* — compare the coupled
    NESTOR--VMEX adjoint with independent coil-field re-solves.
  - `vmex_get_B_gradB.py` queries the stable finite-beta interior API.
    `vmex_get_B_outside_plasma.py` *(preview)* adds coils, virtual casing, and
    named VMEX/ESSOS VJPs. Neither reads `VMEX_EXAMPLES_CI`: their cost is XLA
    compilation of the derivative graphs, which a coarser equilibrium does not
    shorten.
  - `vmex_fieldline_tracing_vacuum.py` and
    `vmex_fieldline_tracing_finite_beta.py` *(preview)* — compare VMEX,
    coil-only, and self-consistent exterior traces in 3-D and Poincare plots.
    Seeds form one line from the regularized magnetic axis through the
    selected exterior offset; VMEX uses toroidal angle while Cartesian traces use arclength and
    stop after leaving the LCFS neighborhood.
    The finite-beta coil fixture is reproduced by ESSOS
    `examples/coil_optimization/optimize_coils_finite_beta_vmex.py`.
  - `vmex_essos_tracing_to_wall.py` — guiding centres from a VMEX
    equilibrium through the LCFS to a wall 3 cm outside it, with
    `vj.essos_tracing_fields` (ESSOS coils, tabulated exterior field); the
    direct exterior field checks the table.
  - `vmex_mrx_comparison.py` — relax the 2.5 % beta QA equilibrium with
    [MRX](https://github.com/ToBlick/mrx) (install the source revision in
    `vmex_mrx_comparison.py`), which does not
    assume nested surfaces, and compare Poincare sections, iota, the toroidal
    current, and the pressure with VMEX at ns = 65. Without MRX it exits after
    printing the install command.
  - `vmex_fixed_free_boundary_comparison.py` *(preview)* — compare a parent
    free boundary with an `s=0.5` fixed-boundary solve and its exterior field.
- `optimization/`: compact QA/QH/QP/QI scripts using `(function, target,
  weight)` terms with SciPy least-squares, BFGS, or L-BFGS-B. The canonical
  `QA_optimization.py` keeps the explicit residual/Jacobian workflow. Its
  scalar companion forms the identical `0.5 * r.T @ r` objective before
  implicit differentiation, so L-BFGS-B needs one equilibrium adjoint per
  gradient rather than the complete residual Jacobian. The same comparison is
  available for all four symmetry objectives:

  | Family | Vacuum scalar example | Finite-beta scalar example |
  | --- | --- | --- |
  | QA | `QA_optimization_scalar.py` | `QA_optimization_finite_beta_scalar.py` |
  | QH | `QH_optimization_scalar.py` | `QH_optimization_finite_beta_scalar.py` |
  | QP | `QP_optimization_scalar.py` | `QP_optimization_finite_beta_scalar.py` |
  | QI | `QI_optimization_scalar.py` | `QI_optimization_finite_beta_scalar.py` |

  `QI_optimization.py` starts from the circular NFP 2 torus with a rotating ellipse and spends
  about 100 residual evaluations in four stages, so it runs longer than the five-minute budget
  above (15 to 30 min on a 36-core workstation, depending on its load); `VMEX_EXAMPLES_CI=1` runs one 5-evaluation stage.

  `pwO_optimization.py` shapes the existing NFP4 near-circular seed in modes
  1 and 2, with 15 iterations per stage. It combines a mapped-field proxy with
  aspect/iota constraints and screens proposals with NEO. Run
  `pwO_optimization_finite_beta.py` to optimize at 3% beta from the plain seed, or
  `single_stage_optimization_pwO.py` to optimize coils and boundary together;
  the latter reads the vacuum script's `input.` and `wout_` files.
  A lower proxy does not establish confinement; particle checks remain separate.
  See [the settings](../docs/reference/optimization.rst#low-transport-optimization).

  The finite-beta examples prescribe p(s) = PRES_SCALE (1 - s) and set beta
  through the toroidal flux: at zero net current beta depends on PRES_SCALE /
  PHIEDGE^2 alone, so `PHIEDGE = pi a^2 sqrt(mu0 PRES_SCALE / TARGET_BETA)` with
  `a = R0 / ASPECT_TARGET`, and one correction solve on the seed, scaled to the
  target aspect ratio, brings beta to within 0.05 % (relative) of the target.
  The beta and aspect-ratio targets then agree, which a pressure calibrated at
  the seed's own aspect ratio does not. They include radially weighted Mercier
  and resistive-interchange terms. `QA_optimization_finite_beta.py` is the least-squares counterpart
  (its `FAMILY` selects QA, QH or QP; QP is a symmetry demonstration that does not confine alphas):
  `USE_WELL` and `USE_MERCIER` switch a magnetic-well floor and Mercier and
  resistive-interchange hinges on the dimensionless PHIEDGE^2 DMerc and
  PHIEDGE^2 D_R, and `STABILITY_SCALE` brings the stability rows in after the
  quasisymmetric basin exists (from the first stage they overwhelm the
  quasisymmetry rows). Each of the eight scalar scripts is
  self-contained: the scalarized loss, the L-BFGS-B call and the monitor wiring
  are in the file beside its physical targets, resolution and save names, so a
  reader never has to open a second file to follow one run.
  The scalar lane trades objective progress per evaluation (measured: QA
  final QS 2.7x above least squares with 40 mode-2 iterations; QI on an equal seed, weights and solve count ends 0.7x the least-squares value) for a cheaper cold start and
  lower peak memory; `QA_optimization.py` remains the default.
  `QA_optimization.py`, `QH_optimization.py` and `QP_optimization.py` share one
  ladder (`MAX_MODES = [1, 2, 3]`) and one-sided `opt.Hinge` rows for the
  rotational-transform floor and, in QA and QH, the magnetic well, so a row
  costs nothing once its floor holds. The seed is the circular deck plus a
  rotating-ellipse amplitude. From amplitudes of about 0.5 to 1.4 times the
  default, and with an added m = 2 mode, QA ends at QS 5e-5 to 9e-5 with
  `epsilon_eff^(3/2)` below 3e-7, and QH (`NFP = 3`) at 5e-4 to 1.3e-3 with
  `epsilon_eff^(3/2)` below 2e-5. QP is limited by its shape limits (see the
  script docstring).
  `single_stage_optimization.py` *(preview)* is the simplest joint
  plasma-and-coil script and the one to copy for a new problem: every
  constraint is a quadratic penalty and the optimizer is one bounded L-BFGS-B
  solve. `single_stage_optimization_augmented_lagrangian.py` *(preview)* is the
  same problem with the three limits in a Powell-Hestenes-Rockafellar augmented
  Lagrangian, and `single_stage_optimization_least_squares.py` *(preview)*
  keeps the terms as a residual vector for a bounded Gauss-Newton (TRF) solve.
  All three vary a prescribed boundary and coil Fourier coefficients and none
  calls a free-boundary solve. Each is self-contained, so one file can be read
  and modified without opening another.
  `single_stage_optimization_QA_QH_QI.py` *(preview)* runs the full pipeline from a seed
  deck for the family set in `FAMILY`: a plasma-only mode ladder, a coil fit to the
  frozen boundary, then one joint solve in which the quasisymmetry (or constructed QI)
  residual is the objective and the transform floor, aspect limit, B.n/|B| and
  |B_coil|^2/|B|^2 limits sit in an augmented Lagrangian, so no weight is tuned per
  seed. It ends with a finer fixed-boundary solve and a cold free-boundary solve in
  the coil field, and reports every limit. It shares `vmex.core.single_stage`; set
  `STAGE_ONE_INPUT` to start from an `input.*_optimized` file instead.
  `QA_optimization_bootstrap.py` and `QH_optimization_bootstrap.py` also vary
  a stage-refined current spline against self-consistent Redl, DMerc, and DR
  targets. `QI_optimization_bootstrap.py` continues the vacuum design that `QI_optimization.py`
  writes up a beta ladder (1, 2 and 5 %): each stage recalibrates the pressure,
  re-solves the equilibrium and holds the vacuum design's aspect ratio, minimum
  iota and mirror ratio. Four options act independently: `BOOTSTRAP` (`"none"`,
  `"redl"`, or `"dkx"` for DKX's current in the last stages), `MAGNETIC_WELL_FLOOR`
  (a lower limit; `None` drops it), `MERCIER` and `GAMMA_C_STAGES`.
  `QI_optimization_finite_beta_scalar.py` has the well and Mercier options.
  `QA_optimization_low_bootstrap.py` keeps the QA current
  self-consistent and also drives the Redl `<j.B>` toward zero (a flag swaps in
  DKX's drift-kinetic `<j.B>` row). `optimize_bootstrap_current.py` targets only
  an iota floor, a small self-consistent bootstrap current and the aspect
  ratio, and reports, without targeting, the constructed-QI residual, the QA
  and QH ratios and Boozer `|B|` before and after, to ask whether a
  low-current optimum drifts toward QI; at its default budget it leaves
  quasisymmetry (QA and QH ratios up fivefold) without becoming QI.
  `QI_optimization_bootstrap_dkx.py` (`pip install "dkx>=2.12.0"`) is the QI
  bootstrap example with DKX's kinetic mismatch row in place of Redl's after a
  Redl Picard seed, and prints Redl and DKX `<j.B>` side by side.
  `QI_optimization_bootstrap_er.py` (`pip install "dkx>=2.12.0"`) evaluates the
  DKX row at each surface's ambipolar `E_r`, found inside the objective.
  `QI_optimization_electron_root.py` (needs NTX with `ntx.ambipolar`) asks for a
  positive ambipolar `E_r` (an electron root) at mid-radius in a hot-electron,
  cold-ion plasma. NTX convolves its monoenergetic `D11` tables, computed from
  the Boozer spectrum of each trial equilibrium, with Maxwellians; the
  objective is a hinge that is zero once a root above a target exists, and
  every root with its stability is reported and plotted before and after.
  `single_stage_optimization_finite_beta.py` *(preview)* adds virtual
  casing and coil derivatives. The free-boundary single-stage previews leave
  the LCFS implicit and vary only the coil shapes, through the coupled NESTOR
  adjoint. Each single-stage script runs in 2.1-4.6 min end to end on a laptop,
  with a cold JAX cache, and states its own measured time.
  `QA_optimization_DMerc_vacuum.py` screens a vacuum candidate with the
  frozen-geometry pressure proxies before re-solving at finite pressure, and
  `QA_optimization_global.py` explores basins with SciPy basin hopping before
  the exact least-squares finish.
  `QA_optimization_alpha_losses.py` (`pip install "vmex[coils]"`) adds fusion
  alphas: a QA least-squares stage, then a derivative-free (COBYQA) stage on
  the loss-time-weighted alpha loss traced by ESSOS in Boozer coordinates (the
  `vmex --trace` tracer). An independent 1000-alpha, 5 ms check on the laptop
  (about 3.5 min in total) reads 30.3 % lost for the rotating-ellipse seed and
  5.5 % after the QA stage; the alpha stage lowers its own 1 ms ensemble from
  2.5 % to 1.6 %, but on the independent check it reads 5.7 %, within the
  0.7 % noise of the QA stage.
  `QA_optimization_turbulence_linear.py`,
  `QA_optimization_turbulence_quasilinear.py` and
  `QA_optimization_turbulence_nonlinear.py` (`pip install "vmex[turbulence]"`)
  add one GKX gyrokinetic objective tuple to the QA list: the linear ITG growth
  rate, the mixing-length quasilinear heat flux, and the heat flux of a
  saturated nonlinear simulation over a differentiated post-saturation window.
  Each evaluates flux tubes chosen by physical radius `TUBE_S` (normalized
  toroidal flux, the same radius at every `ns`) and field-line label
  `TUBE_ALPHAS`, reduced by a mean or a softmax. The linear and quasilinear
  scripts use the least-squares Jacobian; the nonlinear one saturates each tube
  behind GKX's saturation gate once per stage and takes the scalar L-BFGS-B
  route. Each states its measured cost and result in its docstring.
  All read `VMEX_EXAMPLES_CI=1` for short CI smoke tests.
- `optimization/stellarator_asymmetry/`: the same four families with
  `lasym = True`, seeding `RBS(1,1)`/`ZBC(1,1)` so the optimizer starts off the
  stellarator-symmetric stationary subspace. Each has a finite-beta companion
  that adds Mercier and resistive-interchange rows on a radially graded weight.
  The asymmetric boundary doubles the decision variables, so a stage costs
  roughly twice its symmetric equivalent. The vacuum QI script closes with the
  NEO_JAX effective ripple of the seed and the optimized boundary, computed on
  the asymmetric Boozer spectrum.
- `drift_surfaces.py` integrates bounce-averaged drift surfaces of a QA equilibrium from its Boozer spectrum, prints `s_max` and the conservation of J, differentiates `s_max` with `jax.grad`, and plots the orbits over the J contours.
- `optimization/QA_maxJ_continuation.py` and `QI_maxJ_continuation.py` walk the
  constructed maximum-J target into the resolved certificate; the QA script
  states where maximum-J and quasisymmetry conflict near the axis.
- `optimization/omnigenity_epsilon_gammac_maxj.py` refines the finite-beta QA
  with one seed-normalized scalar objective — quasisymmetry ratio (effective
  ripple proxy), the differentiable `GammaC` proxy, and the
  outer-volume maximum-J residual — then reports `Gamma_c` and
  `epsilon_eff^(3/2)` before and after.
- `epsilon_effective.py` computes the effective ripple `epsilon_eff^(3/2)` (bounce
  integrals, differentiable) from a solved equilibrium without writing a
  `boozmn` file.
- `mirror/mirror_fixed_boundary_nonaxisymmetric.py` compares axisymmetric and
  rotating-ellipse fixed-boundary mirrors; `mirror/mirror_free_boundary_beta_scan.py`
  continues a solved ESSOS-coil free boundary through 80% central beta and
  compares its on-axis field with `sqrt(1-beta)`; `mirror/mirror_exterior_field.py`
  evaluates the plasma field outside a fixed-boundary mirror from its boundary
  and end-plane field (needs `virtual_casing_jax.mirror`) and traces field lines.
- `data/`: bundled input decks and small checked-in fixtures.
- `data/single_grid/`: fixed-boundary single-grid benchmark inputs and optional
  fetched reference assets.

Generated outputs should go to ignored `results/`, `outputs/`, or a user-chosen
directory.  Do not commit generated WOUT, mgrid, Boozer, PDF, or plot files
unless they are compact reviewed documentation artifacts.

Published-equilibrium comparisons and reproducibility studies belong in
`../benchmarks/`, not among the user-facing optimization examples.
