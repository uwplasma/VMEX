# What is validated, and against what

This page is the map of VMEX's evidence. For every class of claim the code
makes, it names the gate that enforces it, the tolerance in that gate, and
the artifact behind the number. It also names what is *not* validated, which
is the part a reader checking a solver actually needs.

Two rules run through the whole page. Where a number appears here it is a
tolerance some test asserts or a value some committed artifact records, not
a remembered result. And where the honest answer is "this is a record, not a
gate", the page says so instead of implying coverage.

## The evidence hierarchy

VMEX uses five complementary types of evidence. Each addresses a different
question; none alone establishes accuracy for every supported model.

1. **Analytic limits.** The answer is known in closed form, so agreement is
   evidence about the implementation within that analytic model. The true
   Solov'ev projection and mirror paraxial/vacuum identities are here.
2. **An independent oracle.** A second implementation of the physics, written
   against a different discretization, scores the same equilibrium. VMEX's
   continuum force-balance oracle is here. Independence must be checked for
   the specific derivative, representation and normalization under test;
   analytic and native cross-code tests provide complementary checks.
3. **Reference-code parity.** VMEC2000 is the reference implementation; VMEX
   reproduces its trajectory and its output file. This is the largest tier by
   test count, and its weakness is structural. It can only show that VMEX
   agrees with VMEC2000, never that either is right.
4. **Internal consistency.** Adjoint against finite difference, forward
   against transpose, CPU against accelerator, one lane against another.
   These catch implementation error, not modelling error.
5. **Committed records without a gate.** Measurements that are stored and
   hashed but that no test asserts on. They are provenance, not validation,
   and this page marks them as such.

`tests/manifest.json` classifies every test by the oracle it checks against,
so the balance of tiers is countable rather than asserted:

```bash
python -c "import json,collections; print(collections.Counter(
    r[6] for r in json.load(open('tests/manifest.json'))['records']))"
```

## VMEC2000 parity, tier by tier

Parity is checked at four different resolutions of detail. Each tier is a
separate suite with its own gate.

### Agreement across solver iterations

`tests/test_parity_breadth.py` runs six decks, `DSHAPE`,
`circular_tokamak`, `li383_low_res`, `LandremanPaul2021_QA_lowres`,
`nfp4_QH_warm_start`, `up_down_asymmetric_tokamak`, against stored VMEC2000
goldens and asserts:

| quantity | gate |
|---|---|
| convergence | `fsqr`, `fsqz`, `fsql` all at or below the deck `ftol` |
| iteration count | within `[0.75 g, ceil(1.25 g)]` of the golden `g` |
| `wb` | relative difference below `1e-7` |
| mode tables `xm`, `xn` | bit-exact |
| `iotaf` | `rtol=1e-5` |
| `rmnc`, `zmns` (and the LASYM partners) | `rtol=1e-5` on three surfaces: axis-adjacent, mid, edge |

The iteration window is the one to read carefully. Iteration counts are the
parity quantity that legitimately moves with the floating-point path, so the
enforced gate is `+-25%`, not equality, even though the counts observed on
the recorded runs match exactly on most decks. Anywhere this documentation
prints an iteration table, it is reporting what a run did, not what CI
requires.

Two decks carry a looser harmonic `atol` because their goldens are
NITER-capped rather than converged: `5e-6` for `LandremanPaul2021_QA_lowres`
and `2e-5` for `up_down_asymmetric_tokamak`. For the latter, a fully
converged VMEC2000 rerun agrees with VMEX's converged core to `7.3e-7` on
every checked harmonic. Two decks are deliberately absent:
`NuhrenbergZille_1988_QHS` (over the 120 s budget, no golden in the bundle)
and `cth_like_free_bdy_lasym_small` (free boundary).

These tests need no VMEC2000 binary, they read a stored, sha256-verified
golden bundle, resolved from `VMEX_GOLDEN_DIR`, then `~/vmex_notes/golden`,
then a verified download. Tests that do need a live binary are marked
`vmec2000_live` and run only under `--run-vmec2000`.

```{figure} /_static/figures/readme_convergence.webp
:alt: force-residual traces for VMEX, VMEC2000 and VMEC++ on the NFP=4 QH case
:align: center
:width: 90%

Parity along the whole trajectory, not only at the endpoint: total force
residual per iteration for the bundled NFP=4 QH case at `ns=51` through all
three codes. Regenerate with
`python docs/_static/figures/sources/make_readme_figures.py --only convergence`.
```

### Scalars: a cheap gate that needs no golden bundle

`tests/golden_digests.json` stores ten scalars per case (`wb`, `wp`,
`aspect`, `volume_p`, `betatotal`, `b0`, `betapol`, `betator`, `rmax_surf`,
`rmin_surf`), the `iotaf` and `presf` endpoints, and two boundary geometry
checksums. `tests/test_golden_digests.py` compares them at `rtol` `2e-4` for
`wb` and `aspect`, `5e-4` for the volume, field, extent and geometry
checksums, `3e-3` for the `iotaf` endpoints, and `3e-3` by default, all with
`atol=1e-8` so quantities passing through zero do not produce false
failures. All seven cases run on every pull request, and a case also fails
when it needs more than 30 % more iterations than pinned. Regenerate with
`python tools/make_golden_digests.py`.

### The output file: every variable, by class

`tests/test_wout_golden.py` compares a written `wout` against the golden
one variable at a time on `solovev`, `cth_like_fixed_bdy`, `li383_low_res`
and `up_down_asymmetric_tokamak`. It asserts structure first (same
variables, dimensions and dtypes, no unexpected additions) and then values
under a per-variable policy rather than one global tolerance:

- geometry, pressure, flux and axis arrays: `rtol=1e-6`, `atol=1e-7`;
- Jacobian, field and contravariant families: `rtol=5e-5`;
- `iotaf`/`iotas`: `rtol=1e-5`; scalars: `rtol=1e-6`;
- near-zero covariant channels and near-axis rows get their own atol and skip
  the first two surfaces, because a relative tolerance is meaningless there;
- the Mercier family gets `rtol=5e-2` with a scale-relative atol.

The loose Mercier tier is not a claim that Mercier terms agree to 5%; it is a
bound chosen to catch normalization regressions in quantities built from
nested radial derivatives. A separate drift tier applies to decks whose
`ftol` is above `1e-9`, where the two trajectories are not comparable
coefficient by coefficient.

### Fresh decks, never benchmarked before

A 2026-09-02 run (VMEX commit `8ef81c44`) recorded six decks that
had never been run on VMEX, solved against a locally built `xvmec2000`
(sha256 prefix `f7e9034f7d9d7ae5`): `ITERModel`, `estell_24_scaled`,
`n3are_R7.75B5.7`, `HSX_QHS_vacuum_ns201`, `W7-X_standard_configuration`
and `NuhrenbergZille_1988_QHS`, spanning tokamak, vacuum, finite beta and
net-current cases.

Quote it by its measured maxima, never as "machine precision":

- worst relative difference over all decks and all compared fields:
  **`2.5e-10`**, on `iotaf` for `HSX_QHS_vacuum_ns201`;
- worst `betatotal` difference `2.2e-13`; worst `volume_p` difference
  `1.2e-16`;
- worst boundary coefficient difference `2.8e-17` absolute (W7-X) where it
  was measured;
- iteration counts identical on five of six decks, and different by exactly
  one on `ITERModel` (1469 against 1470); Jacobian resets identical wherever
  recorded.

The record, with deck and reference-binary hashes, is in git history at
commit `c2ea63e2` (`fresh_decks_vs_vmec2000_2026-09-02.json`);
{doc}`/reference/performance` quotes its table.

## Continuous force, native states and WOUT reconstruction

`vmex.core.strong_force` evaluates Cartesian `J × B − ∇p` independently of
VMEC's discrete force residual. Its current/field tests include analytic
fields and a native DESC reference. The closed-form finite-pressure Solov'ev
state in `tests/test_strong_force_solovev.py` verifies radial
and Fourier convergence: this tests representation and differentiation of a
known equilibrium, not convergence of a VMEX solve to that equilibrium.

### Cross-code reconstruction record

[`benchmarks/strong_force_comparison_m4.json`](../../benchmarks/strong_force_comparison_m4.json)
records the pointwise-normalized force L2
after each output has been sampled to WOUT and reconstructed by VMEX:

| WOUT source | shaped tokamak | NFP=2 QA |
|---|---|---|
| VMEX | 0.00179 | 0.52590 |
| VMEC2000 | 0.01711 | 0.52518 |
| VMEC++ | 0.01711 | 0.52518 |
| DESC | 0.02962 | 0.87926 |

These are **reconstruction measurements, not a ranking of native solvers**.
The VMEX tokamak output includes polishing and a denser export mesh; the QA
row does not demonstrate certified 3-D polishing. The original cases were
selected for successful tokamak polishing, so they do not establish how often
it helps on other configurations.

![WOUT reconstruction measurements](../_static/figures/readme_strong_force_comparison.webp)

A separate native DESC measurement (2026-09-03)
reports `<|F|>/<|grad p|> = 4.01e-6` on DESC's own shaped-tokamak equilibrium.
Exporting that state to 129 surfaces and fitting VMEX splines gives pointwise
normalized L2 `7.13e-2`. Those two norms are different; their quotient is not
an error amplification factor. So the table above cannot be
used to claim VMEX is more accurate than DESC. A solver comparison must
independently refine each native representation and use the same physical
norm, region, boundary, profiles and flux conventions.

Figure/source hashes remain checked in
`tests/test_repo_consistency.py::test_strong_force_figure_matches_its_sources`.
The checks pin this record; they do not rerun the solvers or
certify a native accuracy ordering.

### Force-balance polish

`examples/force_balance_polishing.py` polishes `input.shaped_tokamak_pressure`
and reads both WOUT files back on the polished spline basis: the RMS force
falls from 2.0e5 to 42 N m<sup>-3</sup> over the volume, 9.8e5 to 190 near the
axis and 3.2e3 to 23 at the edge, with projected stationarity 1.3e-10; the
written file reproduces the native certificate. The pointwise
`eps_F = 2|F|/(|J×B|+|grad p|+floor)` is bounded above by 2 by construction
and cannot rank near-vacuum states, so read the dimensional force with it.
The certified polish covers fixed-boundary axisymmetric decks with prescribed pressure
and iota. The experimental 3-D prescribed-current polish lowers held-out force,
but has no stationarity certificate or qualified WOUT export. See the
[method reference](high-order-force-balance.rst).

## Application record: finite-beta QI diagnostics

The bundled `input.nfp4_QI_finite_beta` run reached **2.53% beta** at
`ns=51` in 2,599 iterations. This is an equilibrium/diagnostic example, not
an optimization result or a continuous-force certificate. The README's QA
panel, from the bundled `input.nfp2_QA_finite_beta`, reached **2.70% beta** at
`ns=45` in 757 iterations and is the same kind of example. Their inputs,
figures and solve provenance are recorded in
[readme_diagnostics.json](../_static/figures/readme_diagnostics.json).

![Finite-beta QI equilibrium diagnostics](../_static/figures/readme_diagnostics_summary.webp)

## Cross-check with MRX

`examples/vmex_mrx_comparison.py` relaxes the VMEX ns = 65 field of the 2.5 % beta QA deck with
[MRX](https://github.com/ToBlick/mrx), a finite-element code that does not assume nested surfaces.
After 10 Newton steps the MRX force residual is 1.4e-8, its Poincare sections follow the VMEX
surfaces, and its iota, enclosed current and pressure match the VMEX profiles; `|B|` agrees to
2e-3 rms for ρ ≥ 0.3. MRX starts from the VMEX field, so this checks consistency, not near-axis
convergence: on this deck VMEX iota at ρ = 0.1 is 0.188, 0.176 and 0.166 for ns = 65, 129 and 257.
These values do not establish the continuum limit, and a matched, independently converged DESC
reference has not been established. MRX reconstructs pressure from its relaxed field rather than
imposing VMEX's profile, so this is not a matched-profile equilibrium benchmark.

![VMEX and MRX on the 2.5% beta QA deck](../_static/figures/readme_vmex_mrx_comparison.webp)

## Exact equilibria

[vmex-benchmark-analytical](https://github.com/rogeriojorge/vmex-benchmark-analytical) compares VMEX, VMEC2000 and DESC with closed-form
equilibria: Landreman's integer-transform and sheared families (arXiv:2609.26742), two Solov'ev
tokamaks, and the non-stellarator-symmetric extensions of Issan et al. (arXiv:2610.07304). Every
exact case passes force balance and divergence to round-off; the Issan closed forms reproduce the
paper's volume, beta and transform. Each WOUT is scored by one script for every producer.

The exact nonsymmetric vacuum fields of Sengupta et al. (arXiv:2610.28466) are tested in
`tests/test_exact_vacuum.py`. Given only the exact boundary and flux at aspect ratio 5.7 (paraboloidal) and 9.5 (ellipsoidal), with
`ns = 65`, `mpol = 7`, the transform error for `0.2 < s < 0.9` is:

| Member | `ntor = 7` | `ntor = 14` | `ntor = 20` |
|---|---|---|---|
| Paraboloidal, `iota = 1/sqrt(5)` | 2.9e-3 | 5.8e-5 | 4.1e-5 |
| Ellipsoidal, no stellarator symmetry, `iota0 = sqrt(2)/7` | 2.3e-4 | 5.4e-05 | 5.4e-5 |

Next to the axis the error is 3e-4 to 1e-3 and does not fall with `ns`, the usual near-axis limit of
this discretization.

| Family A (`iota = 2`), VMEX from the exact geometry | ns 65 | ns 129 |
|---|---|---|
| flux-label error, `tau0 = 0` | 2.8e-5 | 5.5e-6 |
| flux-label error, `tau0 = 0.5` | 8.4e-4 | 8.3e-4 |
| J error at `s = 0.5`, native field / WOUT, `tau0 = 0` | 3.2e-5 / 6.8e-3 | 7.8e-6 / 3.5e-3 |
| J error at `s = 0.5`, native field / WOUT, `tau0 = 0.5` | 1.9e-4 / 5.9e-3 | 1.3e-4 / 3.0e-3 |

At mid-radius the native field gives J 23-450 times more accurately than the WOUT file. The record
behind these numbers and the README figure is `benchmarks/exact_equilibria.json`.

- **Full basis.** The `tau0 = 0` deck solved with `LASYM = T` reproduces the symmetric solve to every
  printed digit; `tau0 = 0.5` and `-0.5` agree to 1e-9.
- **Resonant offset.** At `tau0 != 0` the miss is independent of ns and of the poloidal resolution,
  has zero mean, and lives in the `(m, n) = (1, 1), (2, 2), (3, 3)` harmonics: resonant with
  `iota = 2` at two field periods, where a deformation costs no force. Stellarator symmetry forbids
  it at `tau0 = 0`. Both states are converged equilibria with the prescribed boundary, pressure and
  transform.
- **Downstream tools.** On the asymmetric Solov'ev equilibrium, points mapped through
  booz_xform_jax land on the exact surfaces and reproduce |B| to 1e-7. The effective ripple of the
  exact sheared family is the same for `tau1 = +-0.4` to 1e-4 (real-space reference); NEO_JAX
  reproduces the mirror identity to its line-length error (3e-3). virtual_casing_jax converges to the
  Biot-Savart field of the exact current at the symmetric rate.
- **Not validated.** The sheared families (symmetric or not) do not converge in VMEX or VMEC2000,
  from a cold start or from the exact geometry (VMEX stalls at 1e-7); DESC solves them.

### Choosing the modes and the radial mesh

The boundary of `input.nfp4_QH_finite_beta`, solved with zero pressure and current, is compared with a
vacuum field that uses no equilibrium solver: point sources outside the boundary, fitted to zero
normal field on it (2e-5 of `|B|` on average). Field lines give its surfaces and iota. Two source
layouts agree to 5e-5 minor radii in the surfaces at the fluxes below. The table gives the rms normal
distance of the VMEX surfaces from it, in units of 1e-3 minor radii, at two toroidal angles, for a uniform
mesh and for `APHI = 0.5, 0.5`:

| `MPOL = NTOR`, `ns` | `s = 0.2`, uniform | `s = 0.2`, `APHI` | `s = 0.5`, uniform | `s = 0.5`, `APHI` |
|---|---|---|---|---|
| 5, 61 | 5.5 | 5.7 | 9.7 | 9.8 |
| 8, 61 | 1.2 | 4.1 | 1.1 | 3.3 |
| 8, 121 | 1.3 | 3.0 | 1.1 | 2.4 |

In this case 5 modes leave the surfaces 0.5 to 1 % of the minor radius off, and 8 about 0.1 % on the
uniform mesh; 6 and 7 were not run. With 8 modes the nonuniform mesh is about 3 times as far off at
`ns = 61` and 2.2 to 2.3 times at `ns = 121`. With its pressure and current the same boundary still
changes at 8 modes between 61 and 121 surfaces, by up to 0.3 % of the minor radius, and there is no such
reference, so these numbers do not carry over. Compare the quantity you need at two mode counts and
two values of `ns`: a large change rules the result out, a small one is no proof.

VMEX reads and solves decks with a nonuniform `APHI` mesh. In the vacuum case above with 8 modes the
uniform mesh is nearer to the reference field at the same `ns`, and it does not need clearly more
iterations (default solver, `FTOL = 1e-13`): 2874 against 7415 at `ns = 61`, 4192 against 3955 at
`ns = 121`. With the pressure and current of the deck there is no such reference and neither mesh was
shown to be nearer, but at `ns = 121` the uniform mesh needed 3996 iterations and the nonuniform one
19839. So start a new deck like this one with `APHI = 1`, unless you have checked that a nonuniform mesh
serves your case better.

## Derivative certificates

Implicit gradients describe a converged discrete equilibrium. Their validity
requires nonlinear convergence and a sufficiently accurate linear response
solve. The tests below check particular cases; they do not guarantee that
every returned state satisfies both conditions. The ordinary refinement
fallback and polished nonlinear stationarity gate remain under review.

**Fixed boundary** (`tests/test_implicit_grad.py`, `tests/test_implicit_grad_fd.py`). Four adjoint gradients on
`solovev`, `d(wb)/d(RBC)`, `d(aspect)/d(RBC)`, `d(wb)/d(phiedge)`,
`d(wp)/d(pres_scale)`, must match central finite differences to
`rel <= 1e-6`. The 3-D `li383_low_res` boundary gradient is checked at
`rtol=2e-4` against a finite difference whose own noise floor is about
`3e-5`. The adjoint preconditioner has its own certificate: the
preconditioned residual falls below `1e-10` within 300 matrix-vector
products while the raw residual stays above `1e-6`, a ratio above `1e4`.

**Free boundary** (`tests/test_freeboundary_implicit.py`). The coupled
plasma-vacuum root's reverse derivative is certified factor by factor at a
frozen root, with no re-solve: each factor to relative error below `1e-6` and
the transpose duality below `1e-11`. The coupled GCROT, edge-response and
boundary-Schur adjoints must agree to `1e-6` relative. Coil-current gradients on
an asymmetric DIII-D deck and on NCSX are also compared with central differences of
independent free-boundary re-solves, at `rtol=2e-2`; that gate is set by
where the solver stops, not by the adjoint.

**End to end** (`tests/test_examples.py::test_take_fixed_boundary_gradients`). The bundled
example prints its adjoint-versus-finite-difference agreement and the test
fails above `1e-4`. Documentation quotes that gate rather than a particular
run's number.

For solver-sensitive outputs (`iota`, `DMerc`, `jdotb`, `D_R`) an
insufficiently converged re-solving finite difference can be dominated by
solver noise. The frozen-path checks in
{doc}`/explanation/adjoint-gradients` isolate linearization consistency; they
do not replace an independently converged perturbation study of the physical
objective. That study needs a step-size convergence interval and explicit
checks that perturbed solves remain on the same admissible branch.

## Free boundary: the ladder

Free-boundary evidence is built in rungs, each with its own gate.

1. **The vacuum operator.** `tests/test_freeboundary.py` pins the NESTOR
   solve against a reference at `rtol=1e-12`, asserts bit-exactness of the
   skip branch, and matches the first-call diagnostics against the golden
   VMEC2000 print block.
2. **The radial ladder with an mgrid.**
   `tests/test_freeboundary_multigrid.py` matches VMEC2000 through the
   pre-vacuum stages, pins `r00` to `2e-10` relative, and requires the
   converged multigrid state to agree within `1e-2` on geometry and `1.5e-2`
   on `iota`.
3. **A second 3-D geometry.** `tests/test_ncsx_free_boundary_parity.py`
   reproduces the published NCSX c09r00 mgrid currents at `rtol=1e-12` and
   the field components at `rtol=1e-8`, from a coil file recorded by sha256.
4. **High mode count.** `tests/test_high_mode_free_boundary_parity.py` takes
   the 238-mode CTH-like free-boundary ladder to `fsqr <= 1e-8` and pins
   `r00` and `wb` against VMEC2000 at `1e-4` and `2e-4`.
5. **Finite beta.** The beta-scan panels are recorded in
   `docs/_static/figures/freeb_diiid_mgrid_beta_ns101_panel_summary.csv`
   (mgrid, to 3.33% actual beta) and
   `freeb_lpqa_direct_coil_beta_ns101_panel_summary.csv` (direct coils, to
   1.93%), both holding `fsq_total` near `1e-12` across the scan.

Rung 5 is tier 5 evidence: those CSVs, and
`docs/_static/figures/pr20_wout_parity_summary.json`, are committed records
that **no test asserts on**. They are provenance for a campaign that was
run, not gates that would fail if the physics regressed. Read them as such.

## Mirror geometry: analytic limits

The mirror module is the one place where the answer is known in closed form,
so `tests/mirror/test_analytic.py` is tier 1 evidence. Vacuum and flux
identities hold to round-off: curl and divergence residuals at `atol` `2e-15`
to `2e-14`, flux preservation at `rtol=3e-15`, the Riccati residual of the
rotating-ellipse construction at `2e-15`, and the endpoint quarter-turn to
`2e-15`.

Two gates are genuinely physical rather than round-off. The straight-field-line
mirror's ellipticity and its flux-area-times-axis-field product are checked at
`rtol=5e-4`. That is the paraxial truncation error at the chosen aspect
ratio, not a numerical tolerance. And
`tests/mirror/test_boundary_conditions.py` checks long-thin pressure balance
with an *aspect-ratio-scaled* bound: the deviation of $p + B^2/2\mu_0$ across
the midplane must stay within $1.5\,\epsilon^2$ of the magnetic scale,
where $\epsilon = a/L$, and the magnetic rise must cancel the pressure drop
to $2\,\epsilon^2$. That is the diamagnetism certificate.

## Downstream parity

Equilibria are inputs to other codes, so several tests check what those codes
see rather than what VMEX stores.

| consumer | compared | gate |
|---|---|---|
| Boozer tables (`vmex.core.boozer_tables`) | `bmnc`, `R`/`Z` tables, `iota`/`G`/`I` against the wout rows | `rtol=1e-8` |
| ESSOS field handoff | `AbsB` and coordinates, wout path against in-memory equilibrium | `rtol=0.0` (exact) |
| `neo_jax` effective ripple | `epsilon_eff^(3/2)`, state route against wout route | `rtol=0.1` (QA), `2e-2` (non-symmetric) |
| DESC | pointwise current and force through the shared oracle | `rtol=3e-13` / `3e-10` |

The ESSOS and `neo_jax` tests are `importorskip`-gated, so they run in the
nightly optional-integrations lane and silently skip in the dependency-minimal
core lane. A green core run is not evidence that they passed.

## Device and lane consistency

Float64 is required and enforced at solver import. Across devices the
contract is numerical equivalence, not bit-identity, the batched tridiagonal
solver on an accelerator is a different algorithm from the CPU Thomas sweep.

`tests/test_gpu_ci.py` (marked `gpu`, skipped without a real device) pins
CPU-against-GPU agreement per quantity: `1e-10` for the confinement
diagnostics, `5e-10` for the forward solve, `5e-9` for a converged LASYM free
boundary, and `2e-7` for implicit gradients, which are the loosest because a
reverse pass accumulates over the whole trajectory. A separate test asserts
that no `JAX_PLATFORMS` pin is in the environment and that the default
backend really is the GPU, so a silently-CPU run cannot pass as a GPU lane.
`tools/device_parity.py` is the standalone audit; its default tolerance
is `rtol=1e-7`, recorded in every output JSON it writes.

Lane consistency (jit against eager, and the traced against the stepped
lane) is checked where it matters rather than in one suite: the Boozer
tables, the setup and geometry chains, the mgrid path and the bootstrap
state-versus-wout lanes each carry their own comparison. The test session runs
jitted, as users do; those comparisons turn jit off locally for the eager side.

## What is NOT validated

This section is deliberately specific. Absence of a claim here does not mean
a claim exists elsewhere.

- **Free-boundary derivatives.** JVPs are `not-available`; the reverse
  derivative is `limited` and experimental. VMEC's `ftol` test does not put a
  free-boundary state on the root of its coupled plasma-vacuum residual, so
  the implicit free-boundary solve Newton-anchors every certifiable state on
  that root (`refine_tol=1e-10` by default; `refine_tol=inf` skips it, and a
  state the anchor cannot land is a failed trial) and differentiates there.
  The Newton work is an extra cost per trial. Cold compile time, GPU memory
  and failed-trial recovery are open promotion gates.
  `tests/test_repo_consistency.py` asserts these statuses, so the claim cannot
  quietly widen.
- **Zero-beta free boundaries that meet an island chain.** VMEC's model needs
  a nested flux surface that encloses PHIEDGE. When the coil field has an
  island chain or stochastic layer at that flux, no such equilibrium exists.
  VMEX, VMEC2000 and VMEC++ then limit-cycle instead of converging. One
  optimized single-stage coil set had a 4/9 chain at the boundary, confirmed
  by field-line tracing. VMEX does not detect this. Check it by
  field-line tracing, or by whether the coil-field B.n/B on the boundary falls
  with resolution.
- **Mirror beta above 10%.** The axisymmetric open-mirror free-boundary lane
  is supported to 10% requested beta. The 25%, 50% and 80% cases converge
  variationally and the 80% case passes its force gate, but refined-grid
  promotion is incomplete and they remain extended validation.
- **Anisotropic and ANIMEC-derived equilibria.** Not implemented.
- **Untested `wout` modes.** Parity is claimed for the variables the golden
  comparison covers. Fill-valued or untested modes are not covered.
- **Parsed input names.** Recognizing a VMEC2000 namelist name is not
  evidence that the solver uses it. Unsupported physics fails with a typed
  error rather than being silently ignored.
- **The 2D block preconditioner as a speed feature.** Its evidence is an
  iteration-count reduction and a `wb` agreement, not a wall-clock or memory
  win; it is opt-in for that reason.
- **Recovery of an analytic equilibrium.** The constant-field and true
  Solov'ev projection tests validate the oracle and representation. They
  do not establish that the nonlinear high-order solve recovers the analytic
  state from a perturbed guess or solves a finite-beta 3-D case.
- **`virtual_casing.py`, `turbulence.py`, `gk_run.py` and `alfven_run.py`**
  are excluded from the coverage gate, because they need optional extras and
  their tests skip in the core lane.
- **Memory figures** in {doc}`/reference/performance` are measurements on
  particular decks, not high-resolution upper bounds.

## How to rerun any of this

The local gate before pushing:

```bash
python tools/preflight.py --static   # lint, types, docs prose, guard tests
python tools/preflight.py            # also the diff-affected suites
python tools/preflight.py --docs     # also a warning-free sphinx build
```

Test selection is manifest-driven, not path-driven. Every CI lane resolves
its files the same way:

```bash
python tools/test_manifest.py select pr-fast
RUN_FULL=1 pytest -q $(python tools/test_manifest.py select full-core-d-f0)
```

Four pytest markers gate the slower evidence: `full` (needs `RUN_FULL=1`),
`weekly` (high-resolution campaigns, excluded from nightly), `gpu` (needs a
real device; pull requests run the short `pr-gpu-ci` subset on self-hosted runners and the weekly workflow runs the whole `gpu-smoke` lane there with `RUN_FULL=1`) and
`vmec2000_live` (needs `--run-vmec2000` and a local `xvmec2000`). There is no `nightly`, `slow` or `live` marker. Passing
`--vmex-report PATH` writes a machine-readable record of what ran, what was
slowest, and (importantly for reading a green run) every test that skipped
and why.

Regenerating the artifacts this page cites:

```bash
python tools/fetch_assets.py --bundle golden-v1     # the VMEC2000 goldens
python tools/make_golden_digests.py                 # tests/golden_digests.json
python tools/run_baseline.py                        # benchmarks/baseline.json
python tools/run_freeboundary_multigrid.py          # the free-boundary ladder
python tools/run_gpu_matrix.py                      # benchmarks/gpu_baseline.json
python tools/preconditioner_2d_stiff.py             # the 2D preconditioner run
python docs/_static/figures/sources/make_strong_force_comparison.py  # the cross-code table
python tools/device_parity.py --devices cpu,gpu --output parity.json
```

Figures carry their own provenance in
`docs/_static/figures/figures.json`, generator, inputs, date, hardware, and
two separate honesty fields: `reproducible` says what it takes to rebuild the
figure, and `bytes_verified` says whether the committed pixels were actually
re-derived and compared using the listed command. A `command` figure with
`bytes_verified` false can be rebuilt with that command. `python
tools/update_figure_manifest.py` refreshes the derived fields, and
`tests/test_repo_consistency.py` fails when a figure and its row disagree.
