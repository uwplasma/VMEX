# VMEX

[![PyPI version](https://img.shields.io/pypi/v/vmex.svg)](https://pypi.org/project/vmex/)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](pyproject.toml)
[![License](https://img.shields.io/github/license/uwplasma/VMEX)](LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/uwplasma/VMEX/ci.yml?branch=main&label=ci)](https://github.com/uwplasma/VMEX/actions/workflows/ci.yml)
[![Coverage](https://codecov.io/gh/uwplasma/VMEX/branch/main/graph/badge.svg)](https://codecov.io/gh/uwplasma/VMEX)
[![Docs](https://img.shields.io/readthedocs/vmex/latest?label=docs)](https://vmex.readthedocs.io/en/latest/)

VMEX is a differentiable solver and optimizer for three-dimensional ideal-MHD equilibria of fusion plasmas. It solves fixed- and free-boundary equilibria of stellarators, tokamaks and mirrors (NESTOR vacuum field driven by an MGRID table or coils) and differentiates the converged equilibrium through the implicit function theorem, so boundary, profile and coil parameters can be optimized with derivatives of the discrete equilibrium equations. The core iteration follows the VMEC2000 algorithm: VMEX reads VMEC input decks, reproduces VMEC2000's iteration and writes standard `wout_*.nc` files.

The goal is fast, differentiable and VMEC2000-compatible equilibria for stellarator optimization, including single-stage design, in which the plasma boundary and the coils are optimized together. VMEX also computes Boozer transforms, fields and their derivatives, quasisymmetry, quasi-isodynamicity and stability diagnostics, and has a separate lane for open mirrors.

- **Use existing workflows:** VMEC2000 `&INDATA` decks, VMEC++-style JSON inputs and `wout_*.nc` output, `NS_ARRAY` multigrid
  continuation, hot restart from a saved WOUT, and DESC inputs and outputs read without DESC.
- **Design with gradients:** implicit scalar adjoints and residual Jacobians for SciPy, JAXopt or
  Optax, with quasisymmetry, quasi-isodynamic, Mercier, ballooning, bootstrap and maximum-`J` objectives.
- **Inspect the physics:** Boozer transforms, the magnetic field and its first three spatial
  derivatives, effective ripple, the `--plot` diagnostic summary, `--scale` to reactor size,
  `--trace` alpha-particle losses and `--turbulence` gyrokinetic runs.
- **Choose the hardware:** CPU or GPU solves and derivatives, reusable compilation and
  independent-case ensembles.
- **Connect coils:** ESSOS coil fields, NESTOR free boundary from an MGRID table or coils, coils
  optimized for an equilibrium with [`vmex --coils`](https://vmex.readthedocs.io/en/latest/howto/optimize-coils.html), and the virtual-casing exterior field of a finite-beta plasma.

![VMEX equilibria and diagnostics](docs/_static/figures/readme_equilibrium_showcase.webp)

The [capability reference](https://vmex.readthedocs.io/en/latest/reference/capabilities.html)
defines supported models and validation limits. The toroidal model assumes nested flux surfaces;
mirror and high-order polishing features have narrower validation scopes.

## Installation

```console
pip install vmex
vmex --doctor
vmex --test
```

`pip install vmex` is enough to solve, plot, restart, compute Boozer spectra and optimize with SciPy.
Its required dependencies include JAX (CPU), SciPy, netCDF4 and h5py, and two uwplasma packages that
the solver itself calls: [`solvax`](https://pypi.org/project/solvax/) for the linear solvers (the
radial preconditioner, polishing least squares, GMRES) and
[`booz_xform_jax`](https://pypi.org/project/booz_xform_jax/) for the Boozer transform. `vmex --doctor`
prints the interpreter, package versions and JAX devices; `vmex --test` solves a bundled QH deck
end to end and writes its figures to `./vmex_test/`.

Python 3.10, 3.11, 3.12 and 3.13 are tested. JAX 0.11 needs Python 3.12 or newer, JAX 0.7 and
later need 3.11, and SciPy 1.16 needs 3.11, so an older interpreter resolves an older JAX and
SciPy; 3.12 or newer is recommended. The `coils`, `neoclassical`, `turbulence` and `all` extras need Python 3.11 or newer.

### Optional packages for the full capabilities

Each extra installs one more package from PyPI and turns on the features that need it. Install all
of them with

```console
pip install "vmex[all]"
```

or pick what you need:

| Install | Adds | Enables |
|---|---|---|
| `pip install "vmex[coils]"` | `essos` | ESSOS coil fields, `vmex --coils PATH` free boundary, `vmex --coils` coil design, single-stage plasma and coil optimization, field-line and alpha-particle tracing |
| `pip install "vmex[freeb]"` | `virtual-casing-jax` | the virtual-casing exterior field of the plasma (`VmecExtender`) |
| `pip install "vmex[neoclassical]"` | `neo-jax`, `dkx` | the differentiable effective ripple `vmex.epsilon_effective_3_2_from_state` (NEO_JAX bounce integrals), the NEO_JAX transport screen (`vmex.core.neoclassical.screen_transport`) and `vmex --neoclassical` |
| `pip install "vmex[turbulence]"` | `gkx` (and the JAX that GKX requires) | gyrokinetic turbulence-proxy objectives (`vmex.core.turbulence`) and `vmex --turbulence` |
| `pip install "vmex[alfven]"` | `alfvex`, `matplotlib` | shear-Alfven continuum gaps and a gap eigenmode with `vmex --alfven` |
| `pip install "vmex[optimizers]"` | `jaxopt`, `optax` | the JAXopt and Optax optimization drivers |
| `pip install "vmex[all]"` | all of the above | every example and documented workflow |

The minimum version of every package is declared once, in [`pyproject.toml`](https://github.com/uwplasma/VMEX/blob/main/pyproject.toml). A feature
whose package is missing or too old raises an `ImportError` with the `pip install` command that fixes it.

### Existing environments

- Installing over older packages upgrades each one below its floor, including the floors those
  packages declare (such as solvax's `equinox>=0.13.3`); a nightly CI lane installs `vmex[all]` over
  a stale environment.
- A package that caps JAX shares the environment when its range overlaps VMEX's: DESC 0.17.4
  accepts JAX up to 0.12.0.1, inside the JAX range of `vmex[turbulence]` and `vmex[all]`.
- NESTOR free boundary from an MGRID table needs no extra.
- The core solver never imports the optional packages.

### GPU and conda-forge

- VMEX does not force a GPU build of JAX: the right wheel depends on the platform and the CUDA or
  ROCm version. Install VMEX, then JAX for your accelerator, for example `pip install -U "jax[cuda13]"`.
  See the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html) and the
  [VMEX GPU guide](https://vmex.readthedocs.io/en/latest/howto/run-on-gpu.html).
- `conda install --channel conda-forge vmex` installs the core package. The feedstock may lag PyPI,
  and the extras come from pip.

### From source

```console
git clone --filter=blob:none https://github.com/uwplasma/VMEX
cd VMEX
pip install -e ".[all,dev]"
```

`--filter=blob:none` fetches old file versions on demand: the clone downloads about 10 MB instead of
50 MB, and the full history stays available.

### JAX settings

- `import vmex` does not change `jax.config`. `vmex.configure()` applies VMEX's settings: float64,
  a persistent compilation cache, synchronous CPU dispatch and quiet JAX logging.
- The `vmex` command calls it, and so does the first import of `vmex.core` or `vmex.mirror`, unless
  you called it first or set `JAX_ENABLE_X64` yourself.
- The solver needs float64 and stops with a message if it is off.
- In a script that also runs other JAX code, call `vmex.configure()` once at the top.

More on float64, WSL2 and dependencies: [installation guide](https://vmex.readthedocs.io/en/latest/installation.html).

## Quick start

With your own VMEC input file:

```console
vmex input.my_case --plot
vmex --plot wout_my_case.nc
vmex --booz wout_my_case.nc
vmex --scale wout_my_case.nc
vmex --trace wout_my_case.nc
vmex input.my_case --turbulence
vmex --neoclassical wout_my_case.nc --nc-profiles profiles.json
vmex input.nearby --restart wout_my_case.nc
vmex wout_my_case.nc --to-input    # writes input.my_case
```

`--scale` writes `*_scaled` at ARIES-CS size (a = 1.7044 m, ⟨B⟩ = 5.8646 T); two factors `B R` scale
by hand.

VMEX follows the deck's `NS_ARRAY`, `FTOL_ARRAY` and `NITER_ARRAY`. In Python:

```python
import vmex as vj

inp = vj.VmecInput.from_file("input.my_case")
result = vj.solve_multigrid(inp, verbose=True)
print(result.converged, result.fsqr, result.fsqz, result.fsql)
vj.write_wout("wout_my_case.nc", vj.wout_from_result(inp, result))
```

Pass `initial_state=result.state` for a nearby solve, or `restart_from=` for a saved WOUT. The
[restart](https://vmex.readthedocs.io/en/latest/howto/restart-from-previous-run.html) and
[CLI](https://vmex.readthedocs.io/en/latest/reference/cli.html) guides cover resolution changes,
devices, profiles and output controls.

To reconstruct a standalone deck in Python, use
`vj.VmecInput.from_wout("wout_my_case.nc").to_indata("input.my_case")`.
The WOUT supplies the final boundary, flux and profiles. VMEX infers `NCURR`
from the profile echo; the original multigrid ladder cannot be recovered.
For a free-boundary case, the referenced MGRID file is also needed.
If `input.my_case` exists, the CLI writes `input.my_case_from_wout` instead.

`vmex equilibrium.h5` reads DESC text inputs and HDF5/pickle outputs without installing DESC, using the final stage or equilibrium; it writes `input.equilibrium` and solves it to write `wout_equilibrium.nc`.
`--desc-tol 0` retains all boundary modes. The default 1% boundary tolerance does not guarantee magnetic-field accuracy. WOUT iota has the opposite sign to DESC.

## Diagnostic plots

`--plot` writes five PNGs beside the input or in `--outdir`: the summary below, flux-surface cross-sections,
`|B|` in VMEC angles, Mercier stability and the 3-D LCFS. The summary adds Boozer `|B|`, a `J` map,
`D_R` and the DESC-normalized force balance (effective ripple needs `vmex[neoclassical]`). The QA and QI panels are
`vmex examples/data/input.nfp2_QA_finite_beta --plot` and `vmex examples/data/input.nfp4_QI_finite_beta --plot`.

![vmex --plot summary of the bundled finite-beta NFP=2 QA equilibrium](docs/_static/figures/readme_diagnostics_qa.webp)
![vmex --plot summary of the bundled finite-beta NFP=4 QI equilibrium](docs/_static/figures/readme_diagnostics_summary.webp)

## Differentiate and optimize

Compute a boundary/profile derivative without differentiating through every forward iteration:

```python
import jax
from vmex.core import implicit

params = implicit.params_from_input(inp)
gradient = jax.grad(lambda p: implicit.run(inp, p).aspect)(params)
```

For a simple boundary optimization, supply objectives and let SciPy choose the
steps. Each tuple is `(function, target, cost_weight)`:

```python
from scipy.optimize import least_squares
from vmex import optimize as opt

problem = opt.VmecProblem.from_tuples(
    inp, [(opt.aspect_ratio, 4.0, 1.0)], max_mode=1, use_ess=True)
fit = least_squares(
    problem.residual, problem.x0, jac=problem.residual_jac,
    x_scale=problem.scales, max_nfev=20)
problem.input_from_x(fit.x).to_indata("input.optimized")
equilibrium = problem.equilibrium_from_x(fit.x)
vj.write_wout("wout_optimized.nc", equilibrium.wout)
```

`problem.value_and_grad` supplies scalar objectives to BFGS/L-BFGS-B, `problem.jax_value_and_grad`
to JAX optimizers, and `problem.evaluate(x)` reports solve effort and derivative status. The
[gradient tutorial](https://vmex.readthedocs.io/en/latest/tutorials/first-gradient.html) and
[optimization guide](https://vmex.readthedocs.io/en/latest/howto/optimize-a-boundary.html) cover
convergence checks, constraints, scaling and finite-difference verification.

`axis_field(inp)` estimates the axis field before solving; compose it with `scale_input` to set a target field, or use `probe=True` for two coarse equilibrium solves.

## Ballooning stability

The infinite-n ideal ballooning mode ([Dewar and Glasser 1983](https://doi.org/10.1063/1.864028),
[Gaur et al. 2023](https://arxiv.org/abs/2302.07673)) is the eigenproblem along a field line,

$$
\frac{d}{d\eta}\Big(g\,\frac{dX}{d\eta}\Big) + c\,X = \lambda\,f\,X,\qquad X(\pm\eta_b)=0,
$$

with line bending `g`, pressure and curvature drive `c` and inertia `f > 0`. A line is unstable
when its largest eigenvalue `λ = (γ a_N/v_A)²` is positive. VMEX discretizes it with finite
differences, takes the largest eigenvalue of the resulting tridiagonal matrix with a Richardson
step in the grid spacing, and differentiates it with Hellmann–Feynman, `dλ = vᵀ dA v`, so
`ballooning_residual` works as an implicit least-squares target.

![Ballooning eigenvalue map, comparison with COBRAVMEC and field-line convergence for the finite-beta QA seed](docs/_static/figures/readme_ballooning.webp)

Finite-beta QA seed (`input.nfp2_QA_finite_beta`, ns = 71)
([script](docs/_static/figures/sources/make_ballooning_figure.py)):

- **COBRAVMEC parity:** with COBRA's three-point radial stencil, four lines agree within 2%
  (`tests/test_stability.py`). The default five-point stencil reads 2–6% higher and is closer to
  the converged value.
- **Field-line grid:** the Richardson step from 128 points per poloidal turn is within 0.05% of
  the converged eigenvalue; the plain three-point result is 1% low.

Details and the optimization recipe: [stability theory](docs/explanation/confinement.rst) and
[objectives](docs/reference/objectives.rst).

## What you can build

Every figure below has a generator beside it, using repository decks or retained result data.

### Quasisymmetric and quasi-isodynamic boundaries

![QA at nfp 2, QH at nfp 3 and QP at nfp 2](docs/_static/figures/readme_optimization.webp)

Boundary optimization for quasi-axisymmetry, quasi-helical symmetry and quasi-poloidal symmetry, each at its own
field-period count, from `examples/optimization/QA_optimization.py` and its QH and QP siblings.
`python examples/plot_optimized_families.py` draws the panel.

![QI at nfp 1, 2, 3 and 4](docs/_static/figures/readme_qi.webp)

Quasi-isodynamic designs at four field-period counts: the `|B|` contours close poloidally as `nfp`
rises. The QI scripts in `examples/optimization/` cover vacuum, finite-beta, bootstrap-consistent and
maximum-`J` variants, with scalar-adjoint, SciPy, JAXopt and Optax drivers.

### Quasi-isodynamic design with a self-consistent bootstrap current

![Boundary and Boozer |B| before and after the QI optimization](docs/_static/figures/readme_qi_bootstrap_er_shape.webp) ![Ambipolar E_r, bootstrap current and objective history of the QI optimization](docs/_static/figures/readme_qi_bootstrap_er_current.webp)

The bootstrap current of a quasi-isodynamic field depends strongly on the radial electric field, and the Redl formula, which assumes quasi-axisymmetry, does not describe it (13 to 16 MA T/m² here against 0.3 to 1.7 from DKX). `QI_optimization_bootstrap_er.py` alternates a Picard update of the applied current profile to the [DKX](https://github.com/uwplasma/DKX) `<j·B>` at each surface's ambipolar ion-root `E_r` with QI shape stages at that fixed current (`max_mode` 1 then 3). It starts from the vacuum QI boundary `input.QI_nfp2_initial` at `β = 1.5 %` (needs `vmex[neoclassical]`; see the [neoclassical guide](docs/howto/neoclassical-transport.md)):

```console
python examples/optimization/QI_optimization_bootstrap_er.py
```

| | seed (consistent current) | optimized |
|---|---|---|
| constructed-QI residual | 5.6e-3 | 2.0e-3 |
| mirror ratio (limit 0.21) | 0.240 | 0.208 |
| aspect ratio (limit 10) | 10.0 | 9.9 |
| min \|ι\| (floor 0.5) | 0.56 | 0.59 |
| β (target 1.5 %) | 1.50 % | 1.50 % |
| rms(`<j·B>` equilibrium − DKX) / rms(DKX) | 1.8 % | 1.7 % |

The consistency error is taken on four kinetic surfaces, between which the profile is a monotone cubic through the DKX values; the script asserts it stays below 5 %. The final toroidal current is 269 kA ([figure script](docs/_static/figures/sources/make_qi_bootstrap_er_figure.py)).

### Piecewise omnigenity

[`pwO_optimization.py`](examples/optimization/pwO_optimization.py) minimizes the mapped pwO residual, the variance of |B| along contours of a squeezed coordinate map ([Liu et al.](https://arxiv.org/abs/2603.12139v1)) whose parameters a, b, c and eta_min are optimized together with the boundary, under shared one-sided limits on aspect ratio, rotational transform, mirror ratio, axis excursion, elongation and edge Jacobian.

![Near-circular seed and pwO boundary at nfp 3: cross sections, |B| on the boundary, Boozer contours, effective ripple and iota](docs/_static/figures/readme_pwo.webp)

From a near-circular seed, modes 1–3 and no magnetic well, the NFP 3 vacuum run lowers the pwO residual from 1.0e-2 to 1.3e-4 and the mean NEO effective ripple ε<sub>eff</sub><sup>3/2</sup> by 95% (6.4e-3 to 3.2e-4), at aspect ratio 7.03 and min |ι| = 0.64. The elongation ceiling of 5 and the |ι| ceiling of 0.9 keep the alpha losses (`vmex --trace`, 1000 alphas born at s = 0.3, 5 ms, ARIES-CS size) at 0.0%, 0.2% and 0.3% for seed amplitudes 0.05, 0.03 and 0.08, against 5.3% with a ceiling of 9 and no |ι| ceiling. The [finite-beta](examples/optimization/pwO_optimization_finite_beta.py) example runs the same ladder from the plain seed and ramps beta with magnetic-well and Mercier limits; the [single-stage](examples/optimization/single_stage_optimization_pwO.py) example continues from the vacuum run; the [docs](docs/explanation/confinement.rst) hold the equations and the workflow.

The mapped target field carries zero bootstrap current; the current lives in the unmapped B<sub>max</sub> band, and `BOOTSTRAP_TERM = "band"` flattens |B| across that band. The [docs](docs/explanation/confinement.rst#bootstrap-current-of-a-pwo-field) give the equations.

![pwO with and without the bootstrap band term: |B| in Boozer coordinates and on the boundary, DKX bootstrap current and alpha losses](docs/_static/figures/readme_pwo_bootstrap.webp)

### Free boundary with coils

![Free-boundary beta ramp and Shafranov shift](docs/_static/figures/readme_essos_beta_scan.webp)

NESTOR free boundary driven by ESSOS coils (or an MGRID table), ramping beta and tracking the
Shafranov shift: `python examples/free_boundary_essos_coils.py`. The exterior field is described
[below](#fields-coils-and-free-boundary).

### Single-stage plasma and coil design

![Fixed-boundary vacuum single-stage optimization: boundary and coils at each accepted iterate](docs/_static/figures/readme_single_stage_fixed_boundary.webp)
![Free-boundary finite-beta single-stage optimization: free boundary and coils at each accepted iterate](docs/_static/figures/readme_single_stage_free_boundary.webp)

Accepted iterates of `single_stage_optimization.py` (left, fixed boundary in vacuum) and
`single_stage_free_boundary_optimization_finite_beta.py` (right, free boundary at 0.5% beta).

`examples/optimization/single_stage_optimization.py` adjusts the plasma boundary and the coils
against one weighted objective, solving the equilibrium implicitly at every step;
`single_stage_free_boundary_optimization.py` couples them through a true free-boundary solve. Both
print final plasma and coil metrics. Each free-boundary trial is Newton-anchored on the root of the
coupled plasma-vacuum residual and differentiated there.

## Open mirrors and stellarator-mirror hybrids

VMEX minimizes the same MHD energy, with `J x B = grad p` on nested flux surfaces; only the coordinates change.

| | Tokamak or stellarator | Open mirror |
|---|---|---|
| Coordinates | `s` and two periodic angles | `(s, theta, xi)` |
| Radial / axial | `s` in `[0, 1]` | `s` in `[0, 1]` and `xi` in `[-1, 1]` between two end cuts |
| Periodic angle | two | one (`theta`, Fourier modes) |
| Axial basis | toroidal Fourier modes | clamped cubic B-splines in `xi` |

- The end cuts `xi = ±1` are boundary conditions: their nested surfaces are prescribed and flux passes through them.
- The free boundary couples the side surface `s = 1` to an open exterior vacuum problem.
- The field is divergence-free by construction, `sqrt(g) B^theta = I'(s) - d(lambda)/d(xi)`,
  `sqrt(g) B^xi = Psi'(s) + d(lambda)/d(theta)`, `B^s = 0`. This is the Clebsch form
  `B = grad Psi x grad alpha` with `alpha = theta + lambda/Psi' - (I'/Psi') xi`
  ([mirror geometry](https://vmex.readthedocs.io/en/latest/explanation/mirror-geometry.html)).
- A stellarator-mirror hybrid closes two straight mirror legs with curved stellarator returns on a periodic spline.

```console
vmex examples/data/input.mirror_two_coil_free_boundary --plot   # a &MIRROR deck, writes mout_*.nc
```

```python
from vmex.mirror import MirrorInput, solve_mirror
solution = solve_mirror(MirrorInput.from_file("examples/data/input.mirror_two_coil_free_boundary"))
```

`solve_mirror` builds the spline grid, initial state and exterior grid from the boundary (or coils), flux and pressure.

![VMEX against Pleiades on a two-coil free-boundary mirror](docs/_static/figures/readme_mirror_pleiades.webp)

Benchmarked against the independent Pleiades Green-function code on the two-coil mirror from vacuum to
10% beta: the on-axis field agrees to 7.5e-4 or better on the finer VMEX grid, the difference halves
under refinement, and what remains is the size of Pleiades' own grid error
(`docs/_static/figures/sources/make_mirror_pleiades_figure.py`). More mirror and hybrid examples, and
which lanes are validated: [mirror guide](https://vmex.readthedocs.io/en/latest/howto/mirror-machines.html).

![Fixed-boundary non-axisymmetric mirror](docs/_static/figures/mirror_fixed_boundary_3d.webp)
![Stellarator-mirror hybrid](docs/_static/figures/stellarator_mirror_hybrid.webp)

## Fields, coils and free boundary

The equilibrium exposes Cartesian `B()` and its first three derivatives, with VJPs, anywhere inside
the plasma (`set_points_xyz`, `set_points_flux`); between s = 0.25 and 0.75 it reads the current 10
to 70 times more accurately than the WOUT file. Outside, `vj.VmecExtender.from_file("wout_my_case.nc",
external_field=coils.B)` adds the plasma's virtual-casing field to the coils; with 96 source samples
per period its relative error stays below 1e-8 from 1e-4 minor radii outward. Coil and MGRID fields enter free-boundary solves as `MgridField`
(trilinear or tricubic).

![Poincare sections of the extended field around finite-beta free-boundary QA equilibria, one with an iota = 1/2 island chain](docs/_static/figures/readme_extender_islands.webp)

The Landreman-Paul QA held by its coils as a free boundary at 1.0% beta, and the field lines of
the extended field (coils plus the plasma's virtual-casing field) launched outside it. Without net
current (left) closed surfaces continue 3.1 cm past the LCFS, then the lines open. A 4 kA toroidal
current (middle, and unrolled on the right) lifts the edge iota to 0.514, so iota = 1/2 falls just
outside the plasma: an island chain about 0.9 cm wide opens from the LCFS, closed surfaces
surround it to 2.9 cm, and the lines open beyond. The figure is built by VMEX from `examples/data` alone
(`docs/_static/figures/sources/make_extender_islands_figure.py`). The vacuum case and the method
are in the [fields and coils guide](https://vmex.readthedocs.io/en/latest/howto/use-essos-fields-and-coils.html).

![Exterior-field accuracy against distance, the plasma field around a QA boundary, its shape derivative against re-solved equilibria, and the plasma field outside a mirror](docs/_static/figures/readme_exterior_field.webp)

`near_surface="auto"` (the default) switches to a target-graded rule within a few node spacings of the boundary, for `B` and its derivatives. (a) Error against an exact axis-filament field on the QA boundary at 32, 64 and 96 source samples per period (the estimate flags the first); the direct rule alone fails within 10% of a minor radius. (b) The plasma field at phi = 0. (c) `B_vjp` against central differences of re-solved equilibria. (d) A mirror (`examples/mirror/mirror_exterior_field.py`). Script: `docs/_static/figures/sources/make_exterior_field_figure.py`; parameters: [reference](https://vmex.readthedocs.io/en/latest/reference/exterior-field.html), [tutorial](https://vmex.readthedocs.io/en/latest/tutorials/exterior-field.html).

### Opt-in solver options

Off by default, so VMEC2000 iteration parity is kept:

- Newton anchoring (`vmex.solve_free_boundary_newton`) puts a converged free-boundary state on the
  exact root of the coupled plasma-vacuum residual
  ([how-to](https://vmex.readthedocs.io/en/latest/howto/free-boundary-newton.html)).
- Position control (`LPOSITION_CONTROL = T` or `position_control=vj.PositionControl(target=...)`) is a
  PID law on the axis radius that sets a uniform vertical field to hold a current-carrying
  free-boundary plasma in place. Example: `python examples/free_boundary_position_control.py`
  ([explanation](https://vmex.readthedocs.io/en/latest/explanation/position-control.html)).
- `vmex.relax_free_boundary_constraint` continues a converged free-boundary state with a weak
  spectral constraint, removing the bias that makes the LCFS differ from the coil field by 1e-3 to
  1e-2 in `|B|`. It helps on vacuum and well-resolved decks (`|B|` error 3-9x lower, force error
  2-15x lower); check it against the coil field at low resolution, where it can be worse.
  `result = vmex.solve_free_boundary(inp, external_field=field)`, then
  `relaxed = vmex.relax_free_boundary_constraint(inp, result, external_field=field)`.
  Example: `python examples/free_boundary_relax_constraint.py`
  ([how-to](https://vmex.readthedocs.io/en/latest/howto/free-boundary.html)).
- `solve_multigrid(inp, lambda_m0_floor=1e-3)` adds a radial preconditioner for the m = 0 lambda
  force of fixed-boundary stellarators converged to a very small `ftol`
  ([iteration](https://vmex.readthedocs.io/en/latest/explanation/iteration.html)).

## Tracing from the axis to the wall

Orbits do not end at the LCFS. With ESSOS (`vmex[coils]`), guiding centres move in VMEC coordinates
inside, cross the LCFS at a root-found time, and continue in the field outside (coils or mgrid plus the
plasma's virtual-casing field, tabulated once) until they strike a wall, come back in, or reach the end
time. Below, 3 keV protons in the vacuum Landreman-Paul QA equilibrium, with a wall 3 cm outside the LCFS
(`examples/vmex_essos_tracing_to_wall.py`).

```python
setup = vj.essos_tracing_fields(wout, coils, wall=0.03)     # field, exterior_field, wall
trace = essos.dynamics.Tracing(**setup, model="GuidingCenterAdaptative", particles=particles, maxtime=4e-5)
trace.wall_hits, trace.wall_positions, trace.returns
```

![Guiding centres that stay inside, cross the LCFS and return, or strike a wall 3 cm out](docs/_static/figures/readme_wall_tracing.webp)

The equations, the exterior-field options, the interpolation error and the outputs are in the
[wall-tracing guide](https://vmex.readthedocs.io/en/latest/howto/trace-to-the-wall.html).

## Alpha-particle losses

`--trace` (needs `vmex[coils]`) scales the same way in memory and traces 500 fusion alphas for
10 ms in Boozer coordinates (about 50 s on 10 cores of an AMD EPYC 7763 or on one A100, one run each). It writes the loss fraction and a figure set:
loss against time, loss maps on the boundary, and pitch and loss-time distributions. Production runs set
`--trace-particles N` and `--trace-tmax T`; cost grows as `N x T`. `--trace-birth volume` samples the D-T
birth profile, and `--collisional` adds slowing down and pitch-angle scattering
([guide](docs/howto/trace-alpha-particles.md)).

![vmex --trace output: loss against time, loss map, pitch and loss-time distributions, iota](docs/_static/figures/readme_trace_output.webp)

`--trace` is compared with SIMPLE and SIMSOPT on matched alphas, and its mode cut and timestep are
checked on twenty equilibria ([guide](docs/howto/trace-alpha-particles.md#convergence-of-the-defaults)).

The ESSOS tracer behind `--trace` (here with ESSOS's fixed-step Dopri8 defaults; `--trace` controls
the step adaptively) against SIMPLE, FIRM3D, SIMSOPT and DESC on 256 matched 3.5 MeV alphas from
`s = 0.5` over 10 ms (DESC: the first 32), on 8 Apple M4 cores
([record](benchmarks/essos_cross_code.json), from uwplasma/ESSOS#162):

![Alpha losses against time for ESSOS, SIMPLE, FIRM3D, SIMSOPT and DESC in three equilibria](docs/_static/figures/cross_code_losses.webp)

![Run time, energy error and agreement of loss labels with SIMPLE and FIRM3D](docs/_static/figures/cross_code_bars.webp)

## Neoclassical transport

A stellarator's confinement is set as much by neoclassical transport as by its shape. Collisions and drifts in the 3-D
field fix the radial electric field, the bootstrap current that changes the rotational transform, and a 1/ν
loss channel that tokamaks do not have. `vmex --neoclassical` (needs `vmex[neoclassical]`) runs the drift-kinetic solver
[DKX](https://github.com/uwplasma/DKX) on a solved equilibrium and returns all three:
- the monoenergetic coefficients `D11*`, `D31*`, `D33*` against collisionality;
- the ambipolar root `E_r(r)`;
- the particle and heat fluxes of each species at that root;
- the bootstrap `<j·B>`, set against VMEX's Redl formula on the same profiles and the equilibrium's own current.

The `--nc-profiles` file holds `n_e`, `T_e` and `T_i` as polynomials in `s`
([guide](docs/howto/neoclassical-transport.md)). On the bundled QA, β = 2.5 % deck:

```console
vmex wout_LandremanPaul2021_QA_beta2p5_bootstrap.nc --neoclassical \
     --nc-profiles examples/data/kinetic_profiles.LandremanPaul2021_QA_beta2p5_bootstrap.json
```

It writes `*_neoclassical.png` and `*_neoclassical.h5`. The figure below is drawn from that `.h5`
([script](docs/_static/figures/sources/make_neoclassical_figure.py)). It takes about 3 min on 4 cores of an
AMD EPYC 7763, compilation included (one run).

![vmex --neoclassical: monoenergetic D11, D31, D33, |B|, ambipolar Er, bootstrap current from DKX, Redl and the equilibrium, particle and heat fluxes](docs/_static/figures/readme_neoclassical_output.webp)

## Turbulence

`--turbulence` (needs `vmex[turbulence]`) runs [GKX](https://github.com/uwplasma/GKX) on a flux tube
at `s = 0.5`, `α = 0`: a linear `k_y` scan, the fastest-growing eigenfunction and a nonlinear adiabatic-electron ITG
run (`a/L_T = 3`, `a/L_n = 1`, float32) that stops when the heat flux saturates or at `t_max = 800`. It prints the
settings that determine the answer and the saturated heat flux with its standard error, and writes NetCDF output, a
summary figure, the geometry and the flux traces; on tokamaks the seed alone moves the flux by about 10%. Options and
`TurbulenceSettings`: [guide](docs/howto/turbulence.md).

![vmex --turbulence summary: heat flux, growth-rate and flux spectra, phi(x,y), eigenfunction, zonal energy](docs/_static/figures/readme_turbulence.webp)

## Shear-Alfvén eigenmodes

`vmex --alfven` (needs `vmex[alfven]`) runs [ALFVEX](https://github.com/uwplasma/ALFVEX) on a solved equilibrium or a WOUT:
the continuum of each mode family, its gaps (TAE, EAE, MAE, HAE, and BAE with pressure) and one gap eigenmode
clear of the continuum ([options](docs/reference/cli.rst)).

![vmex --alfven: continuum of one mode family coloured by dominant m with the gaps over their radial range, the mode harmonics, and the mode in the poloidal plane](docs/_static/figures/readme_alfven.webp)

## Global ideal-MHD stability

`vmex --stability` (needs `vmex[stability]`, Python >= 3.12) runs [AGNI](https://github.com/rahulgaur104/AGNI) on a
solved equilibrium or a WOUT: the energy principle with a conducting wall at the plasma boundary, solved for the most
unstable mode of each toroidal mode family (`n = q + NFP k`; one `n` per family for a tokamak). It prints `gamma^2`
per family in units of `(v_A/a)^2`, positive when unstable, and draws `xi^rho` of each family's mode at three toroidal
planes. The current density is solved from force balance and `div J = 0` on each flux surface, as TERPSICHORE does,
so a vacuum gives no drive. At the defaults the QI and DSHAPE decks below take 20 to 80 s and 1.5 to 2 GB on a laptop
([guide](docs/howto/global-stability.md)).

```console
vmex examples/data/input.DSHAPE_iota_axis_098 --stability
vmex examples/data/input.nfp4_QI_finite_beta --stability
```

![vmex --stability: xi^rho of the n = 1, 2, 3 modes of AGNI's DSHAPE tokamak at three toroidal angles](docs/_static/figures/readme_stability_tokamak.webp) ![vmex --stability: xi^rho of the three distinct toroidal families of the finite-beta NFP = 4 QI at three planes of a field period](docs/_static/figures/readme_stability_stellarator.webp)

Before AGNI the command runs the [infinite-n ballooning check](#ballooning-stability) on 18 surfaces. It is local: it
finds high-n modes on single field lines, which can be unstable while the global `n = 1` to `3` modes are stable. It writes
`*_ballooning.png` and `.npz` with `λ = (γ a_N/v_A)²` per surface (`a_N` the effective minor radius; `λ > 0` is unstable,
a normalization other than AGNI's) and the most unstable eigenfunction, on 20-turn field lines, in about 5 s on these decks.
`--stability-ballooning scan` adds `λ` against field line and ballooning parameter `ζ0` (where the radial wavenumber vanishes): 5 to 9 s in all.

![vmex --stability ballooning check of the DSHAPE tokamak: lambda per surface, the eigenfunction at s = 0.2 on a linear and a log scale, and lambda against the ballooning angle](docs/_static/figures/readme_stability_ballooning_tokamak.webp) ![vmex --stability ballooning check of the finite-beta NFP = 4 QI: lambda per surface, the eigenfunction at s = 0.8 on a linear and a log scale, and lambda against field line and zeta0](docs/_static/figures/readme_stability_ballooning_stellarator.webp)

Left `input.DSHAPE_iota_axis_098`, right `input.nfp4_QI_finite_beta`, both from `--stability-ballooning scan` at the defaults: 18 surfaces, 8 field lines at `ζ0 = 0`, 20 poloidal turns, 1281 points, then 33 (tokamak) or 17 x 17 (QI) lines on the most unstable surface. The tokamak is axisymmetric, so its `λ` does not depend on `θ_k`. The upper eigenfunction panel shows where `|X| > 1e-3`, the lower one the whole line. `λ` and AGNI's `gamma^2` above describe different modes in different normalizations and are not comparable.

Checks against AGNI's own data, on the same basis and eigensolver (`gamma^2` per family; the DESC equilibria are
solved by DESC from the same boundary and profiles):

| case | reference | `vmex --stability` |
|---|---|---|
| AGNI's DSHAPE tokamak, `n = 2, 3` | AGNI benchmark (96 x 96 Zernike): `2.77e-4`, `2.79e-4`; DESC: `2.72e-4`, `2.81e-4` | `2.77e-4`, `2.89e-4` |
| AGNI's QH, families 0, 1, 2 | DESC: `3.2e-5`, `6.6e-5`, `6.8e-5` | `3.7e-5`, `7.0e-5`, `7.8e-5` |
| QI, NFP 2, beta 5 %, family 1 | DESC: `2.2e-4` (`M = 12`) | `1.8e-4` (`MPOL = 6`); `2.2e-4` (`MPOL = 9`) |

A mode on the innermost shell is reported as `not resolved near the axis`, and a tokamak mode whose `gamma^2` falls
like the ideal continuum when the radial shells grow as `not converged in radial resolution (continuum)`. Growth rates
depend on the displacement bandwidth and the equilibrium resolution, and no instability found in the represented
space is not a proof of stability; free-boundary (external) modes are outside the model.

## How VMEX works

1. **Energy principle.** VMEX finds a stationary point of `W = ∫ (B²/2μ₀ + p/(γ−1)) dV` over
   nested flux surfaces, where `J × B = ∇p`. As in VMEC, the unknowns are the surface shapes `R`, `Z`
   and the angle function `λ`: Fourier series in both angles, finite differences in radius.
2. **Spectral force iteration.** Each iteration evaluates the Fourier-projected forces and takes a
   damped second-order Richardson step with VMEC2000's time-step control and restarts, in its
   order. A radial tridiagonal preconditioner per Fourier mode makes the step effective (a 2-D block
   preconditioner is opt-in), and `NS_ARRAY` runs a coarse-to-fine radial multigrid ladder. The
   solve has converged when `FSQR`, `FSQZ` and `FSQL` fall below `FTOL`.
3. **Free boundary.** NESTOR solves the exterior Neumann problem for the vacuum potential with
   Merkel's Green's-function method, driven by an MGRID table or a coil field; pressure balance
   across the boundary moves the plasma surface.
4. **Implicit derivatives.** At a root `F(x, p) = 0` of the force residual, `dx/dp = −(∂F/∂x)⁻¹ ∂F/∂p`.
   A scalar objective needs one adjoint linear solve for all parameters, and least-squares
   Jacobians factor the block-tridiagonal radial operator once. The forward iterations are not
   recorded, so memory does not grow with their number. The derivative assumes that the state is a
   root (on a fixed boundary VMEX first Newton-refines it to `refine_tol = 1e-10`), that `∂F/∂x` is
   invertible there, and that perturbed solves stay on the same branch. It is the derivative of the
   discrete equations, not of the continuum problem.
5. **Virtual casing.** `VmecExtender` adds the plasma currents' field, a surface integral over
   the boundary field, to the coil field outside the plasma; its error grows near the surface.

The [explanation pages](https://vmex.readthedocs.io/en/latest/explanation/index.html) derive each step.

## Force-balance polishing

A small VMEC `FSQR/FSQZ/FSQL` means the discrete solve converged, not that the continuous force
`J × B − ∇p` is small. Polishing (`polish=True` or `--polish`) re-solves that force on a quintic
spline and, for the axisymmetric case, certifies it with an independent oracle. To request it
from a deck, add one comment line at the top of the INDATA file (VMEC2000 ignores it):

```fortran
! VMEX: POLISH_FORCE_BALANCE = .TRUE.
```

**Tokamak** (certified; `NCURR = 0`, `GAMMA = 0`, `LASYM = F`). `python examples/force_balance_polishing.py`
takes a few minutes, most of it in the polish.

![Force error of a shaped finite-pressure tokamak before and after polishing](docs/_static/figures/readme_polish_before_after.webp)

- RMS force over the volume falls from 2.0e5 to 42 N m⁻³, near the axis from 9.8e5 to 190, at the
  edge from 3.2e3 to 23.
- Projected stationarity is 1e-10, and the written WOUT reproduces the native certificate.
- `eps_F` is bounded above by 2 by construction and saturates in vacuum; read the dimensional
  metrics with it.

**Stellarator** (finite-beta QA, prescribed toroidal current, no certificate yet).
`python examples/prescribed_current_polishing.py` takes about 90 s on an HPC node with an A100 (one
run; 14 s for the solve, 24 s for the polish).

<img src="docs/_static/figures/readme_polish_stellarator.webp" alt="Force over pressure gradient of the finite-beta QA stellarator before and after polishing">

- The RMS force relative to the pressure gradient falls 18× near the axis, 14× in the bulk and
  30× at the edge on a held-out grid.
- L-BFGS stops at |grad| = 2.0e-4 after 300 iterations: a forward result, not a converged one.

`vmex.core.strong_force.traced_lift` is the differentiable form of the lift, for force-balance
certificates inside gradient-based objectives.

See the [polishing reference](https://vmex.readthedocs.io/en/latest/explanation/high-order-force-balance.html)
and the [validation record](docs/explanation/validation.md).

## Comparison with MRX

`python examples/vmex_mrx_comparison.py` relaxes the 2.5 %
beta QA deck with [MRX](https://github.com/ToBlick/mrx), which does not assume nested surfaces,
starting from the VMEX ns = 65 field.

Install the MRX equilibrium solver from its source repository; the PyPI package with that name
is a different project. The example uses this revision:

```console
pip install "git+https://github.com/ToBlick/mrx@dd1942e9efae05c57d62c02dc3207f87f0704f18"
```

![VMEX flux surfaces and MRX Poincare sections, iota, toroidal current and pressure for the 2.5% beta QA deck](docs/_static/figures/readme_vmex_mrx_comparison.webp)

- Traced iota, enclosed current and pressure agree with VMEX.
- Near the axis VMEX iota still moves with ns: 0.188, 0.176, 0.166 at ρ = 0.1 for ns = 65, 129,
  257. These three values do not establish its continuum limit. A matched, independently
  converged DESC reference has not been established for this deck.
- MRX reconstructs pressure from its relaxed field rather than imposing VMEX's pressure profile.
  This is a consistency comparison from a shared initial field, not a matched-profile validation.

## Validation and speed

- **VMEC2000 parity.** CI solves six decks against stored VMEC2000 output and requires `wb` within
  `1e-7` relative, `iota` and `R`, `Z` harmonics on three surfaces within `1e-5`, and iteration
  counts within ±25%. On six decks never run before (ITER, W7-X, HSX, ARIES-CS, ESTELL,
  Nührenberg–Zille), the worst relative difference from VMEC2000 was `2.5e-10`, and the iteration
  counts were identical on five and one apart on the sixth
  ([performance records](docs/reference/performance.rst), VMEX 0.8.1).
- **Speed.** Run time depends on the problem, the software versions and the compilation cache;
  the [performance reference](https://vmex.readthedocs.io/en/latest/reference/performance.html#measuring-a-workload)
  holds the dated VMEC2000 comparison and how to measure a workload.
- **Derivatives.** CI compares adjoint gradients with central finite differences: four Solov'ev
  gradients to `1e-6` relative and a 3-D `li383` boundary gradient to `2e-4`. A warm
  residual-plus-Jacobian evaluation of a 48-parameter QA problem (6723 rows) takes 0.2 s on one
  A100 and 0.4 s on 16 host cores of the same HPC node (VMEX 0.16.0, median of three, warm points
  1e-5 apart); the first evaluation compiles, 24 s on the CPU and 51 s on the GPU with an empty compilation cache.
  Reverse and forward mode agree to `1e-9` and match Richardson-extrapolated finite differences
  within their uncertainty on tokamak, stellarator, free-boundary and mirror cases
  ([measured accuracy](https://vmex.readthedocs.io/en/latest/explanation/adjoint-gradients.html#measured-accuracy)).
- **Validation record.** The [validation record](docs/explanation/validation.md) lists every
  gate, tolerance and benchmark record, with the measured accuracy of each lane.

![Force-residual traces for VMEX, VMEC2000 and VMEC++](docs/_static/figures/readme_convergence.webp)

The NFP=4 QH deck at ns = 51 in all three codes, from a trace recorded in July 2026
(`python docs/_static/figures/sources/make_readme_figures.py --only convergence`).

### Against exact equilibria

Resolution studies and code comparisons cannot see an error that every resolution or every
VMEC-type code shares. [Landreman (2026)](https://arxiv.org/abs/2609.26742) found closed-form 3-D
equilibria with finite pressure and nested surfaces, and
[Issan et al. (2026)](https://arxiv.org/abs/2610.07304) broke their stellarator symmetry with one
parameter `tau`. [vmex-benchmark-analytical](https://github.com/rogeriojorge/vmex-benchmark-analytical)
scores VMEX, VMEC2000 and DESC against them.

![Exact boundaries, and VMEX current and flux-surface errors against the exact solution](docs/_static/figures/readme_exact_equilibria.webp)

- The exact solutions exposed two VMEX defects that resolution studies missed, both fixed: the
  field at the axis (#452) and refinement before derivatives (#453).
- At mid-radius the continuous field gives the current 23–450 times more accurately than the
  WOUT file.
- Without stellarator symmetry the full basis adds no error: `tau = 0` reproduces the symmetric
  solution to every digit.
- With `tau != 0` the `iota = 2` family is degenerate: VMEX converges to a neighbouring
  equilibrium that differs by 8e-4 at every resolution. See the
  [validation record](docs/explanation/validation.md#exact-equilibria).
- [Sengupta et al. (2026)](https://arxiv.org/abs/2610.28466) provide exact nonsymmetric vacuum
  fields with nested surfaces. From their boundary and flux alone, the bundled
  [checks](tests/test_exact_vacuum.py) recover the transform within 2e-4 (paraboloidal, and
  ellipsoidal without stellarator symmetry) for `ns = 65`, `mpol = 7`, `ntor = 14` over
  `0.2 < s < 0.9`.
- The sheared finite-pressure families remain a failed recovery benchmark for VMEX and VMEC2000;
  the exact-reference identities and the successful integer-family solves do not validate them.

## Performance and parallel execution

VMEX uses the hardware it finds: a CPU solve uses the cores of the process's allocation,
`solve_ensemble` spreads a scan over every local GPU, and finite-difference probes use every
available CPU. `vmex --doctor` prints what VMEX sees, in a form meant to be pasted into an issue.

![A 16-member scan on one GPU and on four, one solve against resolution on a GPU and its host CPU, and an exact Jacobian against finite differences](docs/_static/figures/readme_parallel_scaling.webp)

Measured on an HPC node with A100 GPUs, float64
(`python docs/_static/figures/sources/make_parallel_scaling_figure.py`). Scripts for each pattern are
in [`examples/parallel`](examples/parallel): CPU threads, a scan over the GPUs of a node, a Slurm task
farm over nodes, and an optimization with the exact Jacobian on the GPU; Slurm settings are in
[running on an HPC system](https://vmex.readthedocs.io/en/latest/howto/run-on-gpu.html#running-on-an-hpc-system).

VMEX chooses these for you; the device choices are printed once per process with the switch
that overrides them:

| Choice | Automatic | Override |
| --- | --- | --- |
| CPU or GPU, per solve stage | by surfaces and work ([the rule and its measurements](https://vmex.readthedocs.io/en/latest/howto/run-on-gpu.html#gpu-auto-rule)) | `device=`, `vmex --device` |
| A GPU that runs out of memory | the call reruns on the CPU with a warning | `device="gpu"` |
| Ensembles on a node with several GPUs | members dealt over the process's GPUs | `devices=[...]`, `device=` |
| XLA threads of a CPU solve | the CPUs of the allocation, at most 16 | `NPROC` |
| Compilation cache | on, in `$XDG_CACHE_HOME/vmex/jax_cache` | `VMEX_COMPILATION_CACHE_DIR` |

The other defaults for CPU, GPU and whole nodes are in
[what VMEX does automatically](https://vmex.readthedocs.io/en/latest/howto/run-on-gpu.html#gpu-auto-defaults).

## Running the examples

The examples live in the repository, not in the wheel. From a clone:

```console
git clone --filter=blob:none https://github.com/uwplasma/VMEX
cd VMEX
pip install -e ".[all]"
vmex examples/data/input.circular_tokamak --plot
python examples/take_fixed_boundary_gradients.py
```

| Application | Runnable starting point | Needs |
|---|---|---|
| Tokamak or stellarator equilibrium | `vmex examples/data/input.circular_tokamak --plot`; other decks in [examples/data](examples/data/) | core |
| QA, QH, QP or QI boundary design | [examples/optimization](examples/optimization/), including bootstrap, ballooning, Mercier and maximum-`J` variants | core |
| JAXopt and Optax drivers | `QI_optimization_jaxopt.py`, `QI_optimization_optax.py` | `vmex[optimizers]` |
| Asymmetric boundary design | [stellarator_asymmetry](examples/optimization/stellarator_asymmetry/) vacuum and finite-beta scripts | core |
| Single-stage plasma and coils | `single_stage_optimization_QA_QH_QI.py` (set `FAMILY`), `single_stage_free_boundary_optimization.py` | `vmex[coils]` |
| Fields inside and outside the plasma | `vmex_get_B_gradB.py`, `vmex_get_B_outside_plasma.py` | core; outside needs `vmex[coils,freeb]` |
| ESSOS coils and a free-boundary beta scan | `python examples/free_boundary_essos_coils.py` | `vmex[coils]` |
| Free boundary from an MGRID table | `python examples/free_boundary_mgrid.py` | core; first `python tools/fetch_assets.py --bundle reference-nc` |
| Field lines outside a finite-beta plasma | `python examples/vmex_fieldline_tracing_finite_beta.py` | `vmex[coils,freeb]` |
| Effective ripple | `python examples/epsilon_effective.py` | `vmex[neoclassical]` |
| Independent-case ensembles | `python examples/parallel/threaded_cpu_solve.py` | core |
| Open mirrors | `mirror/mirror_fixed_boundary_nonaxisymmetric.py`, `mirror/mirror_free_boundary_beta_scan.py`, `mirror/mirror_exterior_field.py` | core; the beta scan needs `vmex[coils]`; the exterior field needs `vmex[freeb]` |
| Research force-balance polishing | `python examples/force_balance_polishing.py` | core |

The optimization scripts set resolutions, weights and iteration budgets near the top; check them before a research run.
Coil examples need the versions in the [ESSOS guide](https://vmex.readthedocs.io/en/latest/howto/use-essos-fields-and-coils.html).
## Documentation, development and citation

Start with [your first equilibrium](https://vmex.readthedocs.io/en/latest/tutorials/first-equilibrium.html)
and [your first optimization](https://vmex.readthedocs.io/en/latest/tutorials/first-optimization.html),
then the [API](https://vmex.readthedocs.io/en/latest/reference/api/basic.html),
[VMEC compatibility](https://vmex.readthedocs.io/en/latest/reference/vmec2000-compatibility.html) and
[troubleshooting](https://vmex.readthedocs.io/en/latest/howto/troubleshoot.html) pages. For development,
`pip install -e ".[dev]"` and `python tools/preflight.py --static`. Report issues with the input deck
and `vmex --doctor` output. See the [license](LICENSE) and the [archived plan](https://github.com/uwplasma/VMEX/blob/35a5158f47bfb9d17bd4092ff518facda54cb0af/plan.md).
If you use VMEX, please cite [Single-Shot Single-Stage Stellarators](https://arxiv.org/abs/2611.29090) (P. F. Gil, L. Fu, R. Jorge and A. A. Kaptanoglu, arXiv:2611.29090, 2026) and this repository; BibTeX entries are on the [references page](https://vmex.readthedocs.io/en/latest/project/references.html) and in [CITATION.cff](CITATION.cff).
