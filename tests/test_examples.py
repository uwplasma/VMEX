"""Run the documented examples at reduced, deterministic CI budgets.

Every test sets ``VMEX_EXAMPLES_CI=1`` and requires a clean exit, physics
progress where applicable, and the documented output artifacts.  Most scripts
read the variable to shrink their work; a few have no smoke path and run as
shipped, among them ``vmex_get_B_gradB.py`` and ``vmex_get_B_outside_plasma.py``,
whose cost is XLA compilation that a coarser equilibrium does not reduce.
Commented optional objective terms are exercised by their physics/AD unit tests;
this module keeps their example wiring explicit.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("netCDF4")

REPO = Path(__file__).resolve().parents[1]
EXAMPLES = REPO / "examples"
DATA_DIR = EXAMPLES / "data"

_COST_RE = re.compile(r"^\s*\d+\s+\d+\s+([0-9.eE+-]+)", re.MULTILINE)
_SCALAR_COST_RE = re.compile(
    r"optimizer scalar cost:\s*([0-9.eE+-]+)\s*->\s*([0-9.eE+-]+)")

ESSOS_COIL_EXAMPLES = (
    EXAMPLES / "take_free_boundary_gradients.py",
    EXAMPLES / "vmex_fixed_free_boundary_comparison.py",
    EXAMPLES / "vmex_get_B_outside_plasma.py",
    EXAMPLES / "vmex_fieldline_tracing_vacuum.py",
    EXAMPLES / "vmex_fieldline_tracing_finite_beta.py",
    EXAMPLES / "optimization" / "single_stage_optimization.py",
    EXAMPLES / "optimization" / "single_stage_optimization_augmented_lagrangian.py",
    EXAMPLES / "optimization" / "single_stage_optimization_least_squares.py",
    EXAMPLES / "optimization" / "single_stage_optimization_QA_QH_QI.py",
    EXAMPLES / "optimization" / "single_stage_optimization_finite_beta.py",
    EXAMPLES / "optimization" / "single_stage_free_boundary_optimization.py",
    EXAMPLES / "optimization" / "single_stage_free_boundary_optimization_finite_beta.py",
    EXAMPLES / "optimization" / "QA_optimization_alpha_losses.py",
)


ON_MACMINI = pytest.mark.skipif(os.environ.get("RUNNER_NAME") == "macmini",
                                reason="seed equilibrium does not converge on the macmini runner")


def test_released_essos_reads_bundled_coil_fixtures() -> None:
    """The compact coil files load through ``Coils.from_json`` of released ESSOS."""
    from essos.coils import Coils

    for path in sorted(DATA_DIR.glob("ESSOS_biot_savart_*.json")):
        coils = Coils.from_json(str(path))
        assert np.all(np.isfinite(np.asarray(coils.gamma)))
        assert np.all(np.isfinite(np.asarray(coils.currents)))


def test_coil_examples_need_only_the_pinned_essos_release() -> None:
    """Coil examples use the released ESSOS installed by VMEX."""
    from importlib.metadata import version

    from packaging.version import Version

    from vmex._compat import floor

    for script in ESSOS_COIL_EXAMPLES:
        text = script.read_text()
        assert "git+https://github.com/uwplasma/ESSOS" not in text, script.name

    assert Version(version("essos")) >= Version(floor("essos")), version("essos")
    from essos.coils import Coils
    from essos.dynamics import LevelsetStoppingCriterion, trace_field_lines
    from essos.objective_functions import (
        loss_coil_separation,
        loss_coil_surface_distance,
    )
    from essos.surfaces import surfacerzfourier_from_boundary

    del (LevelsetStoppingCriterion, trace_field_lines,
         loss_coil_separation, loss_coil_surface_distance,
         surfacerzfourier_from_boundary)
    for name in ("from_json", "with_dofs", "dof_names"):
        assert hasattr(Coils, name), name


#: Shipped examples that no test RUNS, each with the reason it is exempt.
#: The QH, QI and QP entries drive the same code as a tested QA sibling on a
#: different symmetry class, so the driver is covered and only the deck is not.
#: Keeping the list explicit is what makes the gap reviewable: a new example
#: that nothing runs fails the guard below until it is either run or listed
#: here on purpose.  ``EXECUTED_EXAMPLES`` is the other half of the partition;
#: between them they must name every shipped example exactly once.
UNTESTED_EXAMPLES = {
    "examples/near_axis_initial_guess.py": "requires optional qsc or qicna; checked separately with both packages",
    "examples/drift_surfaces.py": "drives drift_surfaces_from_boozer, which has its own unit tests",
    "examples/optimization/single_stage_optimization_pwO.py": "requires the full vacuum optimization; joint numerical/physics validation is separate",
    "examples/mirror/pleiades_mirror_reference.py": "needs an external Pleiades checkout",
    "examples/mirror/stellarator_mirror_hybrid.py": "mirror hybrid, covered by tests/mirror",
        "examples/plot_optimized_families.py": "plots families produced by the tested optimization examples",
}


#: Shipped examples that a test in this module actually executes.  This is a
#: declaration, not a search: ``_run_example`` refuses to run a script that is
#: not listed, and the guard below requires this set and ``UNTESTED_EXAMPLES``
#: to partition the shipped examples exactly.
#:
#: The previous guard searched the test sources for each example's *basename*,
#: which silently accepted any example whose name another file shares.  That
#: masked all four ``optimization/stellarator_asymmetry`` vacuum scripts behind
#: their symmetric namesakes: none of them had ever run, and
#: ``QH_optimization.py`` exited non-zero when it finally did.
EXECUTED_EXAMPLES = {
    "examples/bootstrap_kinetic_fixed_boundary.py",
    "examples/machine_learning/database_optimization.py",
    "examples/machine_learning/differentiable_optimization.py",
    "examples/epsilon_effective.py",
    "examples/finite_beta_scan.py",
    "examples/fixed_boundary_run.py",
    "examples/force_balance_polishing.py",
    "examples/prescribed_current_polishing.py",
    "examples/free_boundary_beta_scan.py",
    "examples/free_boundary_essos_coils.py",
    "examples/free_boundary_mgrid.py",
    "examples/free_boundary_phiedge.py",
    "examples/free_boundary_position_control.py",
    "examples/free_boundary_relax_constraint.py",
    "examples/free_boundary_tokamak_pf_response.py",
    "examples/hot_restart_scan.py",
    "examples/nearax_to_vmex_optimization.py",
    "examples/mirror/mirror_fixed_boundary_axisymmetric.py",
    "examples/mirror/mirror_fixed_boundary_nonaxisymmetric.py",
    "examples/mirror/mirror_exterior_field.py",
    "examples/mirror/mirror_free_boundary_beta_scan.py",
    "examples/mirror/qi_mirror_hybrid_fourier_vs_bspline.py",
    "examples/optimization/QA_maxJ_continuation.py",
    "examples/optimization/drift_surfaces_optimization.py",
    "examples/optimization/QA_optimization.py",
    "examples/optimization/QP_optimization_scipy.py",
    "examples/optimization/QP_optimization_finite_beta_scalar.py",
    "examples/optimization/QP_optimization_scalar.py",
    "examples/optimization/QI_optimization_finite_beta_scalar.py",
    "examples/optimization/QI_optimization_scalar.py",
    "examples/optimization/QH_optimization_finite_beta_scalar.py",
    "examples/optimization/QH_optimization_scalar.py",
    "examples/optimization/QA_optimization_global.py",
    "examples/optimization/QA_optimization_DMerc_vacuum.py",
    "examples/optimization/QA_optimization_alpha_losses.py",
    "examples/optimization/QA_optimization_ballooning.py",
    "examples/optimization/QA_optimization_bootstrap.py",
    "examples/optimization/QA_optimization_low_bootstrap.py",
    "examples/optimization/QA_optimization_finite_beta.py",
    "examples/optimization/QA_optimization_finite_beta_scalar.py",
    "examples/optimization/QA_optimization_scalar.py",
    "examples/optimization/QA_optimization_scipy.py",
    "examples/optimization/QA_optimization_turbulence_linear.py",
    "examples/optimization/QA_optimization_turbulence_nonlinear.py",
    "examples/optimization/QA_optimization_turbulence_quasilinear.py",
    "examples/optimization/QH_optimization.py",
    "examples/optimization/QH_optimization_bootstrap.py",
    "examples/optimization/QI_maxJ_continuation.py",
    "examples/optimization/QI_optimization.py",
    "examples/optimization/pwO_optimization.py",
    "examples/optimization/pwO_optimization_finite_beta.py",
    "examples/optimization/QI_optimization_bootstrap.py",
    "examples/optimization/QI_optimization_bootstrap_dkx.py",
    "examples/optimization/QI_optimization_bootstrap_er.py",
    "examples/optimization/QI_optimization_jaxopt.py",
    "examples/optimization/QI_optimization_optax.py",
    "examples/optimization/QI_optimization_scipy.py",
    "examples/optimization/QP_optimization.py",
    "examples/optimization/omnigenity_epsilon_gammac_maxj.py",
    "examples/optimization/optimize_bootstrap_current.py",
    "examples/optimization/single_stage_free_boundary_optimization.py",
    "examples/optimization/single_stage_free_boundary_optimization_finite_beta.py",
    "examples/optimization/single_stage_optimization.py",
    "examples/optimization/single_stage_optimization_augmented_lagrangian.py",
    "examples/optimization/single_stage_optimization_finite_beta.py",
    "examples/optimization/single_stage_optimization_least_squares.py",
    "examples/optimization/single_stage_optimization_QA_QH_QI.py",
    "examples/optimization/stellarator_asymmetry/QA_optimization.py",
    "examples/optimization/stellarator_asymmetry/QP_optimization_finite_beta.py",
    "examples/optimization/stellarator_asymmetry/QI_optimization_finite_beta.py",
    "examples/optimization/stellarator_asymmetry/QH_optimization_finite_beta.py",
    "examples/optimization/stellarator_asymmetry/QA_optimization_finite_beta.py",
    "examples/optimization/stellarator_asymmetry/QH_optimization.py",
    "examples/optimization/stellarator_asymmetry/QI_optimization.py",
    "examples/optimization/stellarator_asymmetry/QP_optimization.py",
    "examples/parallel/gpu_jacobian_optimization.py",
    "examples/parallel/multi_gpu_scan.py",
    "examples/parallel/slurm_task_farm.py",
    "examples/parallel/threaded_cpu_solve.py",
    "examples/plot_and_boozer.py",
    "examples/profiles_power_and_spline.py",
    "examples/run_from_json.py",
    "examples/take_fixed_boundary_gradients.py",
    "examples/take_free_boundary_gradients.py",
    "examples/vmex_essos_workflow.py",
    "examples/vmex_fieldline_tracing_finite_beta.py",
    "examples/vmex_fieldline_tracing_vacuum.py",
    "examples/vmex_fixed_free_boundary_comparison.py",
    "examples/vmex_get_B_gradB.py",
    "examples/vmex_get_B_outside_plasma.py",
    "examples/vmex_essos_tracing_to_wall.py",
    "examples/vmex_mrx_comparison.py",
}


def _shipped_examples() -> list[Path]:
    return sorted(p for p in EXAMPLES.rglob("*.py") if not p.name.startswith("_"))


def test_every_example_parses() -> None:
    """Every shipped example compiles.

    Cheap, and it catches the class of damage an edit across many examples can
    do -- a removed import guard, a stranded ``except`` -- without running any
    of them.
    """
    for script in _shipped_examples():
        try:
            ast.parse(script.read_text(), filename=str(script))
        except SyntaxError as error:  # pragma: no cover - the failure is the point
            raise AssertionError(f"{script.relative_to(REPO)}: {error}") from error


#: Optimization examples whose output names are fixed by a plotted summary pair
#: rather than an ``OUTPUT_NAME`` global.
_NO_OUTPUT_NAME = {
    "single_stage_free_boundary_optimization.py",
    "single_stage_free_boundary_optimization_finite_beta.py",
    "single_stage_optimization.py",
    "single_stage_optimization_augmented_lagrangian.py",
    "single_stage_optimization_finite_beta.py",
    "single_stage_optimization_least_squares.py",
    "single_stage_optimization_pwO.py",
}


def test_examples_follow_the_flat_template() -> None:
    """Examples are flat scripts: no argparse, no ``__main__``, one smoke switch.

    They write into the working directory, never into the tracked docs figures.

    Optimization examples also name their outputs from one top-of-script
    ``OUTPUT_NAME`` and read ``VMEX_EXAMPLES_CI`` through ``ci_smoke`` so the
    smoke budget has a single, visible place.
    """
    problems = {}
    for script in _shipped_examples():
        tree = ast.parse(script.read_text())
        found = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] + [getattr(node, "module", None) or ""]
                if any(n.split(".")[0] == "argparse" for n in names):
                    found.append("imports argparse")
            if (isinstance(node, ast.Compare) and isinstance(node.left, ast.Name)
                    and node.left.id == "__name__"):
                found.append("has a __main__ guard")
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and (
                    node.value == "_static" or ("_static/" in node.value and " " not in node.value)):
                found.append("writes into docs/_static")
        if "optimization" in script.parts:
            assigned = {t.id for n in tree.body if isinstance(n, ast.Assign)
                        for t in n.targets if isinstance(t, ast.Name)}
            if "ci_smoke" not in assigned:
                found.append("does not define ci_smoke")
            if script.name not in _NO_OUTPUT_NAME and "OUTPUT_NAME" not in assigned:
                found.append("does not define OUTPUT_NAME")
        if found:
            problems[str(script.relative_to(REPO))] = sorted(set(found))
    assert not problems, problems


def _smoke_block_clobbers(tree: ast.Module) -> list[str]:
    """Values a ``ci_smoke`` block sets that a later statement discards.

    Two shapes count.  ``X = replace(X, kw=...)`` inside the block followed by
    an unconditional ``X = replace(X, kw=...)`` re-supplying the same keyword,
    and a smoke-assigned name rebound later by an expression that never reads
    it.  A later ``replace`` naming *other* keywords carries the smoke value
    forward and is correct, so it is not reported.
    """
    def assigned(node):
        names = []
        for target in node.targets:
            if isinstance(target, ast.Name):
                names.append(target.id)
            elif isinstance(target, ast.Tuple):
                names += [e.id for e in target.elts if isinstance(e, ast.Name)]
        return names

    def replace_keywords(node):
        value = node.value
        if not isinstance(value, ast.Call):
            return set()
        function = value.func
        name = (function.attr if isinstance(function, ast.Attribute)
                else getattr(function, "id", ""))
        if name != "replace":
            return set()
        return {k.arg for k in value.keywords if k.arg}

    smoke_names: dict[str, int] = {}
    smoke_keywords: dict[tuple[str, str], int] = {}
    problems: list[str] = []
    for node in tree.body:
        if (isinstance(node, ast.If) and isinstance(node.test, ast.Name)
                and node.test.id in ("ci_smoke", "CI", "ci")):
            for inner in ast.walk(node):
                if isinstance(inner, ast.Assign):
                    keywords = replace_keywords(inner)
                    for name in assigned(inner):
                        smoke_names.setdefault(name, inner.lineno)
                        for keyword in keywords:
                            smoke_keywords.setdefault((name, keyword), inner.lineno)
            continue
        if not isinstance(node, ast.Assign):
            continue
        keywords = replace_keywords(node)
        for name in assigned(node):
            for keyword in keywords:
                if (name, keyword) in smoke_keywords:
                    problems.append(
                        f"line {smoke_keywords[(name, keyword)]} sets {name}.{keyword} "
                        f"under the smoke switch; line {node.lineno} supplies it again")
            reads = any(isinstance(n, ast.Name) and n.id == name
                        and isinstance(n.ctx, ast.Load)
                        for n in ast.walk(node.value))
            if name in smoke_names and not reads:
                problems.append(
                    f"line {smoke_names[name]} sets {name} under the smoke switch; "
                    f"line {node.lineno} rebuilds it without reading it")
    return problems


def test_smoke_budgets_are_not_silently_discarded() -> None:
    """A ``ci_smoke`` block must not be undone by a later unconditional line.

    ``stellarator_asymmetry/QA_optimization.py`` and ``QH_optimization.py``
    both reduced the radial grid under the switch and then overwrote
    ``ns_array``/``ftol_array``/``niter_array`` three statements later, so the
    smoke budget never applied.  Every trial hit the iteration cap, its
    residual came back non-finite, and least squares stopped at iteration 0 on
    the 1e6 sentinel while reporting ``gtol`` success -- QH then exited 1 in
    ``monitor.plot``.  The failure is invisible in review and silent at run
    time, so it is worth a parser.
    """
    problems = {}
    for script in _shipped_examples():
        found = _smoke_block_clobbers(ast.parse(script.read_text()))
        if found:
            problems[str(script.relative_to(REPO))] = found
    assert not problems, problems


def test_every_example_is_run_or_listed_as_untested() -> None:
    """Every shipped example is either run by a test or listed as exempt.

    The two sets must partition the shipped examples.  Matching on basenames
    is what let four never-run examples pass as covered, so this compares
    whole repository-relative paths and requires the sets to be disjoint.
    """
    shipped = {str(script.relative_to(REPO)) for script in _shipped_examples()}
    listed = set(UNTESTED_EXAMPLES)
    assert not (EXECUTED_EXAMPLES & listed), {
        "both run and listed as untested": sorted(EXECUTED_EXAMPLES & listed)}
    assert shipped == EXECUTED_EXAMPLES | listed, {
        "shipped but neither run nor listed": sorted(shipped - EXECUTED_EXAMPLES - listed),
        "named but not shipped": sorted((EXECUTED_EXAMPLES | listed) - shipped),
    }


def _run_example(script: Path, cwd: Path, timeout: int = 2400,
                 args: tuple[str, ...] = (), **extra_env: str) -> str:
    if script.is_relative_to(EXAMPLES):
        # Keeps EXECUTED_EXAMPLES honest from the other side: a new test that
        # runs an example fails here until the example is declared.
        assert str(script.relative_to(REPO)) in EXECUTED_EXAMPLES, (
            f"{script.relative_to(REPO)} is run by a test but is not listed in "
            "EXECUTED_EXAMPLES")
    env = dict(os.environ, **{"VMEX_EXAMPLES_CI": "1", **extra_env})
    env.pop("JAX_DISABLE_JIT", None)
    proc = subprocess.run(
        [sys.executable, str(script), *args], cwd=cwd, env=env,
        capture_output=True, text=True, timeout=timeout,
    )
    assert proc.returncode == 0, (
        f"{script.name} failed (rc={proc.returncode})\n"
        f"--- stdout tail ---\n{proc.stdout[-4000:]}\n"
        f"--- stderr tail ---\n{proc.stderr[-4000:]}")
    return proc.stdout


def _assert_cost_decreased(stdout: str, name: str) -> None:
    costs = [float(c) for c in _COST_RE.findall(stdout)]
    if len(costs) < 2:
        scalar_costs = _SCALAR_COST_RE.search(stdout)
        costs = [] if scalar_costs is None else [
            float(scalar_costs.group(1)), float(scalar_costs.group(2))]
    assert len(costs) >= 2, f"{name}: expected optimizer cost evidence, got {costs}"
    assert min(costs) < costs[0], (
        f"{name}: optimizer cost did not decrease: first {costs[0]:.6e}, "
        f"best {min(costs):.6e}")


def test_fixed_boundary_run(tmp_path):
    out = _run_example(EXAMPLES / "fixed_boundary_run.py", tmp_path, timeout=900)
    assert "converged = True" in out
    outdir = tmp_path / "output_fixed_boundary_run"
    assert (outdir / "wout_li383_low_res.nc").exists()
    assert (outdir / "li383_low_res_summary.png").exists()


def test_plot_and_boozer(tmp_path):
    out = _run_example(EXAMPLES / "plot_and_boozer.py", tmp_path, timeout=900)
    assert "converged = True" in out
    outdir = tmp_path / "output_plot_and_boozer"
    assert (outdir / "wout_li383_low_res.nc").exists()
    # every plot_wout figure kind is written unconditionally
    for suffix in (
        "summary", "surfaces", "modB", "stability", "boundary3d",
    ):
        assert (outdir / f"li383_low_res_{suffix}.png").exists()


def test_profiles_power_and_spline(tmp_path):
    out = _run_example(EXAMPLES / "profiles_power_and_spline.py", tmp_path, timeout=900)
    # both profile representations converge to the same equilibrium
    assert out.count("converged=True") == 2
    match = re.search(r"\|d aspect\| = ([0-9.eE+-]+)", out)
    assert match is not None and float(match.group(1)) < 1e-3


def test_run_from_json(tmp_path):
    out = _run_example(EXAMPLES / "run_from_json.py", tmp_path, timeout=900)
    match = re.search(r"\|diff\|=([0-9.eE+-]+)", out)
    assert match is not None and float(match.group(1)) < 1e-6
    assert (tmp_path / "output_run_from_json" / "circular_tokamak.json").exists()
    assert (tmp_path / "output_run_from_json" / "wout_circular_tokamak.nc").exists()


def test_epsilon_effective_example_uses_the_traceable_state_route() -> None:
    """The example is a radial profile from the solver state, not a wout round trip."""
    source = (EXAMPLES / "epsilon_effective.py").read_text()
    assert "epsilon_effective_3_2_from_state" in source
    assert "input.LandremanPaul2021_QA_lowres" in source
    assert "SURFACES = np.linspace(0.15, 0.95, 5)" in source


def test_epsilon_effective_example(tmp_path):
    neo = pytest.importorskip("neo_jax")
    if not hasattr(neo, "effective_ripple_3_2"):
        pytest.skip("the effective ripple needs neo-jax >= 1.3.0")
    out = _run_example(EXAMPLES / "epsilon_effective.py", tmp_path, timeout=600)
    values = re.search(r"epsilon_eff\^\(3/2\) = \[(.+?)\]", out, re.S)
    assert values is not None, out
    profile = np.array([float(v) for v in values.group(1).split()])
    assert profile.size == 5 and np.all(np.isfinite(profile))
    # a QA ripple is small but nonzero (about 1e-8) and not monotonic in s
    assert np.all(profile > 0) and np.all(profile < 1e-6), profile
    assert (tmp_path / "epsilon_effective.png").stat().st_size > 10_000


def test_force_balance_polishing_example_refuses_an_uncertified_export() -> None:
    """The polish is only evidence if the example stops when it fails.

    ``solve_file`` returns a polished state whenever the deck asks for one;
    the certificate is the ``polish_report``. Exporting the dense-mesh WOUT
    without checking ``converged`` would ship an uncertified equilibrium as
    if it were polished, so keep both guards explicit.
    """
    source = (EXAMPLES / "force_balance_polishing.py").read_text()
    assert "polish=True" in source
    assert "result.polished_state is None or result.polish_report is None" in source
    assert "if not report.converged:" in source
    for field in ("initial_normalized_l2", "final_normalized_l2",
                  "nonlinear_iterations", "termination_reason"):
        assert field in source


@pytest.mark.full  # nightly: discrete solve + prescribed-current polish
def test_prescribed_current_polishing_example(tmp_path):
    out = _run_example(EXAMPLES / "prescribed_current_polishing.py", tmp_path, timeout=600)
    assert "Forward result only" in out
    for label in ("axis", "bulk", "edge"):
        match = re.search(label + r" force/pressure-gradient RMS: ([0-9.eE+-]+) -> ([0-9.eE+-]+)", out)
        assert match and np.isfinite([float(v) for v in match.groups()]).all(), out


@pytest.mark.full  # nightly: ordinary solve + native strong-force polish (~3 min)
def test_force_balance_polishing_example(tmp_path):
    out = _run_example(EXAMPLES / "force_balance_polishing.py", tmp_path, timeout=1200)
    assert "POLISH CERTIFIED" in out
    assert "independent strong-force certificate over s in [0.10, 0.99]:" in out
    for label in ("eps_F volume L2 (<= 2 by construction)", "<|F|> [N m^-3]",
                  "<|F|>/<|grad(B^2/2mu0)|>"):
        certificate = re.search(
            re.escape(label) + r"\s+([0-9.eE+-]+) -> ([0-9.eE+-]+)", out)
        assert certificate is not None, out
        initial, final = (float(g) for g in certificate.groups())
        assert np.isfinite([initial, final]).all() and 0 <= final < initial, (
            f"the polish must lower the reported {label}: {out}")
    outdir = tmp_path / "output_force_balance_polishing"
    for name in ("wout_shaped_tokamak_before_polish.nc",
                 "wout_shaped_tokamak_pressure.nc"):
        assert (outdir / name).exists()
    # the fair comparison: both files on one mesh, certified the same way; the
    # near-axis error is where the polish gain lives
    assert re.search(r"both WOUT files on ns = \d+, read back and certified the same way", out), out
    near_axis = re.search(r"rho < 0\.2\s+\[N m\^-3\]\s+([0-9.eE+-]+) => ([0-9.eE+-]+)", out)
    assert near_axis is not None, out
    initial, final = (float(g) for g in near_axis.groups())
    assert final < 0.1 * initial, out
    assert (outdir / "readme_polish_before_after.webp").stat().st_size > 10_000


def test_hot_restart_scan(tmp_path):
    out = _run_example(EXAMPLES / "hot_restart_scan.py", tmp_path, timeout=900)
    base = re.search(r"cold base solve:\s*(\d+) iters", out)
    warm = [int(m) for m in re.findall(r"^\s*[0-9.]+\s+(\d+)\s+[0-9.]+\s+warm", out, re.M)]
    assert base is not None and int(base.group(1)) > 10, "base should need many iters"
    assert len(warm) == 5 and max(warm) <= 5, f"warm restarts should be cheap: {warm}"


def test_threaded_cpu_solve(tmp_path):
    out = _run_example(EXAMPLES / "parallel" / "threaded_cpu_solve.py", tmp_path, timeout=900)
    assert "all converged True" in out and "first member identical to the single solve: True" in out


@pytest.mark.full  # nightly: about 3 min together; GPU paths are checked on GPU hosts
@pytest.mark.parametrize("script, expected", [
    ("multi_gpu_scan", "stacked R_cos: ("),
    ("slurm_task_farm", "saved output_task_farm/task_farm_rank0000.npz"),
    ("gpu_jacobian_optimization", "relative difference of the two cost gradients"),
])
def test_parallel_examples(tmp_path, script, expected):
    out = _run_example(EXAMPLES / "parallel" / f"{script}.py", tmp_path, timeout=900,
                       VMEX_COMPILATION_CACHE_DIR=str(tmp_path / "cache"))
    assert expected in out
    if script == "gpu_jacobian_optimization":
        # exact against central differences at the default step: agree to a few digits
        assert float(re.search(r"cost gradients: ([0-9.e+-]+)", out).group(1)) < 1e-2


@pytest.mark.full  # nightly: free-bdy NESTOR solve ~10s; parity already covered in shard-a
def test_free_boundary_mgrid(tmp_path):
    out = _run_example(EXAMPLES / "free_boundary_mgrid.py", tmp_path, timeout=900)
    assert "converged = True" in out
    assert (tmp_path / "output_free_boundary_mgrid" / "wout_cth_like_free_bdy.nc").exists()


@pytest.mark.full  # nightly: ~1 min (2 adjoint grads + 4 FD solves, subprocess cold-start)
def test_take_fixed_boundary_gradients(tmp_path):
    """Both implicit-adjoint gradients agree with central finite differences.

    Unlike the free boundary, a fixed-boundary re-solve follows the same path,
    so the difference quotient is a usable reference for the boundary
    coefficient and for phiedge alike.
    """
    out = _run_example(EXAMPLES / "take_fixed_boundary_gradients.py", tmp_path,
                       timeout=900)
    rels = [float(m) for m in re.findall(r"rel=([0-9.eE+-]+)", out)]
    assert len(rels) == 2, f"expected two AD-vs-FD checks, got {rels}"
    assert max(rels) < 1e-4, f"adjoint gradient disagrees with FD: rel={rels}"


@pytest.mark.full  # one free solve and both adjoint solvers
def test_take_free_boundary_gradients(tmp_path):
    pytest.importorskip("essos")
    out = _run_example(EXAMPLES / "take_free_boundary_gradients.py", tmp_path, timeout=900)
    # The certificate is the two independent adjoint solvers agreeing.  Both
    # linearize the Newton-anchored coupled root, so they agree to 1.1e-11 at
    # the smoke settings and 3.5e-10 at the shipped ones; before the anchor
    # the smoke settings (ftol 1e-7) left them 1.6e-02 apart.
    match = re.search(r"they differ by ([0-9.eE+-]+)", out)
    assert match is not None and float(match.group(1)) < 1.0e-8


@pytest.mark.full  # independent finite-beta free solve, inner fixed solve, and VC field
def test_fixed_free_boundary_comparison(tmp_path):
    pytest.importorskip("essos")
    pytest.importorskip("virtual_casing_jax")
    out = _run_example(
        EXAMPLES / "vmex_fixed_free_boundary_comparison.py", tmp_path,
        timeout=900)
    field = re.search(r"Outer-region pointwise error: median=([0-9.eE+-]+)", out)
    surfaces = re.search(r"Common-surface RMS errors \[m\] = \[([^]]+)\]", out)
    # The 2.625%-beta production case gives a measurable outer-region
    # difference while retaining a converged common inner half-volume.
    assert field is not None and 3.0e-2 < float(field.group(1)) < 2.5e-1
    assert surfaces is not None and np.max(np.fromstring(surfaces.group(1), sep=" ")) < 1.5e-2
    assert (tmp_path / "vmex_fixed_free_boundary_comparison.png").stat().st_size > 10_000


def test_free_boundary_single_stage_examples_show_explicit_optimizer_contract():
    """The examples expose the solve, AD, and SciPy directly, from a checked seed."""
    fixed = (EXAMPLES / "optimization" / "single_stage_optimization.py").read_text()
    for name in ("single_stage_free_boundary_optimization.py",
                 "single_stage_free_boundary_optimization_finite_beta.py"):
        text = (EXAMPLES / "optimization" / name).read_text()
        assert "solve_free_boundary_implicit_status" in text
        assert "jax.value_and_grad" in text
        assert "FunctionProblem.from_functions" in text
        assert "minimize(free_problem.value_and_grad" in text
        assert "pack_boundary" not in text
        assert "mgrid file" in text
        # Coils fitted to the fixed-boundary seed, then checked by a free solve,
        # rather than assumed to confine it.
        assert "coil_fit = minimize(" in text and "toroidal_flux" in text
        assert "do not hold a converged free boundary" in text
        # The same problem as the fixed-boundary example, value for value.
        for name_ in ("NFP", "SEED_MINOR_RADIUS", "SEED_ELLIPSE", "IOTA_FLOOR", "ASPECT_LIMIT",
                      "COIL_SURFACE_DISTANCE_LIMIT", "COIL_DISTANCE_LIMIT", "CURVATURE_LIMIT",
                      "IOTA_CONSTRAINT", "ASPECT_CONSTRAINT", "NORMAL_FIELD_CONSTRAINT",
                      "CURVATURE_OBJECTIVE_LIMIT", "COIL_DISTANCE_CONSTRAINT",
                      "COIL_SURFACE_DISTANCE_CONSTRAINT", "N_COILS", "COIL_ORDER",
                      "COIL_MAJOR_RADIUS", "COIL_MINOR_RADIUS", "COIL_CURRENT", "N_SEGMENTS",
                      "LENGTH_TARGET", "LENGTH_WEIGHT", "CURVATURE_WEIGHT",
                      "COIL_DISTANCE_WEIGHT", "COIL_SURFACE_DISTANCE_WEIGHT",
                      "CONSTRAINT_WEIGHT", "PARAMETER_BOUND", "COIL_FIT_MAXITER"):
            line = re.search(rf"^{name_} = .*$", fixed, re.M)
            assert line is not None and re.search(
                rf"^{re.escape(line.group(0))}", text, re.M), (name, name_)


def test_global_optimization_example_exposes_optimizer_contract():
    """The global example keeps SciPy, exact gradients, and local polish visible."""
    text = (EXAMPLES / "optimization" / "QA_optimization_global.py").read_text()
    assert "basinhopping(value_and_gradient" in text
    assert 'method="L-BFGS-B"' in text and '"method": short_lbfgsb' in text
    assert "least_squares(problem.residual" in text
    assert "ess_alpha=ESS_ALPHA" in text


def test_qa_optimization_keeps_explicit_least_squares_lane():
    """The canonical QA example keeps its residual/Jacobian tutorial."""
    text = (EXAMPLES / "optimization" / "QA_optimization.py").read_text()
    assert "VmecProblem.from_tuples" in text
    assert "compile_residual_and_jacobian" in text
    assert "least_squares(" in text
    assert "VmecProblem.from_loss" not in text
    assert "ess_alpha=ESS_ALPHA" in text


@pytest.mark.parametrize("case", ["QA", "QH", "QP", "QI"])
@pytest.mark.parametrize("finite_beta", [False, True])
def test_scalar_optimization_examples_expose_one_adjoint_lane(case, finite_beta):
    """All eight scalar examples keep the one-adjoint lane visible in the file.

    They used to import ``run_scalar_stage`` from ``_scalar_driver.py``, so the
    part that did the optimizing lived in a second file.  It is inlined now:
    each script is readable end to end, and these assertions are what keep the
    lane explicit rather than drifting back behind a helper.
    """
    suffix = "_finite_beta_scalar" if finite_beta else "_scalar"
    text = (EXAMPLES / "optimization" / f"{case}_optimization{suffix}.py").read_text()
    assert "_scalar_driver" not in text
    assert "objective_terms" in text
    # polishing is axisymmetric-only; these non-axisymmetric scripts must not offer it
    assert "POLISH_FORCE_BALANCE" not in text
    # one stem drives input., wout_ and the monitor files
    assert f'OUTPUT_NAME = "{case}_' in text
    assert 'to_indata(f"input.{OUTPUT_NAME}")' in text
    assert 'write_wout(f"wout_{OUTPUT_NAME}.nc"' in text
    # the scalar lane itself: one aggregate loss, differentiated once per step
    assert "VmecProblem.from_loss" in text
    assert "residuals_from_tuples" in text
    assert "0.5 * jnp.vdot(rows, rows)" in text
    assert "compile_value_and_gradient" in text
    assert 'method="L-BFGS-B"' in text
    if finite_beta:
        _assert_beta_from_toroidal_flux(text)
        assert "opt.mercier_stability_residual" in text
        assert "opt.glasser_stability_residual" in text
    else:
        assert "TARGET_BETA" not in text


def _assert_beta_from_toroidal_flux(text: str) -> None:
    """Beta is set once through PHIEDGE, never by recalibrating the pressure.

    A pressure calibrated at the seed's own aspect ratio contradicts the
    aspect-ratio target (at fixed flux beta scales as the aspect ratio to the
    power -4), and a per-stage recalibration loop hides that by moving the
    pressure under the optimizer.
    """
    assert "TARGET_BETA" in text
    assert "PRES_SCALE = " in text
    assert "closed_form_phiedge = np.pi * minor_radius**2" in text
    assert "phiedge=closed_form_phiedge * np.sqrt(" in text
    assert "input_minor_radius(" in text
    assert "pres_scale=inp.pres_scale" not in text  # no pressure rescaling
    assert "calibration =" not in text and "def calibrate" not in text
    assert "(opt.volume_average_beta, TARGET_BETA, " in text


def test_qa_finite_beta_least_squares_example_sets_beta_through_phiedge():
    text = (EXAMPLES / "optimization" / "QA_optimization_finite_beta.py").read_text()
    _assert_beta_from_toroidal_flux(text)
    assert "opt.mercier_stability_residual" in text
    assert "opt.glasser_stability_residual" in text
    assert "VmecProblem.from_tuples" in text
    assert "least_squares(" in text


def test_finite_beta_least_squares_example_exposes_the_row_toggles():
    """One script serves QA, QH and QP; the well and stability rows are switches."""
    text = (EXAMPLES / "optimization" / "QA_optimization_finite_beta.py").read_text()
    _assert_beta_from_toroidal_flux(text)
    for family in ("QA", "QH", "QP"):
        assert f'FAMILY == "{family}"' in text
    assert "USE_WELL = " in text and "USE_MERCIER = " in text
    assert "opt.magnetic_well, opt.at_" in text and "opt.min_abs_iota, opt.at_" in text
    assert "opt.mercier_stability_residual" in text and "opt.glasser_stability_residual" in text
    scales = [float(v) for v in re.search(r"STABILITY_SCALE = \[([^\]]*)\]", text).group(1).split(",")]
    assert scales[0] == 0.0 and scales[-1] == 1.0


@pytest.mark.parametrize("case", ["QA", "QH", "QP", "QI"])
@pytest.mark.parametrize("suffix", ["", "_finite_beta"])
def test_stellarator_asymmetry_examples_expose_all_boundary_families(case, suffix):
    """Keep all eight LASYM examples explicit without eight cold compiles in CI."""
    source = (EXAMPLES / "optimization" / "stellarator_asymmetry"
              / f"{case}_optimization{suffix}.py").read_text()
    assert "lasym=True" in source
    assert "rbs[inp.ntor + 1, 1]" in source and "zbc[inp.ntor + 1, 1]" in source
    assert "asymmetric boundary norm" in source
    assert "ess_alpha=ESS_ALPHA" in source
    if suffix:
        _assert_beta_from_toroidal_flux(source)


@pytest.mark.full  # nightly: four LASYM stages, twice the dofs of a symmetric one
@pytest.mark.parametrize("case", ["QA", "QH", "QI", "QP"])
def test_stellarator_asymmetry_vacuum_examples_run(case, tmp_path):
    """The four vacuum LASYM examples converge and descend.

    Until the coverage guard was made path-aware these had never run: each was
    masked by the symmetric example of the same basename.  ``QH`` exited 1 when
    it first did, because the smoke block's radial grid was overwritten by the
    unconditional ``replace`` below it, so every trial hit the iteration cap and
    returned the non-finite-residual sentinel.
    """
    if case == "QI":
        pytest.importorskip("booz_xform_jax")
    script = (EXAMPLES / "optimization" / "stellarator_asymmetry"
              / f"{case}_optimization.py")
    out = _run_example(script, tmp_path, timeout=1800)
    _assert_cost_decreased(out, f"LASYM {case}")
    # The point of the LASYM lane: the boundary must leave the symmetric subspace.
    norm = re.search(r"asymmetric boundary norm = ([0-9.eE+-]+)", out)
    assert norm is not None and float(norm.group(1)) > 0.0, out[-2000:]
    assert (tmp_path / f"input.{case}_LASYM_optimized").exists()
    assert (tmp_path / f"wout_{case}_LASYM_optimized.nc").exists()
    assert (tmp_path / f"{case}_LASYM_optimized_objectives.png").exists()


def test_qa_maxj_example_states_its_physical_scope():
    text = (EXAMPLES / "optimization" / "QA_maxJ_continuation.py").read_text()
    assert "maximum-J is incompatible with quasisymmetry near the magnetic axis" in text
    assert "input.minimal_seed_nfp" in text
    assert "opt.magnetic_well" in text


def test_combined_confinement_example_states_the_surrogate_policy():
    """Optimize GammaC, report a sharper-width value, promise no zero losses."""
    text = (EXAMPLES / "optimization" / "omnigenity_epsilon_gammac_maxj.py").read_text()
    assert "optimize ``GammaC``, report its value" in text
    assert "GammaC(GC_SURFACES, budget=GC_BUDGET)" in text
    assert "does not promise" in text
    assert "normalized by its seed value" in text
    assert "VmecProblem.from_loss" in text  # one aggregate scalar adjoint


@pytest.mark.full  # one direct-coil free solve, coupled adjoint, and output solve (~2 min)
def test_vacuum_free_boundary_single_stage_optimization(tmp_path):
    pytest.importorskip("essos")
    out = _run_example(
        EXAMPLES / "optimization" / "single_stage_free_boundary_optimization.py",
        tmp_path, timeout=600)
    assert "no boundary variables and no mgrid file" in out
    assert re.search(r"\[seed\] QA total = [0-9.eE+-]+, .*free boundary within", out)
    assert re.search(r"\[final\] QA total = ([0-9.eE+-]+)", out)
    # Smoke mode exits 0 even when a target is missed, so the report must say so.
    assert re.search(r"Minimum \|iota\| = [0-9.]+ \(target >= [0-9.]+\)", out)
    summary = json.loads(
        (tmp_path / "single_stage_free_boundary_optimization_summary.json").read_text())
    assert summary["met"] == (not summary["unmet"])
    assert summary["met"] or "did NOT meet its stated targets" in out
    for name in ("wout_single_stage_free_boundary_optimized.nc",
                 "single_stage_free_boundary_optimization.png",
                 "single_stage_free_boundary_objectives.png"):
        assert (tmp_path / name).stat().st_size > 0


@pytest.mark.full  # plasma ladder, coil fit, joint solve and both verification solves
@pytest.mark.parametrize("case", ["QA", "QH", "QI"])
def test_single_stage_symmetry_examples(case, tmp_path):
    pytest.importorskip("essos")
    script = EXAMPLES / "optimization" / "single_stage_optimization_QA_QH_QI.py"
    source = script.read_text().replace('FAMILY = "QA"', f'FAMILY = "{case}"').replace("__file__", repr(str(script)))
    (tmp_path / "family.py").write_text(source)
    out = _run_example(tmp_path / "family.py", tmp_path, timeout=1800)
    assert "[coil fit]" in out and "[augmented Lagrangian 1]" in out
    final = re.search(rf"\[final\] {case} total = ([0-9.eE+-]+)", out)
    assert final is not None and np.isfinite(float(final.group(1)))
    assert re.search(r"B.n/B RMS = [0-9.eE+-]+", out)
    assert "All stated targets met." in out or "did NOT meet its stated targets" in out
    for name in (f"wout_single_stage_{case}_optimized.nc", f"coils_single_stage_{case}_optimized.json",
                 f"single_stage_{case}_optimization.png"):
        assert (tmp_path / name).stat().st_size > 0


@pytest.mark.full
@pytest.mark.weekly  # the same derivative at 0.5% beta
def test_finite_beta_free_boundary_single_stage_optimization(tmp_path):
    pytest.importorskip("essos")
    out = _run_example(
        EXAMPLES / "optimization" /
        "single_stage_free_boundary_optimization_finite_beta.py",
        tmp_path, timeout=900)
    assert "True NESTOR free boundary + ESSOS at beta 0.50%" in out
    assert re.search(r"\[final\] QA total = [0-9.eE+-]+, beta = ([0-9.eE+-]+)", out)
    assert re.search(r"Volume-average beta = [0-9.]+% \(target 0.50%", out)
    summary = json.loads((tmp_path / (
        "single_stage_free_boundary_optimization_finite_beta_summary.json")).read_text())
    assert summary["met"] == (not summary["unmet"])
    assert summary["met"] or "did NOT meet its stated targets" in out
    for name in ("wout_single_stage_free_boundary_finite_beta_optimized.nc",
                 "single_stage_free_boundary_finite_beta_optimization.png",
                 "single_stage_free_boundary_finite_beta_objectives.png"):
        assert (tmp_path / name).stat().st_size > 0


@pytest.mark.full  # nightly: one NESTOR solve per pressure point (~40s)
def test_free_boundary_beta_scan(tmp_path):
    out = _run_example(EXAMPLES / "free_boundary_beta_scan.py", tmp_path, timeout=1200)
    betas = [float(b) for _, b in re.findall(
        r"^\s*([0-9.]+)\s+([0-9.eE+-]+)\s+[0-9.]+\s+\d+\s*$", out, re.M)]
    assert len(betas) == 3 and betas[-1] > 1e-2, f"beta should reach finite values: {betas}"


def test_mirror_fixed_boundary_axisymmetric_example(tmp_path):
    """The concise driver example reproduces the exact vacuum mirror."""
    import json
    _run_example(EXAMPLES / "mirror" / "mirror_fixed_boundary_axisymmetric.py", tmp_path, timeout=600)
    outdir = tmp_path / "results" / "mirror_fixed_boundary_axisymmetric"
    summary = json.loads((outdir / "summary.json").read_text())
    assert summary["converged"] and summary["variational_max"] <= 1.0e-12
    assert summary["mirror_ratio_relative_error"] < 2.0e-3  # measured 1.0e-3
    assert summary["axis_field_max_relative_error"] < 2.0e-3  # measured 8.0e-4


@pytest.mark.full
def test_mirror_exterior_field_example(tmp_path):
    """The plasma field outside the mirror boundary is far above the vacuum-solve discretization floor."""
    import json
    pytest.importorskip("virtual_casing_jax.mirror")
    _run_example(EXAMPLES / "mirror" / "mirror_exterior_field.py", tmp_path, timeout=900)
    summary = json.loads((tmp_path / "results" / "mirror_exterior_field" / "summary.json").read_text())
    assert summary["net_flux_defect"] < 1.0e-8
    assert 1.0e-4 < summary["plasma_field_outside_max_T"] < 1.0e-3  # measured 5.0e-4; 1e-5 at zero pressure
    assert summary["coil_field_inside_change_from_vacuum_relative_to_center_field"] < 5.0e-2  # measured 1.2e-2


@pytest.mark.full
def test_mirror_fixed_boundary_nonaxisymmetric_example(tmp_path):
    import json
    _run_example(
        EXAMPLES / "mirror" / "mirror_fixed_boundary_nonaxisymmetric.py",
        tmp_path,
        timeout=1200,
    )
    outdir = tmp_path / "results" / "mirror_fixed_boundary_nonaxisymmetric"
    summary = json.loads((outdir / "summary.json").read_text())
    assert summary["rotating_ellipse"]["status"] == "supported"
    assert summary["rotating_ellipse"]["variational_max"] < 1.0e-12
    assert summary["rotating_ellipse"]["strong_force_normalized_rms"] < 5.0e-2
    assert summary["rotating_ellipse"]["boundary_gradient_relative_error"] < 1.0e-4
    assert summary["rotating_ellipse"]["adjoint_relative_residual"] < 1.0e-8
    assert summary["straight_field_line"]["status"].startswith("paraxial")
    assert summary["straight_field_line"]["variational_max"] < 1.0e-12
    assert summary["straight_field_line"]["final_linear_residual"] < 1.0e-8
    assert summary["straight_field_line"]["linear_iterations"] < 1000
    # Paraxial benchmark: the unconstrained bulk force is clean and gated,
    # while the expected cut boundary layer dominates the all-volume and
    # end-collar norms (device-normalized all-volume above 0.1).
    assert summary["straight_field_line"]["strong_force_bulk_rms"] < 5.0e-2
    assert (
        summary["straight_field_line"]["strong_force_end_collar_rms"]
        > summary["straight_field_line"]["strong_force_bulk_rms"]
    )
    assert summary["straight_field_line"]["strong_force_device_normalized_rms"] > 0.1
    assert summary["straight_field_line"]["axial_flux_derivative_min"] > 4.49e-4
    for case in summary:
        for suffix in ("3d", "cross_sections", "modB", "summary"):
            assert (outdir / f"{case}_{suffix}.png").stat().st_size > 10_000


@pytest.mark.full
def test_qi_mirror_hybrid_example(tmp_path):
    """The QI-mirror hybrid script runs end to end on its smoke budget.

    tests/mirror covers the library calls; this covers the script, which
    once imported a private helper after it was made public and crashed
    before its first solve.
    """
    import json
    _run_example(EXAMPLES / "mirror" / "qi_mirror_hybrid_fourier_vs_bspline.py",
                 tmp_path, timeout=900)
    outdir = tmp_path / "results" / "qi_mirror_hybrid"
    summary = json.loads((outdir / "summary.json").read_text())
    assert len(summary["cut_phi"]) == 4
    assert summary["splice_closure"] < 1.0e-12
    assert summary["hybrid_divergence_rms"] < 1.0e-10
    assert (outdir / "qi_mirror_hybrid.webp").stat().st_size > 10_000


@pytest.mark.full
def test_mirror_free_boundary_beta_scan_example(tmp_path):
    import json
    _run_example(EXAMPLES / "mirror" / "mirror_free_boundary_beta_scan.py", tmp_path, timeout=2400)
    outdir = tmp_path / "results" / "mirror_free_boundary_beta_scan"
    summary = json.loads((outdir / "beta_scan_summary.json").read_text())
    assert [row["requested_beta"] for row in summary] == [0.0, 0.10, 0.25, 0.50]
    assert [row["supported_lane"] for row in summary] == [True, True, False, False]
    assert summary[-1]["center_radius"] > summary[0]["center_radius"]
    assert summary[-1]["center_axis_field"] < summary[0]["center_axis_field"]
    for beta in ("000p0", "010p0", "050p0"):
        for suffix in ("3d", "cross_sections", "modB", "summary"):
            assert (outdir / f"mirror_beta_{beta}pct_{suffix}.png").stat().st_size > 10_000


@pytest.mark.full  # nightly: QA least squares, then ESSOS alpha tracing (smoke pass)
def test_qa_alpha_losses_optimization(tmp_path):
    pytest.importorskip("essos")
    out = _run_example(EXAMPLES / "optimization" / "QA_optimization_alpha_losses.py",
                       tmp_path, timeout=1200)
    losses = dict(re.findall(r"^\s*(seed|QA stage|alpha stage): \d+ alphas for [0-9.]+ ms lose "
                             r"([0-9.]+) %", out, re.M))
    assert set(losses) == {"seed", "QA stage", "alpha stage"}, out
    assert all(0.0 <= float(value) <= 100.0 for value in losses.values())
    for name in ("wout_QA_alpha_losses_optimized.nc", "QA_alpha_losses_optimized_losses.png",
                 "QA_alpha_losses_optimized_trace.png"):
        assert (tmp_path / name).exists(), name


@pytest.mark.full  # nightly: coarse free-boundary solve plus 1,000 relaxation iterations (~1.5 min)
def test_free_boundary_relax_constraint(tmp_path):
    pytest.importorskip("essos.fields")
    out = _run_example(EXAMPLES / "free_boundary_relax_constraint.py", tmp_path, timeout=1500)
    rows = dict(re.findall(r"^\s*(converged|relaxed)\s+\S+\s+([0-9.eE+-]+)", out, re.M))
    assert set(rows) == {"converged", "relaxed"}, out
    assert float(rows["relaxed"]) < 0.5 * float(rows["converged"]), out  # 3x at ns = 12


@pytest.mark.full  # weekly: free-boundary tokamak solve, one adjoint per observable and six re-solves
@pytest.mark.parametrize("smoke", ["1", "0"], ids=["smoke", "shipped"])  # shipped: ns 16, mpol 8
def test_free_boundary_tokamak_pf_response(tmp_path, smoke):
    pytest.importorskip("essos.fields")
    out = _run_example(EXAMPLES / "free_boundary_tokamak_pf_response.py", tmp_path, timeout=1500,
                       VMEX_EXAMPLES_CI=smoke)
    worst = float(re.search(r"relative to each row's largest entry: ([0-9.eE+-]+)", out).group(1))
    assert worst < 1e-3, out  # implicit derivative vs reconverged central differences


@pytest.mark.full  # nightly: free-bdy NESTOR solve with direct-coil Biot-Savart (~90s)
def test_free_boundary_essos_coils(tmp_path):
    # The example needs only ``essos.coils`` (loading) + ``essos.fields.BiotSavart``
    # (tabulation), both in every ESSOS release VMEX supports.  Under VMEX_EXAMPLES_CI=1
    # the script solves a single coarse beta point (ns=16), keeping this bounded.
    pytest.importorskip("essos.coils")
    pytest.importorskip("essos.fields")
    out = _run_example(EXAMPLES / "free_boundary_essos_coils.py", tmp_path, timeout=900)
    # table rows: nominal%  PRES_SCALE  actual-beta%  iters  fsq  aspect  axis-R
    rows = re.findall(r"^\s*([0-9.]+)%\s+([0-9.]+)\s+([0-9.]+)%\s+\d+\s+([0-9.eE+-]+)",
                      out, re.M)
    assert len(rows) == 1, f"CI mode should solve exactly one beta point:\n{out}"
    nominal, _pres_scale, actual, fsq = (float(x) for x in rows[0])
    assert abs(actual - nominal) <= 0.15, (
        f"actual betatotal {actual}% not calibrated to nominal {nominal}%")
    assert fsq < 1e-7, f"free-boundary point should converge, fsq={fsq}"


def test_free_boundary_position_control(tmp_path):
    # Five vertical-field offsets, each without and with control (~1 min).
    out = _run_example(EXAMPLES / "free_boundary_position_control.py", tmp_path, timeout=600)
    rows = re.findall(r"^\s*(-?[0-9.]+) \|\s+(\w+)\s+\d+\s+\S+\s+\S+ \|"
                      r"\s+(\w+)\s+\d+\s+\S+\s+(-?[0-9.]+)\s+(-?[0-9.]+)$", out, re.M)
    assert len(rows) == 5, out
    for offset, free, held, shift, bz in rows:
        assert (free == "NO") == (float(offset) == -40.0), out   # only the deficit defeats it
        assert held == "yes" and abs(float(shift)) < 1.0, out      # axis within 1 cm
        assert abs(float(bz) + float(offset)) < 2.0, out           # recovers the offset
    assert (tmp_path / "output_position_control" / "mgrid_d3d_vertical_deficit.nc").exists()


@pytest.mark.full  # nightly: PHIEDGE root solve on the ESSOS QA coils
def test_free_boundary_phiedge(tmp_path):
    pytest.importorskip("essos.coils")
    pytest.importorskip("essos.fields")
    out = _run_example(EXAMPLES / "free_boundary_phiedge.py", tmp_path, timeout=900)
    error = float(re.search(r"relative error ([0-9.eE+-]+)", out).group(1))
    assert error <= 2e-3, out  # cold re-solve at the returned PHIEDGE; RTOL = 1e-3 in CI mode


@pytest.mark.full  # nightly: fixed + free-boundary solve either side of the seam (~100s)
def test_vmex_essos_workflow(tmp_path):
    # Both interop seams in one script: vj.essos_vmec_field (equilibrium ->
    # essos.fields.Vmec) and vj.MgridField.from_coils (ESSOS coils -> external
    # field).  Released-ESSOS surface only, so this runs against any ESSOS.
    pytest.importorskip("essos.coils")
    pytest.importorskip("essos.dynamics")
    pytest.importorskip("essos.fields")
    out = _run_example(EXAMPLES / "vmex_essos_workflow.py", tmp_path, timeout=900)
    assert out.count("converged = True") == 2, out

    # The wout tables cross unchanged: ESSOS' to_xyz rebuilds the LCFS vmex
    # wrote, so this is a machine-precision identity, not a tolerance.
    transfers = [float(v) for v in re.findall(r"LCFS transfer error ([0-9.eE+-]+) m", out)]
    assert len(transfers) == 2 and max(transfers) < 1e-12, out

    # iota measured by ESSOS from a field-line trace against the iota vmex
    # computed from force balance: an independent check of the same handoff.
    traced = re.findall(
        r"iota traced ([0-9.eE+-]+) .* vs wout ([0-9.eE+-]+)", out)
    assert len(traced) == 2, out
    for got, expected in traced:
        assert abs(float(got) / float(expected) - 1.0) < 1e-3, out

    # Coming back the other way, the tabulated coil field must reproduce
    # direct Biot-Savart on the surface NESTOR evaluates it on.
    tabulation = re.search(r"on the LCFS: ([0-9.eE+-]+) median", out)
    assert tabulation is not None and float(tabulation.group(1)) < 1e-3, out


def test_finite_beta_scan(tmp_path):
    out = _run_example(EXAMPLES / "finite_beta_scan.py", tmp_path, timeout=900)
    # rows: pres_scale  beta_tot  R_axis  Shafranov  minDMerc
    rows = re.findall(r"^\s*([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+[0-9.]+\s+([+-][0-9.]+)\s",
                      out, re.M)
    betas = [float(b) for _, b, _ in rows]
    shafr = [float(s) for _, _, s in rows]
    assert len(betas) == 3, f"expected 3 pressure points, got {rows}"
    assert betas[-1] > betas[0] and betas[-1] > 5e-3, "beta should rise into finite-beta"
    assert shafr[-1] > shafr[0], "magnetic axis should shift outward (Shafranov)"


@pytest.mark.parametrize("case", [
    "QA",  # PR smoke: proves the QS optimization pipeline end-to-end
    pytest.param("QH", marks=pytest.mark.full),  # nightly (subprocess cold-start heavy)
    pytest.param("QP", marks=pytest.mark.full),
])
def test_qs_optimization_examples(case, tmp_path):
    script = EXAMPLES / "optimization" / f"{case}_optimization.py"
    out = _run_example(script, tmp_path)
    _assert_cost_decreased(out, case)
    assert (tmp_path / f"input.{case}_optimized").exists()
    assert (tmp_path / f"wout_{case}_optimized.nc").exists()
    assert (tmp_path / f"{case}_optimized_summary.png").exists()
    match = re.search(r"\[final\] QS total = ([0-9.eE+-]+)", out)
    assert match is not None and np.isfinite(float(match.group(1)))


@pytest.mark.full
@pytest.mark.parametrize("name", [
    "QA_optimization_DMerc_vacuum",
    "QA_optimization_global",
    "QH_optimization_scalar",
    "QH_optimization_finite_beta_scalar",
    "QI_optimization_scalar",
    "QI_optimization_finite_beta_scalar",
    "QP_optimization_scalar",
    "QP_optimization_finite_beta_scalar",
    "QP_optimization_scipy",
    "stellarator_asymmetry/QA_optimization_finite_beta",
    "stellarator_asymmetry/QH_optimization_finite_beta",
    "stellarator_asymmetry/QI_optimization_finite_beta",
    "stellarator_asymmetry/QP_optimization_finite_beta",
    pytest.param("QA_maxJ_continuation", marks=ON_MACMINI),
    "drift_surfaces_optimization",
])
def test_sibling_optimization_examples_run(name, tmp_path):
    """The symmetry-class and optimizer siblings of a PR-tested example run at smoke budget.

    Each shares its driver with a QA or QI script the PR lanes run, so only the
    weekly examples lanes spend the 6-10 minutes each takes; a clean exit and a
    written equilibrium prove the deck, the objective terms and the output
    naming still work.
    """
    out = _run_example(EXAMPLES / "optimization" / f"{name}.py", tmp_path)
    assert list(tmp_path.glob("wout_*.nc")), out[-2000:]
    assert list(tmp_path.glob("input.*")), out[-2000:]


def test_qa_scalar_optimization_example(tmp_path):
    """The vacuum scalar driver descends and writes distinct outputs."""
    script = EXAMPLES / "optimization" / "QA_optimization_scalar.py"
    out = _run_example(script, tmp_path)
    match = re.search(r"scalar cost: ([0-9.eE+-]+) -> ([0-9.eE+-]+)", out)
    assert match is not None and float(match.group(2)) < float(match.group(1))
    assert "[final] QS total" in out
    assert (tmp_path / "input.QA_scalar_optimized").exists()
    assert (tmp_path / "wout_QA_scalar_optimized.nc").exists()
    assert (tmp_path / "QA_scalar_optimized_summary.png").exists()


@pytest.mark.full
def test_qa_finite_beta_scalar_optimization_example(tmp_path):
    """The finite-beta scalar driver includes pressure and stability rows."""
    script = EXAMPLES / "optimization" / "QA_optimization_finite_beta_scalar.py"
    out = _run_example(script, tmp_path)
    match = re.search(r"scalar cost: ([0-9.eE+-]+) -> ([0-9.eE+-]+)", out)
    assert match is not None and float(match.group(2)) < float(match.group(1))
    beta = re.search(r"\[final\].*beta = ([0-9.]+)%", out)
    assert beta is not None and 0.5 < float(beta.group(1)) < 2.0
    assert (tmp_path / "input.QA_finite_beta_scalar_optimized").exists()
    assert (tmp_path / "wout_QA_finite_beta_scalar_optimized.nc").exists()
    assert (tmp_path / "QA_finite_beta_scalar_optimized_summary.png").exists()


@pytest.mark.full
def test_qa_finite_beta_optimization_example(tmp_path):
    """The finite-beta least-squares driver starts at the target beta."""
    script = EXAMPLES / "optimization" / "QA_optimization_finite_beta.py"
    out = _run_example(script, tmp_path)
    _assert_cost_decreased(out, "QA finite beta")
    corrected = re.search(r"corrected [0-9.]+ Wb gives beta ([0-9.]+)%", out)
    assert corrected is not None and abs(float(corrected.group(1)) - 1.0) < 0.01
    beta = re.search(r"\[final\].*beta = ([0-9.]+)%", out)
    assert beta is not None and 0.5 < float(beta.group(1)) < 2.0
    assert (tmp_path / "input.QA_finite_beta_optimized").exists()
    assert (tmp_path / "wout_QA_finite_beta_optimized.nc").exists()
    assert (tmp_path / "QA_finite_beta_optimized_summary.png").exists()


@pytest.mark.full  # nightly: shared Boozer + bounce-action Jacobian is cold-compile heavy
def test_qi_maxj_continuation_example(tmp_path):
    """Reduced-budget QI+maximum-J continuation smoke test."""
    script = EXAMPLES / "optimization" / "QI_maxJ_continuation.py"
    # 814-832 s on a hosted runner sharing its cores with a second worker
    # (weekly examples lane, 2026-09-19), so 900 s timed out on 2026-09-23.
    out = _run_example(script, tmp_path, timeout=1800)
    _assert_cost_decreased(out, "QI-maxJ")
    seed = re.search(r"\[seed\] QI = ([0-9.eE+-]+)", out)
    final = re.search(r"\[final\] QI = ([0-9.eE+-]+)", out)
    assert seed is not None and final is not None
    assert np.isfinite(float(final.group(1))) and float(final.group(1)) <= 1.05 * float(seed.group(1))
    assert re.search(r"J-invariance = ([0-9.eE+-]+), maximum-J = ([0-9.eE+-]+)", out)
    displacement = re.search(r"normalized boundary displacement = ([0-9.eE+-]+)", out)
    maxj_fraction = re.search(r"maximum-J fraction = ([0-9.]+)%", out)
    assert displacement is not None and float(displacement.group(1)) > 1.0e-3
    assert maxj_fraction is not None and np.isfinite(float(maxj_fraction.group(1)))
    assert (tmp_path / "input.QI_maxJ_optimized").exists()
    assert (tmp_path / "wout_QI_maxJ_optimized.nc").exists()
    assert (tmp_path / "QI_maxJ_optimized_summary.png").stat().st_size > 10_000


@pytest.mark.full  # nightly: Gamma_c surrogate + Boozer action adjoint is cold-compile heavy
def test_combined_confinement_objective_example(tmp_path):
    """Reduced-budget epsilon/Gamma_c/maximum-J combined-objective smoke test."""
    script = EXAMPLES / "optimization" / "omnigenity_epsilon_gammac_maxj.py"
    out = _run_example(script, tmp_path, timeout=1800)
    _assert_cost_decreased(out, "eps-gammac-maxJ")
    hard = re.search(r"hard Gamma_c mean = ([0-9.eE+-]+) -> ([0-9.eE+-]+)", out)
    assert hard is not None
    assert all(np.isfinite(float(v)) and float(v) > 0.0 for v in hard.groups())
    assert re.search(
        r"maximum-J residual = ([0-9.eE+-]+) -> ([0-9.eE+-]+)", out)
    assert (tmp_path / "input.QA_eps_gammac_maxJ").exists()
    assert (tmp_path / "wout_QA_eps_gammac_maxJ.nc").exists()
    assert (tmp_path / "QA_eps_gammac_maxJ_summary.png").stat().st_size > 10_000


@pytest.mark.full  # nightly: QI mode ladder + Boozer, subprocess cold-start heavy
def test_qi_optimization_example(tmp_path):
    pytest.importorskip("booz_xform_jax")
    script = EXAMPLES / "optimization" / "QI_optimization.py"
    out = _run_example(script, tmp_path)
    _assert_cost_decreased(out, "QI")
    stage = re.search(r"\[QI mode \d+\] constructed QI = ([0-9.eE+-]+)", out)
    final = re.search(r"\[final\] constructed QI = ([0-9.eE+-]+)", out)
    assert stage is not None and final is not None
    # the finer re-solve the example ends on must not undo the optimization
    assert np.isfinite(float(final.group(1)))
    assert float(final.group(1)) <= 1.05 * float(stage.group(1))
    # the headline line carries the optimized total and its independent
    # recomputation (equal grids under the CI budget, finer otherwise)
    totals = re.search(r"QI total ([0-9.eE+-]+); independent fine-grid "
                       r"validation ([0-9.eE+-]+)", out)
    assert totals is not None
    assert all(np.isfinite(float(value)) for value in totals.groups())
    assert (tmp_path / "wout_QI_optimized.nc").exists()


@pytest.mark.full
def test_low_transport_example(tmp_path):
    pytest.importorskip("booz_xform_jax")
    pytest.importorskip("neo_jax")
    _run_example(EXAMPLES / "optimization" / "pwO_optimization.py", tmp_path)
    for name in ("input.pwO_optimized_nfp3", "wout_pwO_optimized_nfp3.nc",
                 "pwO_optimized_nfp3_objectives.csv"):
        assert (tmp_path / name).exists()


@pytest.mark.full
def test_finite_beta_low_transport_example(tmp_path):
    pytest.importorskip("booz_xform_jax")
    pytest.importorskip("neo_jax")
    _run_example(EXAMPLES / "optimization" / "pwO_optimization_finite_beta.py", tmp_path)
    for name in ("input.pwO_finite_beta_nfp3", "wout_pwO_finite_beta_nfp3.nc",
                 "pwO_finite_beta_nfp3_objectives.csv"):
        assert (tmp_path / name).exists()


@pytest.mark.full  # nightly: every residual evaluation is a finite-beta solve
def test_qa_ballooning_optimization_example(tmp_path):
    """Reduced-budget QA + infinite-n ballooning optimization smoke test."""
    script = EXAMPLES / "optimization" / "QA_optimization_ballooning.py"
    out = _run_example(script, tmp_path, timeout=1800)
    _assert_cost_decreased(out, "QA-ballooning")
    assert "On one grid" in out and "seed, same grid" in out
    final = re.search(r"max lambda ([0-9.eE+-]+) -> ([0-9.eE+-]+)", out)
    qs = re.search(r"QS total ([0-9.eE+-]+) -> ([0-9.eE+-]+), "
                   r"aspect ([0-9.]+) -> ([0-9.]+)", out)
    mercier = re.search(r"min PHIEDGE\^2 DMerc ([0-9.eE+-]+) -> ([0-9.eE+-]+)", out)
    beta = re.search(r"beta ([0-9.]+)% -> ([0-9.]+)%", out)
    assert (final is not None and mercier is not None and beta is not None
            and qs is not None)
    # The seed must be the case the objective is for: ballooning-unstable while
    # Mercier says nothing is wrong.  Otherwise the example proves nothing.
    assert float(final.group(1)) > 0.0
    assert float(mercier.group(1)) > 0.0
    # Ballooning improves on one grid, without buying it with Mercier or beta.
    # The smoke pass (three evaluations, one zeta0) is no converged trade-off, so the
    # QS residual is only reported; the aspect ratio has its own row and must hold.
    assert abs(float(qs.group(4)) / float(qs.group(3)) - 1.0) < 1e-2
    assert float(final.group(2)) < float(final.group(1))
    assert float(mercier.group(2)) > 0.0
    assert abs(float(beta.group(2)) - float(beta.group(1))) < 0.1
    assert (tmp_path / "input.QA_ballooning_optimized").exists()
    assert (tmp_path / "wout_QA_ballooning_optimized.nc").exists()
    assert (tmp_path / "QA_ballooning_optimized_stability.png").stat().st_size > 10_000


@pytest.mark.full  # nightly: every residual evaluation runs a GKX solve
@pytest.mark.parametrize("kind", ["linear", "quasilinear", "nonlinear"])
def test_qa_turbulence_optimization_examples(tmp_path, kind):
    """QA + one GKX turbulence tuple: linear, quasilinear and nonlinear."""
    pytest.importorskip("gkx")
    script = EXAMPLES / "optimization" / f"QA_optimization_turbulence_{kind}.py"
    out = _run_example(script, tmp_path, timeout=2400)
    _assert_cost_decreased(out, f"QA-turbulence-{kind}")
    assert "stage wall time" in out
    assert (tmp_path / f"wout_QA_turbulence_{kind}_optimized.nc").exists()


@pytest.mark.parametrize("bad", [None, "time", "flux", "wphi", "wg"])
def test_nonlinear_turbulence_example_saturation_endpoints(bad):
    """Use the final scan sample and reject every nonfinite endpoint guard."""
    import time
    from types import SimpleNamespace

    source = (EXAMPLES / "optimization" / "QA_optimization_turbulence_nonlinear.py").read_text()
    function = next(node for node in ast.parse(source).body
                    if isinstance(node, ast.FunctionDef) and node.name == "saturate")
    endpoint = {key: np.array([0.0, value]) for key, value in
                (("time", 0.1), ("flux", 7.0), ("wphi", 3.0), ("wg", 5.0))}
    if bad is not None:
        endpoint[bad][-1] = np.nan
    state = object()
    diagnostics = SimpleNamespace(heat_flux_t=endpoint["flux"], Wphi_t=endpoint["wphi"],
                                  Wg_t=endpoint["wg"])
    simulation = SimpleNamespace(run=lambda _: (endpoint["time"], diagnostics, state, None))
    seen = []

    def gate(times, fluxes, config):
        seen.append((times.copy(), fluxes.copy(), config))
        return dict(saturated=True, mean=7.0, sem=0.0)

    namespace = dict(np=np, time=time, TUBES=[(0.5, 0.0)], grid=None, DT=0.05,
                     SAMPLE_STEPS=2, MAX_SATURATION_STEPS=4, SATURATION_REL_SEM=0.1,
                     terms=None, ci_smoke=False, saturation_traces=[],
                     tube_geometry=lambda *args: None, gk_parameters=lambda _: None,
                     prepare_nonlinear_explicit_diagnostics=lambda *args, **kwargs: simulation,
                     assess_saturation=gate, SaturationStopConfig=lambda **kwargs: kwargs)
    exec(compile(ast.Module(body=[function], type_ignores=[]), "example", "exec"), namespace)
    equilibrium = SimpleNamespace(state=None, runtime=None)
    if bad is not None:
        with pytest.raises(FloatingPointError, match="non-finite diagnostics"):
            namespace["saturate"](equilibrium, [None], "seed")
        assert not seen and not namespace["saturation_traces"]
    else:
        assert namespace["saturate"](equilibrium, [None], "seed") == [state]
        times, fluxes, config = seen[0]
        assert times == [0.1] and fluxes == [7.0]
        assert config == {"rel_sem": 0.1}
        assert namespace["saturation_traces"][0][1:3] == (times, fluxes)


def test_ballooning_example_scans_the_ballooning_parameter():
    """The example must not optimize a bound taken at a single zeta0.

    ``lambda`` peaks at a configuration-dependent ``zeta0``; on this seed the
    single-point default reports 3.27e-3 where the scan reports 4.42e-3, so a
    ``zeta0 = 0`` objective would drive the wrong quantity to zero.
    """
    source = (EXAMPLES / "optimization" / "QA_optimization_ballooning.py").read_text()
    assert "ZETA0S = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 5)" in source
    assert "zeta0s=ZETA0S" in source


def test_vacuum_qs_examples_expose_trial_pressure_terms():
    """Vacuum QS examples expose the tested trial-pressure stability terms."""
    for name in ("QA_optimization_DMerc_vacuum.py", "QH_optimization.py"):
        source = (EXAMPLES / "optimization" / name).read_text()
        assert "USE_TRIAL_STABILITY" in source
        assert "(trial_dmerc, 0.0, stability_weights)" in source
        assert "(trial_dr, 0.0, stability_weights)" in source
        assert "weights rise smoothly toward the edge" in source


@pytest.mark.full  # nightly: Picard seed + one exact finite-beta optimization stage
@pytest.mark.parametrize(("case", "figure_of_merit"),
                         [("QA", "QS"), ("QH", "QS"), ("QI", "constructed QI")])
def test_bootstrap_optimization_examples(case, figure_of_merit, tmp_path):
    if case == "QI":
        pytest.importorskip("booz_xform_jax")
    script = EXAMPLES / "optimization" / f"{case}_optimization_bootstrap.py"
    if case == "QI":  # the ladder continues the vacuum design that QI_optimization.py writes
        _run_example(EXAMPLES / "optimization" / "QI_optimization.py", tmp_path, timeout=1800)
    out = _run_example(script, tmp_path, timeout=1800)
    _assert_cost_decreased(out, f"{case}-bootstrap")
    assert ("[stage 0 start]" if case == "QI" else "self-consistent seed") in out
    assert f"[final] {figure_of_merit}" in out
    match = re.search(r"\[final\].*beta = ([0-9.]+)%", out)
    assert match is not None and 1.0 < float(match.group(1)) < 4.0
    assert (tmp_path / f"input.{case}_bootstrap_optimized").exists()
    assert (tmp_path / f"wout_{case}_bootstrap_optimized.nc").exists()
    assert (tmp_path / f"{case}_bootstrap_current.png").exists()


@pytest.mark.full  # nightly: Picard seed + one exact finite-beta stage, low bootstrap
@pytest.mark.parametrize(("script_name", "output", "dependency"), [
    ("QA_optimization_low_bootstrap.py", "QA_low_bootstrap_optimized", None),
    ("optimize_bootstrap_current.py", "bootstrap_current_optimized", "booz_xform_jax"),
    ("QI_optimization_bootstrap_dkx.py", "QI_bootstrap_dkx_optimized", "dkx"),
    ("QI_optimization_bootstrap_er.py", "QI_bootstrap_er_optimized", "dkx"),
])
def test_low_bootstrap_optimization_examples(script_name, output, dependency, tmp_path):
    if dependency == "dkx":
        pytest.importorskip("booz_xform_jax")
    if dependency is not None:
        pytest.importorskip(dependency)
    out = _run_example(EXAMPLES / "optimization" / script_name, tmp_path, timeout=1800)
    costs = re.search(r"cost: initial ([0-9.eE+-]+) -> final ([0-9.eE+-]+)", out)
    assert costs is not None and float(costs.group(2)) < float(costs.group(1)), out[-2000:]
    assert "self-consistent seed" in out and "[final]" in out
    assert (tmp_path / f"wout_{output}.nc").exists()
    assert (tmp_path / f"{output}_current.png").exists()
    if script_name == "optimize_bootstrap_current.py":
        assert "trend toward QI:" in out
        assert (tmp_path / f"{output}_boozer_modB.png").exists()
    if dependency == "dkx":
        assert "Redl" in out and "DKX" in out
    if script_name == "QI_optimization_bootstrap_er.py":
        # the example asserts its own consistency limit; the report line is the evidence
        assert re.search(r"<j\.B> inconsistency \(rms, VMEX vs DKX\): [0-9.]+", out)


@pytest.mark.full  # weekly: two equilibria, one current update and one refinement on a coarse DKX grid
def test_bootstrap_kinetic_fixed_boundary(tmp_path):
    pytest.importorskip("booz_xform_jax")
    pytest.importorskip("dkx")
    _run_example(EXAMPLES / "bootstrap_kinetic_fixed_boundary.py", tmp_path, timeout=1800)
    record = json.loads((tmp_path / "QI_bootstrap_kinetic.json").read_text())
    assert list(record["mismatch"]) == ["base", "Nx 5 to 6"]
    (vmex,), (dkx,), (pair,) = record["vmex"], record["dkx"], record["refinements"]
    change = pair["refined"][0] / pair["base"][0] - 1
    assert pair["base"] == pytest.approx([dkx]) and abs(change) > 1e-3
    assert record["change"] == pytest.approx([change])
    assert record["mismatch"]["base"] == pytest.approx(abs(vmex / dkx - 1))
    assert record["mismatch"]["Nx 5 to 6"] == pytest.approx(abs(vmex / (dkx * (1 + change)) - 1))
    assert (tmp_path / "input.QI_bootstrap_kinetic").exists()
    assert (tmp_path / "wout_QI_bootstrap_kinetic.nc").exists()
    assert (tmp_path / "QI_bootstrap_kinetic.png").exists()


@pytest.mark.parametrize(("converged", "factors", "error", "message"), [
    (True, {}, None, None),
    (False, {}, RuntimeError, "did not stop changing"),
    (True, {"Nx": 0.5, "Nxi": 0.5}, RuntimeError, "zero or not finite"),
    # the changes cancel in the end, the limit is only passed in between
    (True, {"Nxi": 1.08, "Ntheta": 0.92}, SystemExit, "does not match DKX"),
])
def test_bootstrap_kinetic_fixed_boundary_checks(tmp_path, monkeypatch, converged, factors, error, message):
    """The default settings' exit conditions, with planted equilibria and DKX currents."""
    import runpy
    import warnings
    from contextlib import nullcontext
    from types import ModuleType, SimpleNamespace

    import vmex
    from vmex import optimize
    from vmex.core import bootstrap

    refined = {"Nx": 8, "Nxi": 80, "Ntheta": 21}

    class Kinetic:
        unconverged = ()

        def __init__(self, profiles, surfaces, *, resolution, **_):
            self.current = -1.0e4 * np.prod([f for k, f in factors.items() if resolution[k] == refined[k]])

        def current_profiles(self, state, runtime, roots=None):
            return None, None, [self.current]

        def roots(self, state, runtime):
            return [[-5.0]]

    module = ModuleType("dkx.bootstrap")
    module.KineticBootstrapMismatch = Kinetic
    monkeypatch.setitem(sys.modules, "dkx", ModuleType("dkx"))
    monkeypatch.setitem(sys.modules, "dkx.bootstrap", module)
    monkeypatch.setattr(bootstrap, "self_consistent_bootstrap", lambda inp, *_, **__: SimpleNamespace(
        converged=converged, input=inp, history=[{"curtor": -1.0}]))
    monkeypatch.setattr(bootstrap, "vmec_j_dot_B", lambda *_, surfaces: np.full(len(surfaces), -1.0e4))
    monkeypatch.setattr(optimize, "solve_equilibrium", lambda inp, **_: SimpleNamespace(
        inp=inp, state=None, runtime=None, result=SimpleNamespace(converged=True),
        wout=SimpleNamespace(fsqr=0.0, fsqz=0.0, fsql=0.0, Aminor_p=1.0)))
    monkeypatch.setattr(vmex, "write_wout", lambda path, _: path)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.delenv("VMEX_EXAMPLES_CI", raising=False)
    monkeypatch.chdir(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with nullcontext() if error is None else pytest.raises(error, match=message):
            runpy.run_path(str(EXAMPLES / "bootstrap_kinetic_fixed_boundary.py"))


@pytest.mark.full  # nightly: optional optimizer interoperability, cold JAX compilation
# each wout name carries the script's own METHOD constant
@pytest.mark.parametrize(("script_name", "dependency", "output"), [
    ("QA_optimization_scipy.py", None, "wout_QA_scipy_L-BFGS-B.nc"),
    ("QI_optimization_scipy.py", None, "wout_QI_scipy_L-BFGS-B.nc"),
    ("QI_optimization_jaxopt.py", "jaxopt", "wout_QI_jaxopt_LM.nc"),
    ("QI_optimization_optax.py", "optax", "wout_QI_optax_adam.nc"),
])
def test_scalar_optimizer_examples(script_name, dependency, output, tmp_path):
    if dependency is not None:
        pytest.importorskip(dependency)
    out = _run_example(EXAMPLES / "optimization" / script_name, tmp_path, timeout=1800)
    assert "final cost" in out
    assert (tmp_path / output).exists()


@pytest.mark.full  # nightly: the same physics with the limits as constraints
def test_fixed_boundary_single_stage_augmented_lagrangian(tmp_path):
    """The companion carries the three limits on multipliers, over a stage loop.

    Which of the three reaches the targets at full budget is recorded in the
    examples README, not asserted here, because smoke mode reaches none of them.
    """
    pytest.importorskip("essos")
    out = _run_example(
        EXAMPLES / "optimization" / "single_stage_optimization_augmented_lagrangian.py",
        tmp_path, timeout=1800)
    match = re.search(r"Objective: ([0-9.eE+-]+) -> ([0-9.eE+-]+)", out)
    assert match is not None and float(match.group(2)) < float(match.group(1))
    # The stage loop is the machinery this file exists to show.
    assert re.search(r"\[stage 1\] \d+ L-BFGS-B iterations, \d+ trials, violation = ", out)
    for diagnostic in ("B.n/B: area-weighted RMS", "Minimum coil-surface distance",
                       "Minimum coil-coil distance", "Maximum curvature", "Coil lengths",
                       "Minimum |iota| = ", "Aspect ratio = "):
        assert diagnostic in out
    summary = json.loads(
        (tmp_path / "single_stage_augmented_lagrangian_summary.json").read_text())
    assert summary["smoke"] and summary["trials"] >= 1 and "stages" in summary
    assert summary["met"] == (not summary["unmet"])
    for name in ("wout_single_stage_augmented_lagrangian_optimized.nc",
                 "single_stage_augmented_lagrangian_objectives.png",
                 "coils_single_stage_augmented_lagrangian_optimized.vtu"):
        assert (tmp_path / name).exists()


@pytest.mark.full  # nightly: the joint Gauss-Newton form of the same problem
def test_fixed_boundary_single_stage_least_squares(tmp_path):
    """Residual vector and Jacobian rather than a scalar and a gradient."""
    pytest.importorskip("essos")
    out = _run_example(
        EXAMPLES / "optimization" / "single_stage_optimization_least_squares.py",
        tmp_path, timeout=2400)
    match = re.search(r"Objective: ([0-9.eE+-]+) -> ([0-9.eE+-]+)", out)
    assert match is not None and float(match.group(2)) < float(match.group(1))
    assert re.search(r"\[solve\] \d+ residual evaluations, \d+ trials, status ", out)
    summary = json.loads(
        (tmp_path / "single_stage_least_squares_summary.json").read_text())
    assert summary["smoke"] and summary["residual_evaluations"] >= 1
    assert summary["met"] == (not summary["unmet"])
    for name in ("wout_single_stage_least_squares_optimized.nc",
                 "single_stage_least_squares_objectives.png",
                 "coils_single_stage_least_squares_optimized.vtu"):
        assert (tmp_path / name).exists()


@pytest.mark.full  # nightly: exact VMEX+ESSOS reverse-mode graph and ParaView output
def test_fixed_boundary_single_stage_optimization(tmp_path):
    pytest.importorskip("essos")
    out = _run_example(
        EXAMPLES / "optimization" / "single_stage_optimization.py", tmp_path, timeout=1800)
    # Smoke mode caps the budget, so only the fall of the objective is asserted.
    match = re.search(r"Objective: ([0-9.eE+-]+) -> ([0-9.eE+-]+)", out)
    assert match is not None and float(match.group(2)) < float(match.group(1))
    # One bounded solve and no stage loop: the simplicity this file is named for.
    assert re.search(r"\[solve\] \d+ L-BFGS-B iterations, \d+ trials \(\d+ rejected\), status ", out)
    assert "[stage 1]" not in out
    for diagnostic in ("B.n/B: area-weighted RMS", "Minimum coil-surface distance",
                       "Minimum coil-coil distance", "Maximum curvature", "Coil lengths",
                       "Minimum |iota| = ", "Aspect ratio = "):
        assert diagnostic in out
    normal = re.search(r"B\.n/B: area-weighted RMS = ([0-9.]+)%, max = ([0-9.]+)%", out)
    assert normal is not None and all(np.isfinite(float(value)) for value in normal.groups())
    summary = json.loads((tmp_path / "single_stage_optimization_summary.json").read_text())
    assert summary["smoke"] and summary["trials"] >= 1
    assert summary["met"] == (not summary["unmet"])
    verdict = "All stated targets met." if summary["met"] else "did NOT meet its stated targets"
    assert verdict in out
    for name in ("wout_single_stage_optimized.nc", "single_stage_objectives.png",
                 "surface_single_stage_initial.vts", "coils_single_stage_initial.vtu",
                 "surface_single_stage_optimized.vts", "coils_single_stage_optimized.vtu"):
        assert (tmp_path / name).exists()
    surface_vtk = (tmp_path / "surface_single_stage_optimized.vts").read_bytes()
    assert b'Name="B_BiotSavart"' in surface_vtk
    assert b'Name="B_dot_n_over_B"' in surface_vtk


def test_finite_beta_single_stage_seed_flux_matches_cartesian_stokes():
    """Compare the production +phi area integral with an independent A.dl integral."""
    pytest.importorskip("essos")
    from dataclasses import replace
    from essos.coils import Coils, CreateEquallySpacedCurves
    from vmex import VmecInput
    from vmex.core.single_stage import toroidal_flux

    inp = VmecInput.from_file(EXAMPLES / "data" / "input.minimal_seed_nfp2")
    rbc, zbs = inp.rbc.copy(), inp.zbs.copy()
    rbc[inp.ntor, 1] = zbs[inp.ntor, 1] = 0.195
    rbc[inp.ntor + 1, 1], zbs[inp.ntor + 1, 1] = 0.10, -0.10
    inp = replace(inp, rbc=rbc, zbs=zbs)
    coils = Coils(CreateEquallySpacedCurves(
        3, 2, 1.0, 0.5, n_segments=24, nfp=2, stellsym=True), np.full(3, 2.7e5))
    flux = toroidal_flux(inp, coils)
    theta = np.arange(512) * 2 * np.pi / 512
    m = np.arange(inp.rbc.shape[1])
    phase = np.outer(theta, m)
    rc, zs = inp.rbc.sum(axis=0), inp.zbs.sum(axis=0)
    r, z = np.cos(phase) @ rc, np.sin(phase) @ zs
    dr, dz = -np.sin(phase) @ (m * rc), np.cos(phase) @ (m * zs)
    points, tangent = np.stack((r, np.zeros_like(r), z), axis=-1), np.stack(
        (dr, np.zeros_like(dr), dz), axis=-1)
    gamma, dash, current = map(np.asarray, (coils.gamma, coils.gamma_dash, coils.currents))
    distance = np.linalg.norm(points[:, None, None, :] - gamma[None, :, :, :], axis=-1)
    potential = 1e-7 * np.mean(np.sum(
        current[None, :, None, None] * dash[None, :, :, :] / distance[..., None], axis=1), axis=1)
    # Increasing theta has normal -Y. Minus A.dl measures +phi flux (+Y at phi=0).
    flux_plus_phi = -float(np.sum(potential * tangent) * 2 * np.pi / theta.size)
    assert flux_plus_phi > 1e-6
    assert flux == pytest.approx(flux_plus_phi, rel=1e-9)


@pytest.mark.full  # nightly: one finite-beta VMEX + VCJ + ESSOS graph
def test_finite_beta_single_stage_optimization(tmp_path, monkeypatch):
    pytest.importorskip("essos")
    pytest.importorskip("virtual_casing_jax")
    # Keep this independent compile from filling a shared developer cache.
    monkeypatch.setenv("VMEX_COMPILATION_CACHE", "disabled")
    out = _run_example(
        EXAMPLES / "optimization" / "single_stage_optimization_finite_beta.py",
        tmp_path, timeout=1800)
    for diagnostic in ("[final] QA total", "(B_coils + B_plasma).n/B: area-weighted RMS",
                       "Volume-average beta = ", "Coil lengths", "Maximum curvature",
                       "Minimum |iota| = ", "Aspect ratio = "):
        assert diagnostic in out
    summary = json.loads(
        (tmp_path / "single_stage_optimization_finite_beta_summary.json").read_text())
    assert summary["met"] == (not summary["unmet"])
    assert summary["met"] or "did NOT meet its stated targets" in out
    for name in ("wout_single_stage_finite_beta_optimized.nc",
                 "single_stage_finite_beta_objectives.png",
                 "surface_single_stage_finite_beta_initial.vts",
                 "coils_single_stage_finite_beta_initial.vtu",
                 "surface_single_stage_finite_beta_optimized.vts",
                 "coils_single_stage_finite_beta_optimized.vtu"):
        assert (tmp_path / name).exists()


def test_field_query_examples_cover_inside_outside_and_vjps() -> None:
    """Keep the two runnable API examples explicit without another slow solve."""
    interior = (EXAMPLES / "vmex_get_B_gradB.py").read_text()
    exterior = (EXAMPLES / "vmex_get_B_outside_plasma.py").read_text()
    for source in (interior, exterior):
        for call in ("set_points_xyz", "set_points_flux", ".B()", ".absB()", ".gradB()", ".B_vjp(",
                     ".gradB_vjp(", ".gradgradB_vjp(", ".gradgradgradB_vjp("):
            assert call in source
        assert "VmecProblem.from_input" in source and "SimpleNamespace" not in source
    assert "get_points_flux" in interior
    assert "uses_virtual_casing" in exterior and "exterior_field" in exterior
    assert "ESSOS_biot_savart_LandremanPaulQA_beta0p5_bootstrap.json" in exterior


# Wall time here is XLA compilation of a few large graphs: the order-3 forward
# derivative plus one parameter adjoint per order. It is set by that structure,
# not by resolution or by the number of evaluated points, so a coarser smoke
# equilibrium does not move it. Taking those derivatives in flux coordinates at
# the root, rather than through the inverse map, cut it roughly in half: cold,
# on two cores, 2.8 min (interior) and 3.8 min (exterior), from 5.5 and 5.9.
# This lane runs with ``-n 2``, so a four-core runner gives each test that share.
@pytest.mark.full  # nightly: two bounded high-order field/VJP compilations
@pytest.mark.parametrize(("script", "message"), [
    ("vmex_get_B_gradB.py", "gradgradgradB VJP shapes"),
    ("vmex_get_B_outside_plasma.py", "uses virtual casing = True"),
])
def test_field_query_examples_run(script, message, tmp_path):
    if "outside" in script:
        pytest.importorskip("essos")
        pytest.importorskip("virtual_casing_jax")
    out = _run_example(EXAMPLES / script, tmp_path, timeout=600)
    assert message in out and "dof_names =" in out
    # A clean exit is not a field: a stalled inversion used to print NaN here.
    for label in (r"B \[T\]", r"\|B\| \[T\]", "largest VJP entries"):
        line = re.search(rf"^{label} = (.*)$", out, flags=re.MULTILINE)
        assert line is not None, label
        values = [float(v) for v in re.findall(r"[-+]?(?:\d[\d.]*(?:e[-+]?\d+)?|nan|inf)", line.group(1))]
        assert values and np.all(np.isfinite(values)) and np.any(np.abs(values) > 0.0), line.group(0)


def test_fieldline_example_uses_vmex_virtual_casing_and_actual_essos_coils() -> None:
    """Keep the integration path explicit without adding a slow solve to PR CI."""
    vacuum = (EXAMPLES / "vmex_fieldline_tracing_vacuum.py").read_text()
    finite = (EXAMPLES / "vmex_fieldline_tracing_finite_beta.py").read_text()
    for source in (vacuum, finite):
        for contract in ("BiotSavart", "field_in_flux_coordinates", "trace_field_lines",
                         "poincare_plot", "True boundary B.n/B"):
            assert contract in source
    assert 'plasma="vacuum"' in vacuum and "exterior_field" in vacuum
    assert "VmecExtender" in finite and "with_graded_quadrature" in finite
    assert "ESSOS_biot_savart_LandremanPaulQA_beta0p5_bootstrap.json" in finite


def test_single_stage_examples_use_general_surface_output_and_movie_colors() -> None:
    vacuum = (EXAMPLES / "optimization" / "single_stage_optimization.py").read_text()
    finite = (EXAMPLES / "optimization" / "single_stage_optimization_finite_beta.py").read_text()
    assert "from pyevtk" not in finite
    assert "surface_initial.to_vtk" in finite
    for source in (vacuum, finite):
        assert "MOVIE_SURFACE_COLOR" in source and "surface_color=" in source


def test_single_stage_examples_enforce_targets_and_fail_loudly() -> None:
    """Targets are constraints checked at the end; a missed one is a non-zero exit."""
    fixed = (EXAMPLES / "optimization" / "single_stage_optimization.py").read_text()
    auglag = (EXAMPLES / "optimization"
              / "single_stage_optimization_augmented_lagrangian.py").read_text()
    squares = (EXAMPLES / "optimization"
               / "single_stage_optimization_least_squares.py").read_text()
    free = (EXAMPLES / "optimization" / "single_stage_free_boundary_optimization.py").read_text()
    finite = (EXAMPLES / "optimization" / "single_stage_optimization_finite_beta.py").read_text()
    free_finite = (EXAMPLES / "optimization"
                   / "single_stage_free_boundary_optimization_finite_beta.py").read_text()
    assert "def hinge(" in fixed and 'method="L-BFGS-B"' in fixed
    assert "def augmented_lagrangian(" in auglag and 'method="L-BFGS-B"' in auglag
    for constraint in ("IOTA_CONSTRAINT", "ASPECT_CONSTRAINT", "NORMAL_FIELD_CONSTRAINT"):
        assert constraint in fixed and constraint in auglag and constraint in squares
    # One equilibrium solve and one scalar adjoint per trial in the two scalar
    # lanes: no residual Jacobian and no second residual callback.
    for source in (fixed, auglag):
        assert "jax_objective_from_state" in source
        assert "jax_value_and_grad" not in source and "jax_residual" not in source
    # The least-squares lane is the one that does ask for a Jacobian.
    assert "residual_and_jac" in squares and "least_squares(" in squares
    # The free-boundary pullback is host-eager; everything after the solve is jitted.
    assert "@jax.jit\ndef accepted_terms(" in free
    # Finite beta at 0.5% with a simple pressure and no current; no bootstrap.
    for source in (finite, free_finite):
        assert "TARGET_BETA = 0.005" in source and "PRESSURE_PROFILE = [1.0, -1.0]" in source
        assert "ncurr=1, curtor=0.0, ac=np.zeros(21)" in source
        for bootstrap in ("vmex.core.bootstrap", "RedlBootstrapMismatch", "KineticProfiles"):
            assert bootstrap not in source
    for source in (fixed, auglag, squares, free, finite, free_finite):
        assert "did NOT meet its stated targets" in source
        assert "if unmet and not ci_smoke:\n    raise SystemExit(1)" in source
        assert "_summary.json" in source


# Cold, on two cores, the finite-beta script takes 1.4 min; most of it is the
# virtual-casing and tracing compilations, and this lane runs with ``-n 2``.
# Nothing here changed, so this budget stays where it is: 300 s is the value
# that timed out on a runner.
@pytest.mark.full  # nightly: two bounded ESSOS tracing integrations
@pytest.mark.parametrize(("script", "message", "output"), [
    ("vmex_fieldline_tracing_vacuum.py", "VMEX exterior API outside", "vmex_fieldline_tracing_vacuum.png"),
    ("vmex_fieldline_tracing_finite_beta.py", "VMEX coil + virtual-casing field outside",
     "vmex_fieldline_tracing_finite_beta.png"),
])
def test_vmex_fieldline_tracing_examples(script, message, output, tmp_path):
    pytest.importorskip("essos")
    pytest.importorskip("virtual_casing_jax")
    out = _run_example(EXAMPLES / script, tmp_path, timeout=600)
    assert message in out
    if "finite_beta" in script:
        alignment = re.search(r"Boundary field alignment = ([0-9.eE+-]+)", out)
        assert alignment is not None and float(alignment.group(1)) > 0.9
        bounded = re.search(r"Exterior trace QA: (\d+)/(\d+) lines remained", out)
        assert bounded is not None and int(bounded.group(1)) > 0
    assert (tmp_path / output).stat().st_size > 10_000


# Smoke on one office core, mostly XLA compilation of two traces.
@pytest.mark.full
def test_vmex_essos_tracing_to_wall_example(tmp_path):
    pytest.importorskip("essos")
    out = _run_example(EXAMPLES / "vmex_essos_tracing_to_wall.py", tmp_path, timeout=900)
    assert "max |dB|/|B|" in out and "strike the wall" in out
    assert re.search(r"stay inside +\d+ of 8", out)
    assert (tmp_path / "vmex_essos_tracing_to_wall.webp").stat().st_size > 10_000


def test_vmex_mrx_comparison_example(tmp_path):
    """The MRX comparison exits cleanly without MRX installed.

    No CI lane installs ``mrx``, so there the script prints the install
    command and stops before solving (seconds).  Where MRX is present the smoke
    pass solves a 9/17-surface case, takes one Newton step on a coarse mesh
    and draws the figure.
    """
    out = _run_example(EXAMPLES / "vmex_mrx_comparison.py", tmp_path, timeout=1200)
    if "MRX is not installed" in out:
        assert 'pip install "git+https://github.com/ToBlick/mrx@' in out
        return
    assert "VMEX: iota axis/edge" in out
    assert "force residual" in out and "|B| difference" in out
    figure = tmp_path / "output_vmex_mrx_comparison" / "vmex_mrx_comparison.png"
    assert figure.stat().st_size > 10_000


@pytest.mark.parametrize("name", ["database", "differentiable"])
def test_machine_learning_examples(name, tmp_path):
    """Both design examples write their database or history and a figure."""
    _run_example(EXAMPLES / "machine_learning" / f"{name}_optimization.py", tmp_path, timeout=600)
    output = tmp_path / "results" / "machine_learning"
    if name == "database":
        with np.load(output / "database.npz", allow_pickle=False) as data:
            assert data["X"].shape[1] == 6 and np.abs(data["selected"]).max() <= 1.0
            assert np.isfinite(data["Y"][0]).all() and data["Y"].shape[1] == 4
        assert (output / "input.database_selected").is_file()
        assert (output / "database.png").is_file()
    else:
        with np.load(output / "differentiation.npz", allow_pickle=False) as data:
            assert np.abs(data["x_history"]).max() <= 1.0
            assert data["loss_history"][-1] < data["loss_history"][0]
        assert (output / "differentiation.png").is_file()


@pytest.mark.full  # optional NEARAX dependency
def test_nearax_to_vmex_optimization_example(tmp_path):
    """NEARAX QA seed with third-order boundary correction into VMEX solve and QS optimization."""
    pytest.importorskip("nearax")
    script = EXAMPLES / "nearax_to_vmex_optimization.py"
    out = _run_example(script, tmp_path, timeout=600)
    assert "NEARAX solve" in out
    assert "Initial VMEX solve" in out
    assert "min_|iota|=" in out
    assert not (tmp_path / "nearax_to_vmex_optimization_summary.png").exists()
    match = re.search(
        r"NEARAX seed \(VMEX\):.*QS=([0-9.eE+-]+).*?Optimized\s+\(VMEX\):.*QS=([0-9.eE+-]+)",
        out,
        re.DOTALL,
    )
    assert match is not None, out
    seed_qs, opt_qs = float(match.group(1)), float(match.group(2))
    assert np.isfinite(seed_qs) and np.isfinite(opt_qs) and opt_qs < seed_qs
