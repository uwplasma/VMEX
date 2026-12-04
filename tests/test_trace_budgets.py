"""Compile-budget guards for the solver lanes and the cold python-API solve.

Two creep modes have historically surfaced as user-visible cold-start
regressions months after the commit that caused them (most recently the
0.3-class -> 0.8-class CLI start repaired in #227):

- **lane-HLO creep** — the traced iteration lanes accrete ops until their
  compile time dominates the start; and
- **eager-dispatch creep** — host-eager setup/export code dispatches more
  and more single-op XLA programs (``jit(copy)``, ``jit(multiply)``, ...)
  outside the jitted passes.

Both are pinned here against measured budgets with generous (~25%)
headroom, DESC-benchmark style, so a regression fails CI loudly at the
offending commit instead of surfacing as a complaint later.  Neither guard
needs an XLA compile in-process: the lane guard stops at StableHLO
lowering, and the dispatch guard counts compile log records inside one
short subprocess solve (measured ~3 s), keeping the module honest about
cold-start state without slowing the fast lanes.

When a budget trips because of *deliberate* new physics or lane structure,
re-measure (instructions at each constant) and move the constant in the
same commit, stating the new measured value.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

from vmex.core import solver
from vmex.core.input import VmecInput

ROOT = Path(__file__).resolve().parents[1]
SOLOVEV_DECK = ROOT / "examples" / "data" / "input.solovev"

#: StableHLO text-size ceilings for the two production iteration lanes,
#: lowered on the solovev deck's own resolution (ns=11, mpol=6, ntor=0).
#: Text size is a deliberately blunt but stable proxy for traced-graph
#: size: op creep in ``_make_body`` grows it roughly linearly, and it needs
#: no XLA compile to evaluate.  Measured 2026-09-01 at 03011303 (jax
#: 0.11.1, CPU, x64): ``_block_lane`` 504,324 chars, ``_while_lane``
#: 520,957 chars; ceilings are measured + ~25%.  Re-measure with
#: ``lane.lower(carry, rt).as_text()`` (see ``_lane_operands`` below).
_LANE_STABLEHLO_CEILINGS = {
    "_block_lane": 630_000,
    "_while_lane": 650_000,
}
#: A lane this size cannot legitimately shrink an order of magnitude; a
#: sub-floor text means the metric itself degenerated (wrong carry, stub
#: lowering), not that the lane got cheap.
_LANE_STABLEHLO_FLOOR = 100_000

#: Total XLA programs compiled by ONE cold python-API solve — the jitted
#: lanes plus every eager single-op dispatch of the setup/export/printout
#: passes.  Two decks: ``solve`` on the single-grid solovev deck, and the
#: two-rung ``solve_multigrid`` ladder on circular_tokamak, which is where
#: per-rung dispatch repeats.  Measured 2026-09-20 at 88410b64 (jax 0.11.1,
#: CPU, x64, persistent compilation cache disabled), before and after the
#: setup lane of #S1: solovev 98 -> 7, circular_tokamak ladder 152 -> 37;
#: stable across repeat runs.  Ceilings are the measured value with room for
#: one or two new lanes, and the circular_tokamak one additionally holds the
#: review's own gate for this work (under 60).  Re-measure by running
#: ``_COMPILE_COUNT_SCRIPT`` below by hand.
_COLD_SOLVE_PROGRAM_BUDGETS = {
    ("input.solovev", "solve"): 15,
    ("input.circular_tokamak", "ladder"): 50,
}

QA_SEED_DECK = ROOT / "examples" / "data" / "input.minimal_seed_nfp2"

#: XLA programs compiled while CONSTRUCTING the QA_optimization smoke
#: problem (the ``VMEX_EXAMPLES_CI=1`` configuration of
#: ``examples/optimization/QA_optimization.py``): the seed preflight solve
#: plus its eager setup dispatch, and nothing derivative-shaped — the
#: ``refine=False`` deferral means construction also runs ZERO fixed-point
#: refinements, pinned exactly below rather than by headroom.  Measured
#: 2026-09-02 at 510a2073 (jax 0.11.1, CPU, x64, persistent compilation
#: cache disabled): 246 programs; ceiling is measured + ~25%.  Re-measure
#: by running ``_OPTIMIZATION_STARTUP_SCRIPT`` below by hand.
_PROBLEM_STARTUP_PROGRAM_CEILING = 310
#: New XLA programs per LATER trial-point objective evaluation.  The
#: per-trial path (status solve + scalar-loss lane) is fully
#: content-keyed, so a steady-state trial must reuse every executable of
#: the earlier ones — an exact zero, not a headroom budget.  The one
#: exception is the second trial: the first trial to consume a stored
#: refinement correction evaluates ``_preconditioned_residual_lane``
#: standalone (outside ``_refine_step_core``) and may compile exactly that
#: one program.  Measured 2026-09-02 as above: second trial 1, third 0.
_SECOND_TRIAL_NEW_PROGRAM_CEILING = 1
_STEADY_TRIAL_NEW_PROGRAMS = 0


@pytest.fixture(scope="module")
def _lane_operands():
    """The exact ``lane(carry, rt)`` operands a solovev CLI solve dispatches."""
    inp = VmecInput.from_file(str(SOLOVEV_DECK))
    rt = solver.prepare_runtime(inp, solver.resolution_from_input(inp))
    time_step0, _ = solver._loop_driver_config(inp)
    carry = jax.tree.map(
        jnp.array,
        solver._initial_carry(
            solver._initial_state(rt.setup), rt, ijacob=0,
            time_step0=time_step0,
        ),
    )
    return carry, rt


@pytest.mark.parametrize("lane_name", sorted(_LANE_STABLEHLO_CEILINGS))
def test_lane_stablehlo_size_stays_under_budget(_lane_operands, lane_name):
    """Lowering only — no XLA compile — so the fast guard stays fast."""
    carry, rt = _lane_operands
    text = getattr(solver, lane_name).lower(carry, rt).as_text()
    assert "func.func public @main" in text  # a real lowered module
    size = len(text)
    assert _LANE_STABLEHLO_FLOOR < size, (
        f"{lane_name}: StableHLO shrank to {size} chars — the lowering is "
        "degenerate, or the lane got structurally cheaper; re-measure and "
        "move both the ceiling and this floor."
    )
    assert size <= _LANE_STABLEHLO_CEILINGS[lane_name], (
        f"{lane_name}: StableHLO grew to {size} chars, over the "
        f"{_LANE_STABLEHLO_CEILINGS[lane_name]}-char budget. If the growth "
        "is deliberate, re-measure and move the constant in this commit; "
        "otherwise an op crept into the traced iteration body."
    )


# The counter follows the repo-external measurement pattern: install a
# ``logging.Handler`` on ``logging.getLogger("jax")`` AFTER importing vmex
# (vmex configures JAX logging on import), enable ``jax_log_compiles`` for
# the duration, and count the per-program ``Finished XLA compilation of``
# records that jax's dispatch logger emits (jax >= 0.10 wording).  The
# persistent compilation cache is disabled so a warm on-disk cache cannot
# hide (or skip) compile records.
_COMPILE_COUNT_SCRIPT = """\
import logging
import sys

import vmex as vj
import jax

vj.configure()  # before the handler: configure() sets JAX logging


class CompileCounter(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.count = 0

    def emit(self, record):
        if "Finished XLA compilation of" in record.getMessage():
            self.count += 1


counter = CompileCounter()
jax_logger = logging.getLogger("jax")
jax_logger.addHandler(counter)
jax_logger.setLevel(logging.INFO)  # compile records log at WARNING
jax.config.update("jax_log_compiles", True)
jax.config.update("jax_enable_compilation_cache", False)

inp = vj.VmecInput.from_file(sys.argv[1])
if sys.argv[2] == "ladder":
    from vmex.core.multigrid import solve_multigrid

    result = solve_multigrid(inp, raise_on_max_iterations=False)
else:
    result = vj.solve(inp)
assert result.converged, "budget solve did not converge"
print("COMPILED_PROGRAMS:", counter.count)
"""


@pytest.mark.parametrize(
    ("deck_name", "entry"), sorted(_COLD_SOLVE_PROGRAM_BUDGETS))
def test_cold_solve_compiled_program_count_stays_under_budget(deck_name, entry):
    """One cold subprocess solve, so suite order cannot pre-warm any cache.

    Unmarked by convention: each probe measures ~10 s (interpreter +
    imports + the solve), inside the repo's unmarked-medium band (compare
    ``tests/test_cli.py``); the ``pr-fast`` manifest lane excludes this
    module.
    """
    ceiling = _COLD_SOLVE_PROGRAM_BUDGETS[(deck_name, entry)]
    deck = ROOT / "examples" / "data" / deck_name
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(ROOT), env.get("PYTHONPATH", "")) if part
    )
    proc = subprocess.run(
        [sys.executable, "-c", _COMPILE_COUNT_SCRIPT, str(deck), entry],
        capture_output=True, text=True, timeout=900, cwd=ROOT, env=env,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    match = re.search(r"COMPILED_PROGRAMS: (\d+)", proc.stdout)
    assert match, proc.stdout + proc.stderr
    count = int(match.group(1))
    assert 0 < count, "no compile records — the log-capture pattern broke"
    assert count <= ceiling, (
        f"a cold {deck_name} {entry} compiled {count} XLA programs, over "
        f"the {ceiling}-program budget. New eager single-op dispatch crept "
        "into the setup/export/printout passes (see #227); jit the new "
        "pass, or re-measure and move the constant if the growth is "
        "deliberate."
    )


# The construction below is examples/optimization/QA_optimization.py under
# VMEX_EXAMPLES_CI=1, inlined constant-for-constant (MAX_MODE=1 smoke,
# MINIMUM_MPOL=5) so the guard cannot drift from the example silently and
# needs no example import machinery.  Same log-capture pattern as
# ``_COMPILE_COUNT_SCRIPT``; ``_refine_fixed_point`` is additionally
# counted because the startup contract is one seed solve WITHOUT the
# fixed-point anchor (the refine=False deferral) — a refinement here would
# stall the first user-visible output behind an adjoint-grade Newton solve.
_OPTIMIZATION_STARTUP_SCRIPT = """\
import logging
import sys
from dataclasses import replace

import numpy as np

import vmex as vj  # must precede the handler: import configures JAX logging
from vmex import optimize as opt
import vmex.core.implicit as imp
import jax
import jax.numpy as jnp


class CompileCounter(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.count = 0

    def emit(self, record):
        if "Finished XLA compilation of" in record.getMessage():
            self.count += 1


counter = CompileCounter()
jax_logger = logging.getLogger("jax")
jax_logger.addHandler(counter)
jax_logger.setLevel(logging.INFO)  # compile records log at WARNING
jax.config.update("jax_log_compiles", True)
jax.config.update("jax_enable_compilation_cache", False)

refine_calls = []
_real_refine = imp._refine_fixed_point


def counting_refine(*args, **kwargs):
    refine_calls.append(1)
    return _real_refine(*args, **kwargs)


imp._refine_fixed_point = counting_refine

inp = vj.VmecInput.from_file(sys.argv[1])
rbc, zbs = inp.rbc.copy(), inp.zbs.copy()
rbc[inp.ntor - 1, 1], zbs[inp.ntor - 1, 1] = -0.05, 0.05
inp = replace(inp, rbc=rbc, zbs=zbs)

qs = opt.QuasisymmetryRatioResidual(
    np.linspace(0.1, 1.0, 10), helicity_m=1, helicity_n=0)


def iota_floor(state, rt):
    return jnp.maximum(0.42 - opt.min_abs_iota(state, rt), 0.0)


terms = [(qs, 0.0, 1.0), (opt.aspect_ratio, 5.0, 1.0),
         (iota_floor, 0.0, 10.0), (opt.magnetic_well, 0.01, 1.0)]


def loss(state, rt):
    rows = opt.residuals_from_tuples(state, rt, terms)
    return 0.5 * jnp.vdot(rows, rows)


mpol = 5  # smoke: max(MAX_MODE + 2, MINIMUM_MPOL) with MAX_MODE=1
inp = replace(inp, delt=0.5).change_resolution(
    mpol=mpol, ntor=mpol, ntheta=2 * mpol + 6, nzeta=2 * mpol + 4)
problem = opt.VmecProblem.from_loss(
    inp, loss, max_mode=1, use_ess=True, ess_alpha=1.2)
print("CONSTRUCTION_PROGRAMS:", counter.count)
print("CONSTRUCTION_REFINES:", len(refine_calls))

step = 1.0e-3 * problem.scales
values = [float(problem.fun(problem.x0 + k * step)) for k in (1.0,)]
after_first_trial = counter.count
values.append(float(problem.fun(problem.x0 + 2.0 * step)))
after_second_trial = counter.count
values.append(float(problem.fun(problem.x0 + 3.0 * step)))
assert all(np.isfinite(v) for v in values), values
print("SECOND_TRIAL_NEW_PROGRAMS:", after_second_trial - after_first_trial)
print("THIRD_TRIAL_NEW_PROGRAMS:", counter.count - after_second_trial)
"""


def test_problem_construction_compile_budget_and_no_refinement():
    """One cold subprocess, so suite order cannot pre-warm any cache.

    Pins the optimization cold start end to end: constructing the
    QA_optimization smoke problem compiles at most the budgeted program
    count and runs zero fixed-point refinements (the seed preflight only
    validates the solve — the first derivative evaluation pays the anchor,
    under the compile heartbeat), the second trial-point objective
    evaluation compiles at most the one warm-seed residual lane, and a
    third compiles nothing at all.  Unmarked but heavier than the
    cold-solve probe (measured ~40 s: one construction solve plus three
    trial solves); the ``pr-fast`` lane excludes this module.
    """
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(ROOT), env.get("PYTHONPATH", "")) if part
    )
    proc = subprocess.run(
        [sys.executable, "-c", _OPTIMIZATION_STARTUP_SCRIPT,
         str(QA_SEED_DECK)],
        capture_output=True, text=True, timeout=600, cwd=ROOT, env=env,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    keys = ("CONSTRUCTION_PROGRAMS", "CONSTRUCTION_REFINES",
            "SECOND_TRIAL_NEW_PROGRAMS", "THIRD_TRIAL_NEW_PROGRAMS")
    matches = {key: re.search(rf"{key}: (\d+)", proc.stdout) for key in keys}
    assert all(matches.values()), proc.stdout + proc.stderr
    values = {key: int(match.group(1)) for key, match in matches.items()}
    assert 0 < values["CONSTRUCTION_PROGRAMS"], (
        "no compile records — the log-capture pattern broke"
    )
    assert values["CONSTRUCTION_REFINES"] == 0, (
        f"problem construction ran {values['CONSTRUCTION_REFINES']} "
        "fixed-point refinements; the refine=False seed preflight must "
        "never pay for the derivative anchor (see optimize.py's factory)."
    )
    assert values["CONSTRUCTION_PROGRAMS"] <= _PROBLEM_STARTUP_PROGRAM_CEILING, (
        f"constructing the QA smoke problem compiled "
        f"{values['CONSTRUCTION_PROGRAMS']} XLA programs, over the "
        f"{_PROBLEM_STARTUP_PROGRAM_CEILING}-program budget. Eager "
        "dispatch or a fresh per-call jit crept into problem "
        "construction; stage it, or re-measure and move the constant if "
        "the growth is deliberate."
    )
    assert (values["SECOND_TRIAL_NEW_PROGRAMS"]
            <= _SECOND_TRIAL_NEW_PROGRAM_CEILING), (
        f"a second trial-point evaluation compiled "
        f"{values['SECOND_TRIAL_NEW_PROGRAMS']} new XLA programs, over "
        "the one-program warm-seed allowance (see the constant's note); "
        "a fresh per-call jit or an identity-keyed cache crept into the "
        "per-trial path."
    )
    assert values["THIRD_TRIAL_NEW_PROGRAMS"] == _STEADY_TRIAL_NEW_PROGRAMS, (
        f"a third trial-point evaluation compiled "
        f"{values['THIRD_TRIAL_NEW_PROGRAMS']} new XLA programs; a "
        "steady-state trial must reuse every executable of the earlier "
        "trials — a fresh per-call jit or an identity-keyed cache crept "
        "into the per-trial path."
    )


#: New XLA programs when the JAX lanes run concretely right after the host
#: derivative of the same problem (small solovev deck below).  Concrete
#: ``jax_value_and_grad`` calls return the host lane's certified pair, so
#: the only new programs are the host lane's own warm-start predictor
#: (``jit(predicted_state)``, 0.06 s) and one scalar glue program.
#: Measured 2026-09-13 (jax 0.9.2: 1 program; jax 0.11.1: 2), CPU, x64,
#: persistent compilation cache disabled; ``jax.value_and_grad(jax_fun)``
#: then compiles 1 (``jit(multiply)``) and a repeated call 0.  Before, the
#: first call compiled ``jit(residual_value_and_gradient)``, which inlines
#: the block Jacobian again: 28.8 s on this deck, 41.6 s (QA) and 71.0 s
#: (QI) on the A1 benchmark rows.
_JAX_LANE_AFTER_HOST_PROGRAM_CEILING = 2
_JAX_GRAPH_AFTER_HOST_PROGRAM_CEILING = 1
#: The full-jit reference: ``jax.jit(jax.value_and_grad(loss))`` with the
#: equilibrium solve as the solver's ``lax.while_loop`` lane inside the
#: implicit rule (the existing adjoint as its backward) and no host
#: callback.  One program (``jit(loss)``, 9-12 s) and zero on a warm call,
#: both jax versions.  It matches the host lane to 5.8e-11 (value) and
#: 1.4e-11 (gradient) at the default ``refine_tol=1e-10`` when its loop
#: runs to ``ftol=1e-20``; at the config's own ``ftol=1e-10`` it stops at
#: 3.2e-7, and the remaining gap is the host root's refinement tolerance
#: (1.8e-13 / 2.3e-14 at ``refine_tol=1e-13``, loop ``ftol=1e-24``).
_FULL_JIT_PROGRAMS = 1
_FULL_JIT_HOST_AGREEMENT = 1.0e-10

_JAX_LANE_SCRIPT = """\
import dataclasses
import functools
import json
import logging

import numpy as np

import vmex  # must precede the handler: import configures JAX logging
from vmex import optimize as opt
from vmex.core import implicit as imp, solver
from vmex.core.input import VmecInput
import jax
import jax.numpy as jnp


class CompileCounter(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.names = []
        self.signatures = []

    def emit(self, record):
        message = record.getMessage()
        if "Finished XLA compilation of" in message:
            self.names.append(message.split("Finished XLA compilation of ")[1]
                              .rsplit(" in ", 1)[0])
        elif (message.startswith("Compiling ")
              and " with global shapes and types " in message):
            name, shapes = message[len("Compiling "):].split(
                " with global shapes and types ", 1)
            self.signatures.append((name, shapes.split(". Argument mapping")[0]))


counter = CompileCounter()
jax_logger = logging.getLogger("jax")
jax_logger.addHandler(counter)
jax_logger.setLevel(logging.INFO)  # compile records log at WARNING
jax.config.update("jax_log_compiles", True)
jax.config.update("jax_enable_compilation_cache", False)

inp = VmecInput.from_file("examples/data/input.solovev")
inp = dataclasses.replace(
    inp.change_resolution(mpol=3, ntor=0, ntheta=12, nzeta=4),
    ns_array=np.asarray([5]), ftol_array=np.asarray([1.0e-10]),
    niter_array=np.asarray([1000]))
terms = [(opt.aspect_ratio, 4.0, 1.0), (opt.magnetic_well, 0.05, 1.0),
         (opt.max_elongation, 1.0, 1.0)]  # the last two depend on the interior
problem = opt.VmecProblem.from_tuples(inp, terms, max_mode=1, use_ess=False)
x0 = jnp.asarray(problem.x0)
report = {}


def new_programs(name, function):
    start = len(counter.names)
    result = function()
    report[name] = counter.names[start:]
    return result


def relative(pair, reference):
    value, gradient = (np.asarray(item, dtype=float) for item in pair)
    return max(float(abs(value - reference[0]) / abs(reference[0])),
               float(np.linalg.norm(gradient - reference[1])
                     / np.linalg.norm(reference[1])))


host = problem.value_and_grad(problem.x0)
jax_pair = new_programs("jax_lane", lambda: problem.jax_value_and_grad(x0))
graph_pair = new_programs(
    "graph", lambda: jax.value_and_grad(problem.jax_fun)(x0))
new_programs("repeat", lambda: problem.jax_value_and_grad(x0))
report["jax_rel"] = relative(jax_pair, host)
report["graph_rel"] = relative(graph_pair, host)

# Later host trials must reuse the commitment-sensitive lanes: one compile
# per argument signature, whatever commitment the trial's seed arrives with.
for step in (1.0e-3, 2.0e-3):
    problem.value_and_grad(problem.x0 + step)
report["signatures"] = {}
for lane in ("jit(_block_lane)", "jit(_constraint_baselines_lane)",
             "jit(predicted_state)"):
    counts = {}
    for name, shapes in counter.signatures:
        if name == lane:
            counts[shapes] = counts.get(shapes, 0) + 1
    report["signatures"][lane] = sorted(counts.values())

# Full-jit reference: the same objective with the host callback replaced by
# the solver's while-loop lane inside the implicit rule.
cfg = problem.metadata["config"]
rows_of = problem.metadata["jax_residual_from_state"]
mask = jax.tree.map(jnp.asarray, imp._fixed_boundary_dof_mask(cfg))
time_step0, _ = solver._loop_driver_config(cfg.inp)


@functools.partial(jax.custom_vjp, nondiff_argnums=(1,))
def traced_solve(params, config):
    return traced_solve_fwd(params, config)[0]


def traced_solve_fwd(params, config):
    runtime = dataclasses.replace(
        imp.runtime_from_params(params, config), ftol=jnp.asarray(1.0e-20))
    carry = solver._initial_carry(
        solver._initial_state(runtime.setup), runtime, ijacob=0,
        time_step0=time_step0)
    carry = solver._while_lane(jax.tree.map(jnp.array, carry), runtime)
    return carry.state, (params, carry.state, mask)


def traced_solve_bwd(config, residuals, cotangent):
    return (imp._solve_implicit_bwd(config, residuals, cotangent)[0],)


traced_solve.defvjp(traced_solve_fwd, traced_solve_bwd)
imp.solve_implicit = traced_solve
state_runtime = problem.metadata["jax_state_runtime"]


def loss(x):
    state, runtime = state_runtime(x)
    rows = rows_of(state, runtime)
    return 0.5 * jnp.vdot(rows, rows)


full_jit = jax.jit(jax.value_and_grad(loss))
report["callbacks"] = "callback" in str(jax.make_jaxpr(full_jit)(x0))
full_pair = new_programs("full_jit", lambda: full_jit(x0))
new_programs("full_jit_warm", lambda: full_jit(x0))
report["full_jit_rel"] = relative(full_pair, host)
print("REPORT:", json.dumps(report))
"""


def test_jax_lanes_reuse_host_executables_and_full_jit_reference_agrees():
    """One cold subprocess (~1-2 min: a host derivative and one full-jit compile).

    Pins B4's lane sharing — after the host derivative, the concrete JAX
    value-and-gradient lanes return the host pair exactly and compile no
    second copy of the Jacobian — and the full-jit reference the host lane
    is checked against: one program, no callback, no warm recompile, and
    agreement to ``_FULL_JIT_HOST_AGREEMENT``.  The budgets are the CPU's.
    """
    env = dict(os.environ, JAX_PLATFORMS="cpu")
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(ROOT), env.get("PYTHONPATH", "")) if part
    )
    proc = subprocess.run(
        [sys.executable, "-c", _JAX_LANE_SCRIPT],
        capture_output=True, text=True, timeout=900, cwd=ROOT, env=env,
    )
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-4000:]
    match = re.search(r"REPORT: (\{.*\})", proc.stdout)
    assert match, proc.stdout[-4000:] + proc.stderr[-4000:]
    report = json.loads(match.group(1))
    assert not any("residual_value_and_gradient" in name
                   for name in report["jax_lane"] + report["graph"]), report
    assert len(report["jax_lane"]) <= _JAX_LANE_AFTER_HOST_PROGRAM_CEILING, report
    assert len(report["graph"]) <= _JAX_GRAPH_AFTER_HOST_PROGRAM_CEILING, report
    assert report["repeat"] == [], report
    assert report["jax_rel"] == 0.0 and report["graph_rel"] == 0.0, report
    assert not report["callbacks"], report
    assert 0 < len(report["full_jit"]) <= _FULL_JIT_PROGRAMS, report
    assert report["full_jit_warm"] == [], report
    assert report["full_jit_rel"] <= _FULL_JIT_HOST_AGREEMENT, report
    # Compiles per argument signature over the construction solve and three
    # host trials: the baselines lane, the perturbation predictor and the
    # block lane each compile once.  The block lane compiled twice before
    # #315 moved the host trial solves out of the callback's device context
    # (measured 2026-09-14, jax 0.9.2 and 0.11.1).
    signatures = report["signatures"]
    assert signatures["jit(_constraint_baselines_lane)"] == [1], report
    assert signatures["jit(predicted_state)"] == [1], report
    assert signatures["jit(_block_lane)"] == [1], report
