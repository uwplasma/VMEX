"""Ownership and reporting gates for the test manifest."""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import test_manifest  # noqa: E402
import ci_scope  # noqa: E402


def test_ci_scope_narrows_lanes_only_for_attributable_changes() -> None:
    """Lane narrowing is an optimisation, so every doubt returns the full matrix."""
    entries = [
        {"lane": "a-free", "selector": "pr-parity-a1"},
        {"lane": "c2", "selector": "pr-parity-c2"},
        {"lane": "c4", "selector": "pr-parity-c4"},
    ]
    everything = ci_scope.select_lanes(["vmex/core/solver.py"], entries)
    assert everything == entries, "package code must keep every lane"
    for path in (".github/workflows/ci.yml", "tools/ci_scope.py", "pyproject.toml"):
        assert ci_scope.select_lanes([path], entries) == entries, path
    assert ci_scope.select_lanes(
        ["vmex/core/solver.py", "tests/test_fastion.py"], entries
    ) == entries, "a mixed change keeps every lane"

    # A test module runs the lanes that own it, and nothing else.
    lanes = ci_scope.needed_lanes(["tests/test_fastion.py"])
    assert lanes and lanes < {entry["selector"] for entry in entries} | lanes
    assert "pr-parity-c4" in lanes
    assert ci_scope.needed_lanes(["tests/test_fastion.py"]) == lanes
    # A selector lane that runs nodes of a module it does not own runs on its
    # changes too (test_device.py nodes are selected by pr-device).
    assert "pr-device" in ci_scope.needed_lanes(["tests/test_device.py"])

    # Examples are attributed through the tests that name them.
    assert ci_scope.needed_lanes(["examples/optimization/QA_optimization.py"])

    # A new benchmark nothing names still inherits the lanes of every test that
    # imports the package, which is the safe direction to err in.
    assert ci_scope.needed_lanes(["benchmarks/_brand_new_probe.py"]) == ci_scope.needed_lanes(
        ["benchmarks/_another_new_probe.py"]
    )
    # A module the manifest does not own gives no ownership to narrow by.
    assert ci_scope.needed_lanes(["tests/test_not_in_the_manifest.py"]) is None
    # Data files under a narrowable prefix need no numerical lane.
    assert ci_scope.needed_lanes(["docs/_static/figures/figures.json"]) == set()

    # Root prose is narrowable wherever it lives, because prose rides
    # along with almost every change and cannot alter what the package
    # computes. It still runs the lanes owning the guards that read it.
    prose_lanes = ci_scope.needed_lanes(["README.md"])
    assert prose_lanes is not None and "pr-parity-c2" in prose_lanes
    mixed = ci_scope.needed_lanes(
        ["examples/optimization/single_stage_optimization.py", "README.md"]
    )
    assert mixed is not None and mixed >= prose_lanes, (
        "a change carrying prose must still run the prose's guards"
    )
    # Prose alongside package code keeps the full matrix.
    assert ci_scope.needed_lanes(["vmex/core/solver.py", "README.md"]) is None


def test_ci_scope_attributes_package_changes_to_the_lanes_that_execute_them() -> None:
    """A changed function needs the lanes that ran its body on main; doubt keeps every lane."""
    before = "X = 1\n\n\ndef f():\n    return 1\n\n\ndef g():\n    return 2\n"
    changed_f = before.replace("return 1", "return 3")
    assert ci_scope.touched_functions(before, changed_f) == {"f"}
    assert ci_scope.touched_functions(before, before + "\n\ndef h():\n    return 4\n") == set()
    assert ci_scope.touched_functions(before, before.replace("X = 1", "X = 2")) == {ci_scope.MODULE}
    assert ci_scope.touched_functions(before, before.replace("    return 1", "    # why\n    return 1")) == set()
    assert ci_scope.touched_functions(None, before) == set()
    # A '#' line inside a string literal is code; a real comment is not.
    deck = 'def d():\n    return """\n# NS_ARRAY = 16\n"""\n'
    assert ci_scope.touched_functions(deck, deck.replace("16", "32")) == {"d"}

    # Lane a ran the body of f (line 5), lane b that of g (line 9), lane c neither.
    executed = {"a": {"vmex/m.py": {1, 4, 5}}, "b": {"vmex/m.py": {1, 8, 9}}, "c": {}}

    def lanes(after, path="vmex/m.py", main=before):
        return ci_scope.package_lanes({path: (before, after)}, executed, lambda _: main)

    assert lanes(changed_f) == {"a"}
    assert lanes(before.replace("return 2", "return 5")) == {"b"}
    assert lanes(before.replace("X = 1", "X = 2")) == {"a", "b"}
    assert lanes(changed_f, path="vmex/other.py") == set(), "no parity lane imports it"
    assert lanes(changed_f, path="vmex/core/solver.py") is None, "the solver core keeps every lane"
    assert lanes(changed_f, main="X = 1\n") is None, "main does not have f yet"

    entries = [
        {"lane": "a", "selector": "pr-parity-a1"},
        {"lane": "b", "selector": "pr-parity-c2"},
        {"lane": "c", "selector": "pr-parity-c1"},
    ]

    def select(paths, picked=frozenset({"a"})):
        return ci_scope.select_lanes(paths, entries, package=lambda _: picked)

    assert select(["vmex/m.py"]) == entries[:1]
    assert select(["vmex/m.py", "tests/test_agni.py"]) == [entries[0], entries[2]]
    assert select(["vmex/m.py", "pyproject.toml"]) == entries
    assert select(["vmex/m.py"], picked=None) == entries
    # Coverage omits the optional-extra drivers; the tests that name one own it
    # (test_agni.py runs in pr-parity-c1).
    driver = select(["vmex/core/agni.py"])
    assert entries[2] in driver and entries[0] not in driver


def test_ci_scope_reads_main_coverage_and_keeps_unmeasured_lanes(tmp_path, monkeypatch, capsys) -> None:
    from coverage import CoverageData

    data = CoverageData(basename=str(tmp_path / "coverage.parity-x"))
    data.add_lines({"vmex/core/cli.py": [1]})
    data.write()
    entries = json.dumps([{"lane": "x", "selector": "pr-parity-c2"}, {"lane": "y", "selector": "pr-parity-c1"}])
    monkeypatch.setattr(sys, "stdin", type("Stdin", (), {"buffer": io.BytesIO(b"vmex/core/cli.py")})())
    args = ["--matrix", entries, "--coverage", str(tmp_path), "--measured-at", "HEAD", "--base", "HEAD"]
    assert ci_scope.main(args) == 0
    # cli.py is unchanged against HEAD, so only the lane without coverage runs.
    assert 'matrix=[{"lane":"y"' in capsys.readouterr().out


def test_ci_scope_runs_every_lane_without_main_coverage(tmp_path, monkeypatch, capsys) -> None:
    """Expired or missing artifacts of main must widen the selection, never narrow it."""
    entries = [{"lane": "x", "selector": "pr-parity-c2"}, {"lane": "y", "selector": "pr-parity-c1"}]
    attribution = ["--measured-at", "HEAD", "--base", "HEAD", "--coverage"]
    # A failed download leaves no coverage arguments, an empty directory, or none at all.
    for extra in ([], attribution + [str(tmp_path)], attribution + [str(tmp_path / "absent")]):
        monkeypatch.setattr(sys, "stdin", type("Stdin", (), {"buffer": io.BytesIO(b"vmex/core/cli.py")})())
        assert ci_scope.main(["--matrix", json.dumps(entries), *extra]) == 0
        assert f"matrix={json.dumps(entries, separators=(',', ':'))}" in capsys.readouterr().out


def test_ci_workflow_gates_pull_requests_on_parity_lanes_and_changed_lines() -> None:
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    parity = ci.split("\n  parity:\n", 1)[1].split("\n  device:\n", 1)[0]
    assert "pull_request" not in parity.split("runs-on:", 1)[0]
    assert "--measured-at" in ci and "actions: read" in ci
    assert '.["changed-coverage"].result == "success"' in ci


def test_ci_scope_skips_only_documentation_and_rendered_media() -> None:
    assert ci_scope.classify(
        ["docs/howto/gpu.rst", "README.md", "docs/figure.webp"]
    ) == (False, False)
    assert ci_scope.classify(["docs/howto/gpu.rst", "vmex/doctor.py"]) == (
        True,
        True,
    )
    assert ci_scope.classify(["tests/test_doctor.py"]) == (True, False)
    assert ci_scope.classify([".github/workflows/ci.yml"]) == (True, False)


def test_ci_scope_keeps_empty_and_main_branch_changes_conservative() -> None:
    assert ci_scope.classify([]) == (True, True)
    assert ci_scope.classify(["README.md"], force_all=True) == (True, True)


def test_collected_suite_has_exact_manifest_ownership() -> None:
    nodes = test_manifest.collect()
    assert nodes
    assert not test_manifest.validate(nodes)


def test_manifest_routes_the_previously_nightly_only_mirror_module() -> None:
    selected = test_manifest.select("pr-mirror-spline")
    assert "tests/mirror/test_qi_hybrid.py" in selected


def test_manifest_routes_short_pr_and_weekly_selectors() -> None:
    assert "tests/mirror/test_implicit.py" in test_manifest.select(
        "pr-mirror-equilibrium"
    )
    assert "tests/mirror/test_free_boundary.py" in test_manifest.select(
        "pr-mirror-field"
    )
    spline = test_manifest.select("pr-mirror-spline")
    assert "tests/mirror/test_splines.py" in spline
    assert "tests/mirror/test_output.py" in spline
    assert len(test_manifest.select("weekly-hmfb-fixed")) == 2
    assert len(test_manifest.select("weekly-hmfb-free")) == 2
    weekly = test_manifest.select("weekly-mirror")
    assert weekly == [
        "tests/mirror/test_free_boundary.py::"
        "test_unbounded_exterior_free_boundary_beta_scan_converges",
        "tests/mirror/test_free_boundary.py::"
        "test_unbounded_exterior_beta_observables_converge_with_resolution"
    ]


def test_manifest_report_lists_timings_and_every_skip(tmp_path: Path) -> None:
    report = tmp_path / "report.json"
    env = os.environ.copy()
    env.pop("RUN_FULL", None)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "tests/test_fetch_assets.py::test_golden_bundle_targets_the_user_cache",
            "tests/test_lasym_free_convergence.py",
            f"--vmex-report={report}",
        ],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    data = json.loads(report.read_text())
    assert data["schema"] == "vmex.test-report/1"
    assert data["collected"] == 2
    assert data["slowest"]
    assert len(data["skips"]) == 1
    assert data["skips"][0]["nodeid"].startswith(
        "tests/test_lasym_free_convergence.py::"
    )
    for record in data["slowest"] + data["skips"]:
        assert {
            "owner", "primary", "duration", "device", "asset", "oracle"
        } <= record.keys()


def _invoked_lanes() -> set[str]:
    """Lane names the workflows actually hand to ``test_manifest.py select``.

    Both spellings: a literal ``select <lane>`` and a matrix ``selector:``
    value interpolated into one.
    """
    text = "\n".join(
        path.read_text() for path in sorted((ROOT / ".github" / "workflows").glob("*.yml")))
    invoked: set[str] = set()
    for value in re.findall(r"^\s*(?:-\s*)?selector:\s*(.+?)\s*$", text, re.M):
        invoked.update(value.split())          # a matrix value may list several
    invoked |= set(re.findall(r"test_manifest\.py select ([a-z][A-Za-z0-9-]*)", text))
    # The physics and parity matrices are computed per change, so their lanes
    # are declared once as the JSON that selection filters. That declaration is
    # the authority the narrowing reads, so it is the authority checked here.
    for declaration in re.findall(r"^\s*ALL:\s*'(\[.*\])'\s*$", text, re.M):
        for entry in json.loads(declaration):
            for key in ("selector", "serial"):
                invoked.update(str(entry.get(key, "")).split())
    # ``select full-${{ matrix.campaign }}`` over ``campaign: [opt-qi, ...]``.
    for path in (ROOT / ".github" / "workflows").glob("*.yml"):
        body = path.read_text()
        values = [value.strip() for group in re.findall(r"^\s*campaign:\s*\[(.*)\]", body, re.M)
                  for value in group.split(",")]
        for prefix in re.findall(r"select ([a-z-]+)\$\{\{ matrix\.campaign \}\}", body):
            invoked.update(prefix + value for value in values)
    return invoked


def test_every_primary_pr_lane_is_invoked_by_a_workflow() -> None:
    """A primary lane no job runs is a module no job runs.

    ``validate`` already makes every record declare exactly one primary PR
    lane, so the union of those lanes is the whole pull-request suite.  What
    was missing is the other half of the contract: the workflows have to
    invoke all of them.  Twelve of fourteen once did not, which took 94 of
    100 modules out of pull-request CI and made the changed-line coverage
    gate fail on code that was in fact tested.
    """
    _, records = test_manifest.load()
    primary = {
        lane
        for record in records
        for lane in record["lanes"]
        if lane != "pr-fast"
        and any(lane.startswith(prefix) for prefix in test_manifest.PRIMARY_LANES)
    }
    assert primary
    missing = sorted(primary - _invoked_lanes())
    assert not missing, (
        "primary PR lanes that no workflow invokes, so their modules never "
        f"run in CI: {missing}. Add a matrix entry in .github/workflows/ci.yml "
        "or move the modules to a lane that has one."
    )


def test_every_full_lane_is_invoked_by_a_workflow() -> None:
    """``full`` tests run only where a scheduled job selects their lane (#345)."""
    data, records = test_manifest.load()
    full = {lane for record in records for lane in record["lanes"] if lane.startswith("full-")}
    missing = sorted((full | set(data["campaigns"])) - _invoked_lanes())
    assert not missing, f"full lanes that no workflow invokes: {missing}"


def test_every_manifest_lane_runs_in_a_workflow_or_is_declared_local_only() -> None:
    """A lane label no workflow selects is coverage nobody runs.

    Retired lanes must not linger as labels that look scheduled.  A lane that
    needs hardware hosted CI lacks (a GPU) is declared under ``local_only``
    with the reason and the command that runs it, and no workflow may select
    it, so a red lane on an absent runner cannot come back unnoticed.
    """
    data, records = test_manifest.load()
    named = {lane for record in records for lane in record["lanes"]}
    named |= set(data.get("selectors", {})) | set(data["campaigns"])
    local = data.get("local_only", {})
    invoked = _invoked_lanes()
    for lane, entry in local.items():
        assert lane in named, f"local_only lane {lane} owns nothing"
        assert lane not in invoked, f"local_only lane {lane} is selected by a workflow"
        assert entry.get("reason") and entry.get("command"), lane
        assert f"select {lane}" in entry["command"], lane
    orphans = sorted(named - invoked - set(local))
    assert not orphans, (
        f"manifest lanes that no workflow runs: {orphans}. Select them in a "
        "workflow, move their tests to a lane that runs, or declare them under "
        "local_only with a reason and command."
    )
    # Self-hosted runners never take fork code: every self-hosted job carries
    # the same-repository guard.
    for name, text in {path.name: path.read_text()
                       for path in (ROOT / ".github" / "workflows").glob("*.yml")}.items():
        for job in re.split(r"\n  (?=[a-z][a-z-]*:\n)", text)[1:]:
            if "self-hosted" in job:
                assert "head.repo.full_name == github.repository" in job, (name, job[:60])


def test_workflow_selects_manifest_lanes() -> None:
    workflows = {
        path.name: path.read_text()
        for path in (ROOT / ".github" / "workflows").glob("*.yml")
    }
    for name in ("ci.yml", "nightly.yml", "weekly.yml"):
        assert "tools/test_manifest.py select" in workflows[name]
    assert "name: PR gate" in workflows["ci.yml"]
    nightly = workflows["nightly.yml"]
    for campaign in ("opt-qi", "opt-qa", "opt-qh", "opt-qp"):
        assert f"tools/test_manifest.py select full-{campaign})" in nightly
    assert "tools/test_manifest.py select nightly-optional" in nightly
    assert "--cov=vmex" not in nightly
    assert "timeout-minutes: 45" in nightly
    for stale in ("A1_FILES=", "C2_FILES=", "core-a-c)"):
        assert stale not in "".join(workflows.values())


def test_solver_modules_restore_jit_between_modules(tmp_path: Path) -> None:
    """Exercise real module setup/teardown in one worker: none may leave jit disabled."""
    plugin = tmp_path / "jit_restoration_probe.py"
    plugin.write_text(
        "import jax, pytest\n"
        "@pytest.hookimpl(wrapper=True)\n"
        "def pytest_runtest_teardown(item, nextitem):\n"
        "    result = yield\n"
        "    if nextitem is None or nextitem.module is not item.module:\n"
        "        assert not jax.config.jax_disable_jit, item.nodeid\n"
        "    return result\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path), env.get("PYTHONPATH", "")])
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "jit_restoration_probe",
         "tests/test_scaling.py::test_input_scaling_changes_only_dimensional_quantities",
         "tests/test_cli_freeboundary.py::test_free_boundary_keeps_the_state_on_iteration_exhaustion",
         "tests/test_optimize.py::test_public_problem_factory_validation"],
        cwd=ROOT, env=env, text=True, capture_output=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "3 passed" in result.stdout


def test_deferred_nonlinear_contracts_have_scheduled_jobs() -> None:
    nightly = (ROOT / ".github/workflows/nightly.yml").read_text()
    for lane in ("full-polish-gn", "full-run-options", "full-free-boundary-adjoint"):
        assert test_manifest.select(lane)
        assert lane in _invoked_lanes()
        assert re.search(rf"selector: .*\b{lane}\b", nightly)
    assert 'RUN_FULL: "1"' in nightly
    bundles = json.loads((ROOT / "assets/manifest.json").read_text())["bundles"]
    ncsx = next(bundle["name"] for bundle in bundles
                if "examples/data/mgrid_ncsx_c09r00_small.nc" in bundle["common_paths"])
    assert f"tools/fetch_assets.py --bundle {ncsx}" in nightly
    assert "test -f examples/data/mgrid_ncsx_c09r00_small.nc" in nightly
    ci = (ROOT / ".github/workflows/ci.yml").read_text()
    assert 'jax: ["0.9.2", "0.11.1"]' in ci
    assert "device, jax-compatibility, install, changed-coverage]" in ci


def test_nonlinear_integrations_are_full_but_linear_contracts_remain_in_pr() -> None:
    env = os.environ.copy()
    env.pop("RUN_FULL", None)
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-m", "full",
         "tests/test_run_options.py",
         "tests/test_freeboundary_implicit.py"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    nodes = {line for line in result.stdout.splitlines() if "::" in line}
    for node in (
        "tests/test_run_options.py::test_solve_file_polish_directive_activates_polishing",
        "tests/test_freeboundary_implicit.py::test_free_boundary_current_gradient_matches_resolve_finite_difference",
    ):
        assert node in nodes
    assert not any("::test_solve_file_directives_reach_driver_once" in node for node in nodes)


def _declared_lanes(job: str) -> set[str]:
    """Selectors the ``changes`` job declares for one computed matrix."""
    ci = (ROOT / ".github/workflows/ci.yml").read_text()
    block = ci.split(f"- id: {job}", 1)[1]
    declaration = re.search(r"^\s*ALL:\s*'(\[.*\])'\s*$", block, re.M)
    assert declaration, f"the {job} matrix declaration is missing"
    return [selector
            for entry in json.loads(declaration.group(1))
            for key in ("selector", "serial")
            for selector in str(entry.get(key, "")).split()]


def test_every_pr_lane_runs_once() -> None:
    lanes = _declared_lanes("parity")
    assert "pr-mirror-spline" in lanes
    assert len(lanes) == len(set(lanes)), "a lane declared twice runs twice"
    # The complete primary selector includes the former separate output job.
    assert "tests/mirror/test_output.py" in test_manifest.select("pr-mirror-spline")
