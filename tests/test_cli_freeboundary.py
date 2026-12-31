"""CLI free-boundary routing tests (``vmex.core.cli`` ->
``core.freeboundary``): the golden lasym deck at ``--max-iter 80`` (past
the golden turn-on iteration 53) shows the ``In VACUUM`` block and
activation banner, uses ``LFULL3D1OUT=T`` to write a readable
``lfreeb = True`` wout with the mgrid's ``nextcur``/``extcur``, and exits
2; a
a missing mgrid is an input error (exit code 5);
direct-coil misuse is a typed input error (exit code 5).
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")
jax = pytest.importorskip("jax")

jax.config.update("jax_enable_x64", True)


from tests.conftest import run_cli
from vmex.core.errors import (
    INPUT_ERROR_FLAG,
    MORE_ITER_FLAG,
    VmecConvergenceError,
    WERROR_MESSAGES,
)
from vmex.core.mgrid import read_mgrid
from vmex.core.wout import read_wout
DATA_DIR = Path(__file__).resolve().parents[1] / "examples" / "data"
DECK = DATA_DIR / "input.cth_like_free_bdy_lasym_small"
MGRID = DATA_DIR / "mgrid_cth_like_lasym_small.nc"
CASE = "cth_like_free_bdy_lasym_small"
SOLOVEV_DECK = DATA_DIR / "input.solovev"

#: EXTCUR of the golden deck (HF, TVF).
DECK_EXTCUR = (-12.0, -2.55)


@pytest.fixture(scope="module")
def freeb_cli(tmp_path_factory) -> tuple[int, str, Path]:
    """One capped ``LFULL3D1OUT=T`` free-boundary run (shared)."""
    workdir = tmp_path_factory.mktemp("cli_freeb")
    deck = workdir / DECK.name
    text, count = re.subn(
        r"(?m)^\s*/\s*$", "  LFULL3D1OUT = T,\n/", DECK.read_text(), count=1
    )
    assert count == 1
    deck.write_text(text)
    shutil.copyfile(MGRID, workdir / MGRID.name)
    outdir = workdir / "out"
    rc, stdout = run_cli([str(deck), "--max-iter", "80", "--outdir", str(outdir)])
    return rc, stdout, outdir / f"wout_{CASE}.nc"


# ---------------------------------------------------------------------------
# free-boundary solve through the CLI
# ---------------------------------------------------------------------------


def test_redirected_stdout_streams_banner_and_compile_notice(tmp_path):
    """Cluster-log contract: with stdout redirected to a FILE, the ``NS =``
    stage banner and a free-lane ``compiling NS = ...`` notice must be
    readable in that file WHILE the solve is still running.

    This pins two independent fixes: the CLI sink flushes every line
    (otherwise block buffering hides hours of output on a batch node), and
    every free-lane compile prints its attribution BEFORE the compile
    starts (otherwise a large-grid run sits silently inside XLA).  The
    subprocess is killed as soon as both lines are observed live.
    """
    import os
    import subprocess
    import sys
    import time

    deck = tmp_path / DECK.name
    deck.write_text(DECK.read_text())
    shutil.copyfile(MGRID, tmp_path / MGRID.name)
    log = tmp_path / "run.log"

    env = dict(os.environ)
    env["JAX_ENABLE_X64"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(Path(__file__).resolve().parents[1]),
                    env.get("PYTHONPATH")) if p
    )
    with open(log, "wb") as sink:
        proc = subprocess.Popen(
            [sys.executable, "-m", "vmex.core.cli", str(deck),
             "--max-iter", "40", "--outdir", str(tmp_path / "out")],
            stdout=sink, stderr=subprocess.DEVNULL, cwd=str(tmp_path),
            env=env,
        )
        try:
            seen_live = False
            deadline = time.monotonic() + 600.0
            while proc.poll() is None and time.monotonic() < deadline:
                text = log.read_text(errors="replace")
                if "NS = " in text and " compiling NS =" in text:
                    seen_live = True
                    break
                time.sleep(0.05)
        finally:
            proc.kill()
            proc.wait()
    assert seen_live, (
        "NS banner + compile notice never reached the redirected log while "
        "the run was still executing; log contents:\n"
        + log.read_text(errors="replace")[:4000]
    )
    # the observed notice is a tagged free-lane one, not a stray fragment
    assert re.search(r" compiling NS = *\d+ .*executable\.\.\.",
                     log.read_text(errors="replace"))


def test_second_run_on_a_warm_cache_compiles_nothing(tmp_path):
    """A rerun loads every program from the persistent cache, as JAX documents a cache hit.

    The CLI compiles the next free-boundary lanes on a prefetch thread while the
    main thread builds serialized lane executables; neither may switch the
    process-wide cache off for the other, or the programs it compiled meanwhile
    are never stored and every rerun compiles them again.
    """
    import os
    import subprocess
    import sys

    from vmex._compat import _cache_deserialize_unsafe

    if _cache_deserialize_unsafe():
        pytest.skip("this jaxlib keeps the persistent cache off")
    shutil.copyfile(DECK, tmp_path / DECK.name)
    shutil.copyfile(MGRID, tmp_path / MGRID.name)
    env = {k: v for k, v in os.environ.items() if "COMPILATION_CACHE" not in k}
    env.update(JAX_ENABLE_X64="1", JAX_LOG_COMPILES="1", VMEX_JAX_LOGGING_LEVEL="WARNING",
               VMEX_COMPILATION_CACHE_DIR=str(tmp_path / "cache"),
               PYTHONPATH=os.pathsep.join(p for p in (str(DATA_DIR.parents[1]), env.get("PYTHONPATH")) if p))
    compiled = []
    for _ in range(2):   # compiles and cache hits each log one record
        log = subprocess.run([sys.executable, "-m", "vmex.core.cli", str(tmp_path / DECK.name), "--max-iter", "80",
                              "--outdir", str(tmp_path / "out")], cwd=tmp_path, env=env, capture_output=True,
                             text=True).stderr
        compiled.append(log.count("Finished XLA compilation") - log.count("Persistent compilation cache hit"))
    assert compiled[0] > 50 and compiled[1] == 0, compiled


def test_vacuum_banners_printed(freeb_cli):
    _, stdout, _ = freeb_cli
    assert "In VACUUM" in stdout
    match = re.search(r"VACUUM PRESSURE TURNED ON AT\s+(\d+)\s+ITERATIONS", stdout)
    assert match is not None, "missing VACUUM PRESSURE TURNED ON banner"
    # golden xvmec2000 turn-on is iteration 53; allow a small drift (the
    # trajectory is chaotic past activation, see test_freeboundary_ab).
    assert abs(int(match.group(1)) - 53) <= 5
    # free-boundary screen header carries the DEL-BSQ column.
    assert "DEL-BSQ" in stdout


def test_exit_code_reflects_more_iter(freeb_cli):
    rc, stdout, _ = freeb_cli
    assert rc == MORE_ITER_FLAG
    assert "MORE ITERATIONS REQUIRED" in stdout


def test_wout_written_with_free_boundary_fields(freeb_cli):
    _, _, wout_path = freeb_cli
    assert wout_path.exists(), (
        "LFULL3D1OUT=T must retain the capped free-boundary state"
    )
    # wrout.f dimensions extcur by the mgrid's nextcur (the bundled synthetic
    # mgrid holds a single summed coil group), truncating the deck's EXTCUR.
    mgrid = read_mgrid(MGRID)
    nextcur = int(mgrid.nextcur)
    extcur_expected = np.asarray(DECK_EXTCUR[:nextcur], dtype=float)
    wout = read_wout(wout_path)
    assert bool(wout.lfreeb) is True
    assert int(wout.ier_flag) == MORE_ITER_FLAG
    assert int(wout.nextcur) == nextcur
    np.testing.assert_allclose(np.asarray(wout.extcur), extcur_expected)
    assert wout.curlabel == tuple(mgrid.coil_groups)
    assert str(wout.mgrid_mode) == str(mgrid.mgrid_mode)
    assert MGRID.name in str(wout.mgrid_file)
    assert np.isfinite(np.asarray(wout.rmnc)).all()
    with netCDF4.Dataset(str(wout_path)) as ds:
        assert int(ds["lfreeb__logical__"][()]) == 1
        assert int(ds["nextcur"][()]) == nextcur
        np.testing.assert_allclose(np.asarray(ds["extcur"][:]), extcur_expected)
        label_count_dim = f"dim_{nextcur:05d}"
        assert ds["curlabel"].dimensions == (label_count_dim, "current_label")
        assert ds["curlabel"].shape == (nextcur, 30)
        for name in (
            "potsin",
            "potcos",
            "bsubumnc_sur",
            "bsubvmnc_sur",
            "bsupumnc_sur",
            "bsupvmnc_sur",
            "bsubumns_sur",
            "bsubvmns_sur",
            "bsupumns_sur",
            "bsupvmns_sur",
        ):
            values = ds[name][:]
            assert not np.ma.getmaskarray(values).any(), name
            assert np.isfinite(np.asarray(values)).all(), name


# ---------------------------------------------------------------------------
# missing mgrid -> input error
# ---------------------------------------------------------------------------


def test_missing_mgrid_is_an_input_error(tmp_path):
    deck = tmp_path / DECK.name
    shutil.copyfile(DECK, deck)  # mgrid deliberately not copied
    rc, stdout = run_cli([str(deck), "--max-iter", "5", "--outdir", str(tmp_path)])
    assert rc == INPUT_ERROR_FLAG
    assert "mgrid file not found" in stdout
    assert not (tmp_path / f"wout_{CASE}.nc").exists()


def test_free_boundary_keeps_the_state_on_iteration_exhaustion(monkeypatch, tmp_path):
    """The free solver reaches the WOUT path on ier=2, as fixed boundary does."""
    deck = tmp_path / DECK.name
    shutil.copyfile(DECK, deck)
    shutil.copyfile(MGRID, tmp_path / MGRID.name)
    seen = {}

    def fake_solve(_inp, **kwargs):
        seen["raise_on_max_iterations"] = kwargs["raise_on_max_iterations"]
        raise VmecConvergenceError(
            WERROR_MESSAGES[MORE_ITER_FLAG],
            hint="increase NITER or loosen FTOL",
            iteration=1,
            fsq=(1.0, 1.0, 1.0),
            ftol=1.0e-12,
        )

    import vmex.core.multigrid as multigrid

    monkeypatch.setattr(multigrid, "solve_free_boundary_multigrid", fake_solve)
    rc, stdout = run_cli([str(deck), "--outdir", str(tmp_path)])
    assert seen == {"raise_on_max_iterations": False}
    assert rc == MORE_ITER_FLAG
    assert WERROR_MESSAGES[MORE_ITER_FLAG] in stdout
    assert not (tmp_path / f"wout_{CASE}.nc").exists()


def test_three_term_summary_is_printed(monkeypatch, tmp_path):
    """A free-boundary result with a three-term fit prints its RMS interface residuals, and why it did not converge
    when it did not.  The run then ends as VMEC does when it needs more iterations, although the fitted boundary's own
    equilibrium converged.  The command line and ``solve_file`` write the wout from the fit's finer deck."""
    from dataclasses import replace
    from types import SimpleNamespace

    import vmex.core.freeboundary_three_terms as ftt
    from vmex.core.errors import MORE_ITER_FLAG, SUCCESSFUL_TERM_FLAG, WERROR_MESSAGES
    from vmex.core.input import VmecInput
    from vmex.core.multigrid import solve_file, solve_free_boundary_multigrid
    from vmex.core.virtual_casing import InterfaceReport

    deck = tmp_path / DECK.name
    deck.write_text(DECK.read_text().replace("&INDATA", "&INDATA\n  LTHREE_TERMS = T"))
    shutil.copyfile(MGRID, tmp_path / MGRID.name)

    def fit(inp, config, **kwargs):  # NESTOR's state after 80 iterations stands in for a converged interior
        finer = replace(ftt.interior_input(inp), lthree_terms=False)
        state = solve_free_boundary_multigrid(finer, raise_on_max_iterations=False, **kwargs)
        return SimpleNamespace(
            input=finer, converged=False,
            message="The three-term fit did not converge in 60 steps.",
            residuals=InterfaceReport(normal=1e-3, pressure=2e-3, sheet_current=3e-3),
            equilibrium=SimpleNamespace(result=replace(state, converged=True, ier_flag=SUCCESSFUL_TERM_FLAG)))

    monkeypatch.setattr(ftt, "solve_free_boundary_three_terms", fit)
    code, stdout = run_cli([str(deck), "--max-iter", "80", "--outdir", str(tmp_path / "out")])
    assert (" THREE TERMS: RMS B.n 1.00e-03, pressure balance 2.00e-03, sheet current 3.00e-03; "
            "not converged: The three-term fit did not converge in 60 steps.") in stdout
    assert code == MORE_ITER_FLAG and WERROR_MESSAGES[MORE_ITER_FLAG] in stdout
    assert WERROR_MESSAGES[SUCCESSFUL_TERM_FLAG] not in stdout and "increase NITER" not in stdout
    mpol = VmecInput.from_file(DECK).mpol + 2
    assert int(read_wout(tmp_path / "out" / f"wout_{CASE}.nc").mpol) == mpol
    solve_file(deck, outdir=tmp_path / "file", niter_array=[80], raise_on_max_iterations=False)
    assert int(read_wout(tmp_path / "file" / f"wout_{CASE}.nc").mpol) == mpol


@pytest.mark.full  # three-term free boundary: virtual casing and exact boundary Jacobians
def test_three_term_deck_runs_from_the_command_line(tmp_path):
    """``LTHREE_TERMS = T`` with ``--coils``: the CLI fits the boundary, prints the residuals and writes the wout of
    the fitted boundary at the interior's resolution, two modes above the deck's."""
    name = "input.LandremanPaul2021_QA_three_terms"
    shutil.copyfile(DATA_DIR / name, tmp_path / name)
    code, stdout = run_cli([str(tmp_path / name), "--coils",
                            str(DATA_DIR / "ESSOS_biot_savart_LandremanPaulQA_beta0p5_bootstrap.json"),
                            "--outdir", str(tmp_path / "out")])
    assert code == 0 and " THREE TERMS: RMS B.n " in stdout and "not converged" not in stdout, stdout
    wout = read_wout(tmp_path / "out" / "wout_LandremanPaul2021_QA_three_terms.nc")
    assert (int(wout.mpol), int(wout.ntor)) == (5, 5)


# ---------------------------------------------------------------------------
# direct-coil conventions (typed input errors, no solve)
# ---------------------------------------------------------------------------


def test_direct_coils_deck_requires_coils_flag(tmp_path):
    text = DECK.read_text()
    text, count = re.subn(
        r"(?im)^\s*MGRID_FILE\s*=.*$", "  MGRID_FILE = 'DIRECT_COILS',", text, count=1
    )
    assert count == 1
    deck = tmp_path / DECK.name
    deck.write_text(text)
    rc, stdout = run_cli([str(deck), "--outdir", str(tmp_path)])
    assert rc == INPUT_ERROR_FLAG
    assert "--coils" in stdout


def test_coils_flag_rejected_on_fixed_boundary_deck(tmp_path):
    rc, stdout = run_cli([
        str(SOLOVEV_DECK), "--coils", str(tmp_path / "coils.json"),
        "--outdir", str(tmp_path),
    ])
    assert rc == INPUT_ERROR_FLAG
    assert "LFREEB" in stdout
