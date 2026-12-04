"""Repository consistency: packaging, docs, committed records, figures and CI.

Solve-free invariants that keep what the repository says in line with what it
ships.  Each test pins one invariant; the regeneration command for a stale
artifact is in its failure message.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import inspect
import json
import re
import subprocess
import sys
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from packaging.requirements import Requirement
from packaging.version import Version

import vmex

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
FIGURES = DOCS / "_static" / "figures"
sys.path.insert(0, str(ROOT / "tools"))

import check_docs_prose as gate  # noqa: E402
import render_capabilities as capabilities  # noqa: E402
import render_performance_docs as performance  # noqa: E402
import update_figure_manifest as figure_tool  # noqa: E402

PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())
PROJECT = PYPROJECT["project"]
EXTRAS = PROJECT["optional-dependencies"]
WORKFLOWS = {p.name: p.read_text() for p in (ROOT / ".github" / "workflows").glob("*.yml")}


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def _record(rel: str) -> dict:
    return json.loads(_read(rel))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _doc_pages() -> list[Path]:
    pages = [p for p in DOCS.rglob("*") if p.suffix in (".md", ".rst") and "_build" not in p.parts]
    return [ROOT / "README.md", *sorted(pages)]


def _tool(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# -- packaging ----------------------------------------------------------------


def test_release_metadata_agrees() -> None:
    assert vmex.__version__ == PROJECT["version"]
    assert not re.search(r"^(version|date-released):", _read("CITATION.cff"), re.MULTILINE)  # the release tag has them
    find = PYPROJECT["tool"]["setuptools"]["packages"]["find"]
    assert find["include"] == ["vmex*"]
    assert {"tests*", "docs*", "examples*", "tools*"} <= set(find["exclude"])
    assert PROJECT["scripts"] == {"vmex": "vmex.core.cli:main", "vmec": "vmex.core.cli:main"}
    assert {"setuptools", "packaging"} <= set(PYPROJECT["build-system"]["requires"])
    assert PROJECT["requires-python"] == ">=3.10"
    assert PROJECT["urls"]["Repository"] == "https://github.com/uwplasma/VMEX"
    names = {Requirement(dep).name for dep in PROJECT["dependencies"]}
    assert {"matplotlib", "booz_xform_jax", "numpy", "packaging"} <= names
    assert not {"plots", "plot", "qi", "booz"} & set(EXTRAS)


def _reference_floors(*extras: str, python: str) -> dict[str, str]:
    """``vmex._compat.floors`` recomputed with tomllib and packaging, the reference TOML and PEP 508 parsers."""
    found: dict[str, str] = {}
    for extra, lines in (("", PROJECT["dependencies"]), *EXTRAS.items()):
        for req in map(Requirement, lines if extra in ("", *extras) else ()):
            if req.marker is None or req.marker.evaluate({"python_version": python, "extra": extra}):
                for spec in (spec for spec in req.specifier if spec.operator == ">="):
                    name = re.sub(r"[-_.]+", "-", req.name).lower()
                    found[name] = max(found.get(name, spec.version), spec.version, key=Version)
    return found


def test_extras_keep_the_python_310_jax_floor() -> None:
    on_310 = _reference_floors(*EXTRAS, python="3.10")
    assert on_310["jax"] == on_310["jaxlib"] == "0.6.2"
    assert {"neo-jax", "essos", "alfvex", "gkx", "virtual-casing-jax"} <= set(on_310)
    assert "dkx" not in on_310
    on_311 = _reference_floors(*EXTRAS, python="3.11")
    assert on_311["jax"] == on_311["jaxlib"] == "0.10.1"
    assert "dkx" in on_311


@pytest.mark.parametrize("source", ["pyproject", "metadata"])
def test_floors_match_the_reference_parsers(monkeypatch, source) -> None:
    """A checkout reads pyproject.toml and a wheel its metadata: both give the floors packaging gives."""
    from vmex import _compat

    monkeypatch.setattr(_compat, "__file__", str(ROOT / ("" if source == "pyproject" else "missing") / "vmex" / "x.py"))
    version, extras = _compat.declared.__wrapped__()
    if version == "0+unknown":
        pytest.skip("a checkout on PYTHONPATH has no installed metadata")
    assert version == PROJECT["version"], "stale installed metadata: pip install -e ."
    assert source == "metadata" or extras == {"": PROJECT["dependencies"], **EXTRAS}
    monkeypatch.setattr(_compat, "declared", lambda: (version, extras))
    for python in ("3.10", "3.11", "3.12", "3.13"):
        for chosen in [(), *((extra,) for extra in EXTRAS), tuple(EXTRAS)]:
            assert _compat.floors(*chosen, python=python) == _reference_floors(*chosen, python=python)


_STATED_FLOOR = re.compile(r"([A-Za-z][\w.-]*)['\"`]?\s*(?:>=|≥)\s*v?(\d+(?:\.\d+)*)"
                           r"|([A-Za-z][\w-]*)\s+v?(\d+(?:\.\d+)+)\s+or\s+(?:later|newer)")


def test_floors_are_written_once() -> None:
    """pyproject.toml is the only place a dependency floor is written; everything else reads it.

    Forbidden in README, docs, examples, ``vmex/``, ``tools/`` and pyproject comments: ``name >= V``,
    ``name ≥ V`` and ``name V or later/newer`` for a declared requirement with ``V`` at or below its floor,
    the forms install instructions take.  A version above the floor (a feature that needs more) is allowed,
    and other phrasings (``V+``, ``at least V``, history) are not checked.
    """
    from packaging.utils import canonicalize_name

    highest = {canonicalize_name(name): max(Version(_reference_floors(*EXTRAS, python=python).get(name, "0"))
                                            for python in ("3.10", "3.13")) for name in _reference_floors(*EXTRAS, python="3.13")}
    assert {"jax", "scipy", "solvax", "booz-xform-jax", "essos", "virtual-casing-jax", "gkx", "dkx"} <= set(highest)
    texts = {rel: _read(rel) for rel in subprocess.run(
        ["git", "ls-files", "README.md", "docs", "examples", "vmex", "tools"], cwd=ROOT,
        capture_output=True, text=True, check=True).stdout.split() if rel.endswith((".md", ".rst", ".py"))}
    texts["pyproject.toml"] = "\n".join(line for line in _read("pyproject.toml").splitlines() if line.lstrip().startswith("#"))
    stated = [(rel, match[0]) for rel, text in texts.items() for match in _STATED_FLOOR.finditer(text)
              if (name := canonicalize_name(match[1] or match[3])) in highest
              and Version(match[2] or match[4]) <= highest[name]]
    assert not stated, f"floors restated outside pyproject.toml (name the extra instead): {stated}"
    for extra in ("all", "alfven", "coils", "freeb", "neoclassical", "turbulence", "optimizers"):
        assert f'pip install "vmex[{extra}]"' in texts["README.md"], extra
    nightly = WORKFLOWS["nightly.yml"]
    lane = nightly[nightly.index("if: matrix.install == 'floors'"):]
    lane = lane[:lane.index("- name:")]
    assert "tools/dependency_floors.py coils turbulence freeb neoclassical" in lane
    assert not {canonicalize_name(name) for name in re.findall(r"([\w.-]+)==", lane)} & set(highest)
    printed = subprocess.run([sys.executable, str(ROOT / "tools" / "dependency_floors.py"), "coils"],
                             capture_output=True, text=True, check=True).stdout.split()
    py = "%d.%d" % sys.version_info[:2]
    assert printed == [f"{name}=={floor}" for name, floor in _reference_floors("coils", python=py).items()]


@pytest.mark.parametrize("marker", ["python_version >= '3.11' or python_version < '3.10'", "'3.11' <= python_version",
                                    "python_version ~= '3.11'", "platform_machine == 'x86_64'", "os_name in 'posix'"])
def test_unsupported_markers_raise(monkeypatch, marker) -> None:
    from vmex import _compat

    monkeypatch.setattr(_compat, "declared", lambda: ("0", {"": [f"jax>=0.9.2; {marker}"]}))
    with pytest.raises(ValueError, match="unsupported marker in pyproject.toml"):
        _compat.floors()


@pytest.mark.parametrize("name, found, source, message", [
    ("essos", None, None, 'essos>=9.1; run: pip install "essos>=9.1"'),
    ("essos", "0.19.2", None, 'essos>=9.1 (found 0.19.2); run: pip install -U "essos>=9.1"'),
    ("essos", None, "0.19.2", 'essos>=9.1 (found 0.19.2); run: pip install -U "essos>=9.1"'),  # a source checkout
    ("essos", None, "9.2", None),
    ("essos", None, "", "has no version to check"),
    ("dkx", None, None, "dkx, which requires Python 9.0 or newer"),
    ("gkx", None, None, 'gkx; run: pip install "vmex[turbulence]"'),
    ("unknown-package", None, None, 'unknown-package; run: pip install "unknown-package"'),
])
def test_require_optional_names_the_fix(monkeypatch, name, found, source, message) -> None:
    """Metadata decides, else an importable checkout's ``__version__``; without a floor the hint names
    the Python or the extra."""
    from vmex import _compat

    def version(dist):
        if found is None:
            raise _compat.importlib_metadata.PackageNotFoundError(dist)
        return found

    monkeypatch.setattr(_compat, "declared", lambda: ("0", {"": ["essos>=9.1"], "turbulence": ["gkx"],
                                                          "neoclassical": ["dkx>=1; python_version >= '9.0'"]}))
    assert _compat.floor("essos") == "9.1" and _compat.floor("dkx") is None
    monkeypatch.setattr(_compat.importlib_metadata, "version", version)
    monkeypatch.setattr(_compat, "_module_version", lambda dist: source)
    if source == "":
        with pytest.warns(RuntimeWarning, match=message):
            _compat.require_optional(name, "f")
    elif message is None:
        _compat.require_optional(name, "f")
    else:
        with pytest.raises(_compat.OptionalDependencyError, match=re.escape(f"f needs {message}")):
            _compat.require_optional(name, "f")
    monkeypatch.setattr(_compat, "declared", lambda: ("0+unknown", {"": []}))  # no metadata and no pyproject
    assert _compat.floors() == {} and _compat.floor("essos") is None


@pytest.mark.parametrize("call, package", [
    ("vmex.core.neoclassical:epsilon_effective_3_2_from_boozer", "neo-jax"),
    ("vmex.core.fastion:fast_ion_from_state", "neo-jax"),
    ("vmex.core.single_stage:coils_around_boundary", "essos"),
    ("vmex.core.turbulence:flux_tube_geometry", "gkx"),
    ("vmex.core.virtual_casing:plasma_field_on_boundary", "virtual-casing-jax"),
])
def test_optional_api_entry_points_name_the_install_command(monkeypatch, call, package) -> None:
    """Each public entry into an optional package checks it first, so a missing one names the fix."""
    import importlib

    from vmex import _compat

    module, name = call.split(":")
    function = getattr(importlib.import_module(module), name)
    monkeypatch.setattr(_compat, "_module_version", lambda dist: None)
    monkeypatch.setattr(_compat.importlib_metadata, "version", lambda dist: (_ for _ in ()).throw(
        _compat.importlib_metadata.PackageNotFoundError(dist)))
    with pytest.raises(ImportError, match=re.escape(f'pip install "{package}>=')):
        function(*[None] * (function.__code__.co_argcount - len(function.__defaults__ or ())))


def test_import_guard_names_the_fix_and_skips_unknown_metadata(monkeypatch) -> None:
    monkeypatch.setattr(vmex, "_package_version",
                        lambda name: "1.14.1" if name == "scipy" else "0.11.1")
    floor = re.escape(vmex._floors()["scipy"])
    with pytest.raises(ImportError, match=rf'scipy >= {floor} \(found 1\.14\.1\).*pip install -U "scipy>={floor}"'):
        vmex._check_supported_versions()

    def missing(name):
        if name == "scipy":
            raise vmex._PackageNotFoundError(name)
        return "99.0"

    monkeypatch.setattr(vmex, "_package_version", missing)
    assert vmex._check_supported_versions() is None
    monkeypatch.setattr(vmex, "_sys", SimpleNamespace(
        version_info=(3, 9, 18), version="3.9.18 (main, Mar 1 2026)"))
    with pytest.raises(ImportError, match=r"Python >= 3\.10 \(found 3\.9\.18\)"):
        vmex._check_supported_versions()


# -- docs ---------------------------------------------------------------------

_LINK = re.compile(r"\]\(([^)#\s]+)\)|\{doc\}`(?:[^<`]*<)?([^>`]+)>?`|:doc:`(?:[^<`]*<)?([^>`]+)>?`")


def _links(docname: str) -> set[str]:
    """Docs pages one click away from ``docname`` (links, doc roles, toctrees)."""
    path = next((p for p in (DOCS / f"{docname}.md", DOCS / f"{docname}.rst") if p.exists()), None)
    if path is None:
        return set()
    text = path.read_text(encoding="utf-8")
    raw = [next(g for g in m.groups() if g) for m in _LINK.finditer(text)]
    blocks = re.findall(r"```\{toctree\}(.*?)```", text, flags=re.DOTALL)
    blocks += re.findall(r"^\.\. toctree::\n((?:[ \t]+.*\n?)*)", text, flags=re.MULTILINE)
    raw += [line.strip() for block in blocks for line in block.splitlines()
            if line.strip() and not line.strip().startswith(":")]
    found = set()
    for target in raw:
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        target = re.sub(r"\.(md|rst|html)$", "", target)
        try:
            found.add(target.lstrip("/") if target.startswith("/") else
                      (path.parent / target).resolve().relative_to(DOCS.resolve()).as_posix())
        except ValueError:
            continue
    return found


@pytest.mark.parametrize("target", [
    "howto/restart-from-previous-run", "howto/run-on-gpu", "reference/vmec2000-compatibility",
])
def test_key_questions_are_two_clicks_from_the_landing_page(target) -> None:
    first = _links("index")
    assert target in first.union(*(_links(page) for page in first))


def test_cited_record_paths_exist() -> None:
    errors: list[str] = []
    for page in _doc_pages():
        gate.check_cited_paths(page, errors)
    assert not errors, "\n".join(errors)


@pytest.mark.parametrize("check, name, content, needle", [
    ("check_cited_paths", "p.md", "[r](../../benchmarks/present.json) and `benchmarks/missing.json`",
     "benchmarks/missing.json"),
    ("check_cited_paths", "p.rst", "``benchmarks/present*.json`` and ``benchmarks/missing*.json``",
     "benchmarks/missing*"),
    ("check_cited_paths", "p.md", "```bash\nwrite --out benchmarks/generated.json\n```\n"
     "Missing: benchmarks/missing.json\n", "benchmarks/missing.json"),
    ("check_cited_paths", "p.rst", "Generate::\n\n   write --out benchmarks/generated.json\n\n"
     "Missing: benchmarks/missing.json\n", "benchmarks/missing.json"),
    ("check_root_limits", "README.md", "text\n" * 701, "line cap"),
    ("check_prose", "p.rst", ".. code-block:: python\n\n   robust = True\n\n``robust``\nRobust prose.\n",
     "banned phrase"),
])
def test_docs_gate_reports_exactly_one_problem(tmp_path, monkeypatch, check, name, content, needle):
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    monkeypatch.setattr(gate, "DOCS", tmp_path)
    (tmp_path / "benchmarks").mkdir()
    (tmp_path / "benchmarks/present.json").write_text("{}")
    page = tmp_path / name
    page.write_text(content)
    errors: list[str] = []
    getattr(gate, check)(page, errors)
    assert len(errors) == 1 and needle in errors[0], errors


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("The solver — which compiles first — is ready.", "em dash in prose"),
        ("Furthermore, the solver is ready.", "banned phrase"),
        ("The solver does more than trace, enabling\n    the caller to pass arrays.", "trailing gerund phrase"),
    ],
)
def test_docs_gate_checks_example_docstrings_only(tmp_path, monkeypatch, text, message):
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    p = tmp_path / "example.py"
    p.write_text(
        '"""Use the solver.\n\n' + text + '\n\n'
        'Example::\n\n    print("The landscape — ready.")\n"""\n'
        'print("Additionally — ready.")\n'
    )
    errors = []
    gate.check_prose(p, errors)
    assert len(errors) == 1 and message in errors[0], errors



_AUTOMODULE = re.compile(r"^\s*\.\.\s+automodule::\s+([A-Za-z_][\w.]*)\s*$", re.MULTILINE)


def _public_modules() -> dict[str, Path]:
    modules = {}
    for path in sorted((ROOT / "vmex").rglob("*.py")):
        parts = path.relative_to(ROOT).with_suffix("").parts
        parts = parts[:-1] if parts[-1] == "__init__" else parts
        if not any(part.startswith("_") for part in parts):
            modules[".".join(parts)] = path
    return modules


def _documented_modules() -> set[str]:
    return {name for page in _doc_pages()[2:] for name in _AUTOMODULE.findall(page.read_text())}


def test_every_public_module_is_in_the_api_reference() -> None:
    assert not sorted(set(_public_modules()) - _documented_modules())


def _rendered(tree: ast.AST, depth: int = 0, public_class: bool = False):
    """Definitions ``automodule :members:`` renders: public, top level or in a public class."""
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, (ast.If, ast.Try, ast.With, ast.For, ast.While)):
            yield from _rendered(node, depth, public_class)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            public = not node.name.startswith("_")
            overload = any(getattr(d, "id", getattr(d, "attr", None)) == "overload"
                           for d in node.decorator_list)
            if public and not overload and (depth == 0 or (depth == 1 and public_class)):
                yield node
            yield from _rendered(node, depth + 1, isinstance(node, ast.ClassDef) and public)


def test_rendered_api_definitions_have_docstrings() -> None:
    missing = []
    for module, path in _public_modules().items():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if ast.get_docstring(tree) is None:
            missing.append(f"{module}:<module>")
        missing += [f"{module}:{node.name}:{node.lineno}" for node in _rendered(tree)
                    if ast.get_docstring(node) is None]
    assert not missing, "\n".join(missing)


def test_exports_are_documented_and_indexed() -> None:
    exports = [name for name in vmex.__all__ if name != "__version__"]
    assert not [n for n in exports if not (inspect.getdoc(getattr(vmex, n)) or "").strip()]
    assert not [n for n in exports if not re.search(rf"\b{re.escape(n)}\b", vmex.__doc__ or "")]


# -- committed records ----------------------------------------------------------


def test_capability_contract_is_rendered_and_evidenced() -> None:
    data = _record("benchmarks/capabilities.json")
    assert data["schema"] == "vmex.capabilities/1"
    assert capabilities.DOC.read_text() == capabilities.render(data), "run tools/render_capabilities.py"
    ids = [row["id"] for row in data["rows"]]
    assert len(ids) == len(set(ids))
    for row in data["rows"]:
        assert row["status"] and row["scope"] and row["evidence"]
        assert all(row[field] in capabilities.MARK for field in capabilities.FIELDS)
        assert all((ROOT / path).is_file() for path in row["evidence"])
    free = [row for row in data["rows"] if row["topology"] == "toroidal" and row["boundary"] == "free"]
    assert free and all(row["coupled_ad"] and row["jvp"] == "not-available" and row["vjp"] == "limited"
                        and "experimental reverse-mode" in row["scope"] for row in free)
    mirror = next(row for row in data["rows"] if row["id"] == "mirror-open-free-axisymmetric-supported")
    assert mirror["beta_max"] == _record(
        "benchmarks/mirror_free_boundary_axisymmetric.json")["case"]["supported_beta_max"]
    assert _read("README.md").count("https://vmex.readthedocs.io/en/latest/reference/capabilities.html") == 1


def test_performance_table_is_rendered_from_the_baseline() -> None:
    text = performance.DOC.read_text()
    block = performance.BEGIN + text.split(performance.BEGIN, 1)[1].split(performance.END, 1)[0] + performance.END
    assert block == performance.render(json.loads(performance.BASELINE.read_text())), \
        "run python tools/render_performance_docs.py"


def test_records_carry_portable_provenance() -> None:
    for path in sorted((ROOT / "benchmarks").glob("*.json")):
        record = json.loads(path.read_text())
        provenance = record.get("_provenance") or record.get("provenance")
        if isinstance(provenance, dict) and "measurement_commit" in provenance:
            assert re.fullmatch(r"[0-9a-f]{8,40}", provenance["measurement_commit"]), path.name
            assert provenance.get("input_data_embedded") is not True, path.name
    for directory in ("benchmarks", "docs", "examples", "tools"):
        for path in (ROOT / directory).rglob("*"):
            if path.suffix in {".json", ".md", ".py", ".rst", ".toml"} and "_build" not in path.parts:
                text = path.read_text(errors="replace")
                for private in ("/Users/", "/home/", "MacBook-Pro.local"):
                    assert private not in text, (path, private)
                assert "office" not in text.lower(), path


def test_strong_force_figure_matches_its_sources() -> None:
    metadata = _record("benchmarks/strong_force_comparison_m4.json")
    assert metadata["schema"] == "vmex.strong-force-readme-figure/4"
    assert _sha(ROOT / metadata["figure"]) == metadata["figure_sha256"]
    assert set(metadata["cases"]) == {"shaped_tokamak_pressure", "nfp2_QA_finite_beta"}
    for case in metadata["cases"].values():
        for source in case["sources"].values():
            assert _sha(ROOT / source["path"]) == source["sha256"]
    tokamak = metadata["cases"]["shaped_tokamak_pressure"]["sources"]
    assert len(tokamak) == 4 and {"VMEX", "VMEC2000", "DESC"} <= set(tokamak)
    assert tokamak["VMEX"]["normalized_l2"] < tokamak["DESC"]["normalized_l2"]
    bundle = _record(metadata["cases"]["nfp2_QA_finite_beta"]["sources"]["DESC"]["path"])
    desc = bundle["cases"]["nfp2_QA_finite_beta"]["sources"]["DESC"]
    representation = desc["external_source"]["representation"]
    assert desc["external_source"]["success"] and representation["L"] >= 16
    assert representation["M"] >= 10 and representation["N"] >= 10
    assert desc["metrics"]["radial_refinement_difference"] < 1.0e-3
    assert metadata["figure"].removeprefix("docs/") in _read("docs/explanation/validation.md")


@pytest.mark.parametrize("page, phrase", [
    ("README.md", "bounded above by 2 by construction"),
    ("README.md", "docs/explanation/validation.md"),
    ("docs/explanation/validation.md", "not a ranking of native solvers"),
    ("docs/explanation/validation.md", "selected for successful tokamak polishing"),
    ("docs/explanation/high-order-force-balance.rst", "bounded above by 2 by construction"),
    ("docs/explanation/high-order-force-balance.rst", "never be quoted on its own"),
])
def test_force_certificate_claims_keep_their_bounds(page, phrase) -> None:
    assert phrase in _read(page)
    assert "demonstrably wins" not in _read("README.md")


def test_preconditioner_table_quotes_its_record() -> None:
    record = _record("benchmarks/preconditioner_2d_stiff_cases.json")
    assert record["schema"] == "vmex.preconditioner-2d-stiff-cases/2"
    provenance = record["provenance"]
    assert provenance["measurement_dirty"] is False and provenance["versions"]["jax"]
    page = _read("docs/reference/performance.rst")
    for case in record["cases"]:
        assert case["iterations_2d"] < case["iterations_1d"]
        assert case["wb_relative_difference"] < 1e-5
        if case["in_readme_figure"]:
            for value in (case["iterations_1d"], case["iterations_2d"]):
                assert f"     - {value}\n" in page, (case["key"], value)


def test_diagnostics_figure_matches_its_recorded_solve() -> None:
    record = _record("docs/_static/figures/readme_diagnostics.json")
    assert record["schema"] == "vmex.readme-diagnostics-figures/1"
    assert record["provenance"]["measurement_dirty"] is False
    evidence = _read("docs/explanation/validation.md")
    for case in record["cases"]:
        assert _sha(ROOT / case["figure"]) == case["figure_sha256"]
        assert _sha(ROOT / case["deck"]) == case["deck_sha256"]
        assert f"{100 * case['scalars']['betatotal']:.2f}" in evidence, case["key"]


# -- figures --------------------------------------------------------------------


def test_figure_manifest_matches_the_tree() -> None:
    manifest = json.loads(figure_tool.MANIFEST.read_text())
    assert manifest["schema"] == figure_tool.SCHEMA
    listed = [row["path"] for row in manifest["figures"]]
    assert sorted(listed) == sorted(p.relative_to(ROOT).as_posix() for p in figure_tool.figure_paths())
    assert figure_tool.refreshed(manifest) == manifest, "run python tools/update_figure_manifest.py"
    embedded = {name for page in _doc_pages()[:1] + _doc_pages()[2:]
                for name in re.findall(r"[\w./-]*?([\w-]+\.webp)", page.read_text())}
    assert embedded <= {Path(path).name for path in listed}


def test_figure_provenance_points_at_real_files() -> None:
    for row in json.loads(figure_tool.MANIFEST.read_text())["figures"]:
        where = row["path"]
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", row["generated"]), where
        assert row["reproducible"] in {"command", "manual", "external-data"}, where
        assert isinstance(row["bytes_verified"], bool), where
        assert not row["bytes_verified"] or row["reproducible"] == "command", where
        assert row["note"] and row["command"] and row["generator"], where
        for target in [row["generator"], row["record"], *row["inputs"]]:
            assert target is None or (ROOT / target).exists(), (where, target)


# -- benchmark drivers ------------------------------------------------------------


def test_baseline_driver_does_not_count_niter_exhaustion_as_convergence() -> None:
    result = _tool("run_baseline").parse_vmec2000({"ok": True, "stdout": (
        "\n 1000  1.29E-01  1.09E-01  3.95E-02\n"
        " Try increasing NITER or PRE_NITER if the preconditioner is on.\n"
        " EXECUTION TERMINATED NORMALLY\n")})
    assert result["ok"] and not result["converged"] and result["iterations"] == 1000


def test_device_parity_driver_contracts(tmp_path) -> None:
    parity = _tool("device_parity")
    assert parity._requested_devices("cpu,gpu", {"cpu": object()}) == (
        ["cpu"], {"gpu": "no GPU JAX device is available"})
    for name in ("dmerc_interior_mean", "jdotb_interior_mean", "glasser_d_r_interior_mean"):
        assert name in parity.METRIC_NAMES and name in parity._metrics(quick=True)
    cpu = {"state": np.array([1.0, 2.0]), "metrics": {"mhd_energy": (3.0, 4.0)}}
    gpu = {"state": np.array([1.0, 2.0 + 1e-10]), "metrics": {"mhd_energy": (3.0, 4.0)}}
    comparison = parity._compare_lanes(cpu, gpu, rtol=1e-7)
    assert comparison["status"] == "passed"
    assert comparison["forward"]["state_relative_l2"] == pytest.approx(1e-10 / np.sqrt(5.0))
    assert comparison["metrics"]["mhd_energy"]["gradient_relative_difference"] == 0.0

    reload = _tool("device_cache_reload")
    assert reload._parse_devices("gpu,cpu,gpu") == ("gpu", "cpu")
    with pytest.raises(ValueError, match="subset of cpu,gpu"):
        reload._parse_devices("tpu")
    (tmp_path / "nested").mkdir()
    (tmp_path / "first").write_bytes(b"abc")
    (tmp_path / "nested" / "second").write_bytes(b"12345")
    assert reload._cache_stats(tmp_path) == {"file_count": 2, "bytes": 8}

    def run(wall, forward, gradient):
        lane = {"forward": {"cold_wall_s": forward, "warm_wall_s": 2.0},
                "gradients": {"mhd_energy": {"cold_wall_s": gradient, "warm_wall_s": 1.0}}}
        return {"subprocess_wall_s": wall, "child": {"lanes": {"gpu": lane}}}

    assert reload._speedups(run(30.0, 12.0, 10.0), run(12.0, 4.0, 3.0), "gpu") == {
        "process_cache_reload_speedup": 2.5, "forward_cache_reload_speedup": 3.0,
        "gradient_cache_reload_speedup": pytest.approx(10.0 / 3.0),
        "reload_forward_warm_speedup": 2.0, "reload_gradient_warm_speedup": 3.0}
    assert reload._speedups({}, run(12.0, 4.0, 3.0), "gpu") is None


def test_tracked_text_has_no_machine_paths_or_ai_mentions():
    """Tracked text must omit machine paths and automated-tool attribution."""
    import re
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    this = Path(__file__).relative_to(root).as_posix()
    patterns = {
        "machine path": r"/Users/|/home/(?!runner)[a-z]|/private/tmp|/data\d+/|C:\\Users",
        "AI mention": r"Co-Authored-By|Generated with|Claude|Anthropic|ChatGPT|\bGPT\b|OpenAI|Gemini|Codex|Copilot",
    }
    out = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True).stdout.decode()
    bad = []
    for rel in (p for p in out.split("\0") if p and p != this):
        try:
            text = (root / rel).read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for name, pattern in patterns.items():
            bad += [f"{rel}: {name}: {m.group(0)}" for m in re.finditer(pattern, text)]
    assert not bad, "\n".join(bad[:20])


def test_tests_keep_solves_in_the_result_cache(tmp_path, monkeypatch):
    """Solves kept between runs go through ``conftest.result_cache``.

    A fixed ``/tmp`` path is shared by every user of a cluster node (the
    second user cannot write it) and by every backend, so a GPU run would
    check the results a CPU run left behind.
    """
    import tempfile

    from tests.conftest import result_cache

    fixed = [p.name for p in (ROOT / "tests").rglob("test_*.py")
             if re.search(r"""(Path|open|os\.path\.join)\(\s*["']/tmp|gettempdir\(\)\)""", p.read_text())]
    assert not fixed, fixed
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    path = result_cache("probe")
    assert path.is_dir() and path.parent.parent == tmp_path
    import jax
    assert path.name.startswith("probe-") and path.name.endswith(
        f"{jax.default_backend()}-x64{int(jax.config.jax_enable_x64)}")
    assert path.parent.stat().st_mode & 0o077 == 0
