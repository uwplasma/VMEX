#!/usr/bin/env python3
"""Classify which numerical lanes a pull request needs, and whether coverage applies."""

from __future__ import annotations

import argparse
import ast
import difflib
from fnmatch import fnmatch
import functools
import json
from pathlib import Path
import re
import subprocess
import sys
import tokenize
import io
from collections.abc import Callable, Iterable, Mapping


DOCUMENTATION_SUFFIXES = {
    ".gif",
    ".jpeg",
    ".jpg",
    ".md",
    ".pdf",
    ".png",
    ".rst",
    ".svg",
    ".webp",
}


def classify(paths: Iterable[str], *, force_all: bool = False) -> tuple[bool, bool]:
    """Return ``(run_tests, run_coverage)`` for changed repository paths.

    Only documentation and rendered media bypass the numerical matrix. Unknown
    files remain conservative and run it. Changed-line coverage is necessary
    only when executable package code changed; test, workflow, and tool changes
    still run the matrix but do not spend another job combining coverage.
    """

    if force_all:
        return True, True
    changed = tuple(path.strip("/") for path in paths if path.strip("/"))
    if not changed:
        return True, True
    documentation_only = all(
        "/." not in path
        and any(path.lower().endswith(suffix) for suffix in DOCUMENTATION_SUFFIXES)
        for path in changed
    )
    run_tests = not documentation_only
    run_coverage = any(
        path.startswith("vmex/") and path.lower().endswith(".py")
        for path in changed
    )
    return run_tests, run_coverage


# -- lane selection ----------------------------------------------------------
#
# Whole-matrix runs are the safe default. Only changes confined to test,
# benchmark, example and documentation files can be narrowed, because nothing
# there is imported by the package itself: the lanes that own the touched test
# modules are sufficient. Package code, tooling, workflows and packaging all
# keep the full matrix, since any of them can change any lane's result.

ROOT = Path(__file__).resolve().parents[1]
NARROWABLE_PREFIXES = ("tests/", "benchmarks/", "examples/", "docs/")
_IMPORTS = re.compile(r"^\s*(?:from|import)\s+(examples)\b", re.MULTILINE)


def _is_narrowable(path: str) -> bool:
    """Whether ``path`` can be attributed to particular lanes.

    Documentation is narrowable wherever it sits, including the root
    README: prose cannot change what the package computes,
    only what the documentation guards read. Everything else must sit under a
    tree the package does not import.
    """
    return path.startswith(NARROWABLE_PREFIXES) or any(
        path.lower().endswith(suffix) for suffix in DOCUMENTATION_SUFFIXES
    )


def _owning_lanes(modules: Iterable[str], manifest: dict) -> set[str]:
    """PR lanes that run any of ``modules``: record ownership or a node selector."""
    wanted = set(modules)
    lanes: set[str] = set()
    for record in manifest["records"]:
        path, lane_list = record[0], record[-1]
        if path in wanted:
            lanes |= {lane for lane in lane_list if lane.startswith("pr-")}
    # A selector lane (``pr-device`` and the like) runs nodes of
    # modules it does not own; a change to such a module must run it too.
    for lane, selectors in manifest.get("selectors", {}).items():
        if lane.startswith("pr-") and any(
                selector.split("::", 1)[0] in wanted for selector in selectors):
            lanes.add(lane)
    return lanes


def _tests_referencing(paths: Iterable[str], root: Path) -> set[str]:
    """Test modules that import or name any of ``paths``.

    Tests reach example code both ways: an import for helpers, and a
    literal path for scripts they execute. Missing either
    would silently drop a lane, so both are matched.
    """
    targets = list(paths)
    if not targets:
        return set()
    packages = {path.split("/", 1)[0] for path in targets if path.endswith(".py")}
    stems = {Path(path).name for path in targets}
    stems |= {Path(path).stem for path in targets if path.endswith(".py")}
    found = set()
    for path in sorted((root / "tests").rglob("test_*.py")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        imported = any(m.group(1) in packages for m in _IMPORTS.finditer(text))
        named = any(re.search(rf"(?<![A-Za-z0-9]){re.escape(stem)}(?![A-Za-z0-9])", text)
                    for stem in stems)
        if imported or named:
            found.add(path.relative_to(root).as_posix())
    return found


def needed_lanes(paths: Iterable[str], *, manifest=None, root=None) -> set[str] | None:
    """PR lanes this change needs, or ``None`` when the full matrix is required.

    An empty set means no numerical lane is needed at all, which only happens
    for documentation and data files that no test names.
    """
    root = Path(root) if root is not None else ROOT
    changed = tuple(path.strip("/") for path in paths if path.strip("/"))
    if not changed or not all(_is_narrowable(path) for path in changed):
        return None
    if manifest is None:
        manifest = json.loads((root / "tests" / "manifest.json").read_text(encoding="utf-8"))

    modules = {path for path in changed if path.startswith("tests/") and path.endswith(".py")}
    scripts = [path for path in changed
               if path.startswith("examples/") and path.endswith(".py")]
    documents = [path for path in changed
                 if any(path.lower().endswith(suffix) for suffix in DOCUMENTATION_SUFFIXES)]
    modules |= _tests_referencing(scripts + documents, root)
    unattributed = [path for path in changed
                    if path.endswith(".py") and path not in modules
                    and path not in scripts]
    if unattributed:
        return None
    if scripts and not modules:           # a script no test names: stay safe
        return None
    if not modules:
        return set()
    lanes = _owning_lanes(modules, manifest)
    return lanes or None                  # an unowned module: stay safe


# -- package code ------------------------------------------------------------
#
# A change to package code needs the lanes that execute what it changes. The
# changed lines are attributed to the functions that hold them, and a lane is
# needed when the latest green run on main executed the body of one of those
# functions. Module-level lines need every lane that imported the module. The
# solver core runs under every lane, so it always keeps the full matrix, and so
# does anything the coverage cannot place: a function that main does not have
# yet, or a lane whose coverage is missing. Files that coverage omits (the
# optional-extra drivers) go to the lanes of the tests that name them.

CORE = frozenset({"vmex/core/solver.py", "vmex/core/implicit.py"})
MODULE = ""                               # key of a module-level change


@functools.cache
def _coverage_omit() -> tuple[str, ...]:
    """Coverage ``omit`` patterns: files no lane measures, so none can be placed."""
    try:
        import tomllib
    except ModuleNotFoundError:           # Python 3.10
        import tomli as tomllib

    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return tuple(config["tool"]["coverage"]["run"].get("omit", ()))


def _function_spans(source: str) -> list[tuple[int, int, int, str]]:
    """``(def line, first body line, last line, qualified name)`` per function."""
    spans = []

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = f"{prefix}{child.name}"
                if not isinstance(child, ast.ClassDef):
                    spans.append((child.lineno, child.body[0].lineno, child.end_lineno, name))
                visit(child, f"{name}.")
            else:
                visit(child, prefix)

    visit(ast.parse(source), "")
    return spans


def _code_lines(source: str) -> set[int]:
    """Lines that hold code, string contents included; blank and comment-only lines do not."""
    skip = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT,
            tokenize.DEDENT, tokenize.ENDMARKER}
    lines: set[int] = set()
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type not in skip:
            lines.update(range(token.start[0], token.end[0] + 1))
    return lines


def _holder(spans, line: int) -> str:
    """The innermost function that holds ``line``, or :data:`MODULE`."""
    holding = [span for span in spans if span[0] <= line <= span[2]]
    return max(holding)[3] if holding else MODULE


def touched_functions(before: str | None, after: str | None) -> set[str]:
    """Functions of ``before`` that a change to ``after`` can alter.

    Lines in a function that ``before`` lacks belong to new code, which only
    changed callers or new tests can reach; they add nothing. Blank and
    comment lines add nothing either.
    """
    if before is None:
        return set()
    old, new = before.splitlines(), (after or "").splitlines()
    old_spans = _function_spans(before)
    new_spans = _function_spans(after) if after is not None else []
    old_code = _code_lines(before)
    new_code = _code_lines(after) if after is not None else set()
    existing = {span[3] for span in old_spans}
    touched = set()
    matcher = difflib.SequenceMatcher(None, old, new, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        for code, spans, first, stop in ((old_code, old_spans, i1, i2), (new_code, new_spans, j1, j2)):
            for index in range(first, stop):
                if index + 1 in code:
                    holder = _holder(spans, index + 1)
                    if holder == MODULE or holder in existing:
                        touched.add(holder)
    return touched


def package_lanes(
    changes: Mapping[str, tuple[str | None, str | None]],
    executed: Mapping[str, Mapping[str, set[int]]],
    reference: Callable[[str], str | None],
) -> set[str] | None:
    """Parity lanes that execute the package code in ``changes``.

    ``changes`` maps a path to its source before and after the change,
    ``executed`` maps a lane to the lines it executed per path, and
    ``reference`` returns a path's source at the commit that coverage was
    measured on. ``None`` means every lane.
    """
    lanes: set[str] = set()
    for path, (before, after) in changes.items():
        if path in CORE:
            return None
        touched = touched_functions(before, after)
        if not touched:
            continue
        measured = {lane: lines.get(path, set()) for lane, lines in executed.items()}
        if not any(measured.values()):
            continue                      # no parity lane imports it
        source = reference(path)
        if source is None:
            return None
        bodies: dict[str, set[int]] = {}
        for _, first, last, name in _function_spans(source):
            bodies.setdefault(name, set()).update(range(first, last + 1))
        for name in touched:
            if name != MODULE and name not in bodies:
                return None
            for lane, lines in measured.items():
                if lines and (name == MODULE or lines & bodies[name]):
                    lanes.add(lane)
    return lanes


def select_lanes(paths: Iterable[str], entries, *, manifest=None, root=None,
                 package: Callable[[list[str]], set[str] | None] | None = None) -> list:
    """Return the matrix ``entries`` this change needs, conservatively.

    ``package`` attributes changed package modules to matrix lanes; without
    it a package change keeps every lane.
    """
    changed = [path.strip("/") for path in paths if path.strip("/")]
    code = [path for path in changed if path.startswith("vmex/") and path.endswith(".py")]
    if package is None or not code:
        lanes, picked = needed_lanes(changed, manifest=manifest, root=root), set()
    else:
        root = Path(root) if root is not None else ROOT
        if manifest is None:
            manifest = json.loads((root / "tests" / "manifest.json").read_text(encoding="utf-8"))
        rest = [path for path in changed if path not in code]
        lanes = needed_lanes(rest, manifest=manifest, root=root) if rest else set()
        omitted = [path for path in code
                   if any(fnmatch(path, pattern) for pattern in _coverage_omit())]
        if omitted and lanes is not None:
            named = _owning_lanes(_tests_referencing(omitted, root), manifest)
            lanes = lanes | named if named else None
        measured = [path for path in code if path not in omitted]
        picked = package(measured) if measured else set()
    if lanes is None or picked is None:
        return list(entries)
    return [entry for entry in entries if entry["lane"] in picked or any(
        one in lanes for key in ("selector", "serial") for one in str(entry.get(key, "")).split())]


def _git_show(revision: str, path: str) -> str | None:
    result = subprocess.run(["git", "show", f"{revision}:{path}"], cwd=ROOT,
                            capture_output=True, text=True, encoding="utf-8", errors="replace")
    return result.stdout if result.returncode == 0 else None


def _executed_lines(directory: Path) -> dict[str, dict[str, set[int]]]:
    """Lines per path from ``coverage.parity-<lane>`` files below ``directory``."""
    from coverage import CoverageData

    executed = {}
    for path in sorted(directory.rglob("coverage.parity-*")):
        data = CoverageData(basename=str(path))
        data.read()
        executed[path.name.removeprefix("coverage.parity-")] = {
            name: set(data.lines(name) or ()) for name in data.measured_files()}
    return executed


def _coverage_attribution(directory: Path, measured_at: str, base: str, lanes: set[str]):
    """A ``package`` callable for :func:`select_lanes` from main's parity coverage."""
    try:
        executed = _executed_lines(directory) if directory.is_dir() else {}
    except Exception as error:
        print(f"every parity lane: unreadable coverage ({error!r})", file=sys.stderr)
        return None
    unmeasured = lanes - set(executed)
    if not executed or _git_show(measured_at, "pyproject.toml") is None:
        print(f"every parity lane: no coverage of main at {measured_at}", file=sys.stderr)
        return None

    def package(paths: list[str]) -> set[str] | None:
        changes = {path: (_git_show(base, path), (ROOT / path).read_text(encoding="utf-8")
                          if (ROOT / path).is_file() else None) for path in paths}
        try:
            picked = package_lanes(changes, executed, lambda path: _git_show(measured_at, path))
        except Exception as error:        # a file that does not parse, say: run every lane
            print(f"every parity lane: {error!r}", file=sys.stderr)
            return None
        return None if picked is None else picked | unmeasured

    return package


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="select the full main-branch gate")
    parser.add_argument("--null", action="store_true", help="read NUL-delimited paths")
    parser.add_argument("--matrix", help="emit the needed subset of this JSON matrix")
    parser.add_argument("--coverage", type=Path,
                        help="directory with main's coverage.parity-<lane> files")
    parser.add_argument("--measured-at", help="commit the --coverage files were measured on")
    parser.add_argument("--base", help="commit the change is compared against")
    args = parser.parse_args(argv)
    payload = sys.stdin.buffer.read()
    separator = b"\0" if args.null else b"\n"
    paths = [
        item.decode("utf-8", errors="surrogateescape")
        for item in payload.split(separator)
    ]
    run_tests, run_coverage = classify(paths, force_all=args.all)
    print(f"run_tests={str(run_tests).lower()}")
    print(f"run_coverage={str(run_coverage).lower()}")
    if args.matrix:
        entries = json.loads(args.matrix)
        package = None
        if args.coverage and args.measured_at and args.base:
            package = _coverage_attribution(args.coverage, args.measured_at, args.base,
                                            {entry["lane"] for entry in entries})
        needed = entries if args.all else select_lanes(paths, entries, package=package)
        print(f"matrix={json.dumps(needed, separators=(',', ':'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
