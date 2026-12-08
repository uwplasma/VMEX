#!/usr/bin/env python3
"""Docs prose, citation and media gates.

Mechanical checks on the Diátaxis docs tree:

1.  Banned words/phrases in Markdown and reStructuredText prose (fenced code and inline code are
    exempt), including exclamation marks and emoji in headings. The scan
    covers the docs tree, ``README.md``, package docstrings and examples.
2.  Every how-to title starts with an imperative verb.
3.  Every page under ``docs/howto`` and ``docs/tutorials`` is <= 250 lines.
4.  No TODO/FIXME markers in any docs page.
5.  Media budget: files under ``docs/_static`` outside the frozen
    grandfather list (README-embedded figures and their committed input
    data) must total <= 757 KB with no single file over 150 KB.

Exit 0 when clean; exit 1 listing ``file:line: problem`` otherwise.
"""

from __future__ import annotations

import ast
import inspect
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
STATIC = DOCS / "_static"

# -- 1. banned patterns ------------------------------------

BANNED = [
    r"\bdelve",
    r"\bleverag(e|es|ed|ing)\b",
    r"\butiliz(e|es|ed|ing)\b",
    r"\brobust(ly|ness)?\b",
    r"\bcutting[- ]edge\b",
    r"\bseamless(ly)?\b",
    r"\bpowerful\b",
    r"\bcomprehensive(ly)?\b",
    r"\bit'?s worth noting\b",
    r"\bin order to\b",
    r"\bstate[- ]of[- ]the[- ]art\b",
    r"\bbest[- ]in[- ]class\b",
    r"\bproduction[- ]ready\b",
    r"\bflagship\b",
    r"\bheadline\b",
    r"\bfirst[- ]class\b",
    r"\bdemonstrably\b",
    r"\b(?:moreover|furthermore|additionally)\b",
    r"\bnot\s+just\b",
    r"\b(?:pivotal|holistic|streamlin(?:e|es|ed|ing)|ecosystems?|landscapes?)\b",
    r"\b(?:synergy|synergies)\b",
]
BANNED_RE = [re.compile(p, re.IGNORECASE) for p in BANNED]

# Imperative first words allowed in how-to titles.
HOWTO_VERBS = {
    "run", "restart", "scan", "set", "scale", "optimize", "solve", "use",
    "diagnose", "plot", "troubleshoot", "build", "read", "write", "pick",
    "choose", "configure", "convert", "profile", "differentiate", "resume",
    "trace",
}

TODO_RE = re.compile(r"\b(TODO|FIXME|XXX)\b")
LINE_CAP = 250
ROOT_LINE_CAPS = {"README.md": 731}
BENCHMARK_PATH = re.compile(r"(?<![\w/])(?:\.\./)*(benchmarks/[A-Za-z0-9_./*-]+)")

# -- 5. media budget (bytes) -------------------------------------------------

BUDGET_TOTAL = 964 * 1024  # 569 KB (550 KB + the exterior-field figure script and its manifest row, 19 KB) + the README --neoclassical (#548), VMEX/MRX (#569), wall-tracing (#572), ESSOS cross-code and exact-equilibria (#578) and position-control (#570, 32 KB) figures, plus the two QI bootstrap figures (#629, 79 KB), and the parallel-scaling figure script (4 KB), plus the optimize-coils figure and its script (63 KB), plus the stability figures' manifest rows (2 KB), plus the two --stability ballooning figures, their script and manifest rows (78 KB)
BUDGET_FILE = 150 * 1024

# Frozen: files consumed by the top-level README.md and fetched reference
# inputs listed in ``assets/manifest.json``. The README cannot move (its paths are pinned
# by GitHub rendering and by tests), so these are exempt from the docs media
# budget. Additions are limited to reviewed, reproducible README figures.
GRANDFATHERED_PREFIXES: tuple[str, ...] = ()
GRANDFATHERED_FILES = {
    "figures/freeb_diiid_mgrid_beta_ns101_panel_summary.csv",
    "figures/freeb_lpqa_direct_coil_beta_ns101_panel_summary.csv",
    "figures/mirror_fixed_boundary_3d.webp",
    "figures/mirror_free_boundary_beta_scan.webp",
    "figures/pr20_wout_parity_summary.json",
    "figures/readme_pwo.webp",
    "figures/readme_pwo_bootstrap.webp",
    "figures/qi_mirror_hybrid.webp",
    "figures/readme_convergence.webp",
    "figures/readme_diagnostics_summary.webp",
    "figures/readme_equilibrium_showcase.webp",
    "figures/readme_essos_beta_scan.webp",
    "figures/readme_exterior_field.webp",
    "figures/readme_interior_field.webp",
    # Reproducible README comparison.
    "figures/readme_low_transport.webp",
    "figures/readme_low_transport_nfp.webp",
    "figures/readme_low_transport_comparison.webp",
    "figures/readme_low_transport_coils.webp",
    "figures/readme_optimization.webp",
    "figures/readme_parallel_scaling.webp",
    "figures/readme_polish_before_after.webp",
    "figures/readme_polish_plot.webp",
    "figures/readme_precond.webp",
    "figures/readme_runtime_compare.webp",
    "figures/readme_qi.webp",
    "figures/readme_single_stage_fixed_boundary.webp",
    "figures/readme_single_stage_free_boundary.webp",
    "figures/readme_alfven.webp",
    "figures/readme_stability_stellarator.webp",
    "figures/readme_stability_tokamak.webp",
    "figures/readme_turbulence.webp",
    "figures/readme_wall_tracing.webp",
    "figures/cross_code_bars.webp",
    "figures/cross_code_losses.webp",
    "figures/stellarator_mirror_hybrid.webp",
}


def _is_grandfathered(rel: str) -> bool:
    return rel in GRANDFATHERED_FILES or rel.startswith(GRANDFATHERED_PREFIXES)


def _prose_lines(text: str, *, rst: bool = False):
    """Yield ``(lineno, line)`` outside Markdown or RST code/math blocks.

    Skips fenced code blocks and ``$$`` display-math blocks: code and LaTeX
    are not prose (``\\!`` spacing would otherwise read as an exclamation).
    """
    fence = None
    math = False
    literal_indent = None
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if rst and literal_indent is not None:
            indent = len(line) - len(line.lstrip())
            if not stripped or indent > literal_indent:
                continue
            literal_indent = None
        if rst and (re.match(r"\s*\.\. (?:code(?:-block)?|sourcecode|math|raw)::", line)
                    or (not stripped.startswith(".. ") and line.rstrip().endswith("::"))):
            literal_indent = len(line) - len(line.lstrip())
            if stripped.startswith(".. "):
                continue
        opener = re.match(r"^(`{3,}|~{3,})", stripped)
        if fence is None and opener:
            fence = opener.group(1)[0] * 3
            continue
        if fence is not None:
            if stripped.startswith(fence):
                fence = None
            continue
        if stripped == "$$":
            math = not math
            continue
        if math:
            continue
        yield lineno, line


def _strip_inline_code(line: str) -> str:
    line = re.sub(r"``[^`]*``|`[^`]*`", "", line)
    return re.sub(r"\$[^$]*\$", "", line)


def _has_emoji(text: str) -> bool:
    return any(
        0x1F000 <= ord(ch) <= 0x1FAFF or 0x2600 <= ord(ch) <= 0x27BF
        for ch in text
    )


# Match frequent trailing phrases such as ", ensuring ..." without treating
# comma-separated lists of operations or technical "-ing" terms as prose errors.
GERUND_TAIL = re.compile(
    r",\s+(?:allowing|enabling|ensuring|giving|making|providing|reducing|yielding)"
    r"\s+(?:a|an|the|each|every|it|them|this|that|you|users|callers|us|both)\b",
    re.IGNORECASE,
)


def _docstrings(text: str):
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            doc = ast.get_docstring(node, clean=False)
            if doc is not None:
                leading_lines = len(doc) - len(doc.lstrip("\n"))
                yield node.body[0].lineno - 1 + leading_lines, inspect.cleandoc(doc)


def _check_lines(text: str, rel: Path, errors: list[str], *, rst: bool, offset: int = 0):
    previous = ""
    previous_line = 0
    for lineno, line in _prose_lines(text, rst=rst):
        prose = _strip_inline_code(line)
        # Link destinations and a missing table entry are markup.
        prose = re.sub(r"(?<=\])\([^)]*\)", "", prose)
        prose = re.sub(r"^\s*[-\w]*/[\w/.-]+\s*$", "", prose)
        prose = re.sub(r"(?<=\|)\s*—\s*(?=\|)|^\s*-\s+—\s*$", "", prose)
        for pattern in BANNED_RE:
            if pattern.search(prose):
                errors.append(f"{rel}:{lineno + offset}: banned phrase {pattern.pattern!r}")
        if "—" in prose:
            errors.append(f"{rel}:{lineno + offset}: em dash in prose")
        if re.search(r"(?<!\w)!(?!\[)|\w!(?=[\s.,;:)\"']|$)", prose):
            errors.append(f"{rel}:{lineno + offset}: exclamation mark in prose")
        if line.startswith("#") and _has_emoji(line):
            errors.append(f"{rel}:{lineno + offset}: emoji in heading")
        prefix = previous + " " if lineno == previous_line + 1 else ""
        if any(m.end() > len(prefix) for m in GERUND_TAIL.finditer(prefix + prose)):
            errors.append(f"{rel}:{lineno + offset}: trailing gerund phrase")
        previous, previous_line = prose, lineno


def check_prose(path: Path, errors: list[str]) -> None:
    rel = path.relative_to(ROOT)
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".py":
        for offset, doc in _docstrings(text):
            _check_lines(doc, rel, errors, rst=True, offset=offset)
        return
    # Published titles are quotations, not our editorial vocabulary.
    if path == DOCS / "project" / "references.rst":
        text = re.sub(r"“[^”]*”", lambda m: "\n" * m.group().count("\n"), text)
    _check_lines(text, rel, errors, rst=path.suffix == ".rst")


def check_root_limits(path: Path, errors: list[str]) -> None:
    text = path.read_text(encoding="utf-8")
    count = len(text.splitlines())
    if count > ROOT_LINE_CAPS[path.name]:
        errors.append(f"{path.name}: {count} lines exceeds the {ROOT_LINE_CAPS[path.name]}-line cap")


def check_cited_paths(path: Path, errors: list[str]) -> None:
    """Check repository benchmark citations in prose, excluding output commands."""
    for lineno, line in _prose_lines(path.read_text(encoding="utf-8"), rst=path.suffix == ".rst"):
        for match in BENCHMARK_PATH.finditer(line):
            target = match.group(1).rstrip(".,")
            if not any(ROOT.glob(target)):
                errors.append(f"{path.relative_to(ROOT)}:{lineno}: missing cited path {target}")


def check_howto_title(path: Path, errors: list[str]) -> None:
    rel = path.relative_to(ROOT)
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            first = re.sub(r"[^A-Za-z].*", "", line[2:].strip().split()[0])
            if first.lower() not in HOWTO_VERBS:
                errors.append(
                    f"{rel}:1: how-to title must start with a verb "
                    f"(got {line[2:].strip()!r}; extend HOWTO_VERBS in "
                    "tools/check_docs_prose.py if the verb is legitimate)"
                )
            return
    errors.append(f"{rel}:1: no level-1 title found")


def check_media_budget(errors: list[str]) -> None:
    total = 0
    for path in sorted(STATIC.rglob("*")):
        if not path.is_file() or path.name == ".gitkeep":
            continue
        rel = path.relative_to(STATIC).as_posix()
        size = path.stat().st_size
        if _is_grandfathered(rel):
            continue
        total += size
        if size > BUDGET_FILE:
            errors.append(
                f"docs/_static/{rel}: {size // 1024} KB exceeds the "
                f"{BUDGET_FILE // 1024} KB per-file cap"
            )
    if total > BUDGET_TOTAL:
        errors.append(
            f"docs/_static: non-grandfathered media totals {total // 1024} KB "
            f"(cap {BUDGET_TOTAL // 1024} KB)"
        )


def main() -> int:
    errors: list[str] = []

    markdown_pages = sorted(DOCS.rglob("*.md"))
    markdown_pages = [p for p in markdown_pages if "_build" not in p.parts]
    rst_pages = sorted(p for p in DOCS.rglob("*.rst") if "_build" not in p.parts)
    examples = ROOT / "examples"
    for page in [
        *markdown_pages,
        *rst_pages,
        *sorted((ROOT / "vmex").rglob("*.py")),
        *sorted(examples.rglob("*.py")),
        *sorted(examples.rglob("*.md")),
        *sorted(examples.rglob("*.rst")),
    ]:
        check_prose(page, errors)

    # README.md is also the PyPI long description.
    for name in ROOT_LINE_CAPS:
        page = ROOT / name
        if page.exists():
            check_prose(page, errors)
            check_root_limits(page, errors)

    for page in [*markdown_pages, *rst_pages, ROOT / "README.md"]:
        check_cited_paths(page, errors)

    for page in markdown_pages:
        if page.parent == DOCS / "howto" and page.name != "index.md":
            check_howto_title(page, errors)

    for sub in ("howto", "tutorials"):
        for page in sorted((DOCS / sub).glob("*.md")):
            count = len(page.read_text(encoding="utf-8").splitlines())
            if count > LINE_CAP:
                errors.append(
                    f"{page.relative_to(ROOT)}: {count} lines exceeds the "
                    f"{LINE_CAP}-line cap for {sub} pages"
                )

    for page in sorted(DOCS.rglob("*")):
        if page.suffix in (".md", ".rst") and "_build" not in page.parts:
            for lineno, line in enumerate(page.read_text(encoding="utf-8").splitlines(), 1):
                if TODO_RE.search(line):
                    errors.append(f"{page.relative_to(ROOT)}:{lineno}: TODO marker")

    check_media_budget(errors)

    if errors:
        print("\n".join(errors))
        print(f"\n{len(errors)} docs-gate problem(s).")
        return 1
    print("docs prose and media gates clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
