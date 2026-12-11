"""Print ``name==floor`` for the pyproject.toml floors of the core and the extras named, on this Python.

The nightly floors lane installs these: ``pip install ".[neoclassical]" $(python tools/dependency_floors.py neoclassical)``.
"""
import runpy
import sys
from pathlib import Path

compat = runpy.run_path(str(Path(__file__).resolve().parents[1] / "vmex" / "_compat.py"))
floors = compat["floors"]
if unknown := set(sys.argv[1:]) - set(compat["declared"]()[1]):
    sys.exit(f"no such extra in pyproject.toml: {sorted(unknown)}")
print(" ".join(f"{name}=={floor}" for name, floor in floors(*sys.argv[1:]).items()))
