"""Print ``name==floor`` for the pyproject.toml floors of the core and the extras named, on this Python.

The nightly floors lane installs these: ``pip install ".[coils]" $(python tools/dependency_floors.py coils)``.
"""
import runpy
import sys
from pathlib import Path

floors = runpy.run_path(str(Path(__file__).resolve().parents[1] / "vmex" / "_compat.py"))["floors"]
print(" ".join(f"{name}=={floor}" for name, floor in floors(*sys.argv[1:]).items()))
