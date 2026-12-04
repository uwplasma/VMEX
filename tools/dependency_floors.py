"""Print ``name==floor`` for every lower bound in pyproject.toml of the core and the extras named.

The nightly floors lane installs exactly these pins, on the Python it runs::

    pip install ".[coils,freeb]" $(python tools/dependency_floors.py coils freeb)

Needs ``packaging`` (and ``tomli`` on Python 3.10), not an installed VMEX.
"""

import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("_compat", Path(__file__).resolve().parents[1] / "vmex" / "_compat.py")
compat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compat)
print(" ".join(f"{name}=={floor}" for name, floor in compat.floors(*sys.argv[1:]).items()))
