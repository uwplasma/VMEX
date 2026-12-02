"""LASYM finite-pressure deck starts with finite forces (VMEC2000 readin.f orientation).

``input.basic_non_stellsym_pressure`` carries ``AM``/``GAMMA`` pressure.  Its
boundary must be oriented so that ``rbc(0,1)*zbs(0,1) > 0`` and
``rbs(0,1) = zbc(0,1)`` (``readin.f`` angle shift ``delta = 0``): the
mirror-image ``Z -> -Z`` deck gives ``delta = pi/2``, defeats the ``lflip``
test, leaves ``signgs*sqrt(g) < 0`` after the axis re-guess, and the
adiabatic closure ``mass / vp**gamma`` is NaN (VMEC2000 behaves identically).
"""

from pathlib import Path

import numpy as np
import pytest

import jax

jax.config.update("jax_enable_x64", True)

from vmex.core import solver
from vmex.core.input import VmecInput

DECK = Path(__file__).resolve().parents[1] / "examples" / "data" / "input.basic_non_stellsym_pressure"


def test_lasym_pressure_deck_converges_from_first_ns():
    inp = VmecInput.from_file(str(DECK))
    assert inp.rbc[inp.ntor, 1] * inp.zbs[inp.ntor, 1] > 0
    assert inp.rbs[inp.ntor, 1] == inp.zbc[inp.ntor, 1]
    resolution = solver.resolution_from_input(inp, ns=13)
    result = solver.solve(inp, resolution, ftol=1e-6, max_iterations=400, mode="cli")
    assert np.isfinite([float(result.fsqr), float(result.fsqz), float(result.fsql)]).all()
    assert result.converged


def test_lasym_3d_pressure_deck_matches_vmec2000():
    """Converged 3-D asymmetric equilibrium against VMEC2000.

    Reference: VMEC2000 9.0 (STELLOPT d05a4a1) on this deck with
    ``NS_ARRAY = 11``, ``FTOL_ARRAY = 1e-14``, ``NITER_ARRAY = 20000``
    (converged in 1055 iterations), values read from its wout.  The cosine
    lambda axis closure moves ``lmnc`` on the first half surface by a factor
    of two and the geometry by about 1e-6 relative; this code agrees to 1e-10.
    The live field-line ``lmnc`` table carries the same closure as the wout.
    """
    from vmex.core.stability import _ballooning_context
    from vmex.core.turbulence import _wout_ballooning_context
    from dataclasses import replace

    from vmex.core import optimize as opt

    inp = replace(VmecInput.from_file(str(DECK)), ns_array=np.array([11]),
                  ftol_array=np.array([1e-14]), niter_array=np.array([20000]))
    eq = opt.solve_equilibrium(inp)
    wout = eq.wout
    index = {(int(m), int(n)): k for k, (m, n) in enumerate(zip(wout.xm, wout.xn))}
    modes = [index[mn] for mn in ((0, 1), (0, 2), (1, 0), (1, 1))]

    assert float(wout.wb) == pytest.approx(1.678108217200972e+03, rel=1e-11)
    np.testing.assert_allclose(
        np.asarray(wout.iotaf)[[1, 5, 10]],
        [1.383150434538707e-01, 1.373316533288918e-01, 1.362943543149534e-01], rtol=1e-9)
    expected = {
        ("rmns", 5): [5.532334111377071e-02, -9.874601694557640e-04, 6.932539339032863e-02, 3.524893759584614e-01],
        ("zmnc", 5): [4.869401342729896e-02, -6.136440828928015e-03, 6.891624224766725e-02, 3.499696387618944e-01],
        ("lmnc", 1): [-3.973497472721100e-03, -2.097671686618544e-03, -2.266020671231083e-03, 3.557108240741428e-03],
        ("lmnc", 5): [-3.851995217181420e-03, -1.935145661023844e-03, -9.259831120541772e-03, -3.901930873297220e-03],
        ("lmns", 1): [6.301910378844912e-02, -3.943699311765168e-02, -4.716588477757994e-02, -8.820507358857994e-03],
    }
    for (name, js), values in expected.items():
        np.testing.assert_allclose(np.asarray(getattr(wout, name))[js, modes], values,
                                   rtol=0, atol=1e-9, err_msg=f"{name}[{js}]")

    live = np.asarray(_ballooning_context(eq.state, eq.runtime)["lmnc"])
    from_wout = np.asarray(_wout_ballooning_context(wout)["lmnc"])
    m0 = np.asarray(wout.xm) == 0
    np.testing.assert_allclose(live[:, m0], from_wout[:, m0], rtol=0, atol=1e-12)
