"""vmex: differentiable 3D MHD equilibrium solver and optimizer for fusion plasmas.

The core iteration follows the VMEC2000 algorithm.

Every name below is a lazy attribute of the top-level package
(``import vmex as vj``): the owning module is imported on first access, and
``vmex.__all__`` lists exactly these names plus ``__version__``.  Each entry
links to the module that documents it.

**Inputs and run controls**

- :class:`~vmex.core.input.VmecInput`, INDATA / VMEC++-JSON input pytree
- :class:`~vmex.core.run_options.RunOptions` /
  :class:`~vmex.core.run_options.InputRequest` /
  :func:`~vmex.core.run_options.read_input_request`, ``!@VMEX`` directives
  and the JSON ``_vmex`` section (execution metadata, never physics)

**Solvers**

- :func:`~vmex.core.solver.solve`, single-grid fixed-boundary solve
- :func:`~vmex.core.multigrid.solve_multigrid`, NS_ARRAY ladder (runvmec.f)
- :func:`~vmex.core.multigrid.solve_file`. Run a deck the way the CLI does
  (directives honored, ``wout_<case>.nc`` written)
- :func:`~vmex.core.freeboundary.solve_free_boundary`, NESTOR free boundary
- :func:`~vmex.core.freeboundary.relax_free_boundary_constraint`, remove the constraint bias of a free-boundary LCFS
- :func:`~vmex.core.multigrid.solve_free_boundary_multigrid`, free-boundary ladder
- :func:`~vmex.core.freeboundary.solve_phiedge`, PHIEDGE whose free-boundary
  LCFS meets a target outboard radius or volume
- :func:`~vmex.core.freeboundary_implicit.phiedge_root`, that PHIEDGE with
  its implicit-function-theorem gradient
- :func:`~vmex.core.freeboundary_implicit.make_free_boundary_config` /
  :func:`~vmex.core.freeboundary_implicit.solve_free_boundary_implicit` /
  :func:`~vmex.core.freeboundary_implicit.solve_free_boundary_implicit_status`
  - coupled NESTOR/VMEC implicit derivative
- :func:`~vmex.core.newton.solve_free_boundary_newton` →
  :class:`~vmex.core.newton.NewtonResult`, opt-in Newton polish of a
  free-boundary equilibrium on its coupled root
- :func:`~vmex.core.restart.state_from_wout` /
  :func:`~vmex.core.restart.restart_state`, hot restart from any wout
  (also ``solve*(..., restart_from=...)``)

**Outputs and scaling**

- :class:`~vmex.core.wout.WoutData` / :func:`~vmex.core.wout.read_wout` /
  :func:`~vmex.core.wout.write_wout` / :func:`~vmex.core.wout.wout_from_state`
  / :func:`~vmex.core.wout.wout_from_result` (the one-call form: deck + solve result)
- :func:`~vmex.core.statephysics.wout_tables_from_state`, the wout radial and Fourier
  tables of a state, traceable (gradients flow)
- :func:`~vmex.core.turbulence.gk_fieldline_geometry_from_wout`, GK
  field-line geometry from any compatible wout, without a solve
- :func:`~vmex.core.scaling.scale_input` / :func:`~vmex.core.scaling.scale_wout`
  / :func:`~vmex.core.scaling.scale_mgrid`, dimensional similarity transforms
- :func:`~vmex.core.scaling.axis_field` / :func:`~vmex.core.scaling.match_b0`.
  ``|B|`` on the magnetic axis, and the scaled deck that sets it
- :func:`~vmex.core.setup.boundary_volume`, input-boundary volume, the
  ``TVOLUME`` that holds an optimized plasma at its seed size

**High-order reconstruction and strong-force certificate**

- :class:`~vmex.core.strong_force.HighOrderEquilibriumState` /
  :func:`~vmex.core.strong_force.high_order_state_from_wout` /
  :func:`~vmex.core.strong_force.lift_high_order_state`, axis-regular
  continuous reconstruction
  (:func:`~vmex.core.strong_force.traced_lift` is its traceable form)
- :func:`~vmex.core.strong_force.evaluate_high_order_fields` →
  :class:`~vmex.core.strong_force.HighOrderFieldSamples`;
  :func:`~vmex.core.strong_force.evaluate_high_order_surface` →
  :class:`~vmex.core.strong_force.HighOrderSurfaceSamples`
- :func:`~vmex.core.strong_force.evaluate_strong_force` →
  :class:`~vmex.core.strong_force.StrongForceSamples`;
  :func:`~vmex.core.strong_force.certify_strong_force` →
  :class:`~vmex.core.strong_force.StrongForceReport` (carrying two
  :class:`~vmex.core.strong_force.ForceErrorNormalizations`, whole-domain
  and windowed) /
  :func:`~vmex.core.strong_force.plot_strong_force_report`, independent
  strong-force certificate
- :func:`~vmex.core.omnigenity.boozer_spectrum_state` /
  :func:`~vmex.core.omnigenity.boozer_spectrum_high_order`, Boozer ``|B|``
  spectrum without a sampled radial mesh

**Force-balance polishing**

- :class:`~vmex.core.polish.PolishConfig` /
  :class:`~vmex.core.polish.PolishResult` /
  :class:`~vmex.core.polish.PolishReport`, certified native force
  balance of axisymmetric fixed-boundary decks (``solve*(..., polish=...)``)

**Optimization**

- ``vmex.optimize``, objectives + least-squares driver (module)
- ``vmex.implicit``, implicit differentiation of the equilibrium (module)
- ``vmex.parallel``, concurrent ensembles of independent solves (module)
- :class:`~vmex.core.problem.VmecProblem` /
  :class:`~vmex.core.problem.FunctionProblem` /
  :class:`~vmex.core.problem.Evaluation`, optimizer-neutral value,
  residual, and derivative callables
- :class:`~vmex.core.monitoring.OptimizationMonitor` /
  :class:`~vmex.core.monitoring.OptimizationRecord`, accepted iterations;
  :class:`~vmex.core.monitoring.EquilibriumReporter`, compact diagnostics

**Post-processing and plotting**

- :func:`~vmex.core.boozer.run_booz_xform`, Boozer transform (booz_xform_jax)
- :func:`~vmex.core.neoclassical.epsilon_effective_3_2_from_state` /
  :func:`~vmex.core.neoclassical.epsilon_effective_3_2_from_wout`, differentiable
  effective-ripple profile ``epsilon_eff**(3/2)`` (Nemov bounce integrals)
- :func:`~vmex.core.fastion.fast_ion_from_wout`, fast-ion ``Gamma_c`` / ``Gamma_alpha``
  from any compatible wout, without a solve
- :func:`~vmex.core.tracing.essos_vmec_field`, hand a solved equilibrium to
  ESSOS as an ``essos.fields.Vmec``;
  :func:`~vmex.core.tracing.essos_tracing_fields` adds the exterior field and
  wall for ``essos.dynamics.Tracing``
- :func:`~vmex.core.tracing.trace_alphas` →
  :class:`~vmex.core.tracing.AlphaTracingResult` /
  :func:`~vmex.core.plotting.plot_tracing`, optional alpha-particle
  tracing in Boozer coordinates (ESSOS; also ``vmex --trace``)
- :func:`~vmex.core.coils.optimize_coils` →
  :class:`~vmex.core.coils.CoilResult` /
  :func:`~vmex.core.plotting.plot_coils`, optional coil optimization for the
  boundary of a wout (ESSOS; also ``vmex --coils``)
- :func:`~vmex.core.plotting.plot_wout` / :func:`~vmex.core.plotting.plot_boozmn`
  / :func:`~vmex.core.plotting.plot_bootstrap_current`
  / :func:`~vmex.core.plotting.plot_optimization_movie`
  / :func:`~vmex.core.plotting.plot_optimization_objects`, wout, boozmn,
  bootstrap, optimization-history, and surfaces-and-coils plots

**External fields**

- :class:`~vmex.core.mgrid.MgridData` / :class:`~vmex.core.mgrid.MgridField`
  / :func:`~vmex.core.mgrid.read_mgrid` / :func:`~vmex.core.mgrid.write_mgrid`
  / :func:`~vmex.core.mgrid.tabulate_cartesian_field`, mgrid or tabulated
  direct field (``MgridField.from_coils`` tabulates an ESSOS coil set)
- :class:`~vmex.core.position_control.PositionControl`, opt-in feedback on a
  vertical field that holds a plasma at a target radius in a free-boundary
  solve (``position_control=`` of the free-boundary solvers)
- :func:`~vmex.core.freeboundary_three_terms.solve_free_boundary_three_terms` /
  :class:`~vmex.core.freeboundary_three_terms.ThreeTermsConfig` /
  :class:`~vmex.core.freeboundary_three_terms.ThreeTermsResult`, free boundary
  minimizing the three plasma-vacuum interface conditions (no edge sheet
  current); also ``three_terms=`` of the free-boundary solvers and the deck's
  ``LTHREE_TERMS``
- :class:`~vmex.core.freeboundary_three_terms_design.ThreeTermsDesign`, an
  objective's value and exact gradient in coil parameters at the three-term
  free boundary, for single-stage coil optimization
- :class:`~vmex.core.extender.MagneticField`, base JAX field with explicit
  and stored-point evaluation;
  :class:`~vmex.core.extender.VmecInteriorField`, field inside the plasma;
  :class:`~vmex.core.extender.VmecExtender`, field outside the plasma surface
- :class:`~vmex.core.virtual_casing.PlasmaVacuumInterface` /
  :class:`~vmex.core.virtual_casing.InterfaceReport` /
  :func:`~vmex.core.virtual_casing.surface_field_data_from_state` /
  :func:`~vmex.core.virtual_casing.surface_field_data_from_high_order` /
  :func:`~vmex.core.virtual_casing.surface_field_data_from_wout`.
  Provides virtual-casing diagnostics on a prescribed plasma-vacuum interface

**Errors, diagnostics, and modules**

- ``vmex.errors``, typed zero-crash exceptions (module); also exported
  directly: :class:`~vmex.core.errors.VmecError`,
  :class:`~vmex.core.errors.VmecInputError`,
  :class:`~vmex.core.errors.VmecJacobianError`,
  :class:`~vmex.core.errors.VmecConvergenceError`,
  :class:`~vmex.core.errors.VmecNumericalError`,
  :class:`~vmex.core.errors.MgridNotFoundError`,
  :class:`~vmex.core.errors.StrongForceCertificationError`
- ``vmex.doctor``, installation diagnostics behind ``vmex --doctor`` (module)
- ``vmex.core``, the solver internals (module)

The ``vmex`` console entry point (``vmec`` is an alias) lives in
:mod:`vmex.core.cli`.
"""

from importlib import import_module as _import_module
from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _package_version
import sys as _sys

from packaging.version import Version as _Version

from ._compat import configure as configure  # public: vmex.configure()
from ._compat import declared as _declared
from ._compat import floors as _floors


def _check_supported_versions() -> None:
    """Fail at import, not deep inside an example, on a core dependency below its pyproject.toml floor."""
    if _sys.version_info < (3, 10):
        raise ImportError(
            f"vmex requires Python >= 3.10 (found {_sys.version.split()[0]}); "
            "install vmex in a Python 3.10+ environment.")
    for name, required in _floors().items():
        try:
            found = _package_version(name)
        except _PackageNotFoundError:
            continue  # the import below reports a missing package itself
        if _Version(found).release < _Version(required).release:
            raise ImportError(
                f"vmex requires {name} >= {required} (found {found}); "
                f'run: pip install -U "{name}>={required}"')


_check_supported_versions()
__version__ = _declared()[0]

# ``import vmex`` changes no ``jax.config`` setting: :func:`configure` applies
# them, explicitly or on first use of ``vmex.core`` / ``vmex.mirror``.

# Lazy public exports: name -> (module, attribute).  ``attribute=None``
# exports the module itself.
_LAZY_ATTRS: dict[str, tuple[str, str | None]] = {
    # input
    "VmecInput": (".core.input", "VmecInput"),
    # solvers
    "solve": (".core.solver", "solve"),
    "solve_multigrid": (".core.multigrid", "solve_multigrid"),
    "solve_free_boundary_multigrid": (
        ".core.multigrid", "solve_free_boundary_multigrid"),
    "relax_free_boundary_constraint": (".core.freeboundary", "relax_free_boundary_constraint"),
    "solve_free_boundary": (".core.freeboundary", "solve_free_boundary"),
    "solve_phiedge": (".core.freeboundary", "solve_phiedge"),
    "phiedge_root": (".core.freeboundary_implicit", "phiedge_root"),
    "solve_free_boundary_newton": (".core.newton", "solve_free_boundary_newton"),
    "NewtonResult": (".core.newton", "NewtonResult"),
    "make_free_boundary_config": (
        ".core.freeboundary_implicit", "make_free_boundary_config"),
    "solve_free_boundary_implicit": (
        ".core.freeboundary_implicit", "solve_free_boundary_implicit"),
    "solve_free_boundary_implicit_status": (
        ".core.freeboundary_implicit", "solve_free_boundary_implicit_status"),
    # wout IO
    "WoutData": (".core.wout", "WoutData"),
    "read_wout": (".core.wout", "read_wout"),
    "write_wout": (".core.wout", "write_wout"),
    "wout_from_state": (".core.wout", "wout_from_state"),
    "wout_from_result": (".core.wout", "wout_from_result"),
    "wout_tables_from_state": (".core.statephysics", "wout_tables_from_state"),
    "gk_fieldline_geometry_from_wout": (
        ".core.turbulence", "gk_fieldline_geometry_from_wout"),
    # hot restart
    "restart_state": (".core.restart", "restart_state"),
    "state_from_wout": (".core.restart", "state_from_wout"),
    # high-order reconstruction and independent strong-force certificate
    "HighOrderEquilibriumState": (
        ".core.strong_force", "HighOrderEquilibriumState"),
    "HighOrderFieldSamples": (".core.strong_force", "HighOrderFieldSamples"),
    "HighOrderSurfaceSamples": (
        ".core.strong_force", "HighOrderSurfaceSamples"),
    "ForceErrorNormalizations": (
        ".core.strong_force", "ForceErrorNormalizations"),
    "StrongForceReport": (".core.strong_force", "StrongForceReport"),
    "StrongForceSamples": (".core.strong_force", "StrongForceSamples"),
    "certify_strong_force": (".core.strong_force", "certify_strong_force"),
    "evaluate_high_order_fields": (
        ".core.strong_force", "evaluate_high_order_fields"),
    "evaluate_high_order_surface": (
        ".core.strong_force", "evaluate_high_order_surface"),
    "boozer_spectrum_high_order": (
        ".core.omnigenity", "boozer_spectrum_high_order"),
    "boozer_spectrum_state": (
        ".core.omnigenity", "boozer_spectrum_state"),
    "evaluate_strong_force": (".core.strong_force", "evaluate_strong_force"),
    "high_order_state_from_wout": (
        ".core.strong_force", "high_order_state_from_wout"),
    "lift_high_order_state": (".core.strong_force", "lift_high_order_state"),
    "plot_strong_force_report": (
        ".core.strong_force", "plot_strong_force_report"),
    # plotting + Boozer
    "plot_wout": (".core.plotting", "plot_wout"),
    "plot_boozmn": (".core.plotting", "plot_boozmn"),
    "plot_bootstrap_current": (".core.plotting", "plot_bootstrap_current"),
    "plot_optimization_movie": (".core.plotting", "plot_optimization_movie"),
    "plot_optimization_objects": (".core.plotting", "plot_optimization_objects"),
    "run_booz_xform": (".core.boozer", "run_booz_xform"),
    "epsilon_effective_3_2_from_state": (
        ".core.neoclassical", "epsilon_effective_3_2_from_state"),
    "epsilon_effective_3_2_from_wout": (
        ".core.neoclassical", "epsilon_effective_3_2_from_wout"),
    "fast_ion_from_wout": (".core.fastion", "fast_ion_from_wout"),
    # alpha-particle tracing (ESSOS)
    "AlphaTracingResult": (".core.tracing", "AlphaTracingResult"),
    "essos_vmec_field": (".core.tracing", "essos_vmec_field"),
    "essos_tracing_fields": (".core.tracing", "essos_tracing_fields"),
    "trace_alphas": (".core.tracing", "trace_alphas"),
    "plot_tracing": (".core.plotting", "plot_tracing"),
    # coil optimization (ESSOS)
    "CoilResult": (".core.coils", "CoilResult"),
    "optimize_coils": (".core.coils", "optimize_coils"),
    "plot_coils": (".core.plotting", "plot_coils"),
    # optimizer-neutral problem callables
    "Evaluation": (".core.problem", "Evaluation"),
    "FunctionProblem": (".core.problem", "FunctionProblem"),
    "VmecProblem": (".core.problem", "VmecProblem"),
    "EquilibriumReporter": (".core.monitoring", "EquilibriumReporter"),
    "OptimizationMonitor": (".core.monitoring", "OptimizationMonitor"),
    "OptimizationRecord": (".core.monitoring", "OptimizationRecord"),
    # high-order strong-force polishing
    "PolishConfig": (".core.polish", "PolishConfig"),
    "PolishReport": (".core.polish", "PolishReport"),
    "PolishResult": (".core.polish", "PolishResult"),
    "InputRequest": (".core.run_options", "InputRequest"),
    "RunOptions": (".core.run_options", "RunOptions"),
    "read_input_request": (".core.run_options", "read_input_request"),
    "solve_file": (".core.multigrid", "solve_file"),
    # external fields
    "MgridData": (".core.mgrid", "MgridData"),
    "MgridField": (".core.mgrid", "MgridField"),
    "PositionControl": (".core.position_control", "PositionControl"),
    "ThreeTermsConfig": (".core.freeboundary_three_terms", "ThreeTermsConfig"),
    "ThreeTermsDesign": (".core.freeboundary_three_terms_design", "ThreeTermsDesign"),
    "ThreeTermsResult": (".core.freeboundary_three_terms", "ThreeTermsResult"),
    "solve_free_boundary_three_terms": (".core.freeboundary_three_terms", "solve_free_boundary_three_terms"),
    "read_mgrid": (".core.mgrid", "read_mgrid"),
    "tabulate_cartesian_field": (".core.mgrid", "tabulate_cartesian_field"),
    "write_mgrid": (".core.mgrid", "write_mgrid"),
    "MagneticField": (".core.extender", "MagneticField"),
    "VmecInteriorField": (".core.extender", "VmecInteriorField"),
    "VmecExtender": (".core.extender", "VmecExtender"),
    "PlasmaVacuumInterface": (
        ".core.virtual_casing", "PlasmaVacuumInterface"),
    "InterfaceReport": (".core.virtual_casing", "InterfaceReport"),
    "surface_field_data_from_state": (
        ".core.virtual_casing", "surface_field_data_from_state"),
    "surface_field_data_from_high_order": (
        ".core.virtual_casing", "surface_field_data_from_high_order"),
    "surface_field_data_from_wout": (
        ".core.virtual_casing", "surface_field_data_from_wout"),
    # dimensional scaling
    "axis_field": (".core.scaling", "axis_field"),
    "match_b0": (".core.scaling", "match_b0"),
    "scale_input": (".core.scaling", "scale_input"),
    "boundary_volume": (".core.setup", "boundary_volume"),
    "scale_mgrid": (".core.scaling", "scale_mgrid"),
    "scale_wout": (".core.scaling", "scale_wout"),
    # errors
    "VmecError": (".core.errors", "VmecError"),
    "VmecInputError": (".core.errors", "VmecInputError"),
    "VmecJacobianError": (".core.errors", "VmecJacobianError"),
    "VmecConvergenceError": (".core.errors", "VmecConvergenceError"),
    "VmecNumericalError": (".core.errors", "VmecNumericalError"),
    "StrongForceCertificationError": (
        ".core.errors", "StrongForceCertificationError"),
    "MgridNotFoundError": (".core.errors", "MgridNotFoundError"),
    # modules
    "core": (".core", None),
    "errors": (".core.errors", None),
    "optimize": (".core.optimize", None),
    "implicit": (".core.implicit", None),
    "parallel": (".core.parallel", None),
    "doctor": (".doctor", None),
}

__all__ = ["__version__", *sorted(_LAZY_ATTRS)]


def _lazy_exports(package: str, table: dict, namespace: dict):
    """PEP 562 ``(__getattr__, __dir__)`` resolving ``table`` on first access.

    ``table`` maps a public name to ``(relative module, attribute)``; an
    attribute of ``None`` exports the module itself.  Resolved values are
    cached in ``namespace`` so later lookups bypass ``__getattr__``.
    """

    def __getattr__(name: str):
        entry = table.get(name)
        if entry is None:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        module = _import_module(entry[0], package)
        namespace[name] = value = module if entry[1] is None else getattr(module, entry[1])
        return value

    def __dir__():
        return sorted(set(namespace) | set(table))

    return __getattr__, __dir__


__getattr__, __dir__ = _lazy_exports(__name__, _LAZY_ATTRS, globals())
