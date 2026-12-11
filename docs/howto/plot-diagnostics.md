# Plot results and use them downstream

`vmex --plot` renders the standard figure set from any `wout_*.nc`,
`boozmn_*.nc`, or mirror `mout_*.nc` file; the same figures are one call
away in Python via {func}`~vmex.core.plotting.plot_wout` /
{func}`~vmex.core.plotting.plot_boozmn`. VMEX wout files follow the VMEC2000
netCDF schema (names, dimensions, dtypes, units), so simsopt, booz_xform and
other tools that read VMEC output can use the same files.

## From the CLI

```console
vmex --plot wout_case.nc               # five wout figures
vmex input.case --plot                 # solve, then plot
vmex --plot boozmn_case.nc             # Boozer contours + spectra
vmex --plot mout_case.nc               # straight-axis mirror figures
vmex --plot wout_case.nc --outdir figs/
```

The wout set always includes `*_surfaces.png` (cross-sections at several
zeta over one field period, axis marked), `*_modB.png` (`|B|` contours at
mid radius and boundary), `*_boundary3d.png` (3-D boundary colored by
`|B|`), `*_stability.png` (Mercier terms and a pressure scan), and
`*_summary.png`. Both symmetric and `lasym` equilibria are supported, the
sine/cosine partner tables are included whenever present. All figures use
the Agg backend at dpi >= 200, so plotting works on headless machines.

## From Python

```python
import vmex as vj

paths = vj.plot_wout("wout_case.nc", outdir="figs")        # dict[str, Path]
paths = vj.plot_wout(wout_data, outdir="figs",
                     which=("summary", "modB"))            # select figures
```

`plot_wout` accepts a path or an in-memory
{class}`~vmex.core.wout.WoutData`, and `which=` selects a subset of
`("summary", "surfaces", "modB", "stability", "3d")`.
Per-figure helpers
({func}`~vmex.core.plotting.plot_summary`,
{func}`~vmex.core.plotting.plot_stability`, ...) return single figures for
embedding in your own scripts; `examples/plot_and_boozer.py` is the worked
version.

## The summary figure

`*_summary.png` holds:

- the rotational transform (full mesh) with the bootstrap current
  $\langle \mathbf{J}\cdot\mathbf{B} \rangle$ on its right axis;
- a confinement panel: pressure on the left axis, and on one dimensionless
  right axis the effective ripple $\epsilon_{\rm eff}^{3/2}$
  ({func}`~vmex.core.neoclassical.epsilon_effective_3_2_from_boozer`) and the
  fast-ion proxy $\Gamma_c$ ({func}`~vmex.core.fastion.fast_ion_from_wout`),
  both from `vmex[neoclassical]`. Both run at a reduced
  summary resolution and show radial trends, not transport numbers; use
  {func}`vmex.core.neoclassical.epsilon_effective_3_2_from_wout` with a larger
  budget for a reportable effective ripple;
- the force error
  $\langle|\mathbf J\times\mathbf B-\nabla p|\rangle_s/\langle|\nabla(B^2/2\mu_0)|\rangle_V$,
  rebuilt from the WOUT tables, with $V: 0.1\le s\le 0.99$ (DESC's
  normalization); the scalar card gives its volume average. It stays defined
  in vacuum. A converged low-resolution deck (for example
  `mpol = ntor = 2`) can still read high: that is spectral truncation, not a
  solver failure. WOUT's `equif`
  ({func}`~vmex.core.postprocess.force_balance`) is not plotted: it is bounded
  by 1 and equals 1 on every surface of a currentless vacuum;
- Mercier `DMerc` and the Glasser resistive-interchange $D_R$, with $V''(s)$
  on a right axis whose zero is aligned ($V''<0$ is a magnetic well). $D_R$
  is reconstructed from the WOUT file for both symmetry classes; if the
  reconstruction does not reproduce the stored `DMerc`, the curve is omitted
  with a note;
- a 3-D LCFS;
- the second adiabatic invariant $J$ in the polar disk $x=s\cos\alpha$,
  $y=s\sin\alpha$ (33 surfaces from the Boozer transform, color limits at the
  2nd and 98th percentiles). Concentric contours mean $J$ does not depend on
  $\alpha$; gray marks surfaces without a trapped well;
- `|B|` in Boozer coordinates at mid radius and on the LCFS, with a field
  line of slope iota.

The Boozer transform runs in-process, so `--plot` needs no `--booz` pass. A
diagnostic that is unavailable (missing optional package, failed evaluation)
is dropped from its panel with the reason recorded, never drawn as zero.

The $J$ panel draws unfilled $J$ contours with a colorbar. Dashed curves are bounce-averaged drift surfaces of the same pitch, launched at several radii and integrated by {func}`~vmex.core.maxj.drift_orbits`: they follow the $J$ contours, so circles mean the particles stay on flux surfaces, and a dashed curve reaching $s=1$ is a lost orbit (Sengupta, Bhattacharjee and Buller, arXiv:2608.20042 (2026), Eq. (4)). `examples/drift_surfaces.py` computes the same orbits from Python with {func}`~vmex.core.maxj.drift_surfaces_from_boozer`.

`*_stability.png` first separates `DMerc` into shear, well, current, and
geodesic terms. Its second panel rescales the WOUT pressure profile and plots
the worst frozen-equilibrium margins, $\min_s D_{Merc}$ and $-\max_s D_R$,
against trial volume-average beta; positive is favorable. A vacuum WOUT has no
pressure shape, so this panel states that it uses $p(s)\propto1-s$. This scan
isolates the explicit pressure-gradient drive at fixed geometry and current;
finite-pressure stability must still be certified by re-solving each point.

## Boozer figures

`vmex --plot boozmn_case.nc` renders `|B|` contours on the transformed
surfaces, the Boozer spectrum, and mode-amplitude profiles
({func}`~vmex.core.plotting.plot_boozmn_modB`,
{func}`~vmex.core.plotting.plot_boozmn_spectrum`,
{func}`~vmex.core.plotting.plot_boozmn_mode_profiles`). Producing the
`boozmn_*.nc` file in the first place is {doc}`/tutorials/first-equilibrium`.

## Mirror figures

`vmex --plot mout_case.nc` renders the open-mirror set: horizontal 3D, coil
curves, cap-to-cap field lines, `|B|`, pressure, cross-sections, and
residual histories ({doc}`/reference/wout-file`).

## Read a wout in Python

```python
import vmex as vj

wout = vj.read_wout("wout_case.nc")
print("aspect ratio:", float(wout.aspect))
print("edge iota:   ", float(wout.iotaf[-1]))
print("beta total:  ", float(wout.betatotal))
```

{class}`~vmex.core.wout.WoutData` exposes every schema variable as an
attribute: scalars (`aspect`, `b0`, `volume_p`, ...), radial profiles
(`iotaf`, `presf`, `jcurv`, `DMerc`, ...), and the Fourier tables (`rmnc`,
`zmns`, `lmns`, `bmnc`, ...), with the wout mesh conventions (`lmns` is
half-mesh, `bsubsmns` full-mesh, `presf` in Pa). Fields on a grid follow from
the tables, for example `|B|` from `bmnc` with phase `xm*theta - xn*zeta`
(`xn` already includes `nfp`). A solve result becomes a wout in one call,
`vj.wout_from_result(inp, result)`. The variable list with mesh and unit notes
is {doc}`/reference/wout-file`.

## Load in simsopt

```python
from simsopt.mhd import Vmec

vmec = Vmec("wout_case.nc")            # wout mode: no Fortran VMEC needed
print(vmec.aspect(), vmec.mean_iota())
```

simsopt's `Vmec` wout-file mode, `SurfaceRZFourier.from_wout`, and its
Boozer and quasisymmetry diagnostics read VMEX files; the per-variable parity
against VMEC2000 output is in {doc}`/explanation/validation`.

## Run the Boozer transform from Python

```python
import vmex as vj

boozmn_path = vj.run_booz_xform("wout_case.nc", mbooz=48, nbooz=48)
vj.plot_boozmn(boozmn_path, outdir=".")
```

The resulting `boozmn_*.nc` is the standard format that the C++
`booz_xform` tooling also reads.

## What downstream readers should know

- **VMEX extension variables.** `vmex_diagnostics_schema = 1` and
  `vmex_trapped_fraction` (the effective trapped-particle fraction on the
  full mesh) are extra names VMEC2000 readers may ignore.
- **Declared but fill-valued variables.** A schema variable may be
  fill-valued where its producer is not implemented; the disclosed cases are
  in {doc}`/reference/wout-file` and
  {doc}`/reference/vmec2000-compatibility`.

## References

- A. H. Boozer, *Phys. Fluids* 24, 1999 (1981): Boozer coordinates, used for the Boozer $|B|$ panel.
- C. Mercier, *Nucl. Fusion Suppl.* 2, 801 (1962), and M. Landreman and R. Jorge, *J. Plasma Phys.* 86, 905860510 (2020): the Mercier criterion $D_{\rm Merc}$ and magnetic well.
- V. V. Nemov, S. V. Kasilov, W. Kernbichler and M. F. Heyn, *Phys. Plasmas* 6, 4622 (1999): effective ripple $\varepsilon_{\rm eff}$.
