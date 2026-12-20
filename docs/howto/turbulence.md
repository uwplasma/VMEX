# Run a gyrokinetic turbulence simulation

`vmex --turbulence` solves an input (or reads a `wout_*.nc`), samples one flux tube and runs
[GKX](https://github.com/uwplasma/GKX), uwplasma's JAX gyrokinetic code, on it. It needs the
`turbulence` extra:

```console
pip install "vmex[turbulence]"        # saturation_t_min needs a GKX newer than 2.9.0
vmex input.my_case --turbulence
vmex wout_my_case.nc --turbulence --outdir turb
```

Three GKX runs follow the equilibrium, each printed with its elapsed time:

1. a linear `k_y` scan: the growth rate `γ(k_y)` and real frequency `ω(k_y)` of the dominant mode;
2. one linear run at the fastest-growing `k_y`, for the eigenfunction `φ(θ)`;
3. a nonlinear simulation. GKX stops it when the heat-flux window statistics converge
   (`run_to = "saturation"`) or at `t_max`, whichever comes first. It sets the cost and prints its progress with
   an estimate of the time left: at the defaults it took about 25 minutes on one A100 GPU (one Landreman-Paul QA
   run), and on 32 CPU cores its first chunk (`t = 15`) took over 6 minutes. `--turbulence-tmax` caps it; below `t = 300`, the earliest start of the saturation window, the mean is
   indicative only.

GKX chooses the solvers. Linear runs integrate in time and fall back to a Krylov eigensolve when the fit
is not a clean growing mode. Nonlinear runs use the adaptive CFL-controlled RK4 step.

## Selecting a surface

`--turbulence-s` and the Python argument `s` select normalized toroidal
flux, using the WOUT flux profile or the same midpoint sum of the live
half-mesh flux derivatives. The Python argument `s_index` selects a
full-mesh row. For example, with `APHI = 0.5, 0.5` and 41 grid points,
row 20 has mesh coordinate 0.5 and normalized flux 0.375. Use
`--turbulence-s 0.375` to sample it. The adapter converts radial derivatives
to flux coordinates before interpolating, including the curvature of
the flux map in second derivatives. Use a strictly increasing normalized
flux map with nonzero slope at the sampled rows. With neither argument,
the default selects the row nearest 60% of the mesh interval. For a fixed
physical surface across meshes, specify `s`. At a knot, differentiation
with respect to `s` uses the interval to the right, except at the last
interior row where it uses the interval to the left.

When comparing diagnostics on a nonuniform flux grid, match the physical
surface before comparing values. For example, the state residuals of
`QuasisymmetryRatioResidual` interpolate on the radial mesh. In the example
above, use mesh coordinate 0.5 for those residuals and flux 0.375 for the
tube. Matching the surface alone does not convert radial derivatives
between coordinates.

## Flags and defaults

| Flag | Default | Meaning |
|---|---|---|
| `--turbulence-s S` | 0.5 | normalized toroidal flux of the flux tube |
| `--turbulence-alpha A` | 0 | field-line label (`α = θ* − ι ζ`) |
| `--turbulence-gradients TPRIM FPRIM` | 3 1 | `a/L_T` and `a/L_n` of every species (an ITG drive) |
| `--turbulence-kinetic-electrons` | off | kinetic electrons (`m_e/m_i = 1/3670`) on a 16 x 16 grid instead of adiabatic ones |
| `--turbulence-tmax T` | 800 | cap of the nonlinear run in `a/v_ti`; the run normally stops earlier on saturation |

Everything else is fixed to the values the GPU study below supports and lives in
`vmex.core.gk_run.TurbulenceSettings` (Python API): the `k_y` scan (`0.1` to `1`, 8 points), `96 x 96` points in
`(x, y)`, three poloidal turns of `min(80, max(48, 8 ceil(2 nfp / |ι|)))` points each (16 per field period up to 80; for a tokamak `8 ceil(4 |ŝ|)` from the magnetic shear, since without ripple the need follows the shear and not `q`; the run says when the cap binds; `nz` in `TurbulenceSettings` sets the points per turn directly), `(N_l, N_m) = (4, 8)` for the ions, `float32`, ion
collisionality `ν = 0.01`, hypercollisions, the `k_⊥` hyperdiffusion `D_hyper = 0.05` and the earliest start of
the saturation window, `t = 300`. Pass a modified `TurbulenceSettings` to `run_turbulence`, or edit the
`<case>_gkx_linear.toml` and `<case>_gkx_nonlinear.toml` decks the run writes and rerun them with `gkx run`.
`D_hyper` has no flag on purpose: it is a fixed default, changed through the API or the deck.

The run opens with everything that determines the answer: `s` and `ρ`, `α`, `q`, `ŝ`, the gradients, the
electron model, the box (`L_x`, `L_y`, `k_y,min`, `jtwist`), the grid and moments, the stepper, the stop rule and
its cap, collisions and hyperdiffusion, precision, the output path and the expected uncertainty. It ends with the
saturated `Q`, its standard error and whether it saturated.

Quantities are in GKX's gyro-Bohm units: `k_y ρ_i`, `γ a/v_ti` and `Q/Q_gB`. With adiabatic electrons the ion
particle flux is zero by construction. Every species has `n = T = 1`. The nonlinear run seeds every `(k_x, k_y)`
mode at amplitude `10⁻³`.

### What the defaults rest on

A GPU study (RTX A4000, `float32`, Cyclone-like drive `a/L_T = 3`, `a/L_n = 1`, `s = 0.5`) compared the
shaped tokamak, the circular tokamak and the Landreman-Paul QA stellarator:

| Choice | Result |
|---|---|
| `(N_x, N_y)` | stellarator QA: 64 x 64 reads 44% above 128 x 128, 96 x 96 within 7%. Tokamaks: 64, 96 and 128 agree within the seed spread. 96 x 96 is the single default. |
| `(N_l, N_m)` | `(4, 8)` is adequate; `(6, 12)` lowers `Q` by a further 8 to 14%. |
| `N_z` per turn | 48 at least; stellarators 16 per field period (`nfp > 1`), tokamaks `8 ceil(4 abs(ŝ))`. Stellarators (two tokamaks and three stellarators, nfp 2 to 6): the linear growth rate moves by 1% or less from 48 to 96 points per turn, by 1 to 5% at 24, and the nfp 3 and 6 cases leave the physical branch below 16 to 32. Tokamaks (γ(k_y) at k_y = 0.1 to 1 within 2% of 96): at `q` 1.4 to 5 and `ŝ` ≤ 1.1, 24 to 32 points whatever `q`; `ŝ` = 1.8, 32; `ŝ` = 2.7, about 80 (48 is 6% off). |
| `D_hyper`, precision | 0.05 and `float32` were adequate. |
| Saturation window | starting no earlier than `t = 300` instead of 800 shortens the run with the same mean. |
| Random seed | about 10% spread of `Q` on tokamaks, the largest single error. |

The printed `±` is the statistical error of one run and does not include the seed spread or the moment
truncation. A transport number for a paper needs several seeds, resolution and box-size convergence, several field
lines or a full-surface model, and a longer averaging window; GKX's documentation describes the audits.

## Output

All files go next to the input or into `--outdir`:

- `<case>_turbulence.png`: the summary figure (below). It shows the heat-flux trace with its saturated
  mean ± standard error (the error is a batch-means estimate over GKX's saturation window, or over the
  last half of the run when GKX found none), `γ(k_y)` and `ω(k_y)`, the time-averaged nonlinear `Q(k_y)`
  and `|φ|²(k_y)` spectra, a snapshot of `φ(x, y)` at the outboard midplane, the linear eigenfunction
  over `|B|`, and the zonal and non-zonal `|φ|²`.
- `<case>_turbulence_geometry.png`: `|B|`, the grad-B and curvature drifts (`gbdrift`, `cvdrift`;
  negative is bad curvature), and the metric elements `gds2`, `gds21` and `gds22` along the field
  line, in the GS2/GX normalization of `vmex.core.turbulence.gk_fieldline_geometry_from_wout`.
- `<case>_turbulence_fluxes.png`: heat and particle flux on linear and logarithmic axes (the log
  axis shows the linear phase), and the free energies `W_g` and `W_φ`.
- `<case>_turbulence.json`: settings, `q`, `ŝ`, the scan, the fluxes, GKX's saturation decision and
  the wall time.

![vmex --turbulence summary for the Landreman-Paul QA equilibrium](../_static/figures/readme_turbulence.webp)

The panels follow the figures in the stellarator gyrokinetic literature. Flux traces with a
saturated mean, `γ(k_y)` and `Q(k_y)` spectra appear in the GX papers (Mandell et al. 2024, *J. Plasma
Phys.*; Kim et al. 2024, *J. Plasma Phys.*) and in the turbulence-optimization studies built on them
(Landreman et al. 2025, *J. Plasma Phys.*). The geometry panels follow Roberg-Clark et al. (2023) and
the stella W7-X study of González-Jerez et al. (2022, *J. Plasma Phys.*).

## Cost

The default run is a GPU job: on an RTX A4000 in `float32` it saturated after `t ≈ 540` to `620` in the study,
and on a CPU it takes many hours. Kinetic electrons add 48 Hermite moments for the electrons, so they run on
GKX's 16 x 16 example grid: a 32 x 32 grid exhausted host memory while compiling the IMEX stepper. The result
is a coarse survey, not a converged flux.
