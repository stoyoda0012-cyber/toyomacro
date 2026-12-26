# Core API reference

The entry points a researcher needs, with array shapes, units, and
backend behavior stated explicitly. Everything below is importable
from a plain install from a clone (`pip install -e .`, NumPy backend;
the package is not on PyPI — see the README) — the MLX GPU
path activates automatically on Apple Silicon when usable.

**Conventions.** Energy in eV; `sigma` is the Gaussian standard
deviation (eV); `gamma` the Lorentzian half-width (eV);
FWHM ≈ 0.5346·(2γ) + √(0.2166·(2γ)² + (2.355σ)²). A "spectrum" is a
1-D intensity array of `n_energy` channels. **Batch APIs are
row-major**: `Y` has shape `(n_spectra, n_energy)` unless a method
name or docstring says otherwise (the lower-level
`HybridPipeline.stage1_screening` is column-major,
`(n_energy, n_spectra)` — its docstring states this).

**"Stage 2" vs "two-phase".** Two unrelated things here have two
phases. **Stage 2** always means one thing: the legacy compatibility
fallback — a Gauss-Newton refinement that `HybridPipeline` runs on the
spectra Stage 1 flags as anomalous. The 4-step and adaptive dictionary
solvers are the recommended route for new code: every benchmark in this
repository sets `enable_stage2=False`, and `FastVoigtFitter` disables
it. The constructor default remains `True` so existing callers keep
their behaviour, so a bare `HybridPipeline(cache)` still routes
anomalies through it. Being a compatibility path, it **may change in a
future release**. The
**γ-calibrated two-phase solver** (Dict3D fixes a global γ, then
Dict2D fits precisely) is a separate construction and contains no
Stage 2.

## API stability

The package is larger than its supported surface. Three tiers, and the
rule that separates them:

**Supported.** Every name in the `__all__` list of `toyomacro`,
`toyomacro.core`, `toyomacro.lineshape`, `toyomacro.background`,
`toyomacro.io`, `toyomacro.data`, `toyomacro.fitting`,
`toyomacro.guides` and `toyomacro.voigtfit`, plus the submodule entry points given with a
call signature in the sections below (`dictionary_solver`,
`multipeak_solver`, `gvrt_service`, `spectra_generator`). These are
covered by the test suite, exercised by `examples/` where one applies
(§9 notes the exception), and will not
change signature or semantics without a minor-version bump and a
changelog entry. A supported class's public methods (no leading
underscore) are supported with it, whether or not this page names
them.

Two mechanical checks: `python -c "import toyomacro.voigtfit as v;
print(v.__all__)"` enumerates the exported surface, and a submodule that
you had to name explicitly (`from toyomacro.voigtfit.rank_diagnostics
import …`) is not exported — see the next tier before depending on it.

**Experimental.** Research modules that are deliberately *not*
re-exported from any `__init__`, reachable only by explicit submodule
import. They are tested, but their API may change or disappear in any
release. Examples may use them (examples/06, 07, 09, 10 and 11 do); an example is a
demonstration, not a promise that the API it uses is stable, and no CLI
depends on them:

| Module | What it is |
|---|---|
| `voigtfit.rank_diagnostics` | numerical rank / conditioning of structured Voigt designs |
| `voigtfit.model_selection` | AIC / AICc / BIC scoring of already-fitted candidates |
| `voigtfit.exact_k` | component-count (model order) selection |
| `voigtfit.auto_grouping` | Fisher-justified component grouping for hierarchical fits |
| `voigtfit.fisher_*`, `voigtfit.crlb` | Fisher information, coordinate transforms, CRLB bounds (referenced in §4 as a diagnostic, not a stable entry point) |
| `voigtfit.identifiability` | how much a counting spectrum says about the Gaussian and Lorentzian widths: Poisson Fisher matrix *with* a background (absent / known / estimated), effective versus conditional information, width coordinates regular at σ = 0, labels `rank_deficient` / `weakly_identified` / `identified` plus `near_boundary` and `near_boundary_gamma`, the least determined directions of the peak parameters (`identifiability_modes`, a diagnostic, not weights for a downstream fit), the same at a fitted estimate (`identifiability_at_estimate`, and `identifiability_from_exact_k` for an `exact_k` candidate's own model), the deviance profile along a mode against the Fisher prediction (`mode_profile`), and a scan over window, intensity, shape and background. NumPy float64 only. Model bounds, not confidence intervals — design record in [`docs/design/voigt-width-identifiability.md`](design/voigt-width-identifiability.md) |
| `voigtfit.gp_compact`, `voigtfit.gp_reference` | Golub-Pereyra / LM reference layer behind `newton_jacobian_mode` |
| `voigtfit.dictionary_solver_3d` | δE × δσ × δγ dictionary (2-D version is the supported path) |
| `voigtfit.matlab_bridge`, `voigtfit.prefetch_pipeline`, `voigtfit.simulation` | workflow adapters and validation harnesses |
| `data.transmission` | Scienta analyzer transmission adapter (§5); reads user-supplied vendor data, no data bundled |
| `data.elastic_scattering` | overlayer-thickness effective attenuation length, mean escape depth and information depth from the single-scattering albedo; requires caller-supplied IMFP *and* TRMFP, no TRMFP or albedo data bundled |
| `fitting.fermi_edge` | Fermi-edge fit (Fermi-Dirac × low-order DOS ⊗ Gaussian + background): E_F and instrumental resolution with 1σ errors, energy-axis calibration to E_F = 0. The `*_err` fields are statistical and do not cover the DOS-model choice; `poisson_err` gives the same estimator's sandwich 1σ when the intensities are raw counts, and `compare_dos_forms` refits with each DOS form and returns the spread as a guide to the systematic that choice carries — read it beside the statistical error, never combined with it (see the module docstring and `examples/06`) |
| `fitting.fermi_edge_identifiability` | how much a counting Fermi edge says about the instrumental variance `v` and the thermal scale `tau = (kT)^2`, which are weighed together as `kappa_2 = v + (pi^2/3) tau` and separated only by the fourth cumulant: Poisson Fisher matrix with the temperature free, fixed or given a normal prior, effective versus conditional information, labels `separable` / `not_separable` / `assumed` / `undersampled`, the Cramér–Rao bound *and* the sandwich covariance of the least-squares estimator `fitting.fermi_edge` actually is, d(sigma)/dT for a temperature that is assumed, and a scan over seven measurement conditions. NumPy/SciPy float64 only. Model bounds, not confidence intervals — design record in [`docs/design/fermi-edge-identifiability.md`](design/fermi-edge-identifiability.md), worked through in `examples/09` |
| `composition` | homogeneous-equivalent composition from peak areas: `composition(lines, conditions)` returns the estimate, the assumptions it rests on and what was not evaluated, kept apart — never one combined "±". Status `inputs_stated` / `conditional` / `refused`: the declared elements, the exposure with its basis (for integrated counts), the transmission state, the intensity meaning and the IMFP matrix with its source are required; a missing one refuses unless an assumption is named, and an element is never dropped from the denominator. `inputs_stated` means no assumption, subset or extrapolated input — not "validated": the number still rests on the homogeneous σ × λ model and on the chosen matrix, table, background and window. `condition_dependence` recomputes it over a table × background grid and reports differences, not an uncertainty. The statistical uncertainty is computed by `composition_uncertainty(lines, conditions, declared=DeclaredSpectrum(...))` (one `DeclaredLine` per observed line), never by `composition()` itself: the declaration (expected counts and the analysis conditions, fixed before the data set was looked at, with its provenance and the named assumptions `channel_independence`, `no_prior_correction`, `transfer`) decides whether the count-level bootstrap's standard uncertainty is returned, through the declaration's predicted relative area noise against the validated threshold (0.02 linear, 0.01 Shirley); nothing computed from the observed data enters that admission. `status` is `evaluated` / `withheld` / `not_evaluated`; `applicability` is always `assumed` (the registered calibration transfers under the named assumptions), and the result records what differs from the registered conditions. B = 1,000 with fixed keys, no `n_boot`, no seed. Design record, three validations and the publication design in [`docs/design/composition-uncertainty.md`](design/composition-uncertainty.md) (§8–10). σ × λ is an intrinsic sensitivity, not a complete AMRSF |
| `data.sessa` | reads an IMFP/TRMFP pair out of a `sam_par.txt` the user generated with their own SESSA licence; no SESSA dependency, no SESSA data bundled |

Likewise `multipeak_solver`'s `newton_jacobian_mode` is experimental for
any value other than the default `"raw"`.

**Internal.** Underscore-prefixed names, `voigtfit.benchmarks.*`, and
anything not listed above. Benchmarks are runnable and their record
format is stable enough to compare across hosts, but they are tools,
not a library API.

**Not in this repository.** The desktop GUI (PySide6), the FastAPI/React
web front end, and the ARXPS depth-profile solver are developed
separately and are not part of the published package — `toyomacro.gui`,
`toyomacro.api`, and `toyomacro.depth` do not exist in an installed
copy. Nothing in the supported surface imports them, so the boundary
above does not move if they are released later.

## Backend selection

```python
from toyomacro.voigtfit import mlx_installed, mlx_usable, require_mlx
```

- `mlx_usable()` — True only if a probe kernel actually executed. The
  probe runs on **MLX's default device, whatever that is**; it answers
  "can MLX execute work here", not "is this a Metal device". Installed
  MLX that cannot execute (headless or virtualized host, broken
  driver/toolchain) returns False and every solver silently uses the
  NumPy backend (numerically identical to ~1e-3 relative in float32).
- `require_mlx()` — raises an actionable `RuntimeError` when the GPU
  path is unavailable; call it first if your workload depends on GPU
  throughput.
- `TOYOMACRO_DISABLE_MLX=1` — environment variable forcing the NumPy
  backend (useful for A/B validation).

### Threads

With the MLX backend, make every call from one thread for the life of
the process: the main thread, or a single worker thread reused for every
job. Do not start a new thread per fit — for example, a GUI that spawns
a worker for each click.

The failure behind this rule, as measured with MLX 0.31.2 and Python
3.12 on Apple Silicon: an `mx.compile`d kernel of this package, called
from successive short-lived threads, crashed the process with a
segmentation fault before the third thread returned, in each of three
runs. The same function without `mx.compile` did not crash. It is MLX
behaviour that this package cannot guard against from the outside, and
other MLX versions have not been checked.

The default fit reaches such a kernel. `FastVoigtFitter` in its default
`"fast"` mode with a single component, run once on each of ten
successive threads, crashed in each of three runs; the same fit ran 50
times without error on the main thread and on one reused worker thread.
In that test the other four modes, and all five with two components,
made no compiled-kernel call and did not crash — but which paths compile
a kernel is a property of the current code and can change, so the rule
applies to every MLX-backed call. `use_mlx=False` or
`TOYOMACRO_DISABLE_MLX=1` keeps MLX out altogether; with
`use_mlx=False`, the single-component `"fast"` fit ran on ten
successive threads without a crash.

### What is distributed, and what merely runs

The device-agnostic probe and the distribution boundary are separate
questions, and the answer differs:

| Backend | Status | Installation |
|---|---|---|
| NumPy / CPU | Supported | base install; runs anywhere CPython runs |
| MLX / Apple Metal | Supported accelerator | `pip install -e ".[mlx]"` from a clone |
| MLX / CUDA | Experimentally validated, **not a supported install target** | manual; no extra ships for it |

Apple Metal is the accelerator this project distributes and quotes
numbers for. The `[mlx]` extra pins `mlx-metal` and is Apple-only.

**What CI actually covers.** The hosted runners are headless, so no CI
job exercises an accelerator. The Ubuntu/macOS × 3.11/3.12 matrix
installs without the `[mlx]` extra and tests the NumPy path; one macOS
job installs MLX and runs the whole suite with `TOYOMACRO_DISABLE_MLX=1`,
which certifies the *fallback*, not the GPU. The accelerated Metal path
is covered by the MLX↔NumPy parity tests, which run only on a machine
where `mlx_usable()` is True — the maintainer's, and (once)
the CUDA box.

MLX's own CUDA backend also satisfies `mlx_usable()`, and the MLX↔NumPy
parity suite has been run end to end against it once — on an RTX 5070
Laptop under WSL2, where the `requires_mlx` blocks genuinely executed
(81 skips collapsed to 1) and passed within existing tolerances. That is
a validation result, not a support claim. Before relying on it, read
[`CUDA_BACKEND_POC.md`](CUDA_BACKEND_POC.md); the load-bearing caveats:

- **No `[cuda]` extra.** Setup is manual, and `mlx[cuda13]` does not
  pull the CUDA headers it needs to JIT — see the recipe in that
  document.
- **TF32 must be disabled.** MLX's CUDA backend runs float32 matmul in
  TF32 by default, silently: ~1000× the matmul error of true fp32,
  costing ~9.4 dB PSNR and 3× the δσ RMSE end to end, and flipping
  near-tie dictionary argmax indices. Set `MLX_ENABLE_TF32=0`, or the
  driver-level `NVIDIA_TF32_OVERRIDE=0` that the PoC's recipes use —
  the two are measured equivalent, and that document's §"Where
  `MLX_ENABLE_TF32` lives" says which to reach for when.
- **Batches above 65,535 used to crash the multipeak
  alternating-projection solver** (upstream MLX batched-GEMV
  grid-dimension limit,
  [mlx#3858](https://github.com/ml-explore/mlx/issues/3858)). Fixed
  upstream in mlx#3929, first released in MLX 0.32.1, and verified on
  this project's one CUDA host: on a dev build, with the AP solver
  running 200k spectra unchunked (written up in
  `docs/upstream-issues/mlx-issue-1-batched-gemv-65536.md`), and on 0.32.2,
  where a single chunk of 65,537 matched a split one bit for bit
  (output in `docs/upstream-issues/pcie-link-probe-2026-09-22.md`). On an
  older MLX, chunk to
  ≤ 65,535. Metal never had the limit.
- **No CUDA CI.** Performance records for this configuration are
  committed under `benchmarks/records/` — measurements of MLX's CUDA
  backend on one laptop GPU, not a supported performance claim. On that
  host plain NumPy beats CUDA on three of five solvers, including both
  streaming paths; CUDA wins the two compute-dense ones. The two
  streaming losses are not the card: under WSL2 MLX allocates host-built
  arrays in pinned host memory (upstream `mlx#3861`), so those kernels
  stream their operand across PCIe. The projection kernel reports
  2.8–5.8 GB/s there against 300 GB/s on Metal; the amplitude-only
  projection, 5.6–11.3 GB/s. The third loss, the 2-component multipeak
  solver, is MLX's buffer cache: with it disabled
  (`mx.set_cache_limit(0)`) that solver runs about twice as fast as
  NumPy, while `dict2d_parabola` falls below NumPy, and no fitted value
  changes (`docs/upstream-issues/mlx-buffer-cache-ab-2026-09-23.md`).
  The margin and even the direction depend on the workload and on that
  setting: an earlier measurement at
  `n_comp=4, 65k` put dictionary AP 4–6× ahead on the GPU, where the
  committed records at `n_batch=200,000` put the 2-component multipeak
  solver about 3× ahead on the CPU.
  [`docs/CUDA_BACKEND_POC.md`](CUDA_BACKEND_POC.md) has both. Do not
  generalize any of it.
- **MLX's `sm_120` GEMM measured ~36× below what cuBLAS delivers on the
  same GPU** — MLX 0.32.0, 2026-07, not re-measured since. This one is
  a property of a third-party version rather than of this package, so
  it can be invalidated from outside: check
  [mlx#3861](https://github.com/ml-explore/mlx/issues/3861) before
  relying on it. The cause is the allocator: on hosts reporting
  `concurrentManagedAccess == 0` — Windows and WSL2 — host-imported
  arrays stay in pinned host memory and every kernel reads its operands
  across PCIe. The diagnosis was made here
  (`docs/upstream-issues/mlx-3861-gemm-sweep.md` reproduces it against
  cuBLASLt with only the allocator changed), and the maintainer agreed
  on 2026-08-11 that it is the root cause. The fix is pending upstream.

## 1. Lineshape

```python
from toyomacro.voigtfit import voigt_profile
y = voigt_profile(energy, center, sigma, gamma)   # (n_energy,)
```

Exact Voigt via the Faddeeva function (scipy.wofz). Unit peak-area
normalization: multiply by an amplitude to scale.

## 2. Batch fitting, high level

```python
from toyomacro.fitting import FastVoigtFitter, FastFitConfig
fitter = FastVoigtFitter(FastFitConfig(mode="balanced"))
result = fitter.fit_batch_rowmajor(
    spectra,          # (n_spectra, n_energy) float32
    energy,           # (n_energy,) eV
    centers, sigmas,  # (n_comp,) nominal configuration
    gamma,            # scalar
)
```

| mode | solver | recovers | typical rate* |
|---|---|---|---|
| `preview` | amplitude-only projection | amplitude | ~10⁸ spec/s |
| `fast` | 4-step Taylor projection | + δE, δσ (small shifts) | ~10⁶ spec/s |
| `balanced` | dictionary + parabola | + δE, δσ (wide range) | ~5×10⁶ spec/s |
| `precise` | adaptive | best quality | ~4×10⁵ spec/s |

*Recorded on Apple M3 Max (MLX); see committed records under
`paper/figures/results/` and regenerate with the benchmarks below.
Without a GPU the same code runs on NumPy at roughly a quarter of these
rates — on the identical seeded problem, `balanced` measures 6.6 M
spec/s with MLX and 1.6 M spec/s with `TOYOMACRO_DISABLE_MLX=1`, at
indistinguishable accuracy (paired records:
`solver_comparison.json` / `solver_comparison_numpy.json`).

**Solver selection.** Start with `balanced`. Use `preview` when
centers/widths are known and only amplitudes are needed (composition
maps). Use `fast` when shifts are guaranteed small (|δE| ≲ 0.3σ —
Taylor validity). Escalate to `precise` for publication-grade
parameter maps or difficult overlaps.

## 3. Batch fitting, low level

```python
from toyomacro.voigtfit.dictionary_solver import (
    build_dictionary_2d, solve_dict2d_parabola)

cache = build_dictionary_2d(energy, centers, sigmas, gamma,
                            dE_range=(-0.15, 0.15),
                            dsigma_range=(-0.05, 0.05),
                            N_dE=13, N_ds=7)          # setup cost, once
amp, chi2, dE, dsigma, idx = solve_dict2d_parabola(Y, cache)
```

- Setup vs. steady state: dictionary construction is a one-time cost
  (seconds) amortized over the batch; benchmark records report it
  separately (`setup_s`).
- **Batch size matters, and the two backends want opposite things.**
  On one M3 Max measurement of `solve_dict2d_parabola` (151 channels,
  13×7 dictionary), MLX climbs with batch size — 0.8 M spec/s at 2 K,
  6.1 M at 200 K, 7.3 M at 1 M and still rising, since small batches
  are dominated by dispatch overhead. NumPy runs the opposite way: it
  peaks near **50 K spectra** (1.9 M spec/s) and then *degrades* as the
  working set outgrows cache (1.4 M at 1 M). Feed the GPU path the
  largest batch that fits; chunk the NumPy path into tens of thousands
  of spectra. Both are the same algorithm, so the ~4× backend gap holds
  at either side's best size.
- Returns per-spectrum arrays `(n_spectra,)`; `dE`/`dsigma` are
  offsets from the nominal configuration, in eV.

Multipeak clusters (overlapping components fitted jointly):

```python
from toyomacro.voigtfit.multipeak_solver import process_multipeak
```

runs alternating projection with joint block deflation; a pure-NumPy
implementation is used automatically when MLX is not usable.

### Per-spectrum reference fitter

```python
from toyomacro.voigtfit import VarProFitter
```

Classical variable projection [Golub & Pereyra 1973] on SciPy's
optimizer: centers and widths are optimized numerically while
amplitudes are eliminated analytically. It fits **one spectrum at a
time** and is not part of the high-throughput path — nothing in
`HybridPipeline`, the dictionary solvers, or `FastVoigtFitter` calls
it. Use it as an independent oracle when you want a conventional
optimizer's answer for a handful of spectra, and as the estimator whose
misspecification bias is characterized in
`examples/04_projection_law_validation.py` (its effectively
unregularized inner solve is what makes it match the projection law's
assumptions; solvers with other regularizers are only directionally
described — see `docs/projection_law_validation.md`).

Three opt-in arguments extend it without changing its default results:
`background_design` (caller-built `(n_energy, n_background)` columns
solved jointly with the amplitudes, coefficients returned as
`background`), `fixed_shape` (hold the widths at `initial_sigmas`,
optimize the centers only), and `fit_batch(..., energy_axis=-1)` for
stacks whose leading axes are batch axes. `fit_batch` remains a loop
over `fit_single`: each spectrum is fitted on its own, so nothing (not
even the centers) is shared across the batch. `reg_lambda` is an
absolute Tikhonov term over every column of `[Φ | B]`, so background
columns should be scaled to a norm comparable to the Voigt columns;
a small-norm column is shrunk and the bias moves into the amplitudes
without the fit reporting failure. Linearly dependent background
columns raise `ValueError`; collinearity of a background column with
a Voigt column is not diagnosed.

## 4. Quality flags and failure modes

- Every solver returns per-spectrum `chi2`; anomalously high values
  flag pixels that need escalation to a slower solver stage or manual
  inspection.
- Shift estimates at the edge of the dictionary range indicate the
  search window was too narrow — rebuild with a wider `dE_range`.
- Taylor solvers (`fast`) degrade smoothly but systematically beyond
  |δE| ≈ σ: two-lobed residuals and underestimated widths are the
  signature. Prefer `balanced` when in doubt.
- At peak-count SNR ≲ 1 (peak signal equals shot noise), parameter
  recovery collapses regardless of solver — the CRLB utilities
  (`toyomacro.voigtfit.crlb`) quantify this limit for your
  configuration, and Figure 2 of the paper shows the collapse
  ordering (width → amplitude → position).

## 5. Quantification inputs

```python
from toyomacro.data import CrossSection, IMFP, BindingEnergy
```

Photoionization cross-sections (Scofield, Yeh–Lindau, Trzhaskovskaya)
ship as tables; TPP-2M inelastic mean free paths are computed from the
published formula. Provenance and licensing for each is stated in
[`DATA_SOURCES.md`](DATA_SOURCES.md). `CrossSection.lookup()` uses the
process default table — Yeh–Lindau unless `set_default_table()` changed
it — so pass `table=` explicitly whenever the choice matters, and read
`unit_info()` before comparing anything across tables.

**What `lookup()` returns, and what it does not.** Inside a line's
tabulated range it interpolates with a monotone piecewise cubic (PCHIP)
in log–log space, so a tabulated energy returns the tabulated value;
above the range it uses a power law through the last cells, unless a
withheld cell lies above (see *A printed cell can be withheld* below). **Below a
line's first valid cell it returns `None`** (since v0.5.0): that is the
threshold region, where shape resonances and Cooper minima move the
cross-section by orders of magnitude and a power law has no support
(Tl 5d at He I came out at 796 Mb on Yeh–Lindau, whose Table I prints it
from 40.8 eV at 53 Mb). `extrapolate_below=True` restores the earlier
value for that call only. A line with a single valid cell (only
Yeh–Lindau Lr 4p) answers at that cell's energy, and below it only with
`extrapolate_below=True`; above it never. "Range" means the line's own
valid cells, not the table's energy grid, in photon energy.
Trzhaskovskaya is tabulated at photoelectron energies E = 100 eV–10 keV,
so each of its lines has its own photon-energy cells, E + Eb with the Eb
the table prints for that subshell: Au 4f7/2 starts at 187 eV, and at
150 eV it is `outside_range_below`. Up to v0.6.0 that grid was read as
photon energy. A subshell
the table does not carry for that element returns `None` — it is not
estimated from other elements. Yeh–Lindau lists no level bound by more
than about 1.5 keV (no 1s above Mg, no 2p above Se, no 3d above Er), so
for deep levels at HAXPES energies use `table="scofield"`, whose bundled
copy covers 1–30 keV and Z = 1–100. A few occupied valence lines are not
printed in Yeh–Lindau's Table I either (K 4s, Ga 4p, Rb 5s, In 5p, Cs 6s,
Ce 5d, Fr 7s), and no bundled table covers them at UPS energies. Up to v0.3.1 `lookup()` fitted one
polynomial through all the cells of a line and estimated absent
subshells across Z; `set_interpolation("polyfit")` restores the first
for reproducing earlier numbers, and the second is gone.

**Where a value came from.** `CrossSection.lookup_with_status()` takes
the same arguments and returns a `CrossSectionLookup`: the value, a
summary `status`, and one `ComponentLookup` per j component with its
`status`, the `method` that produced it (`pchip`, `polyfit`,
`single_cell`, `power_law_above`, `power_law_below`), whether the energy
is one of its cells, its valid range and the threshold applied.

| status | meaning | value |
|---|---|---|
| `tabulated` | a valid cell, or between valid cells | yes |
| `extrapolated_above` | above the line's last valid cell | yes, power law |
| `outside_range_above` | above a line's *only* valid cell, or above its last valid cell when a withheld cell lies above | no |
| `outside_range_below` | below the line's first valid cell | no, unless `extrapolate_below=True` |
| `below_threshold` | photon energy below the `BindingEnergy` value | known zero |
| `unoccupied` | absent component the table's rule says is empty (no bundled table has such a rule confirmed yet) | known zero |
| `not_in_table` | no value, not established to be empty | no |

A bare doublet is summed only when every component has a value or is a
known zero; one component out of range or missing makes the sum `None`
rather than a silent under-count (Zn 2p at 1048 eV on Scofield: 2p3/2 is
tabulated, 2p1/2 is above its threshold but below its first cell). When
every component is a known zero the status value is `0.0`, while
`lookup()` keeps returning `None`. The threshold is the `BindingEnergy`
value of each component, not a table's own binding energy; where
`BindingEnergy` has no value — 147 of 754 Yeh–Lindau lines, 286 of 1,562
Scofield and 190 of 1,244 Trzhaskovskaya lines, mostly valence levels
plus Scofield's deep levels of Np–Fm — `threshold_eV` is `None`, no
threshold was applied, and `outside_range_below` does not mean the
energy is above threshold. Each component also carries
`printed_binding_energy_eV`, the energy the table itself prints for that
line: every Yeh–Lindau and Trzhaskovskaya line, and for Scofield the 71
lines `BindingEnergy` lacks among Np–Fm and Pm, read from UCRL-51326. It
shows where the table places the onset and is never used as a threshold.
These are calculated energies (Scofield; Yeh–Lindau's Hartree–Fock–Slater
column) or experimental free-atom ones (Trzhaskovskaya), and they can lie
above a solid's edge. For Th, Pa and U, where `BindingEnergy` has values,
Scofield's 2p1/2 edge sits 89–99 eV above them, and its Np 2p1/2 is
printed at 21,704.9 eV. Yeh–Lindau prints Cu 4s at 6.9 eV, while
metallic Cu emits from the Fermi level at photon energies above its work
function, about 4.7 eV. Treating "below it" as a known zero would drop a
component that is open. Where the table's cells and `BindingEnergy`
disagree the threshold wins, as
in v0.4.0: `below_threshold` withholds cells the table prints below the
`BindingEnergy` value (47 on Yeh–Lindau, e.g. As 2s at Al Kα; 73 on
Scofield, e.g. Ar 1s1/2 at 3199.8 eV; none on Trzhaskovskaya, whose
cells start 100 eV above its own binding energies), and the known limits of that source apply: unresolved
spin-orbit pairs are stored with one value for both members (Co 3p at
59 eV, as Fuggle & Mårtensson 1980 print it; the X-ray Data Booklet's
3p3/2 = 59.9, in none of its cited sources, is evidently a misprint of
58.9).
`CrossSectionLookup` and `ComponentLookup` are exported from
`toyomacro.data` and are Supported, so the status and method vocabularies
above change only with a minor version. `get_rsf()` does not carry the state; call
`lookup_with_status()` on each line.

`CrossSection.to_dict(table)` returns the table as loaded, in the
shape the bundled JSON has (Trzhaskovskaya differs, see below):
`{"photon_energies": [...], "data": {element: {orbital:
{"binding_energy": eV or None, "cross_sections": [...]}}}}`, with one
entry per photon energy and `None` where the source table has no entry
(usually, not only, below the binding energy). Scofield lines carry no
binding energy except the 71 read from the report's printed subshell
energies, as above. That field is never a threshold; on Trzhaskovskaya it
also places each line's cells at E + Eb. It is the live process cache, not a copy — read from
it, or deep-copy before mutating — and `photon_energies` and a line's
`cross_sections` are only meaningful read as a pair. The grid values are
the tabulated ones in the unit `unit_info()` reports; `lookup()`
interpolates through them and returns them at their own energies.
Trzhaskovskaya differs in one respect: it has no shared photon-energy
grid. Its printed grid of photoelectron energies is under
`photoelectron_energies`, and each line carries its own
`photon_energies` (E + Eb), read as a pair with that line's
`cross_sections`; `get_available_photon_energies('trzhaskovskaya')`
raises rather than return kinetic energies under that name.

**A printed cell can be withheld.** `CrossSection.withheld_cells(table)`
lists the cells a table prints that `lookup()` does not use, because the
printed value is a suspected misprint in the source itself; each entry
gives the element, subshell, photon energy, printed value and the
evidence. There is one: Yeh–Lindau Cu 3d at 8047.8 eV (printed
`.32E-3` Mb, 30x Scofield where its neighbours are 0.3–3x). The bundled
file keeps the printed value; `to_dict()` shows the cell as `None` and
marks the line with `withheld_eV`. A line is not extrapolated across a
withheld cell, so Yeh–Lindau Cu 3d above 1486.6 eV returns no value,
with status `outside_range_above`. Use another table there.

**A bare orbital is the whole doublet.** `lookup('Si', '2p', hv)` returns
σ(2p1/2) + σ(2p3/2) — what a measured peak envelope contains. Each
component is evaluated at the requested energy and then added; summing
the stored arrays and interpolating once is not equivalent where the two
components are tabulated on different grids, which is routine just above
a split threshold. Pass `'2p3/2'` for a single component.

`BindingEnergy` uses the opposite convention for bare labels (the main
line, j = l+1/2), deliberately: a binding energy is a position, of which
a doublet has two, whereas a cross-section adds over the subshells that
make up the envelope.

Three consequences worth knowing before you trust a number:

- **Each component carries its own threshold.** Between the two
  thresholds of a well-split doublet only the lower-BE member is
  ionizable, and the bare label returns that component alone — which is
  what the spectrum contains there. W 3d5/2 opens at 1809 eV and 3d3/2
  at 1872 eV, so `lookup('W', '3d', 1850)` is the 3d5/2 value.
- **A j-resolved request against a bare-keyed table returns `None`.**
  Yeh–Lindau — the *default* — stores no j-resolved key for any of its
  105 elements, so `lookup('Au', '4f7/2', hv)` with no `table=` is
  `None` rather than the total split by an assumed branching ratio. The
  statistical ratio is not exact (Scofield's own Si 2p3/2 : 2p1/2 is
  1.966, not 2) and a split value would be indistinguishable from a
  tabulated one.
- **A missing component is not guessed at.** Trzhaskovskaya
  half-lists 42 non-s subshells. Four are deep doublets whose deeper
  member ADNDT 82 omits because it prints only subshells bound by less
  than 2000 eV (abstract, p. 257; Er, Tm, Yb 3p; Os 3d). The other 38
  are all open valence shells whose upper-j component would be empty,
  and the configuration exceptions (Cr 3d⁵, Mo 4d⁵, Eu 4f⁷, Re 5d⁵)
  carry both. That is consistent with "listed
  iff occupied" — but the inclusion rule has **not** been read from
  ADNDT 77/82, so a half-listed bare subshell returns `None` rather than
  treating the absence as a zero. The component that *is* listed remains
  available as a j-resolved request. Scofield lists both
  components of every subshell it carries, so an absent one there would
  be a data gap and the subshell refuses rather than under-counting.
  These rules rest on different evidence and are pinned separately by
  `tests/test_cross_section_spin_orbit_limits.py`.

Scofield cross sections **already incorporate the report's assumed
fractional subshell occupations** (UCRL-51326 Table A1: B 2p is
NE 0.33 + 0.67 = 1 electron, C 0.67 + 1.33 = 2, N 1 + 2 = 3,
O 1.33 + 2.67 = 4). Sum the components as stored; weighting them by
occupancy again double-corrects.

**The tables are not on a common scale.** Ask rather than assume:

```python
CrossSection.unit_info('scofield')
# {'table': 'scofield', 'unit': 'Mb', 'inferred_unit': None,
#  'status': 'confirmed', 'values_rescaled': False}
CrossSection.unit_info('trzhaskovskaya')
# {'unit': 'kb', 'inferred_unit': None, 'status': 'confirmed',
#  'note': 'Values are for completely filled subshells ...', ...}
```

Yeh–Lindau and Scofield are megabarn and Trzhaskovskaya kilobarn, each
read from its source's own table heading ("in kb (=10⁻²¹ cm²)", ADNDT
77, 106; 82, 260; 92, 252). Nothing stored is rescaled. The same
headings say the Trzhaskovskaya values are **for completely filled
subshells**: for an open subshell the source divides by 2j+1 and
multiplies by the actual occupation number. `lookup()` does not apply
that factor, so a component holding N_j electrons of an open valence
subshell on that table (H 1s, the alkali s, transition-metal d, most
p-block p) is overstated by (2j+1)/N_j, and a ratio involving one
carries it. A future table with an unconfirmed unit
would report `unit=None` and the candidate in `inferred_unit`, so no
caller can convert by reading a single field. See
[`DATA_SOURCES.md`](DATA_SOURCES.md), which also records why the
2018/2019 tables' unit was checked separately rather than inherited.

`CrossSection.get_rsf()` returns a **cross-section ratio**
σ₁(hν)/σ₂(hν) against a reference line, and nothing more. Despite the
name it is not a complete relative sensitivity factor and not an
average-matrix RSF: no IMFP or EAL, no elastic scattering, no angular
distribution, no polarization or geometry, no analyzer transmission, no
matrix averaging. (Subshell occupancy is *not* a missing factor for a
closed subshell — it is already inside the tabulated σ, which is why the
`2p3/2` : `2p1/2` ratio comes out near 2:1. Trzhaskovskaya open
subshells are the exception above.) A vendor RSF table is a different quantity; the two
are not interchangeable. The name is kept for backward compatibility and
may be revisited after v0.1.0.

The same caveat applies one level up. What this package can assemble is
an **intrinsic** sensitivity,

```
S_intrinsic = σ(hν) × λ(KE)
```

which is what the MCP `calculate_sensitivity` tool and
[`examples/03_quantification.py`](../examples/03_quantification.py)
compute. A physical AMRSF contains, at minimum,

```
AMRSF ∝ σ(hν) × L(θ) × λ_average-matrix(KE) × Q_elastic
```

where σ already carries the subshell occupancy, `L(θ)` is the
angular-asymmetry factor at the source/analyzer angle θ for the given
x-ray polarization, `λ_average-matrix` is an IMFP or EAL for the
averaged matrix rather than the specific compound, and `Q_elastic`
corrects for elastic scattering. (θ here is the geometric angle —
`psi_deg` / `alpha_deg` / `phi_deg` in `AngularCorrection`. Do not
confuse it with the non-dipole asymmetry *parameters* β, γ and δ that
`L(θ)` is computed **from**; γ means the parameter, never the angle.)
The analyzer transmission function is a further, **separate** instrument
response, not part of the physical AMRSF.

**No complete AMRSF is assembled here**, and no third-party AMRSF table
is bundled. Two of the four factors do have implementations you can
compose yourself:

| Factor | Where | Status |
|---|---|---|
| σ(hν) | `CrossSection.lookup()` | supported, with the two table caveats above |
| angular/polarization | `AngularCorrection` (`data.angular_correction`) — dipole, unpolarized and full β/γ/δ forms from the bundled Trzhaskovskaya 2018/2019 tables. **only j-resolved input is defined** | **experimental** — see below |
| λ | `IMFP.tpp2m()` — for the *specific* compound, not an averaged matrix | supported |
| `Q_elastic` | `data.elastic_scattering` — needs a caller-supplied IMFP/TRMFP pair, which `data.sessa` can read from a SESSA run | experimental |

**Angles: which one you have, and which one the formulas want.**
Several angles are involved, and only `theta` is something you
measured. `alpha_xray` and `sigma_s` name the same quantity.

```
 hν                        normal        e⁻
                              ^
   \                          |        /
      \                       |       /
         \.-------- ψ = 83° --|-----./
            \                 |     /
               \              |    /
                 α_xray = 56° | θ = 27°
                     \        |  /
                        \     | /
                           \  |/
    --------------------------+-----------------------
                       sample surface
```

Angles in the sketch are magnitudes, as drawn. The values are
representative, not any particular instrument. (Apparent angles depend
on the font's character-cell aspect ratio; the drawing assumes 2:1.)

| Symbol | Definition | Where it comes from |
|---|---|---|
| `theta` | Electron emission angle from the surface normal | **Your data** — the analyzer's angle axis. Often built as `C − analyzer_axis_value` for a stated centre `C`, so pin down `C` too |
| `alpha_xray` / `sigma_s` | Where the **source sits**, as an incidence angle from the surface normal. **Signed**: negative for a source on the opposite side of the normal from the analyzer, so `sigma_s = −56°` for the sketch above, whose label is a magnitude | **Your instrument** — a value to confirm, never to inherit |
| `psi` | Angle from the direction *toward the source* to the emission direction | **Derived**. As magnitudes: `psi = alpha_xray + theta` on opposite sides of the normal, as drawn (56° + 27° = 83°); `psi = \|alpha_xray − theta\|` on the same side |
| `alpha` | Angle from the beam's **propagation direction k** to the emission direction | **Derived**, and the supplement of `psi` — as drawn, 180° − 83° = **97°**. This is what `L_unpolarized` takes |
| `kappa` | The propagation direction itself, from the outward normal | **Derived** by *reversing* the **signed** `sigma_s`: `sigma_s + 180°` if `sigma_s ≤ 0`, else `sigma_s − 180°`. Then `alpha = kappa − theta`. As drawn, `sigma_s = −56°`, so `kappa = +124°` and `alpha = 124° − 27° = 97°` — the same answer as the `alpha` row. Feeding the sketch's unsigned `56°` instead gives `kappa = −124°` and `alpha = −151°`, which is a factor of 7.3 in `L_unpolarized` for Si 1s at 9.25 keV. A beam entering the sample has `\|kappa\| > 90°` |

`psi` and `alpha` are supplements, not synonyms, and `cos alpha =
−cos psi`. Which one a formula wants is not a matter of taste:

- `L_dipole` cannot tell them apart — P₂ is even under `cos → −cos`, so
  both give the same number to within rounding. Nothing you choose here
  is observable, which is why the dipole part is no evidence that the
  convention was applied correctly.
- `L_unpolarized` **takes `alpha`, from k**. Its non-dipole term carries
  a bare `cos alpha`, and is therefore odd about 90°: feeding it `psi`
  leaves the dipole part untouched and reverses that term exactly.
- `L_full` is unresolved (see below). Do not settle it by analogy.

For the unpolarized entry point, `xray_from_normal_deg` is therefore
`kappa`, **not** where the source sits, and
`angular_distribution_unpolarized()` warns when the value passed has
`|kappa| ≤ 90°` — which is what happens if the source angle is passed
instead. Note the correction is a *reversal*, not a change of sign and not a
supplement: both of those give a different, and wrong, `kappa`.

`L_full` is not even in `psi`: its non-dipole term flips with the sign.
Over the full range it is negative for 23% of `psi` — on
−178.8°…−137.8° and −42.2°…−1.2° for the Si 1s 9.25 keV parameters —
where it is not a correction factor at all. The drawn geometry sits
outside those bands, but nothing in the API checks, so verify the sign
before using `L_full`.

Use `angular_distribution()` or `angular_distribution_unpolarized()`:
they take `theta` and derive the rest. Calling `L_dipole` with `theta`
returns a plausible wrong number rather than raising — for β = 1.9255
and θ = 8.78° it gives 0.0709 where 1.4309 is correct, a factor of 20,
with both values sitting unremarkably between 0 and 2.

Leaving `xray_from_normal_deg` at its 88° default now emits a
`UserWarning`. The default is a placeholder, not an instrument value,
and the assumption sets the *shape* of the angular dependence: over one
51°–9° emission fan the peak-to-peak spread of `L_dipole` relative to
its mean is 85% at 88° incidence, 194% at 60° and 216% at 55°. The
default is unchanged for compatibility; the warning exists so that no
result is produced without the geometry having been stated once.

**The two entry points read `xray_from_normal_deg` differently.**
`angular_distribution_unpolarized()` takes `kappa`, as above.
`angular_distribution()` forms `psi = xray_from_normal_deg − theta`,
so it takes the source's own signed position — negative for a source
on the opposite side of the normal from the analyzer. `L_dipole` is
even in `psi` and cannot see the difference; `L_full` is not, and its
convention is unresolved, so that instruction is **provisional** and
settles nothing about `L_full`.

**Sign and reference axis.** `L_dipole` is `1 − (β/2)·P₂(cos ψ)` — the
dipole part of the **unpolarized** form. `L_unpolarized` takes that
angle from the beam **k** (see `alpha` above); `L_dipole` is even in
it and so cannot tell `alpha` from `psi`. The form
quoted throughout the synchrotron literature, `1 + β·P₂(cos θ_ε)`,
differs in *both* sign and reference axis: θ_ε is measured from the
**polarization vector ε**. Transcribing one for the other is a real
error. `L_full` currently mixes the two conventions — see immediately
below.

`AngularCorrection` is experimental for four reasons.

**`L_full`'s convention is unresolved.** Its dipole term is the
polarization-*averaged* coefficient `1 − (β/2)P₂` applied to an angle
documented as being from the photon direction, while its non-dipole term
is the linearly polarized form, which the module docstring writes with
the angle taken from ε. The two cannot both be right, and the module's
own claim that `L_unpolarized` is `L_full` averaged over ε ⊥ k does not
hold: that average sends cos φ to zero and returns `L_dipole`. Settling
it requires the printed formula in Trzhaskovskaya & Yarzhemsky, ADNDT
**119**, 99 (2018), which has not been read. **Nothing has been changed**
— `tests/test_angular_geometry.py` pins the present values as a record,
explicitly not as a claim that they are right, so that resolving the
question produces a visible diff. `L_dipole` and `L_unpolarized` are
unaffected; each matches its form in the module docstring. Prefer them
until this is closed.

**Only j-resolved input is defined.** A bare label such as `'2p'` is
not rejected at runtime yet — it is simply undefined: it resolves to whichever j component the
internal suffix search finds first, which is the same miscounting
`CrossSection` was fixed for. It has not been given the same treatment
because the fix is not analogous — the 2018/2019 tables give σ for
*completely filled* subshells (stated on the digitization's own
explanation sheet), and β, γ and δ are per-component quantities that do
not add. Use `AngularCorrection.lookup('Si', '2p3/2', hv)`. Bare input is deprecated;
rejecting or warning on it, and deciding what it should mean, is
deferred rather than guessed at.

**Its β/γ/δ grid starts at 1500 eV** (2018 outer shells 1.5–10 keV; 2019
inner shells on a grid per element, 2–12 keV at the lowest and 9–30 keV
at the highest), and lookups below that clamp to the edge value
instead of refusing, so `lookup('Si', '2p3/2', 1486.6)` returns the
1500 eV parameters unchanged. Al Kα — the most common lab source — sits
just under that floor. That is the same failure mode flagged for σ, λ
and analyzer transmission elsewhere in this section, and it is not
signalled in the return value.

**And it has no example.** Its tests pin the limits and conventions
described above — the grid clamp, the magic-angle identity, the θ↔ψ
conversion and its cost, the geometry warning, and `L_full`'s present
values — which constrains the behaviour without making the surface
stable.

Composing these factors is the caller's responsibility, and doing so
still does not reproduce a vendor AMRSF: the averaging convention, the
reference line, and the normalization basis all have to match the table
you want to compare against. Treat `S_intrinsic` as a relative figure of
merit; absolute composition from it alone is not traceable.

`IMFP.tpp2m()` takes the electron's kinetic energy **in the solid**, in
eV, and returns nanometres (Eqn (3) of the paper is in Ångströms). No
work function or photon energy is subtracted internally — convert from
binding energy before calling. The paper defines `Eg` "for
non-conductors" and prescribes nothing for conductors; 0 is this
package's default and the usual convention. Pass it for anything else.

Tanuma, Powell & Penn fit the formula over **50–2000 eV** and state that
"Eqns (3) and (4) should not be used for energies greater than 2000 eV",
with the largest deviations from
optically-derived IMFPs below 200 eV. `tpp2m()` does not refuse energies
outside that window — HAXPES estimates are a legitimate use — and
`data.imfp.TPP2M_FITTED_RANGE_EV` exports the bounds so callers can
decide for themselves.

What is returned above 2 keV is the **non-relativistic** form — which
the same authors later reported "useful for energies between 50 eV and
30 keV" (Shinotsuka et al., *Surf. Interface Anal.* **47**, 871 (2015)),
on the evidence of 41 elemental solids, so that reassurance does not
extend to compounds on its own.
That paper also gives a relativistic form for higher energies, using the
same parameters plus a factor α(T); it is **not** implemented here, and
omitting it overestimates the IMFP by roughly 1.8% at 7.4 keV and 7% at
30 keV. Small against the formula's ~10–19% RMS, but one-sided.

Material parameters from `CompoundDB` are curated data with their own
provenance and their own errors, independent of the formula's fidelity.
`CompoundDB.get_provenance(name)` reports, per field, what is known
about where each value came from; `get_comparisons(name)` gives
published values found later that disagree with it, and
`get_investigations()` says which compilations were searched and what
the search did not cover. `get_properties()` is unaffected — it still
returns the four numbers and nothing else.
Note also that the 18.9% RMS figure for inorganic compounds — the group
SiO₂ belongs to — is for a group that was *excluded* from the TPP-2M
fit, on the authors' judgement that its optical data was less reliable.

`IMFP.sampling_depth()` is likewise IMFP-based: the straight-line
approximation at normal emission, excluding elastic scattering.

**Elastic scattering: three depths, three slopes.** `data.elastic_scattering`
(experimental) implements all three, and they are not interchangeable —
one material at one kinetic energy has a different overlayer-thickness
EAL, mean escape depth and information depth:

| Quantity | Function | Relative to | Slope |
|---|---|---|---|
| Overlayer-thickness EAL `L_TH` | `overlayer_eal` | IMFP | 0.738 unpolarized / 0.836 polarized HAXPES (J&P 2020) |
| Mean escape depth `D` | `mean_escape_depth` | IMFP·cos α | 0.736 (J&P 2009) |
| Information depth `S` | `information_depth` | IMFP·cos α·ln[1/(1−P/100)] | 0.787 (J&P 2009) |

Every one takes an IMFP/TRMFP pair and a required `model`; there is no
default, because for the EAL the slope depends on whether the x rays are
polarized (a 2.4% difference in the result for gold at 7.4 keV) and
because an EAL model name must not be usable for a depth. `L_TH` is an
average over an emission-angle range, so the angle there is metadata;
`D` and `S` carry an explicit `cos α` and **require** the angle. `S`
also requires the signal percentage — 99% is twice 90%.

The J&P 2009 relations were fitted for 61–2016 eV and are recommended
for albedos of 0.1–0.5, so HAXPES energies come back flagged as an
extrapolation rather than silently accepted. The scalar functions do
not range-check; the report functions do.

Only the EAL has a polarized-HAXPES model. A polarized mean escape
depth exists in the literature (J&P 2020 Eq. (A8), slope 0.831) but is
not shipped, because the review does not state the energy range it was
fitted over and the underlying paper has not been read; there is no
polarized information depth at all. `data.elastic_scattering`'s module
docstring carries the detail.

Supplying both lengths keeps the albedo tied to the IMFP it is applied
to, but the scalar functions cannot check that the two came from the
same source, material and energy. To have that checked, wrap each
length in a `DescribedLength` (value, unit, and optionally source,
material, kinetic energy) and call `overlayer_eal_report`,
`mean_escape_depth_report` or `information_depth_report`: declared
units, materials and kinetic energies are enforced, a declared kinetic
energy or emission angle is checked against the model's fitted range,
and the albedo against the range the model is recommended for, and the result comes back as a report whose `to_dict()` carries
the value together with the model, the inputs, the validity checks, the
warnings, and a `length_concept` block naming which of the three
lengths it is — the record a consumer should store next to any derived
thickness. Facts you do not declare are reported as `"not_recorded"`,
which is not a pass.

`data.sessa` supplies the pair. It reads the `sam_par.txt` written by
SESSA's `PROJECT SAVE OUTPUT` — a file the user generates under their
own NIST SRD 100 licence — and hands back both lengths from a single
row, so spreading one row into a report cannot pair two different
electrons:

```python
from toyomacro.data.elastic_scattering import overlayer_eal_report
from toyomacro.data.sessa import read_sam_par, select_row

rows = read_sam_par("runsam_par.txt", layer_materials={1: "Au", 2: "Si"},
                    version="2.2.2", imfp_model="JTP")
row = select_row(rows, layer=1, peak_id="si2p1")
report = overlayer_eal_report(*row.lengths(), model="jp2020_polarized_haxpes")
```

Splitting the pair across two rows still can, and the report's other
checks are weaker against that than they look — SESSA writes the same
kinetic energy for a peak in every layer, and an overlayer on a
substrate of the same material passes the material check. The lengths
therefore carry the row, not just the run, in their `source`, so a
split pair is reported as `source_consistency == "inconsistent"` with a
warning.

The file does not record the layer compositions or the SESSA version, so
those are caller declarations; columns and units are read from the
file's own headers rather than assumed.

There is no `IMFP.attenuation_length()` — a method that multiplied the
IMFP by a fixed 0.9 under that name was removed rather than published.

**Analyzer transmission** is an adapter, not shipped data:

```python
from toyomacro.data.transmission import TransmissionFunction

TransmissionFunction.available()        # is user data present?
T = TransmissionFunction.load(slit=0.5) # Scienta XOP TSV, log-log interp
T = TransmissionFunction.from_power_law(alpha=-0.35)  # fallback
T(ek_ep)                                # transmission in mSr
```

Pass energy is **not** a table dimension. A curve is selected by
`(analyzer, mode, slit, spot)` — slit and spot are physical apertures in
**mm** — and evaluated at the dimensionless ratio KE/Ep using whatever
Ep you acquired at. Each curve covers a finite ratio range
(`ek_ep_range`); outside it the value is clamped to the endpoint, so a
wide kinetic-energy sweep can silently run flat at the ends. Check
`ek_ep_range` against `KE_max/Ep` before trusting a correction. HAXPES
kinetic energies reach ratios far above those of curves measured for
soft-x-ray work, where that clamp is extrapolation under another name.

Apply transmission on **one** side of the quantification. Either
correct the spectrum,

```
I_corrected  = I_measured / T(KE/Ep) × 1000
quantity     ∝ I_corrected / S_intrinsic
```

or correct the sensitivity and leave the spectrum raw,

```
S_instrument = S_intrinsic × T(KE/Ep) / 1000
quantity     ∝ I_measured / S_instrument
```

These are algebraically identical. Doing both — dividing a
transmission-corrected spectrum by a transmission-corrected sensitivity
— applies T twice, and because T is energy-dependent the error does not
cancel between lines. The factor 1000 is the mSr→Sr conversion for
these particular curves, not a constant that transfers to transmission
data stored in other units.

Vendor-measured curves are **not redistributed** — point
`TOYOMACRO_SCIENTA_DATA_DIR` at your own
`ScientaXOP/Transmission/data` folder (read at call time, so setting it
mid-session works) and `load()` will find the matching `(slit, spot)`
configuration. Start from `list_analyzers()` / `list_configs()`: a slit
width that is not on the grid raises rather than rounding to the
nearest file, since silently applying the neighbouring calibration is
the expensive kind of mistake.

Without that directory, `from_power_law()` gives a smooth
T ∝ (Ek/Ep)^α stand-in. That is a *shape* assumption, not a
calibration — across one real EW4000/Hipp3/R3000 set the fitted
exponent ranges from about −0.71 to −0.03 (median ≈ −0.26), so no
single default stands in for a specific slit/spot/mode. Absolute
quantification from the fallback is not traceable; use it for relative
trends only.

This module is experimental in the sense of the stability section — it
is not re-exported from `toyomacro.data` and no other part of the
package calls it.

### Spin-orbit splittings

```python
from toyomacro.data import BindingEnergy, CrossSection

ref = BindingEnergy.get_spin_orbit("Si", "2p")
# SpinOrbitReference(split_eV=0.6, precision_eV=0.1, source_table='trzh2018',
#                    be_j_plus_eV=98.9, be_j_minus_eV=99.5,
#                    state='provisional', statistical_ratio=0.5, ...)
BindingEnergy.get_spin_orbit("Hf", "4d").state     # 'to_verify' (10.1 eV)
BindingEnergy.get_spin_orbit("N", "2p").split_eV   # -0.8: sign kept

r = CrossSection.get_spin_orbit_intensity_ratio("Au", "4f", 1486.6, table="scofield")
r.ratio, r.status                                  # (0.787, 'tabulated')
```

`get_spin_orbit(element, subshell)` returns one `SpinOrbitReference`
per level: both j labels, both binding energies, the splitting
BE(j−) − BE(j+) **with its sign as printed**, the source table, the
statistical ratio (2j− + 1)/(2j+ + 1), and a state with its reason.

**What it is for.** Showing where a doublet partner is expected and
assigning it. The value is the difference of two tabulated binding
energies, each printed to 0.1 eV, so it can be 0.1 eV off from rounding
alone; it is an elemental value and says nothing about a chemical
state. **It is not a fit constraint, and the fitters do not read it**:
`get_so_info`, `AutoFitter` and the templates keep their own in-code
splittings (which have no recorded source, and are the only support of
seven `provisional` entries, Si 2p among them), which differ from `provisional` entries by up to 0.15 eV
(Ge 3d: 0.55 in the fitters, 0.7 here) and from `to_verify` entries by
up to 6.7 eV (Hf 4d: 16.8 in the fitters, 10.1 here). No entry is
`adopted`.

**`provisional` is not verified.** For 226 of the 259 `provisional`
entries the only support is an integer-eV table, compared within 1.1
eV, so a splitting about 1 eV off passes: Bi 5d is 2.1 here (24.4 and
26.5 printed) against 3 and 2 in the two integer tables. For 45 of the
226 a supporting value lies 0.8 eV or more from the reference value.
None of the 259 was compared with an independent measurement.

| state | meaning | show the partner's position? |
|---|---|---|
| `adopted` | checked against an independent measurement and judged fit for the use; assigned by hand, to no entry yet | yes |
| `provisional` | both binding energies are the source table's, at least one other bundled value agrees with the splitting, within a tolerance smaller than the splitting, and none disagrees. Consistency between bundled values, not a check against a measurement | only as an unverified table difference, with its state and what it agreed with |
| `to_verify` | negative as printed, printed equal, another value disagrees beyond tolerance, or no other value supports it | no; show the reason |
| `not_covered` | the Trzhaskovskaya tables do not hold both members; also an s level, and a level or element the reference does not carry | no; show the reason |

- `source_table` is `trzh2018`, `trzh2019`, `trzh2018+trzh2019` (the
  doublet lies across 1.5 keV, where the two papers divide, and takes
  one member from each), `binding_energy` (carried, `not_covered`), or
  `None`.
- `precision_eV` is the resolution the two energies are printed to
  (0.1 for the Trzhaskovskaya tables, `None` otherwise), not the
  uncertainty of the difference.
- `split_eV == 0.0` comes with `unresolved_at_precision` and
  `to_verify`: the two members are printed equal, from which no
  splitting can be read. It is not a splitting of zero.
- It never raises for a level it cannot settle. It raises `ValueError`
  for a label that is not a subshell (`'2x'`) or names a j that does
  not exist for its l (`'2p5/2'`).
  `get_spin_orbit_intensity_ratio` raises for those too, for an s
  level, and for a photon energy that is not a finite number.

The field names and the four state names are the supported surface,
like the `lookup_with_status` statuses. The values, the state of an
individual entry and the number of entries are data: they change when
an entry is checked or a source table is corrected, with a changelog
entry. Provenance and the rules: [`DATA_SOURCES.md`](DATA_SOURCES.md),
*The spin-orbit reference*.

`BindingEnergy.get_spin_orbit_split()` is kept for compatibility and
still returns the `binding_energy.json` difference (Si 2p: 1.0; 0.0
where that table stores one value for both members, 77 of its 472
pairs);
`BindingEnergy.spin_orbit_levels()` lists every level the reference
carries. The MCP tool `lookup_binding_energy` reports the reference
value as `spin_orbit_split_eV` only for an `adopted` entry, so it is
`null` for every level until one is adopted, and the whole entry,
unverified value included, under `spin_orbit`. The tool answers
only levels it has a binding energy for: 87 of the 579 reference
levels, seven of the eight negative pairs among them, return its
"No binding energy" error and are reachable through
`get_spin_orbit` only.

`CrossSection.get_spin_orbit_intensity_ratio(element, subshell,
photon_energy, table=...)` returns σ(j−)/σ(j+), both components read
through `lookup_with_status` at the same photon energy — on
`trzhaskovskaya` each line at its own E + Eb — with both lookups
attached. The ratio is `None`, with the status that stopped it, when
either component has no positive value; Yeh–Lindau stores no
j-resolved line, so it always gives `None` with `not_in_table`.

Just above an edge the ratio is also `None`, with status
`not_resolved_by_grid`: when the photon energy lies inside one of the
first two intervals of a component's tabulated cells and the ratio at
the two cells that bound it differs by 20 % or more. A cross-section
can rise steeply in the first tens of eV above its threshold, and the
Scofield table has few cells there (Lu 3d3/2: 1662.4 eV, then 2000
eV). Scofield gave 0.349 for Lu 3d at 1747 eV, where Trzhaskovskaya
gives 0.685. At a tabulated cell the ratio is the table's own and is
given. Trzhaskovskaya ratios are not tested: each of its lines starts
100 eV above its edge. `not_resolved_by_grid` is a status of the ratio only; the two
component lookups, and `lookup` / `lookup_with_status` in general, do
not apply this test, so a single component read inside such an
interval is still reported as `tabulated` (for Lu 3d3/2 at 1747 eV the
Scofield value over the Trzhaskovskaya value is 45 % below the quotient
the two tables keep from 2000 eV up). The 20 % and the two intervals
are conventions: see `DATA_SOURCES.md`, *The spin-orbit reference*. A
theoretical cross-section ratio does not guarantee the measured
peak-area ratio; the difference is often inconspicuous in a wide scan
and can become visible in a narrow scan. Instrument response, emission
angle, polarization and the occupancy of an open subshell
(Trzhaskovskaya values are for filled subshells) are outside it.

## 6. Synthetic data and GVRT

```python
from toyomacro.voigtfit.spectra_generator import (
    SpectraGenerator, add_poisson_noise,
    level_to_peak_snr, level_to_peak_lambda)
from toyomacro.voigtfit.gvrt_service import GVRTService, GVRTConfig
```

Noise severity `level` is dimensionless: peak-count SNR = 10⁴/level,
peak Poisson mean = (10⁴/level)². `GVRTService.run(image, config)`
executes the image → spectra → fit → image round trip and returns
per-channel PSNR — the package's end-to-end accuracy check.

## 7. Reproducible benchmarking

```bash
# kernel throughput with full provenance (JSON committed under
# paper/figures/results/)
python paper/figures/make_figure1_bottleneck.py --measure

# same-problem comparison vs scipy/lmfit
python -m toyomacro.voigtfit.benchmarks.solver_comparison_benchmark \
    --out my_comparison.json

# GVRT round trip from the CLI
python -m toyomacro.voigtfit.cli gvrt --solver dict2d_parabola
```

Every benchmark writes machine-readable records (timestamp, git
commit, OS, library versions, problem size, individual timings,
median + range) so numbers in the paper can be re-derived on any
host.

## 8. What an imported file said

```python
from toyomacro.io import VAMASReader, import_file, ImportConfig, read_provenance
```

Readers return `RawSpectrumData`. Besides the spectrum, it carries every
ordinate series the file stored (`corresponding_variables`, label and
unit as written) and a `SpectrumMetadata` that records, per field,
where a value came from (`field_origins`: `"file"`, `"user"` or
`"inferred"`; the fields are `ORIGIN_FIELDS`). A field with no origin
is not a known fact, whatever its value: `n_sweeps=1` may be a
structural default. `excitation_energy` and `pass_energy` are the
exception — every reader sets them only from the file and leaves them
`None` otherwise. The VAMAS and PEAK HDF5 readers record origins; the
others do not yet.

Analyzer transmission is four facts, not one: whether the intensity was
divided by a curve (`transmission_applied`), what that rests on
(`transmission_basis`), whether a curve came with the data
(`transmission_curve`, `transmission_curve_variable`) and what it is
normalised to (`transmission_curve_normalisation`). A curve in the file
does not say it was, or was not, applied.

A fact the file does not hold can be declared, with a reason:

```python
data = VAMASReader("PTFE.vms").read(0)  # region 0 of this file is F 1s
data.declare("transmission_applied", "not_applied", "exported raw from the acquisition software")
import_file("PTFE.vms", "out/", ImportConfig(element="F1s"), data=data)
```

Pass the declared `data` itself: some readers (PXT/IBW) build a new
object on every `read()`, so passing only the reader would import the
file without the declaration. The origin becomes `"user"` and a
`user_declaration` record keeps the previous value and origin. Values
are checked before anything changes (`DECLARABLE_FIELDS`; numbers
positive, counts integer, transmission states from their vocabulary,
no `"unknown"` placeholder); declaring a curve that is not embedded
clears `transmission_curve_variable`.

`import_file` writes all of this to the HDF5 `/provenance` group
(schema 1.1), and `read_provenance` returns it as `HDF5Provenance`,
including `series` (`StoredSeries`: the stored series on the energy axis
as read from the file, before any importer conversion). Fields are
written only with their origin, so an unknown value reads back as
`None`. Compression, `repack_file` and the streaming writer keep the
group as it is. What is written: the values above, the series with
their labels and units, the signal mode, and declaration reasons — all
text the file or the user supplied, as are the region name (a VAMAS
block identifier, a PXT region name), the format version line and the
input file name, as in schema 1.0. Comment lines are never written, and
other vendor fields only on opt-in.
`misc/numberofslice` in the HDF5 layout is a structural default, not a
fact. A 1.0 file (v0.4.0 and earlier) reads with no origins and no
series.

## 9. The AI-agent user guide

```python
from toyomacro.guides import read_guide
print(read_guide())          # or: python -m toyomacro.guides
```

The guide ships inside the package, so the text an agent reads matches
the installed version. It covers what to check before an analysis, what
to do when a fact is unknown, and how to report a result: the estimate,
the statistical uncertainty, the condition dependence and what was not
evaluated, kept apart. It is a recommended starting point to copy and
adapt, not a required procedure, and it does not widen what the package
supports. `read_guide(name)` reads only the guides listed in
`toyomacro.guides.GUIDES`. No example uses this module — the guide is the
content; `tests/test_guides.py` exercises it.
