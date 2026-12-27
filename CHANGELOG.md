# Changelog

All notable changes to this project are documented here. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions follow [Semantic Versioning](https://semver.org/).
Releases are tagged `vX.Y.Z` on `main`; each tagged release is
archived on Zenodo for a citable DOI.

## [Unreleased]

## [0.9.0] - 2026-12-27

Archived on Zenodo:
[10.5281/zenodo.25671538](https://doi.org/10.5281/zenodo.25671538).

### Fixed

- **The MLX Voigt kernels no longer hold the Faddeeva function at the
  edge of its table.** The table covered `|E − c| ≤ 21σ` and
  `0.707 ≤ σ/γ ≤ 70.7`; outside it the MLX lookups returned the edge
  value without a warning, and
  `voigt_exact_jacobian_perspectrum_mlx` then formed derivatives whose
  terms no longer cancelled (at σ = γ = 0.3 eV, 10 eV from the centre:
  ∂V/∂σ = 1.2 where the value is 1.7e-5). Affected: the multipeak
  solver with `newton_exact=True`, the MLX Stage 2 refiner, the GVRT
  exact generator, `SpectraGeneratorMLX`, `voigt_profile_mlx` and
  `voigt_basis_mlx`. The table now starts at γ = 0 and reaches
  γ ≈ 23σ, the derivatives have tables of their own, and beyond the
  tables the asymptotic series of w(z) is used. Checked against
  `scipy.special.wofz` on MLX 0.31.2 (Apple Silicon): profile and
  derivatives within 4e-4 of their largest value for
  0.02 ≤ σ ≤ 2 eV, 0 ≤ γ ≤ 3 eV over ±40 eV. Inside the old table the
  profile is unchanged (3e-7) and the analytic derivatives move by up to
  2e-3 of their largest value, towards the reference. Speed, on one
  loaded machine, so only the rough size is reliable: the analytic
  kernel runs at about 0.6× where a window leaves the table and is not
  slower inside it; the profile-only kernels (`voigt_profile_mlx`, the
  batched bases, `SpectraGeneratorMLX`) ran at 0.5–0.8× in most cases
  measured, inside the table too. The NumPy solvers call `wofz` and were
  not affected; `FaddeevaTable.lookup_numpy` and `voigt_profile_numpy`
  now interpolate for γ/σ between the old limits and the new ones, where
  they called `wofz` before (difference up to 1e-4 in w).
  ([#85](https://github.com/stoyoda0012-cyber/toyomacro/issues/85))
- **The MLX Stage 2 refiner fitted an even number of spectra at once
  wrongly.** `FaddeevaTable.lookup_mlx_batched` assembled its result
  with an indexed add that, on MLX 0.31.2, put values in the wrong
  spectra whenever their number was even (2 to 4096 tried; odd numbers
  were right); `voigt_basis_batch_mlx_vectorized` and
  `voigt_basis_with_gradient_mlx` inherited it. On a noise-free two-peak
  spectrum fitted four at a time, the areas came back negative and a
  hundred times too large. Other MLX versions were not checked. Stage 2
  runs on the spectra a pipeline flags as anomalous, on a machine with
  MLX, wherever `enable_stage2` and `use_mlx_stage2` are left at their
  defaults: a bare `HybridPipeline`, `DepthProfilerBridge`, and
  `voigtfit.cli process` without `--no-stage2`. `FastVoigtFitter` and
  the examples disable Stage 2. The check is not run in CI, which has no
  usable MLX.
- **`voigt_with_jacobian_mlx` returns analytic derivatives**, as its
  name and summary said. It took central differences with a 0.001 eV
  step on the old table: the width derivatives were not usable for
  σ/γ < 0.71, and `sigma - 0.001` was evaluated unguarded.
  ([#2](https://github.com/stoyoda0012-cyber/toyomacro/issues/2))
- **`FaddeevaTable.lookup_mlx` returned a wrong imaginary part**: one
  corner of the interpolation read the real-part table (error up to
  0.56 at y = 0.1). Nothing in the package used it.

- **`CrossSection.get_spin_orbit_intensity_ratio` returned wrong ratios
  just above an edge on the Scofield table, as `tabulated`.** Lu 3d at
  1747 eV gave 0.349, Hf 3d at 1820 eV 0.363, Sm 3d at Mg Kα 0.462 and
  Au 3d at 2400 eV 0.214, where the statistical ratio is 0.667 and the
  Trzhaskovskaya table gives 0.685 to 0.687 for the first three. A d
  line rises steeply in the first tens of eV above its threshold, and
  the Scofield table has few cells there (Lu 3d3/2: 1662.4 eV, then
  2000 eV), so interpolating each component missed the rise.
  - The ratio is now `None`, with the new status
    `not_resolved_by_grid`, when the photon energy lies inside one of
    the first two intervals of a component's cells and the ratio at the
    two cells that bound it differs by 20 % or more. At a tabulated
    cell the ratio is the table's own and is given.
  - Trzhaskovskaya ratios are not tested and do not change: each of
    its lines starts 100 eV above its edge. No other value changes.
  - Over every doublet of the Scofield table this withholds 0.44 % of
    the scanned energies. Where the Trzhaskovskaya table also has a
    value, the Scofield ratios that remain differ from it by at most
    6.4 % (49 % before). Where it has none the ratios kept are not
    bounded by that: Po 3d between 2823 and 3000 eV can be off by up
    to 17 %. Ratios that were close are withheld too (Gd to Ho 3d at
    Al Kα). The 20 % and the two intervals are conventions; the
    comparison is in `docs/DATA_SOURCES.md`.
  - A status value is added to a supported result and numbers become
    `None`, which `docs/API.md` reserves for a minor version.
  - `SpinOrbitIntensityRatio.status` is typed `RatioStatus`:
    `LookupStatus` plus `not_resolved_by_grid`.

- **An in-place streaming fit of a compressed file no longer leaves the
  earlier fit beside the new one** (`write_mode="inplace"`, in both
  `StreamingFitparaWriter` classes). The file kept its old
  `fitpara_compressed` next to the new `fitpara`, and readers take the
  compressed form first, so they returned the earlier fit. The old
  group is now removed when the fit completes. A fit that stops with an
  error leaves it in place, with the file marked incomplete.

### Changed

- **`binding_energy.json`: the 48 spin-orbit doublets of Np–Fm (4p, 4d,
  4f, 5p, 5d, 6p; 96 values) now hold the binding energies the 2018 and
  2019 Trzhaskovskaya tables print.** The rows of Np–Lr were the
  energies of the bundled Yeh–Lindau table, which has no j: one value
  for both members, and not a value between them (Np 4f 460.4 eV for
  both where the paper prints 403.4 and 414.3; Np 4p 1042.1 eV where it
  prints 1086.0 and 1327.7; 62 of the 96 more than 5 % from the printed
  value). What changes, for Np–Fm only:
  - `BindingEnergy.lookup`, `from_string`, `get_spin_orbit_split` (no
    longer 0.0 for these 48) and MCP `lookup_binding_energy`;
  - MCP `calculate_sensitivity`: kinetic energy, IMFP and sensitivity
    follow the binding energy (Np 4p at Al Kα on Scofield, in Si, 0.167 to
    0.155; much more near a threshold);
  - the ionization threshold `CrossSection` uses. With default
    arguments no cross section that was a number is a different
    number, but a line changes between `below_threshold` and open at
    photon energies between the old and new values (Np 4p at Mg Kα had
    no value; it is now 4p3/2 alone, 4p1/2 being closed at 1327.7 eV),
    and with `extrapolate_below=True` a bare-label sum changes with the
    component that closed. Printed cells now withheld: on Scofield the
    first 4p3/2 cell of each of the eight elements and the first 4d3/2
    cell of Es and Fm (1.3 to 13.0 eV below the new values), while Es
    4d5/2 at 1000 eV comes back; on Yeh–Lindau, Cf 4p at Mg Kα.
  `get_spin_orbit_intensity_ratio` now reads the two cells of its
  near-edge test as the table prints them rather than through the
  threshold, so Es and Fm 4d stay `not_resolved_by_grid` in their first
  interval; over every doublet of the three tables this changes no
  result of another element. `spin_orbit.json` is unchanged. The papers
  head their binding-energy column "experimental" and take it from a
  compilation not read here; no measurement was read for this change.
  Against the binding energies of the 2001/2002 Trzhaskovskaya tables,
  74 of the 96 moved closer and 21, all shallow 5p3/2, 5d3/2 and 6p3/2,
  moved away. Each element's `sources` entry in the file names the
  table per label. Details: `docs/DATA_SOURCES.md`, *The rows of Np–Lr
  and the equal pairs*.

- `FaddeevaTable`: `y_min` is now 0 and `y_max` about 16; `y_grid` has a
  row at 0 and 390 rows in all (was 100), and three derivative tables
  are stored (12 MB, was 1.2 MB). `lookup_mlx`, `lookup_mlx_parts`,
  `voigt_profile_mlx` and `voigt_basis_mlx` raise `ValueError` for a
  negative γ. `voigt_exact_jacobian_perspectrum_mlx` and
  `voigt_with_jacobian_mlx`, which calls it, do not raise, so that one
  spectrum cannot stop a batch: a negative γ is evaluated at γ = 0, and a σ that
  is not positive and finite, or a γ that is not finite, gives NaN for
  that spectrum.

### Known issues

- **A single Scofield component read just above its edge is still
  interpolated across the same sparse cells and reported as
  `tabulated`.** For Lu 3d3/2 at 1747 eV the value is about 45 % low
  against the Trzhaskovskaya one, judged by the quotient the two tables
  keep from 2000 eV up. This affects `lookup`, `lookup_with_status`,
  the bare-subshell sum and MCP `calculate_sensitivity` on the Scofield
  table in the first intervals above a d edge of a heavy element. It
  has been so since the table was added; only the ratio is fixed here.
- **`binding_energy.json`: the rows of Md, No and Lr, and the s, 5f and
  6d levels of Np–Fm, are still the energies of the Yeh–Lindau table.**
  They are not measurements and carry no j: Md–Lr store one value for
  both members of every doublet (18 pairs), and no other bundled table
  covers those elements. The s levels of Np–Fm were left as they were
  although the 2018/2019 papers print them (Np 4s 1500.1 eV, stored
  1171.7), so the stored 4s now lies below the replaced 4p1/2 and the
  stored 5s below 5p1/2, and `CrossSection` opens those s lines at a
  lower photon energy than the p1/2 line. The other 59 equal pairs are
  in the rows that follow the X-ray Data Booklet; a 0.0 from
  `get_spin_orbit_split` there means "one value stored".
- **Some replaced Np–Fm values are irregular as printed.** Np 5p1/2 =
  283.4 eV lies above Pu 5p1/2 = 282.5 (the 2002 paper prints 274 for
  Np), Cm and Bk 5d3/2 are both 130.4, and 6p3/2 does not rise with Z.
  They are copied as the 2018 paper prints them and were not resolved.
- Of those recorded under [0.8.1] and [0.8.0], two are closed here: the
  in-place fit that kept an earlier `fitpara_compressed`, and the 125
  equal pairs of `binding_energy.json`, now 77 as described above. The
  others stand unchanged.

## [0.8.1] - 2026-12-26

Archived on Zenodo:
[10.5281/zenodo.25645278](https://doi.org/10.5281/zenodo.25645278).

### Changed

- **MCP `lookup_binding_energy` no longer gives a `provisional`
  spin-orbit value as `spin_orbit_split_eV`.** The field is now given
  only for an `adopted` entry, one checked against an independent
  measurement. No entry is, so it is `null` for every level; in v0.8.0
  it was a number for 258 levels. The nested `spin_orbit` object is
  unchanged and still carries the table value with its state and
  reason.
  - Why: `provisional` means that another bundled value agreed, and for
    226 of the 259 `provisional` entries that value is from an
    integer-eV table, compared within 1.1 eV. A splitting about 1 eV off passes: Bi
    5d is 2.1 eV in the reference against 3 and 2 in the two integer
    tables, As 3p 5.9 against 5 and 6, Br 3p 7.8 against 7 and 8. For
    45 of the 226 a supporting value lies 0.8 eV or more from the
    reference value. The other 33 agreed with, or also with, the
    fitters' in-code value, which has no recorded source. v0.8.0
    described these as approximate; a headline number said more than
    that check supports.
  - `spin_orbit.json` holds the same values and states. The
    descriptions of `adopted` and `provisional` in its `_meta` are
    reworded: `adopted` requires a check against an independent
    measurement, and `provisional` is consistency between bundled
    values, not verification. `BindingEnergy.get_spin_orbit` returns
    what it did.
  - No value was compared with a measurement in this change, and none
    is adopted. The fitters, `BindingEnergy.lookup`,
    `get_spin_orbit_split` and the intensity ratio are untouched.

### Fixed

- **A new install of the `mcp` extra could not start the MCP server.**
  The extra asked for `mcp>=1.2` with no upper bound, and an install
  made today resolves to mcp 2, where the `FastMCP` class the server
  imports has been renamed: `python -m toyomacro.mcp_server` stopped
  with `ModuleNotFoundError`. The extra now asks for `mcp>=1.2,<2`. An
  existing v0.8.0 environment is repaired with `pip install "mcp<2"`.
  The server has not been ported to mcp 2.

### Known issues

- **No spin-orbit entry is `adopted`**, so MCP `lookup_binding_energy`
  gives no splitting for any level. The table value is in the nested
  `spin_orbit` object and from `BindingEnergy.get_spin_orbit`, with its
  state; it was not compared with a measurement.
- Those recorded under [0.8.0] stand unchanged; nothing in this patch
  touches them.

## [0.8.0] - 2026-12-26

Archived on Zenodo:
[10.5281/zenodo.25643247](https://doi.org/10.5281/zenodo.25643247).

### Added

- **Reader for Scienta Omicron PEAK HDF5 spectrum files
  (`PeakH5Reader`, format `"peak"`).** A PEAK `.h5` file is recognised
  by its content (root `vendor = "Scienta Omicron"`, `type =
  "Spectrum"`, and an `acquisition/spectrum/data` group holding a `data`
  dataset), because the
  extension is shared with Toyomacro's own HDF5 files; `is_peak_h5()`
  is that test. `create_reader`, `detect_format`, `import_file`,
  `import_folder`, `ensure_h5` and `toyomacro import --format peak`
  accept such a file.
  - The detector image comes back as `specdata[n_energy, n_detector]`.
    PEAK stores it detector-first; the transposition and the stored
    shape are recorded (`transforms`, `original_shape`,
    `dimension_roles`). Neither axis is reversed.
  - Both axes are channel centres, `offset + delta * i` from the axis
    attributes. The axis datasets in the file start on a channel edge,
    half a step away; the centres are what PEAK writes to the `.ibw`,
    `.csv` and `.vms` exports of the same spectrum. A file without
    usable `offset` / `delta` / `count` is read from the stored values
    with a `ReaderWarning`, and the axes read that way are recorded
    in the transform history (`axis_stored_values`), so the converted
    file says so too. If the attributes and the stored values do not
    lie that half step apart, the file is refused (`ValueError`).
  - The energy axis is returned in eV. Its unit is read from the axis:
    `meV` and `keV` are converted (recorded as
    `energy_unit_conversion`), any other unit raises `ValueError`, and
    an axis without a unit is taken as eV with a `ReaderWarning` and a
    record of the assumption (`energy_unit_assumed`). The excitation
    energy and the pass energy are converted by their own units in the
    same way; one in an unknown unit is left unknown with a
    `ReaderWarning`.
  - Whether the axis is binding or kinetic energy is stated twice in
    the file, by `energy_mode` and by the label of the axis. If the two
    contradict each other the file is refused (`ValueError`): the
    importer converts the axis by this statement. If `energy_mode` is
    missing, the label is used; with neither, the axis is taken as
    kinetic energy with a `ReaderWarning` and a record of the
    assumption (`energy_scale_assumed`). An `energy_mode` that is
    stated but names neither scale, or is not a text, is not passed on: the label is used
    with a `ReaderWarning`, and without a label that says so the file
    is refused. `energy_scale` is reported as `"Binding"` or
    `"Kinetic"` however the file spells it (`binding`, `Binding
    Energy`).
  - The second dimension is `"emission_angle"` when its axis unit is
    `deg`, `"position"` when it is `mm`, otherwise `"unknown"`.
  - Excitation energy, pass energy, lens mode and loop count are taken
    from the file with origin `"file"`; an excitation energy of 0 is
    left unknown. `acquisition_mode` is left empty: PEAK's own value
    (`"Image"`) and `is_sweep` stay in `vendor_metadata`, as does every
    other single-valued dataset (sample and user names included; these
    stay in memory and are not written to the output unless asked).
  - Intensity is labelled as the file labels it: unit `au`, semantics
    `"arbitrary"`.
  - Scope: one 1D spectrum or one energy x detector image per file, as
    written by files with root `version` 5. Three or more dimensions
    raise `ValueError`. The reader was checked against the `.ibw`,
    `.csv` and `.vms` exports of five laboratory Al Kα spectra in
    Transmission lens mode; an Angular-mode file has not been examined.
  - The converted file is named `..._peak.h5` (`Si2p_0001.h5` gives
    `Si2p_0001_peak.h5`), so it can stand beside its input and beside
    the outputs of the `.ibw` and `.vms` exports of the same
    measurement. It never replaces an existing file, not even its own
    earlier output: `import_file` raises `ValueError` before writing,
    and a conversion that fails leaves no file behind. To convert
    again, remove the old file or give another output directory.
  - `ensure_h5` returns an existing conversion of a PEAK file if it has
    that name and records the size and SHA-256 of this very input
    (`misc/source_fingerprint`; no path), whatever the time stamps say.
    Any other file at that name raises `ValueError`. The record is
    written only for what `ensure_h5` would itself make, not for data
    handed in (`data=`) or an axis converted with `energy_scale`. With
    `compress=True`, a conversion made without compression is returned
    as it is; if both forms exist, the one that holds fit results is
    returned, or the one with the later modification time if both do.
  - Data read from a PEAK file and handed to `import_file` (`data=`) are
    refused with `ValueError` if the file is gone or cannot be opened
    at that time.

- **`VarProFitter`: caller-supplied background columns, fixed widths,
  and a leading-axis batch layout.** All three are opt-in; with the
  defaults, `fit_single` and `fit_batch` return the same numbers as
  before, plus one new key.
  - `background_design=None` takes an `(n_energy, n_background)`
    matrix of extra linear columns, such as a constant, a ramp or a
    background curve the caller built. Their coefficients are solved
    jointly with the peak amplitudes in the same inner linear solve,
    and are returned under the new key `background` (shape `(0,)`
    when no design is given). `chi2` is then the residual of peaks
    plus background. A design of any other shape, with non-finite
    entries, or with linearly dependent columns raises `ValueError`.
    `reg_lambda` is absolute, so columns should be scaled to a norm
    comparable to the Voigt columns; a small-norm column is shrunk and
    biases the amplitudes. No background columns are bundled.
  - `fixed_shape=False`: when true, the Gaussian widths are held at
    `initial_sigmas` and only the centers are optimized, within
    `bounds_center_delta`. With `bounds_center_delta=0` no non-linear
    parameter is free and the fit is the linear solve alone.
  - `fit_batch(..., energy_axis=0)`: the default keeps the
    `(n_energy, n_spectra)` layout. With `energy_axis=-1`, every
    leading axis is a batch axis, for example `(K, n_spectra,
    n_energy)`, and the parameter arrays come back as
    `batch_shape + (n_components,)`. The batch is still a loop over
    `fit_single`, and each entry equals the corresponding single fit;
    nothing is shared across the batch. An out-of-range `energy_axis`
    raises `ValueError`.
  - Collinearity of a background column with a Voigt column is not
    diagnosed.
  - `VarProFitter` stays a per-spectrum reference fitter, not part of
    the high-throughput path.

- **A spin-orbit splitting reference: `BindingEnergy.get_spin_orbit`.**
  For showing where a doublet partner is expected and assigning it,
  from a stated source. It returns a `SpinOrbitReference`:
  - both j labels, both binding energies, and the splitting
    BE(j−) − BE(j+) **with its sign as printed**;
  - the source table (`trzh2018`, `trzh2019`, `trzh2018+trzh2019`,
    `binding_energy`), the resolution the energies are printed to, and
    the statistical ratio (2j− + 1)/(2j+ + 1);
  - a state, `adopted`, `provisional`, `to_verify` or `not_covered`,
    with its reason. A level the reference cannot settle is answered
    with its state, never an exception, and a pair printed equal is
    flagged as one no splitting can be read from, not a splitting of
    zero.
  - **What the value is.** The difference of the two binding energies
    Trzhaskovskaya & Yarzhemsky 2018 and 2019 print for the level, each
    to 0.1 eV, so it can be 0.1 eV off from rounding alone. Both papers
    take the energies from Kibédi et al. 2008, which was not read for
    this package: whether an entry is measured, and whether it is a
    free-atom or a solid-state energy, is not established.
  - **It is not a fit constraint, and the fitters do not read it.**
    `get_so_info`, `AutoFitter` and the templates keep their in-code
    splittings, and no fit result changes. The two differ for 41 of the
    45 in-code levels the reference has a value for, by up to 0.15 eV
    where the reference entry is `provisional` (Ge 3d: 0.55 in the
    fitters, 0.7 in the reference) and by up to 6.7 eV where it is
    `to_verify` (Hf 4d: 16.8 and 10.1).
  - The new bundled table `spin_orbit.json` holds 579 levels of 99
    elements: 259 `provisional` (another bundled value supports the
    splitting and none contradicts it; for 33 that value is or includes
    the in-code one, which has no recorded source), 233 `to_verify` (the eight
    negative pairs, nine printed equal, 164 where another bundled value
    or the in-code value disagrees beyond tolerance, 44 with no other
    value to compare with, eight compared only with values too coarse
    to support them), 87 `not_covered`, none `adopted`. Seven doublets lie across 1.5 keV,
    where the two papers divide, and take one member from each. It is
    built by `python -m toyomacro.data._spin_orbit_build` from tables
    already bundled, and a test compares the file with a fresh build.
    Provenance and the rules: `docs/DATA_SOURCES.md`, *The spin-orbit
    reference*.
  - `BindingEnergy.spin_orbit_levels()` lists the levels it carries.
- **`CrossSection.get_spin_orbit_intensity_ratio(element, subshell,
  photon_energy, table=...)`**: σ(j−)/σ(j+) with both components read
  by `lookup_with_status` at the same photon energy (on
  `trzhaskovskaya`, each line at its own E + Eb), returned as a
  `SpinOrbitIntensityRatio` with both lookups. `None`, with the status
  that stopped it, when either component has no positive value; always
  `None` on Yeh–Lindau, which has no j-resolved lines. A theoretical
  cross-section ratio does not guarantee the measured peak-area ratio;
  the difference is often inconspicuous in a wide scan and can become
  visible in a narrow scan. Instrument, emission angle, polarization
  and the occupancy of an open subshell (Trzhaskovskaya values are for
  completely filled subshells) are outside it.

### Changed

- **`ensure_h5` converts a PEAK `.h5` instead of returning it.** Any
  `.h5` / `.hdf5` path used to be returned as it was, on the assumption
  that it was already a Toyomacro file; a PEAK spectrum file then failed
  later for want of `specdata`. Other HDF5 files are still returned
  untouched.
- **The importer refuses to write over a PEAK measurement file.** An
  output of any format could take the name of one, since both end in
  `.h5` (`Si2p_0001.ibw` writes `Si2p_0001.h5`, the name PEAK gave the
  measurement itself). `import_file` now raises `ValueError` before
  writing if an output path, or its `_compressed` copy, is the input, a
  PEAK file, a file converted from one, a link to any of these, or an
  HDF5 file that is not empty and cannot be opened. Give another output
  directory in that case. An existing output that is damaged used to be
  replaced and now has to be removed first. `ensure_h5` does not take a
  PEAK file or a file converted from one for an earlier output of
  another format, as far as it can open them to tell; a file that cannot
  be opened is still returned by its name and time. If such a file holds
  the output name of one region of a multi-region input, `ensure_h5`
  warns with every call (`RegionImportWarning`), not only the first, and
  says how to import that region alone. Otherwise the formats read
  before keep their rules: a new import replaces the earlier output, and
  `ensure_h5` reuses by name and modification time.
- **`toyomacro convert` does not write over a PEAK measurement file in
  its output folder.** `convert A -o B` used to replace a file of the
  same name in `B` whatever it was. A PEAK file there, and a file that
  cannot be opened as HDF5 (in use, damaged, or not HDF5), is now
  refused and reported; the other files are converted, and a closing
  line counts what was not. `--dry-run` lists the refusals. The exit
  status is still 0.
- **MCP `fit_spectrum_file` reads a PEAK `.h5`**, as every caller of
  `create_reader` now does. Where the file states `au`, the intensity
  is in arbitrary units, not counts.
- **`toyomacro convert` leaves PEAK measurement files out** and says so,
  instead of rewriting them and counting them as converted.
- The importer takes the detector role from the dimension beside
  `"energy"` in `dimension_roles`, not from its second entry, so a
  reader may state the roles in the file's own dimension order. The
  existing readers put energy first and are unaffected.
- **MCP `lookup_binding_energy`**: `spin_orbit_split_eV` is now the
  reference value, given only for a `provisional` entry, and `null`
  otherwise. Of the 888 levels the tool answers:
  - 396 s levels: `0.0` → `null`;
  - 219 keep a value, 194 of them a different one (Si 2p 1.0 → 0.6)
    and 25 the same;
  - 39 gain a value where `0.0` was returned (Mg 2p 0.2; Np 4p 241.7);
  - 128 lose their value: 106 `to_verify` (Ti 2p, was 6.0) and 22
    `not_covered` (Lu 2p, was 1105.0);
  - 86 go from `0.0` to `null`: 65 `to_verify` (Ga 3d) and 21
    `not_covered`;
  - 20 were `null` and stay `null`.

  A new `spin_orbit` object carries the whole entry: the raw value with
  its sign (Zn 3d −0.1), both binding energies, source, state and
  reason; it is `null` for a label the reference cannot read (`'2p3'`).
  The tool still answers only levels it has a binding energy for, so 87
  of the 579 reference levels are reachable through `get_spin_orbit`
  only. The value is approximate and is not what the fitters hold a
  doublet at.

### Fixed

- **Intensities that are not whole numbers are no longer cut off by
  `"full"` compression.** Spectra within 0–65535 were converted to
  `uint16` without a look at their fractions, so 0.7 became 0 and an
  image normalised to 0–1 became almost all zeros; `import_file`
  compresses by default. Such spectra now stay in `specdata` as float32,
  as spectra outside the range already did
  (`compress_h5_file_streaming` and `voigtfit.h5io.compress_h5_file`).
  Whole-number spectra are stored as before. Spectra holding NaN, which
  used to stop `compress_h5_file_streaming` with an error, stay float32
  too; its result's `reason` is `"not_integer"`. Files already compressed cannot
  be restored; the uncompressed file beside them still holds the values.
- **`docs/API.md`, `docs/DATA_SOURCES.md` and three docstrings said the
  2019 Trzhaskovskaya table covers hν = 2–18 keV.** It has a grid per
  element, eleven photon energies each, from 2–12 keV for the lowest to
  9–30 keV for the highest, as the paper prints them. No value changed.
- **A streaming fit of a compressed file into a new file no longer keeps
  the fit of its input beside its own** (`write_mode` `"new_file"` and
  `"temp_then_move"`). The output was given a copy of the input's
  `fitpara_compressed` next to the new `fitpara`, so a reader of the
  compressed form found the old values.

### Known issues

- **PEAK's `.ibw` export labels its energy axis kinetic** even when it
  is binding energy: the wave note PEAK writes is not parsed, so such a
  file is read for its array and axes only. Import the `.h5` of the
  same measurement instead. A PEAK file that states `au` has an
  intensity in arbitrary units, so the composition uncertainty and the
  identifiability numbers are withheld for it. The reader was written against files of root
  `version` 5, and an Angular-mode file has not been examined.
- **An in-place streaming fit of a compressed file still leaves the old
  `fitpara_compressed` beside the new `fitpara`** (`write_mode`
  `"inplace"`), and the two readers of a result disagree on which to
  take. The fix above covers `"new_file"` and `"temp_then_move"` only.
- **What is protected from being written over is a PEAK measurement
  file and a file that cannot be opened as HDF5.** `toyomacro convert`
  and the importer still replace any other HDF5 file at an output name,
  and an import of another format that fails while writing has already
  emptied its earlier output.
- **`binding_energy.json` stores one value for both members of 125 of
  its 472 doublets**, so `BindingEnergy.get_spin_orbit_split` returns
  0.0 for them. For Np–Fm 4p the 2018 and 2019 Trzhaskovskaya papers
  print members 242–363 eV apart. The table is not corrected in this
  change; `get_spin_orbit` reads those levels from the papers' tables.
- **The in-code splitting `"Ti3d"` (6.1 eV)** is held for a level of
  which the 2018 paper prints one member only. Unchanged here.
- **The spin-orbit reference rests on a compilation that was not
  read.** Whether an entry is measured, and whether it is a free-atom
  or a solid-state energy, is not established; no entry is `adopted`,
  and no value was compared with an independent measurement. Of the 259
  `provisional` entries, 33 are supported by, or partly by, the
  fitters' in-code values, which have no recorded source.
- **Unchanged from v0.7.0:**
  - The identifiability diagnostics: the modes, the estimate and the
    profile are checked in few configurations, and the modes'
    directions depend on the reference scales, which are a convention;
    the profile's Δ is the lowest deviance found from the registered
    starts, not a certified minimum, points are reported "not obtained"
    where the Fisher matrix in the free coordinates is singular to
    rounding, and the branch a profile follows can differ between
    platforms (CI asserts only that each grid point produced an entry);
    `identifiability_from_exact_k` cannot tell a wrong energy axis; a
    mode can lose digits near a singular design; the Shirley step's
    dependence on the peak parameters is not differentiated, no
    boundary correction is applied near a bound, and the
    Doniach–Šunjić asymmetry is not covered.
  - The composition uncertainty's calibration was shown on registered
    synthetic conditions only. At r = 0.08 with a Shirley background
    two of four registered configurations did not pass, and the
    Shirley iteration's convergence was not evaluated.
  - `fit_fermi_edge`'s errors assume independent channels.
  - The VAMAS reader's legacy fixed-line layout is unverified.
  - Cross-section tables: Trzhaskovskaya's values are for completely
    filled subshells, so `lookup()` overstates a component of an open
    subshell by (2j+1)/N_j. Lines `BindingEnergy` lacks still get no
    threshold (147 Yeh–Lindau, 286 Scofield and 190 Trzhaskovskaya
    lines); the table's own printed energy is recorded
    (`printed_binding_energy_eV`) but not used as one. Yeh–Lindau Cu 3d
    at 8047.8 eV is withheld as a suspected misprint, so the line has
    no value above 1486.6 eV; use Scofield there.

## [0.7.0] - 2026-10-25

Archived on Zenodo:
[10.5281/zenodo.23643238](https://doi.org/10.5281/zenodo.23643238).

### Added

- **`identifiability_modes` (experimental): which combinations of peak
  parameters a spectrum determines worst.** `assess_identifiability`
  bounds each parameter on its own. This returns the least determined
  *directions* of the peak parameters, softest first: the peak block of
  the inverse Poisson Fisher matrix, with every estimated background
  term profiled out, divided by the same reference scales as the labels
  (|A|, FWHM, FWHM²/(8 ln 2), FWHM).
  - **What each mode reports.**
    - The relative bound along the direction, with a label.
    - The direction as named weights.
    - How the background follows when the peaks move one SD along it.
    - The change in the expected spectrum that move makes. Its
      whitened norm is 1 in exact arithmetic: a one-SD move is one unit
      of counting noise. A departure from 1 measures the mode's numerical
      error, and a mode rounding leaves without a positive bound is
      `not_resolved`.
    - The share of each parameter's bound that lies along it.
  - **Null directions are kept apart** from weak ones. There is a null
    mode exactly when some peak parameter is labelled `rank_deficient`.
  - **The directions depend on the reference scales, which are a
    convention.** The null space and the size of the signatures do not.
  - These are **bounds computed from a model, not confidence intervals
    and not statements about a fit**. The modes are a diagnostic, not a
    set of weights for a downstream fit.
  - The lineshape-independent core is in `toyomacro._identifiability`.
  - Example `11_identifiability_modes.py` draws the signatures.
  - The design and the checks were registered before the code: design
    record §9. The Monte Carlo check of the bound along the modes is in
    `tests/test_identifiability_mc.py`, and its result is in §9.8.
    In one single-peak configuration, the replica spread along the three
    softest modes is 0.985–1.002 of the bound. The check ran before the
    computing route was changed to the labels' own decomposition; in
    that configuration the two routes' modes agree to 4×10⁻¹⁵.

- **`mode_profile` (experimental): the Poisson deviance along a mode,
  against the Fisher prediction.**
  - For a single peak, it takes the expected counts at the stated
    parameters and moves along the softest mode, or another one, in
    steps of its SD bound. At each step it minimises the deviance over
    everything else, with the Gaussian variance and γ held at or above
    their bounds.
  - It reports the profile on a grid (`PROFILE_GRID` by default, t =
    −3…3 in steps of 0.1), its values at ±1 and ±2 and the crossings
    of 1. Fisher's quadratic predicts t² and 1.
  - It also reports where a width bound becomes active, and where a side
    stops because the amplitude reached zero or below, or both widths
    reached zero.
  - Two routes solve every point: active sets with Fisher scoring, and
    SLSQP. Both are held to one KKT test. A disagreement is flagged,
    never resolved.
  - It is a property of the model, not the coverage of any interval,
    and no boundary correction is applied.
  - Design record §9.4 registered the definitions before the code. §9.8
    records the three registered configurations.
    - In the well-determined one, Δ(±1) is within 0.4 % of 1 and the
      crossings are within 0.2 % of 1.
    - At the registered counts the narrow window meets a width bound
      within 0.3–0.5 SD on either side; Δ(+1) is 42 and Δ(−1) 1.0×10⁴.
    - At 100 times the counts, Δ(+1) is 1.13 and Δ(−1) 0.90.
    - Everywhere, Δ is the lowest deviance found from the registered
      starts, not a certified global minimum.

- **`identifiability_at_estimate` and `identifiability_from_exact_k`
  (experimental): the labels and the modes at a fit's result.**
  - The result is a plug-in at a noisy estimate, not a confidence
    interval and not a statement about that fit's error.
  - The fitters in this package that produce such estimates are least
    squares. If they are unbiased and the model is correct, their
    variance is at least the bound at the true parameters.
  - **`intensity` is required**, in the readers' vocabulary
    (`INTENSITY_SEMANTICS`). Anything but `raw_counts` returns a
    withheld report: the reason, and no numbers. Nothing in a fit result
    records whether amplitudes are in counts.
  - **The generic entry** evaluates every peak parameter free.
  - **The `exact_k` adapter** evaluates the sub-model that fit used —
    one shared σ, fixed γ, fixed doublet splitting and ratio — through
    the Jacobian times the matrix of the ties.
    - It withholds for a plug-in or unrecorded background, a candidate
      that did not converge, a non-positive amplitude, an estimate at a
      bound, missing or non-finite background coefficients, or a
      non-positive mean.
    - It also flags a shared variance within the boundary margin of the
      fit's own `sigma_bounds`.
  - Covered by deterministic tests only. The sub-model's Jacobian is
    checked against finite differences of the tied model; there is no
    Monte Carlo check of its own.

- **`ComponentLookup.printed_binding_energy_eV`.** Each component of
  `lookup_with_status()` now carries the binding energy the table itself
  prints for the line: every Yeh–Lindau and Trzhaskovskaya line, and 71
  Scofield lines that `BindingEnergy` lacks among Np–Fm and Pm. The
  Scofield values are the subshell energies UCRL-51326 prints per
  element, read from the scanned report (pp. 166, 319–361). Each core
  line's first cell lies at 1.0070 times the reading, or at a round grid
  energy between the two. The MCP tool reports the field per component.
  It is never used as a threshold. These are calculated (Scofield,
  Yeh–Lindau) or experimental free-atom (Trzhaskovskaya) energies that
  can lie above a solid's edge: for Th, Pa and U Scofield's 2p1/2 edge
  sits 89–99 eV above `BindingEnergy`. Treating "below it" as a known
  zero would drop an open component. Where `BindingEnergy` has no value
  there is still no threshold. No lookup value or status changes;
  compared over every output of the three tables.

### Changed

- **`WidthAssessment` gains `gamma_relative_sd` and
  `near_boundary_gamma`, and `scan_identifiability` gains a
  `near_boundary_gamma` array.** γ = 0 is a boundary just as the
  variance floor is. γ is judged against the FWHM, so a nearly Gaussian
  peak could read `identified` while sd(γ)/γ was 0.58, with no flag. The
  two new numbers are sd(γ)/γ and γ < `boundary_sd`·sd(γ), the same pair
  the Gaussian side already had. `near_boundary` keeps its meaning
  (the variance).
  - No existing value changes. The dataclass's fields, repr and
    `to_dict` keys do, an additive exception recorded in the design
    record (§9.2).

- **Benchmark records from a host without a load average (Windows) are
  graded.** `bench_platform`'s quiet verdict used every load average and
  left Windows records `unknown`, so `summarize_records` never used them
  for a headline figure and the wait between `--runs` children returned
  at once. Such a host is now graded by whole-machine CPU utilisation
  over the sampling window (below 25 %, a convention like the load one
  and a weaker signal), named in `quiet_convention`; a busy start cites
  that figure. The CPU name on Windows is read from the registry's
  `ProcessorNameString` instead of the CPUID family string, which
  changes the host label of a new Windows record. Records already
  committed are not regraded. A `null` thermal or steal field is
  documented as "not measurable here". The schema version stays 3:
  hosts with a load average are graded as before.
- **Yeh–Lindau Cu 3d at 8047.8 eV is withheld as a suspected source
  misprint.** Table I (p. 8) prints `.32E-3` Mb. Along the 3d row it
  falls 38-fold from 1486.6 eV, against about 300-fold for Ni and
  2,600-fold for Zn, and it is 30x Scofield where Ni is 3.0x and Zn
  0.31x. The bundled file keeps the printed value; `lookup()` treats the
  cell as absent and does not extrapolate the line across it. So
  `lookup('Cu', '3d', hv, table='yeh_lindau')` returns `None` with status
  `outside_range_above` for every hv above 1486.6 eV, where it returned
  0.00032 at 8047.8 eV, about 0.001 at 4 keV and power-law values above.
  Use Scofield there. Below, the default PCHIP interpolation moves
  between 1253.6 and 1486.6 eV only, by up to +1.8 % (the withheld cell
  set the end slope); the tabulated cells are unchanged. Against
  Scofield's shape over that interval the change is mixed: closer above
  about 1345 eV, slightly further below, by under 0.6 %. The legacy
  `polyfit` interpolation fits every cell at once, so it moves over the
  whole line, from −16 % at 1486.6 eV to +14 % near 450 eV; its rms
  residual against the line's 14 remaining printed cells falls from
  0.055 to 0.040 decades. New: `CrossSection.withheld_cells(table)` lists withheld
  cells with the printed value and the evidence; `to_dict()` shows the
  cell as `None` and marks the line with `withheld_eV`. Compared over
  every element, line, j label, energy (all grid cells up to 30 keV,
  midpoints, a dense 5 eV–15 keV grid) and both interpolations of all three tables:
  57 million outputs, of which only Yeh–Lindau Cu 3d differs.

### Fixed

- **MCP `calculate_sensitivity` returns its JSON error when the photon
  energy equals the binding energy.** The cross-section's threshold gate
  is hν < BE, so at hν == BE the table could answer while the kinetic
  energy was 0, and `IMFP.tpp2m`'s `ValueError` escaped the tool instead
  of the error object it returns for other refusals. The sweep covered
  every element and label `BindingEnergy` resolves, on all three tables
  (55,743 calls; duplicate photon energies kept, energies ≤ 0 skipped). hν was set at
  the binding energy, at 0.001, 0.5, 1, 2 and 10 eV below it, and at
  each shallower level's binding energy. The
  tool raised in 114 calls, all at hν == BE: 73 on Scofield and 41 on
  Yeh–Lindau. Trzhaskovskaya no longer reached it, because it is read at
  hν = E + Eb (below) and has no value at E = 0. It now returns an error
  carrying the binding energy, the
  kinetic energy and the cross-section status and components, whenever
  the kinetic energy is not finite and positive (a NaN or infinite photon
  energy raised the same way). hν < BE did not raise in that sweep (the
  threshold gate refused it first); the tool's own check now covers that
  case too. Above the binding energy no output changes: 8,166 calls at Al
  Kα and Ga Kα are identical before and after.

- **Five Trzhaskovskaya corrections against the printed tables: one cell
  corrected and four missing lines added.** An
  audit read the bundled table against ADNDT 77, 82 and 92 cell by cell.
  All 11,160 cells at 100–5000 eV and all 1,240 binding energies agreed,
  and 1,148 of 1,149 cells at 10 keV. The exception: Eu 5p3/2 at 10 keV
  was stored as 0.01133 kb where ADNDT 92 Table 2 (p. 299) prints 0.1133.
  Under PCHIP (the default) Eu 5p3/2 falls by up to 2 % at 4.0–5.0 keV
  and rises above, ×3.3 at 8047.8 eV, where its ratio to Scofield goes
  from 0.30 to 0.99. Under `polyfit` the whole line moves, by up to −21 %
  near 1.8 keV and ×4.2 at 8047.8 eV (ratio to Scofield 0.24 to 1.00);
  every move is toward Scofield. Four lines ADNDT 82
  prints were missing: Er, Tm and Yb 3p3/2 and Os 3d5/2 (pp. 275–283;
  10 keV from ADNDT 92 pp. 300–301). They are the shallower member of a
  deep doublet whose deeper member ADNDT 82 omits, because it prints
  only subshells bound by less than 2000 eV. So 42 subshells are now
  half-listed, 38 of them open valence shells as before (the cut-off is
  stated in ADNDT 82's abstract, p. 257). Under PCHIP the new lines agree
  with Scofield to 1–6 % at 3–9 keV. Compared over every output of
  the three tables: Yeh–Lindau and Scofield are byte-identical, and on
  Trzhaskovskaya only Eu 5p (and 5p3/2) changes besides the added lines.

- **Trzhaskovskaya cross-sections are read at the line's kinetic
  energy.** ADNDT 77 (2001) and 82 (2002) tabulate σ at nine
  photoelectron energies E = 100–5000 eV, and the 10 keV column (ADNDT
  92 (2006), Table 2) is also at E; up to v0.6.0 that grid was read as
  photon energy. Each line is now read at hν = E + Eb, with the Eb the
  table prints for that subshell, so every Trzhaskovskaya value changes.
  At the usual lab and HAXPES lines every j component rises, because it
  is now read at a lower kinetic energy: median +16 % at 1486.6 eV, +12 %
  at 2984.3 eV, +5 % at 9251.7 eV. Deep levels near threshold rise most,
  up to 6.8x (Xe 2p3/2 at 4885 eV). Of 5.0 million compared outputs,
  48,950 that were `tabulated` below a line's first kinetic energy, and
  434 that were extrapolated, now return no value (`outside_range_below`),
  e.g. Au 4f at 150 eV; 77,081 that were extrapolated are now inside the
  range. Values fall mainly where a line is extrapolated above its last
  cell; of outputs tabulated before and after, 2,161 fall, 4d near
  threshold most (Mo–Te and the lanthanides; Yb 4d3/2 at 300 eV to
  0.76x), then actinide 5f. The direction is right against
  an independent table: on closed core s, p and d subshells at the usual
  lines, Trzhaskovskaya (kb) and Scofield (Mb) now differ by a median
  1.9 % (3,682 points), and by 1.4–3.4 % in every band of Eb/hν; read as
  photon energy they differed by 31 %, rising from 9 % to 92 % with
  Eb/hν. Yeh–Lindau and Scofield outputs are unchanged (compared over
  every element, line, j label and energy of the three tables, both
  interpolations). The shipped file is unchanged: the per-line axis is
  built on load. `to_dict('trzhaskovskaya')` now has
  `photoelectron_energies` and a `photon_energies` list per line instead
  of one shared `photon_energies`, `get_available_photon_energies(
  'trzhaskovskaya')` raises instead of returning kinetic energies, and
  the MCP tool's `cross_section_table_range_eV` is null for that table.
  These are changes to Supported behaviour as well as fixes.
- **The Trzhaskovskaya unit is confirmed as kb**, read from the tables'
  own explanation ("in kb (=10⁻²¹ cm²)", ADNDT 77 p. 106, 82 p. 260, 92
  p. 252); `unit_info()` reported it as inferred. The same text says the
  values are for **completely filled subshells**: for an open subshell
  the source divides by 2j+1 and multiplies by the occupation number.
  `lookup()` does not apply that factor, so a component holding N_j
  electrons of an open valence subshell on this table is overstated by
  (2j+1)/N_j (H 1s and Cu 4s by 2). `unit_info()` now carries this as
  its note, and the documents no longer say occupancy is never a
  missing factor.

- **Co 3p binding energy: 3p3/2 is 59 eV, not 60.** The bundled table
  follows the X-ray Data Booklet, which lists Co 3p1/2 = 58.9 and
  3p3/2 = 59.9 eV — the only pair in the table with the j = 3/2 member
  bound more deeply. Its source, Fuggle & Mårtensson (1980), prints one
  unresolved Co 3p level (58.8 and 59.0 eV from two instruments), as it
  does for Mn and Fe, which the Booklet lists with one value under both
  columns; Bearden & Burr (1967) also give one level (59.5 eV). Both
  members are now 59 eV. Old against new over every element and label
  of the table (4,260,003 outputs of `BindingEnergy` and the
  cross-section thresholds over 10–200 eV and the usual lines, which
  bracket the change, and 73,480 of the MCP tools): only Co 3p changes.
  `BindingEnergy.lookup("Co", "3p")` and `"3p3/2"` give 59 instead of
  60 and the spin-orbit split 0 instead of 1. Between 59 and 60 eV, Co
  3p3/2 (Scofield and Trzhaskovskaya) and bare 3p on Yeh–Lindau are no longer a known
  zero (`below_threshold`) but outside the range — no value by default,
  an extrapolated one with `extrapolate_below=True`; bare 3p on
  Scofield and Trzhaskovskaya was already outside the range there, and
  its extrapolated value now includes 3p3/2. The MCP
  `calculate_sensitivity` takes the kinetic energy one eV higher for Co
  3p at every photon energy: the sensitivity moves by +0.06 % at
  1486.6 eV and by +19.6 % at 80 eV (Yeh–Lindau, SiO₂ matrix), where
  the IMFP is steep. Against the cited source the value is exact
  (itself a clean-metal measurement); Bearden & Burr's 59.5 is
  equidistant from 59 and 60; two NIST SRD 20 entries for Co metal 3p
  (59.70, Strydom & Strydom 1989; 60.20, Mandale et al. 1984) lie
  closer to the old 60.

### Known issues

- **The new identifiability diagnostics are checked in few
  configurations.**
  - A Monte Carlo check covers the bound along the modes in one
    single-peak configuration (design record §9.8).
  - The profile is recorded in three configurations, and judged in none.
  - The estimate entries have deterministic tests only.
  - The modes' directions depend on the reference scales, which are a
    convention.
- **The profile's Δ is the lowest deviance found from the registered
  starts.** It is not a certified global minimum, and the two routes
  agreeing is not evidence of one. Where the Fisher matrix in the free
  coordinates is singular to rounding, points are reported as "not
  obtained".
- **Where a profile has several branches, which one it follows can
  differ between platforms.** In a development configuration, CI's
  Windows runners stopped at a zero amplitude where macOS held γ at 0.
  The registered profiles in §9.8 are the macOS run's. CI re-runs them on
  every job, but asserts only that each grid point produced an entry.
- **`identifiability_from_exact_k` cannot tell a wrong energy axis.** It
  checks only that the axis has the fit's length and contains the fitted
  centers; another axis that passes both checks is accepted.
- **A mode can lose digits** at the stiff end of a near-singular design,
  in every mode of a design singular to within rounding, and where the
  background is itself nearly singular. `whitened_norm` departing from
  1 measures by how much.
- **Unchanged in the identifiability diagnostics:** the Shirley step's
  own dependence on the peak parameters is not differentiated, so its
  coupling to the widths is under-counted. No boundary (chi-bar)
  correction is applied near a bound, and the Doniach–Šunjić asymmetry
  is not covered.
- **Unchanged from v0.6.0:**
  - The composition uncertainty's calibration was shown on registered
    synthetic conditions only.
  - At r = 0.08 with a Shirley background two of four registered
    configurations did not pass, and the Shirley iteration's
    convergence was not evaluated.
  - `fit_fermi_edge`'s errors assume independent channels.
  - The VAMAS reader's legacy fixed-line layout is unverified.
- **Cross-section tables:**
  - Trzhaskovskaya's values are for completely filled subshells, so
    `lookup()` overstates a component of an open subshell by (2j+1)/N_j.
  - Lines `BindingEnergy` lacks still get no threshold: 147 Yeh–Lindau,
    286 Scofield and 190 Trzhaskovskaya lines. The table's own printed
    energy is now recorded (`printed_binding_energy_eV`) but not used as
    one.
  - Yeh–Lindau Cu 3d at 8047.8 eV is withheld as a suspected misprint,
    so the line has no value above 1486.6 eV. The correct cell is
    unknown; use Scofield there.
- **No longer known issues:**
  - Trzhaskovskaya is read on its photoelectron-energy axis.
  - Co 3p is no longer stored with the j = 3/2 member bound more deeply:
    both members are 59 eV.

## [0.6.0] - 2026-10-21

Archived on Zenodo:
[10.5281/zenodo.23553166](https://doi.org/10.5281/zenodo.23553166).

### Added

- **`composition_uncertainty(lines, conditions, declared=...)`,
  `DeclaredSpectrum` and `DeclaredLine` (Experimental).** The statistical standard
  uncertainty of a composition is returned again — admitted not by
  anything the data set shows, but by a declaration fixed before the
  data set was looked at: the expected counts per line (base included),
  the analysis conditions, their provenance (`planning_model` or
  `other_measurement`; anything derived from the data set itself is
  refused) and the named assumptions (`channel_independence`,
  `no_prior_correction`, `transfer`; `more_counts_extrapolation` when it
  applies). The declaration's predicted relative area noise, computed
  with the same bootstrap from one fixed seed, must be at or below the
  background's threshold: 0.02 for a linear background, 0.01 for
  Shirley, from the third pre-registered validation (design record
  §8–9: 40 synthetic conditions, M = 2,000 data sets × B = 1,000
  replicates each; 38 pass, and the two that did not, both at r = 0.08
  with Shirley, set the Shirley threshold). The result keeps `status` (`evaluated`,
  `withheld` with the reason, `not_evaluated`) apart from
  `applicability`, which is always `assumed` from the public function:
  the registered calibration transfers to a real data set only under
  the named assumptions, and the result lists what in the case differs
  from the registered values (matrix, photon energy, window, channel
  width, lines, exposure) and what is assumed only (peak shapes,
  background shape, relative intensities). B = 1,000 on both sides,
  fixed keys, no `n_boot`, no seed, no retry. The publication design is
  §10 of the design record.

### Changed

- `composition()`'s `not_evaluated` note on the statistical uncertainty
  says it is not computed in that call and names
  `composition_uncertainty`; the AI-agent user guide's section on
  reading a result describes the declaration, what was and was not
  validated, the observed sensitivity to a wrong declaration (a true
  relative noise of up to about three times the threshold), detector
  correlation and what the sensitivity factor leaves out.

### Removed

- The private `_composition_uncertainty` of v0.5.x, which admitted a
  data set by its own bootstrap's relative noise when given a scope —
  the rule the second validation rejected. Not renamed: replaced.

### Known issues

- **The statistical uncertainty's calibration was shown on registered
  synthetic conditions only.** On a real data set `composition_uncertainty`
  returns it under the user's named assumptions (`applicability` is
  always `assumed`): channel independence (one real detector showed a
  +0.16 adjacent-channel correlation, under which it is too small), no
  prior correction of the stored counts, and the transfer of the
  registered calibration to the case's matrix, photon energy, window,
  channel width, lines, shapes and exposure. The declaration's errors
  tried are nine amplitude points; between them, and for a true relative
  noise between two and four times the threshold, nothing was shown.
- **At r = 0.08 with a Shirley background** two of the four registered
  configurations did not pass (R_S 1.19 with 7 % of the data sets
  withheld; one undecided with a 0.15 % rate), which is why the Shirley
  threshold is 0.01 and the linear one 0.02. The mechanism named in the
  design record (resampling about the observed counts) is consistent
  with it; its cause was not isolated. The convergence of the Shirley
  iteration itself was not evaluated in any round: a replicate counts
  as refused only when `composition()` refuses it, so zero refusals do
  not mean the iteration converged (design record §8).
- **Unchanged from v0.5.0:** Yeh–Lindau Cu 3d at 8047.8 eV is still the
  suspected misprint recorded in v0.3.1; `fit_fermi_edge`'s errors still
  assume independent channels; on Trzhaskovskaya the `lookup()` range is
  judged on the axis the table is interpolated on, `BindingEnergy` gives
  no threshold for a part of each table's lines, and Co 3p1/2 and 3p3/2
  are stored in reverse order; the VAMAS reader's legacy fixed-line
  layout is unverified.

## [0.5.1] - 2026-10-15

Archived on Zenodo:
[10.5281/zenodo.23387368](https://doi.org/10.5281/zenodo.23387368).

### Changed

- README: the MCP section shows a client configuration with an absolute
  interpreter path, for clients that do not see `uv` on `PATH` (a
  standalone `uv` on Windows), and says relative paths resolve against
  the server's working directory. The development commands install
  `--extra dev --extra mcp`, as CI does; CONTRIBUTING matches. A
  no-clone install route pinned to the release tag, the clone step
  before the uv commands, and examples 09 and 10 described (#53).
- `calculate_sensitivity` states that `compound` defaults to SiO2 and
  that the sensitivity depends on it; `fit_spectrum_file` says a
  relative path resolves against the server's working directory.

### Fixed

- **MCP server: imports done before the first request.** A first-call
  hang was reported on Windows: the first tool call returned only after
  the client sent another message. The tools import their modules
  lazily, and that first import ran while the stdio transport held a
  pending read on stdin. `python -m toyomacro.mcp_server` now imports,
  before it starts, the modules the tools and the library code they
  call import lazily, and selects matplotlib's Agg backend; the first
  figure save still loads the Agg backend module and PIL's image
  plugins. Importing `toyomacro.mcp_server` as a module stays cheap;
  the server answers `initialize` only after those imports (seconds).
  Reproduced on Windows 11 (Python 3.12, mcp 1.28): on v0.5.0 the first
  `tools/call` over stdio stayed silent for 60 s and returned within
  three seconds of a `ping`; with this change it returned at once, in
  two runs of each. The macOS `vm_stat` calls in the memory probes no
  longer inherit stdin.
- **`python -m toyomacro.guides` writes UTF-8 whatever the console or
  redirect encoding.** On a Japanese-locale Windows a redirect
  (`> guide.txt`) is encoded as cp932, which has no em dash, and the
  command stopped with `UnicodeEncodeError`. The text is unchanged.
- **Example 10 and `voigtfit.cli benchmark` print only characters cp932
  and cp1252 both encode** (an em dash and `χ²`, now `-` and `chi2`).
  CI runs the examples, example 10 among them, and a small
  `voigtfit.cli benchmark` with `PYTHONIOENCODING` set to cp932 on
  Linux and macOS and cp1252 on Windows.
- **`uv run pytest` without the `mcp` extra runs the suite** instead of
  stopping at collection: `tests/test_cross_section_status.py` imported
  the MCP server at module level. Its two MCP tests now skip without
  `mcp`; the other tests in the file run.
- A Dict3D cache test failed when little memory was free: the
  module-level cache sizes itself from free memory at import (one entry
  below about 7.5 GB). The cache tests now use their own cache of stated
  size, and the CI skip on that test is removed.

### Known issues

Those recorded under [0.5.0] stand unchanged; nothing in this patch
touches them.

## [0.5.0] - 2026-10-08

Archived on Zenodo:
[10.5281/zenodo.23239556](https://doi.org/10.5281/zenodo.23239556).

### Added

- **`CrossSection.lookup_with_status()` says where a cross-section came
  from.** Same arguments and numbers as `lookup()` (except that a known
  zero is 0.0 where `lookup()` returns None), returned as a
  `CrossSectionLookup` (exported from `toyomacro.data` with
  `ComponentLookup`): the value, a summary status, and for every j
  component its status — `tabulated`, `extrapolated_above`,
  `outside_range_above`, `outside_range_below`, `below_threshold`,
  `unoccupied`, `not_in_table` — the method that produced it, its valid
  range and the threshold applied. The range is each line's own valid
  cells, not the table's energy grid. `docs/API.md` §5 has the table.
- **`extrapolate_below=True` on `lookup()` and `get_rsf()`** restores,
  for that call only, the power law below a line's first cell that
  v0.4.0 returned.
- **`RawSpectrumData.corresponding_variables`** holds every ordinate
  series a file stores for a spectrum, as `CorrespondingVariable`
  (label and unit as written, values aligned with the energy axis); the
  first is the one in `specdata`. VAMAS files exported by CasaXPS carry a
  `Transmission` series here.
- **`SpectrumMetadata` records analyzer transmission as four separate
  facts** — `transmission_applied` (`applied` / `not_applied` /
  `unknown`), `transmission_curve` (`embedded` / `user_supplied` /
  `none`) with `transmission_curve_variable` and
  `transmission_curve_normalisation`, and `transmission_basis` — because
  a curve stored with the data does not say whether the intensity was
  divided by it. Also `signal_mode` and `signal_collection_time`, as
  written in the file.
- **What a file said now survives HDF5 (`/provenance` schema 1.1).**
  - `SpectrumMetadata.field_origins` records, per field, whether a value
    was read from the file, declared by the user or inferred; a field
    without an origin is not a known fact. `lens_mode`, `n_sweeps`,
    `n_slices`, the signal fields and the transmission-curve fields are
    written to `/provenance` only with their origin (`<field>_origin`),
    so a structural default such as `n_sweeps=1` is never stored as a
    measurement, and an absent field reads back as unknown.
    `excitation_energy` and `pass_energy` are the exception: as before
    they are written whenever a reader stated them, origin or not. The
    VAMAS reader records origins (`transmission_curve="none"` beside
    series with other labels is `inferred`); the other readers do not
    yet, so for them these fields stay unwritten as before.
  - `RawSpectrumData.declare(field, value, reason)` sets a fact on the
    user's authority: the origin becomes `user` and a
    `user_declaration` record keeps the previous value and origin.
    Declaring `transmission_applied` sets `transmission_basis="user"`.
    The value is checked first (`DECLARABLE_FIELDS`: positive numbers,
    integer counts, the transmission vocabularies, no `"unknown"`
    placeholder; NumPy scalars are converted, bools rejected), so a
    declaration either stands or changes nothing. Declaring a curve that
    is not embedded clears `transmission_curve_variable`.
  - `import_file(..., data=)` imports a region already read — the way to
    keep a declaration, since the PXT/IBW reader builds a new object on
    every `read()` and `reader=` alone would import without it. Without
    `reader=` the file is not parsed again and `ImportResult.n_regions`
    is None. A `reader=` for a different file than `input_path` is
    refused. Clearing the curve variable records its previous value
    and origin; `transmission_applied="unknown"` cannot be declared,
    nor a curve variable unless the curve is declared embedded.
  - `transmission_applied` and `transmission_basis` are written when not
    unknown; every stored ordinate series (`corresponding_variables`) is
    written under `/provenance/corresponding` as float64 together with
    the energy axis as read from the file, which stays put when the
    importer converts the main axis. `read_provenance` returns them in
    `HDF5Provenance.series` and the new fields.
  - These come back through compression and the streaming writer, and
    through `repack_file`, which no longer downcasts datasets under
    `/provenance` to float32.
  - What is written includes text from the file and the user: series
    labels and units, the signal mode, the curve's label, and
    declaration reasons, besides the region name, format version line
    and input file name that 1.0 already wrote. Comment lines are never
    written.
  - A 1.0 file reads with no origins, no series and transmission
    unknown. `ensure_h5` reuses an existing .h5 newer than its source,
    so a file imported before this version keeps its 1.0 group until it
    is imported again.
  - A v0.4.0 installation reads a 1.1 file without warnings, but: it
    shows the origin-tracked fields without their origin (a declared
    `n_sweeps=8` reads as a bare 8), its `repack_file` downcasts the
    stored series to float32, and rewriting the group drops the
    additions.
  - `StoredSeries`, `ValueOrigin`, `ORIGIN_FIELDS` and
    `DECLARABLE_FIELDS` are exported from `toyomacro.io`;
    `docs/API.md` §8 describes all of this.
- **`RegionImportWarning`**: `ensure_h5` warns, naming the region and
  the error, when a region of a multi-region file fails to import. It
  used to print and go on.
- **`import_file(..., reader=)`** takes an already-parsed reader, which
  `ensure_h5` now passes so that a multi-region file is parsed once
  rather than once per region.

- **`toyomacro.composition` (Experimental): homogeneous-equivalent
  composition from peak areas, with what it rests on.** `composition(lines,
  conditions)` divides each line's background-subtracted window area by
  σ × λ (cross-section from `lookup_with_status`, TPP-2M IMFP in a matrix
  the caller names with its source) and normalises over the declared
  elements. The result keeps the estimate, the statistical uncertainty
  (not evaluated in this version), the assumptions, the extrapolated
  inputs and what was not evaluated apart, and has a status: `refused`
  (no number) when a fact is missing and no assumption is named — the
  declared elements, exposure and its basis for integrated counts, the
  transmission state, the intensity meaning, the matrix and its source,
  a cross-section, a positive net area, a window inside the data that
  contains the line; `conditional` when it rests on a named assumption,
  a subset denominator (recorded with the excluded elements and the
  reason), curves divided out (their common normalisation is not
  checked) or an input outside its tabulated or fitted range;
  `inputs_stated` otherwise, which is not "validated". Transmission is
  divided out only when stated or assumed not applied, never twice.
  Shirley is refused on a non-uniform grid (it weights points, not eV).
  Grid steps may differ by up to 1 %, which a float32 axis (as the HDF5
  cache stores it) stays inside. The expression is the
  homogeneous-sample one ISO 18118 is about (2015 edition, superseded by
  2024) with the intrinsic σ × λ in place of measured sensitivity
  factors; it is not validated against a measured stoichiometry in this
  version. `condition_dependence` recomputes it
  over a table × background grid and reports differences and, for 2 × 2,
  the interaction — not an uncertainty. σ × λ is not a complete AMRSF,
  and instrument RSF tables are not part of this route.

- **The statistical uncertainty of a composition is withheld in this
  version, for a recorded reason.** `composition()` lists it as withheld
  in `not_evaluated`, pointing to the design record. A count-level
  bootstrap — every channel redrawn from Poisson(observed count),
  background, areas and composition recomputed — is implemented
  privately and was tested in two pre-registered validations on
  synthetic spectra (`docs/design/composition-uncertainty.md`, records
  committed). Its standard uncertainty is calibrated in 39 of 40
  scenarios — two backgrounds, peak- and background-dominated spectra,
  three lines, 0.5 eV channels and Ga Kα, up to a relative area noise of
  0.08 — but every rule tried for choosing which data sets to report it
  for (a minimum area, then the data set's own relative area noise)
  miscalibrates the ones it admits: chosen by how clean the data set
  came out, the reported spread no longer matches the spread of the
  estimates it is reported for (here it overstated it — by up to 25 %
  under the second rule).
  The registered rule
  therefore gave no scope, and nothing is published. It would also
  assume independent channels, which one real detector did not have
  (v0.4.0 known issue).

- **`examples/10_composition_ptfe.py`: a v0.5.0 composition answer on
  public data.** On the first F 1s / C 1s pair of the Kratos PTFE file in
  the polymer-degradation dataset (Zenodo 10.5281/zenodo.7074887, CC BY
  4.0; not bundled — `--data`, `TOYOMACRO_VAMAS_POLYMER_ZIP` or
  `--download`, checked by SHA-256; synthetic stand-in offline) it prints
  the homogeneous-equivalent F:C; how far it moves with the cross-section
  table, the background, the band gap and the two assumptions about the
  stored data; the assumptions, windows, exposure basis and matrix source
  it rests on; and the statistical uncertainty, not evaluated because the
  file does not state raw counts. On the real pair reading the intensity
  as a count rate instead of integrated counts moves F by about 4
  percentage points (the two lines' dwell times differ), the transmission
  assumption by about 3, the table by about 1 and the background by 0.2.
  It is not a check against PTFE's stoichiometry.
- **An AI-agent user guide shipped with the package**
  (`toyomacro.guides.read_guide()`, `python -m toyomacro.guides`; a new
  Supported module): what to
  check before an analysis, what to do when a fact is unknown, how to
  report a result without folding it into one "±", and why choosing which
  data sets get an error bar by how clean they came out changes what the
  error bars mean. Written for v0.5.0, linked to that tag; a starting point
  to copy and adapt. `AGENTS.md` now points analysis use to it and says
  its development rules apply when the package or its public documents
  change.

### Changed

- **API.md: an Experimental module may be used by an example.** The
  tier said no documented workflow depends on one; examples/06 and 09
  already did. An example is a demonstration, not a stability promise.

- **Breaking: `CrossSection.lookup()` (and `get_rsf()`) returns None
  below a line's first valid cell.** This is the threshold region, where shape resonances and
  Cooper minima move the cross-section by orders of magnitude and a
  power law through the first cells has no support; v0.4.0 listed it as
  a known issue (Tl 5d at He I, 796 Mb on Yeh–Lindau, whose Table I
  prints it from 40.8 eV at 53 Mb). A line with a single valid cell
  (Yeh–Lindau Lr 4p) now answers only at that cell's energy. Every
  other value is unchanged bit for bit on the same platform (to about
  1e-13 across platforms, as for v0.4.0). Compared with v0.4.0 over every
  element, every stored, bare and j-resolved label, and each table's
  grid plus 19 source energies (2.78 million inputs with PCHIP; every
  7th energy with `"polyfit"`), the two differ only where the new
  status is `outside_range_below` or `outside_range_above`, and
  `extrapolate_below=True` reproduces v0.4.0 everywhere except above
  that single cell. Values that now return None: Yeh–Lindau 308 (+1),
  Scofield 99,724, Trzhaskovskaya 3,139 — the largest withheld being
  Scofield Cm 2p at 10.2 eV, where v0.4.0 returned 3.2 × 10⁷ Mb
  because `BindingEnergy` has no Cm 2p threshold. None of these is a
  move towards a reference value; they are output withheld.
- **Breaking: a doublet sum is refused when one component is out of its
  range.**
  Zn 2p at 1048 eV on Scofield: 2p3/2 is tabulated, 2p1/2 is above its
  1045 eV threshold but below Scofield's first cell for it (1057.9 eV).
  v0.4.0 added a power-law 2p1/2 to it; adding 2p3/2 alone would have
  been an under-count that looks complete. Both now give None (counted
  above).
- **Breaking: the MCP `calculate_sensitivity` judges `cross_section_extrapolated`
  on the requested line, not the table grid**, and reports
  `cross_section_status` and `cross_section_components`. The grid-wide
  test called Tl 5d at 21.2 eV "not extrapolated"; that call is now an
  error naming the state. `cross_section_table_range_eV` is kept for
  reference.

- **Breaking: `VAMASReader` follows the ISO 14976 structure** — regions,
  their indices and names are now the file's ISO blocks. It reads the counts
  that precede comment lines, experimental variables, corresponding
  variables and additional parameters, and keeps empty fields as
  fields. The reader carried over from MATLAB assumed fixed line counts
  and read the comment-line count as the number of regions; all 15 VAMAS
  files of the public polymer dataset (Zenodo 10.5281/zenodo.7074887;
  Thermo K-Alpha and Kratos Axis Ultra data written by CasaXPS) failed in
  their first block, and now read (60 to 753 blocks each). Supported:
  experiment mode NORM, scan mode REGULAR, blocks of technique XPS on a
  kinetic- or binding-energy axis. The file stops with a ValueError when
  its block boundaries can no longer be trusted: another mode, a
  parameter inclusion list, future-upgrade entries, a technique with
  sputtering-ion fields (SIMS, ISS, ...), a count that does not parse or
  that does not fit the variables it interleaves, or lines left over
  after the last block. A block that is read but out of scope, or whose
  values do not parse, is listed in `VAMASReader.skipped_blocks`
  (exported with `SkippedBlock`) with a warning. Error messages do not
  repeat the file's text, which can include paths from comments. Excitation
  energy, pass energy, number of scans, signal mode and collection time
  are read; `1e37`, which CasaXPS writes for a value not known, is read
  as unknown; a two-digit year is not given a century. Intensity
  semantics stay `unknown`, and an embedded transmission curve is
  recorded as `transmission_curve="embedded"` with
  `transmission_applied="unknown"`. Regions are the returned blocks, named
  by their block identifier; `metadata.source_region_index` is the
  block's position in the file. The MCP `fit_spectrum_file` reports both
  as `region_name` and `source_region_index`, since its `region` index
  counts returned blocks. Block identifiers are free text in the file;
  they become the HDF5 `region_name` and part of output file names. The old layout is kept as
  `VAMASReader(path, layout="legacy_fixed")`; no real file for it is
  available to this repository, so it is unverified, and a file it read
  may now read differently or not at all.

### Fixed

- **Breaking (file names): `ensure_h5` gives every region its own file.** Regions were made
  unique by name, but distinct names can produce the same output file
  ("C 1s/3" and "C 1s/6" both normalise to C1s), and the later region
  then overwrote the earlier without a warning; with the new VAMAS block
  names that would have left 2 files for each 132-block Kratos file.
  Names are now made unique by the file they produce. Path separators
  and leading dots in a region or element name become `_` before it is
  part of a file name, so a name read from a file (`../x`, `a/b`) cannot
  place a file outside the output directory. Names with separators now
  give a different file name than before, and distinct names that
  normalise alike ("C 1s", "C1s") now get their own files instead of
  overwriting.
- The v0.4.0 known issue "below a line's first tabulated energy
  `lookup()` extrapolates", on Yeh–Lindau and Scofield. What remains:
  - On Trzhaskovskaya the range is judged on the axis the table is
    interpolated on, a photoelectron-energy grid read as photon energy,
    so the 3,139 withheld values are counted on that axis, and 1,170
    components over its grid and 19 source energies are still
    `tabulated` below the source's first kinetic energy (Au 4f at
    150 eV). The axis itself is the documented caveat of that table.
  - `BindingEnergy` has no value for 147 of 754 Yeh–Lindau lines, 286 of
    1,562 Scofield and 190 of 1,240 Trzhaskovskaya lines — mostly
    valence levels, plus Scofield's deep levels of Np to Fm. No threshold
    applies to them (now visible as `threshold_eV=None`), which matters
    with `extrapolate_below=True`.
  - The threshold still overrides cells the tables print below the
    `BindingEnergy` value (47 on Yeh–Lindau, 73 on Scofield), as in
    v0.4.0, and that source stores Co 3p1/2 and 3p3/2 as 59 and 60 eV,
    the reverse of the usual order (unchanged, to be checked against a
    primary source).

### Known issues

- **Unchanged from v0.4.0:** Yeh–Lindau Cu 3d at 8047.8 eV is still the
  suspected misprint recorded in v0.3.1 (30x Scofield); and
  `fit_fermi_edge`'s errors still assume independent channels, which one
  real detector did not have (+0.16 adjacent-channel correlation; see the
  v0.4.0 entry).
- **What remains of the low-energy `lookup()` issue** is listed under
  Fixed: on Trzhaskovskaya the range is judged on the axis the table is
  interpolated on; `BindingEnergy` gives no threshold for a part of each
  table's lines; and it stores Co 3p1/2 and 3p3/2 in reverse order.
- **The statistical uncertainty of a composition is not available** in
  this version (see Added), and every composition result says so.
- **The VAMAS reader's legacy fixed-line layout** (`layout="legacy_fixed"`)
  is unverified: no real file for it is available to this repository.

## [0.4.0] - 2026-10-05

Archived on Zenodo:
[10.5281/zenodo.23140144](https://doi.org/10.5281/zenodo.23140144).

### Added

- **`CrossSection.set_interpolation()` / `get_interpolation()`.**
  `"pchip"` (the new default) or `"polyfit"`, the whole-line polynomial
  used up to v0.3.1, which reproduces v0.3.1's values wherever v0.3.1
  read the table itself — bit for bit on the same platform, to about
  1e-13 across platforms.
- **The MCP server's `calculate_sensitivity` takes a `table` argument.**
  Without it a deep level at the default 9251.7 eV (Si 1s, Au 3d) has no
  answer from the default table and the tool had no way to ask another;
  the error now names `table='scofield'`.

### Changed

- **`CrossSection.lookup()` returns the tabulated value at a tabulated
  energy.** Inside a line's range it now interpolates with a monotone
  piecewise cubic (PCHIP) through the cells in log–log space. Up to
  v0.3.1 it fitted one cubic through all the cells of a line, which
  missed by more than 10% 39% of the very cells it was fitted to on
  Yeh–Lindau (64x at worst, Mo 5s at 10.2 eV), 4.2% on Trzhaskovskaya
  (6.4x, Cf 5f7/2 at 200 eV) and 1.2% on Scofield (4.1x, just above the
  Ir 3d5/2 threshold). Predicting each interior cell from the others,
  the median error falls from 8.9% to 2.0% (Yeh–Lindau), 0.17% to
  0.02% (Scofield) and 1.16% to 0.53% (Trzhaskovskaya). Values move
  accordingly. On Yeh–Lindau 725 element–subshell lines change beyond
  round-off, 424 values by more than 2x at the 16 tabulated energies and
  Mg, Al, Cr, Cu and Ga Kα; of the changes above 10% at those five
  sources, 643 moved closer to Scofield and 166 further (C 2p at Al Kα,
  for one, from 1.69 to 0.47 of it). At Mg, Al and Cu Kα, which
  Yeh–Lindau tabulates, the new value is the printed cell, so what
  remains is the table's difference from Scofield. The 69 at Cr Kα lie
  between its 1486.6 and 8047.8 eV cells; 22 of them fall outside the
  range of the two neighbouring cells' ratios to Scofield widened by 5%,
  a deviation beyond what the neighbouring cells show (Al 3p from 0.94
  to 1.77 of Scofield, Mo 5s from 0.89 to 1.56). At Cr Kα prefer
  `table="scofield"`. Factors here are max(new/old, old/new). Among
  values that changed, for the labels each table stores, the median
  change is 0.18% on Scofield (its full grid and the midpoints) and 0.85%
  on Trzhaskovskaya. On Scofield 74 stored-label values move by more
  than 2x (119 counting bare-subshell queries such as `3d`), all on the
  3d lines of Gd to Tl at or between the first two cells above their
  edge, at most 4.1x (Ir 3d5/2 at 2058.8 eV, where the new value is the
  cell); holding out the first interior cell of every line with at
  least five cells, PCHIP predicts it better (median 0.19% against
  0.29%). Trzhaskovskaya does not improve everywhere: predicting the
  second and third cell above a line's first tabulated energy, PCHIP
  misses by 2.0% at the median against 1.2% for the polynomial (better
  on 38% of 2,480 cells). Its changes above 10% at the five sources
  moved further from Scofield more often than closer (144 against 92,
  after dividing out the median Trzhaskovskaya/Scofield factor of 898).
  All 144 new ratios lie within 5% of the ratios at the neighbouring
  tabulated energies, which suggests that a difference already present
  in the bundled table contributes; it does not isolate an
  interpolation error. Neither comparison establishes physical
  accuracy: Trzhaskovskaya's unit is inferred and its
  photoelectron-energy grid is read as photon energy (see
  `docs/DATA_SOURCES.md`). For a line the table carries, nothing changes
  outside its tabulated range: a power law through the end cells, as
  before (checked line by line, on all three tables). Values v0.3.1
  estimated from other elements are now `None` (below), and
  `set_interpolation("polyfit")` does not bring them back. The release
  notes list the lines that change most.
- **`set_poly_order()` now affects only `set_interpolation("polyfit")`.**
  Under the default it has no effect, with no warning; a caller that
  set order 6 to match DepthProfiler gets PCHIP unless it also selects
  `"polyfit"`.
- **A subshell the table does not carry returns `None`.** `lookup()` no
  longer estimates it from other elements. Of the 357 occupied
  subshells Yeh–Lindau lacks, only Ce 5d lay inside the Z range of the
  elements that fit drew on; the rest were extrapolations in Z. Against
  Scofield at Al, Cr, Cu and Ga Kα, above 1.05 times the binding energy,
  over every occupied subshell Yeh–Lindau lacks, it put 1s 2.7x and 2p
  3.0x too high at the median, with none of the 1s and 7% of the 2p
  within 20%; only 3s was fair (median 0.93x). It also returned numbers
  for subshells with no electrons (737 on Yeh–Lindau, up to 1e227 Mb,
  and `inf`), and for bare doublets below their threshold. Now `None`
  is returned for: unoccupied subshells; deep levels Yeh–Lindau leaves
  out — it lists no level bound by more than about 1.5 keV, so Si 1s at
  Cr Kα and Au 3d at Cu Kα need `table="scofield"`; deep levels the
  bundled Trzhaskovskaya table leaves out (2s and 2p from Cs, 3s from
  Dy, 3p from Er, 3d from Os, so Au 3d there too), for which use
  `scofield`;
  a few occupied valence lines Yeh–Lindau's Table I does not print (K
  4s, Ga 4p, Rb 5s, In 5p, Cs 6s, Ce 5d, Fr 7s), which no bundled table
  covers at UPS energies; and Ir 6s on Scofield, whose report lists no
  6s state for Ir (UCRL-51326, Z = 77, 21 states against 22 for Os and
  Pt). Nothing any table carries became `None`. This resolves the
  three `lookup()` known issues of v0.3.1 and the one about grid values;
  the Cu 3d misprint is unaffected.
- **`fermi_edge_identifiability`: tau's per-parameter status agrees with
  the withheld bound.** Where the width split is `not_separable`,
  `report.parameters` now labels tau `not_separable` instead of a status
  judged against the edge's own width, which could read `identified`
  while `report.sd_tau` was `None`. Its `sd` stays, as a measure of the
  trade with v. The status code table gains `not_separable` = 5 with the
  earlier codes unchanged; the scan records only the variance's status,
  so the new code does not occur in its arrays. This resolves the
  v0.3.0 known issue.

### Fixed

- **The Fermi-edge design record's bootstrap coverage figures were
  remeasured, and the v0.3.0 findings are superseded.** v0.3.0 reported
  that where the width split is not separable, the bootstrap covered v
  and tau 95.4% parametric against 86.2% nonparametric. On 600 trials
  per point, 1000 draws and the corrected quantile convention the two
  still differ there, the other way round: 99.0 / 99.2% parametric
  (over-covering) against 93.3 / 94.1% nonparametric; rerunning v0.3.0's
  own harness does not bring 86.2% back either. The same runs measured
  BCa, which is not adopted (it drops v to 67% there), and a
  profile-likelihood interval, nominal at an interior point and for tau
  with v on its bound; neither is public.
  `docs/design/fermi-edge-identifiability.md` §7 has the table and its
  denominators.

### Known issues

- **Below a line's first tabulated energy `lookup()` extrapolates, and
  the result can be far off.** Between the binding energy and a line's
  first cell, and below a table's lowest energy (Scofield 1 keV,
  Trzhaskovskaya 100 eV), it returns a power law through the line's
  first four cells. Where a table's own threshold lies above the
  experimental binding energy, the table is silent there and the power
  law is not: Tl 5d at He I (21.2 eV) comes out at 796 Mb on Yeh–Lindau,
  whose Table I prints Tl 5d only from 40.8 eV (53 Mb); Pb 5d and In
  4d likewise. Below a table's start the factor over the first cell
  exceeds 10⁹ at a few eV for the lanthanide 4f lines on Scofield,
  which `BindingEnergy` does not gate (Ce 4f7/2 at 1 eV, 2.9 × 10¹⁰).
  Where `BindingEnergy`
  has no value for a level no threshold applies at all, so Scofield's
  deep levels of Np to Fm return numbers at Al Kα (Fm 2p3/2 about 1,500
  times its first cell). Unchanged from v0.3.1. Treat a value below the
  first tabulated energy of the line as unsupported.
- **Yeh–Lindau Cu 3d at 8047.8 eV is still the suspected misprint
  recorded in v0.3.1** (30x Scofield). `lookup()` now returns the
  printed cell exactly at that energy; reproducing a tabulated value
  does not validate it.
- **`fit_fermi_edge`'s errors assume independent channels, and on one
  real detector they are not.** On repeated sweeps of a laboratory HAXPES
  Au Fermi edge, adjacent energy channels were correlated (+0.16), and
  the stored intensities were not counts even after dividing by the
  detector gain (`poisson_err` is empty for such intensities). `*_err`
  treats channels as independent, and so does `poisson_err` where it is
  filled, so on such data they may be too small. As a guide: if only
  adjacent channels correlate, a parameter that depends smoothly on many
  channels has its sd understated by about 15% (sqrt(1 + 2 × 0.16));
  correlation reaching further than one channel would add to that. A
  replicate test
  of them on the same sweeps was inconclusive. Design record §7 and §10
  item 5 say what was measured and what a decisive test needs.

## [0.3.1] - 2026-10-03

Archived on Zenodo:
[10.5281/zenodo.23113379](https://doi.org/10.5281/zenodo.23113379).

### Added

- **`bench_platform --runs N`: repeat the measurement in separate
  processes, and report how much one run's own range understates the
  spread.** A record's `rate_min`/`rate_max` covers repetitions that
  shared a process, a memory layout and a clock state, so it cannot see
  what changes when those change. On one host `amp_only_projection`
  moved 2.01x across three separate records while the record furthest
  from the others reported the *tightest* within-run spread of the
  three, 1.03x.

  Each run is a separate process, deliberately: repeating inside one
  would share the state that makes within-run repetitions agree and
  would reproduce the blind spot. The aggregate record reports
  `understates_by` per solver — across-run spread over typical
  within-run spread — and is graded only as clean as its dirtiest run.
  `summarize_records` flags a collection where that ratio exceeds 1.5.

  It is biased low: back-to-back runs still share a thermal state, a
  GPU clock state and a warm page cache. The three committed `--runs`
  records — Metal, CUDA and NumPy — give `understates_by` at or below
  1.00, to two decimals, on every solver but one, while the 2.01x above
  came from separate records taken hours and code generations apart,
  which is not what `--runs` varies. A ratio at or below 1 is also not
  the same as runs that agree: on CUDA two solvers differ by 1.3x across
  runs and score low only because the spread within each run is larger
  still. In the single-run records that inner spread is a pattern, not
  noise — for `taylor_4step` a fall through seven repetitions and then a
  doubling — and it is MLX's buffer cache: it disappears with the cache
  disabled. `docs/BENCHMARKS.md` §5 has the readings. Aggregates written
  from now on keep every run's per-repetition timings as
  `per_run_timings_s`; the first three did not.

  Runs after the first now wait for the host to settle before starting
  (`--settle-timeout`, default 600 s, 0 to disable), and the waits are
  recorded. Each child used to start the instant the previous one
  ended, so its before-load sample was the previous run's after-load
  sample: a 4-core cloud host graded runs 2 and 3 `contended` on 1.6 and
  1.9 of the benchmark's own load, and the Ryzen host did the same to
  its NumPy run 3. On a small host and a CPU-saturating backend, an
  all-quiet `--runs` record was not obtainable at all.

- **Records say how MLX's buffer cache was set.** `backend_info` now
  records `mlx_cache_limit_bytes` (`0` = disabled, `None` = MLX not in
  use), and `summarize_records` flags a group whose records mix limits.
  On the one CUDA host measured, disabling the cache moved three solvers
  by 1.4x to 7.4x, in both directions, with every fitted value
  unchanged (`docs/upstream-issues/mlx-buffer-cache-ab-2026-09-23.md`),
  so a record that does not say which setting it ran under cannot be
  compared with one that does. The field is additive; `SCHEMA_VERSION`
  is unchanged, because no existing field changes meaning.

- **One benchmark record schema, and a harness that runs on every
  supported host.** `voigtfit.benchmarks.bench_platform` measures the
  same seeded problem on Metal, CUDA and NumPy and writes a record in
  one shape; `voigtfit.benchmarks.summarize_records` reads the
  collection back. Records live in `benchmarks/records/`, one file per
  run so that several machines writing to the repository never
  conflict, and are grouped for comparison by the hardware observed
  rather than by any label an operator supplied.

  Each record names the backend that actually ran, the batch size, the
  input hash, and what else the machine was doing — load before and
  after the measurements, hypervisor steal, thermal throttling — and
  grades itself `quiet` / `contended` / `unknown` with reasons. Every
  run writes a record, including runs on a busy machine; the summary
  excludes non-quiet records from its figures and says which. The
  quiet convention is stated in the record and is a convention, not a
  calibrated threshold.

  On CUDA the harness refuses to record a run with TF32 left enabled,
  and alternating projection is chunked at the CUDA `gridDim` limit on
  every backend, Metal included, so one command measures the same work
  everywhere.

  Records are committed, so the schema carries no filesystem path, no
  interpreter location, no repository path and no sibling project's
  version. Process names in the load snapshot are kept, because they
  are what makes a contended record diagnosable, and can be replaced
  with `TOYOMACRO_BENCH_REDACT_PROCESSES=1`.

- **`docs/BENCHMARKS.md`: where each published figure came from.**
  Which machine, which commit, whether a machine-readable record is
  committed (two of thirteen are), and which figures no bundled
  benchmark regenerates at all. It changes no published number.

- **`voigtfit.memory.get_peak_rss_bytes()`: this process's peak RSS, in
  bytes, on every platform the package runs on.** Internal tier in the
  sense of `docs/API.md`: `voigtfit.memory` is not exported and not
  listed as an entry point, so this may change without notice; it is
  recorded here because `get_rss_gb()` now goes through it (see Fixed). macOS and Linux keep
  reading `ru_maxrss` from `resource.getrusage`; Windows, which has no
  `resource` module, reads the peak working set through psutil (already
  a required dependency). `get_rss_gb()` is now a thin wrapper over it
  and is unchanged on macOS. Both docstrings now say what the number is:
  a high-water mark since process start, not the instantaneous
  footprint.

- **Windows is a tested platform.** CI runs the full suite on
  `windows-latest` for Python 3.11 and 3.12, alongside Ubuntu and macOS,
  so the import-time platform work under Fixed is now covered by a regression
  gate rather than by one developer's machine. Every `run:` step in that
  job is pinned to `bash`: Windows runners default to pwsh, where a
  multi-line step reports only the last command's exit code, and the
  examples smoke would have passed with a failure in the middle of it.
  This changes what is tested, not what is supported — the accelerated
  MLX path remains Apple-Silicon only, and all three CI platforms
  exercise the NumPy backend.

### Changed

- **Two example runs no longer write to tracked files.**
  `examples/04_projection_law_validation.py` used to copy its figure
  into `docs/figures/` on every run, so an ordinary run, and the CI
  examples step, left the tree modified; the copy now happens only with
  the new flag `--update-docs-figure`. Its outputs under
  `examples/output/` are unchanged. `examples/data/make_example_data.py`
  now writes `si2p_single.txt` with `\n` line endings on every
  platform; on Windows it used to rewrite all 156 lines with `\r\n`,
  numbers unchanged.
- **The twelve wall-clock tests carry a `perf` marker.**
  `pytest -m "not perf"` runs everything else on hardware slower than
  the machine the thresholds were set on (README, "Development").
  A plain `pytest` still runs all of them, and CI is unchanged.
- **A supported class's public methods are supported with it.**
  `docs/API.md` now says so instead of leaving it to be inferred, which
  brings `CrossSection.to_dict`, `get_available_orbitals`,
  `set_poly_order` and the like explicitly under the stability promise.

### Fixed

- **Seven cells of the bundled Yeh–Lindau table were mistranscribed,
  and `lookup()` carried each one along its whole line.** A downstream
  comparison of `cross_section.json` with an independent transcription
  of Yeh & Lindau (1985), Table I — 67 elements, 3,942 cells on the
  same 16-energy grid — disagreed in thirteen cells, and each was then
  read from the table (journal pages 7–10). Seven were wrong here:
  Ar 3p at 600 eV (3.8 → 0.038 Mb), Cu 4s at 1486.6 eV
  (0.027 → 0.00027), As 4s at 151.4 eV (7.2 → 0.072), Zn 3d at
  8047.8 eV (4.7e-7 → 4.7e-6), Fe 3d at 16.7 eV (3.676 → 3.576),
  Se 4p at 26.8 eV (3.069 → 3.089) and Pd 3p at 1041 eV
  (0.2859 → 0.2869). The other six — Cl 3p, La 4d, C 2p, S 3p, Nb 3p,
  Cs 5p — were right as shipped and wrong in the other transcription.
  Because `lookup()` fits one cubic in log–log through every tabulated
  point of a line, a cell 100x off moved the line everywhere: Ar 3p at
  Al Kα came out 2.0x too high, Cu 4s 2.7x, As 4s between 80 and
  200 eV about 2.4x, and Zn 3d at 8047.8 eV 9.6x too low (a corrected
  line can also move away from an independent reference elsewhere; see
  Known issues). On the
  16 tabulated energies Fe 3d, Se 4p and Pd 3p move by 2.9%, 0.17% and
  0.15% at most; between them Pd 3p reaches 0.5%. Values `lookup()`
  extrapolates across elements moved as well. Those are not
  corrections, and most moved away from an independent reference; see
  Known issues. An earlier version of this entry said no other line
  changes; that was checked on tabulated lines only. The release notes
  for this version list every changed line, corrected and extrapolated
  separately, with its factor and its direction against Scofield.
  Si 2p at Al Kα is bit-identical. The thirteen cells are
  pinned to Table I in `tests/test_cross_section_yeh_lindau_transcription.py`.
  The 3,929 other compared cells rest on the agreement of two
  transcriptions, and the elements outside the comparison on one;
  `docs/DATA_SOURCES.md` records what has and has not been checked.

- **Two Yeh–Lindau lines were in the table but unreachable, and
  `lookup()` extrapolated them from other elements instead.** Ta 4s
  was keyed `4S`, and Ir 6s sat under a mistyped element `lr` while
  `Ir` had no 6s. Neither key matched a request, so `lookup()` fell
  through to its Z-based extrapolation from neighbouring elements and
  returned a number that looked tabulated: Ta 4s 2.4% high at Al Kα
  and 19% high at 600 eV; Ir 6s 7.7% high at Al Kα, 24% at 10.2 eV
  and 35% at 8047.8 eV. The keys are fixed (values untouched, checked
  against Table I pages 11 and 12), `get_available_orbitals("Ta")` now
  lists `4s`, and a pseudo-element `Photon` — the CSV header row — is
  gone, so the table has exactly the 103 elements of Table I. The
  source CSV outside the repository carried the same defects and was
  corrected with it, except for the `Photon` row, which the MATLAB
  reader needs and the rebuild parser now skips (`docs/DATA_SOURCES.md`).

- **The 65,535 batch limit was fixed upstream in August, and the
  documents went on warning about it.** `mlx#3858` — MLX's CUDA batched
  GEMV mapping the batch onto one grid dimension, so a launch above
  65,535 failed — was fixed in `mlx#3929`; it merged and the issue
  closed on 2026-08-06 (UTC), and MLX 0.32.1, released 2026-08-18, is
  the first release carrying it. This repository verified the fix on
  2026-08-06, the day it merged, on a dev build and broadly — the AP
  solver ran 200k spectra unchunked
  (`docs/upstream-issues/mlx-issue-1-batched-gemv-65536.md`) — yet
  `README.md`, `docs/API.md`, `docs/BENCHMARKS.md`,
  `docs/CUDA_BACKEND_POC.md` and `bench_platform` still described a
  live limit, and the harness asserted the bug was "still unfixed as of
  MLX 0.32.2".

  Re-checked on the released 0.32.2: 65,535 / 65,536 / 65,537 each
  complete in a single chunk and agree with the same problem split in
  two **bit for bit** on `amplitudes`, `delta_E` and `delta_sigma`, on
  the CUDA host (`docs/upstream-issues/pcie-link-probe-2026-09-22.md`
  §5) and on Metal at MLX 0.31.2, which never had the limit and is the
  control.
  All of those documents now say so, the harness prints its warning
  only on an MLX that may predate 0.32.1, and
  `docs/upstream-issues/verify-mlx-3858-batch-limit.py` re-checks it on
  a future MLX. The chunking itself stays: it is what makes a Metal
  record and a CUDA record the same measurement, and it keeps an older
  MLX safe.

- **The Ryzen host's 2.07x CUDA spread matches the PCIe link stepping
  generation, and the records already contained the evidence.**
  `docs/BENCHMARKS.md` said a record "can be wrong by a factor of two,
  and nothing in the record says so". For `projection_kernel` that was
  not true: `summarize` stores every repetition in `timings_s`, and one
  committed record holds a single repetition at about half the rate of
  the rest. For the other solvers no single record shows it. In a
  separate probe, sampling from the Windows side while timing each
  repetition caught the link stepping `gen4 x8` to `gen3 x8` as the rate
  halved — exactly a factor two per lane, width unchanged, 40.6% and
  41.6% of line rate either side — in one of three runs; in the other
  two the link held `gen4` and the rate held with it. Power draw and SM
  clock changed within a sample of the step, so the link is one part of
  a wider power-state change. The probe, its output and the link log are
  in `docs/upstream-issues/pcie-link-probe-2026-09-22.md`. The committed
  records were not sampled; for them the generation is inferred from
  bandwidth, not observed.

  On that host and driver, `nvidia-smi` **inside WSL2 did not see
  this**: it returned `gen.max` for `pcie.link.gen.current`, so a
  sampling run driven from WSL2 reported a steady `gen4` while the link
  stepped underneath it. The Windows-side `nvidia-smi.exe` reported the
  live value.

- **The CUDA-vs-NumPy comparison said something it had not measured.**
  `README.md`, `docs/API.md` and `docs/CUDA_BACKEND_POC.md` reported
  that NumPy beats MLX's CUDA backend on three of five solvers on one
  RTX 5070 Laptop, which reads as a statement about the GPU. It is not.
  `projection_kernel` reads 151 float32 channels per spectrum, so its
  rate is a bandwidth. The committed records put Metal at 300 GB/s,
  about three quarters of the M3 Max's rated memory bandwidth; NumPy on
  the Ryzen at 11.3-12.2 GB/s; and CUDA on the same Ryzen host at
  **2.8-5.8 GB/s**, two orders of magnitude below the card's memory
  bandwidth and in the range of its PCIe link.

  The cause is upstream `mlx#3861`, confirmed on that machine and agreed
  by the maintainer as the root cause: WSL2 reports
  `concurrentManagedAccess == 0`, so MLX allocates arrays built from
  host data in pinned host memory for life and every step streams the
  operand across PCIe. That accounts for the two streaming solvers:
  `amp_only_projection` halves and doubles across the records in step
  with `projection_kernel`, which is the one kernel the probe timed
  against the link. The third loss, `multipeak_2comp`, does not follow
  the link. It is MLX's buffer cache: with the cache disabled that
  solver runs about twice as fast as NumPy, while `dict2d_parabola`
  loses its GPU win, and no fitted value changes, in two sessions
  (`docs/upstream-issues/mlx-buffer-cache-ab-2026-09-23.md`). The
  numbers stand; what the streaming ones measure is MLX under WSL2, and
  what the other two measure depends on a cache setting the records did
  not carry until now.

  `CUDA_BACKEND_POC.md` also claimed MLX has no native Windows support.
  MLX's CUDA backends, `mlx-cuda-12` and `mlx-cuda-13`, have shipped
  `win_amd64` wheels since 0.32.0; only the `mlx` package's extras are
  gated on Linux, so they have to be installed by name. Native Windows
  would not avoid `mlx#3861` — the maintainer reproduced it on a
  native Windows build and not on DGX Linux — so the recipe stays on
  WSL2, for that reason.

- **Text I/O in the benchmark record modules names its encoding.**
  `Path.read_text`, `Path.write_text` and `open` without `encoding=`
  read and write in the platform's locale encoding, which is cp1252 on
  Windows. `docs/BENCHMARKS.md` contains em dashes and ellipses, so the
  new documentation gate raised `UnicodeDecodeError` at import time and
  errored out of collection on both Windows CI jobs; `write_text`
  would have failed the same way writing a record whose process names
  were not ASCII. Ten call sites across `record`, `bench_platform`,
  `summarize_records` and the gate now specify UTF-8, and a test
  asserts they continue to. Enforcing it with ruff needs preview mode,
  which surfaces 479 unrelated findings, so the guard lives in the test
  suite instead.

- **The load verdict no longer condemns an idle Windows host.** Windows
  reports idle time as a process — "System Idle Process", PID 0 — which
  psutil returns at close to 100% per core. It was counted as foreign
  load, so `others_busy_after` fired on a completely idle machine and
  every record taken there graded `contended`. PID 0, and any process
  naming itself idle, are excluded from `cpu_percent_others`
  unconditionally: that time is neither ours nor anyone else's. Found
  by running the harness on native Windows, where it failed a test that
  passes on macOS and Linux.

- **`FitparaCodec` no longer advertises an unattributed decode rate.**
  The class docstring claimed "Decode speed: 30M spec/s (exceeds 28M
  target)" for a 1M x 3-component workload, and `FitparaCodecConfig`
  claimed "30M+ spec/s", with no machine named. The "28M target" is the
  E2E roundtrip rate the package header records for an Apple M3 Max
  (`voigtfit/__init__.py`). That the decode figure came from the same
  work is an inference, not a record: no machine is named for it
  anywhere, and no measurement has reproduced 30M. Measured on that exact workload,
  a contended M3 Max gives 20.1-20.8M spec/s by direct call and 16.4M
  under pytest; two 4-vCPU virtualised Xeons give 4.7-6.7M and a
  Ryzen 9 8940HX 3.4M under WSL2, 4.9M natively -- a span of six times
  across hosts, and about a quarter again within one host depending on
  the command. The rate is therefore removed rather than restated on
  any one of them, and the docstring now says which machine the claim
  came from and what has since been measured where. The size and
  accuracy figures in the same block are deterministic, reproduce, and
  are kept (108.0 MB, 17.6 MB, 6.15x, and 0.130% on amplitude -- the
  worst of the nine parameters -- against a stated 0.14%
  bound). No behaviour changes.

- **`toyomacro.voigtfit` is importable on Windows.** `voigtfit.memory`
  and five modules under `voigtfit/benchmarks/` imported the Unix-only
  `resource` module at module scope, so on Windows `import
  toyomacro.voigtfit.memory` raised `ModuleNotFoundError` — and with it
  every caller, including the Dict3D cache auto-sizing in
  `dictionary_solver_3d`. The import is now optional and Windows reads
  the peak working set instead. Two tests were Unix-only for unrelated
  reasons and now run anywhere: one read a source file in the platform's
  preferred encoding rather than UTF-8, and one built a temporary
  filename containing backslashes. Verified at `decc8e2` on Windows 11
  (Python 3.12.14, clean tree): 1884 passed, 175 skipped, 2 failed —
  both `test_decode_speed` throughput gates, which this machine misses
  on hardware, not platform. Windows has been covered by CI since
  (see Added).

- **Peak RSS was misreported on Linux.** `ru_maxrss` is in kibibytes
  there, but `memory.get_rss_gb` converted it at 1000 bytes per
  kilobyte (2.4% low), and `bench_gvrt_1b`, `benchmark_mlx_pipeline`,
  `bottleneck_analysis` and `chunk_optimization_benchmark` treated it as
  bytes outright (1024x low). All six call sites now go through
  `get_peak_rss_bytes()`. Figures measured on macOS are unaffected.

### Known issues

These are present in v0.3.0 as well; they are recorded here because the
Yeh–Lindau corrections above made them visible.

- **`CrossSection.lookup(table="yeh_lindau")` extrapolates orbitals the
  atom does not have.** A label the table lacks for an element is
  extrapolated across elements whether or not that subshell is occupied,
  and the result is returned as if tabulated: H 6s at 21.2 eV comes out
  near 1e227 Mb, Si 4s at 21.2 eV 18 Mb. Judged by the ground-state
  electron configuration, 737 element–label pairs that the table lacks
  and that are not occupied return a number at one or more of the table's 16 energies.
- **The extrapolation path does not apply the binding-energy threshold
  to a bare doublet label.** `lookup("Au", "3d", 21.2)` returns a
  number although Au 3d is bound by 2206 eV; a tabulated line returns
  `None` below threshold.
- **Extrapolated real core levels are unreliable, and this release
  moved most of them further from an independent reference.** Table I
  prints no 3d row for Tm and heavier elements, and none for K 4s or
  Cs 6s; `lookup()` extrapolates them across Z from tabulated lines,
  and the cells corrected in this release are among its inputs. Against
  the bundled Scofield table the 3d lines of Tm to Fm were 15–56% low
  in v0.3.0 and are 20–65% low now, all 32 further away; Cs 6s also
  moved away and K 4s slightly closer. Md to Lr are not in the Scofield
  table, and `table="scofield"` extrapolates them across Z as well.
  The 3d lines Yeh–Lindau does tabulate agree with Scofield within 4%
  for Cs to Er. Use `table="scofield"` for these lines.
- **`lookup()` can return something other than the printed value at a
  tabulated energy.** It fits one cubic in log–log through all the cells of a
  line and returns the fit, so even at a grid energy the result can
  differ from what Table I prints, and a corrected cell can move the
  fitted value at another energy away from an independent reference:
  Ar 3p at 8047.8 eV moved from 1.02 to 1.28 of Scofield in this
  release. The interpolation is to be reviewed in v0.4.0.
- **Cu 3d at 8047.8 eV is probably a misprint in the source, and is
  kept as printed.** Table I prints `.32E-3` Mb. Along the 3d row the
  value falls 38-fold from 1486.6 to 8047.8 eV for Cu, against 300-fold
  for Ni and 2,600-fold for Zn; it is 68x its neighbour Zn (`.47E-5`)
  and 30x the bundled Scofield value, while Zn is 0.31x and Ni 3.0x
  Scofield. No erratum has been found. The bundled table reproduces the
  printed value; it is corrected only against a published correction.

## [0.3.0] - 2026-09-21

Archived on Zenodo:
[10.5281/zenodo.22867148](https://doi.org/10.5281/zenodo.22867148).

### Known issues

- **`fermi_edge_identifiability`: tau's bound is withheld in one field
  and offered in another.** Where the width split is `not_separable`,
  `EdgeIdentifiabilityReport.sd_tau` is `None` — a number there invites
  a reader to use it — but `report.parameters` still carries the same
  bound, with a status computed against the edge's own width, where
  "tau known to a few percent of kappa_2" can read `identified`.
  Knowing tau to a fraction of the edge width is not knowing the
  temperature, and `assess_edge_identifiability`'s docstring says so;
  the object does not yet. Making the two agree needs a new status
  value, so it waits for a release that is changing labels. See
  `docs/design/fermi-edge-identifiability.md` §10.

### Added

- **`fitting.fermi_edge_identifiability` (experimental): whether a Fermi
  edge can tell the resolution from the temperature at all.** The
  instrumental variance `v` and the thermal scale `tau = (kT)^2` enter
  the edge width as `kappa_2 = v + (pi^2/3) tau`, which every count
  measures, and they are separated only by the fourth cumulant, whose
  information vanishes as `tau^2`. The module reports the two
  separately: the total width, and the share of it that is
  instrumental.

  It gives a Poisson Fisher matrix with the temperature free, fixed, or
  carrying a normal prior; effective rather than conditional
  information; the labels `separable` / `not_separable` / `assumed` /
  `undersampled`, whose thresholds are stated as conventions; and a
  scan over seven measurement conditions. Two standard deviations are
  reported for the resolution, each naming its estimator: the
  Cramér–Rao bound, and the sandwich covariance of the weighted
  least-squares estimator `fit_fermi_edge` actually is — 1.25 to 2.55
  times the bound over the conditions measured. `d(sigma)/dT` says how
  far the resolution moves if an assumed temperature is wrong by a
  kelvin.

  The headline result is that freeing the temperature multiplies
  sd(sigma)/sigma by 1.3 to 78 across the scan, worst where the thermal
  tail is shortest: on most real edges the temperature is not something
  the spectrum can measure, and fitting it anyway spends the
  resolution's precision on it.

  Everything is a model bound or a seeded simulation, never a
  measurement, and near either width boundary the inverse Fisher matrix
  is not the variance of a constrained estimator. Not exported from
  `toyomacro.fitting`, not wired to any CLI. Design record in
  `docs/design/fermi-edge-identifiability.md`; worked through in
  `examples/09_fermi_edge_identifiability.py`, which CI runs.

- **`fit_fermi_edge` can put the DOS on both sides of E_F, and
  `compare_dos_forms` measures what that choice is worth.** The fitted
  density of states was always flat below E_F and polynomial above it,
  so its slope changes at E_F. That kink is an assumption about the
  sample; `dos_form='both_sides'` continues the same polynomial through
  E_F instead. The default, `'occupied'`, is the previous behaviour and
  every existing number is bit-identical to what it was.

  The new argument is not there to be chosen from the data. On
  simulated edges, a DOS running smoothly through E_F biases the fitted
  resolution low by 0.19 to 1.55 of its own error bar once kT is
  comparable with the resolution — and by nothing at all when kT is ten
  times smaller, so whether the assumption matters is itself set by the
  measurement. Past that the resolution stops being merely biased: it
  collapses onto its lower bound and the fit reports itself a failure,
  naming the parameter. `compare_dos_forms` fits a spectrum with each form and
  returns every fit together with the spread between them. It does not
  average them, pick one, or rank them by goodness of fit: two forms
  that describe the data about equally well can disagree by more than
  either one's error bar.

  The spread is a guide to the systematic the DOS-form assumption
  carries, and belongs beside the statistical error, never added to it
  in quadrature. How far it can be trusted was measured, not assumed.
  Swept over the whole domain simulated — window ±0.6 eV in 0.01 eV
  steps, 2000 counts per channel over a background of 50, kT/sigma from
  0.1 to 3, DOS change across the window from 0.02 to 0.9 — **the
  spread recovers 53 to 112% of the true bias**, exceeding 1 only where
  the bias is a few hundredths of an error bar and running 0.53 to
  about 1.03 where it matters, falling smoothly with both kT/sigma and
  the DOS slope; at its worst, around kT/sigma = 2.5 to 2.75 with a
  steep DOS, it understates the systematic by a factor of 1.9. Read it
  as a lower bound on the systematic rather than an estimate of it —
  and note that in that corner the counterfactual fit those figures
  rest on is one a caller cannot run, so how much of a lower bound is
  not quantified there. This is one model family over one range of conditions
  and not a general result. A linear DOS through E_F
  reaches zero at the window edge once its change across the window
  reaches 1, which caps what could be tested at half the slope the
  identifiability scan uses.

- **`fit_fermi_edge` also reports the error bars that raw counts
  deserve.** `FermiEdgeResult.poisson_err` is a dict of 1-sigma values
  from the sandwich covariance of the estimator the function actually
  computes, alongside the unchanged `*_err` fields. The `*_err` fields
  are the covariance scaled by the reduced chi-squared, which is exact
  only if every channel had the same variance; on a Fermi edge the
  Poisson mean runs from the background to the plateau, a factor of 53
  in the case measured, and E_F's sensitivity sits where the mean is
  above its average. Over nine runs of 400 simulated realisations —
  three kT/sigma by three seeds — with the temperature fixed, `ef_err`
  came out 9 to 20% smaller than the actual scatter of E_F while
  `poisson_err['ef']` was within 10% of it; for the resolution the two
  agree with each other and sit within 25% of the scatter. The new field is
  meaningful only when `intensity` is raw counts, is not a Cramer-Rao
  bound, and describes nothing when the temperature is fitted as well,
  where the estimator is pinned by its bounds. Defaults are unchanged
  and no existing value moves.

- **`examples/08_map_viewer_frontend.py`: a minimal front end on the
  batch engine.** Click a pixel of a fitted chemical-state map to see its
  spectrum, the fit and its components. The back end fits the map once
  and hands the front end parameter maps and one pixel at a time; a
  pixel's model is rebuilt on demand from its fitted parameters, and no
  fitted curves are built for the whole map. Everything runs on the main
  thread (see "Threads" in `docs/API.md`). matplotlib only, no new
  dependency; `--smoke` runs it without a window, which is how CI runs
  it. Synthetic data, like example 02's.

### Changed

- **`scan_edge_identifiability`'s sensitivity key is now
  `temperature_sensitivity_relative`.** It holds the dimensionless
  `(dsigma/dT)·T/sigma`, while `InstrumentalResolution`'s field of what
  used to be the same name holds `dsigma/dT` in eV per kelvin — one name
  for two quantities inside one module, which an audit called a units
  collision. The report's field keeps its name; only the scan's key
  moves. Both modules are experimental and neither has shipped in a
  release.

- **`CITATION.cff` is titled "toyomacro: X-ray photoelectron spectroscopy
  analysis toolkit".** That is the title of the Zenodo records of v0.1.0
  and v0.2.0. Both were retitled by hand after archiving, because the
  file carried the title of the paper in `paper/` — "toyomacro.voigtfit:
  high-throughput Voigt-profile fitting for X-ray photoelectron
  spectroscopy" — which describes the fitting engine, not the whole
  package. Zenodo takes a release's title from this file, so a later
  release is archived under the package's title without that step. The
  copies of the file inside the v0.1.0 and v0.2.0 archives keep the
  previous title; the paper keeps its own.

### Fixed

- **`fitting.fermi_edge`: E_F and T are followed inside a channel when
  kT is below it.** The model sampled the Fermi-Dirac occupation on the
  channel grid before the Gaussian convolution, so below about half a
  channel it stopped depending on E_F within a channel, and on T. On
  20 meV channels with a 0.3 eV resolution, d(model)/dE_F was off by 55%
  at 30 K and by 100% at 10 K, and a fitted E_F 0.37 channel off a grid
  point came out 4.6 meV low at 10 K with a pull width of 6.8 (Poisson
  data from a quadrature reference, 150 realisations); on a grid point
  its scatter was about a sixth of the Poisson bound. The occupation is now
  evaluated on a grid refined by an integer factor until its step is at
  most kT and the Gaussian sigma, and read back at the channels. On 5
  and 20 meV channels, FWHM 50-300 meV and 3-300 K, the model is within
  3.2e-5 of the reference and d/dE_F within 1.7e-4, and the 10 K fits
  are unbiased with unit pulls. Where the channels are already finer than kT and
  sigma nothing changes: on 20 meV channels at 300 K (the tests' own
  setting) model and fits are bit-identical. Coarser channels change
  slightly: at 300 K the model moves by 3e-5 of the step on 50 meV
  channels and 4e-3 on 100 meV ones, where the old model, fitted to the
  corrected noiseless curve, put E_F 1.7 meV off. Example 06 uses 50 meV channels:
  its linear-DOS E_F moves from -0.4508 to -0.4494 eV (true -0.45,
  1-sigma 0.0048) and the spread across DOS models from 0.011 to
  0.003 eV.
- **`fit_fermi_edge` no longer reports an edge it cannot place as a
  success.** With the model able to follow a resolution below a channel,
  a low-count fit could settle on a noise feature with a 1-sigma on E_F
  wider than the fitted edge itself (E_F 1.14 eV, FWHM 16 meV, 1-sigma
  0.26 eV). `success` is now False when the E_F error exceeds the fitted
  edge's own 10-90% width. Over 400 low-count seeds (100 counts on 100)
  the ratio is below 0.08 for 99% of the successful fits and above 1 for
  two; over 200 seeds at 2000 counts it stays below 0.009.

## [0.2.0] - 2026-09-19

Archived on Zenodo:
[10.5281/zenodo.22842084](https://doi.org/10.5281/zenodo.22842084).

### Added

- **Experimental** `fitting.fermi_edge`: Fermi-edge fitting for
  energy-axis calibration and instrumental resolution. Fits
  Fermi-Dirac × (flat / linear / quadratic DOS) ⊗ Gaussian + a constant
  or linear background on a binding- or kinetic-energy axis, returns
  E_F and the Gaussian FWHM with 1σ errors, and `to_binding_energy`
  puts a spectrum on an axis with E_F at 0; `differential_ef` compares
  two edges. The Gaussian convolution is padded 4σ past the axis ends,
  so a spectrum cut to a fit window is modelled as the window of a full
  spectrum: with the ends clamped instead (as `lineshape.FermiDirac`
  does), a fit in a ±1.2 eV window on a sloped DOS biased E_F by −0.4σ
  on average. Over 200 Poisson realisations the E_F and FWHM pulls
  have unit width and zero mean at ~2000 counts per channel at the
  edge (wider at ~100 counts). `success` is False when a parameter ends
  on a bound, an uncertainty is not finite, E_F leaves the window or
  its 1σ error is wider than the window, or the resolution collapses
  below half a channel. The errors are
  statistical only: on two measured Au reference edges (0.36–0.5 eV
  resolution; not distributed) the choice of DOS model moved E_F by
  0.05–0.14 eV, far beyond `ef_err` (0.01–0.05 eV between the two
  models within 2× the best reduced χ²).
  `examples/06_fermi_edge_calibration.py` reports that movement as a
  sensitivity check, not an uncertainty. Temperature can be fitted but
  is nearly degenerate with the resolution.

- **`examples/05_fit_map_from_file.py`: from a file to chemical-state
  maps.** The step between the synthetic examples and a user's own
  measurement: reads an HDF5 `specdata` map or any reader-supported file
  (`.pxt`, `.vms`, `.npl`, SES `.txt`), whose columns — angles, slices —
  become the pixels; converts a kinetic-energy axis with the file's or a
  given photon energy (a recorded 0 is treated as missing, not used);
  sorts the axis, subtracts a linear background anchored at the mean
  energy of each averaged end window, and batch-fits one Voigt per
  chemical state. Centers outside the energy window stop the run before
  fitting. With no argument it fits the synthetic 8×8 Si 2p map and
  reports recovery against its ground truth (fraction RMSE 0.011; Si⁰
  area 92.5% because the spin-orbit doublet is fitted as one Voigt,
  which the example states). Runs in CI.

- **Experimental** `voigtfit.identifiability`: diagnostics for how well
  a counting spectrum determines the Gaussian and the Lorentzian width
  of a Voigt peak. The two are hard to separate for reasons of different
  kinds, and the module reports them apart. (1) `poisson_fisher` is a
  Poisson Fisher matrix whose mean includes a background that is absent,
  known, or estimated (constant, linear, or a Shirley-type step of fixed
  shape); `fisher_information` and `crlb` have no background term, so
  their bounds condition on a background-free spectrum. (2)
  `effective_information` gives the information left for the widths once
  amplitude, position and background are estimated from the same
  spectrum, next to the sub-block that assumes them known — at σ/γ = 1/3
  on a window of ±γ, with an estimated flat background at a tenth of the
  peak height, the first standard-deviation bound on γ is about 3×10²
  times the second
  (318 on 61 points, 338 with fine sampling), whatever the exposure.
  (3) `voigt_derivatives` works in the Gaussian *variance*, in which the
  Fisher matrix is regular at σ = 0, and stays accurate there: built from
  the engine's Faddeeva-based Jacobian the variance element of the Fisher
  matrix is off by a factor of about 6 at σ/γ = 3×10⁻⁴ and by four orders
  at 10⁻⁴ (window ±33γ), so points with |z| ≥ 7 use a 24-term large-|z|
  expansion instead (worst measured error 3×10⁻¹¹ over σ/γ = 0.01…10).
  Width coordinates are selectable (`sigma_gamma`, `var_gamma`, `fwhm_shape`,
  `pvoigt`, `fixed_instrument`, the last optionally with a calibrated
  instrument variance as the floor). `assess_identifiability` labels each
  parameter `rank_deficient`, `weakly_identified` or `identified` against
  a stated reference scale, and flags a variance `near_boundary`;
  `scan_identifiability` maps this over window, intensity, shape,
  background and peak spacing. These are **bounds computed from a model,
  not confidence intervals and not statements about a fit**: `identified`
  on the FWHM scale is not detection of a small Gaussian component,
  `weakly_identified` is not structural non-identifiability, and near the
  boundary the inverse Fisher matrix is not the variance of a constrained
  estimator. The defaults (a tenth of the FWHM; three bounds from the
  boundary) are conventions. Checked, in one single-peak configuration,
  against exact constrained Poisson maximum likelihood on 10⁴ simulated
  spectra: replica standard deviations within 2 % of the bound in the
  interior (sampling error 0.7 %); near the boundary the disagreement is
  recorded, not asserted. NumPy float64 only, no MLX path. Design record:
  [`docs/design/voigt-width-identifiability.md`](docs/design/voigt-width-identifiability.md);
  runnable map: `examples/07_width_identifiability_map.py`.

- **Experimental** `data.sessa`: a reader for the `sam_par.txt` that
  SESSA (NIST SRD 100) writes on `PROJECT SAVE OUTPUT`, which is the
  practical way to obtain the IMFP/TRMFP pair `data.elastic_scattering`
  requires and does not bundle. `read_sam_par` returns one row per
  layer and peak, and `SessaInteractionParameters.lengths()` builds
  both `DescribedLength` objects from that single row, so
  `overlayer_eal_report(*row.lengths(), ...)` cannot pair two different
  electrons — the requirement the scalar functions state but cannot
  enforce. Splitting the pair across two rows still can, and the other
  checks are weak against exactly that: SESSA writes the same kinetic
  energy for a peak in every layer, and an overlayer on a substrate of
  the same material passes the material check. So the lengths carry the
  row, not just the run, in their `source`, and a split pair comes back
  `source_consistency == "inconsistent"` with a warning instead of a
  plausible wrong number — on a real two-layer file, +15.0% for
  `jp2020_unpolarized` in one direction and −23.0% in the other. Two
  runs given the same declared label are still indistinguishable, which
  the module docstring states along with the remedy. Columns and units
  are taken from the file's own
  headers rather than assumed: a file missing the TRMFP column, or
  declaring a length in an unrecognised unit, raises instead of being
  read approximately. Layer compositions and the SESSA version are not
  in the file, so they are caller declarations and are otherwise left
  as `not_recorded`; `read_remarks` resolves the per-value reference
  tags that say which IMFP formula and which elastic cross sections the
  run used. Code only — no SESSA data is bundled, SESSA is not a
  dependency, and the fixtures are invented text in SESSA's layout.

- **Experimental** `data.elastic_scattering` gained the two remaining
  albedo-corrected depths, from Jablonski & Powell, *J. Vac. Sci.
  Technol. A* **27**, 253 (2009), DOI 10.1116/1.3071947:
  `mean_escape_depth` (Eq. 28, slope 0.736) and `information_depth`
  (Eq. 29, slope 0.787), with ratio and report forms alongside. They
  are deliberately a separate namespace from the overlayer-thickness
  EAL, with their own model tables, because the three quantities differ
  by more than their uncertainties and their slopes — 0.736, 0.787,
  0.738 — are close enough to be confused; an EAL model name is
  rejected by the depth functions and vice versa. Two structural
  differences from `overlayer_eal`: the emission angle is *required*,
  because these carry an explicit `cos(alpha)` rather than being an
  average over an angle range, and the information depth also requires
  the signal percentage, which scales it by a factor of two between
  90% and 99%. The 2009 relations were fitted over 61–2016 eV and are
  recommended for albedos of 0.1–0.5, so a HAXPES energy comes back with
  `kinetic_energy_check == "outside"` and an extrapolation warning
  rather than a bare number. `SamplingDepthReport.to_dict()` names the
  quantity in its `length_concept` block and states which elastic-free
  baseline its `ratio` is relative to. The 2020 review that supersedes
  2009 for the EAL slope restates both of these unchanged as its
  Eqs. (A5) and (A12), so they are current; the models keep the
  `jp2009` name of the paper that derived them. A polarized-x-ray mean
  escape depth also exists (2020 Eq. (A8), slope 0.831) and is **not**
  implemented — the review does not state its fitted energy range and
  the underlying paper has not been read, so the module docstring
  records it rather than shipping an inferred validity limit.
  `IMFP.sampling_depth()` is the elastic-free limit of the new
  information depth at normal emission, and a test pins that the two
  agree.

- **Experimental** `data.elastic_scattering` grew a provenance-carrying
  layer: `DescribedLength` (a length plus its declared unit, source,
  material and kinetic energy) and `overlayer_eal_report`, which
  computes the same overlayer-thickness EAL as `overlayer_eal` but
  returns it with the model used (equation, slope, fitted energy and
  angle ranges, geometry), the inputs, and the checks. Declared
  mismatches that admit no legitimate reading raise (different units,
  different materials, kinetic energies more than 1% apart — the
  signature of reading the two lengths at well-separated photoemission
  lines, where a genuine near-degenerate pair differs by ~0.2%); a
  declared kinetic energy or emission angle outside the model's fitted
  range, and a
  cross-source IMFP/TRMFP pair, are recorded and warned about rather
  than refused, since extrapolation can be a stated choice. Undeclared
  facts are reported as `not_recorded`, which is not a pass. The
  arithmetic is unchanged; sensitivity tests pin what the structure
  implies for callers — for gold at 7.4 keV a +10% TRMFP error moves
  the EAL by ~+1.3%, while a +10% IMFP error moves it by ~+8.5%, so
  the EAL's error budget is dominated by the IMFP fed into it.

- **Two findings from the depthprofiler project are recorded in the
  provenance table.** Where the circulating Si3N4 E_g of 5.3 eV comes
  from — or one step of it. The trail leads to Robertson, *J. Vac. Sci.
  Technol. B* **18**, 1785 (2000), which **adopts** the figure rather
  than producing it: its Table I lists 5.3 eV under a column headed
  "Gap", beside "calculated EA" and "Calculated CB offset", and the text
  says the table gives "the experimental values of their band gaps and
  electron affinities". What that paper calculates is the charge
  neutrality level, by tight binding. The 5.6–5.7 eV elsewhere is a
  measurement on CVD SiN/Si films (*Appl. Phys. Lett.* **87**, 102901
  (2005)), so the two differ by specimen and method — not as a
  calculation differs from an experiment, which is how it was first
  reported and is wrong. Both
  join `comparisons`; the entry stays `not_recorded` with an `asserted`
  origin, because identifying the source of a circulating figure is not
  evidence that the hand-entered value came from it — the same rule
  already applied to the TPP 1991 comparison. A citation trap is
  recorded beside them: the abstract of *J. Vac. Sci. Technol. A* **22**,
  1 (2004) reads as the source of 5.3 eV, but its body withholds the
  attribution. Separately, verified against the primary source: the 2019
  table prints M = 60.008 for SiO2 where the formula weight is 60.0843,
  0.127% low, while every other entry checked agrees to better than
  0.005% — a 29× outlier, propagated into SESSA v2.2.2. The bundled
  value is the formula weight and is unaffected. **No bundled value
  changed.**

- **The provenance table now records why the bundled parameters were
  *not* replaced with their published counterparts.** Five compounds
  have counterparts in the TPP series, and the natural next step was to
  adopt them. A third `investigation` record says why that was not done.
  The argument for it — feed a formula the parameter set it was fitted
  on, which would select the 1991 table — is refuted by the TPP-2M paper
  itself: Tanuma, Powell & Penn, *Surf. Interface Anal.* **21**, 165
  (1994), p. 170 derives the modified expression for β from the 27
  elements and 14 organic compounds and states that the 15 inorganic
  compounds "have been excluded from this analysis because the optical
  data on which their IMFPs are based are much less reliable than for
  the other two groups of materials". Neither generation was in that
  fit, so adopting one wholesale on that basis would be a preference
  rather than a correction — a conclusion about a **blanket** choice on
  fit-consistency grounds only, which leaves open any future change to
  an individual entry argued from its own primary source or an explicit
  phase specification. The size of the effect is recorded separately
  from the argument, because it does not carry it: substituting either
  set moves λ by at most 3.8% at 1 keV and 7.6% at 50 eV, and the
  yardstick is not the 18.9% group average but the per-compound RMS
  deviations the same paper tabulates (Table 8: SiC 3.2, SiO2 3.6,
  Si3N4 11.8, Al2O3 15.3, GaAs 39.6) — against which the differences are
  **about 3× below the formula's own error for SiC and SiO2**, the two
  with the smallest RMS there, not negligible. The record
  states its own limits: this settles a blanket replacement and not the
  merit of any individual value — Al2O3's E_g of 7.6 eV differs from
  both published figures with no recorded basis, and SiC remains
  unlabelled with an E_g implying a different polytype from its
  counterparts. **No bundled value changed.**

- **`CompoundDB` now reports where each bundled value came from.**
  `get_provenance(name)` returns a record per field, `get_comparisons(name)`
  the published values found later that disagree with it, and
  `get_investigations()` what was searched and what the search did not
  cover. The data lives in a new bundled table,
  `data/_cache/compounds_provenance.json`, deliberately **separate from
  the values**: `get_properties()` still returns the four numbers and
  nothing else, so no calculation sees a difference, and the CSV rebuild
  path — which knows only the numeric columns — cannot silently drop the
  provenance. The file is hand-authored and has no rebuild source.
  Three distinctions are kept apart because collapsing any of them
  states something untrue. **`availability` vs `origin`**: what is known
  about the basis for a value is not how the value came to be what it
  is. Almost every field is `not_recorded` with an `asserted` origin —
  a number was typed in and the basis was never written down — and a
  test being able to re-derive that number now does not make its origin
  `derived`. **No stored value is `derived`**: the one field this change
  set touched, the Si3N4 molecular weight, is `corrected`, because the
  commit repaired a digit transposition and left the fractional part
  untouched — the value is the one the original entry intended, not one
  authored here. Its record carries the previous value, the commit, and
  the check that settled it, including that the check used the pre-2009
  atomic weights those digits imply rather than IUPAC 2021, which gives
  140.283 (3 ppm away, immaterial to `U = N_v·ρ/M`). **A source vs a later
  comparison**: Shinotsuka *et al.* 2019 is not where SiO2's 2.2 g/cm³
  came from, so it appears under `comparisons`, never as an origin; a
  test fails if any entry with only a comparison acquires a `cited`
  origin. **A property of the material vs a fact about a search**: "no
  published counterpart" describes which three compilations were read,
  and is recorded with its limits under `investigation`. A `phase`
  record sits beside the value fields because density depends on it and
  the table has no phase label — `rutile` for TiO2 and `monoclinic` for
  HfO2 and ZrO2, each recording that the identification is an inference
  made here, but **`unknown` for GeO2**, whose two forms differ by about
  47% in density and which is therefore the largest unrecorded
  uncertainty in the table. What the ambiguity bears on is recorded and
  is not always density: for SiC the polytype densities differ by under
  1% while the band gaps span 2.31–3.26 eV. `tests/test_compound_provenance.py` (22
  tests) pins key parity with `compounds.json`, coverage of every field,
  a mandatory reason on every non-`known` state, the required members of
  a `derived`, `cited` or `corrected` origin, that a comparison reports
  agreement and disagreement accurately — some agree exactly, and an
  exact agreement with a table that carries no sources of its own is not
  corroboration — and that the values themselves are unchanged.

- **The CRLB utilities now state when their bound is a bound.**
  `voigtfit.crlb` presented `Var(θ̂) ≥ [g⁻¹]ᵢᵢ` as unconditional; the
  words *unbiased*, *bias* and *misspecification* did not appear in the
  file. The inequality needs an unbiased estimator of a correctly
  specified model and a non-singular Fisher matrix, and the module also
  conditions on everything outside θ — no background parameter enters
  the Fisher matrix, `mode='3d'` treats the Lorentzian widths as known,
  and the component count is assumed known. Three consequences are now
  written down at the point of use rather than left to be rediscovered:
  eigenvalues at or below `1e-12·λ_max` are inverted to **zero**, so in
  a strongly overlapped configuration the reported `crlb` *understates*
  the bound and can fall as the problem gets harder; `classify_solvability()`
  — which `process_multipeak()` attaches to every result — computes its
  meV figure from a default SNR of 100 and unit amplitudes, not from the
  data being fitted; and `efficiency_*` is moved by an aggregation
  artefact (variances averaged over squared averages of standard
  deviations), by an oracle relabelling step, and by a profile-normalisation
  mismatch between the generated spectra and the Fisher matrix, before
  any property of the solver enters. No returned number changes; the
  three defects named here are documented, not fixed. [Later in this
  release, under Fixed: the first is fixed — a singular direction now
  gives `inf` — and of the third, the aggregation and the normalisation
  mismatch are fixed while the relabelling step remains. The second
  stands.]

### Changed

- **Example 02 no longer implies MLX makes it faster.** `examples/README.md`
  said installing the `mlx` extra "accelerates example 02". At the
  example's 4,096 spectra a single fit call is dominated by one-off
  setup, and the printed time barely moves between backends; the GPU
  speedup (about an order of magnitude) appears from tens of thousands
  of spectra up. The README and the example's docstring now say so.

- **The TRMFP bundling question is settled: caller-supplied, by
  policy.** `docs/DATA_SOURCES.md` previously recorded that no
  redistribution permission for the Jablonski & Powell 2020
  supplementary TRMFP/albedo tables "has yet been documented"; it now
  records why none is expected without asking NIST: the tables are
  standard-reference-data lineage, where the Standard Reference Data
  Act (15 U.S.C. § 290e) makes the Secretary of Commerce's copyright
  notice statutory rather than boilerplate, and bundling would
  reproduce a curated database wholesale — the category the project's
  data-rights policy reserves for explicit permission. What a caller
  must supply instead (same unit, same material, same kinetic energy
  as the paired IMFP, source recorded) is now stated there and
  enforceable via `overlayer_eal_report`.

- `docs/elastic_scattering_sessa_comparison.md` records where the EAL
  relations stand against a controlled SESSA v2.2.2 series (elastic
  scattering toggled, everything else fixed): input-level albedo
  consistent by construction, analytic predictions (0.826–0.854 for Au
  at 7.4 keV) inside the numerical observable's spread — and why that
  is compatibility, not verification: the straight-line control
  recovers SESSA's own IMFP only to 1.7–9.2% and the fitted ratio
  moves by ±6% with the thickness window, so no accuracy figure is
  adopted from it.

- **The `/provenance` HDF5 schema design record is no longer published.**
  `docs/hdf5_provenance_phase_b1_design.md` was a dated internal working
  document — an approval and phase log, in the maintainer's working
  language, built on a non-public audit note it cited throughout — which
  the repository's own publication policy excludes. It moves to
  `docs/_internal/`. Five shipped modules cited it as their design
  contract; they now cite it the way this project already cites its
  non-public development log, and `CONTRIBUTING.md` documents that
  convention. The rules the note fixes are stated where they are
  implemented and asserted by `tests/test_provenance_schema.py`, so no
  behaviour, schema or test changed. Internal documents are now excluded
  by directory rather than by listing each filename in `.gitignore`,
  which had put those filenames in a public file and did not catch new
  ones.

- **Documentation only: `docs/DATA_SOURCES.md` now states where the
  `compounds.json` values actually came from.** The entry read "in-house
  curation" and "project-original selection", which described the
  *choice* of entries but implied a curation process the file never had.
  The values were hand-entered in 2020–2021 from Wikipedia and commonly
  quoted literature figures, with no per-entry source recorded — the
  absence of citations was already flagged, but not its cause. A new
  section separates the two questions the entry had run together: the
  rights position is clean (the set reproduces no published table, and
  is not derived from the TPP-series parameter compilations), while
  accuracy is weak and uneven. Five of the eleven compounds appear
  somewhere in that series — Al2O3, GaAs, SiC and SiO2 in Shinotsuka
  *et al.* 2019, and Si3N4 in Tanuma, Powell &amp; Penn 1991 — and where a
  published set exists the hand-entered parameters give λ within 2.6% of
  it, against the one generation compared per entry. TiO2, HfO2, ZrO2, Ta2O5, SrTiO3 and GeO2 appear in none of the
  three compilations checked, so no published parameter set is available
  there. A measured sensitivity table (TPP-2M at 1 keV, inside the
  fitted range) shows
  where this costs anything: ρ ±10% moves λ by 2–3% for most oxides but
  5% for HfO2, whose bundled 9.68 g/cm³ is the bulk monoclinic density
  and overestimates amorphous ALD films by 8–14%, biasing λ 3.5–6% in
  one direction. No bundled value changed.

### Fixed

- **The Voigt FWHM approximation is credited to the right paper and its
  accuracy claim is corrected.** `0.5346 f_L + sqrt(0.2166 f_L² + f_G²)`
  is the empirical fit of Olivero & Longbothum (1977,
  doi:10.1016/0022-4073(77)90161-3); `fisher_information`, `crlb` and
  `fisher_transform` credited it to Thompson et al. (1987), whose
  pseudo-Voigt polynomial is a different expression that the package
  also has and labels correctly. `lineshape.Voigt.fwhm` said "accurate to
  within 0.02% for all ratios" and `rank_diagnostics` "relative error
  < 0.02 %". Measured against the exact half-maximum width, the largest
  error is 2.37×10⁻⁴, at f_L/f_G = 0.29 (exact for a Gaussian, 3×10⁻⁶ for
  a Lorentzian), the maximum Wang et al. (2022,
  doi:10.3390/math10020210) also report. About 0.02 % is what Olivero &
  Longbothum state for this expression — the simpler of their two fits;
  their 0.01 % belongs to the other — so it is the right size but not a
  bound. The docstrings now give both figures and keep the two fits
  apart, and a test pins the maximum. Docstrings only; no returned number
  changes.

- **CI now tests Python 3.11.** The matrix jobs named "Python 3.11" ran
  3.12: `.python-version` pins 3.12 for development and uv follows it, so
  the 3.11 interpreter the job installed was never used. Workflow and pin
  have had that shape since the first commit of the public history, and
  the pytest header of the runs checked reads 3.12, so the 0.1.0 notes'
  "CI on … Python 3.11/3.12" was true of the job names only. The jobs now set `UV_PYTHON` from
  the matrix and assert the interpreter they run. The first real run,
  Linux and macOS on 3.11.16, passed the whole suite; no 3.11
  incompatibility was found.

- **`FastFitConfig(use_mlx=False)` now applies to multi-component fits.**
  With two or more components, `FastVoigtFitter` routes to the multipeak
  solver, which chose its backend from whether MLX was usable and
  ignored the flag, so `use_mlx=False` still ran on the GPU. The flag
  now reaches it: `HybridPipeline.process_multipeak` passes its own
  `use_mlx`, and `process_multipeak`, `solve_multipeak_chunked` and
  `solve_alternating_projection` take a `use_mlx` keyword (default
  `True`, so callers that do not pass it are unchanged). With MLX
  installed, a 2-state fit of 262,144 spectra now takes ~1 s with
  `use_mlx=False` (NumPy) against ~70 ms with MLX, where both used to
  take the MLX time. With `use_mlx=False`, the MLX-only options
  `fit_gamma` and `newton_exact` raise `NotImplementedError`, as on
  hosts without MLX.

- **`background.tougaard` no longer calls its model "3-parameter".**
  The module docstring described the universal loss cross-section
  `B·T/(C+T²)²` as the "universal 3-parameter Tougaard" background. It
  is the two-parameter Universal form; the three-parameter form is a
  different function, `B·T/[(C−T²)²+D·T²]`. The docstring now names
  the form, says that `B` is set by matching the signal at the
  high-loss end rather than taken from the literature and that `C` can
  be overridden, and states the
  validity limits by loss-cross-section FWHM (accurate ≳20 eV; near-peak
  accuracy drops at 10–15 eV; three-parameter form better ≲5 eV), which
  matter for narrow-plasmon materials such as Si. The computation is
  unchanged.

- **`data.angular_correction` documented two different reference axes
  for the same parameter, and the unpolarized path needed the one the
  module docstring did not teach.** `L_unpolarized` measures its angle
  α from the beam's *propagation direction* **k**, but the module's
  "Which angle is which" section defined the derived angle as running
  from the direction *toward the source* and gave the rule
  `ψ = α_xray + θ` to build it. The two are supplements, so
  `cos α = −cos ψ` and the non-dipole term
  `(δ + γ/2·sin²α)·cos α` **inverts exactly** between them — the error
  is precisely twice that term. Nothing caught it: `L_dipole` is even
  under `cos → −cos` and comes back unchanged to within rounding, both
  magnitudes are unremarkable (83° against 97° for the documented
  sketch), and no constant in the suite fixed which axis the derived
  angle was measured from. Following the module docstring for a
  lab-source geometry therefore produced a correction with the
  forward/backward asymmetry the wrong way round.
  `xray_from_normal_deg` is now documented, for the unpolarized entry
  point, as **κ, the propagation direction from the outward normal**,
  with `α = κ − θ` and κ obtained by *reversing* the source's signed
  position `σ_s` (`σ_s + 180°` if `σ_s ≤ 0`, else `σ_s − 180°`) — not
  by negating it and not by taking its supplement, both of which give a
  different and wrong κ. A beam that enters the sample always has
  `|κ| > 90°`, so `angular_distribution_unpolarized` now warns when the
  value passed fails that — which is exactly what happens if the
  source's own angle is passed instead. **No returned number changed**
  (verified byte-identical across the public surface): the warning is
  advisory and the formulae are untouched. Callers of `L_dipole` are
  unaffected in every case; the polarized `L_full` convention remains
  open and out of scope, and `angular_distribution` takes ψ under the
  same parameter name — which its own docstring, and `docs/API.md`,
  now state explicitly.
  `docs/API.md` carried the same repudiated rule and is corrected with
  it. The convention is pinned by carrying out the polarization average
  the module claims — over randomised β, γ and δ, including negative
  values — which lands on α measured from k for *any* parameters. The
  seductive shortcut, "forward emission is enhanced", is not used and is
  now warned against: `δ + γ/2·sin²α` goes negative below 90° — forward
  emission *suppressed* — on **35.3% of the (element, orbital, energy)
  rows** of the bundled tables, 71.9% of the distinct subshells at one
  energy or more, with Tm 2p3/2 at 9.25 keV pinned as a worked
  counter-example. `γ > 0` is not sufficient either, since δ can
  reverse the sign alone on 21.4% of rows. Those fractions are
  recomputed from the bundled tables by a test, under a stated
  definition, rather than quoted.

- **`voigtfit.crlb` decided identifiability from a quantity that
  depended on the amplitude unit.** The Fisher matrix mixes units — the
  amplitude block is in area units, `dE` and `dsigma` in eV — so
  thresholding its eigenvalues asks a question about the
  parameterisation rather than about the physics: `A → cA` sends
  `g → D g D` with `D` diagonal, which is not a similarity transform, so
  the spectrum and any rank decision taken from it move with `c` while
  `[g⁻¹]ᵢᵢ` transforms correctly. `crlb_grid_sweep()` sets the amplitude
  from `snr²`, putting that defect directly on its own SNR axis: two
  peaks at overlap 0.5 reported `crlb_dE` of
  `[4.82e-1, 5.36e-2, inf, 2.87e-6, 2.59e-7]` across SNR 10…1000 —
  infinite at 100, then finite and 186× too small — for a configuration
  whose correlation-matrix condition number is 2.48e4 at every point.
  The same ladder now reads `[4.82e-1, 5.36e-2, 4.82e-3, 5.36e-4,
  4.82e-5]`, monotone and following `1/SNR²` to six digits. The rank
  decision and the inversion are now taken on the correlation matrix
  `C = g/outer(d,d)` and mapped back by `diag(inv(C))/d²`, which is
  algebraically identical to `diag(inv(g))` — the bound is evaluated in
  scaled coordinates, not redefined. **The justification is invariance,
  not conditioning.** Holding the rank threshold fixed and varying only
  the matrix, the eigen-route residual `‖gM−I‖/√n` at three peaks,
  overlap 0.3 does improve away from amplitude 1 — 6.8e-5 → 4.0e-6 at
  amplitude 1e-2, 1.1e-2 → 8.9e-5 at 1e2, 3.3e-1 → 7.8e-4 at 1e3 — but
  it costs about 1.5× at amplitude 1, and a plain `np.linalg.inv(g)` is
  comparable or better at all four points (5.6e-6, 4.2e-7, 1.9e-5,
  3.1e-4). What changes is that the rank decision no longer moves with
  the units. `condition_number` is now this scale-free one; it differs
  from the old value by at most 2.4% at amplitude 1 across the
  configurations swept here, and is invariant where the old one swung
  four orders of magnitude. The rank threshold is now `n·eps` relative,
  the convention of `np.linalg.matrix_rank`,
  instead of a hand-picked `1e-12` that was three orders more
  conservative than double precision and called configurations
  unbounded whose bound is computable — four peaks at overlap 0.3 have
  `cond(C) = 3.5e13` and, by the route this module uses, an inverse
  residual of 1.3e-3 to 2.4e-3 depending on the energy grid. Across a
  140-configuration grid — `n_comp` 2–6 × overlap
  {0.2, 0.3, 0.5, 0.8, 1.0, 1.5, 3.0} × `noise_std`
  {1e-1, 1e-2, 1e-4, 1e-6}, amplitude 1, Gaussian, `n_energy` 256,
  padding 5 FWHM — every configuration that was full rank stays full
  rank: none is bit-identical, as two distinct float64 code paths would
  not be, but the median relative difference is 2.4e-13, 88 of 112 agree
  to better than 1e-9, and the largest is 3.3e-5. All 28 rank changes
  are toward *fewer* null directions — an observation on that grid, not
  a guarantee: `cond(C) ≤ cond(g)` does not hold in general, and at
  σ=1, γ=0.02, three peaks at overlap 0.5 it is the other way round
  (3.53e7 against 4.24e7). The invariance of the rank decision does not
  depend on which is smaller.

  The projection half of the same decision was corrected too.
  `crlb = inf` is applied to a parameter whose axis projects onto the
  null space above a fixed tolerance, and that tolerance sat *inside*
  the band where coupled axes live, so an axis participating at the
  5e-12 level was read as decoupled and kept a finite bound lifted from
  the truncated pseudo-inverse — and which axis it was moved with
  `noise_std`, a scalar that multiplies the Fisher matrix and cannot
  change identifiability. Measured at σ=0.5, γ=0.3, axes coupled into a
  degeneracy project between 5.5e-12 and 5.0e-01, while genuinely
  decoupled ones — two nearly coincident peaks plus a third 3 to 30
  FWHM away, whose parameters stay estimable and must keep a finite
  bound — stay at or below 8.8e-20. The tolerance moves from `1e-10` to
  `1e-15`, near the geometric middle of that eight-order gap. Across 53
  rank-deficient configurations no coupled axis now escapes as finite,
  and the distant peak in the decoupled family still does.

  Two returned arrays change meaning and are worth naming separately:
  `eigenvalues`/`eigenvectors` are now the correlation matrix's, since
  those are what the rank decision is taken on, and `crlb_pseudo` is
  `diag(pinv(C))/d²`. Pseudo-inversion does not commute with diagonal
  scaling, so on the rank-deficient branch `crlb_pseudo` differs from
  `diag(pinv(g))` by anything from a couple of percent to nine orders of
  magnitude; maps of the old and new arrays are not interchangeable.

  This completes the fix begun in the earlier entry "`voigtfit.crlb`
  reported a small bound where it should have reported no bound at all"
  (further down: entries are newest first), which reported
  `inf` from the same unit-dependent test and so removed the
  understatement at one grid point while leaving it elsewhere.

- **Breaking: `clear_cache()` now raises. It deleted shipped reference
  data, and `regenerate_cache()` could not put it back.** `clear_cache()` unlinked
  every `*.json` under `data/_cache/` — the package's own bundled
  tables. `regenerate_cache()` called it first and then rebuilt only
  five of the seven: `scofield.json` and `trzhaskovskaya.json` were
  absent from its list, so they were deleted with nothing to restore
  them, after which `CrossSection` silently fell back to an **empty
  table** rather than reporting the loss. The loader change (the next
  entry, "Deleting a bundled reference table no longer rebuilds it") made
  it worse, turning a partial loss into a total one — the first loader
  now raises, so all seven files were gone and none rebuilt. Both
  functions are Supported-tier, so the names stay: `clear_cache()` now
  raises and explains why deleting shipped data has no correct use, and
  `regenerate_cache()` requires the same `TOYOMACRO_REGENERATE_DATA`
  opt-in, **never deletes first**, writes each table in place only if
  its source is available, keeps the shipped copy otherwise, and returns
  a per-table report naming the two it does not handle instead of
  omitting them silently. It also warns immediately **before** each
  overwrite, which the README and docstrings promised but the code did
  not do — the opt-in alone is a poor signal, since an environment
  variable set once in a shell persists; a test turns the warning into
  an error and asserts nothing was written.
  `src/toyomacro/data/_cache/README.md`
  described these files as regenerable build artifacts that should not
  be hand-edited, which was the opposite of the policy; it now says what
  they are.

- **Deleting a bundled reference table no longer rebuilds it, silently,
  from a CSV that is not in this repository.** The tables under
  `data/_cache/` are shipped, reviewed data; the loaders treated them as
  a regenerable cache, and `docs/DATA_SOURCES.md` documented deleting
  one as the way to rebuild it. On the maintainer's machine that path
  returns a **different dataset**: 166 compound entries instead of 109,
  **no `Si3N4`** — the CSV splits it by phase under other names, so
  `CompoundDB.get_properties("Si3N4")` would begin returning `None` —
  and different parameters for Al2O3, GaAs, SiC and SiO2, the four with
  published counterparts. Any of those may be the right change; none
  should arrive because a file was deleted, least of all in the one
  category the project requires an independent audit for. A missing
  table now raises `FileNotFoundError` naming the file and the opt-in;
  setting `TOYOMACRO_REGENERATE_DATA=1` rebuilds it and warns that the
  result is unreviewed. Public installs are unaffected either way — the
  CSVs have never shipped, so that path could only ever fail. Measured
  while checking the scope: `cross_section.json` and
  `binding_energy.json` still match their CSVs exactly, so
  `compounds.json` was the only table that had actually diverged.
  `tests/test_bundled_table_loading.py` covers all three.

- **`compounds.json` gave Si3N4 a molecular weight of 104.28346 g/mol;
  the correct value is 140.28346.** A digit transposition, and the only
  one in the table — the other ten compounds agree with their formula
  weights to better than 0.011%, and the 85 elements that have a
  standard atomic weight agree with it to better than 0.1%. It was not
  cosmetic: TPP-2M combines the parameters as `U = N_v·ρ/M`, so an M
  that is 26% low inflates U by 34% and the reported IMFP by **+25.8% at
  50 eV, +20% at 100 eV and +11.5% at 2 keV** — the whole range the
  formula was fitted over. Anything that took Si3N4 parameters from
  `CompoundDB` and passed them to `IMFP.tpp2m()` or `sampling_depth()`
  was affected, including the `calculate_sensitivity` tool of the
  bundled MCP server; explicitly passed parameters were not. The 1991
  paper corroborates the correction independently: inverting the
  `E_p = 28.8·√(N_v·ρ/M)` printed with its Table 5 gives M ≈ 140.4 g/mol
  for Si3N4. The project's upstream table already carried 140.2833, so
  only the bundled cache was stale.
  `tests/test_compound_parameters.py` (25 tests) now derives every
  compound's molecular weight from its chemical formula, checks the
  element entries against IUPAC values, and checks that N_v is counted
  per molecule to match — the coherence a mistyped constant breaks;
  reintroducing 104.28346 fails two of them. No other bundled value
  changed.

- **`voigtfit.crlb` reported a small bound where it should have
  reported no bound at all.** `compute_multipeak_fisher()` never
  inverted the Fisher matrix; it built a pseudo-inverse with eigenvalues
  at or below `1e-12·λ_max` sent to zero, so a direction carrying no
  information contributed **nothing** to the diagonal instead of
  diverging. The reported `crlb` was therefore *smaller* than the true
  bound exactly where the configuration was hardest, and it fell as the
  problem got worse. The consequence reached users: `process_multipeak()`
  attaches a `SolvabilityInfo` to every result, and a heavily overlapped
  configuration at high SNR — where the individual centres are not
  identifiable at all — could be classified **EASY**, "meV precision,
  well-resolved". It is now IMPOSSIBLE. (This entry originally quoted
  specific null-space dimensions, a 26× drop and an EASY classification
  at four peaks / overlap 0.2 / SNR 1e6. Those figures described the
  rank test as it stood at that commit; the entry above replaced that
  test, so they no longer reproduce and have been removed rather than
  left to contradict it. The live demonstration is pinned in
  `TestSingularFisher`.) `crlb` entries are `inf` for any
  parameter whose axis projects onto the numerical null space, flagged
  in the new `unbounded` mask and counted by `null_space_dim`; the
  previous diagonal remains available as `crlb_pseudo`, documented as a
  regularized diagnostic and explicitly not a bound. Full-rank
  configurations are unaffected: `crlb` and `crlb_pseudo` are identical
  there, and every existing test passes unchanged. Downstream, an
  infinite bound propagates to `classify_solvability()` (IMPOSSIBLE) and
  to `efficiency_*` (`inf`), which is the correct answer rather than a
  failure — there is no efficiency to quote against an unbounded target.

- **`voigtfit.crlb` efficiency is now the mean of per-component
  efficiencies, and the oracle step behind it is visible.** The ratio
  was `mean_k(CRLB_k) / (mean_k RMSE_k)²` — a mean of variances over the
  square of a mean of standard deviations — which by Jensen exceeds 1
  for an estimator that attains the bound in every component, unless the
  per-component bounds happen to be equal. At σ=0.5, γ=0.3 that ideal
  value is 1.16 for three peaks at overlap 0.3 and 1.51 for five at
  overlap 0.5, i.e. the artefact is largest exactly where the harness is
  used, and it was indistinguishable from the effects being measured.
  The equal-bounds case returns 1.000, which is why the well-separated
  two-peak smoke test never saw it. `mean_efficiency()` now computes
  `mean_k(CRLB_k / RMSE_k²)`; it is a module-level function so the
  property can be asserted directly rather than only through a solver
  run. Separately, the RMSE behind these numbers is computed after
  `_correct_swaps_ncomp()`, which chooses the component permutation
  minimising error **against the ground truth** — an oracle no estimator
  has, applied to 16–96% of spectra at the overlaps this harness sweeps.
  It remains the primary figure, because without it the RMSE at high
  overlap is dominated by label permutation rather than estimation
  error, but `efficiency_*_unmatched` now reports the same comparison in
  the solver's own component order, and `swap_fraction` sits beside it.
  At the module's own defaults the aggregation change is worth −3% to
  +1%, but the oracle is not small: it raises `efficiency_dE` by 98.7%
  for two peaks at overlap 0.5, 13.6% for five at overlap 0.5, and 6.2%
  for two at overlap 0.8. An earlier draft of this entry said "0–12%"
  and called both "corrections of meaning more than of magnitude"; that
  range came from a reduced grid and does not hold. It survives in the
  message of commit `4b480b6`, which was already published and is left
  as written.
  `EfficiencyResult` also exposes `rmse_*_per` so no averaging is
  hidden. The remaining upstream defect — singular directions inverted
  to zero rather than diverging — is unchanged. [Fixed since, in this
  release: the two `voigtfit.crlb` entries above.]

- **`voigtfit.crlb.compute_efficiency_point()` measured its spectra and
  its bound in different amplitude conventions.** The synthetic spectra
  were generated peak-normalised (`generate_ncomp_spectra` defaults to
  `peak_normalize=True`, so amplitude 1.0 means peak height 1) while
  both the Fisher matrix and the solver's own basis are area-normalised
  — `Re[w]/(σ√(2π))`, i.e. amplitude 1.0 means unit integrated area.
  Two things followed. The recorded ground-truth amplitude was wrong by
  `1/V_max - 1`, so `rmse_amp` measured that offset rather than any
  estimator error: 0.917 where 0.0025 was right, at σ=0.5, γ=0.3,
  n_comp=2, SNR 500. And `noise_std` was taken from the stronger
  generated spectra while the Fisher matrix was built from the weaker
  modelled one, inflating every CRLB by the square of the amplitude
  ratio — 2.99× measured over that ensemble, against a single-peak
  nominal `(1/V_max)²` of 3.64; the two differ because the ensemble
  jitters σ, and the figure is configuration-dependent in any case. The
  generator call now passes
  `peak_normalize=False`; nothing else moved. **Every `efficiency_*`
  number this function has ever reported was affected**, in both
  directions: the same well-separated case returned 2.04 before the fix
  and 0.598 after, so the ratio had been sitting above the bound it is
  measured against. The guard was `assert efficiency_dE > 0.01`, which
  is one-sided and could not see an inflated value; it is now a
  two-sided bracket plus an amplitude-bias assertion, both set from
  measurement and verified to fail when the defect is reintroduced
  (0.917 against a 0.05 ceiling, 2.036 against a 1.5 one). The margins
  are not equal: 19.8× on the amplitude assertion, 2.51× on the upper
  end of the efficiency bracket, which is deliberately loose while the
  artefacts in that ratio remain. Two further artefacts in the same ratio — the
  aggregation formula and an oracle relabelling step — remain
  documented and unfixed. [The aggregation formula is fixed since, in
  this release: the entry above. The relabelling step remains.]

## [0.1.0] - 2026-08-25

The public history starts with a squashed commit of 2026-07-07. The
`v0.1.0` tag is on a commit of 2026-07-31; the release was published and
archived on Zenodo on 2026-08-25
([10.5281/zenodo.22092077](https://doi.org/10.5281/zenodo.22092077)).

The changes below were made between that first commit and the tag and
are part of v0.1.0. In the file that shipped with the tag they were
still listed under "Unreleased"; they are moved here unedited.

### Added

- **`AngularCorrection` now warns when the x-ray incidence angle was
  never stated.** `angular_distribution()` and
  `angular_distribution_unpolarized()` default `xray_from_normal_deg` to
  88°, which is a placeholder for a grazing-incidence geometry and not a
  property of anyone's instrument. Leaving it in place emits a
  `UserWarning`; passing `88.0` explicitly does not, so "I checked" and
  "I never thought about it" are no longer indistinguishable. The
  default is **unchanged** and no returned number moves. It matters
  because the assumption sets the *shape* of the angular dependence, not
  its scale: over one 51°–9° emission fan the peak-to-peak spread of
  `L_dipole` relative to its mean is 85% at 88° incidence, 194% at 60°
  and 216% at 55°.

- The angle conventions are now written down where they are used — a
  geometry sketch and a table of θ (measured), `xray_from_normal`
  (instrument) and ψ (derived) in `docs/API.md` and the module
  docstring, plus the warning that `L_dipole`/`L_unpolarized` take the
  *derived* angle. Handing them θ returns a plausible wrong number
  instead of raising: for β = 1.9255 and θ = 8.78° that is 0.0709 where
  1.4309 is correct, a factor of 20 between two unremarkable values.
  `angular_distribution()` already takes θ and derives ψ itself; it is
  now documented as the entry point rather than a variant.
  `tests/test_angular_geometry.py` (16 tests) pins all of it.

- The Scofield summation convention is now checked against a number the
  source states rather than against our own arithmetic. Table A2 of
  UCRL-51326 prints TOTAL and K/L/M SHELL columns beside the individual
  subshells; those columns are **not** in the bundled JSON, which stores
  j-resolved subshells only, so summing our stored Si subshells and
  comparing against them cannot be satisfied by the data agreeing with
  itself. They agree to ~1.4×10⁻⁵ relative — the source's own five-figure
  rounding — at both 1.0 and 1.5 keV, and the sum is verified to reject
  returning one j component (19% off), dropping a doublet (0.9%), a
  0.1% drift in a single subshell, and re-weighting by degeneracy on top
  of Scofield's already-included fractional occupancies (130%). No
  implementation change was needed; this records agreement that was
  previously untested.

- `CrossSection.unit_info(table)` reports the unit *and how well
  established it is*: `unit`, `inferred_unit`, `status`,
  `values_rescaled`, plus a `note` where inferred. The three tables are
  not on a common scale — Trzhaskovskaya runs ~10³ above the megabarn
  tables — and its unit has not been read from the ADNDT 77/82 table
  heading, so `unit` stays `None`, the candidate sits in
  `inferred_unit`, and **no conversion factor is offered**. Stored values
  are never rescaled on an inference. The 2018/2019 tables were checked
  separately rather than inheriting that inference: the UCL
  digitization's own sheet states kb explicitly, and that those σ are
  for completely filled subshells. Recorded in `docs/DATA_SOURCES.md`.

- The MCP `calculate_sensitivity` result carries the unit with its
  status intact — `cross_section_unit`, `cross_section_inferred_unit`,
  `cross_section_unit_status`, `sensitivity_unit`,
  `sensitivity_inferred_unit` — so an inferred unit cannot be collapsed
  into a single confirmed-looking string at the layer where an agent
  would act on it.

- **Experimental** `toyomacro.data.elastic_scattering`: overlayer-thickness
  effective attenuation length from the single-scattering albedo
  ω = IMFP/(IMFP+TRMFP), with a required `model` keyword selecting the
  published slope (Jablonski & Powell 2020 Eq. 20 for unpolarized x rays,
  Eq. 62 for linearly polarized HAXPES — a 2.4% difference for gold at
  7.4 keV, so there is no default). Both lengths are caller-supplied; no
  TRMFP or albedo tables are bundled. Scope is overlayer thickness only —
  mean escape depth, information depth and marker depth follow different
  slopes and are not implemented.

- CUDA backend proof-of-concept and validation record
  (`docs/CUDA_BACKEND_POC.md`): the MLX↔NumPy parity suite run against
  MLX's CUDA backend on an RTX 5070 Laptop under WSL2, plus the
  throughput/precision baseline, the TF32-by-default finding, the
  batch > 65,535 multipeak crash, and the four upstream MLX issues filed
  from it (`docs/upstream-issues/`). Validation only — CUDA is **not** a
  supported installation target and no `[cuda]` extra ships.

- **Experimental** `newton_jacobian_mode` on the multipeak solver
  (`"raw"` | `"kaufman"` | `"golub_pereyra"` | `"gp_lm"`): compact
  Golub-Pereyra normal equations (no projector, no inverse; one
  multi-RHS Gram solve) with a scaled-diagonal Levenberg-Marquardt
  safeguard and per-spectrum accept/reject (`gp_lm`), plus a float64
  QR-based Jacobian verification layer and diagnostics
  (`MultiPeakResult.gp_diagnostics`). The default `"raw"` path is
  unchanged and byte-identical; non-raw modes are experimental and
  outside the public API stability guarantee — their names, defaults,
  and diagnostics may change in any release. See
  `src/toyomacro/voigtfit/benchmarks/GP_LM_HARDENING_REPORT.md`.

- Machine-readable benchmark provenance records
  (`paper/figures/results/`): kernel throughput (median + range +
  environment + per-repetition timings) and a same-problem
  scipy/lmfit comparison benchmark
  (`toyomacro.voigtfit.benchmarks.solver_comparison_benchmark`).

- MLX capability API: `mlx_installed()` / `mlx_usable()` /
  `require_mlx()`; the package now distinguishes "MLX installed"
  from "MLX can execute work" and falls back to NumPy on headless
  or virtualized macOS. `TOYOMACRO_DISABLE_MLX=1` forces the NumPy
  backend.

- Noise-semantics helpers `level_to_peak_snr` / `level_to_peak_lambda`
  with tests pinning the sampler's statistics to the documented
  conversions.

- Core API reference (`docs/API.md`), related-software survey
  (`docs/RELATED_SOFTWARE.md`), measured-data schema
  (`examples/data/README.md`), test inventory (`tests/README.md`),
  `CITATION.cff`, and this changelog.

### Changed

- **Documentation only: "Stage 2" now says what it is and what it is
  for.** Two unrelated constructions here have two phases, and both were
  written "2-Stage": the Stage 1 / Stage 2 screening pipeline, and the
  γ-calibrated Dict3D → Dict2D solver, which contains no Stage 2. The
  latter is now "two-phase" throughout, with the distinction stated
  where a reader meets either. Stage 2 itself is described consistently
  as a **legacy compatibility fallback** that may change in a future
  release: `enable_stage2` still defaults to `True` so existing callers
  keep their behaviour — a bare `HybridPipeline(cache)` does route its
  anomalous spectra through it — while the 4-step and adaptive
  dictionary solvers are the recommended route for new code. No
  identifier, default, or executable line changed; the parsed source is
  identical once docstrings are removed.

- **TPP-2M IMFP provenance and validity limits are now stated**
  (`data/imfp.py`, `docs/API.md`, `docs/DATA_SOURCES.md`). The formula
  itself is unchanged and every returned value inside the documented
  domain is bit-identical. What was missing was the surrounding
  contract: the source paper fits Eqn (3) over **50–2000 eV** and states
  it should not be used above 2000 eV, with the largest deviations below
  200 eV — yet the package's own examples apply it at Ga Kα HAXPES
  energies with no caveat. Now documented, together with the equation
  numbers used, the units (Eqn (3) is in Ångströms, the API returns nm),
  the definition of the energy argument (kinetic energy in the solid;
  nothing subtracted internally), `Eg = 0` for conductors, and the fact
  that `CompoundDB` material parameters are a separate input with
  separate provenance. `data.imfp.TPP2M_FITTED_RANGE_EV` exports the
  bounds; they are **not** enforced, since HAXPES extrapolation is a
  legitimate use — the same authors later reported TPP-2M "useful for
  energies between 50 eV and 30 keV" (Shinotsuka et al., *Surf.
  Interface Anal.* **47**, 871 (2015)). What that paper adds and this
  module does *not* implement is the relativistic form for higher
  energies; omitting its α(T) factor overestimates the IMFP by ~1.8% at
  7.4 keV and ~7% at 30 keV, one-sided and growing with energy. Now
  documented and pinned by test.

- `IMFP.tpp2m()` and `IMFP.sampling_depth()` now reject non-physical
  input with a `ValueError` naming the offending argument, instead of
  surfacing a bare `math domain error` (E ≤ 0, ρ ≤ 0) or
  `ZeroDivisionError` (M_w = 0). `sampling_depth()` also rejects
  `fraction` outside [0, 1). A non-positive modified-Bethe bracket —
  reachable below 38.4 eV for three very high density entries (Sg, Bh,
  Hs), where Eqn (3) would otherwise hand back a *negative* mean free
  path — now raises rather than returning it. The guard is one-sided:
  just above that root the formula returns absurdly large positive
  values instead, which is documented but not caught. Both regimes are
  well below the 50 eV fit floor.

- The MCP `calculate_sensitivity` tool now returns `imfp_model`,
  `imfp_fitted_range_eV` and `imfp_extrapolated` alongside `imfp_nm`.
  Its default photon energy is a HAXPES line, so its *default* call was
  returning a TPP-2M value four times beyond the source's stated
  ceiling with nothing in the response to say so.

- **Sensitivity-factor terminology is now stated precisely**
  (`data/cross_section.py`, `data/transmission.py`, `mcp_server.py`,
  `docs/API.md`, `examples/03_quantification.py`, README). No formula,
  coefficient or returned number changed. What changed is what the
  package claims those numbers are. `CrossSection.get_rsf()` returns a
  photoionization-cross-section ratio σ₁/σ₂ against a reference line;
  despite the historical method name it is not a complete relative
  sensitivity factor and not an average-matrix RSF. The `σ × IMFP`
  product from `calculate_sensitivity` and
  `examples/03_quantification.py` is likewise a *simplified intrinsic*
  sensitivity — the example previously called it "AMRSF-equivalent",
  which it is not. Both omit analyzer transmission, detector response,
  elastic-scattering/EAL corrections, the photoelectron angular
  distribution, x-ray polarization and the source/analyzer geometry.
  Subshell occupancy is **not** among the omissions — it is already
  carried by the tabulated cross-sections — and is named as such, so
  that no one adds it a second time. No complete AMRSF is assembled and
  no third-party AMRSF table is bundled. `docs/API.md` §5 now gives the
  AMRSF composition, and a table of which factors have implementations
  here and at what stability tier — σ and `IMFP` supported,
  `AngularCorrection` and `elastic_scattering` experimental — versus
  what composing them still would not reproduce. The method name is
  retained for backward compatibility; renaming is deferred.

- Analyzer transmission documentation now warns against applying the
  correction twice (`data/transmission.py`, `docs/API.md` §5). The two
  equivalent workflows — correcting the spectrum, or correcting the
  sensitivity — are spelled out with the explicit statement that doing
  both applies T twice, an energy-dependent error that does not cancel
  between lines. The `× 1000` factor is identified as the mSr→Sr
  conversion for these particular curves rather than a universal
  constant, and the endpoint clamp is flagged as extrapolation in all
  but name at HAXPES ratios. Transmission data remains instrument- and
  configuration-specific and is **not** bundled; the module is an
  adapter for curves the user is authorized to use.

- The MCP `calculate_sensitivity` result now names its own provenance:
  `cross_section_table` (the table actually used — the docstring
  claimed Scofield while the call resolves the process default, Yeh &
  Lindau, a 43% difference for Si 2p at Al Kα and 30–39% in the O/Si
  *ratio* that quantification actually uses) and `sensitivity_model` (a
  one-line statement of what the number excludes).
  `examples/03_quantification.py` carried the same incorrect Scofield
  attribution and is corrected. Also added
  `cross_section_table_range_eV` and `cross_section_extrapolated`: the
  IMFP already carried an extrapolation flag, and flagging only the IMFP
  implied the cross-section was on firmer ground at the same energy. It
  is not — Yeh & Lindau stops at 8047.8 eV, so the tool's own 9251.7 eV
  default extrapolates **both** factors. The new flag is one-sided and
  says so: out-of-range is certainly extrapolated, in-range is not a
  guarantee for a sparsely tabulated orbital. Numerical values are
  unaffected.

- Every magnitude `docs/API.md` §5 quotes for the cross-section tables is
  now pinned by `tests/test_cross_section_spin_orbit_limits.py`, and
  pinned **over the population** the claim describes rather than over
  exemplars. Five audit rounds found numbers in that section that had
  been measured on a few lines and written as general — one of them
  inside the test written to prevent the previous one. The rule going
  forward is that a magnitude in §5 is pinned by a test over its own
  population, or it does not appear there. **Known gap**: the §5
  magnitudes inherited from the IMFP change — the 1.8%/7% relativistic
  α(T) figures, the 18.9% RMS for inorganic compounds, and the
  −0.71/−0.03/−0.26 transmission power-law exponents — are *not* pinned.
  They were audited in their own change set; extending the rule to them
  is deferred rather than silently skipped.

- `AngularCorrection` is now documented, and documented as
  **experimental** (`docs/API.md` §5). It was a public export named
  nowhere in the docs while §5 listed the angular/polarization factor it
  implements as an AMRSF ingredient. It does not meet the Supported bar:
  no tests, no example. Its β/γ/δ grid also starts at 1500 eV and
  lookups below that clamp to the edge value rather than refusing, so
  Al Kα at 1486.6 eV silently returns the 1500 eV parameters — now
  stated, and unflagged in the return value.

- MLX capability messaging is now device-neutral. `mlx_usable()` probes
  MLX's default device and always did; the docstrings and
  `require_mlx()` errors wrongly described it as looking for a Metal
  device and told callers MLX was "Apple Silicon only" — false, and a
  dead end for non-Apple users. Detection behavior is unchanged.

- README and `docs/API.md` now state the backend boundary explicitly:
  NumPy and Apple Metal supported, CUDA experimentally validated with
  its caveats (TF32 default, the 65,535-batch multipeak crash, no CI)
  rather than left unmentioned.

- Public CLI surface reduced to implemented, distributed commands:
  `gui` (private companion layer, not installed by this package) and
  `fit` (placeholder) are no longer registered; `import` and `convert`
  are unchanged. Running `toyomacro` with no arguments now prints help
  and exits successfully instead of attempting to launch a GUI. This is
  a public-boundary decision, not a feature removal: fitting remains
  fully available through the Python APIs (`AutoFitter`, `BatchFitter`,
  `FastVoigtFitter`, `VarProFitter`); a `fit` command may return once
  its data schema is defined, and a `gui` command if a distributable
  companion product exists.

- Single version source: `pyproject.toml` — `toyomacro.__version__`,
  `toyomacro.voigtfit.__version__`, and the CLI `--version` all
  derive from package metadata (previously the voigtfit subpackage
  reported an independent 0.6.0).

- Figure 1 (paper) no longer labels reference constants as measured;
  measurement bars require a live run or a committed record.

- Figure 2 (paper) x-axis changed from the misleading "Poisson λ" to
  peak-count SNR; the collapse criterion is now stated physically
  (peak signal = shot noise at SNR ≈ 1).

- `mx.compile` calls moved from import time to first call
  (`LazyCompiled`), so importing the package never touches the Metal
  compiler.

- JOSS paper restructured (State of the field, Software design,
  Research impact statement, AI usage disclosure sections added).

### Removed

- **Breaking:** a j-resolved request against a table that stores only
  bare subshells now returns `None` instead of a fabricated value.
  Yeh–Lindau is the **default** table and carries no j-resolved key for
  any of its 105 elements, so `CrossSection.lookup('Au', '4f7/2', hv)`
  with no `table=` argument is now `None`; previously it fell through to
  the cross-element log(Z) fit and returned roughly the *whole* shell,
  so summing two components double-counted by ~2×. Splitting a total by
  an assumed branching ratio is not available: the statistical ratio is
  not exact (Scofield's own Si 2p3/2 : 2p1/2 is 1.966) and a split value
  would be indistinguishable from a tabulated one. Ask `scofield` or
  `trzhaskovskaya` for j-resolved values, or use the bare label.

- `CrossSection.unit()` was **not** published, deliberately. A method
  returning a bare `'kb'` string would let a caller convert on an
  inference by reading one field; `unit_info()` is the only accessor.

- `IMFP.attenuation_length()`, which multiplied the TPP-2M IMFP by a
  hardcoded 0.9 and described that as accounting for elastic scattering.
  It had no callers and was never part of the documented surface; use
  `data.elastic_scattering` with an explicit IMFP/TRMFP pair instead.

- `ReconstructionBenchmark.run_with_noise()`, reachable from the
  `toyomacro.voigtfit` surface, accepted a `noise_levels` list and
  ignored it: it always returned `{0.0: baseline}` and printed a note
  that noise injection needed a MATLAB routine not in this repository.
  A caller reading the return value got a silently truncated sweep. It
  had no callers. Working noise sweeps live in
  `RoundtripBenchmark.run_noise_sweep()`, the module-level
  `run_noise_sweep()`, and `spectra_generator.generate_noise_sweep()`.

### Fixed

- **`AngularCorrection.L_full`'s convention is flagged as unresolved.**
  Its dipole term is the polarization-*averaged* coefficient
  `1 − (β/2)P₂` applied to an angle documented as being from the photon
  direction, while its non-dipole term is the linearly polarized form,
  which the module docstring writes with the angle measured from the
  polarization vector. The two conventions cannot both apply, and the
  module's own statement that `L_unpolarized` is `L_full` averaged over
  ε ⊥ k does not hold — that average sends cos φ to zero and returns
  `L_dipole`. Settling it needs the printed formula in Trzhaskovskaya &
  Yarzhemsky, ADNDT **119**, 99 (2018), which has not been read, so
  **nothing was changed**: the docstring and `docs/API.md` say the
  convention is under review, and the current values are pinned as a
  record — explicitly not as a claim of correctness — so that resolving
  it produces a visible diff. Not academic: for Si 1s at 9.25 keV the
  non-dipole term runs from 4.5% of the dipole value to 132% across one
  emission fan. `L_dipole` and `L_unpolarized` are unaffected; each
  matches its form in the module docstring.

- **The solvers no longer warn on their own first iteration.** Both
  Gauss-Newton refiners seed the previous residual norm with infinity and
  divided by it on iteration 0, so `inf/inf` raised "invalid value
  encountered in scalar divide" (and the array form in the vectorized
  path). It surfaced on the first line of output from the README quick
  start. The nan never reached control flow — `nan < tol` is False and an
  `iteration > 0` guard already suppressed the break — so **no computed
  value changes**: iteration counts, convergence flags, residuals and
  recovered centers are identical before and after, verified across six
  tolerance/iteration regimes. The ratio is simply not formed until there
  is a previous norm. Regression tests fail on the pre-fix code
  (`test_convergence_warnings.py`), which nothing else did.

- **Documented commands that could not run.** 45 `Usage:` lines across
  19 modules invoked `python -m voigtfit.…` — the import path from
  before the engine moved under `toyomacro`, so every one raised
  `ModuleNotFoundError`. Seven carried a `PYTHONPATH=python` prefix from
  a repository layout that no longer exists. The `HybridPipeline`
  docstring and `roundtrip_benchmark`'s usage block imported from
  `voigtfit` and from a top-level `benchmark` module respectively;
  `test_compression` reached `h5io` through a `sys.path` insertion that
  assumed a POSIX path separator. All now use the installed paths.

- **`src/toyomacro/voigtfit/scripts/` was excluded from linting.** The
  `.gitignore` rule for the repository's private `scripts/` directory
  was unanchored, so it also matched the tracked package directory of
  the same name — and ruff, which respects `.gitignore`, skipped it. The
  rule is now `/scripts/`; the previously hidden import-order error is
  fixed. New files added under any nested `scripts/` are no longer
  silently untracked.

- Test inventory (`tests/README.md`) reported 1,149 tests across 50
  files; the suite collects **1,578 across 67**. Fifteen files were
  missing from the tables, including the TPP-2M IMFP, elastic-scattering
  and provenance-schema suites. Every file is now listed and every
  subtotal sums to the stated count. `README.md`'s own two test counts,
  and its architecture tree's stale `toyomacro-python/` root, are
  corrected with it.

- **A bare orbital label now returns the whole spin-orbit doublet**
  (`data/cross_section.py`). It previously returned a single j
  component: the suffix search tried `3/2, 5/2, 7/2, 1/2` and took the
  first key that existed, never reaching the doublet-summing path. σ
  came out low by roughly the ratio of the shell's degeneracy to that
  component's — ~1.5× for p, ~2.5× for d, ~2.33× for f — so `'3d'` and
  `'4f'` were worse than the p case, and Ag 3d and Au 4f are standard
  calibration lines. **This changes returned numbers.** The Scofield
  O 1s / Si 2p ratio from the Scofield table moves from 5.40 to 3.57 —
  the summed doublet rather than one component. No published sensitivity
  ratio is cited for it: none was verified against a primary source, so
  the value is pinned as a regression on the bundled table rather than
  as a literature check.
  - Each component is now evaluated at the requested energy and then
    added. Summing the stored arrays and interpolating once is not
    equivalent: the interpolator fits one polynomial across an element's
    whole range, so where the components sit on different grids — routine
    just above a split threshold — the two disagree by up to ~27%
    (Re 3d at 2 keV). The invariant `bare == sum of ionizable
    components` is pinned over every non-s subshell in both j-resolved
    tables at six energies.
  - Thresholds are applied **per component**. Between the two thresholds
    of a split doublet only the lower-BE member is ionizable and the
    bare label returns it alone, which is what the spectrum contains
    there (W 3d at 1850 eV, between 1809 and 1872 eV).
  - Scofield cross sections already incorporate the report's assumed
    fractional subshell occupations — UCRL-51326 Table A1: B 2p is
    NE 0.33 + 0.67 = 1 electron, C 0.67 + 1.33 = 2, N 1 + 2 = 3,
    O 1.33 + 2.67 = 4 — so components are summed as stored and are not
    weighted by occupancy again.
  - A missing component is never guessed at, on either table, and the
    evidence for the two is kept separate. Trzhaskovskaya half-lists 38
    non-s subshells — all open valence shells whose upper-j component
    would be empty, with the configuration exceptions Cr 3d⁵, Mo 4d⁵,
    Eu 4f⁷ and Re 5d⁵ carrying both. That is consistent with "listed iff
    occupied", but the rule has not been read from ADNDT 77/82, so a
    half-listed bare subshell returns `None` rather than treating the
    absence as a zero; the listed component stays available as a
    j-resolved request. Scofield lists both components of everything it
    carries, so an absent one there would be a data gap and the subshell
    likewise returns `None`. The Trzhaskovskaya count is pinned, so the rule must
    be re-established if the data changes.
  - A component omitted from a covered subshell is no longer filled in
    by cross-element extrapolation. Where the table carries the subshell
    and leaves one component out, fitting that component from other
    elements would replace a known gap with a fabricated number that is
    indistinguishable from a tabulated one. Where the table carries no
    component of the subshell at all, the extrapolation still applies.

- **The CI archive-content guards never failed** (`.github/workflows/ci.yml`).
  They were written as `! grep <pattern> …` under `set -e`, and `set -e`
  explicitly does not exit when a command's status is inverted with `!` —
  so a match printed the offending path and the step passed anyway, with
  the trailing `echo` setting the exit status. Every guard was inert,
  including the pre-existing ones for the private `gui`/`api`/`agent`/
  `piar`/`depth` layers and for `AGENTS.md` / `CLAUDE*`. The claim in
  `AGENTS.md` that "CI asserts that the archives contain neither" was
  therefore false for as long as the check existed. Rewritten as an
  explicit `if grep …; then fail=1; fi` helper with a final
  `[ "$fail" -eq 0 ] || exit 1`, plus a check that the two contents
  listings are non-empty — an empty listing would otherwise satisfy every
  pattern. Verified to exit 1 on each denied pattern and 0 on a clean
  archive. The archives themselves were, and are, clean.

- **TPP-2M IMFP transcription error** (`data/imfp.py`): the C and D
  terms of Tanuma, Powell & Penn substituted `Ep/1000` for the parameter
  `U = Nv·ρ/M = Ep²/829.4`. The error grows as kinetic energy falls —
  about 1% at 1 keV, +34% at 100 eV, +900% for Au at 50 eV — and stayed
  hidden because the examples and the quantification demo all sit near
  1 keV. The corrected implementation reproduces all 14 compounds of the
  source paper's Table 5 to within 0.3%. Two layers of regression tests
  (implementation fidelity against quantities the paper states
  explicitly; physical plausibility with justified tolerances) added in
  `tests/test_imfp_tpp2m.py`, where there had been none.

### Initial code (squashed commit of 2026-07-07)

- `toyomacro.voigtfit`: batch-first Voigt solvers (amplitude-only
  projection, Taylor residual projection, dictionary + parabola,
  multipeak alternating projection), MLX GPU backend with pure-NumPy
  fallback, CRLB utilities, GVRT round-trip benchmark suite.
- Foundation modules: lineshapes (Voigt, Doniach-Sunjic, ...),
  Shirley/Tougaard backgrounds, quantification reference tables
  (Scofield, Yeh-Lindau, Trzhaskovskaya, TPP-2M), file readers
  (PXT/VAMAS/NPL/two-column text).
- Runnable examples, MCP server, CI on Linux/macOS × Python 3.11/3.12.

[Unreleased]: https://github.com/stoyoda0012-cyber/toyomacro/compare/v0.9.0...HEAD
[0.9.0]: https://github.com/stoyoda0012-cyber/toyomacro/compare/v0.8.1...v0.9.0
[0.8.1]: https://github.com/stoyoda0012-cyber/toyomacro/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/stoyoda0012-cyber/toyomacro/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/stoyoda0012-cyber/toyomacro/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/stoyoda0012-cyber/toyomacro/compare/v0.5.1...v0.6.0
[0.5.1]: https://github.com/stoyoda0012-cyber/toyomacro/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/stoyoda0012-cyber/toyomacro/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/stoyoda0012-cyber/toyomacro/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/stoyoda0012-cyber/toyomacro/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/stoyoda0012-cyber/toyomacro/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/stoyoda0012-cyber/toyomacro/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/stoyoda0012-cyber/toyomacro/releases/tag/v0.1.0
