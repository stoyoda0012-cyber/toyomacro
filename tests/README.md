# Test inventory

This suite has **2,955 automated tests** across **108 files**, in two
locations:

| Location | Scope | Files | Tests |
|---|---|--:|--:|
| `tests/` | Library body — lineshapes, backgrounds, templates, I/O, quantification, meta | 70 | 1,792 |
| `src/toyomacro/voigtfit/tests/` | VoigtFit engine — solvers, encoders, information theory | 38 | 1,163 |

Every test here runs on a plain `pip install` (no GUI or instrument
data required). Counts below come from `pytest --collect-only` on an
install with the `mcp` extra, which is what CI uses; without it the 20
MCP-server tests collapse into one skipped module. The MLX extra does
not change what is collected. `test_readme_inventory.py` compares every
number on this page with a fresh collection and fails, listing the
values to copy in, when one of them drifts.

## Two kinds of test

Tests fall into two purposes. The distinction matters when deciding
what to run:

- **Contract / regression** (2,523 tests, 85%) — guarantee the library
  behaves correctly: lineshape math, background algorithms, solver
  routing, file readers, template conversion, and the reference-data
  tables. Fast, deterministic.
- **Paper reproduction** (432 tests, 15%) — reproduce the accuracy
  and throughput claims in the JOSS paper: the GVRT image round-trip,
  the Hilbert/Split parameter encoders, and the Si 2p sub-oxide fit.
  These sweep large parameter grids and are the reason the count looks
  large for a peak-fitting library.

> **What is GVRT?** *Giga Voigt Round Trip.* An image is encoded as
> per-pixel Voigt parameters, regenerated into synthetic spectra with
> physical Poisson noise, refitted by the solver, and decoded back
> into an image. Comparing the input and recovered images (per-channel
> PSNR) measures end-to-end solver fidelity — at up to 10⁹ spectra.
> It is a self-contained accuracy benchmark, not an XPS file format.

To run only the contract tests (skip the heavy reproductions):

```bash
pytest -k "not gvrt and not si2p and not encoder and not roundtrip and not multi_image and not ncomp"
```

## The `perf` marker

Twelve of the tests counted on this page assert a wall-clock rate or an
elapsed time, so they fail on hardware slower than the machine their
thresholds were set on rather than on a defect. They carry the `perf`
marker; `pytest -m "not perf"` drops them and leaves 2,943. Marking
changes nothing about what is collected, so every count here still
holds.

Two of the twelve are additionally `@skip_in_ci`: they fail on the
GitHub runners too, and CI would be red without that. The marker and
the CI guard answer different questions — "this machine is slow" and
"this runner is slow" — and neither is a licence to ignore the other
ten.

Two speed assertions are deliberately **not** marked, because marking
them would take real coverage with them:

- `tests/test_solver_comparison.py::test_dict2d_recovers_parameters`
  asserts `throughput_spec_per_s > 1e4` alongside two accuracy bounds.
  Its threshold is low enough that no machine measured so far has
  missed it.
- `tests/test_si2p_suboxide.py::test_full_5state_fit` asserts
  `fit_time < 10.0`, and also stores the fit that two later tests read.
  Deselecting it would silently skip them.

## Fixtures for ports

`tests/fixtures/web/` holds language-neutral JSON fixtures for code that
re-runs two toyomacro models elsewhere (a browser build, for example):
one Voigt on a jointly fitted linear background (toyomacro has no fitter
for it: only the lineshape `Voigt.evaluate` is toyomacro's), and the
`Si2p_oxide` template. Each case carries a synthetic input spectrum, the model
settings, the generating parameters, the least-squares optimum with a
tolerance per quantity, and the toyomacro source it came from
(`source_commit`, `source_sha256`). The definitions — what the optimum
is, why a tolerance is ten times the band the solver's termination test
cannot resolve, why storage precision follows the tolerance — are in
the docstring of `tests/web_fixtures.py`.

```bash
python -m tests.web_fixtures           # are the committed files current?
python -m tests.web_fixtures --write   # regenerate (needs full history, committed source)
```

The `Si2p_oxide` cases use the contract test's generator,
`_make_synthetic_si2p_ke` from `test_fitting_templates.py`; the
single-Voigt generator follows its style. After a change to the
numerical source, commit it first and then regenerate, so that
`source_commit` names the code that produced the numbers;
`test_web_fixtures.py` fails until that is done. A shallow clone (CI)
cannot check `source_commit` and skips that one test; the source digest
and the bytes are checked everywhere.

## Library body — `tests/` (1,792)

### Claim guards — noise model, versions, backends, comparisons (180)
| Tests | File | Guards |
|--:|---|---|
| 19 | `test_noise_semantics.py` | `level` ↔ peak-SNR ↔ Poisson-mean conversions, empirically pinned to the sampler |
| 10 | `test_mlx_support.py` | MLX absent / installed-but-unusable / usable; NumPy fallback end-to-end |
| 10 | `test_solver_comparison.py` | Same-problem scipy/lmfit comparison benchmark stays runnable + seed reproducibility |
| 4 | `test_cli_surface.py` | CLI entry points stay importable and keep their documented flags |
| 52 | `test_benchmarks_doc_citations.py` | Every figure `docs/BENCHMARKS.md` attributes to a committed record is in that record, and an unattributed measurement says "no record" |
| 5 | `test_readme_inventory.py` | Every count on this page — total, per location, per section, per file, contract / reproduction split, and the `not perf` count here and in the top-level README — against a fresh `pytest --collect-only` |
| 4 | `test_version.py` | pyproject ↔ `toyomacro.__version__` ↔ voigtfit ↔ CLI consistency, and README's install pin |
| 2 | `test_varpro_oracle.py` | `VarProFitter` against a SciPy least-squares oracle |
| 29 | `test_varpro_design_options.py` | `VarProFitter` options on synthetic spectra: caller-supplied background columns recovered exactly with the joint linear solve, a wrong shape or linearly dependent design refused, the absolute-ridge bias on small-norm columns pinned, default-argument output pinned to the pre-change values, fixed widths agreeing with the free fit, the batch equal to a loop over `fit_single` for every energy axis, and an out-of-range axis refused |
| 7 | `test_identifiability_mc.py` | Monte Carlo check of `voigtfit.identifiability`: 10⁴ simulated spectra fitted by exact constrained Poisson maximum likelihood (helper `_poisson_mle.py`, not shipped) against the inverse Fisher matrix in the interior; the estimator's distribution near the variance boundary is recorded, not judged; the spread along each of the three softest modes of `identifiability_modes` against its bound, as registered in the design record (§9.6) |
| 3 | `test_identifiability_profile_record.py` | The registered profiles of `mode_profile` (design record §9.6): the three configurations along the softest mode, recorded and not judged — only that every grid point produced an entry is asserted |
| 14 | `test_fermi_edge_bootstrap.py` | Fermi-edge resampling: the Monte Carlo spread against the bound at an interior point, the boundary and the non-separable region recorded rather than judged, the constrained fit against a different optimiser, a replica held at a bound against the Karush-Kuhn-Tucker condition, the draws against the Poisson law, the deviance against its own value, a per-replica start through the chunked path, whether a nested bootstrap interval covers the truth, whether zero channels split the parametric and nonparametric draws, `fit_fermi_edge`'s own spread against its sandwich covariance, and one singular replica not aborting a batch |
| 4 | `test_bootstrap_profile.py` | Profile-likelihood intervals in the private bootstrap: equal to the likelihood-ratio interval for a Poisson mean, and the Self & Liang threshold (2.71, not 3.84) decides whether a lower bound is in the set |
| 11 | `test_bootstrap_sweeps.py` | Sweep resampling and the detector-gain estimate in the private bootstrap, on synthetic sweeps: the gain recovered within 2.5% through source drift and jitter and a drifting edge, a tolerance that fails without either the per-sweep scaling or the sweep differences, read noise landing in the offset and none without it, the sweep bootstrap equal to the Poisson one for independent sweeps and wider by the predicted factor under source variation |
| 6 | `test_guides.py` | The AI-agent user guide ships in the package, prints with `python -m toyomacro.guides`, every link is pinned to the tag of its version line, which is never older than the package; it keeps v0.5.0's reporting rules and the direction of the selection lesson; only shipped guides can be read |

### Lineshape & background — physics core (246)
| Tests | File | Guards |
|--:|---|---|
| 22 | `test_doniach_sunjic.py` | DS lineshape + MATLAB `LineshapeType` numbering |
| 46 | `test_fermi_edge.py` | Fermi-edge fit: agreement with `FermiDirac`, axis-shift and KE/BE invariance, 1σ pulls of E_F and resolution over 200 seeds, `success` gates (bounds, singular covariance, E_F off-window or located less well than the edge's own width, collapsed width), fine-step starts, window-independent 10–90% width; with kT below a channel, the model against a quadrature reference and E_F off the grid recovered without bias; the `dos_form` default bit-identical to the values from before it existed, the two forms differing only within a few kT of E_F, `compare_dos_forms` reporting every fit and their spread without averaging, choosing or ranking, and `poisson_err` offered only for counts |
| 107 | `test_fermi_edge_identifiability.py` | Fermi-edge identifiability: the edge and its derivatives in (v, tau) -- both routes against adaptive quadrature, the switch and the asymptotic term limit, the tau -> 0 and v -> 0 limits and their rates, the two DOS forms, finite differences, agreement with `fermi_edge`; the Poisson Fisher matrix -- the Hessian of the expected deviance, exposure, the (sigma, T) coordinates and their zero, route agreement at the Fisher level; the temperature free, fixed or with a prior, and the prior's limits; effective information on (v, tau) in units of kappa_2 -- unit invariance, the stiff direction v + (pi^2/3) tau, the separating information vanishing as tau squared; the labels per temperature mode, the reference scales, the sandwich covariance of a least-squares fit, and d(sigma)/dT against a refit with a wrong temperature; the scan over conditions, its unit-freedom, what the DOS kink is worth, what freeing the temperature costs across the whole scan, the shipped fitter's sandwich against the bound, where a fixed-temperature report's width block comes from, and which scan arrays depend on the temperature mode |
| 41 | `test_fermi_edge_dos_misspecification.py` | What `fit_fermi_edge` returns when the true DOS is not the kinked one it assumes: an independent dense-grid generator checked against `fermi_edge`, the correctly specified control, the asymptotic bias of sigma, T and E_F for a DOS continued linearly or curved smoothly through E_F, curvature separated from the missing kink by refitting with a quadratic DOS, the spread between the two shipped DOS forms as a stand-in for the bias and how much of it that recovers over the domain, the corner where the resolution collapses onto a solver bound instead of being biased and the comparison cannot warn about it, why the reported E_F error is smaller than the scatter, and `poisson_err` against that scatter |
| 17 | `test_tougaard.py` | Tougaard background algorithm |
| 13 | `test_energy_axis.py` | BE / KE energy-axis handling through the pipeline |

### Templates & bridge (78)
| Tests | File | Guards |
|--:|---|---|
| 29 | `test_fitting_templates.py` | Fitting template system |
| 20 | `test_template_bridge.py` | `FittingTemplate` → `ComponentConfig` conversion |
| 17 | `test_fast_voigt_solvers.py` | `FastVoigtFitter` routing (incl. `use_mlx` on the multipeak path) + template binding-energy integration |
| 12 | `test_fit_dirty_map.py` | Interactive fit-result accumulator |

### Fixtures for ports (15)
| Tests | File | Guards |
|--:|---|---|
| 15 | `test_web_fixtures.py` | `tests/fixtures/web/` equals a fresh generation byte for byte, and its `source_commit` matches the history where one is available; the reference fits at default settings (`fit_with_template` for `Si2p_oxide`; the module's own model, with toyomacro's `Voigt.evaluate`, for the single Voigt) reproduce each expected value within its stated tolerance; where model and generator match, the optimum is consistent with the generating parameters |

### GVRT / synthetic — paper reproduction (191)
| Tests | File | Guards |
|--:|---|---|
| 62 | `test_si2p_gvrt.py` | Si 2p doublet linear-encoder round trip (synthetic) |
| 47 | `test_si2p_suboxide.py` | Si 2p five sub-oxide-state fit — synthetic; a few tests additionally exercise a local measured map and **skip on a clean install** |
| 26 | `test_synthetic.py` | Synthetic data generation |
| 23 | `test_multi_image.py` | Multi-image GVRT generalization (smoke) |
| 9 | `test_ncomp_scaling.py` | `n_comp` scaling benchmark (smoke) |
| 6 | `test_example_05_map_from_file.py` | Example 05: reader columns → spectra, KE→BE, background sort, synthetic map recovered |
| 3 | `test_example_06_fermi_edge_calibration.py` | Example 06: a known axis offset and Au 4f7/2 = 84 eV recovered; default window finds E_F, not a steeper deeper band |
| 3 | `test_example_10_composition_ptfe.py` | Example 10 offline on synthetic spectra and, when the Zenodo 7074887 archive is present, on the real pair: a conditional estimate with its assumptions, a 2 × 2 condition dependence, the statistical uncertainty withheld with its reason; a wrong archive is refused |
| 6 | `test_example_08_map_viewer_frontend.py` | Example 08: a click selects the pixel under the cursor; each pixel's rebuilt model is that pixel's fit (non-square map, so a transposed index would show); the window path opens on the most oxidised pixel |
| 4 | `test_example_data.py` | `examples/data/` generator reproduces the shipped file |
| 2 | `test_gvrt_cli.py` | `gvrt` CLI subcommand (smoke) |

### I/O & readers (337)
| Tests | File | Guards |
|--:|---|---|
| 68 | `test_readers.py` | Format detection + reader factory (`.pxt` / `.vms` / `.npl`) |
| 38 | `test_readers_synthetic.py` | Reader behaviour on synthetic files — runs without local instrument data |
| 63 | `test_readers_peak_h5.py` | Scienta Omicron PEAK `.h5` on synthetic files: told apart from Toyomacro's own HDF5 by content, not extension; image returned energy-first with the stored orientation and the transposition recorded; both axes are channel centres (`offset + delta * i`), not the stored datasets half a step away, and a file without that scaling is read with a warning and a record of which axes hold stored values; three-dimensional data refused; an energy axis label that contradicts the energy mode refused, the label used when the mode is missing; the energy axis converted from meV or keV to eV with a record, an unknown unit refused and a missing one reported and recorded; the scale reported in one spelling however the file writes it, so that the importer converts and flags the saved axis correctly; an energy mode naming neither scale replaced by the label with a warning or refused; a conversion made under earlier reading rules (an axis in meV, a scale conflict) neither reused nor replaced; detector role from the axis unit; unstated or zero settings stay unknown; intensity labelled as the file labels it; `ensure_h5` and `import_folder` convert PEAK files, leave other HDF5 alone, never take a neighbouring instrument file for their output, never overwrite the input or another PEAK file, and do not let two exports of one measurement replace each other in a batch; vendor and type alone do not make a PEAK file |
| 57 | `test_import_overwrite_guard.py` | The importer replaces an existing file only when it records the same input file name, region index and content identifier: an instrument HDF5, a link at the `_compressed` name, the output of another input, a same-named file from another directory, a changed input, and an output without a usable record (no provenance, missing or non-integer region index, no content identifier) are left byte-for-byte as they were and the import fails before writing, also for an input that differs from the recorded one in a single value far from both ends of the file, a file of the other form (plain or compressed copy) under the name, and a region count the input does not have; names differing only in case, and a plain output meeting another's `_compressed` copy, keep the first input in a batch and number regions apart; a failed spectrum write, compression or rename (also of the second of two files) leaves the earlier outputs intact and no temporary file behind; `ensure_h5` reuses files only for the input, region set and form (plain or compressed) asked for, converts only a region that is missing, so a region converted earlier keeps the fit results saved in it, tells the compressed copy by its record even when its spectra do not fit 16 bits (whoever ran the compression), makes the compressed copy of a region from its plain file without importing that again, does not hand out a compressed copy older than the plain file's conversion, and returns the same regions on a second call when a VAMAS file starts with a block the reader skips; a copy of an earlier output that could not be put back after failed renames is kept and named in the error; an import from data handed in, with or without a reader, replaces only the output of another such import and is not made again by `ensure_h5`; a newer time stamp on an input of unchanged content neither has a fitted file converted again nor lets a compressed copy of an earlier conversion be replaced; the compressed copy of a region converted earlier is numbered past another region's file name; a file with the marks of a PEAK spectrum file is not reused as a converted file whatever it records; an output with a region count but no reader index is not replaced on any path; a valid compressed copy is returned unchanged when a newer copy of another conversion lies beside it |
| 33 | `test_vamas_iso.py` | VAMAS read by ISO 14976 counts, not line positions: variable comments, empty fields, every corresponding variable; 1e37 and two-digit years left unknown; a transmission curve in the file is not taken as applied; out-of-scope blocks (AES diff included) listed with a reason; unsupported modes, sputter-ion techniques, inclusion lists, broken or inconsistent counts and lines left after the last block stop the file without echoing comment text; a retard ratio is not a pass energy; comments never reach HDF5; `ensure_h5` writes one file per block even when names normalise alike, keeps names inside the output directory, and warns about a region it could not import; the 15 public files of Zenodo 7074887 when a local copy is present |
| 38 | `test_provenance_round_trip.py` | Schema 1.1 round trip: a value the file states comes back confirmed, an unknown stays unknown (no structural default stored), a user declaration comes back with its origin and history, a 1.0 group gains no facts, and every stored series comes back exactly on the file's own axis through import, compression, repack and the streaming writer; reusing a reader keeps the file's axis; declarations are checked before anything changes; an inferred "no curve" is marked inferred; an unknown origin on disk is dropped; series keep file order past ten; a declaration on a PXT region reaches the file through `data=`; declaring no curve clears its variable; a value that cannot be stored warns; `data=` does not parse the file again; a reader for another file is refused |
| 33 | `test_provenance_schema.py` | HDF5 provenance layout, versioning, and legacy-file fallback |
| 7 | `test_chunked_encoding.py` | Chunked vs monolithic `fitpara` encoder |

### Quantification data (724)
| Tests | File | Guards |
|--:|---|---|
| 123 | `test_imfp_tpp2m.py` | TPP-2M IMFP — implementation fidelity against the published table, and physical plausibility, kept separate |
| 2 | `test_binding_energy_primary_sources.py` | Bundled binding energies against their primary sources: Co 3p unresolved at 59 eV as Fuggle & Mårtensson 1980 print it (not the X-ray Data Booklet's misprinted 58.9 / 59.9), and no spin-orbit pair stored with the j = l + 1/2 member bound more deeply anywhere in the table |
| 47 | `test_cross_section_spin_orbit_limits.py` | Spin-orbit cross-section lookup and the limits of what it reports |
| 21 | `test_cross_section_status.py` | `lookup_with_status()`: the state of every j component (tabulated, extrapolated above, outside the range below or above, below threshold, unoccupied, not in table) judged on the line's own cells; below the first cell `lookup()` is None and `extrapolate_below=True` restores the v0.4.0 value for one call; one out-of-range component refuses the doublet sum (Zn 2p at 1048 eV on Scofield); `lookup`, the status value and the components agree over each table's grid; the MCP tool refuses below the first cell and judges its flag per line; the last cell is tabulated and just above it extrapolated; `get_rsf` passes `extrapolate_below` to both lines; Trzhaskovskaya's range is judged at each line's own kinetic energy |
| 40 | `test_composition.py` | Homogeneous-equivalent composition: area / (σ × λ) normalised over the declared elements on synthetic peaks of known area; exposure divides integrated counts only, a transmission curve only when not applied; axis direction and scale do not change it; every missing fact (declared set, exposure basis, matrix source, a positive net area, a window inside the data that contains the line) refuses with a reason and never shrinks the denominator; assumptions, divided curves, a subset denominator and an extrapolated cross-section or IMFP make the result conditional; condition dependence over a 2 × 2 grid with its interaction |
| 19 | `test_composition_uncertainty.py` | `composition_uncertainty` (design record §10): the declaration's arrays are copied and validated, `this_data` and unknown assumption names refused, a declaration that does not describe the data is a `ValueError`; `not_evaluated` for a refused composition or non-Poisson counts, `withheld` by the structural checks (table, transmission state, missing assumptions) before any bootstrap and by a prediction above the threshold with no data-side bootstrap; `evaluated` is always `assumed` and carries the snapshot; the shipped scope is the third record's decision; the four implementation checks of the public path (no observed quantity in the admission, the registered entry point reproduces the validation bit for bit, the published set is the set with no refused replicate, `registered` only through the private entry point); `composition()` alone says the uncertainty is not computed there; a refused data-side replicate withholds; the returned scope is a copy; the registered values are the harness's; the second record's verdicts recompute; the first harness runs and resumes |
| 29 | `test_composition_validation3.py` | The §8 harness: condition IDs and the registered constants, κ scaling of the declared spectra, `_predict_r` (deterministic from one fixed seed, non-integer means, refusals), the one-sided count-setting window and its failure after 8 steps, trial categories and seed series, the shared Monte Carlo indices, the binomial bound, rule 4's bracketing, and the execution-identity refusals (dirty checkout, output inside the checkout, missing trial IDs, resume or summary under another hash or commit, no override of the decision run's M and B), plus the negative fences: the registered seeds, complex input, distinct series 3/4, a withheld trial, a not-evaluable condition, a failing implementation check, and chunks written as they complete; the third record's verdicts recomputed from their intervals and its decision pinned |
| 24 | `test_cross_section_interpolation.py` | `lookup()` returns every tabulated cell at its own energy (PCHIP), `"polyfit"` reproduces v0.3.1 bit for bit, a subshell the table does not carry returns None rather than an estimate across Z, a leave-one-out comparison of the two methods, and nothing non-finite anywhere in the output space |
| 20 | `test_cross_section_yeh_lindau_transcription.py` | Thirteen cells of the bundled Yeh–Lindau table where two transcriptions disagreed, pinned to what Table I prints, and Cu 3d at 8047.8 eV held as printed; every key an element of Z = 1–103 and a `nl` subshell; the two lines that were present under wrong keys found by `lookup()` rather than extrapolated |
| 26 | `test_element_dedup.py` | Element-name dedup + `ElementInfo` utilities |
| 53 | `test_elastic_scattering.py` | Albedo-based EAL; required `model` keyword, published slopes, stated validity limits, and the `DescribedLength` / report provenance contract |
| 41 | `test_sampling_depth.py` | Mean escape depth and information depth; published slopes held apart from the EAL's, the required emission angle and percentage, the straight-line limits, and the source's own tabulated albedos |
| 37 | `test_sessa_sam_par.py` | SESSA `sam_par.txt` reader — header-driven columns and units, the one-row pairing and the detection of a pair split across rows, caller-declared material and version (invented fixtures only; no SESSA data bundled) |
| 25 | `test_compound_parameters.py` | `compounds.json` entries are arithmetically coherent with their own formulas — the one thing checkable without a recorded source |
| 22 | `test_compound_provenance.py` | `compounds_provenance.json` stays in step with `compounds.json` field by field, and never leaks into the values |
| 15 | `test_bundled_table_loading.py` | The `_cache/` tables are shipped data, not a rebuildable cache: a missing file raises rather than regenerating itself; the rebuild parser does not turn the CSV's photon-energy row into an element |
| 13 | `test_transmission_adapter.py` | Analyzer-transmission loader (synthetic fixtures only; no vendor data bundled) |
| 26 | `test_cross_section_withheld_cells.py` | Cells a table prints but `lookup()` withholds as suspected source misprints: the bundled file keeps Yeh–Lindau Cu 3d at 8047.8 eV as printed (`.32E-3`), the evidence against it (fall from 1486.6 eV and ratio to Scofield against Ni and Zn), no value above 1486.6 eV under both interpolations, every other cell of every table loaded as stored, and a stale, missing or non-final entry refused |
| 12 | `test_cross_section_trzhaskovskaya_axis.py` | Trzhaskovskaya read at E + Eb: printed cells from ADNDT 77, 82 and 92 come back at their photon energy, every line on its own axis, the shipped file unchanged, no shared photon grid offered, no cell below its threshold, and on closed core s, p, d subshells agreement with Scofield (kb against Mb) to a median 2 % in every band of Eb/hν; the MCP tool reports no shared grid for it |
| 13 | `test_cross_section_thresholds.py` | The binding energy a table prints, reported as `printed_binding_energy_eV` and never used as a threshold: every Yeh–Lindau and Trzhaskovskaya line carries one; below it with no `BindingEnergy` value there is still no known zero (Cu 4s, Np 2p); Scofield's printed subshell energies for Np–Fm and Pm pinned to report pages and checked against where each line's cells start |
| 5 | `test_cross_section_trzhaskovskaya_transcription.py` | Five Trzhaskovskaya corrections pinned to the printed tables: Eu 5p3/2 at 10 keV (was 10x low), and Er, Tm, Yb 3p3/2 and Os 3d5/2, printed in ADNDT 82 but missing from the bundled file |
| 6 | `test_cross_section_tables.py` | Bundled cross-section tables load on a clean install |
| 102 | `test_angular_geometry.py` | θ (measured) vs ψ (derived) vs κ (the beam's own direction): the magic-angle identity, the factor-of-20 cost of confusing θ with ψ, the polarization average that puts the unpolarized angle on **k**, the two incidence-angle warnings and their boundaries, the tabulated fractions of subshells with a negative non-dipole term, and `L_full`'s present values pinned as a record while its convention is unresolved |
| 3 | `test_angular_correction_limits.py` | Angular-correction lookup rejects under-specified input |

### MCP server (21)
| Tests | File | Guards |
|--:|---|---|
| 21 | `test_mcp_server.py` | MCP server tools (direct call, no transport), including unit-status pass-through, the refusal of hν ≤ BE as a JSON error, and the startup preload of what they import |

## VoigtFit engine — `src/toyomacro/voigtfit/tests/` (1,163)

### Solvers & fitting core (296)
| Tests | File | Guards |
|--:|---|---|
| 68 | `test_dictionary_solver.py` | δE / δE×δσ dictionary solver (single & two-peak) |
| 65 | `test_multipeak_solver.py` | Alternating-projection multipeak (2 / 3 / N components) |
| 35 | `test_gp_compact.py` | Compact Golub-Pereyra Hessian against the explicit form |
| 29 | `test_dictionary_solver_3d.py` | 3-D dictionary solver δE×δσ×δγ |
| 23 | `test_gp_jacobian.py` | Golub-Pereyra variable-projection Jacobian |
| 19 | `test_voigt_jacobian.py` | Voigt Jacobian / Hessian analytical derivatives |
| 17 | `test_param_roundtrip.py` | Parameter encode → solve round trip |
| 17 | `test_ds_basis.py` | Doniach-Sunjic basis generation (amplitude-only) |
| 15 | `test_gp_lm.py` | GP Levenberg-Marquardt acceptance rules and background designs |
| 5 | `test_integration.py` | Synthetic accuracy + MATLAB bridge + performance |
| 2 | `test_voigtfit.py` | Top-level smoke |
| 1 | `test_pipeline_mlx.py` | MLX pipeline smoke |

### GVRT & encoders — paper reproduction (225)
| Tests | File | Guards |
|--:|---|---|
| 37 | `test_split_encoder.py` | Hilbert 2-D scalar / vectorized / locality |
| 34 | `test_neighbor_preservation.py` | Fisher-whitened transform, bbox neighbor preservation |
| 30 | `test_hilbert_encoder.py` | 3-D Hilbert curve + `MultiPeakEncoder` |
| 28 | `test_gvrt_multipeak_1b.py` | 10⁹-spectrum multipeak benchmark |
| 25 | `test_gvrt_multipeak.py` | Multipeak GVRT presets & generation |
| 23 | `test_gvrt_service.py` | Interactive GVRT service (GUI / MCP engine) |
| 21 | `test_split_encoder_e2e.py` | Split encoder end-to-end pipeline |
| 14 | `test_gvrt_noise.py` | Noise-robustness visualization |
| 13 | `test_gvrt_tracking.py` | Parameter-tracking visualization |

### Statistics & information theory (443)
| Tests | File | Guards |
|--:|---|---|
| 185 | `test_identifiability.py` | Width identifiability: Voigt derivatives in the Gaussian variance down to σ = 0 (two routes and a quadrature reference, the asymptotic limit on the term count), Poisson Fisher matrix with a background, effective vs conditional information, the labels and their unit invariance, the condition scan, a floor that is itself an estimate, the γ = 0 flag; the modes of the peak parameters — the eigen-relation, one unit of counting noise per mode, no mode better than any parameter, invariance under the energy unit, the background basis and the exposure, the null-space count on constructed cases and against the labels, an oblique null direction, the stiff end of a near-singular design, the shares, the sign rule; the profile along a mode on development configurations — the Fisher prediction in the interior, a bound activating, a side stopping at a zero amplitude, an amplitude-dominated configuration whose branch depends on the platform, no stop from a stated-point iterate, the KKT test and its threshold, the registered constants and starts, a failing route and a disagreement flagged, the refusals; at a fitted estimate — the intensity declaration and what is withheld, the `exact_k` sub-model's Jacobian against finite differences of the tied model, tying never losing information, the labels and boundary flags of the sub-model, the fit's own sigma bound, malformed reports, the axis order; the lineshape-independent core it shares does not import the engine |
| 37 | `test_fisher_transform.py` | Fisher coordinate transform / anisotropy / decorrelation |
| 36 | `test_fisher_information.py` | Fisher information basic / scaling / 3-D vs 4-D |
| 54 | `test_crlb.py` | Cramér-Rao lower bound consistency / symmetry / overlap |
| 27 | `test_grids.py` | Uniform / sinh / Chebyshev grids |
| 26 | `test_exact_k.py` | Component-count selection: candidate fits, residual gate, background handling |
| 24 | `test_extended_svd.py` | Extended SVD on Voigt spectra |
| 19 | `test_model_selection.py` | AIC / AICc / BIC scoring, profile likelihood, non-finite handling |
| 18 | `test_rank_diagnostics.py` | Numerical rank and conditioning of structured Voigt designs |
| 15 | `test_error_stats.py` | Error-statistics computation |
| 2 | `test_bench_rank_model_selection.py` | Rank/model-selection benchmark stays runnable |

### Infrastructure — compression, memory, I/O (199)
| Tests | File | Guards |
|--:|---|---|
| 36 | `test_memory.py` | Memory detection, optimal chunk size, dict3d cache size |
| 109 | `test_benchmark_record.py` | Cross-platform record schema: leaks no paths, names the backend, captures load, steal and thermal state; a host without a load average is graded by whole-machine CPU and cites it, the Windows CPU name comes from the registry |
| 22 | `test_compression.py` | `fitpara` compression codec |
| 14 | `test_streaming_write.py` | Streaming HDF5 write |
| 11 | `test_compression_integration.py` | Pipeline I/O compression |
| 7 | `test_convergence_warnings.py` | Iterative refiners stay silent on their first pass — the infinity sentinel must not be divided by |

---

*Regenerate the numbers with `pytest --collect-only -q`.*
