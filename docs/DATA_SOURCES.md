# Bundled reference data — provenance and data-rights review

The reference tables under `src/toyomacro/data/_cache/` are published
scientific data, bundled and redistributed here as machine-readable JSON.

The project applies a **proportionate, source-specific data-rights
review**. Absence of an explicit open-data licence does not by itself make
factual scientific values non-redistributable; equally, factuality alone
does not settle the question. Where a source carries an express rights
notice, it is reviewed on its own terms.

What is bundled is numerical fact transformed into this project's own
machine-readable schema. No publisher typography, explanatory text,
figures, or vendor databases are reproduced. Sources with explicit
restrictive redistribution terms are not bundled (see *Deliberately NOT
bundled*).

Criteria applied:

- factual numerical values only
- project-specific machine-readable transformation
- full source citation and provenance
- no publisher typography, prose, figures, or binaries
- explicit vendor/database redistribution restrictions are respected
- source-specific review where an express rights notice exists

This document records provenance and the review the project has carried
out. It is not legal advice, and it does not assert that permission has
been granted where none is stated.

| File | Contents | Source | Data-rights rationale |
|---|---|---|---|
| `scofield.json` | Photoionization cross sections σ(hν), 1–30 keV, Z = 1–100 | Scofield, *Theoretical photoionization cross sections from 1 to 1500 keV*, UCRL-51326, Lawrence Livermore Laboratory (1973). DOI: 10.2172/4545040 | U.S. government-sponsored scientific report; factual numerical data transformed and fully cited. The OSTI record (biblio/4545040) displays no rights, copyright or access-limitation statement, and gives DOE contract W-7405-ENG-48. Bundled cache truncated at 30 keV (covers all lab / HAXPES sources). The report also prints each element's subshell energies ("STATE NE E(KEV)"); 71 of them — the Scofield lines `BindingEnergy` lacks among Np–Fm and Pm: the L and M levels of Np–Fm and Pm 3s, which start inside the bundled grid, and Np 5f/6d and Pu 5f — were read from the scanned report (pp. 166, 319–361) and are held in `cross_section.py`. Lookups report them as `printed_binding_energy_eV` and do not use them as thresholds; the cache itself is unchanged. |
| `cross_section.json` | σ(hν) at 16 photon energies, 10.2 eV–8.05 keV | Yeh & Lindau, *At. Data Nucl. Data Tables* **32**, 1 (1985). DOI: 10.1016/0092-640X(85)90016-6 | Factual numerical values, transformed into this project's schema and fully cited. No express restrictive notice applies to the values themselves. (The same dataset is redistributed by other open-source projects, e.g. `galore`, JOSS 2018 — noted as context, not as a grant of permission.) |
| `trzhaskovskaya.json` | Relativistic σ, 10-energy grid 0.1–10 keV, Z = 1–100 | Hand-digitized (in the MATLAB Toyomacro era) from Trzhaskovskaya, Nefedov & Yarzhemsky, *At. Data Nucl. Data Tables* **77**, 97 (2001), DOI: 10.1006/adnd.2000.0849 (Z = 1–54) and **82**, 257 (2002), DOI: 10.1006/adnd.2002.0886 (Z = 55–100); the 10 keV column comes from Trzhaskovskaya, Nefedov & Yarzhemsky, *At. Data Nucl. Data Tables* **92**, 245 (2006), DOI: 10.1016/j.adt.2005.12.002, Table 2 (E = 10 keV). All three tabulate against *photoelectron* (kinetic) energy E — nine energies 100–5000 eV, then 10 keV — and print an experimental binding energy Eb per subshell. After v0.6.0 each line is read at photon energy E + Eb with its own Eb (stored per line as `binding_energy`); up to v0.6.0 the grid was read as photon energy, inherited from the MATLAB implementation. σ is in kb **for completely filled subshells**; see the units section. After v0.6.0 the table was read against all three papers cell by cell; five corrections were made (Eu 5p3/2 at 10 keV was 10x low; Er, Tm and Yb 3p3/2 and Os 3d5/2, printed in ADNDT 82, were missing), pinned by `tests/test_cross_section_trzhaskovskaya_transcription.py`. | Factual numerical values, hand-transcribed in the MATLAB era and re-expressed in this project's schema, fully cited. No publisher typography or prose is reproduced. |
| `trzh2018_haxpes.json` | σ, β, γ, δ (outer shells, hν = 1.5–10 keV), and each line's binding energy as the paper prints it (taken there from Kibédi et al. 2008) | Trzhaskovskaya & Yarzhemsky, *At. Data Nucl. Data Tables* **119**, 99 (2018). DOI: 10.1016/j.adt.2017.04.003. Converted from the digitization by J. Willis, C. Kalha, M. B. Trzhaskovskaya, V. G. Yarzhemsky, D. O. Scanlon, A. Regoutz (UCL — Scanlon Materials Theory Group / Applied X-ray Spectroscopy Group). | Strongest basis in this table: the upstream UCL digitization records the lead author's approval — *"The reproduction of this data is approved by the lead author of the original paper, Malvina Trzhaskovskaya."* Retain a copy or permanent reference to that statement alongside this file. |
| `trzh2019_inner.json` | σ, β, γ, δ (inner shells; eleven photon energies per element, from 2–12 keV for the lowest grid to 9–30 keV for the highest), and each line's binding energy as the paper prints it (same compilation) | Trzhaskovskaya & Yarzhemsky, *At. Data Nucl. Data Tables* **129–130**, 101280 (2019). DOI: 10.1016/j.adt.2019.05.001. Same UCL digitization team as above. | Same recorded author approval as above; same evidence retention applies. |
| `binding_energy.json` | Elemental core-level binding energies (eV; integers except some rows of Np–Lr), per subshell | Standard elemental BE compilation — values follow the LBNL X-ray Data Booklet, except where noted at the end of this row "Electron binding energies" table (after Bearden & Burr 1967; Fuggle & Mårtensson 1980), e.g. Au 1s = 80725, Si 2p3/2 = 99, C 1s = 284. | Standard experimental constants, editorially compiled into this project's own schema. The values largely appear identically across compilations and derive from the primary literature cited (Bearden & Burr 1967; Fuggle & Mårtensson 1980); the LBNL X-Ray Data Booklet is given as a convenient cross-check, and its own presentation (which carries "©2000") is not reproduced. **Co 3p departs from the Booklet on purpose** (the table also departs from it elsewhere — N, O and F 1s, absent Ce and Eu 4f, the 7s of Ra–U and the rows of Np–Lr, which the Booklet does not have; for those see *The rows of Np–Lr and the equal pairs* below): it is stored unresolved at 59 eV for both members, as Fuggle & Mårtensson, *J. Electron Spectrosc. Relat. Phenom.* **21**, 275 (1980), doi:10.1016/0368-2048(80)85056-0, Table 2 prints it — 58.8 and 59.0 eV from two instruments, in the column between 3p1/2 and 3p3/2, as for Mn and Fe. The Booklet marks its Co values † ("values taken from Ref. 3", i.e. Fuggle & Mårtensson, Booklet §1.1) and lists 3p1/2 = 58.9, the mean of the two, but 3p3/2 = 59.9, which appears in none of its cited sources: evidently a misprint of 58.9. It was the only spin-orbit pair in the table stored with 3p3/2 deeper than 3p1/2. Bearden & Burr 1967 give one Co M<sub>II,III</sub> level, 59.5 ± 0.3 eV, equidistant from 59 and 60; two NIST SRD 20 entries for Co metal 3p (59.70, 60.20) lie closer to the old 60. An equal pair records unresolved data, not degenerate levels: free-atom values put Co 3p3/2 about 2 eV less bound than 3p1/2 (e.g. Trzhaskovskaya et al. 2001, 66 and 68 eV). |
| `spin_orbit.json` | Spin-orbit reference: BE(j−) − BE(j+) per element and n, l (l = p, d, f), 579 levels of 99 elements, each with both binding energies, the source table and a state (see *The spin-orbit reference* below) | Derived, by `python -m toyomacro.data._spin_orbit_build`, from tables already bundled: the per-line binding energies of `trzh2018_haxpes.json` and `trzh2019_inner.json` (492 pairs), and `binding_energy.json` where those do not hold both members and it stores two different values (22 pairs). `trzhaskovskaya.json` and the in-code splittings of `core/xps_database.py` are compared with, not copied. | No value is newly taken from a source: every binding energy in it is already in a bundled table. The per-line binding energies of the 2018/2019 tables are a column those papers take from Kibédi et al. 2008 (see *The spin-orbit reference*); the review recorded for those two tables is the one in their rows, and none is recorded for that column separately. |
| `compounds.json` | Compound and element properties for IMFP (N_v, density, M_w, E_g), 109 entries: 96 elements — including 11 transactinides (Rf, Db, Sg, Bh, Hs, Mt, Fl, Mc, Lv, Ts, Og) — 11 compounds, and two non-materials (`AVERAGE`, `Oxide`) | **Hand-entered by the author in 2020–2021 from Wikipedia and commonly quoted literature values.** Per-entry sources were not recorded at the time and cannot now be reconstructed. See *`compounds.json` — where these numbers came from* below. | Project-original selection and machine-readable arrangement, released under this package's licence. No published table is reproduced: the entry set is this project's own, and every entry that overlaps a TPP-series parameter table differs from it. **The constants are asserted, not cited** — that is a limitation of the data, not a rights question. Pass parameters explicitly where the value matters. |

## Cross-section units

The three tables reachable through `CrossSection.lookup` are **not on a
common scale**, and the evidence for each unit is different. Query it
rather than assuming: `CrossSection.unit_info(table)`.

| Table | Unit | Evidence |
|---|---|---|
| `yeh_lindau` | Mb | **Confirmed.** Yeh & Lindau tabulate in Mb. |
| `scofield` | Mb | **Confirmed.** UCRL-51326 Table A2 is headed "PHOTOELECTRIC CROSS SECTIONS(BARNS)"; the bundled cache reproduces those entries after barn → Mb. |
| `trzhaskovskaya` | kb | **Confirmed.** The explanation of tables in ADNDT 77 (p. 106), 82 (p. 260) and 92 (p. 252) gives σ "in kb (=10⁻²¹ cm²) for completely filled subshells". Up to v0.6.0 this was recorded as an inference from the size of the values, the heading not having been read. |

`unit_info()` reports `unit="kb"` for that table, with a note on the
filled-subshell convention below. **The stored values are not rescaled.**
No bundled table has an inferred unit now; `unit_info()` keeps
`unit` and `inferred_unit` separate so that one could be added without a
caller converting on it.

The 2018/2019 tables are a **separate** question and were checked
separately. The UCL
digitization's own "Explanation of Tables" sheet states that column (B)
lists the cross section "in kb (=10⁻²¹ cm²) **for completely filled
subshells**". So for `trzh2018_haxpes.json` and `trzh2019_inner.json`
the unit is confirmed as kb, and the σ values are full-subshell
quantities rather than occupancy-weighted ones. Those two files feed
`AngularCorrection`, not `CrossSection.lookup`.

Conventions that are easy to conflate, and are not the same:

- **Scofield** incorporates the report's assumed *fractional* subshell
  occupations. UCRL-51326 Table A1 lists them per state: B 2p is
  NE 0.33 + 0.67 = 1 electron, C 0.67 + 1.33 = 2, N 1 + 2 = 3,
  O 1.33 + 2.67 = 4. Components are summed as stored; weighting them by
  occupancy again double-corrects.
- **Trzhaskovskaya 2018/2019** gives full-subshell values, per the sheet
  quoted above.
- **Trzhaskovskaya 2001/2002/2006** (the `CrossSection` table) also
  gives full-subshell values: "To obtain σi for a partially filled atomic
  subshell i, the value from the Table should be divided by 2ji + 1 and
  multiplied by the actual occupation number" (ADNDT 77, 106; the same
  rule in 82, 260 and 92, 252). `lookup()` returns the stored value and
  does not apply that factor, so a component j holding N_j electrons of
  an open valence subshell on this table is overstated by (2j+1)/N_j —
  H 1s and Cu 4s by 2 — and so is any ratio or sensitivity that uses one.
  Closed subshells are unaffected. Applying the factor needs the
  occupation numbers the authors assumed, which ADNDT 92 Table 1 prints
  per element; it has not been done.

Which j components the 2001/2002 table lists for an open shell has not
been read as a rule from the source. Four of its 42 half-listed
subshells are deep doublets whose deeper member ADNDT 82 does not print,
because it lists only subshells bound by less than 2000 eV (its
abstract, p. 257; Er, Tm, Yb 3p; Os 3d). The other 38 are consistent with "listed iff occupied", but until the inclusion rule is
read a half-listed bare subshell returns `None` rather than summing the
listed component alone and calling the absent one zero. The listed
component is still available as a j-resolved request, and the 38-count
is pinned by test so the evidence remains actionable if the rule is
later confirmed.

## `cross_section.json` — what has been read against Table I

In 2026-10 a downstream project compared this file with its own,
independently made transcription of Yeh & Lindau (1985) Table I:
67 elements, 3,942 cells on the same 16-energy grid. Thirteen cells
disagreed, and each was read from the journal table (pages 7–10).
Seven were wrong in this file and are now corrected — three by a factor
of 100, one by 10, three in the last digit; the other six were right
here and wrong in the other transcription. The entry under *Fixed* in
`CHANGELOG.md` (2026-10) lists the cells and what the correction did to
`lookup()`, and `tests/test_cross_section_yeh_lindau_transcription.py`
pins all thirteen to the printed values.

The same comparison exposed three structural artifacts of the
transcription: Ta 4s keyed `4S`, Ir 6s filed under a mistyped element
`lr`, and the CSV header row carried along as an element `Photon`. The
first two made `lookup()` miss a tabulated line and fall through to its
extrapolation from neighbouring elements (an extrapolation removed in
v0.4.0). All three are fixed in the
JSON (keys only; the values were read against Table I pages 11 and 12
and were right) and pinned by the same test file. The two keys were
corrected in the CSV as well. The `Photon` row stays there: it is the
MATLAB Toyomacro reader's photon-energy row (`CalcCrossSection.m` reads
row 1), and the rebuild parser here now skips it.

What that does and does not establish. The 3,929 other compared cells
agree between two transcriptions that are not copies of each other —
the thirteen disagreements fall on both sides, six wrong only in the
spreadsheet and seven only here — which is good evidence that they are
right but is not a reading of the table. The elements outside the comparison have been transcribed
once and checked against nothing. The table prints at most four
significant figures, and the file stores what is printed — including
one value that is probably a misprint. Cu 3d at 8047.8 eV is printed
`.32E-3` Mb: along the 3d row it falls only 38-fold from 1486.6 eV,
against 300-fold for Ni and 2,600-fold for Zn, and it is 68x Zn's
`.47E-5` and 30x the bundled Scofield value (Zn is 0.31x, Ni 3.0x).
No erratum has been found, so the file keeps it as printed; it would be
changed only against a published correction, cited here. Since v0.7.0
`lookup()` withholds it instead of using it: the cell counts as absent,
and the line is not extrapolated across it, so Yeh–Lindau Cu 3d returns
no value above 1486.6 eV (`CrossSection.withheld_cells()` lists the cell
with this evidence). That also moves the PCHIP interpolation between
1253.6 and 1486.6 eV, whose end slope the cell set, and every value of
the line under the legacy `polyfit` interpolation, which fits all cells
at once. The CHANGELOG entry gives the size of both; against Scofield's
shape the PCHIP change between 1253.6 and 1486.6 eV is mixed, closer
above about 1345 eV and slightly further below. Anything that reads
`cross_section.json` directly, outside `lookup()`, still sees `.32E-3`.

The CSV this file was generated from (`Common/data/CrossSectionTable_Yeh=Lindau.csv`,
not part of this repository, CR line endings) was corrected in the same
way in 2026-10; rebuilt from it, the table is identical to the shipped
JSON. The shipped JSON remains the reviewed copy; see *Rebuilding a
table* below.

## `compounds.json` — where these numbers came from

The other bundled tables are transcriptions of a named publication. This
one is not, and the difference matters when the values feed TPP-2M.

The entries were typed in by hand in 2020–2021 from Wikipedia and from
figures commonly quoted in the literature, as a working parameter set for
the IMFP formula. No per-entry source was recorded, and the record cannot
be reconstructed after the fact.

Two consequences follow, and they pull in opposite directions.

**On rights, the position is clean.** The set is not an extract of any
compilation. The TPP-series parameter tables — Tanuma, Powell & Penn,
*Surf. Interface Anal.* **17**, 927 (1991) (15 inorganic compounds,
Table 5); Shinotsuka *et al.*, **51**, 427
(2019), DOI 10.1002/sia.6598 (42 inorganic compounds, Table 1); and
**54**, 534 (2022), DOI 10.1002/sia.7064 (organics and water) — are the
obvious upstream candidate, and they are **not** the source of these
values. Every entry that overlaps one of those tables differs from it in
at least one field. Nothing here reproduces a published table.

This file is the one bundled table that does not satisfy the "full
source citation and provenance" criterion listed at the top of this
document, and the exception is deliberate rather than overlooked. The
criteria exist to establish that what is redistributed is not someone
else's compilation; here the *absence* of an upstream compilation is
what the record shows. Missing citations remain a defect — an accuracy
defect, described below — but they are not the defect the criteria are
screening for. (Wikipedia, named above as one origin, licenses its prose
under CC BY-SA. None of it is reproduced here: what was taken is bare
physical constants, which carry no such claim.)

**On accuracy, the position is weaker, and uneven.** Five of the eleven
compounds appear somewhere in the TPP series — Al2O3, GaAs, SiC and SiO2
in the 2019 set, and Si3N4 in the 1991 set (the 2019 study dropped Si3N4
and LiF, whose energy-loss functions gave large sum-rule errors, and
recommends the TPP-2M formula for those two instead). Where a published
parameter set exists the hand-entered one is close to it, though not
identical.

The table below compares **parameter sets, not IMFPs**. Both columns are
TPP-2M evaluated here at 1 keV kinetic energy — the left from the
bundled entry, the right from the parameters the cited paper tabulates.
Neither is a value the papers publish.

| Entry | λ from bundled parameters (Å) | λ from published parameters (Å) | Δ | differs in |
|---|---:|---:|---:|---|
| GaAs | 22.44 | 22.44 | −0.0% | ρ 5.316 vs 5.32, E_g 1.424 vs 1.47 |
| SiO2 | 30.08 | 30.39 | −1.0% | ρ 2.2 vs 2.19, E_g 8.9 vs 9.1 |
| SiC | 22.63 | 22.38 | +1.1% | E_g 3.26 vs 2.31 |
| Si3N4 | 23.98 | 23.59 | +1.7% | ρ 3.2 vs 3.44 |
| Al2O3 | 24.26 | 24.91 | −2.6% | E_g 7.6 vs 8.63 |

Two caveats on that table. The 1991 paper's Table 5 has no molecular
weight column, so the Si3N4 comparison uses this project's own M for
both columns and isolates ρ and E_g. (Neither Si3N4 density is obviously
the better one: the α and β phases have crystallographic densities of
3.18 and 3.20 g/cm³ respectively, so the bundled 3.2 sits on top of them
and the tabulated 3.44 is ~8% above both. The 1991 table states no
phase, and where its value comes from is not recorded there.) And a
small Δ here is **not** a
claim of agreement with the literature: the 2019 paper also publishes
directly calculated IMFPs (its Table 5), and those differ from TPP-2M by
more than any of these parameter differences do — at 1 keV it gives
1.93 nm for SiC where TPP-2M on its own parameters gives 2.24 nm, a 16%
gap, and 2.13 nm for GaAs against 2.24 nm. That gap is the formula's,
not the parameters' — the paper reports an average RMS deviation of
10.7% between TPP-2M and its calculated values — and it is the larger
error for anyone using `IMFP.tpp2m()` on these five materials.

**The other six — TiO2, HfO2, ZrO2, Ta2O5, SrTiO3 and GeO2 — appear in
none of the three compilations named above**, so there is no published
parameter set here to check them against; later parts of the series have
not been surveyed. They are uncited and will stay uncited until sourced
individually. Note what the table above does *not* license: agreement
within 2.6% on five entries that happen to have published counterparts
says nothing about the six that do not. (2.6% is the spread against the
one generation each row compares. Taking both generations, as the
adoption question below does, the largest is 3.8%.)

One class of error is checkable without any source, and one instance was
found: `Si3N4` carried M = 104.28346 g/mol, a digit transposition of the
correct 140.28346, which inflated λ by 11–26% across the fitted range
(+25.8% at 50 eV, +11.5% at 2 keV).
`tests/test_compound_parameters.py` now derives every compound's
molecular weight from its formula and checks that N_v is counted over
the same unit, so a mistyped constant can no longer sit in the table
looking plausible.

How much a *sourcing* error costs depends on the material. Perturbing
one input of
TPP-2M at 1 keV kinetic energy, inside the 50–2000 eV range the formula
was fitted over, and reading λ off the bundled entries:

| Entry | λ (Å) | ρ ±10% → λ | E_g +1 eV → λ |
|---|---:|---:|---:|
| SiO2 | 30.1 | ∓2.1–2.4% | +4.8% |
| SiC | 22.6 | ∓2.1–2.3% | +1.6% |
| TiO2 | 21.2 | ∓2.6% | +1.2% |
| Al2O3 | 24.3 | ∓2.7–2.9% | +2.8% |
| ZrO2 | 19.7 | ∓3.8–4.2% | +1.9% |
| Ta2O5 | 17.3 | ∓4.3–4.8% | +1.3% |
| HfO2 | 17.0 | ∓4.8–5.3% | +1.6% |

For most oxides a 10% density error moves λ by 2–3%, which is small
against the other terms in a quantification. **HfO2 is the entry to
watch**: it is both the most density-sensitive of the set and the one
where the stored value is least likely to describe the sample. The
bundled 9.68 g/cm³ is the bulk monoclinic density, and ALD-grown films
are frequently amorphous and lower. Taking 8.5–9.0 g/cm³ as an
illustrative film range — itself an uncited figure, quoted here to size
the effect and not as a reference value — the stored density is 8–14%
high and λ comes out 3.5–6% short: a one-directional bias, not a
scatter. ZrO2 and Ta2O5 sit in the same category to a lesser degree.
Band gap is the weaker lever for every entry except SiO2.

The 11 transactinide entries are a separate case: those densities are
theoretical predictions rather than measurements, and TPP-2M was never
fitted to anything resembling those materials. They are placeholders,
not reference data.

The remedy in all of these cases is the same — pass `Nv`, `density`,
`Mw` and `Eg` to `IMFP.tpp2m()` explicitly, from a source appropriate to
the sample, whenever the value affects a reported result.

### Querying it per entry

All of the above is recorded per entry and per field in
`compounds_provenance.json`, reachable through `CompoundDB`:

```python
CompoundDB.get_provenance("SiO2")["density"]["availability"]  # 'not_recorded'
CompoundDB.get_comparisons("SiO2")     # the 2019 table, which disagrees
CompoundDB.get_investigations()        # what was searched, and its limits
```

It is a **separate file** from the values. `get_properties()` returns
numbers and nothing else, so a calculation sees exactly what it saw
before; and the CSV rebuild path, which knows only the four numeric
columns, cannot silently drop the provenance along the way.

Three distinctions the schema keeps apart, because collapsing any of
them would state something untrue:

- **`availability` and `origin`.** The first is what is known about the
  basis for a value; the second is how the value came to be what it is.
  Almost every entry is `not_recorded` with an `asserted` origin —
  somebody typed a number in and the basis was never written down. That
  a test can now re-derive the same number does not make its origin
  `derived`. **No stored value is `derived`.** The one field this
  project changed — the Si3N4 molecular weight — is `corrected`: the
  commit repaired a digit transposition and left the fractional part
  untouched, so the value is the one the original entry intended rather
  than one authored here. The record says what it was, what was changed,
  and that the check which settled it used the pre-2009 atomic weights
  the original digits imply; the IUPAC 2021 conventional values give
  140.283, 3 ppm away and immaterial to `U = N_v·ρ/M`.
- **A source and a later comparison.** Shinotsuka *et al.* 2019 is not
  where SiO2's 2.2 g/cm³ came from; it is a table found afterwards that
  *disagrees*. It lives under `comparisons`, never in `origin`.
- **A property of the material and a fact about a search.** "No
  published counterpart" is a statement about which compilations were
  read — three of them — and belongs in `investigation`, with its
  limits attached, not in the entry.

The third `investigation` record answers a question that these
comparisons make natural: *should the five entries with published
counterparts simply be replaced by them?* **No, not as a blanket
change** — and the reason is worth stating, because the obvious argument
for it does not survive contact with the source.

That argument was that a formula should be fed the parameter set it was
fitted on, which would select the 1991 table over the 2019 one. The
TPP-2M paper refutes it. Tanuma, Powell & Penn, *Surf. Interface Anal.*
**21**, 165 (1994), p. 170 states that the modified expression for β —
the one change TPP-2M makes to TPP-2 — was derived from the 27 elements
and the 14 organic compounds, and that "the IMFPs for the group of 15
inorganic compounds have been excluded from this analysis because the
optical data on which their IMFPs are based are much less reliable than
for the other two groups of materials". Neither published generation was
in that fit, so neither is privileged by it, and **adopting one
wholesale on that basis would be a preference rather than a
correction.**

That is a conclusion about a *blanket* choice on fit-consistency
grounds, and nothing wider. It leaves open any future change to an
individual entry argued from its own primary source, or from an explicit
phase specification.

For scale — not as the argument — substituting either published set
moves λ by at most **3.8% at 1 keV** (Al2O3 against the 1991 set,
relative to the bundled value) and **7.6% at 50 eV**; the differences
grow toward low energy, so a single-energy figure understates them. The
yardstick to set that against is not the 18.9% group average but the
per-compound RMS deviations the same paper tabulates (Table 8, p. 173):

| | SiC | SiO2 | Si3N4 | Al2O3 | GaAs |
|---|---:|---:|---:|---:|---:|
| TPP-2M RMS vs optical data | 3.2% | 3.6% | 11.8% | 15.3% | 39.6% |
| parameter-induced Δλ at 1 keV | 1.1% | 1.0% | 1.6% | 2.7–3.8% | ~0% |

The group average is inflated by LiF (49.2%) and GaAs (39.6%). Against
their own compounds' figures the differences are smaller but **not
negligible**: about 3× below the formula's own error for SiC and SiO2 —
the two with the smallest RMS in that table, one of which (SiO2) is this
package's own example matrix. The paper attributes the inorganic
deviations to limitations of the optical data as a group; it states no
per-material judgement of optical-data quality, and none is read into it
here.

What that settles is the blanket change, and only that. It is **not** a
finding that every bundled value is as good as its published
counterpart: Al2O3's E_g of 7.6 eV differs from both published figures
and has no recorded basis (nor does its density, 3.95 against 3.97 in
both, though the band gap dominates), and a case for changing it on its
own evidence remains open. The SiC entry likewise stays **unlabelled**,
with an E_g implying a different polytype from its published
counterparts — 3.26 eV is the 4H figure against the cubic 3C 2.31 — while
its density discriminates no polytype, so resolving that by adopting the
cubic values would silently redefine what the name `SiC` means here. Phase-specific
entries would be the better route, and are not attempted.

The `investigation` records also carry two findings contributed by the
[depthprofiler](https://github.com/stoyoda0012-cyber/depthprofiler) project
(package `deppro`), which consumes this table:

- **Where the circulating Si3N4 E_g of 5.3 eV comes from — one step of
  it.** The trail leads to Robertson, *J. Vac. Sci. Technol. B* **18**,
  1785 (2000), but that paper **adopts** the figure rather than producing
  it: its Table I lists 5.3 eV under a column headed "Gap", beside
  columns headed "calculated EA" and "Calculated CB offset", and the text
  says the table gives "the experimental values of their band gaps and
  electron affinities", citing the optical literature. What Robertson
  computes is the charge neutrality level, by tight binding. So 5.3 eV is
  an experimental value taken as an input there, and the ultimate source
  lies further upstream, unread. The 5.6–5.7 eV that appears elsewhere is
  a measurement on CVD SiN/Si films (*Appl. Phys. Lett.* **87**, 102901
  (2005)). The two therefore differ by specimen and method — **not** as a
  calculation differs from an experiment, which is how this was first
  reported here and is wrong. Both are now under `comparisons`, and the
  entry stays `not_recorded`:
  identifying where a circulating figure comes from is not evidence that
  the hand-entered one was taken from there, and an exact agreement is
  not provenance. A citation trap is recorded with them — the abstract of
  *J. Vac. Sci. Technol. A* **22**, 1 (2004) reads as the source of 5.3
  but its body withholds the attribution.
- **One value in the 2019 table does not match its own formula weight.**
  It prints M = 60.008 for SiO2 against a formula weight of 60.0843,
  0.127% low, while every other entry checked agrees to better than
  0.005% — a 29× outlier that looks like a typo in the published table.
  SESSA v2.2.2 carries the same figure, so it has propagated. The bundled
  value here is the formula weight and is unaffected.

`phase` sits alongside the value fields because density depends on it
and the table carries no phase label. It can be `unknown`, and for GeO2
that is the largest uncertainty in the entry — its two forms differ by
about 47%. What it bears on is recorded too, and is not always density:
for SiC the polytype densities differ by under 1% while the band gaps
span 2.31–3.26 eV, so `applies_to` is `Eg` there. Where a phase *is*
identified, the identification is an inference made here and carries an
origin saying so.

## The spin-orbit reference

`spin_orbit.json`, read through `BindingEnergy.get_spin_orbit`, holds
one splitting per element and n, l, with its source and how far it is
supported. It exists so that a doublet partner can be shown and
assigned from a stated source. Before it, the only splitting a lookup
returned was the `binding_energy.json` difference (Si 2p: 1.0 eV, and
0.0 for the pairs that table stores as one value: 77 of its 472, and
125 before the doublets of Np–Fm were replaced).

**It is not what the fitters use.** `core/xps_database.py` keeps its 46
in-code splittings (*In-code constants* below), and `get_so_info`,
`AutoFitter` and the templates read those. The reference differs from
41 of the 45 it has a value for, by up to 0.15 eV where its entry is
`provisional` (Ge 3d: 0.55 in code, 0.7 here from 28.5 and 29.2
printed) and by up to 6.7 eV where it is `to_verify` (Hf 4d: 16.8 in
code, 10.1 here). A difference of two
energies each printed to 0.1 eV can be 0.1 eV off from rounding alone,
which is too coarse to hold a doublet at. The in-code values have no
recorded per-value source. So neither set is derived from the other,
and both are stated for what they are.

**Where the values come from.** Table 1 of Trzhaskovskaya & Yarzhemsky
2018 and 2019 prints a binding energy for every line, in a column both
papers call "Experimental subshell binding energy in eV". Both say the
values were taken from Kibédi, Burrows, Trzhaskovskaya, Davidson &
Nestor, *Nucl. Instrum. Methods Phys. Res. A* **589**, 202 (2008). The
2018 paper holds lines bound by less than 1.5 keV and the 2019 paper
lines from 1.5 keV to about 11 keV (the deepest it prints is 11103.1
eV); no line is in both, and deeper lines are in neither. The bundled JSONs carry that column as
`binding_energy`.

- **Checked against the papers:** the binding energy of every line of
  both tables (1094 lines of the 2018 paper, 324 of the 2019 paper)
  equals the value the paper prints. `tests/test_spin_orbit_reference.py`
  pins the printed values the rules turn on: the eight negative pairs
  and the seven doublets that lie across 1.5 keV.
- **Not established:** Kibédi 2008 and the compilations behind it were
  not read for this package. Which entries are measured and which are
  calculated, and whether the energies are free-atom or solid-state
  values, is therefore not recorded here. The papers' word
  "experimental" is quoted, not confirmed, and the entries of the
  heaviest elements in particular should not be assumed to be measured.
- **Printed so, not transcription errors of this package:** eight pairs
  have the j− member printed less bound than the j+ member (N, O and F
  2p; P and S 3p; Co and Zn 3d; Os 5d), and Ga 3d is printed 15.7 and
  20.7. They keep their sign and value and are `to_verify`.

**The rules.** For each element and n, l the two members are looked up
in the 2018 table, then the 2019 table.

| case | state | entries |
|---|---|--:|
| both members found, splitting negative | `to_verify` | 8 |
| both found, printed equal (Cl 3p, As and Se 4p, Am–Fm 5f) | `to_verify`, `unresolved_at_precision` | 9 |
| both found, positive, another value disagrees beyond tolerance | `to_verify` | 164 |
| both found, positive, no other value to compare it with | `to_verify` | 44 |
| both found, positive, compared only with values whose tolerance is not smaller than the splitting | `to_verify` | 8 |
| both found, positive, at least one other value supports it and none disagrees | `provisional` | 259 |
| one member or none found | `not_covered` | 87 |

- Seven doublets lie across 1.5 keV and take the j+ member from the
  2018 table and the j− member from the 2019 table (`source_table`
  `trzh2018+trzh2019`): Sm and Eu 3p, Tm 3d, Bk–Fm 4p.
- A positive splitting is compared with the `binding_energy.json` pair
  and the `trzhaskovskaya.json` (2001/2002) pair, tolerance 1.1 eV, and
  with the in-code value where there is one, tolerance 0.15 eV.
  - 1.1 eV: two values each rounded to 1 eV can put their difference
    1.0 eV off, and the two energies of the reference, each printed to
    0.1 eV, another 0.1 eV. Twelve levels sit exactly on 1.1 and count
    as agreeing, which needs all four roundings at their extremes at
    once: Rb 3p, Sn, Sb and I 4p, Pr 3d, Ho 4p, Au 4d, Po 3p and 5p,
    Pa 5d, U and Cm 4p.
  - 0.15 eV: the 0.1 eV that rounding can put the reference off, plus
    0.05 eV allowed for the in-code value, whose uncertainty is not
    recorded. The 0.05 is a convention, not a derived bound; Ge 3d
    sits exactly on it and counts as agreeing.
- **A pair those two tables store as one value is not compared.** It is
  not a splitting of zero: `binding_energy.json` stored one value for
  Np–Fm 4p, where the 2018 and 2019 papers print members 242–363 eV
  apart, and still does for Md–Lr. Since those doublets of Np–Fm were
  replaced by the papers' own values (*The rows of Np–Lr and the equal
  pairs* below), they are not compared either: a copy is not a second
  value. Nor is an equal pair agreement: for a level such as
  Sc 3p (31.5 and 33.8 printed, 2.3 eV) an equal pair elsewhere may
  mean the level was not resolved, which would bound the splitting from
  above.
- **A positive splitting with nothing to compare it with is
  `to_verify`**, not `provisional` (44 levels: Ne and Na 2p, Ar–Sc 3p,
  Np–Fm 3p and 3d, and 22 shallow d, f and p levels). Where a
  comparison could be made it failed for 164 of 431 levels, so passing
  by default would not be agreement.
- **A value supports a splitting only when its tolerance is smaller
  than the splitting.** A 1 in an integer table agrees with anything up
  to 2.1 eV and cannot tell 0.3 eV from nothing; eight levels have only
  such values and are `to_verify` (Cu 3d, Pd, Ag, Cd and In 4d, Kr and
  Rb 4p, Br 3d). For a splitting just above the tolerance the check is
  still coarse: 18 `provisional` levels between 1.2 and 2.1 eV are
  supported by integer-table values only (Kr 3d: 1.2 against 1), which
  could have rejected them only by being 3 or more.
- **For 33 `provisional` levels the supporting value is, or includes,
  the in-code value, which has no recorded source.** For seven it is
  the only support: Mg, Al, Si and P 2p, and Ge, As and Se 3d. An
  entry's reason names what it agreed with.
- **A pair printed equal is `to_verify`** (nine levels). Am–Fm 5f are
  printed as whole numbers (6.0, and 7.0 for Fm), and the 2001/2002
  table stores 6 for both members of each, which looks like one value
  given for both; Cl
  3p and As and Se 4p may be unresolved levels. In neither case can a
  splitting be read, and `unresolved_at_precision` marks them.
- Agreement does not adopt. `adopted` is assigned by hand, after a
  check against an independent measurement whose source, chemical state
  and precision are recorded, and no entry has it. `provisional` means
  the two energies are the source's, at
  least one other bundled value supports their difference and none
  disagrees, with the limits under *Not established* above. The entry's
  reason names the values it agreed with.
- **`provisional` is consistency between bundled values, not
  verification.** 226 of the 259 are supported by integer-table values
  only. The 1.1 eV tolerance has to be that wide for values rounded to
  1 eV, and it lets a splitting about 1 eV off pass: Bi 5d is 2.1 (24.4
  and 26.5 printed) against 3 in `binding_energy.json` and 2 in the
  2001/2002 table; As 3p is 5.9 against 5 and 6; Br 3p is 7.8 against 7
  and 8. For 45 of the 226 a supporting value lies 0.8 eV or more
  from the reference value. The MCP tool therefore gives no
  `provisional` value as its `spin_orbit_split_eV`.
- `not_covered`: the Trzhaskovskaya tables print one member only (41
  levels, e.g. Ti 3d3/2 alone) or none (46). The `binding_energy.json`
  pair is carried, still `not_covered`, for the 22 of them where that
  table stores two different values; the other 65 have no value.
- Levels outside the 579, s levels and unknown element symbols are
  answered `not_covered` with no value and a reason that says which.

The file is rebuilt, never edited by hand:
`python -m toyomacro.data._spin_orbit_build OUT.json`. A test compares
the bundled file with a fresh build byte for byte, so a change to any
of its inputs, the in-code splittings included, fails until the file is
rebuilt and the change to the reference is reviewed.

### The intensity ratio just above an edge

`CrossSection.get_spin_orbit_intensity_ratio` gives no ratio (status
`not_resolved_by_grid`) when the photon energy lies inside one of the
first two intervals of a component's tabulated cells and the ratio at
the two cells that bound the interval differs by 20 % or more of the
smaller. The reason is the Scofield grid: a d line of a heavy element
rises steeply in the first tens of eV above its threshold (Lu 3d5/2:
0.263 Mb at 1608.8 eV, 0.719 Mb at 1649.2 eV), and the next cell of the
table can be hundreds of eV away (Lu 3d3/2: 1662.4 eV, then 2000 eV).
Interpolating a component across such an interval misses the rise.

The two numbers are conventions, chosen on this comparison, made with
the bundled tables only:

- Scanned: every p, d and f doublet of the Scofield table, at 400
  log-spaced energies over the range both components share plus the
  j− cells in that range. 235,356 of those energies had a ratio.
- Withheld by the test: 1,026 (0.44 %).
- Where the Trzhaskovskaya table also answers `tabulated` (118,934 of
  the energies), the Scofield ratio differed from it by up to 49 %
  before the test and by at most 6.4 % after it. The remaining
  differences are between two calculations (4p of the heaviest
  elements), not an error bound.
- With one interval instead of two the largest remaining difference is
  18 % (Re 3d); with three it is still 6.4 %. A tolerance of 10 %, 15
  % or 30 % leaves the 6.4 % unchanged and withholds 2,304, 1,270 or
  719 energies. The comparison does not single out 20 %.
- The 20 % alone, at any interval, withholds 2,879 energies: the
  ratio of a heavy p level changes that much between cells far above
  its edge, where it agrees with Trzhaskovskaya.
- About half of the scanned energies have no Trzhaskovskaya value
  (every 3d level from Re up, for one), and the 6.4 % does not bound
  the ratios kept there. A ratio given inside one of the first two
  intervals can be off by up to the change across it. The largest
  kept are Po 3d (0.830 at 2823 eV, 0.709 at 3000 eV: 17 %), Bi 3d
  (11.5 %) and Ra 3d (10.6 %).
- The test also withholds ratios that were close. Of 642 withheld
  energies with a Trzhaskovskaya value, 375 were within 5 % of it; Gd,
  Tb, Dy and Ho 3d at Al Kα are among them (0.660 to 0.676).
- The Trzhaskovskaya table is not tested. Each of its lines starts 100
  eV above its edge on a regular grid, so the reason does not apply;
  applied there, the same test would withhold 2.8 % of its ratios,
  mostly 5p, 5d and 6p of heavy elements below 300 eV, with nothing in
  the bundled tables to say those are wrong.
- Not compared with a measurement.

The single components are not covered: `lookup` and
`lookup_with_status` still interpolate across the same intervals and
report `tabulated`.

## The rows of Np–Lr and the equal pairs

`binding_energy.json` stores one value for both members of 77 of its 472
spin-orbit pairs. They are of two kinds, and a third was removed.

**59 pairs are in the rows that follow the Booklet (H–U).** They are
levels a compilation of that kind gives as one unresolved value, or
whose members fall on one integer once rounded to 1 eV; which of the two
applies to each pair was not read against the Booklet for this change
(Co 3p is the one pair that was, see `binding_energy.json` above): 2p of Ne–Al (4), 3p of Ar–Co (10), 3d of
Zn, Ga and As (3), 4p of Kr, Cd–I and Pm (8), 4d of Pr–Sm and Tb–Tm (9),
4f of Pr, Nd, Sm, Gd and Po–Ac (10), 5p of Pr, Nd, Sm, Eu, Dy and Pa (6),
5d of Po–Ac and Pa (7), 6p of Fr and Ra (2). They are unchanged. An equal
pair there records a level that was not resolved; it is not a splitting
of zero, and `get_spin_orbit_split` returning 0.0 for it means "one value
stored".

**The rows of Np–Lr are not from the Booklet, which stops at U. They
are the binding energies of the bundled Yeh–Lindau table.** All 190
values those rows held (11 elements, every label) equal, value for
value, the energy `cross_section.json` stores with each Yeh–Lindau line
of the same subshell. That is why they start at 4s, carry one decimal
and held one value for both members of every doublet: that table has no
j. So does the 7s of Ra–U. What Yeh & Lindau's energy column is for
these elements (calculated or compiled) was not read against the paper
for this change; they are not presented here as measurements, although
the row above describes the file as experimental constants, which holds
for the Booklet rows only.

Against the binding energies the 2018 and 2019 Trzhaskovskaya papers
print, for the members of p, d and f doublets:

| | levels compared | median difference | more than 5 % apart |
|---|--:|--:|--:|
| H–Bi, Booklet rows | 638 | 0.3 % | 97 (12 of the 439 bound by 100 eV or more) |
| Po–U, Booklet rows | 134 | 0.7 % | 15 (5 of 109) |
| Np–Fm, Yeh–Lindau energies, as they were | 96 | 10.9 % | 62 (46 of 80) |

e.g. Np 4f stored 460.4 eV for both members where the paper prints
403.4 and 414.3, and Np 4p 1042.1 eV where it prints 1086.0 and 1327.7.

**The 48 doublets of Np–Fm (4p, 4d, 4f, 5p, 5d, 6p; 96 values) now hold
the values the two papers print**, 92 from the 2018 table and 4 (the
4p1/2 of Bk–Fm, above 1.5 keV) from the 2019 table. Each element's
`sources` entry in the file names the table per label, and a test
compares every one with the bundled paper table. (One of the 96, Es
5p3/2 = 258.7, is the same number as before.)

- **What these values are.** Both papers head the column "experimental
  subshell binding energy" and take it from a compilation (Kibédi et
  al. 2008) that was not read here (see *The spin-orbit reference*):
  for which state of the element, and how far "experimental" holds for
  Z = 93–100, is not established by this project. They are the numbers
  the cross sections of those tables were computed with.
- **Values copied as printed that look irregular.** Np 5p1/2 = 283.4 eV
  is above Pu 5p1/2 = 282.5 (U 259.3, Am 303.0), and the 2002 paper
  prints 274 for Np: a slip of about 10 eV somewhere upstream is
  possible and was not resolved. Cm and Bk 5d3/2 are both 130.4, and
  6p3/2 does not rise with Z (Pu 18.4, Am 18.1, Cm 18.9, Bk 18.3).
- **Direction, against a table that is not their source.** The Eb
  column of `trzhaskovskaya.json` (2001/2002, also headed experimental
  there, from older compilations, integer eV) is by the same authors
  but is a different set of numbers. Of the 96 values, 74 moved closer
  to it, 21 moved away and one is unchanged; the median distance went
  from 8.2 % to 1.6 %. The 21 are shallow levels (5p3/2 of five
  elements, 5d3/2 and 6p3/2 of all eight), and for 6p3/2 the two
  disagree by a factor of 2.2 to 2.7 (Np: 17.5 eV in the 2018 paper,
  45 in the 2001/2002 table, 26.7 stored before). Which is nearer the
  truth is not known: no measurement was read for this change, so for
  these 21 it is a move to a stated source, not a demonstrated
  improvement.
- **What moves with them.** `BindingEnergy.lookup`, `from_string` and
  `get_spin_orbit_split` for those labels (a bare label resolves to the
  j = l + 1/2 member); the MCP `lookup_binding_energy`; the MCP
  `calculate_sensitivity`, whose kinetic energy, IMFP and sensitivity
  follow the binding energy (Np 4p at Al Kα on Scofield, in Si: 0.167 to
  0.155; near a threshold much more); and the ionization threshold of
  `CrossSection` for Np–Fm. With default arguments no cross section
  that was a number became a different number: a line changes between
  `below_threshold` and open at photon energies between the old value
  and the new one (Np 4p at Mg Kα: no value before, because 4p1/2
  counted as open below its table; 0.130 Mb on Scofield now, 4p3/2
  alone, 4p1/2 being closed at 1327.7 eV). With
  `extrapolate_below=True` a bare-label sum can change with the
  component that closed (the same lookup: 0.155 to 0.130).
- **Printed cells now withheld.** Read at every printed cell of every
  line: on Scofield ten cells go from `tabulated` to `below_threshold`,
  the first 4p3/2 cell of each of the eight elements (Np: cell at
  1078.3 eV, 4p3/2 now 1086.0; 2.8 to 13.0 eV below the new values) and
  the first 4d3/2 cell of Es (1031.1 eV) and Fm (1069.2 eV), 1.3 and
  1.8 eV below; one comes back, Es 4d5/2 at 1000 eV (968.4 now, 1003.6
  before). On Yeh–Lindau one, Cf 4p at Mg Kα (0.2285 Mb; threshold now
  1291.5 eV). None on Trzhaskovskaya. The test of *The intensity ratio
  just above an edge* reads the table's cells as printed, so the first
  4d intervals of Es and Fm are still tested and still withheld; over
  every doublet of the three tables that reading changes no result of
  another element.
- **No other element changes**, in any of the functions above.
  `spin_orbit.json` is rebuilt to the same bytes: a pair copied from
  the papers is not counted as another value.
- **Not changed, by choice or for want of a source.** The s levels of
  Np–Fm are printed in the same papers (Np 4s 1500.1, 5s 339.8, 6s
  50.0) and were left at the Yeh–Lindau energies (1171.7, 261.3, 41.4):
  only the doublets were in question. So in all eight rows the stored
  4s now lies below the replaced 4p1/2 and the stored 5s below 5p1/2
  (Np: 261.3 against 283.4), which was not so before. The unresolved 5f
  and 6d are also unchanged. The whole rows of Md, No and Lr (18 equal
  pairs) are Yeh–Lindau energies too, and neither paper covers them.
- **Rebuilding.** `regenerate_cache()` would rebuild this file from the
  maintainer's CSV and lose these 96 values and `sources`, as it would
  the Co 3p correction.

## In-code constants

Two modules carry small curated sets of scalar physical constants
directly in source (no external database is extracted or shipped):

- `core/xps_database.py`: 46 spin-orbit splitting values (one number
  per element/orbital, e.g. Au 4f = 3.67 eV) plus branch ratios from
  the quantum-mechanical degeneracy formula (2l)/(2l+2). The fitters
  hold a doublet at these. No per-value source is recorded for them.
  They are compared with the spin-orbit reference above and not
  replaced by it; eleven disagree with it by more than 0.15 eV (Ti, V
  and Cr 2p; Ge 3p; Ga and Ce 3d; Hf, Ta and W 4d; Hf and Bi 4f),
  and the key `"Ti3d"` holds 6.1 eV for a level of which the 2018 paper
  prints one member only.
- `fitting/templates.py`: chemical-shift starting values for the three
  bundled fitting templates (Si 2p oxide, Ta 4f oxide, C 1s organic),
  likewise widely published reference values used as initial guesses.

## Deliberately NOT bundled

- **The polymer-degradation XPS data used by `examples/10` and an optional
  test** (Zenodo 10.5281/zenodo.7074887, "Revisiting Degradation in the
  XPS Analysis of Polymers Data", CC BY 4.0; data for the Surface and
  Interface Analysis paper DOI 10.1002/sia.7151). Read from a local copy
  (`TOYOMACRO_VAMAS_POLYMER_ZIP`) or fetched by `examples/10 --download`,
  checked against the archive's SHA-256. Nothing from it is in the
  repository or the package; its file comments contain personal paths and
  are never written out by the reader.

- **Scienta analyzer transmission functions** (`data/transmission.py`):
  vendor-measured curves are read from a user-supplied directory
  (`TOYOMACRO_SCIENTA_DATA_DIR`); a power-law fallback is used when absent.
  Vendor data is not redistributed.
- **TPP-2M IMFP** (`data/imfp.py`): implemented as the published formula,
  no data tables shipped. Model TPP-2M; source S. Tanuma, C. J. Powell &
  D. R. Penn, *Surf. Interface Anal.* **21**, 165 (1994), DOI
  10.1002/sia.740210302; equations (3), (4b), (4c), (4d), (4e) and (8).
  Inputs: kinetic energy in eV (the electron's energy in the solid —
  nothing is subtracted internally), N_v valence electrons per atom
  (elements) or per molecule (compounds), density in g/cm³, molecular
  weight in g/mol, band gap in eV (0 for conductors). Eqn (3) yields
  Ångströms; the public functions return nanometres. The quantity is the
  *inelastic* mean free path — elastic scattering is not included, so it
  is not an EAL. Fitted by the authors over 50–2000 eV; they state the
  equations should not be used above 2000 eV, and that deviations are
  largest below 200 eV. The material parameters in `compounds.json` are
  a separate input with separate provenance (see the table above): the
  fidelity of this formula implies nothing about the accuracy of any
  particular entry.
- **NIST SRD compound chemical-shift data**: not bundled and not loaded by
  this package (NIST Standard Reference Data carries redistribution terms
  of its own; only the elemental BE table above is shipped).
- **Transport mean free paths and single-scattering albedos**
  (`data/elastic_scattering.py`): the effective-attenuation-length helpers
  require a caller-supplied IMFP/TRMFP pair, and no TRMFP or albedo data
  is shipped. Jablonski & Powell, *J. Phys. Chem. Ref. Data* **49**,
  033102 (2020), DOI: 10.1063/5.0008576, tabulate both for 41 elemental
  solids and 42 inorganic compounds from 50 eV to 30 keV in their
  supplementary material, which is the obvious candidate and reaches
  HAXPES energies. **Decision: not bundled, and this is a settled policy
  rather than a pending question.** The publication carries the notice
  "© 2020 by the U.S. Secretary of Commerce on behalf of the United
  States. All rights reserved." That notice is not boilerplate: works of
  the U.S. government are ordinarily uncopyrightable, but the Standard
  Reference Data Act (15 U.S.C. § 290e) is a statutory exception that
  lets the Secretary of Commerce hold copyright in standard reference
  data, and NIST states that redistribution of SRD is governed by its
  licensing program. Bundling the supplementary tables would reproduce a
  curated reference database wholesale — the category this project's
  data-rights policy treats as requiring explicit permission, unlike an
  independent transformation of individually cited published values. No
  such permission is documented, so the tables stay out; individual
  values quoted in tests and docs for verification carry citations
  instead. Callers therefore supply TRMFP themselves — from SESSA
  (NIST SRD 100), which reports IMFP and TRMFP per layer and peak; by
  obtaining NIST SRD 64 under its own terms of use and deriving a
  transport mean free path from its elastic-scattering cross sections
  (SRD 64 carries redistribution terms of its own, which is the user's
  side of the arrangement, not this package's); or from their own
  calculations — in the same unit, for the same material, at the same
  kinetic energy as the IMFP they pair it with (NIST SRD 71 supplies
  only the paired IMFP, not the TRMFP).
  `DescribedLength` and the report functions exist to record exactly
  those three declarations plus the source, and to check the pair where
  declared. Revisiting the decision requires documented permission from
  NIST covering redistribution, plus the usual bar for a bundled
  dataset: primary-source verification, numerical examples as tests,
  and an independent audit.
- **SESSA output** (`data/sessa.py`): a reader for the `sam_par.txt`
  that SESSA's `PROJECT SAVE OUTPUT` writes, which is the first of the
  three routes above. Code only, in the same arrangement as the Scienta
  transmission adapter: no SESSA data is bundled, SESSA is not a
  dependency, the package never runs it, and the test fixtures are
  invented text in SESSA's layout rather than any fragment of a real
  output file. The user runs SESSA under their own NIST SRD 100 licence
  and this package reads the file they produced, exactly as it reads
  their spectra.

## Rebuilding a table

The directory is called `_cache/` for historical reasons. Its contents
are **shipped reference data**, not a disposable cache: they are
reviewed, described above, and pinned by tests. The `Common/data/*.csv`
files they were originally built from are not part of this repository
and are not shipped. For `cross_section.json` the maintainer's CSV was
corrected together with the JSON in 2026-10 (above); a CSV from before
that would write the old errors back.

A missing table therefore raises rather than rebuilding itself. The
earlier behaviour — delete the file, do a lookup, get it back — was a
way to replace a reference dataset with whatever a local CSV happened to
contain, without review. That is not hypothetical. On the maintainer's
machine today, rebuilding `compounds.json` from the current CSV produces
166 entries instead of 109, **drops `Si3N4`** (split there into two
phases under different names, so `CompoundDB.get_properties("Si3N4")`
would start returning `None`), and moves the parameters of Al2O3, GaAs,
SiC and SiO2 — the four with published counterparts — toward the 2019
values. Any of that may be the right change to make; none of it should
happen because a file was deleted.

To rebuild deliberately, set `TOYOMACRO_REGENERATE_DATA=1`. The loader
then warns that the result is unreviewed and writes it in place, so the
change appears in a diff and can be reviewed like any other change to a
reference dataset.
