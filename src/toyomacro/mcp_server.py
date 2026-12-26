"""MCP server exposing the toyomacro XPS analysis engine.

Makes the public engine callable from any MCP client (Claude Code,
Claude Desktop, custom agents) — reference-data lookups, spectrum
fitting, and GVRT roundtrip experiments.

Requires the ``mcp`` extra::

    pip install -e ".[mcp]"      # from a clone; the package is not on PyPI

Run::

    python -m toyomacro.mcp_server

Every tool returns a JSON string so results are directly machine-readable.
"""

from __future__ import annotations

import importlib
import json
import math

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("toyomacro", instructions=(
    "XPS (X-ray Photoelectron Spectroscopy) analysis engine. "
    "Look up binding energies, compute simplified intrinsic "
    "sensitivities (cross-section x IMFP, no instrument response), list "
    "fitting templates, fit spectrum files, and run GVRT image-roundtrip "
    "experiments to characterize solver accuracy vs. noise."
))


@mcp.tool()
def lookup_binding_energy(element: str, orbital: str) -> str:
    """Look up the reference binding energy for a core level.

    The binding energy is the elemental table (mostly integer eV). The
    spin-orbit splitting is the spin-orbit reference
    (BindingEnergy.get_spin_orbit): the difference of two tabulated
    binding energies each printed to 0.1 eV. It is an unverified table
    difference, not a measurement of the sample, and not the value the
    fitters hold a doublet at.
    `spin_orbit_split_eV` is given only when the state is "adopted",
    that is, checked against an independent measurement. No entry is
    yet, so it is null for every level. A "provisional" value agreed
    with another bundled value only: for most an integer-eV table,
    against which a splitting about 1 eV off passes, for the rest the
    fitters' in-code value, which has no recorded source. It is not
    given here. The `spin_orbit` object
    always carries the raw, unverified
    BE(j-) - BE(j+) where the reference has one (negative ones with
    their sign), the source table, state and reason. There, 0.0 with
    `unresolved_at_precision` means the two members are printed equal,
    not a splitting of zero. `spin_orbit` is null for a label the
    reference cannot read. A level this tool has no binding energy for
    returns the error and no spin-orbit entry, although the reference
    may hold one.

    Args:
        element: Element symbol (e.g. 'Si', 'O', 'C', 'Ta', 'Au').
        orbital: Orbital name (e.g. '2p', '1s', '4f', '3d').
    """
    from toyomacro.data import BindingEnergy

    be = BindingEnergy.lookup(element, orbital)
    if be is None:
        return json.dumps({"error": f"No binding energy for {element} {orbital}"})
    try:
        so = BindingEnergy.get_spin_orbit(element, orbital.strip())
    except ValueError:
        return json.dumps({
            "element": element,
            "orbital": orbital,
            "binding_energy_eV": be,
            "spin_orbit_split_eV": None,
            "spin_orbit": None,
        })
    return json.dumps({
        "element": element,
        "orbital": orbital,
        "binding_energy_eV": be,
        "spin_orbit_split_eV": so.split_eV if so.state == "adopted" else None,
        "spin_orbit": {
            "j_plus": so.j_plus,
            "j_minus": so.j_minus,
            "split_eV": so.split_eV,
            "precision_eV": so.precision_eV,
            "source_table": so.source_table,
            "be_j_plus_eV": so.be_j_plus_eV,
            "be_j_minus_eV": so.be_j_minus_eV,
            "state": so.state,
            "state_reason": so.state_reason,
            "unresolved_at_precision": so.unresolved_at_precision,
            "statistical_ratio": so.statistical_ratio,
        },
    })


@mcp.tool()
def calculate_sensitivity(
    element: str,
    orbital: str,
    photon_energy: float = 9251.7,
    compound: str = "SiO2",
    table: str | None = None,
) -> str:
    """Calculate a simplified intrinsic sensitivity, sigma x lambda.

    sigma is the photoionization cross-section from whichever table is
    the process default (reported as `cross_section_table` in the result;
    Yeh & Lindau 1985 unless changed) and lambda the TPP-2M inelastic
    mean free path in the given matrix compound. Divide a measured peak
    area by the sensitivity to get a quantity proportional to atomic
    concentration.

    The result is NOT a complete AMRSF and NOT an instrument-specific
    sensitivity factor. It omits analyzer transmission, detector
    response, elastic-scattering / EAL corrections, the photoelectron
    angular distribution, x-ray polarization, and the source/analyzer
    geometry. Absolute composition from this number alone is not
    traceable; use it for relative comparisons, or supply the instrument
    factors yourself.

    Analyzer transmission T(KE/Ep) is a separate, instrument- and
    configuration-specific factor that this tool never applies. Do not
    apply it twice: if the peak areas were taken from a
    transmission-corrected spectrum, leave this sensitivity as it is.

    The tables are not on a common scale: Yeh & Lindau and Scofield are
    Mb, Trzhaskovskaya kb. `cross_section_unit` and `sensitivity_unit` are
    populated only where the unit was read from the primary source; for
    an inferred unit they are null and the candidate travels in
    `cross_section_inferred_unit` / `sensitivity_inferred_unit`, with
    `cross_section_unit_status` saying which case you are in. Do not
    convert on an inferred unit. Sensitivities are comparable only
    between calls that used the same table. Trzhaskovskaya values are
    for completely filled subshells (kb, as its tables state): for an
    open valence subshell they overstate sigma by (2j+1)/N_j, and nothing
    here applies that factor.

    A bare orbital such as '2p' is the summed spin-orbit doublet, which
    is what a measured peak envelope contains; pass '2p3/2' for one
    component.

    Both factors extrapolate at HAXPES energies, and the default
    photon energy is a HAXPES line, so the *default* call extrapolates
    both:

    - lambda excludes elastic scattering, so it is an IMFP and not an
      effective attenuation length. TPP-2M is fitted over 50-2000 eV
      kinetic energy; outside that the returned lambda is an
      extrapolation, flagged as `imfp_extrapolated`.
    - sigma is interpolated between the valid cells of the requested
      line. Above a line's last valid cell the value is a power law
      fitted to its last few cells, flagged as
      `cross_section_extrapolated` — unless the table prints a cell
      above it that is withheld as a suspected source misprint
      (`CrossSection.withheld_cells()`), in which case there is no value. The default Yeh & Lindau table
      stops at 8047.8 eV, below the 9251.7 eV default. Below a line's
      first valid cell there is no value, and the call returns an error
      naming that state.

    A photon energy at or below the binding energy leaves no positive
    kinetic energy for lambda, and the call returns an error, also where
    the table has a cross-section at that energy.

    The range is each line's own, not the table's energy grid:
    `cross_section_status` and `cross_section_components` (status,
    method, valid range and threshold of each j component) say where
    the value came from. `cross_section_table_range_eV` is the table's
    whole grid, kept for reference; it is not what the flag is judged
    on, and it is null for 'trzhaskovskaya', which is tabulated at
    photoelectron energies: each of its lines starts at 100 eV kinetic
    energy, its own binding energy plus 100 eV in photon energy. Within the
    range, sigma is a monotone piecewise cubic through the tabulated
    cells in log-log space, so at a tabulated energy it is the tabulated
    value. An orbital the default table does not carry returns an error,
    not an estimate: Yeh & Lindau lists no level bound by more than about
    1.5 keV, so deep levels at HAXPES energies are not in it.

    A j-resolved request the table cannot answer is refused rather than
    reconstructed. The default table (Yeh & Lindau) stores no j-resolved
    key, so asking it for '2p3/2' returns an error rather than a value
    split from the doublet by an assumed branching ratio. Ask for the
    bare orbital, or pass table='scofield' / 'trzhaskovskaya'. See
    `docs/API.md` section 5 for the per-table behavior.

    Args:
        element: Element symbol (e.g. 'Si', 'O').
        orbital: Orbital name (e.g. '2p', '1s').
        photon_energy: X-ray photon energy in eV.
            Default 9251.7 (Ga Ka); Al Ka is 1486.6.
        compound: Matrix compound for the IMFP (e.g. 'SiO2', 'Si').
            Default 'SiO2', whatever the element: lambda, and so the
            sensitivity, depends on it. Pass the actual matrix; the
            value used is reported back as `compound`.
        table: Cross-section table: 'yeh_lindau', 'scofield' or
            'trzhaskovskaya'. Default: the package default (Yeh & Lindau),
            which carries no level bound by more than about 1.5 keV — pass
            'scofield' for deep levels at HAXPES energies.
    """
    from toyomacro.data import IMFP, BindingEnergy, CrossSection
    from toyomacro.data.cross_section import AVAILABLE_TABLES
    from toyomacro.data.imfp import TPP2M_FITTED_RANGE_EV

    if table is not None and table not in AVAILABLE_TABLES:
        return json.dumps({"error": f"Unknown table '{table}'. Choose from {list(AVAILABLE_TABLES)}"})
    table_name = table or CrossSection.get_default_table()

    be = BindingEnergy.lookup(element, orbital)
    if be is None:
        return json.dumps({"error": f"No binding energy for {element} {orbital}"})
    ke = photon_energy - be
    found = CrossSection.lookup_with_status(element, orbital, photon_energy, table_name)
    sigma = found.value
    if sigma is None or sigma <= 0.0:
        why = {
            "not_in_table": "the subshell is not tabulated there",
            "below_threshold": "the energy is below its binding energy",
            "unoccupied": "the subshell is empty in the table's ground state",
            "outside_range_below": (
                "the energy is below the line's first tabulated cell, where "
                "a power law has no support (threshold region)"),
            "outside_range_above": (
                "the energy is above the line's only tabulated cell, or above its "
                "last one where a cell printed above it is withheld as a suspected "
                "source misprint"),
        }[found.status]
        return json.dumps({
            "error": (f"No cross-section for {element} {orbital} at {photon_energy} eV "
                      f"in the '{table_name}' table: {why}"
                      + ("" if table_name == "scofield" or found.status != "not_in_table"
                         else "; for deep levels at HAXPES energies try table='scofield'")),
            "cross_section_status": found.status,
            "cross_section_components": _components_json(found),
        })
    # The cross-section is evaluated at its threshold (hv == BE), where the
    # photoelectron leaves with no kinetic energy and TPP-2M has no value.
    # Refuse here rather than let the IMFP's ValueError escape the tool.
    # A non-finite ke, which TPP-2M rejects too, is refused the same way
    # and reported as null: NaN and Infinity are not JSON.
    if not (math.isfinite(ke) and ke > 0.0):
        return json.dumps({
            "error": (f"No IMFP for {element} {orbital} at {photon_energy} eV: "
                      f"the kinetic energy hv - BE = {ke} eV is not finite and positive "
                      f"(binding energy {be} eV)"),
            "binding_energy_eV": be,
            "kinetic_energy_eV": ke if math.isfinite(ke) else None,
            "cross_section_status": found.status,
            "cross_section_components": _components_json(found),
        })
    lam = IMFP.tpp2m(kinetic_energy=ke, compound=compound)
    lo, hi = TPP2M_FITTED_RANGE_EV
    # Report sigma's state alongside lambda's. Flagging only the IMFP
    # would imply the cross-section is on firmer ground at the same
    # energy, and at the HAXPES default it is not. The flag is judged on
    # the line's own cells: the table grid (kept below for reference)
    # called Tl 5d at He I "not extrapolated" although Yeh-Lindau prints
    # it only from 40.8 eV.
    try:
        grid = CrossSection.get_available_photon_energies(table=table_name)
    except ValueError:
        # Trzhaskovskaya has no shared photon-energy grid: each line's
        # cells are its photoelectron energies plus its binding energy.
        grid = []
    cs_lo, cs_hi = (min(grid), max(grid)) if grid else (None, None)
    # Carry the unit through with its status intact. Collapsing an
    # inferred unit into a single confirmed-looking string here would
    # undo the separation `unit_info()` exists to keep — so a unit that
    # was never read from a primary source stays None, and the candidate
    # travels in its own field.
    units = CrossSection.unit_info(table_name)
    sens_unit = f"{units['unit']}*nm" if units["unit"] else None
    sens_inferred = (
        f"{units['inferred_unit']}*nm" if units["inferred_unit"] else None
    )
    return json.dumps({
        "element": element,
        "orbital": orbital,
        "photon_energy_eV": photon_energy,
        "binding_energy_eV": be,
        "kinetic_energy_eV": ke,
        "cross_section": sigma,
        "cross_section_table": table_name,
        "cross_section_unit": units["unit"],
        "cross_section_inferred_unit": units["inferred_unit"],
        "cross_section_unit_status": units["status"],
        "cross_section_table_range_eV": [cs_lo, cs_hi] if grid else None,
        "cross_section_status": found.status,
        "cross_section_extrapolated": found.status != "tabulated",
        "cross_section_components": _components_json(found),
        "imfp_nm": lam,
        "imfp_model": "TPP-2M (Tanuma, Powell & Penn 1994); inelastic only",
        "imfp_fitted_range_eV": [lo, hi],
        "imfp_extrapolated": not (lo <= ke <= hi),
        "sensitivity": sigma * lam,
        "sensitivity_unit": sens_unit,
        "sensitivity_inferred_unit": sens_inferred,
        "sensitivity_model": (
            "simplified intrinsic sensitivity = cross-section x IMFP; "
            "not a complete AMRSF. Excludes analyzer transmission, "
            "detector response, elastic scattering/EAL, angular "
            "distribution, polarization and geometry"
        ),
        "compound": compound,
    })


def _components_json(found) -> list[dict]:
    """The per-component states of a CrossSectionLookup, JSON-ready."""
    return [
        {
            "orbital": p.orbital,
            "status": p.status,
            "value": p.value,
            "method": p.method,
            "valid_range_eV": list(p.valid_range_eV) if p.valid_range_eV else None,
            "threshold_eV": p.threshold_eV,
            "printed_binding_energy_eV": p.printed_binding_energy_eV,
        }
        for p in found.components
    ]


@mcp.tool()
def list_fitting_templates() -> str:
    """List the built-in XPS fitting templates (chemical-state models)."""
    from toyomacro.fitting.templates import get_template, list_templates

    out = []
    for name in list_templates():
        t = get_template(name)
        out.append({
            "name": t.name,
            "element": t.element,
            "description": t.description,
            "peaks": [p.name for p in t.peaks],
        })
    return json.dumps(out)


@mcp.tool()
def fit_spectrum_file(
    path: str,
    element: str = "",
    region: int = 0,
) -> str:
    """Fit an XPS spectrum file with AutoFitter and return the decomposition.

    Supported formats: VAMAS (.vms), Igor Pro (.pxt), NPL (.npl),
    SES text (.txt), Scienta Omicron PEAK HDF5 (.h5). Angle-resolved
    data is summed over angles. A PEAK file that states `au` has an
    intensity in arbitrary units, not counts. PEAK's .ibw export of the same measurement labels
    its energy axis kinetic even when it is binding energy: give the .h5.

    Args:
        path: Path to the spectrum file. A relative path resolves
            against the server process's working directory, which the
            MCP client chooses and may not be the caller's; prefer an
            absolute path.
        element: XPS label for template-based fitting (e.g. 'Si2p',
            'Ta4f', 'C1s'). Empty = automatic peak detection.
        region: Region index for multi-region files. For VAMAS this counts
            the blocks the reader returns, which can differ from the
            block's position in the file when out-of-scope blocks are
            skipped; the result reports both (`region_name`,
            `source_region_index`).
    """
    import numpy as np

    from toyomacro.core import Spectrum
    from toyomacro.fitting import AutoFitter
    from toyomacro.io.readers import create_reader

    raw = create_reader(path).read(region)
    intensity = np.asarray(raw.specdata, dtype=np.float64)
    while intensity.ndim > 1:
        intensity = intensity.sum(axis=-1)
    energy_type = "KE" if raw.metadata.energy_scale.lower().startswith("k") else "BE"
    spectrum = Spectrum(
        energy=np.asarray(raw.energy, dtype=np.float64),
        intensity=intensity,
        energy_type=energy_type,
        element=element or None,
    )

    result = AutoFitter().fit(spectrum)
    fit = result.fitting_result
    components = [
        {
            "center_eV": c.center,
            # PeakComponent follows the MATLAB fitpara layout:
            # `height` holds the integrated area, `area` the peak height.
            "integrated_area": c.height,
            "peak_height": c.area,
            "fwhm_gauss_eV": c.fwhm_g,
            "fwhm_lorentz_eV": c.fwhm_l,
        }
        for c in fit.components
    ]
    return json.dumps({
        "region_name": raw.metadata.region,
        "source_region_index": raw.metadata.source_region_index,
        "success": result.success,
        "message": result.message,
        "r_squared": result.r_squared,
        "n_components": fit.n_components,
        "background": fit.background.type,
        "components": components,
    })


@mcp.tool()
def gvrt_run(
    image_path: str = "",
    size: int = 256,
    solver: str = "taylor",
    noise: str = "Moderate",
    exact: bool = False,
    output_png: str = "",
) -> str:
    """Run a GVRT roundtrip: image -> Voigt spectra -> noise -> fit -> image.

    Encodes an RGB image as per-pixel Voigt parameters (R=amplitude,
    G=energy shift, B=FWHM), generates one spectrum per pixel, adds
    Poisson noise, fits every spectrum, and reconstructs the image.
    Per-channel PSNR measures how well each parameter survives the
    roundtrip — a direct, visual accuracy metric for the solver.

    Args:
        image_path: Input image file. Empty = built-in demo image.
        size: Demo image edge length in pixels (ignored with image_path).
        solver: 'taylor' (fast), 'taylor6', or 'dict2d_parabola'
            (best quality).
        noise: 'None', 'Subtle', 'Weak', 'Small', 'Moderate', 'Strong',
            'Intense', or 'lamX' notation.
        exact: Use exact Voigt generation (slower; avoids Taylor
            linearization artifacts at large shifts).
        output_png: If set, save an original/reconstructed/difference
            figure to this path.
    """
    result = _run_gvrt(image_path, size, solver, noise, exact)

    if output_png:
        _save_gvrt_figure(result, output_png)

    return json.dumps(_gvrt_result_dict(result))


@mcp.tool()
def gvrt_sweep(
    noise_levels: str = "None,Weak,Moderate,Strong",
    size: int = 192,
    solver: str = "taylor",
    exact: bool = False,
) -> str:
    """Run GVRT roundtrips across noise levels (accuracy-vs-noise ladder).

    Args:
        noise_levels: Comma-separated noise level names or lamX values.
        size: Demo image edge length in pixels.
        solver: 'taylor', 'taylor6', or 'dict2d_parabola'.
        exact: Use exact Voigt generation.
    """
    out = []
    for level in [s.strip() for s in noise_levels.split(",") if s.strip()]:
        result = _run_gvrt("", size, solver, level, exact)
        out.append(_gvrt_result_dict(result))
    return json.dumps(out)


# ---------------------------------------------------------------------------
# GVRT helpers
# ---------------------------------------------------------------------------


def _run_gvrt(image_path: str, size: int, solver: str, noise: str, exact: bool):
    from toyomacro.voigtfit.gvrt_service import (
        GVRTConfig,
        GVRTService,
        make_demo_image,
        prepare_image,
    )

    image = prepare_image(image_path) if image_path else make_demo_image(size)
    config = GVRTConfig(solver=solver, noise_level=noise, exact_voigt=exact)
    return GVRTService().run(image, config)


def _gvrt_result_dict(result) -> dict:
    return {
        "solver": result.solver,
        "noise_level": result.noise_level,
        "n_spectra": result.n_spectra,
        "psnr_dB": {
            "amplitude": result.psnr.amplitude,
            "shift": result.psnr.shift,
            "fwhm": result.psnr.fwhm,
            "average": result.psnr.total,
        },
        "amp_rmse": result.amp_rmse,
        "shift_rmse_eV": result.shift_rmse,
        "fwhm_rmse_eV": result.fwhm_rmse,
        "throughput_spectra_per_s": result.throughput,
        "gen_time_s": result.gen_time,
        "fit_time_s": result.fit_time,
    }


def _save_gvrt_figure(result, output_png: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    diff = np.abs(
        result.original.astype(np.int16) - result.reconstructed.astype(np.int16)
    ).astype(np.uint8)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    for ax, img, title in [
        (axes[0], result.original, "original"),
        (axes[1], result.reconstructed, "reconstructed"),
        (axes[2], diff, "|difference|"),
    ]:
        ax.imshow(img)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle(f"avg PSNR {result.psnr.total:.1f} dB", fontsize=10)
    fig.tight_layout()
    fig.savefig(output_png, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------

# Everything the tools import lazily. The imports stay inside the tools so
# that importing this module (tests, introspection) remains cheap; the
# server imports them once before it starts reading stdin.
_PRELOAD_MODULES = (
    "numpy",
    "scipy.optimize",
    "scipy.special",
    "PIL.Image",
    "toyomacro.core",
    "toyomacro.data",
    "toyomacro.data.cross_section",
    "toyomacro.data.imfp",
    "toyomacro.background",
    "toyomacro.lineshape",
    "toyomacro.fitting",
    "toyomacro.fitting.autofitter",
    "toyomacro.fitting.template_bridge",
    "toyomacro.fitting.templates",
    "toyomacro.io.readers",
    "toyomacro.voigtfit.auto_grouping",
    "toyomacro.voigtfit.dictionary_solver",
    "toyomacro.voigtfit.gvrt_service",
    "toyomacro.voigtfit.image_utils",
    "toyomacro.voigtfit.memory",
    "toyomacro.voigtfit.multipeak_solver",
    "toyomacro.voigtfit.spectra_generator",
)


def _preload() -> None:
    """Import every module the tools need before the stdio loop starts.

    A first tool call that hung on Windows until the client sent another
    message was reported; the tools' first-time imports ran while the
    transport's reader thread held a pending read on stdin. Importing
    up front keeps that work out of the request path. matplotlib is
    switched to the non-interactive Agg backend here, before pyplot is
    imported, as ``_save_gvrt_figure`` needs. The list covers the tool
    bodies and the lazy imports of the library code they reach; what
    the first figure save loads on its own (the Agg backend module,
    PIL's image plugins) is not in it.
    """
    import matplotlib

    matplotlib.use("Agg")
    importlib.import_module("matplotlib.pyplot")
    for name in _PRELOAD_MODULES:
        importlib.import_module(name)


if __name__ == "__main__":
    _preload()
    mcp.run()
