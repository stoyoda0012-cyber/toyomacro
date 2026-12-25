"""In-test builders for synthetic XPS instrument files.

These generate small but structurally valid PXT (Igor packed experiment),
IBW (standalone Igor wave v5), VAMAS, NPL, SES-text and PEAK HDF5 files from scratch,
so the reader tests can run on any machine / public CI without the private
measured-data tree (``TOYOMACRO_TESTDATA``).

The binary layouts mirror exactly what the readers parse (see
``toyomacro/io/readers/pxt_reader.py`` for offsets); they are not full
implementations of the vendor formats.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

# --- Igor binary wave builders -----------------------------------------

_WAVE_TYPE_FLOAT32 = 2

# Header sizes as parsed by pxt_reader: bin header 64 bytes + wave header
_V3_HEADER_SIZE = 64 + 328
_V5_HEADER_SIZE = 64 + 320


def _pack_dims(data: np.ndarray) -> list[int]:
    dims = list(data.shape) + [0, 0, 0, 0]
    return dims[:4]


def build_wave_v3(
    data: np.ndarray,
    notes: str,
    x_ini: tuple[float, ...] = (0.0,),
    x_delta: tuple[float, ...] = (1.0,),
) -> bytes:
    """Serialize a v3 Igor binary wave blob (as embedded in .pxt files)."""
    data32 = np.asarray(data, dtype=np.float32)
    notes_b = notes.encode("latin-1")

    hdr = bytearray(_V3_HEADER_SIZE)
    hdr[0:2] = struct.pack("<h", 3)  # bin header version
    hdr[16:20] = struct.pack("<i", 0)  # formula_size
    hdr[20:24] = struct.pack("<i", len(notes_b))  # note_size
    # Wave header fields at wave_start + 88 (v3)
    hdr[88:90] = struct.pack("<H", _WAVE_TYPE_FLOAT32)
    hdr[140:156] = struct.pack("<4i", *_pack_dims(data32))
    sfa = list(x_delta) + [0.0] * (4 - len(x_delta))
    sfb = list(x_ini) + [0.0] * (4 - len(x_ini))
    hdr[156:188] = struct.pack("<4d", *sfa)
    hdr[188:220] = struct.pack("<4d", *sfb)

    return bytes(hdr) + data32.tobytes(order="F") + notes_b


def write_pxt(
    path: Path,
    regions: list[tuple[np.ndarray, str]],
    x_ini: tuple[float, ...] = (100.0,),
    x_delta: tuple[float, ...] = (0.05,),
) -> Path:
    """Write a packed-experiment .pxt file with one wave record per region.

    Args:
        path: Output path.
        regions: (data, wave_notes) per region. Notes use "key=value\\r" lines.
        x_ini / x_delta: Axis scaling shared by all regions.
    """
    blob = b""
    for data, notes in regions:
        wave = build_wave_v3(data, notes, x_ini=x_ini, x_delta=x_delta)
        blob += struct.pack("<HHI", 3, 5, len(wave)) + wave  # record type 3
    blob += struct.pack("<HHI", 0, 0, 0)  # END marker
    path.write_bytes(blob)
    return path


def write_ibw(
    path: Path,
    data: np.ndarray,
    notes: str,
    x_ini: tuple[float, ...] = (100.0,),
    x_delta: tuple[float, ...] = (0.05,),
) -> Path:
    """Write a standalone Igor binary wave v5 (.ibw) file."""
    data32 = np.asarray(data, dtype=np.float32)
    notes_b = notes.encode("latin-1")

    hdr = bytearray(_V5_HEADER_SIZE)
    hdr[0:2] = struct.pack("<h", 5)  # bin header version
    hdr[8:12] = struct.pack("<i", 0)  # formula_size
    hdr[12:16] = struct.pack("<i", len(notes_b))  # note_size
    # Wave header fields at wave_start + 80 (v5)
    hdr[80:82] = struct.pack("<H", _WAVE_TYPE_FLOAT32)
    hdr[132:148] = struct.pack("<4i", *_pack_dims(data32))
    sfa = list(x_delta) + [0.0] * (4 - len(x_delta))
    sfb = list(x_ini) + [0.0] * (4 - len(x_ini))
    hdr[148:180] = struct.pack("<4d", *sfa)
    hdr[180:212] = struct.pack("<4d", *sfb)

    path.write_bytes(bytes(hdr) + data32.tobytes(order="F") + notes_b)
    return path


def make_notes(pairs: dict[str, object]) -> str:
    """Format wave notes as Scienta-style "key=value" CR-separated lines."""
    return "".join(f"{k}={v}\r" for k, v in pairs.items())


# --- Text format builders ----------------------------------------------


def write_vamas(
    path: Path,
    n_energy: int = 16,
    e_ini: float = 380.0,
    e_step: float = 0.1,
    n_sweeps: int = 4,
) -> Path:
    """Write a minimal single-region VAMAS (.vms) file (XPS block layout)."""
    lines: list[str] = []
    # File header: 12 non-empty lines; line[5] = n_regions
    header = ["x"] * 12
    header[0] = "VAMAS Surface Chemical Analysis Standard Data Transfer Format 1988 May 4"
    header[5] = "1"
    lines += header
    # Region header: 9 lines; [0..5] datetime, [8] = "XPS"
    region = ["2026", "1", "15", "10", "30", "0", "0", "0", "XPS"]
    lines += region
    # Extended header: 34 lines for "XPS" blocks
    ext = ["0"] * 34
    ext[18] = str(e_ini)
    ext[19] = str(e_step)
    ext[20] = "1"  # n_slices
    ext[25] = str(n_sweeps)
    ext[31] = str(n_energy)
    lines += ext
    # Data
    lines += [str(1000 + 10 * i) for i in range(n_energy)]
    path.write_text("\n".join(lines) + "\n")
    return path


def vamas_iso_block(
    block_id: str = "C 1s/1",
    n_energy: int = 16,
    x_start: float = 1186.6,
    x_step: float = 0.1,
    technique: str = "XPS",
    x_label: str = "Kinetic Energy",
    comments: tuple[str, ...] = ("comment one", "comment two"),
    transition: str = "",
    year: str = "2026",
    source_energy: str = "1486.6",
    pass_energy: str = "50",
    analyser_mode: str = "FAT",
    work_function: str = "1e+037",
    n_scans: str = "4",
    collection_time: str = "0.05",
    exp_values: tuple[str, ...] = ("0",),
    variables: tuple[tuple[str, str], ...] = (("Counts", "d"), ("Transmission", "d")),
    ordinates: list[str] | None = None,
) -> list[str]:
    """One ISO 14976 block (NORM / REGULAR), as the lines CasaXPS writes."""
    n_var = len(variables)
    if ordinates is None:
        ordinates = []
        for i in range(n_energy):
            ordinates.append(str(1000.0 + 10.5 * i))
            ordinates += [str(0.9 + 0.001 * i)] * (n_var - 1)
    lines = [block_id, "sample", year, "1", "15", "10", "30", "0", "0",
             str(len(comments)), *comments, technique, *exp_values,
             "Al", source_energy, "1e+037", "1e+037", "1e+037", "1e+037", "1e+037",
             analyser_mode, pass_energy,
             *(["0.5"] if technique == "AES diff" else []),  # differential width
             "1e+037", work_function, "1e+037", "1e+037", "1e+037",
             "1e+037", "1e+037", "C", transition, "-1",
             x_label, "eV", str(x_start), str(x_step), str(n_var)]
    for label, unit in variables:
        lines += [label, unit]
    lines += ["pulse counting", collection_time, n_scans, "1e+037",
              "1e+037", "1e+037", "1e+037",
              "1", "MFP Exponent", "d", "0",
              str(len(ordinates))]
    lines += ["0", "1"] * n_var
    lines += ordinates
    return lines


def write_vamas_iso(
    path: Path,
    blocks: list[list[str]] | None = None,
    file_comments: tuple[str, ...] = ("Casa Info Follows CasaXPS Version 2.3.25PR1.0", "0",
                                      "", "C:\\Users\\someone\\data.vms"),
    exp_mode: str = "NORM",
    scan_mode: str = "REGULAR",
    n_exp_vars: int = 1,
    manual_items: tuple[str, ...] = (),
    inclusion: tuple[str, ...] = (),
    terminator: str = "end of experiment",
) -> Path:
    """Write an ISO 14976 VAMAS file in the layout CasaXPS exports.

    Variable-length parts are written with their counts, an empty line is
    a field, and the default file comment contains a path (as real files
    do) so that tests can check it is not persisted.
    """
    if blocks is None:
        blocks = [vamas_iso_block()]
    lines = ["VAMAS Surface Chemical Analysis Standard Data Transfer Format 1988 May 4",
             "Not Specified", "Not Specified", "Not Specified", "Not Specified",
             str(len(file_comments)), *file_comments, exp_mode, scan_mode, "0",
             str(n_exp_vars)]
    for k in range(n_exp_vars):
        lines += [f"Exp Variable {k + 1}", "d"]
    lines += [str(len(inclusion)), *inclusion, str(len(manual_items)), *manual_items,
              "0", "0", str(len(blocks))]
    for block in blocks:
        lines += block
    lines.append(terminator)
    # Bytes, not write_text: on Windows text mode would turn each "\n" of
    # the CRLF into another CRLF and double every line break.
    path.write_bytes(("\r\n".join(lines) + "\r\n").encode("utf-8"))
    return path


def write_npl(
    path: Path,
    n_energy: int = 16,
    e_ini: float = 1100.0,
    e_step: float = -0.1,
    excitation_energy: str = "1486.6",
    energy_label: str = "kinetic energy",
    region_base: str = "Au4f",
) -> Path:
    """Write a minimal single-region, named-region NPL (.npl) file.

    Pass a non-numeric ``excitation_energy`` (e.g. ``"none"``) to simulate
    a file where hv is not recorded.
    """
    lines: list[str] = []
    # File header: 14 lines; [7] = n_regions
    header = ["x"] * 14
    header[7] = "1"
    lines += header
    # Region header: 31 lines; [2..4] date, [14] hv, [29] name, [30] flag
    region = ["0"] * 31
    region[2], region[3], region[4] = "2026", "1", "15"
    region[14] = excitation_energy
    region[29] = region_base
    region[30] = "1"  # named region (flag != "-1")
    lines += region
    # Extended header: 19 lines (named region)
    ext = ["0"] * 19
    ext[1] = energy_label
    ext[3] = str(e_ini)
    ext[4] = str(e_step)
    ext[5] = "1"  # n_slices
    ext[10] = "8"  # n_sweeps
    ext[16] = str(n_energy)
    lines += ext
    # Data
    lines += [str(500 + 5 * i) for i in range(n_energy)]
    path.write_text("\n".join(lines) + "\n")
    return path


def write_ses_txt(
    path: Path,
    n_energy: int = 12,
    n_angle: int = 4,
    lens_mode: str = "Angular56",
    extra_info: dict[str, str] | None = None,
) -> Path:
    """Write a minimal SES INI-style text export with one 2D region."""
    energy = 100.0 + 0.1 * np.arange(n_energy)
    angle = -7.0 + 1.0 * np.arange(n_angle)
    rng = np.random.default_rng(0)
    block = rng.integers(100, 200, size=(n_energy, n_angle))

    info = {
        "Region Name": "Si2p",
        "Excitation Energy": "1486.6",
        "Energy Scale": "Kinetic",
        "Lens Mode": lens_mode,
        "Pass Energy": "50",
        "Number of Sweeps": "2",
        "Number of Slices": "1",
    }
    info.update(extra_info or {})

    out = ["[Info]", "Number of Regions=1", "Version=1.3.1", ""]
    out += [
        "[Region 1]",
        f"Dimension 1 scale={' '.join(f'{e:.3f}' for e in energy)}",
        "Dimension 2 name=Y-Scale [deg]",
        f"Dimension 2 scale={' '.join(f'{a:.3f}' for a in angle)}",
        "",
        "[Info 1]",
    ]
    out += [f"{k}={v}" for k, v in info.items()]
    out += ["", "[Data 1]"]
    for i in range(n_energy):
        row = " ".join(str(int(v)) for v in block[i])
        out.append(f"{energy[i]:.3f} {row}")
    path.write_text("\n".join(out) + "\n")
    return path


# --- Scienta Omicron PEAK HDF5 ------------------------------------------


def write_peak_h5(
    path: Path,
    image: np.ndarray,
    energy: np.ndarray,
    detector: np.ndarray | None = None,
    *,
    energy_mode: str = "Binding",
    lens_mode: str = "Transmission",
    detector_label: str = "PositionX",
    detector_unit: str = "mm",
    name: str = "Si 2p",
    excitation_energy: float | None = 1486.7,
    pass_energy: float | None = 100.0,
    loop_count: int | None = 1,
    start_time: str | None = "2020-01-02T03:04:05",
    intensity_unit: str | None = "au",
    version: int = 5,
    vendor: str = "Scienta Omicron",
    file_type: str = "Spectrum",
    write_axes_attr: bool = True,
    write_axis_scaling: bool = True,
) -> Path:
    """Write a PEAK-like spectrum file.

    ``image`` is given energy-first, ``(n_energy, n_detector)`` or
    ``(n_energy,)``, and stored the way PEAK stores it: detector first.
    ``energy`` and ``detector`` are channel centres on a uniform grid.
    As in a PEAK file they go into the ``offset`` / ``delta`` / ``count``
    attributes, while the axis dataset holds the channel edges, half a
    step before the centres.
    Only the groups and datasets ``PeakH5Reader`` looks at are written,
    plus a few scalars that it should pass through untouched.
    """
    import h5py

    image = np.asarray(image, dtype=np.float32)

    def write_axis(group, key: str, centres, unit: str, label: str) -> None:
        centres = np.asarray(centres, dtype=np.float64)
        delta = float(centres[1] - centres[0])
        axis = group.create_dataset(key, data=centres - delta / 2)
        axis.attrs["units"] = np.bytes_(unit)
        axis.attrs["label"] = np.bytes_(label)
        if write_axis_scaling:
            axis.attrs["offset"] = float(centres[0])
            axis.attrs["delta"] = delta
            axis.attrs["count"] = int(centres.shape[0])

    with h5py.File(path, "w") as f:
        f.attrs["vendor"] = np.bytes_(vendor)
        f.attrs["type"] = np.bytes_(file_type)
        f.attrs["version"] = version
        spectrum = f.create_group("acquisition/spectrum")
        spectrum["name"] = np.bytes_(name)
        if loop_count is not None:
            spectrum["acquisition_loop_count"] = np.int32(loop_count)
        data = spectrum.create_group("data")
        data.attrs["NX_class"] = np.bytes_("NXdata")
        data.attrs["signal"] = np.bytes_("data")
        dset = data.create_dataset("data", data=image.T if image.ndim == 2 else image)
        if intensity_unit is not None:
            dset.attrs["units"] = np.bytes_(intensity_unit)
        write_axis(data, "x_axis", energy, "eV", f"{energy_mode} Energy")
        names = ["x_axis"]
        if image.ndim == 2:
            write_axis(data, "y_axis", detector, detector_unit, detector_label)
            names = ["y_axis", "x_axis"]
        if write_axes_attr:
            data.attrs["axes"] = names

        definition = f.create_group("acquisition/spectrum_definition")
        definition["energy_mode"] = np.bytes_(energy_mode)
        definition["lens_mode_name"] = np.bytes_(lens_mode)
        definition["acquisition_mode"] = np.bytes_("Image")
        if pass_energy is not None:
            definition["pass_energy"] = np.float64(pass_energy)
            definition["pass_energy"].attrs["units"] = np.bytes_("eV")
        log = f.create_group("acquisition/spectrum_log")
        if start_time is not None:
            log["start_time"] = np.bytes_(start_time)
        source = f.create_group("instrument/analyser/excitation_source")
        if excitation_energy is not None:
            source["energy"] = np.float64(excitation_energy)
            source["energy"].attrs["units"] = np.bytes_("eV")
        f["instrument/analyser/model"] = np.bytes_("SYNTH")
        f["sample/name"] = np.bytes_("synthetic sample")
        f["user/name"] = np.bytes_("synthetic user")
    return path
