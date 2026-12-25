"""
Import orchestrator: raw XPS data -> HDF5 -> compression in one pass.

Reads raw data files (.pxt, .ibw, .txt, .vms, .npl, and the .h5 files of
Scienta Omicron PEAK), converts to
the Toyomacro HDF5 schema, and optionally compresses with uint16+LZ4.

Usage:
    from toyomacro.io.importer import import_file, ImportConfig

    config = ImportConfig(element="Si2p")
    result = import_file("data.pxt", "outputs/", config)
    print(result.output_path, result.n_spectra)

    # Transparent import (auto-detect format, auto-detect element)
    from toyomacro.io.importer import ensure_h5
    h5_paths = ensure_h5("data.pxt")  # -> [Path("Si2p_240101.h5")]

CLI:
    toyomacro import data.pxt -e Si2p -o output/
"""

from __future__ import annotations

import dataclasses
import os
import re
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from toyomacro.io.provenance import StoredSeries
from toyomacro.io.readers.base_reader import (
    BaseReader,
    RawSpectrumData,
    ReaderWarning,
    create_reader,
    detect_format,
)
from toyomacro.io.readers.peak_h5_reader import HDF5_EXTENSIONS, is_peak_h5, probe_peak_h5
from toyomacro.io.writers.hdf5_writer import HDF5CreateOptions, HDF5Writer


class RegionImportWarning(UserWarning):
    """A region of a multi-region file was not imported.

    :func:`ensure_h5` imports the other regions and returns their paths;
    the warning names the region index, its name and the error, so a
    caller can tell an incomplete import from a complete one.
    """


@dataclass
class ImportConfig:
    """Configuration for data import."""

    element: str  # e.g. "Si2p" (used for output filename)
    format: str = "auto"  # auto|pxt|ses|vamas|npl|peak
    max_components: int = 6
    energy_scale: str = "auto"  # auto|BE|KE (override energy scale)
    excitation_energy: float | None = None  # override hv
    region_index: int = 0  # region index for multi-region files
    compress: bool = True  # apply uint16+LZ4 compression
    sweep_mode: str = "individual"  # individual|integrate
    region_name_override: str | None = None  # override region name for filename
    # /provenance opt-ins (provenance design note §3, §7 — see CONTRIBUTING).
    # The group itself is always written; these gate privacy-sensitive parts.
    persist_datetime: bool = False  # acquisition datetime is an indirect identifier
    persist_vendor_metadata: bool = False
    vendor_metadata_allowlist: tuple[str, ...] = ()  # empty = nothing persisted


@dataclass
class ImportResult:
    """Result of a file import."""

    output_path: Path
    n_spectra: int
    n_energy: int
    n_regions: int | None  # None when imported from data= without a reader
    energy_range: tuple[float, float]
    compressed: bool
    file_size_mb: float
    elapsed_seconds: float
    metadata: dict[str, Any]


_DEDUP_SUFFIX_RE = re.compile(r"^(.+?)(_\d+)$")
_PATH_SEPARATORS_RE = re.compile(r"[/\\\x00]+")


def _safe_name(name: str, *, spaces: bool = True) -> str:
    """A name from a file made safe to use as part of a file name.

    Region names come from the file (a VAMAS block identifier is free
    text). Path separators and NUL become ``_`` and leading dots are
    dropped, so a name can never leave the output directory; spaces
    become ``_`` as they always did for region names. Everything else is
    kept, so ordinary names map to the same files as before.
    """
    out = _PATH_SEPARATORS_RE.sub("_", name)
    if spaces:
        out = out.replace(" ", "_")
    return out.lstrip(".") or "region"


def _generate_output_filename(
    element: str, source_path: Path, region_name: str = ""
) -> str:
    """Generate output filename: {prefix}_{source_stem}.h5.

    The prefix is chosen as follows:
    - If region_name yields a recognised element (e.g. "Si2p"),
      the normalised element string is used.
    - Otherwise the raw region_name is used (e.g. "Overview").
    - If no region_name is given, *element* is used as the prefix.
    - De-duplication suffixes (_2, _3, ...) are preserved.
    - If the prefix would be redundant (already starts the stem),
      the stem alone is used to avoid names like "O1s_O1s.h5".

    Examples:
        Si2p_TantalumNanosheet1L.h5      (region "Si2p", stem differs)
        Overview_TantalumNanosheet1L.h5   (region "Overview")
        C1s_2_AlF3_ion_off.h5            (second "C1s" region)
        O1s.h5                           (single-region, stem="O1s")
        O1s_arpes.h5                     (stem already starts with element)
    """
    stem = source_path.stem

    if region_name:
        # Split off de-duplication suffix (_2, _3, ...) before normalising
        m = _DEDUP_SUFFIX_RE.match(region_name)
        if m:
            base_name, dedup = m.group(1), m.group(2)
        else:
            base_name, dedup = region_name, ""

        normalised = detect_element(base_name)
        prefix = (normalised if normalised else base_name) + dedup
    else:
        prefix = element

    # Avoid redundant prefix: "O1s_O1s.h5" → "O1s.h5",
    # "O1s_O1s_arpes.h5" → "O1s_arpes.h5"
    stem_lower = stem.lower()
    prefix_lower = prefix.lower()
    if stem_lower.startswith(prefix_lower):
        # stem already begins with prefix — use stem as-is
        return f"{stem}.h5"

    return f"{prefix}_{stem}.h5"


def _output_path(
    element: str, input_path: Path, output_dir: Path, region: str, peak: bool
) -> Path:
    """Path of the HDF5 file an import writes.

    The output of a PEAK ``.h5`` gets ``_peak`` after the stem: it would
    otherwise share its name with the input beside it ("Si2p_0001.h5"), or
    with the output of the ``.ibw`` and ``.vms`` exports of the same
    measurement.
    """
    named = input_path.with_name(f"{input_path.stem}_peak.h5") if peak else input_path
    filename = _generate_output_filename(
        _safe_name(element, spaces=False), named, _safe_name(region) if region else "")
    path = output_dir / filename
    if path.parent.resolve() != output_dir.resolve():
        raise ValueError(f"output name {filename!r} leaves the output directory")
    return path


def _compressed_path(output_path: Path) -> Path:
    """Path of the compressed copy written beside ``output_path``."""
    return output_path.with_name(output_path.stem + "_compressed" + output_path.suffix)


_FINGERPRINT = "source_fingerprint"
_PEAK_FORMAT = "scienta_peak_h5"


def _source_fingerprint(path: Path) -> str:
    """Identifier of a file's content: its size and SHA-256. Holds no path."""
    import hashlib

    with open(path, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return f"{path.stat().st_size}:{digest}"


def _record_fingerprint(path: Path, fingerprint: str) -> None:
    import h5py

    with h5py.File(path, "r+") as f:
        f[f"misc/{_FINGERPRINT}"] = fingerprint


def _recorded_fingerprint(path: Path) -> str | None:
    """The input identifier recorded in a converted PEAK file, else None."""
    import h5py

    try:
        with h5py.File(path, "r") as f:
            value = f[f"misc/{_FINGERPRINT}"][()]
    except (OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError):
        return None
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _is_peak_conversion(path: Path) -> bool:
    """Whether a file is a Toyomacro HDF5 file converted from a PEAK file."""
    import h5py

    try:
        with h5py.File(path, "r") as f:
            value = f["provenance"].attrs.get("source_format")
    except (OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError):
        return False
    return (value.decode("utf-8") if isinstance(value, bytes) else value) == _PEAK_FORMAT


def _not_replaceable(target: Path) -> str | None:
    """Why no format may write over the existing file ``target``; None if one may.

    An empty file holds nothing to lose: a compression that failed because
    another program had the earlier copy open leaves one behind. (A folder
    has the size 0 too on Windows, and is not a file to replace.)
    """
    if not target.exists() or (target.is_file() and target.stat().st_size == 0):
        return None
    state = probe_peak_h5(target)
    if state:
        return "is a Scienta Omicron PEAK measurement file"
    if state is None:
        return "cannot be opened as HDF5, so what it holds is not known"
    if _is_peak_conversion(target):
        return "was converted from a PEAK file and may hold fit results"
    return None


def _check_output_target(target: Path, input_path: Path, peak: bool) -> None:
    """Raise ValueError if writing ``target`` would destroy a protected file.

    Protected are the input itself, a PEAK measurement file, a file
    converted from one, and an HDF5 file that cannot be opened (it may be
    a measurement another program holds open), unless it is empty. Links
    are followed. The
    conversion of a PEAK file (``peak``) replaces nothing at all. Other
    formats replace an existing output, as they always did.
    """
    if not os.path.lexists(target):
        return
    if target.resolve() == input_path.resolve() or (
        target.exists() and input_path.exists() and target.samefile(input_path)
    ):
        raise ValueError(
            f"output {target.name!r} would overwrite the input file; "
            "choose another output directory"
        )
    what = _not_replaceable(target)
    if what is None and peak:
        what = "is not replaced by the conversion of a PEAK file"
    if what is None:
        return
    raise ValueError(
        f"output {target.name!r} already exists and {what}; "
        "move or remove it, or choose another output directory"
    )


def _validate_data(data: RawSpectrumData) -> None:
    """Validate spectrum data before writing."""
    if data.energy.size < 3:
        raise ValueError(f"Energy axis too short: {data.energy.size} points")

    if np.any(np.isnan(data.energy)):
        raise ValueError("Energy axis contains NaN values")

    if np.any(np.isnan(data.specdata)):
        raise ValueError("Spectrum data contains NaN values")

    # Check monotonicity (ascending or descending)
    diff = np.diff(data.energy)
    if not (np.all(diff > 0) or np.all(diff < 0)):
        raise ValueError("Energy axis is not monotonic")


def _apply_energy_conversion(
    data: RawSpectrumData, target_scale: str, excitation_energy: float | None
) -> RawSpectrumData:
    """Convert energy scale if needed.

    The conversion (E_out = hv - E_in) is recorded in ``data.transforms``
    together with hv, so the original axis stays reconstructible.

    Args:
        data: Input data
        target_scale: 'BE' or 'KE' or 'auto' (keep as-is)
        excitation_energy: Override photon energy (hv)
    """
    if target_scale == "auto":
        return data

    current_scale = data.metadata.energy_scale
    if not current_scale:
        current_scale = "Kinetic"

    if current_scale.startswith("K") and target_scale == "BE":
        new_scale = "Binding"
    elif current_scale.startswith("B") and target_scale == "KE":
        new_scale = "Kinetic"
    else:
        return data  # already on the requested scale

    # Determine hv (None = unknown; never assume 0)
    hv = (
        excitation_energy
        if excitation_energy is not None
        else data.metadata.excitation_energy
    )
    if hv is None or hv <= 0:
        raise ValueError(
            f"Cannot convert {current_scale} -> {target_scale}: "
            "excitation energy not available. Use --excitation-energy."
        )

    data.energy = hv - data.energy
    data.metadata.energy_scale = new_scale
    data.record_transform(
        "energy_scale_conversion",
        parameters={
            "from": current_scale,
            "to": new_scale,
            "excitation_energy_eV": float(hv),
            "formula": "E_out = hv - E_in",
        },
        source="importer",
        reason=f"requested energy_scale={target_scale}",
    )

    return data


def _apply_sweep_integration(data: RawSpectrumData, sweep_mode: str) -> RawSpectrumData:
    """Handle higher-dimensional data (3D/4D+).

    Input specdata can be:
      1D: (n_energy,) -> keep as-is (reshaped later)
      2D: (n_energy, n_angle) -> keep as-is
      3D: (n_energy, n_angle, n_pos) -> flatten to (n_energy, n_angle*n_pos)
      4D+: (n_energy, n_angle, d3, d4, ...) -> flatten all non-energy dims

    Modes:
      - **individual** (default): Flatten all non-energy dimensions into
        a single spectra axis.  Each slice is preserved as an individual
        spectrum.  Correct for spatial scans and multi-position data.
      - **integrate**: Sum across dimensions beyond the first two
        (energy, angle).  Use only when the extra dimensions are sweep
        repetitions that should be averaged for S/N improvement.

    Note: Scienta SES already integrates sweeps during acquisition, so
    the stored dimensions are typically spatial (position, time, etc.),
    not sweep repetitions.  ``individual`` is the safe default.
    """
    specdata = data.specdata

    if specdata.ndim <= 2:
        return data

    input_shape = tuple(int(s) for s in specdata.shape)

    if sweep_mode == "integrate":
        # Sum across all dimensions beyond the first two (energy, angle)
        summed_axes = list(range(2, specdata.ndim))
        while specdata.ndim > 2:
            specdata = np.sum(specdata, axis=-1)
        data.specdata = specdata
        data.record_transform(
            "sweep_integration",
            parameters={
                "input_shape": list(input_shape),
                "output_shape": [int(s) for s in specdata.shape],
                "summed_axes": summed_axes,
            },
            source="importer",
            reason="sweep_mode='integrate'",
        )
    elif sweep_mode == "individual":
        # Flatten all non-energy dimensions into a single spectra axis
        # Shape: (n_energy, n_angle, d3, d4, ...) -> (n_energy, n_angle*d3*d4*...)
        n_energy = specdata.shape[0]
        n_spectra = int(np.prod(specdata.shape[1:]))
        data.specdata = specdata.reshape(n_energy, n_spectra, order="F")
        data.record_transform(
            "dimension_flattening",
            parameters={
                "input_shape": list(input_shape),
                "output_shape": [n_energy, n_spectra],
                "order": "F",
            },
            source="importer",
            reason="sweep_mode='individual'",
        )

    return data


def import_file(
    input_path: str | Path,
    output_dir: str | Path,
    config: ImportConfig,
    *,
    reader: BaseReader | None = None,
    data: RawSpectrumData | None = None,
) -> ImportResult:
    """Import a single raw data file to HDF5.

    Pipeline: read -> validate -> convert energy -> sweep integration ->
              write HDF5 -> compress

    Args:
        input_path: Path to input file (.pxt, .ibw, .txt, .vms, .npl, or a
            Scienta Omicron PEAK .h5)
        output_dir: Output directory for HDF5 files
        config: Import configuration
        reader: An already-parsed reader for ``input_path``, so that a
            multi-region file is not parsed again for every region.
        data: The region to import, already read from ``input_path`` —
            for example after :meth:`RawSpectrumData.declare`. Takes the
            place of reading (``config.region_index`` is then unused, and
            without ``reader`` the file is not parsed again, so
            ``ImportResult.n_regions`` is None). It must have been read
            from ``input_path``; this is not checked. Pass the data rather
            than only the reader to keep a declaration: some readers
            return a new object on every read.

    Returns:
        ImportResult with output path and statistics

    Raises:
        ValueError: Before anything is written, if an output path (the
            HDF5 file, or its ``_compressed`` copy with
            ``config.compress``) is the input, a PEAK measurement file, a
            file converted from one, or an HDF5 file that is not empty
            and cannot be opened. The conversion of a PEAK file replaces no existing
            file at all; other formats replace an earlier output. Also
            if a PEAK input changed while it was converted, or if
            ``data`` was read from a PEAK file that is gone or cannot be
            opened now.
    """
    t0 = time.perf_counter()

    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    peak = is_peak_h5(input_path)
    fingerprint = _source_fingerprint(input_path) if peak else None

    # 1. Create reader and read data
    if reader is None and data is None:
        reader = create_reader(input_path, config.format)
    if reader is not None and reader.filepath.resolve() != input_path.resolve():
        raise ValueError(
            f"reader is for {reader.filepath.name}, not {input_path.name}; "
            "the output would be attributed to the wrong file"
        )
    # A shallow copy of the record and its metadata: the steps below rebind
    # arrays and change metadata, and a reader passed in by the caller
    # returns its cached object, which would otherwise carry the converted
    # axis into the next import as if it were the file's. The arrays are
    # rebound, never written into, so they are not copied.
    handed_in = data is not None
    raw = data if handed_in else reader.read(config.region_index)
    if raw.metadata.source_format == _PEAK_FORMAT and not peak:
        # Without the file, neither its name nor the rules for its output
        # would apply, and an output of another format could be replaced.
        raise ValueError(
            f"the data were read from a PEAK file, but {input_path.name} is "
            "gone or cannot be opened as one now; close it elsewhere and try again"
        )
    data = dataclasses.replace(raw, metadata=dataclasses.replace(raw.metadata))
    # The file's own axis, before any conversion: stored series align with it.
    file_energy = np.array(data.energy, dtype=np.float64, copy=True)

    # 2. Validate
    _validate_data(data)

    # 3. Energy scale conversion
    data = _apply_energy_conversion(data, config.energy_scale, config.excitation_energy)

    # 4. Flatten higher dims to 2D
    # Capture original shape before flattening for xytdata construction
    raw_shape = data.specdata.shape  # e.g. (n_energy, n_angle, n_pos, ...)
    data = _apply_sweep_integration(data, config.sweep_mode)

    # 5. Prepare for HDF5
    specdata = data.specdata
    if specdata.ndim == 1:
        specdata = specdata.reshape(-1, 1)

    # Ensure 2D: (n_energy, n_spectra) — safety net
    if specdata.ndim > 2:
        in_shape = [int(s) for s in specdata.shape]
        n_energy = specdata.shape[0]
        n_flat = int(np.prod(specdata.shape[1:]))
        specdata = specdata.reshape(n_energy, n_flat, order="F")
        data.record_transform(
            "dimension_flattening",
            parameters={
                "input_shape": in_shape,
                "output_shape": [int(n_energy), n_flat],
                "order": "F",
            },
            source="importer",
            reason="HDF5 schema requires 2D (n_energy, n_spectra)",
        )

    n_energy = specdata.shape[0]
    n_spectra = specdata.shape[1]

    energy = data.energy
    angle = data.angle

    # Energy sign for misc
    be_sign = 1 if data.metadata.energy_scale.startswith("B") else 0

    # 6. Generate output filename
    raw_region = (config.region_name_override if config.region_name_override is not None
                  else data.metadata.region)
    output_path = _output_path(config.element, input_path, output_dir, raw_region, peak)
    compressed_path = _compressed_path(output_path)
    # Both names are checked before anything is written.
    targets = [output_path, compressed_path] if config.compress else [output_path]
    for target in targets:
        _check_output_target(target, input_path, peak)

    # 7. Write HDF5
    # dim_shape: non-energy dimensions of the original data before flattening
    # e.g. 4D (1024,12,25,20) -> dim_shape = [12,25,20]
    #      3D (201,192,401)    -> dim_shape = [192,401]
    #      2D (401,400)        -> dim_shape = [400]
    dim_shape = list(raw_shape[1:]) if len(raw_shape) > 1 else []

    # The HDF5 schema (unchanged) stores fermienergy as a plain float;
    # 0.0 remains the legacy sentinel for "unknown". The honest value
    # (None = unknown) stays available on data.metadata / ImportResult.
    hv = data.metadata.excitation_energy
    misc = {
        "fermienergy": float(hv) if hv is not None else 0.0,
        "bindingenergysign": be_sign,
        "maxcomp": config.max_components,
        "numberofslice": data.metadata.n_slices,
        "source_file": input_path.name,
    }

    # A PEAK conversion takes its names now, so a file that appeared since
    # the check is not replaced either, and gives them back if it fails.
    taken: list[Path] = []
    try:
        if peak:
            for target in targets:
                try:
                    with open(target, "xb") as f:
                        taken.append(target)
                        # Not left empty: an import of another format may
                        # write over an empty file.
                        f.write(b"being converted from a PEAK file")
                except FileExistsError:
                    _check_output_target(target, input_path, peak)
                    raise

        # Use chunked HDF5 for fast creation (no pre-allocation of zeros)
        opts = HDF5CreateOptions(contiguous=False)
        with HDF5Writer(output_path, options=opts) as writer:
            writer.create(
                n_spectra=n_spectra,
                n_energy=n_energy,
                max_components=config.max_components,
                energy=energy,
                misc=misc,
            )

            # Save dim_shape for 4D navigation
            if dim_shape:
                writer.write_dim_shape(dim_shape)

            # Save dim0_is_angle without re-inferring an unknown detector axis.
            # The reader owns this format-specific classification; extension,
            # channel count, or instrument name alone are not evidence of angle.
            # dimension_roles follows the file's own dimension order, in which
            # energy need not come first: the detector axis is the one beside it.
            detector_role = next(
                (r for r in data.metadata.dimension_roles if r != "energy"), "unknown"
            )
            dim0_is_angle = len(angle) > 1 and detector_role == "emission_angle"
            writer.write_dim0_is_angle(dim0_is_angle)

            # Provenance: facts read from the upstream input file plus the
            # reader/importer transform history (Toyomacro-local schema).
            writer.write_provenance(
                data.metadata,
                data.transforms,
                persist_datetime=config.persist_datetime,
                persist_vendor_metadata=config.persist_vendor_metadata,
                vendor_metadata_allowlist=config.vendor_metadata_allowlist,
                series=(StoredSeries(energy=file_energy, variables=data.corresponding_variables)
                        if data.corresponding_variables else None),
            )

            # Write spectra
            # specdata is [n_energy, n_spectra], HDF5 wants [n_spectra, n_energy]
            writer.write_spectra_batch(0, specdata.T)

            # Write xytdata in one batch: shape (3, n_spectra)
            # Row 0 = θ (angle), Row 1 = y, Row 2 = t
            # Fortran-order flatten: angle varies fastest, then y, then t
            xyt = np.zeros((3, n_spectra), dtype=np.float32)
            n_angle = len(angle) if len(angle) > 0 else 1

            if n_angle > 0:
                # Row 0: tile angle values (θ cycles every n_angle spectra)
                xyt[0, :] = np.tile(angle, (n_spectra // n_angle) + 1)[:n_spectra]

            if len(dim_shape) >= 3:
                # 4D+: (n_angle, n_y, n_t, ...) — decompose flat index
                n_y = dim_shape[1]
                flat_idx = np.arange(n_spectra, dtype=np.int32)
                remainder = flat_idx // n_angle
                xyt[1, :] = (remainder % n_y).astype(np.float32)   # y
                xyt[2, :] = (remainder // n_y).astype(np.float32)  # t
            elif len(dim_shape) >= 2:
                # 3D: (n_angle, n_pos) — y = position, t = 0
                flat_idx = np.arange(n_spectra, dtype=np.int32)
                xyt[1, :] = (flat_idx // n_angle).astype(np.float32)
                # xyt[2] stays 0
            # else: 2D or less — both y and t stay 0

            writer.write_xytdata_batch(xyt)

        # 8. Compress (optional)
        compressed = False
        final_path = output_path
        if config.compress:
            try:
                from toyomacro.io.compression import compress_h5_file_streaming

                compress_h5_file_streaming(
                    input_path=str(output_path),
                    output_path=str(compressed_path),
                    compression="full",
                )
                compressed = True
                final_path = compressed_path
            except Exception as e:
                # Compression is optional; fall back to uncompressed
                print(f"Warning: compression failed ({e}), keeping uncompressed file")

        if peak:
            if compressed_path in taken and not compressed:
                compressed_path.unlink()
                taken.remove(compressed_path)
            if _source_fingerprint(input_path) != fingerprint:
                raise ValueError(f"{input_path.name} changed while it was converted")
            # Recorded last, so an unfinished file is never reused, and only
            # for what ensure_h5 would make: not for data handed in, nor for
            # an axis converted on request.
            converted = any(t.name == "energy_scale_conversion" for t in data.transforms)
            if not handed_in and not converted:
                for target in taken:
                    _record_fingerprint(target, fingerprint)
    except BaseException:
        for target in taken:
            target.unlink(missing_ok=True)
        raise

    elapsed = time.perf_counter() - t0
    file_size_mb = final_path.stat().st_size / (1024 * 1024)

    return ImportResult(
        output_path=final_path,
        n_spectra=n_spectra,
        n_energy=n_energy,
        n_regions=reader.n_regions if reader is not None else None,
        energy_range=(float(energy.min()), float(energy.max())),
        compressed=compressed,
        file_size_mb=file_size_mb,
        elapsed_seconds=elapsed,
        metadata={
            "element": config.element,
            "region": data.metadata.region,
            "energy_scale": data.metadata.energy_scale,
            "excitation_energy": data.metadata.excitation_energy,  # None = unknown
            "pass_energy": data.metadata.pass_energy,  # None = unknown
            "source_file": str(input_path),
            "source_format": data.metadata.source_format,
            "source_format_version": data.metadata.source_format_version,
            "source_region_index": data.metadata.source_region_index,
            "intensity_semantics": data.metadata.intensity_semantics,
            "intensity_unit": data.metadata.intensity_unit,
            "original_shape": list(data.metadata.original_shape),
            "dimension_roles": list(data.metadata.dimension_roles),
            # Full transform history (reader conventions + importer steps)
            "transforms": [t.to_dict() for t in data.transforms],
        },
    )


def _is_peak_input(path: Path) -> bool:
    """Whether a file in a folder to import is a PEAK file; says if it cannot tell."""
    if path.suffix.lower() not in HDF5_EXTENSIONS or not path.is_file():
        return False
    state = probe_peak_h5(path)
    if state is None:
        print(f"  {path.name} SKIPPED: cannot be opened as HDF5")
    return bool(state)


def import_folder(
    input_dir: str | Path,
    output_dir: str | Path,
    config: ImportConfig,
    dry_run: bool = False,
) -> list[ImportResult]:
    """Import all compatible files in a folder.

    Args:
        input_dir: Input directory
        output_dir: Output directory
        config: Import configuration
        dry_run: If True, print plan without writing

    Returns:
        List of ImportResult for each file
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    # Find all supported files. An .h5 is one only if it is a PEAK spectrum
    # file: Toyomacro's own HDF5 files in the folder are not inputs.
    supported_exts = {".pxt", ".ibw", ".txt", ".vms", ".npl"}
    files = sorted(
        f for f in input_dir.iterdir()
        if f.suffix.lower() in supported_exts or _is_peak_input(f)
    )

    if not files:
        print(f"No supported files found in {input_dir}")
        return []

    if dry_run:
        print(f"Found {len(files)} files to import:")
        for f in files:
            fmt = detect_format(f)
            print(f"  {f.name} ({fmt})")
        print(f"\nOutput directory: {output_dir}")
        print(f"Element: {config.element}")
        print(f"Compress: {config.compress}")
        return []

    results: list[ImportResult] = []
    for f in files:
        try:
            result = import_file(f, output_dir, config)
            print(
                f"  {f.name} -> {result.output_path.name} "
                f"({result.n_spectra} spectra, {result.n_energy} pts, "
                f"{result.file_size_mb:.1f} MB, {result.elapsed_seconds:.2f}s)"
            )
            results.append(result)
        except Exception as e:
            print(f"  {f.name} FAILED: {e}")

    return results


# ============================================================
# Transparent import: ensure_h5() gateway
# ============================================================

# Raw formats that can be auto-converted to HDF5, as far as the extension
# identifies one. A Scienta Omicron PEAK ``.h5`` is also a raw format, but
# shares its extension with the output and is recognised by content.
RAW_EXTENSIONS: set[str] = {".pxt", ".ibw", ".txt", ".vms", ".npl"}

# XPS element pattern: matches Si2p, O1s, Au4f, Ta4f, C1s, etc.
_ELEMENT_RE = re.compile(r"([A-Z][a-z]?[\s_]*\d[spdf])", re.IGNORECASE)


def detect_element(filepath: str | Path) -> str | None:
    """Auto-detect XPS element name from a file path or region name.

    Searches for standard XPS orbital patterns (Si2p, O1s, Au4f, etc.)
    in the filename.

    Args:
        filepath: File path or region name string to search

    Returns:
        Normalized element name (e.g. "Si2p") or None if not found
    """
    name = Path(filepath).stem if isinstance(filepath, Path) else str(filepath)
    match = _ELEMENT_RE.search(name)
    if match:
        # Normalize: remove spaces/underscores, capitalize element, lowercase orbital
        raw = match.group(1).replace(" ", "").replace("_", "")
        # Capitalize: first letter upper, rest of element lower, digit+orbital lower
        if len(raw) >= 3 and raw[1].isalpha():
            # Two-letter element: Au4f, Si2p, Ta4f
            return raw[0].upper() + raw[1].lower() + raw[2:]
        else:
            # Single-letter element: O1s, C1s, N1s
            return raw[0].upper() + raw[1:]
    return None


def _find_existing_h5(source_path: Path, output_dir: Path) -> list[Path] | None:
    """Check if converted HDF5 files already exist for a source file.

    Output filenames follow the pattern ``{prefix}_{source_stem}.h5``
    or just ``{source_stem}.h5`` (when prefix is redundant).  We match
    h5 filenames that *end* with the source stem (possibly preceded by
    ``_``) so that "O1s.txt" does not falsely match "O1s_arpes.h5".
    A PEAK measurement file, or the conversion of one, is never the
    output of another format, whatever its name.

    Returns:
        List of existing .h5 paths if found and newer, else None
    """
    source_mtime = source_path.stat().st_mtime
    source_stem = source_path.stem

    candidates = []
    for h5_file in output_dir.glob("*.h5"):
        h5_stem = h5_file.stem
        # Match: h5 stem == source_stem  (e.g. "O1s" == "O1s")
        # or:    h5 stem ends with "_{source_stem}" (e.g. "Si2p_O1s_arpes" ends with "_O1s_arpes")
        if (
            h5_stem == source_stem
            or h5_stem.endswith(f"_{source_stem}")
        ) and h5_file.stat().st_mtime >= source_mtime:
            if is_peak_h5(h5_file) or _is_peak_conversion(h5_file):
                continue
            candidates.append(h5_file)

    return sorted(candidates) if candidates else None


def _holds_fit(path: Path) -> bool:
    """Whether a converted file holds fit results: a value that is not 0 or NaN."""
    import h5py

    from toyomacro.io.compression import decode_fitpara_from_h5

    def any_value(values: np.ndarray) -> bool:
        return bool(np.any(np.nan_to_num(values) != 0))

    try:
        with h5py.File(path, "r") as f:
            if "fitpara" in f:
                ds, step = f["fitpara"], 100_000
                if any(any_value(ds[i:i + step]) for i in range(0, ds.shape[0], step)):
                    return True
            return "fitpara_compressed" in f and any_value(decode_fitpara_from_h5(f))
    except (OSError, KeyError, ValueError, TypeError, RuntimeError, ImportError):
        return False


def _ensure_peak_h5(
    filepath: Path, element: str, compress: bool, out_dir: Path
) -> list[Path]:
    """:func:`ensure_h5` for a PEAK file: one region, reused by content.

    An existing file is returned only if it has the name this conversion
    would get and records the content of this very input. Anything else at
    that name makes :func:`import_file` raise. With ``compress`` and both
    the plain file and its compressed copy there, the one that holds fit
    results is returned; if both do, the one with the later modification
    time, which opening a file for writing can change too. A fit that was
    interrupted counts as one.
    """
    reader = create_reader(filepath, "peak")
    plain = _output_path(element, filepath, out_dir, reader.read().metadata.region, True)
    packed = _compressed_path(plain)
    candidates = [p for p in ([packed, plain] if compress else [plain]) if p.is_file()]
    if candidates:
        fingerprint = _source_fingerprint(filepath)
        candidates = [p for p in candidates if _recorded_fingerprint(p) == fingerprint]
        if len(candidates) == 2:
            candidates = [p for p in candidates if _holds_fit(p)] or candidates[:1]
        if candidates:  # max() keeps the first, the compressed copy, on a tie
            return [max(candidates, key=lambda p: p.stat().st_mtime_ns)]
    config = ImportConfig(element=element, compress=compress)
    return [import_file(filepath, out_dir, config, reader=reader).output_path]


def _region_configs(
    reader: BaseReader, filepath: Path, compress: bool
) -> list[ImportConfig]:
    """How :func:`ensure_h5` imports each region of a multi-region file.

    Each region is a separate .h5 and gets its own element detection — no
    fallback to a file-level element (which can be wrong for
    Survey/Overview). Names are made unique by the *output file* they
    produce, not by the region name: distinct names can normalise to the
    same file ("C 1s/3" and "C 1s/6" both give C1s_...), and one would
    silently overwrite the other.
    """
    configs: list[ImportConfig] = []
    used: set[str] = set()
    for i in range(reader.n_regions):
        rname = reader.region_names[i]
        base = _safe_name(rname)

        # Per-region element: detect from region name
        region_element = detect_element(rname)
        if region_element is None:
            # Survey / Overview / Wide / unknown → keep region name
            region_element = base

        region_suffix, k = base, 1
        while _generate_output_filename(region_element, filepath, region_suffix) in used:
            k += 1
            region_suffix = f"{base}_{k}"
        used.add(_generate_output_filename(region_element, filepath, region_suffix))

        configs.append(ImportConfig(
            element=region_element,
            compress=compress,
            region_index=i,
            region_name_override=region_suffix,
        ))
    return configs


def _region_targets(filepath: Path, out_dir: Path, config: ImportConfig) -> list[Path]:
    """The files the import of one region writes; none if its name makes no file name."""
    try:
        plain = _output_path(config.element, filepath, out_dir, config.region_name_override, False)
    except ValueError:
        return []
    return [plain, _compressed_path(plain)] if config.compress else [plain]


def _how_to_import(config: ImportConfig) -> str:
    """The end of a warning about a region whose output name is taken."""
    return (
        ". Move that file away, then import this region alone, since the others are "
        "reused as they are: import_file(path, output_dir, ImportConfig("
        f"element={config.element!r}, region_index={config.region_index}, "
        f"region_name_override={config.region_name_override!r}, "
        f"compress={config.compress}))"
    )


def _regions_still_missing(
    filepath: Path, out_dir: Path, existing: list[Path], compress: bool
) -> list[str]:
    """Warnings for regions whose output name a file holds that is not replaced.

    The converted files are reused as a whole, so such a region would be
    missing without a word from the second call on. The input is read only
    if a file that may not be replaced has a name ending like an output of
    it; an input that cannot be read then gives no warnings.
    """
    stem = filepath.stem
    ends = (stem, f"{stem}_compressed") if compress else (stem,)
    if not any(
        path not in existing
        and any(path.stem == end or path.stem.endswith(f"_{end}") for end in ends)
        and _not_replaceable(path)
        for path in out_dir.glob("*.h5")
    ):
        return []
    messages: list[str] = []
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ReaderWarning)
            reader = create_reader(filepath)
            configs = _region_configs(reader, filepath, compress) if reader.n_regions > 1 else []
        for config in configs:
            targets = _region_targets(filepath, out_dir, config)
            if targets and targets[0] in existing:
                continue
            for target in targets:
                if why := _not_replaceable(target):
                    name = _safe_name(reader.region_names[config.region_index])
                    messages.append(
                        f"{filepath.name}: region {config.region_index} ({name!r}) is missing: "
                        f"{target.name!r} {why}{_how_to_import(config)}"
                    )
                    break
    except Exception:
        return []  # the converted files are still good without the input
    return messages


def ensure_h5(
    filepath: str | Path,
    element: str | None = None,
    compress: bool = False,
    output_dir: Path | None = None,
) -> list[Path]:
    """Ensure a file is available as HDF5. Convert from raw format if needed.

    This is the gateway function for transparent file import. All GUI and
    Web API code paths should use this to open files.

    - .h5/.hdf5 files are returned as-is, except a Scienta Omicron PEAK
      spectrum file, which is an instrument file and is converted
    - Raw formats (.pxt, .ibw, .txt, .vms, .npl) are auto-converted
    - Previously converted files are reused (mtime-based check).
      The conversion of a PEAK file is reused by content instead: if it
      records the size and SHA-256 of this input. With ``compress``, one
      that was made without compression is returned as it is, and where
      both forms exist the one that holds fit results is
    - Multi-region files produce one .h5 per region; a region that fails
      to import is left out with a :class:`RegionImportWarning`. If its
      output name is held by a file that may not be replaced, the warning
      says how to import that region alone and comes with every call that
      would write to that name, unless the file cannot be opened and is
      newer than the input: it is then taken for the converted region

    Args:
        filepath: Path to any supported XPS data file
        element: Element name override (auto-detected from filename if None)
        compress: Whether to apply uint16+LZ4 compression (default: False)
        output_dir: Output directory for .h5 files (default: same as source)

    Returns:
        List of Path objects to HDF5 files (one per region)

    Raises:
        ValueError: If file format is unsupported, or the output name is
            held by a file that is not to be replaced (see
            :func:`import_file`)
        FileNotFoundError: If file does not exist
    """
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    # Already HDF5 -> return as-is, unless it is an instrument's HDF5
    if filepath.suffix.lower() in HDF5_EXTENSIONS:
        if not is_peak_h5(filepath):
            return [filepath]
        return _ensure_peak_h5(
            filepath, element or detect_element(filepath) or filepath.stem,
            compress, Path(output_dir or filepath.parent))

    # Check extension is supported
    if filepath.suffix.lower() not in RAW_EXTENSIONS:
        raise ValueError(f"Unsupported file format: {filepath.suffix}")

    out_dir = output_dir or filepath.parent

    # Auto-detect element from filename (fallback for single-region files)
    file_element = element or detect_element(filepath) or filepath.stem

    # Check for existing converted .h5 files
    existing = _find_existing_h5(filepath, out_dir)
    if existing is not None:
        for message in _regions_still_missing(filepath, out_dir, existing, compress):
            warnings.warn(message, RegionImportWarning, stacklevel=2)
        return existing

    # Import: check number of regions
    reader = create_reader(filepath)
    n_regions = reader.n_regions

    results: list[Path] = []

    if n_regions <= 1:
        config = ImportConfig(
            element=file_element,
            compress=compress,
            region_index=0,
        )
        result = import_file(filepath, out_dir, config, reader=reader)
        results.append(result.output_path)
    else:
        for config in _region_configs(reader, filepath, compress):
            i = config.region_index
            try:
                result = import_file(filepath, out_dir, config, reader=reader)
                results.append(result.output_path)
            except Exception as e:
                message = (f"{filepath.name}: region {i} ({_safe_name(reader.region_names[i])!r}) "
                           f"was not imported: {e}")
                if any(_not_replaceable(t) for t in _region_targets(filepath, out_dir, config)):
                    message += _how_to_import(config)
                warnings.warn(message, RegionImportWarning, stacklevel=2)

    return results
