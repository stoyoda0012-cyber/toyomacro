"""
Import orchestrator: raw XPS data -> HDF5 -> compression in one pass.

Reads raw data files (.pxt, .ibw, .txt, .vms, .npl), converts to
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
import shutil
import time
import uuid
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from toyomacro.io.provenance import StoredSeries
from toyomacro.io.readers.base_reader import (
    BaseReader,
    RawSpectrumData,
    create_reader,
    detect_format,
)
from toyomacro.io.readers.peak_h5_reader import HDF5_EXTENSIONS, is_peak_h5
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
_PROVENANCE_GROUP = "provenance"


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


@dataclass(frozen=True)
class _RecordedSource:
    """What a Toyomacro HDF5 file says about the input it was made from."""

    name: str  # bare input file name
    region: int  # region index in the input file's own numbering
    compressed: bool  # written as the compressed copy rather than the plain file
    conversion: str  # one identifier per import; the compressed copy shares it
    fingerprint: str | None  # see _source_fingerprint; None if not recorded
    n_regions: int | None  # regions the reader found; 0 = imported from data
    # handed in, so not known; None if not recorded
    reader_region: int | None  # index the reader gave the region (0..n-1);
    # None if it was imported from data handed in
    reading_rules: int  # BaseReader.reading_rules of the reader that read the
    # input; 1 if not recorded, or imported from data handed in


_FORM_ATTR = "output_form"
_FORMS = {"plain": False, "compressed": True}
_CONVERSION_ATTR = "conversion_id"
_READER_REGION_ATTR = "reader_region_index"
_READING_RULES_ATTR = "reading_rules"


def _source_fingerprint(path: Path) -> str:
    """Identifier of an input file's content: its size and SHA-256.

    The same name in two directories can hold different measurements, so
    a name and a region index do not say which input a converted file
    came from. The whole file is hashed: two measurements saved with the
    same settings have the same size and the same header and trailer, and
    differ only in the counts in between. It holds no path.
    """
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return f"{path.stat().st_size}:{digest.hexdigest()}"


def _record_conversion(path: Path, reader_region: int | None, reading_rules: int) -> None:
    """Record in the plain file ``path`` what tells one conversion from another.

    The form (the datasets do not tell: spectra that do not fit 16 bits
    stay in ``specdata`` in the compressed copy as well), an identifier of
    this import, which the compressed copy made from the file inherits,
    the index the reader gave the region, which need not be the
    file's own (a VAMAS file numbers the blocks it skips), and the rules
    by which the reader read the input: the content of an input does not
    say how its axes were interpreted.
    """
    import h5py

    with h5py.File(path, "a") as f:
        attrs = f.require_group(_PROVENANCE_GROUP).attrs
        attrs[_FORM_ATTR] = "plain"
        attrs[_CONVERSION_ATTR] = uuid.uuid4().hex
        attrs[_READING_RULES_ATTR] = np.int64(reading_rules)
        if reader_region is not None:
            attrs[_READER_REGION_ATTR] = np.int64(reader_region)


def _recorded_source(path: Path) -> _RecordedSource | None:
    """The input a Toyomacro HDF5 file was converted from, as the file records it.

    None for anything else: a file that is not HDF5, an HDF5 file without
    spectra and ``misc/source_file`` (an instrument's own file, say), one
    whose ``/provenance`` lacks an explicit integer ``source_region_index``,
    the form of the file (plain or compressed) or the identifier of its
    conversion, one without ``misc/source_n_regions``, or one that cannot
    be opened. A missing or malformed region index is not taken as region 0:
    that would let any such file pass for the first region of its input.
    The name is the bare file name the importer records, not a path.
    """
    import h5py

    def text(value: Any) -> str:
        return value.decode("utf-8") if isinstance(value, bytes) else str(value)

    def integer(value: Any) -> int | None:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            return None
        return int(value) if value >= 0 else None

    try:
        with h5py.File(path, "r") as f:
            if not ("specdata" in f or "specdata_uint16" in f) or "misc" not in f:
                return None
            misc = f["misc"]
            prov = f.get(_PROVENANCE_GROUP)
            if "source_file" not in misc or prov is None:
                return None
            index = integer(prov.attrs.get("source_region_index"))
            form = prov.attrs.get(_FORM_ATTR)
            form = text(form) if form is not None else None
            conversion = prov.attrs.get(_CONVERSION_ATTR)
            if index is None or form not in _FORMS or conversion is None:
                return None
            fingerprint = text(misc["source_fingerprint"][()]) if "source_fingerprint" in misc else None
            if "source_n_regions" not in misc:
                return None
            values = np.ravel(misc["source_n_regions"][()])
            n_regions = integer(values[0]) if values.size == 1 else None
            if n_regions is None:
                return None
            reader_region = None
            if _READER_REGION_ATTR in prov.attrs:
                reader_region = integer(prov.attrs[_READER_REGION_ATTR])
                if reader_region is None or reader_region >= n_regions:
                    return None  # an index its own region count contradicts
            reading_rules = 1
            if _READING_RULES_ATTR in prov.attrs:
                reading_rules = integer(prov.attrs[_READING_RULES_ATTR])
                if reading_rules is None:
                    return None
            return _RecordedSource(
                name=text(misc["source_file"][()]), region=index, compressed=_FORMS[form],
                conversion=text(conversion), fingerprint=fingerprint,
                n_regions=n_regions, reader_region=reader_region,
                reading_rules=reading_rules,
            )
    except (OSError, KeyError, ValueError, TypeError, AttributeError, IndexError):
        return None


def _same_existing_file(a: Path, b: Path) -> bool:
    """Whether two paths name one existing file (also when only case differs)."""
    try:
        return a.samefile(b)
    except OSError:
        return False


def _check_output_target(
    target: Path,
    input_path: Path,
    region_index: int,
    fingerprint: str,
    n_regions: int,
    compressed: bool,
    reserved: set[Path] | None,
    reader_region: int | None,
    reading_rules: int,
) -> None:
    """Raise ValueError unless ``target`` may be written for this input.

    An existing file is replaced only when it records the same input file
    name, region index, content identifier, region count, index the
    reader gave the region (``reader_region``) and rules the reader read
    by, and is of
    the same form (the plain file, or the compressed copy). ``n_regions``
    is 0 for an import from data handed in (with or without a reader),
    which so replaces only the output of another such import: a count
    that is merely missing is not taken for one. Anything else at that path
    is someone else's data: the input itself, an instrument's file, the
    output of another input (also one of the same name in another
    directory), an output whose source cannot be told, or a link to a file
    elsewhere.
    """
    hint = "choose another output directory"
    if target.resolve() == input_path.resolve() or _same_existing_file(target, input_path):
        # Only an HDF5 input can share its name with the output.
        raise ValueError(f"output {target.name!r} would overwrite the input file; {hint}")
    if reserved is not None and (
        target.resolve() in reserved or any(_same_existing_file(target, p) for p in reserved)
    ):
        raise ValueError(
            f"output {target.name!r} was already written by another "
            "input in this batch; give the inputs distinct names"
        )
    if target.is_symlink():
        raise ValueError(f"output {target.name!r} is a link to another file; {hint}")
    if not target.exists():
        return
    if is_peak_h5(target):
        # Another measurement's original file, not an earlier output.
        raise ValueError(
            f"output {target.name!r} would overwrite a Scienta Omicron "
            f"PEAK measurement file; {hint}"
        )
    if target.stat().st_nlink > 1:
        raise ValueError(f"output {target.name!r} is a link to another file; {hint}")
    recorded = _recorded_source(target)
    if recorded is None:
        origin = ("is not a file converted by Toyomacro, or does not record "
                  "which input and region it came from")
    elif recorded.fingerprint is None:
        origin = ("does not record the content of its input (it was converted "
                  "by an older version), so it cannot be told from another "
                  f"input named {input_path.name!r}")
    elif (recorded.name, recorded.region) != (input_path.name, region_index):
        origin = f"was converted from {recorded.name!r} (region {recorded.region})"
    elif recorded.fingerprint != fingerprint:
        origin = (f"was converted from a different file named {recorded.name!r} "
                  "(another directory, or the file has changed)")
    elif recorded.n_regions != n_regions:
        said = lambda n: f"{n} region(s)" if n else "no region count (data handed in)"  # noqa: E731
        origin = (f"records {said(recorded.n_regions)} for its input where "
                  f"this import has {said(n_regions)}")
    elif recorded.reader_region != reader_region:
        # A count without an index: written when a reader was passed along
        # with data, which does not say which region the data is.
        origin = ("does not record which region of the reader it holds"
                  if recorded.reader_region is None else
                  f"holds region {recorded.reader_region} of the reader, not "
                  + ("data handed in" if reader_region is None else f"region {reader_region}"))
    elif recorded.reading_rules != reading_rules:
        origin = ("was converted by earlier rules for reading this format, so "
                  "its axes may differ from what the input is read as now")
    elif recorded.compressed != compressed:
        origin = ("is the compressed copy" if recorded.compressed else "is the plain file"
                  ) + " of that input, not the file this name is for"
    else:
        return
    raise ValueError(
        f"output {target.name!r} already exists and {origin}; it is replaced "
        f"only by a new import of the same input. Remove it or {hint}"
    )


def _temp_name(path: Path) -> Path:
    """A hidden name beside ``path`` for a file written before it is renamed.

    It does not end in ``.h5``, so a scan of the directory never takes it
    for an output.
    """
    return path.with_name(f".{path.name}.{os.getpid()}-{uuid.uuid4().hex[:8]}.tmp")


def _publish(files: list[tuple[Path, Path]], temps: list[Path]) -> None:
    """Rename each finished temporary file to its final name, all or none.

    A copy of every file about to be replaced is kept until the last
    rename has succeeded. If one fails, the names already taken are given
    back to the files that held them (or freed), so the call leaves
    either all of its outputs or the earlier ones, never a new plain file
    beside an old compressed copy. The copies are added to ``temps`` for
    the caller to remove; one that could not be put back is taken out of
    ``temps`` again, so that it stays, and the error names it.
    """
    kept: dict[Path, Path] = {}
    for _, final in files:
        if final.exists():
            copy = _temp_name(final)
            temps.append(copy)
            try:
                os.link(final, copy)  # no data copied
            except OSError:
                shutil.copy2(final, copy)  # file system without hard links
            kept[final] = copy
    done: list[Path] = []
    try:
        for tmp, final in files:
            os.replace(tmp, final)
            done.append(final)
    except BaseException as error:
        stranded: list[str] = []
        for final in done:
            try:
                if final in kept:
                    os.replace(kept[final], final)
                else:
                    final.unlink(missing_ok=True)
            except OSError:
                if final in kept:
                    temps.remove(kept[final])
                    stranded.append(f"{final.name!r} (kept as {kept[final].name!r})")
                else:
                    stranded.append(f"{final.name!r} (new, could not be removed)")
        if stranded:
            raise OSError(
                f"{error}; the earlier output could not be put back for "
                + ", ".join(stranded) + f" in {files[0][1].parent}"
            ) from error
        raise


def _compress_existing(
    plain: Path, input_path: Path, taken: set[str] | None = None
) -> Path:
    """Write the compressed copy of the converted file ``plain`` beside it.

    ``plain`` is only read: fit results saved in it since the import are
    kept, and go into the copy. A name held by anything but an earlier
    compressed copy of the same conversion is refused (``ValueError``).
    ``taken`` holds the case-folded names of the other regions' files;
    the copy is numbered past them ("x_2_compressed.h5"), as a region's
    name is at import, and its name is added.
    If the compression itself fails, ``plain`` is returned, as
    :func:`import_file` returns the plain file then.
    """
    from toyomacro.io.compression import compress_h5_file_streaming

    rec = _recorded_source(plain)
    target, k = _compressed_name(plain), 1
    while taken is not None and target.name.casefold() in taken:
        k += 1
        target = _compressed_name(plain.with_name(f"{plain.stem}_{k}{plain.suffix}"))
    _check_output_target(
        target, input_path, rec.region, rec.fingerprint, rec.n_regions, True, None,
        rec.reader_region, rec.reading_rules)
    held = _recorded_source(target) if target.exists() else None
    if held is not None and held.conversion != rec.conversion:
        raise ValueError(
            f"output {target.name!r} already exists and is the compressed copy of "
            f"an earlier conversion than {plain.name!r}; remove it or choose "
            "another output directory"
        )
    if held is not None:
        # The copy of this conversion: it is not made again.
        if taken is not None:
            taken.add(target.name.casefold())
        return target
    if taken is not None:
        taken.add(target.name.casefold())
    tmp = _temp_name(target)
    temps = [tmp]
    try:
        try:
            compress_h5_file_streaming(
                input_path=str(plain), output_path=str(tmp), compression="full")
        except Exception as e:
            print(f"Warning: compression failed ({e}), keeping uncompressed file")
            return plain
        _publish([(tmp, target)], temps)
        return target
    finally:
        for t in temps:
            t.unlink(missing_ok=True)


def _compressed_name(output_path: Path) -> Path:
    """Path of the compressed copy written beside ``output_path``."""
    return output_path.with_name(output_path.stem + "_compressed" + output_path.suffix)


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
    reserved: set[Path] | None = None,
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
            ``ImportResult.n_regions`` is None). The output is recorded
            as made from data handed in, also when ``reader`` is given:
            it is replaced only by another such import, and
            :func:`ensure_h5` neither reuses nor replaces it. It must have been read
            from ``input_path``; this is not checked. Pass the data rather
            than only the reader to keep a declaration: some readers
            return a new object on every read.
        reserved: Resolved paths that must not be written, such as the
            outputs of earlier files in the same batch. A clash is an
            error, raised before anything is written. The set is updated
            in place with the paths this call writes: the HDF5 file and,
            with ``config.compress``, its ``_compressed`` copy.

    Returns:
        ImportResult with output path and statistics

    Raises:
        ValueError: If an output path (the HDF5 file or its
            ``_compressed`` copy) is the input file, a path in
            ``reserved``, a link, or an existing file that is not the
            earlier output of this same input file and region.
    """
    t0 = time.perf_counter()

    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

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
    raw_from_reader = data is None
    raw = data if data is not None else reader.read(config.region_index)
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
    region_name = _safe_name(raw_region) if raw_region else ""
    output_filename = _generate_output_filename(
        _safe_name(config.element, spaces=False), input_path, region_name)
    output_path = output_dir / output_filename
    if output_path.parent.resolve() != output_dir.resolve():
        raise ValueError(f"output name {output_filename!r} leaves the output directory")
    # Both names are settled and checked before anything is written.
    targets = [output_path]
    if config.compress:
        targets.append(_compressed_name(output_path))
    fingerprint = _source_fingerprint(input_path)
    # 0: imported from data handed in. A reader passed along with it does
    # not say which of its regions the data is, so the output is not
    # recorded as the conversion of one: an import through a reader would
    # otherwise replace it without ensure_h5 ever having found it.
    n_regions = int(reader.n_regions) if raw_from_reader else 0
    reader_region = config.region_index if raw_from_reader else None
    reading_rules = int(reader.reading_rules) if raw_from_reader else 1
    for k, target in enumerate(targets):
        _check_output_target(
            target, input_path, data.metadata.source_region_index, fingerprint,
            n_regions, k == 1, reserved, reader_region, reading_rules)
    if reserved is not None:
        reserved.update(t.resolve() for t in targets)

    # The files are written under temporary names and renamed when complete:
    # a write or compression that fails must not leave a partly written
    # file where a good earlier output stood.
    tmp_plain = _temp_name(output_path)
    temps = [tmp_plain]
    try:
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
            # Which input this is, so that a file of the same name elsewhere is
            # not taken for it (see _source_fingerprint, _recorded_source).
            "source_fingerprint": fingerprint,
            "source_n_regions": n_regions,
        }

        # Use chunked HDF5 for fast creation (no pre-allocation of zeros)
        opts = HDF5CreateOptions(contiguous=False)
        with HDF5Writer(tmp_plain, options=opts) as writer:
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
        _record_conversion(tmp_plain, reader_region, reading_rules)

        # 8. Compress (optional), from the temporary file to another one
        compressed = False
        compressed_path = _compressed_name(output_path)
        tmp_packed = _temp_name(compressed_path)
        if config.compress:
            temps.append(tmp_packed)
            try:
                from toyomacro.io.compression import compress_h5_file_streaming

                compress_h5_file_streaming(
                    input_path=str(tmp_plain),
                    output_path=str(tmp_packed),
                    compression="full",
                )
                compressed = True
            except Exception as e:
                # Compression is optional; fall back to uncompressed
                print(f"Warning: compression failed ({e}), keeping uncompressed file")

        # 9. Publish. Each file is complete when it takes its final name, and
        # a failure before this point leaves every earlier output as it was.
        publish = [(tmp_plain, output_path)]
        if compressed:
            publish.append((tmp_packed, compressed_path))
        _publish(publish, temps)
        final_path = publish[-1][1]
    finally:
        for tmp in temps:
            tmp.unlink(missing_ok=True)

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
        if f.suffix.lower() in supported_exts
        or (f.suffix.lower() in HDF5_EXTENSIONS and is_peak_h5(f))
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

    # Files of one measurement exported in several formats ("x.h5", "x.ibw",
    # "x.vms") give the same output name; the first is written and the rest
    # fail rather than silently replace it.
    results: list[ImportResult] = []
    written: set[Path] = set()
    for f in files:
        try:
            result = import_file(f, output_dir, config, reserved=written)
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


def _find_existing_h5(
    source_path: Path, output_dir: Path, compress: bool, n_regions: int, reading_rules: int
) -> dict[int, Path]:
    """Converted HDF5 files in ``output_dir`` that stand for regions of ``source_path``.

    A file counts only if it records this input (file name, content
    identifier and the number of regions the reader finds in it), the
    index the reader gave its region and the rules the reader reads by
    now (``reading_rules``), and is of the requested form
    (plain, or the compressed copy when ``compress``). The modification
    time of the input is not compared with that of a file: an input copied, restored or written again with the
    same content is the same input, and a file that holds fit results
    must not be converted again because of it. The names are not used, so "O1s.txt" cannot match
    "O1s_arpes.h5" and a file of the same name in another directory
    cannot match at all. An output that does not record these (one made
    by an older version, or from data handed to ``import_file``) is not
    taken, since it cannot be told from another input of the same name.

    For a region that has a plain file, the compressed copy is the one
    made from that conversion, whatever other copies lie beside it; when
    there is none, the region has no compressed copy here: the plain file
    was imported again since, and an older copy no longer stands for it.
    Among several files that qualify alike, the newest is taken.

    Returns:
        The file for each region that has one, by the reader's region index.
    """
    fingerprint: str | None = None

    found: dict[bool, dict[int, list[tuple[Path, str]]]] = {False: {}, True: {}}
    for h5_file in sorted(output_dir.glob("*.h5")):
        if _same_existing_file(h5_file, source_path) or is_peak_h5(h5_file):
            continue  # the input itself, or an instrument's file whatever it records
        rec = _recorded_source(h5_file)
        if (
            rec is None
            or rec.name != source_path.name
            or rec.reader_region is None
            or rec.n_regions != n_regions
            or rec.reading_rules != reading_rules
        ):
            continue
        if fingerprint is None:  # hashed only once a file claims this name
            fingerprint = _source_fingerprint(source_path)
        if rec.fingerprint != fingerprint:
            continue
        found[rec.compressed].setdefault(rec.reader_region, []).append(
            (h5_file, rec.conversion))

    def newest(files: list[tuple[Path, str]]) -> tuple[Path, str]:
        return max(files, key=lambda item: item[0].stat().st_mtime)

    plain = {i: newest(files) for i, files in found[False].items()}
    if not compress:
        return {i: path for i, (path, _) in plain.items()}
    packed: dict[int, Path] = {}
    for i, files in found[True].items():
        if i in plain:  # only the copies of the plain file's conversion
            files = [item for item in files if item[1] == plain[i][1]]
        if files:
            packed[i] = newest(files)[0]
    return packed


def _region_output_names(
    element: str, source_path: Path, region_name: str, compress: bool
) -> set[str]:
    """Case-folded names of every file one region's import writes."""
    name = _generate_output_filename(element, source_path, region_name)
    names = {name.casefold()}
    if compress:
        names.add(_compressed_name(Path(name)).name.casefold())
    return names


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
    - Previously converted files are reused, region by region, when they
      record this input (by content, not by modification time), its
      region count and the requested form; only a region without such a
      file is converted
    - A compressed copy is a copy of the plain file as it was when the
      copy was made. It is told from the copy of an earlier conversion,
      which is refused (``ValueError`` for a single-region input; in a
      multi-region input that region is left out with a
      :class:`RegionImportWarning`), but fit results saved in the plain
      file afterwards are not carried into a copy that already exists
    - Multi-region files produce one .h5 per region; a region that fails
      to import is left out with a :class:`RegionImportWarning`

    Args:
        filepath: Path to any supported XPS data file
        element: Element name override (auto-detected from filename if None)
        compress: Whether to apply uint16+LZ4 compression (default: False)
        output_dir: Output directory for .h5 files (default: same as source)

    Returns:
        List of Path objects to HDF5 files (one per region)

    Raises:
        ValueError: If file format is unsupported
        FileNotFoundError: If file does not exist
    """
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    # Already HDF5 -> return as-is, unless it is an instrument's HDF5
    is_hdf5 = filepath.suffix.lower() in HDF5_EXTENSIONS
    if is_hdf5 and not is_peak_h5(filepath):
        return [filepath]

    # Check extension is supported
    if not is_hdf5 and filepath.suffix.lower() not in RAW_EXTENSIONS:
        raise ValueError(f"Unsupported file format: {filepath.suffix}")

    out_dir = output_dir or filepath.parent

    # Auto-detect element from filename (fallback for single-region files)
    file_element = element or detect_element(filepath) or filepath.stem

    # The number of regions comes from the input itself, not from what an
    # earlier output says about it.
    reader = create_reader(filepath)
    n_regions = reader.n_regions

    # Earlier conversions are kept, region by region: a file may hold fit
    # results by now, so only a region without one is converted. With
    # ``compress``, a region that has its plain file gets the compressed
    # copy made from that file, which is left as it is.
    n_files = max(n_regions, 1)
    rules = int(reader.reading_rules)
    existing = _find_existing_h5(filepath, out_dir, compress, n_files, rules)
    if len(existing) == n_files:
        return [existing[i] for i in sorted(existing)]
    plain = _find_existing_h5(filepath, out_dir, False, n_files, rules) if compress else {}

    if n_regions <= 1:
        if 0 in plain:
            return [_compress_existing(plain[0], filepath)]
        config = ImportConfig(
            element=file_element,
            compress=compress,
            region_index=0,
        )
        return [import_file(filepath, out_dir, config, reader=reader).output_path]

    # Multi-region: import each region as a separate .h5
    # Each region gets its own element detection — no fallback to
    # a file-level element (which can be wrong for Survey/Overview).
    # Names are made unique by the *output file* they produce, not by
    # the region name: distinct names can normalise to the same file
    # ("C 1s/3" and "C 1s/6" both give C1s_...), and one would
    # silently overwrite the other. Names are compared without case,
    # since many file systems do not tell "Survey" from "survey", and
    # the compressed copy of each region counts as well.
    results: list[Path] = []
    used: set[str] = set()
    # Names files of this input hold, or get in this call: the compressed
    # copy of a plain file is numbered past them (the copy of "Survey" in
    # "compressed.vms" would be named as the plain file of
    # "Survey_compressed" is).
    taken: set[str] = set()
    for path in (*existing.values(), *plain.values()):
        taken.add(path.name.casefold())
        used.add(path.name.casefold())
        used.add(_compressed_name(path).name.casefold())
    for i in range(n_regions):
        if i in existing:
            results.append(existing[i])
            continue
        rname = reader.region_names[i]
        base = _safe_name(rname)
        try:
            if i in plain:
                results.append(_compress_existing(plain[i], filepath, taken))
                used |= taken
                continue

            # Per-region element: detect from region name
            region_element = detect_element(rname)
            if region_element is None:
                # Survey / Overview / Wide / unknown → keep region name
                region_element = base

            region_suffix, k = base, 1
            while not used.isdisjoint(
                names := _region_output_names(region_element, filepath, region_suffix, compress)
            ):
                k += 1
                region_suffix = f"{base}_{k}"
            used.update(names)
            taken.update(names)

            config = ImportConfig(
                element=region_element,
                compress=compress,
                region_index=i,
                region_name_override=region_suffix,
            )
            result = import_file(filepath, out_dir, config, reader=reader)
            results.append(result.output_path)
        except Exception as e:
            warnings.warn(
                f"{filepath.name}: region {i} ({base!r}) was not imported: {e}",
                RegionImportWarning,
                stacklevel=2,
            )

    return results
