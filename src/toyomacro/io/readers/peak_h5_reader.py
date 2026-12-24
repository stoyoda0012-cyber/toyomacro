"""
Reader for the HDF5 spectrum files written by Scienta Omicron PEAK.

PEAK stores one spectrum per file. The root carries ``vendor = "Scienta
Omicron"`` and ``type = "Spectrum"``; the detector image is the NXdata
group ``acquisition/spectrum/data`` (dataset ``data`` with its ``x_axis``
and ``y_axis``), and the acquisition settings are scalar datasets under
``acquisition/spectrum_definition``, ``acquisition/spectrum_log``,
``instrument/analyser``, ``sample`` and ``user``.

Each axis is stored twice, and the two differ by half a step. The axis
dataset starts at the ``minimum`` / ``maximum`` attribute, i.e. on a
channel edge, while the ``offset`` / ``delta`` / ``count`` attributes
give the channel centres. The centres are what PEAK writes to the Igor
wave scaling, the CSV and the VAMAS exports of the same spectrum, and
what ``acquisition/spectrum_definition/sweep_axes`` holds, so the reader
builds both axes as ``offset + delta * i``. This was established on
files of root ``version`` 5 by comparing the four exports of the same
spectra; it is a property of those files, not of a published format
description.

The energy axis says what it is in its own attributes: ``units`` (``eV``
in the files examined) and ``label`` ("Binding Energy"), beside the
``energy_mode`` of the spectrum definition. The reader returns the axis
in eV, converting ``meV`` and ``keV`` and refusing any other unit, and
refuses a file whose label and energy mode name different scales. Only
``eV`` with a matching label has been seen in a measured file; the
other cases are handled as written here, not as observed.

The layout read here is the one found in files whose root ``version`` is
5. Other versions are read the same way as long as the datasets named
below exist; a file that lacks them raises ``ValueError`` rather than
being guessed at.

These files share the ``.h5`` extension with Toyomacro's own HDF5 files
and are told apart by content (:meth:`PeakH5Reader.can_read`).
"""

from __future__ import annotations

import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from toyomacro.io.readers.base_reader import (
    BaseReader,
    RawSpectrumData,
    ReaderTransform,
    ReaderWarning,
    SpectrumMetadata,
    ValueOrigin,
    coerce_optional_float,
    coerce_optional_int,
)

HDF5_EXTENSIONS = (".h5", ".hdf5")

_VENDOR = "Scienta Omicron"
_FILE_TYPE = "Spectrum"
_DATA_GROUP = "acquisition/spectrum/data"
_ENERGY_AXIS = "x_axis"

# Scalar datasets adopted into SpectrumMetadata standard fields. Every other
# scalar in the file survives verbatim in metadata.vendor_metadata.
_PATH_REGION = "acquisition/spectrum/name"
_PATH_ENERGY_MODE = "acquisition/spectrum_definition/energy_mode"
_PATH_LENS_MODE = "acquisition/spectrum_definition/lens_mode_name"
_PATH_PASS_ENERGY = "acquisition/spectrum_definition/pass_energy"
_PATH_LOOP_COUNT = "acquisition/spectrum/acquisition_loop_count"
_PATH_START_TIME = "acquisition/spectrum_log/start_time"
_PATH_EXCITATION_ENERGY = "instrument/analyser/excitation_source/energy"

# Role of the detector dimension, from the unit PEAK writes on its axis.
_ROLE_BY_UNIT = {"deg": "emission_angle", "mm": "position"}


def _to_python(value: Any) -> Any:
    """An h5py scalar, attribute or small array as plain Python."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray):
        return [_to_python(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return _to_python(value.item())
    return value


def _root_attr(f: h5py.File, name: str) -> Any:
    return _to_python(f.attrs[name]) if name in f.attrs else None


def probe_peak_h5(filepath: str | Path) -> bool | None:
    """:func:`is_peak_h5`, but None for a file that cannot be opened as HDF5.

    Such a file may be a measurement that is damaged or held open by
    another program, which is not the same as being something else.
    """
    try:
        f = h5py.File(filepath, "r")
    except OSError:
        return None
    try:
        with f:
            group = f.get(_DATA_GROUP)
            return bool(
                _root_attr(f, "vendor") == _VENDOR
                and _root_attr(f, "type") == _FILE_TYPE
                and isinstance(group, h5py.Group)
                and isinstance(group.get("data"), h5py.Dataset)
            )
    except (OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError):
        return False  # opened, but not laid out as PEAK writes it


def is_peak_h5(filepath: str | Path) -> bool:
    """Whether a file is a PEAK spectrum file, judged by its content.

    True only for an HDF5 file whose root says ``vendor = "Scienta
    Omicron"`` and ``type = "Spectrum"`` and which holds the
    ``acquisition/spectrum/data`` group with a ``data`` dataset in it. A
    Toyomacro HDF5 file, any other HDF5 file, and a file that is not HDF5
    at all give False.
    """
    return bool(probe_peak_h5(filepath))


def _collect_scalars(f: h5py.File) -> dict[str, Any]:
    """Every single-valued dataset in the file, keyed by its path.

    Arrays (the image and its axes) are data, not settings, and are left out.
    """
    found: dict[str, Any] = {}

    def visit(name: str, obj: Any) -> None:
        if isinstance(obj, h5py.Dataset) and obj.size == 1:
            value = _to_python(obj[()])
            found[name] = value[0] if isinstance(value, list) else value

    f.visititems(visit)
    return found


def _axis_names(group: h5py.Group, data: h5py.Dataset) -> tuple[str, ...]:
    """Axis dataset name of each dimension of ``data``, in storage order.

    Taken from the NXdata ``axes`` attribute. Without it, the order is
    settled by the axis lengths when they differ; equal lengths leave the
    orientation undetermined, and that is an error rather than a guess.
    """
    if "axes" in group.attrs:
        names = tuple(str(n) for n in np.atleast_1d(_to_python(group.attrs["axes"])))
        if len(names) != data.ndim:
            raise ValueError(
                f"'axes' names {len(names)} axes for {data.ndim}-dimensional data"
            )
        return names
    if data.ndim == 1:
        return (_ENERGY_AXIS,)
    if data.ndim == 2 and "y_axis" in group and _ENERGY_AXIS in group:
        n_x, n_y = group[_ENERGY_AXIS].shape[0], group["y_axis"].shape[0]
        if n_x != n_y:
            if data.shape == (n_y, n_x):
                return ("y_axis", _ENERGY_AXIS)
            if data.shape == (n_x, n_y):
                return (_ENERGY_AXIS, "y_axis")
    raise ValueError(
        "the data group has no 'axes' attribute and the axis lengths do not "
        "settle which dimension is energy"
    )


# Energy axis units the reader converts to eV. Matched as written: "meV"
# and "MeV" differ only in case.
_EV_PER_UNIT = {"eV": 1.0, "meV": 1e-3, "keV": 1e3}


def _stated_scale(text: str | None) -> str | None:
    """"Binding" or "Kinetic" if ``text`` names one of the two, else None."""
    lowered = (text or "").lower()
    binding, kinetic = "binding" in lowered, "kinetic" in lowered
    if binding == kinetic:
        return None
    return "Binding" if binding else "Kinetic"


def _axis_values(axis: h5py.Dataset, name: str, source: str) -> tuple[np.ndarray, bool]:
    """Channel centres of an axis: ``offset + delta * i`` from its attributes.

    The stored values sit half a step from the centres (see the module
    docstring). They are used only when the attributes are missing or do
    not describe the dataset, and that is reported, because the axis is
    then shifted by half a step against PEAK's other exports. Attributes
    that describe another axis than the stored one raise ``ValueError``:
    which of the two is right cannot be told.

    Returns:
        The values, and whether they are the centres (False: the stored
        values were used).
    """
    stored = np.asarray(axis[()], dtype=np.float64)
    attrs = axis.attrs
    if all(k in attrs for k in ("offset", "delta", "count")):
        offset = coerce_optional_float(_to_python(attrs["offset"]), f"{name}@offset", source)
        delta = coerce_optional_float(_to_python(attrs["delta"]), f"{name}@delta", source)
        count = coerce_optional_int(_to_python(attrs["count"]), f"{name}@count", source)
        if offset is not None and delta is not None and delta != 0 and count == stored.shape[0]:
            centres = offset + delta * np.arange(count, dtype=np.float64)
            # 1% of a step: the files examined agree to 1e-11 of one. The
            # second term is the rounding of an axis stored as float32.
            allowed = 0.01 * abs(delta) + 1e-6 * float(np.max(np.abs(centres)))
            if not np.all(np.abs(stored - (centres - delta / 2)) <= allowed):
                raise ValueError(
                    f"{source}: the stored values of '{name}' do not lie half a step "
                    "from the channel centres its offset/delta describe; which of the "
                    "two is the axis cannot be told"
                )
            return centres, True
    warnings.warn(
        f"{source}: '{name}' has no usable offset/delta/count; its stored values are "
        "used, which in PEAK files lie half a step from the channel centres",
        ReaderWarning,
        stacklevel=4,
    )
    return stored, False


def _parse_start_time(value: Any, source: str) -> datetime | None:
    if value is None or value == "":
        return None
    try:
        return datetime.fromisoformat(str(value).strip())
    except ValueError:
        warnings.warn(
            f"{source}: unrecognized start_time format: {value!r}",
            ReaderWarning,
            stacklevel=3,
        )
        return None


class PeakH5Reader(BaseReader):
    """Reader for Scienta Omicron PEAK HDF5 spectrum files (``.h5``).

    The detector image is returned as ``specdata[n_energy, n_detector]``
    with both axes in the direction the file has them; neither is
    reversed. They are channel centres (``offset + delta * i``; see the
    module docstring for why the axis datasets themselves are not used),
    and energies are in eV: an axis, excitation energy or pass energy in
    ``meV`` or ``keV`` is converted, and that is recorded. PEAK stores the image with the
    detector dimension first, so the array is transposed, and that is
    recorded in ``transforms``.

    What the second dimension is comes from the unit on its axis: ``deg``
    is an emission angle, ``mm`` a position, anything else ``"unknown"``.

    Intensities are reported as the file labels them. PEAK writes the
    unit ``au`` on the data, so ``intensity_semantics`` is
    ``"arbitrary"``: the values are not asserted to be counts.

    One file holds one spectrum, so ``n_regions`` is always 1.

    Usage:
        reader = PeakH5Reader('0314 Si 2p.h5')
        data = reader.read()
    """

    @staticmethod
    def can_read(filepath: str | Path) -> bool:
        fp = Path(filepath)
        return fp.suffix.lower() in HDF5_EXTENSIONS and is_peak_h5(fp)

    @property
    def n_regions(self) -> int:
        return 1

    @property
    def region_names(self) -> list[str]:
        return [self.read().metadata.region or "Region 1"]

    def read(self, region_index: int = 0) -> RawSpectrumData:
        if region_index != 0:
            raise IndexError(f"Region index {region_index} out of range [0, 1)")
        return self._read_file()

    def _read_file(self) -> RawSpectrumData:
        src = self.filepath.name
        if not is_peak_h5(self.filepath):
            raise ValueError(
                f"{src}: not a Scienta Omicron PEAK spectrum file "
                f"(root vendor/type attributes or '{_DATA_GROUP}' missing)"
            )

        with h5py.File(self.filepath, "r") as f:
            version = _root_attr(f, "version")
            group = f[_DATA_GROUP]
            if "data" not in group or _ENERGY_AXIS not in group:
                raise ValueError(f"{src}: '{_DATA_GROUP}' has no 'data' or '{_ENERGY_AXIS}'")
            dataset = group["data"]
            if dataset.ndim not in (1, 2):
                raise ValueError(
                    f"{src}: {dataset.ndim}-dimensional data is not supported "
                    "(expected a spectrum or an energy x detector image)"
                )
            names = _axis_names(group, dataset)
            if _ENERGY_AXIS not in names:
                raise ValueError(f"{src}: no dimension of the data is '{_ENERGY_AXIS}'")
            for name in names:
                if name not in group:
                    raise ValueError(f"{src}: axis dataset '{name}' is missing")

            stored = np.asarray(dataset[()])
            original_shape = tuple(int(n) for n in stored.shape)
            original_dtype = stored.dtype
            energy, centred = _axis_values(group[_ENERGY_AXIS], _ENERGY_AXIS, src)
            stored_axes = [] if centred else [_ENERGY_AXIS]
            energy_attrs = group[_ENERGY_AXIS].attrs
            energy_unit = _to_python(energy_attrs["units"]) if "units" in energy_attrs else None
            energy_label = _to_python(energy_attrs["label"]) if "label" in energy_attrs else None
            intensity_unit = _to_python(dataset.attrs["units"]) if "units" in dataset.attrs else None

            detector_name = next((n for n in names if n != _ENERGY_AXIS), None)
            detector = detector_unit = detector_label = None
            if detector_name is not None:
                axis = group[detector_name]
                detector, centred = _axis_values(axis, detector_name, src)
                if not centred:
                    stored_axes.append(detector_name)
                detector_unit = _to_python(axis.attrs["units"]) if "units" in axis.attrs else None
                detector_label = _to_python(axis.attrs["label"]) if "label" in axis.attrs else None

            scalars = _collect_scalars(f)
            setting_units = {
                path: _to_python(f[path].attrs["units"])
                for path in (_PATH_EXCITATION_ENERGY, _PATH_PASS_ENERGY)
                if path in scalars and "units" in f[path].attrs
            }
            # Stated in a form _collect_scalars does not take (an array, say).
            mode_node = f.get(_PATH_ENERGY_MODE)
            mode_unread = (
                _PATH_ENERGY_MODE not in scalars
                and mode_node is not None
                and not (isinstance(mode_node, h5py.Dataset) and not mode_node.size)
            )
            root_attrs = {k: _to_python(v) for k, v in f.attrs.items()}

        transforms: list[ReaderTransform] = []
        if stored_axes:
            transforms.append(
                ReaderTransform(
                    name="axis_stored_values",
                    parameters={"axes": stored_axes},
                    source="peak_h5_reader",
                    reason="no usable offset/delta/count: the stored values are used, "
                           "which lie half a step from the channel centres",
                )
            )
        # The axis is returned in eV. A unit the reader does not know is not
        # passed on as if it were eV.
        if energy_unit is None:
            warnings.warn(
                f"{src}: the energy axis states no unit; it is taken as eV",
                ReaderWarning,
                stacklevel=3,
            )
            transforms.append(
                ReaderTransform(
                    name="energy_unit_assumed",
                    parameters={"unit": "eV"},
                    source="peak_h5_reader",
                    reason="the energy axis states no unit",
                )
            )
        else:
            unit_text = str(energy_unit).strip()
            if unit_text not in _EV_PER_UNIT:
                raise ValueError(
                    f"{src}: energy axis unit {unit_text!r} is not supported "
                    f"(expected one of {', '.join(_EV_PER_UNIT)})"
                )
            if unit_text != "eV":
                energy = energy * _EV_PER_UNIT[unit_text]
                transforms.append(
                    ReaderTransform(
                        name="energy_unit_conversion",
                        parameters={"from": unit_text, "to": "eV",
                                    "factor": _EV_PER_UNIT[unit_text]},
                        source="peak_h5_reader",
                        reason="unified energy axis in eV",
                    )
                )
        energy_dim = names.index(_ENERGY_AXIS)
        if stored.ndim == 1:
            specdata = stored.reshape(-1, 1)
            angle = np.array([0.0])
            stored_roles: tuple[str, ...] = ("energy",)
        else:
            role = _ROLE_BY_UNIT.get(str(detector_unit or "").strip().lower(), "unknown")
            stored_roles = ("energy", role) if energy_dim == 0 else (role, "energy")
            specdata = stored
            if energy_dim != 0:
                specdata = stored.T
                transforms.append(
                    ReaderTransform(
                        name="axis_transposition",
                        parameters={
                            "input_shape": list(original_shape),
                            "output_shape": [int(n) for n in specdata.shape],
                            "input_axes": list(names),
                        },
                        source="peak_h5_reader",
                        reason="unified layout: energy is the first dimension",
                    )
                )
            angle = detector

        if specdata.shape[0] != energy.shape[0]:
            raise ValueError(
                f"{src}: energy axis has {energy.shape[0]} points, data has {specdata.shape[0]}"
            )
        if stored.ndim == 2 and specdata.shape[1] != angle.shape[0]:
            raise ValueError(
                f"{src}: '{detector_name}' has {angle.shape[0]} points, "
                f"data has {specdata.shape[1]}"
            )

        if original_dtype != np.float64:
            transforms.append(
                ReaderTransform(
                    name="dtype_conversion",
                    parameters={"from": str(original_dtype), "to": "float64"},
                    source="peak_h5_reader",
                    reason="unified float64 output",
                )
            )

        # Standard fields. A path is dropped from vendor_metadata only when
        # its value was actually adopted, so a malformed one stays visible.
        consumed: set[str] = set()
        origins: dict[str, ValueOrigin] = {}

        def text(path: str) -> str:
            value = scalars.get(path)
            if value is None or not isinstance(value, str):
                return ""
            consumed.add(path)
            return value

        def number(path: str) -> float | None:
            if path not in scalars:
                return None
            value = coerce_optional_float(scalars[path], path, src)
            if value is not None:
                consumed.add(path)
            return value

        def energy_setting(path: str) -> float | None:
            """An energy in eV; None if its unit is not one the reader knows."""
            value = number(path)
            if value is None or path not in setting_units:
                return value
            stated = str(setting_units[path]).strip()
            if stated not in _EV_PER_UNIT:
                consumed.discard(path)
                warnings.warn(
                    f"{src}: '{path}' is in {stated!r}, not one of "
                    f"{', '.join(_EV_PER_UNIT)}; it is left unknown",
                    ReaderWarning,
                    stacklevel=4,
                )
                return None
            if stated != "eV":
                value *= _EV_PER_UNIT[stated]
                transforms.append(
                    ReaderTransform(
                        name="energy_unit_conversion",
                        parameters={"field": path, "from": stated, "to": "eV",
                                    "factor": _EV_PER_UNIT[stated]},
                        source="peak_h5_reader",
                        reason="settings in eV",
                    )
                )
            return value

        region = text(_PATH_REGION)
        lens_mode = text(_PATH_LENS_MODE)
        if lens_mode:
            origins["lens_mode"] = "file"
        # The scale is stated twice, by the energy mode and by the label of
        # the axis itself. They must not contradict each other: the importer
        # converts the axis by what is reported here.
        energy_scale = text(_PATH_ENERGY_MODE)
        if mode_unread:
            energy_scale = "(not a single text)"
        elif not energy_scale and scalars.get(_PATH_ENERGY_MODE) not in (None, ""):
            energy_scale = str(scalars[_PATH_ENERGY_MODE])
        label_scale = _stated_scale(str(energy_label) if energy_label is not None else None)
        mode_scale = _stated_scale(energy_scale)
        if mode_scale and label_scale and mode_scale != label_scale:
            raise ValueError(
                f"{src}: the energy mode is {energy_scale!r} but the energy axis is "
                f"labelled {str(energy_label)!r}; which scale the axis is on cannot be told"
            )
        if energy_scale and mode_scale is None:
            # A mode that is stated but names neither scale is not passed
            # on as if it were one, and is not taken for kinetic energy. It
            # stays in vendor_metadata, since it was not adopted.
            consumed.discard(_PATH_ENERGY_MODE)
            problem = f"{src}: energy mode {energy_scale!r} names neither binding nor kinetic energy"
            if label_scale is None:
                raise ValueError(f"{problem}, and the energy axis label does not say either")
            warnings.warn(
                f"{problem}; the axis label {str(energy_label)!r} is used",
                ReaderWarning,
                stacklevel=3,
            )
        # One spelling: the importer converts the axis by this string.
        energy_scale = mode_scale or label_scale or ""
        if not energy_scale:
            warnings.warn(
                f"{src}: energy mode not stated; the axis is treated as kinetic energy",
                ReaderWarning,
                stacklevel=3,
            )
            energy_scale = "Kinetic"
            transforms.append(
                ReaderTransform(
                    name="energy_scale_assumed",
                    parameters={"scale": "Kinetic"},
                    source="peak_h5_reader",
                    reason="neither the energy mode nor the axis label states the scale",
                )
            )

        excitation_energy = energy_setting(_PATH_EXCITATION_ENERGY)
        if excitation_energy is not None and excitation_energy <= 0:
            # PEAK writes 0 when no source energy was entered: not a fact.
            consumed.discard(_PATH_EXCITATION_ENERGY)
            excitation_energy = None
        if excitation_energy is not None:
            origins["excitation_energy"] = "file"
        pass_energy = energy_setting(_PATH_PASS_ENERGY)
        if pass_energy is not None:
            origins["pass_energy"] = "file"

        n_sweeps = 1
        if _PATH_LOOP_COUNT in scalars:
            loops = coerce_optional_int(scalars[_PATH_LOOP_COUNT], _PATH_LOOP_COUNT, src)
            if loops is not None and loops >= 1:
                n_sweeps = loops
                origins["n_sweeps"] = "file"
                consumed.add(_PATH_LOOP_COUNT)

        n_slices = 1
        if stored.ndim == 2:
            # The file states no slice count; the detector dimension is it.
            n_slices = int(specdata.shape[1])
            origins["n_slices"] = "inferred"

        dt = _parse_start_time(scalars.get(_PATH_START_TIME), src)
        if dt is not None:
            consumed.add(_PATH_START_TIME)

        vendor: dict[str, Any] = {k: v for k, v in scalars.items() if k not in consumed}
        vendor.update({f"@{k}": v for k, v in root_attrs.items()})
        if energy_label is not None:
            vendor[f"{_DATA_GROUP}/{_ENERGY_AXIS}@label"] = energy_label
        if energy_unit is not None:
            vendor[f"{_DATA_GROUP}/{_ENERGY_AXIS}@units"] = energy_unit
        if detector_label is not None:
            vendor[f"{_DATA_GROUP}/{detector_name}@label"] = detector_label
        if detector_unit is not None:
            vendor[f"{_DATA_GROUP}/{detector_name}@units"] = detector_unit

        unit = str(intensity_unit) if intensity_unit else "unknown"
        metadata = SpectrumMetadata(
            region=region,
            datetime=dt,
            excitation_energy=excitation_energy,
            energy_scale=energy_scale,
            lens_mode=lens_mode,
            n_slices=n_slices,
            n_sweeps=n_sweeps,
            pass_energy=pass_energy,
            source_format="scienta_peak_h5",
            source_format_version=str(version) if version is not None else None,
            source_region_index=0,
            vendor_metadata=vendor,
            intensity_semantics="arbitrary" if unit.lower() in ("au", "a.u.") else "unknown",
            intensity_unit=unit,
            original_shape=original_shape,
            dimension_roles=stored_roles,
            field_origins=origins,
        )

        return RawSpectrumData(
            specdata=np.ascontiguousarray(specdata, dtype=np.float64),
            energy=energy,
            angle=np.asarray(angle, dtype=np.float64),
            metadata=metadata,
            transforms=tuple(transforms),
        )
