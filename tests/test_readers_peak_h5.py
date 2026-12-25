"""PeakH5Reader on synthetic Scienta Omicron PEAK spectrum files.

The files are built by ``tests/_synthetic_files.write_peak_h5`` with the
group layout of a PEAK file of root version 5. What is asserted is how the
reader maps that layout: array orientation, axes as stored, the metadata
it adopts and what it leaves in ``vendor_metadata``, and how ``.h5`` inputs
are told apart from Toyomacro's own files in the importer.
"""

from __future__ import annotations

import warnings
from datetime import datetime

import h5py
import numpy as np
import pytest

from tests._synthetic_files import write_peak_h5
from toyomacro.io.importer import (
    ImportConfig,
    ensure_h5,
    import_file,
    import_folder,
)
from toyomacro.io.readers import (
    PeakH5Reader,
    ReaderWarning,
    create_reader,
    detect_format,
    is_peak_h5,
)

N_E, N_D = 12, 5


def _image() -> np.ndarray:
    """Energy-first image whose every element identifies its position."""
    return (np.arange(N_E)[:, None] * 100.0 + np.arange(N_D)[None, :]).astype(np.float32)


def _energy(descending: bool = True) -> np.ndarray:
    e = 100.0 + 0.5 * np.arange(N_E)
    return e[::-1].copy() if descending else e


def _detector() -> np.ndarray:
    return np.linspace(-2.0, 2.0, N_D)


def _peak(tmp_path, name="in.h5", **kwargs):
    kwargs.setdefault("image", _image())
    kwargs.setdefault("energy", _energy())
    kwargs.setdefault("detector", _detector())
    return write_peak_h5(tmp_path / name, **kwargs)


def _toyomacro_h5(tmp_path, name="own.h5"):
    """An HDF5 file that is not a PEAK file (Toyomacro's layout, minimal)."""
    path = tmp_path / name
    with h5py.File(path, "w") as f:
        f.create_dataset("specdata", data=np.zeros((2, 8), dtype=np.float32))
        f.create_group("misc")
    return path


class TestDetection:
    def test_peak_file_is_recognised(self, tmp_path):
        f = _peak(tmp_path)
        assert is_peak_h5(f)
        assert PeakH5Reader.can_read(f)
        assert detect_format(f) == "peak"
        assert isinstance(create_reader(f), PeakH5Reader)

    def test_hdf5_extension_is_recognised_too(self, tmp_path):
        f = _peak(tmp_path, name="in.hdf5")
        assert detect_format(f) == "peak"

    def test_other_hdf5_is_not_an_instrument_file(self, tmp_path):
        f = _toyomacro_h5(tmp_path)
        assert not is_peak_h5(f)
        assert not PeakH5Reader.can_read(f)
        with pytest.raises(ValueError, match="not a Scienta Omicron PEAK"):
            detect_format(f)

    @pytest.mark.parametrize("override", [{"vendor": "Someone Else"}, {"file_type": "Sequence"}])
    def test_wrong_vendor_or_type_is_refused(self, tmp_path, override):
        f = _peak(tmp_path, **override)
        assert not is_peak_h5(f)
        with pytest.raises(ValueError, match="not a Scienta Omicron PEAK"):
            PeakH5Reader(f).read()

    def test_non_hdf5_bytes_are_not_a_peak_file(self, tmp_path):
        f = tmp_path / "junk.h5"
        f.write_bytes(b"not an hdf5 file")
        assert not is_peak_h5(f)

    def test_a_file_that_cannot_be_opened_is_not_called_something_else(self, tmp_path):
        f = tmp_path / "locked.h5"
        f.write_bytes(b"in use, or damaged")
        with pytest.raises(ValueError, match="cannot be opened as HDF5"):
            detect_format(f)

    @pytest.mark.parametrize("error", [TypeError, RuntimeError])
    def test_an_attribute_h5py_cannot_read_does_not_stop_a_scan(
        self, tmp_path, monkeypatch, error
    ):
        import toyomacro.io.readers.peak_h5_reader as module

        def fail(*args):
            raise error("no conversion path")

        f = _toyomacro_h5(tmp_path)
        monkeypatch.setattr(module, "_root_attr", fail)
        assert not is_peak_h5(f)

    @pytest.mark.parametrize("broken", ["scalar", "no_data"])
    def test_vendor_and_type_alone_are_not_enough(self, tmp_path, broken):
        f = _peak(tmp_path)
        with h5py.File(f, "a") as h:
            del h["acquisition/spectrum/data"]
            if broken == "scalar":
                h["acquisition/spectrum/data"] = 1.0
            else:
                h.create_group("acquisition/spectrum/data")
        assert not is_peak_h5(f)
        with pytest.raises(ValueError, match="not a Scienta Omicron PEAK"):
            detect_format(f)

    def test_extension_is_required_by_can_read(self, tmp_path):
        f = _peak(tmp_path, name="in.dat")
        assert is_peak_h5(f)
        assert not PeakH5Reader.can_read(f)


class TestArrays:
    def test_image_is_energy_first_with_axes_as_stored(self, tmp_path):
        data = PeakH5Reader(_peak(tmp_path)).read()
        assert data.specdata.shape == (N_E, N_D)
        assert data.specdata.dtype == np.float64
        np.testing.assert_array_equal(data.specdata, _image())
        # Neither axis is reversed: the file's descending energy stays so.
        np.testing.assert_allclose(data.energy, _energy(), rtol=0, atol=1e-12)
        np.testing.assert_allclose(data.angle, _detector(), rtol=0, atol=1e-12)

    def test_axes_are_channel_centres_not_the_stored_edges(self, tmp_path):
        # A PEAK file stores each axis dataset half a step before the
        # centres that its offset/delta/count attributes describe.
        f = _peak(tmp_path)
        with h5py.File(f, "r") as h:
            stored_x = h["acquisition/spectrum/data/x_axis"][()]
            stored_y = h["acquisition/spectrum/data/y_axis"][()]
        np.testing.assert_allclose(stored_x - _energy(), 0.25)   # delta = -0.5
        np.testing.assert_allclose(stored_y - _detector(), -0.5)  # delta = +1.0
        with warnings.catch_warnings():
            warnings.simplefilter("error", ReaderWarning)
            data = PeakH5Reader(f).read()
        np.testing.assert_allclose(data.energy, _energy(), rtol=0, atol=1e-12)
        np.testing.assert_allclose(data.angle, _detector(), rtol=0, atol=1e-12)

    def test_without_axis_scaling_the_stored_values_are_used_and_reported(self, tmp_path):
        f = _peak(tmp_path, write_axis_scaling=False)
        with pytest.warns(ReaderWarning, match="half a step from the channel centres") as rec:
            data = PeakH5Reader(f).read()
        assert len(rec) == 2  # one per axis
        np.testing.assert_allclose(data.energy, _energy() + 0.25)
        np.testing.assert_allclose(data.angle, _detector() - 0.5)

    def test_axis_scaling_that_does_not_match_the_data_is_not_used(self, tmp_path):
        f = _peak(tmp_path)
        with h5py.File(f, "r+") as h:
            h["acquisition/spectrum/data/x_axis"].attrs["count"] = N_E + 3
        with pytest.warns(ReaderWarning, match="x_axis"):
            data = PeakH5Reader(f).read()
        np.testing.assert_allclose(data.energy, _energy() + 0.25)

    @pytest.mark.parametrize("axis", ["x_axis", "y_axis"])
    @pytest.mark.parametrize("attr, change", [("offset", 0.5), ("delta", 0.1)])
    def test_axis_scaling_that_contradicts_the_stored_axis_is_refused(
        self, tmp_path, axis, attr, change
    ):
        f = _peak(tmp_path)
        with h5py.File(f, "r+") as h:
            h[f"acquisition/spectrum/data/{axis}"].attrs[attr] += change
        with pytest.raises(ValueError, match=f"'{axis}' do not lie half a step"):
            PeakH5Reader(f).read()

    def test_an_axis_stored_in_single_precision_is_not_a_contradiction(self, tmp_path):
        energy = 1486.7 - 0.01 * np.arange(N_E)
        f = _peak(tmp_path, energy=energy)
        with h5py.File(f, "r+") as h:
            group = h["acquisition/spectrum/data"]
            stored, attrs = group["x_axis"][()], dict(group["x_axis"].attrs)
            del group["x_axis"]
            group["x_axis"] = stored.astype(np.float32)
            group["x_axis"].attrs.update(attrs)
        np.testing.assert_allclose(PeakH5Reader(f).read().energy, energy, rtol=0, atol=1e-9)

    def test_stored_orientation_and_transposition_are_recorded(self, tmp_path):
        data = PeakH5Reader(_peak(tmp_path)).read()
        assert data.metadata.original_shape == (N_D, N_E)
        assert data.metadata.dimension_roles == ("position", "energy")
        by_name = {t.name: t for t in data.transforms}
        assert set(by_name) == {"axis_transposition", "dtype_conversion"}
        assert by_name["axis_transposition"].parameters == {
            "input_shape": [N_D, N_E],
            "output_shape": [N_E, N_D],
            "input_axes": ["y_axis", "x_axis"],
        }
        assert by_name["dtype_conversion"].parameters == {"from": "float32", "to": "float64"}

    def test_square_image_is_oriented_by_the_axes_attribute(self, tmp_path):
        n = 6
        image = (np.arange(n)[:, None] * 100.0 + np.arange(n)[None, :]).astype(np.float32)
        f = _peak(tmp_path, image=image, energy=np.arange(n) + 50.0,
                  detector=np.linspace(-1, 1, n))
        np.testing.assert_array_equal(PeakH5Reader(f).read().specdata, image)

    def test_without_axes_attribute_lengths_settle_the_orientation(self, tmp_path):
        data = PeakH5Reader(_peak(tmp_path, write_axes_attr=False)).read()
        np.testing.assert_array_equal(data.specdata, _image())

    def test_square_image_without_axes_attribute_is_an_error(self, tmp_path):
        n = 6
        f = _peak(tmp_path, image=np.zeros((n, n)), energy=np.arange(n) + 50.0,
                  detector=np.linspace(-1, 1, n), write_axes_attr=False)
        with pytest.raises(ValueError, match="do not settle which dimension is energy"):
            PeakH5Reader(f).read()

    def test_one_dimensional_spectrum(self, tmp_path):
        spectrum = np.arange(N_E, dtype=np.float32)
        data = PeakH5Reader(_peak(tmp_path, image=spectrum, detector=None)).read()
        assert data.specdata.shape == (N_E, 1)
        np.testing.assert_array_equal(data.specdata[:, 0], spectrum)
        np.testing.assert_array_equal(data.angle, [0.0])
        assert data.metadata.dimension_roles == ("energy",)
        assert data.metadata.n_slices == 1
        assert "n_slices" not in data.metadata.field_origins
        assert [t.name for t in data.transforms] == ["dtype_conversion"]

    def test_axis_length_mismatch_is_an_error(self, tmp_path):
        f = _peak(tmp_path)
        with h5py.File(f, "r+") as h:
            del h["acquisition/spectrum/data/x_axis"]
            h["acquisition/spectrum/data/x_axis"] = np.arange(N_E + 1, dtype=np.float64)
        with pytest.warns(ReaderWarning), pytest.raises(ValueError, match="energy axis has"):
            PeakH5Reader(f).read()

    def test_each_read_returns_a_fresh_record(self, tmp_path):
        reader = PeakH5Reader(_peak(tmp_path))
        first = reader.read()
        first.declare("pass_energy", 50.0, reason="test")
        first.specdata[0, 0] = -1.0
        second = reader.read()
        assert second.metadata.pass_energy == pytest.approx(100.0)
        assert second.metadata.field_origins["pass_energy"] == "file"
        assert second.specdata[0, 0] == 0.0


class TestMetadata:
    def test_standard_fields_and_their_origins(self, tmp_path):
        md = PeakH5Reader(_peak(tmp_path, loop_count=7)).read().metadata
        assert md.region == "Si 2p"
        assert md.energy_scale == "Binding"
        assert md.lens_mode == "Transmission"
        assert md.excitation_energy == pytest.approx(1486.7)
        assert md.pass_energy == pytest.approx(100.0)
        assert md.n_sweeps == 7
        assert md.n_slices == N_D
        assert md.datetime == datetime(2020, 1, 2, 3, 4, 5)
        assert md.source_format == "scienta_peak_h5"
        assert md.source_format_version == "5"
        assert md.acquisition_mode == ""
        assert md.field_origins == {
            "lens_mode": "file",
            "excitation_energy": "file",
            "pass_energy": "file",
            "n_sweeps": "file",
            "n_slices": "inferred",
        }

    def test_intensity_is_labelled_as_the_file_labels_it(self, tmp_path):
        md = PeakH5Reader(_peak(tmp_path)).read().metadata
        assert (md.intensity_unit, md.intensity_semantics) == ("au", "arbitrary")
        md = PeakH5Reader(_peak(tmp_path, name="b.h5", intensity_unit="Counts")).read().metadata
        assert (md.intensity_unit, md.intensity_semantics) == ("Counts", "unknown")
        md = PeakH5Reader(_peak(tmp_path, name="c.h5", intensity_unit=None)).read().metadata
        assert (md.intensity_unit, md.intensity_semantics) == ("unknown", "unknown")

    @pytest.mark.parametrize(
        ("unit", "role"),
        [("deg", "emission_angle"), ("mm", "position"), ("px", "unknown")],
    )
    def test_detector_role_comes_from_the_axis_unit(self, tmp_path, unit, role):
        f = _peak(tmp_path, detector_unit=unit, detector_label="SampleThetaX",
                  lens_mode="Angular")
        assert PeakH5Reader(f).read().metadata.dimension_roles == (role, "energy")

    def test_kinetic_energy_mode(self, tmp_path):
        f = _peak(tmp_path, energy_mode="Kinetic", energy=_energy(descending=False))
        data = PeakH5Reader(f).read()
        assert data.metadata.energy_scale == "Kinetic"
        np.testing.assert_allclose(data.energy, _energy(descending=False), rtol=0, atol=1e-12)

    def test_three_dimensional_data_is_refused(self, tmp_path):
        f = _peak(tmp_path)
        with h5py.File(f, "r+") as h:
            group = h["acquisition/spectrum/data"]
            del group["data"]
            group["data"] = np.zeros((2, N_D, N_E), np.float32)
        with pytest.raises(ValueError, match="3-dimensional data is not supported"):
            PeakH5Reader(f).read()

    def test_stored_axis_values_are_recorded_as_such(self, tmp_path):
        f = _peak(tmp_path)
        with h5py.File(f, "r+") as h:
            del h["acquisition/spectrum/data/y_axis"].attrs["delta"]
        with pytest.warns(ReaderWarning, match="y_axis"):
            data = PeakH5Reader(f).read()
        (record,) = [t for t in data.transforms if t.name == "axis_stored_values"]
        assert record.parameters["axes"] == ["y_axis"]
        # Read from the scaling, an axis leaves no such record.
        clean = PeakH5Reader(_peak(tmp_path, name="clean.h5")).read()
        assert "axis_stored_values" not in [t.name for t in clean.transforms]


class TestEnergyAxisStatements:
    """The energy mode, the axis label and the axis unit are read together."""

    AXIS = "acquisition/spectrum/data/x_axis"
    MODE = "acquisition/spectrum_definition/energy_mode"

    @pytest.mark.parametrize("mode, label", [("Kinetic", "Binding Energy"),
                                             ("Binding", "Kinetic Energy")])
    def test_a_label_that_contradicts_the_energy_mode_is_refused(self, tmp_path, mode, label):
        f = _peak(tmp_path)
        with h5py.File(f, "r+") as h:
            del h[self.MODE]
            h[self.MODE] = np.bytes_(mode)
            h[self.AXIS].attrs["label"] = np.bytes_(label)
        with pytest.raises(ValueError, match="energy mode .* but the energy axis is labelled"):
            PeakH5Reader(f).read()
        # The importer cannot then convert the axis the wrong way.
        with pytest.raises(ValueError, match="energy axis is labelled"):
            import_file(f, tmp_path / "out", ImportConfig(
                element="Si2p", compress=False, energy_scale="BE", excitation_energy=1486.7))

    @pytest.mark.parametrize("written", ["binding", "BINDING", "Binding Energy"])
    def test_the_scale_is_reported_in_one_spelling(self, tmp_path, written):
        # The importer converts by this string; "binding" must not pass as
        # a scale it does not know.
        f = _peak(tmp_path)
        with h5py.File(f, "r+") as h:
            del h[self.MODE]
            h[self.MODE] = np.bytes_(written)
        assert PeakH5Reader(f).read().metadata.energy_scale == "Binding"

        result = import_file(f, tmp_path / "out", ImportConfig(
            element="Si2p", compress=False, energy_scale="KE", excitation_energy=1486.7))
        with h5py.File(result.output_path, "r") as h:
            saved = np.asarray(h["specdata"][0], dtype=np.float64)  # the energy row
            sign = int(np.ravel(h["misc/bindingenergysign"][()])[0])
        np.testing.assert_allclose(saved, 1486.7 - _energy(), rtol=0, atol=1e-3)
        assert sign == 0 and result.metadata["energy_scale"] == "Kinetic"

    def test_an_energy_mode_that_names_neither_scale(self, tmp_path):
        f = _peak(tmp_path)
        with h5py.File(f, "r+") as h:
            del h[self.MODE]
            h[self.MODE] = np.bytes_("Fixed")
        # The label says which scale: it is used, and the mode is reported.
        with pytest.warns(ReaderWarning, match="energy mode 'Fixed' names neither"):
            md = PeakH5Reader(f).read().metadata
        assert md.energy_scale == "Binding"
        assert md.vendor_metadata[self.MODE] == "Fixed"  # not adopted, so not lost
        with h5py.File(f, "r+") as h:
            h[self.AXIS].attrs["label"] = np.bytes_("Energy")
        with pytest.raises(ValueError, match="energy mode 'Fixed' names neither"):
            PeakH5Reader(f).read()

    @pytest.mark.parametrize("value", [3, np.array([b"Binding", b"Kinetic"])])
    def test_an_energy_mode_that_is_not_a_text_is_not_an_absent_one(self, tmp_path, value):
        f = _peak(tmp_path)
        with h5py.File(f, "r+") as h:
            del h[self.MODE]
            h[self.MODE] = value
            h[self.AXIS].attrs["label"] = np.bytes_("Energy")
        with pytest.raises(ValueError, match="names neither"):
            PeakH5Reader(f).read()

    @pytest.mark.parametrize("scale", ["Binding", "Kinetic"])
    def test_without_an_energy_mode_the_label_is_used(self, tmp_path, scale, recwarn):
        f = _peak(tmp_path, energy_mode=scale)
        with h5py.File(f, "r+") as h:
            del h[self.MODE]
        data = PeakH5Reader(f).read()
        assert data.metadata.energy_scale == scale
        assert not [w for w in recwarn.list if issubclass(w.category, ReaderWarning)]

    def test_with_neither_the_axis_is_kinetic_and_that_is_reported(self, tmp_path):
        f = _peak(tmp_path)
        with h5py.File(f, "r+") as h:
            del h[self.MODE]
            h[self.AXIS].attrs["label"] = np.bytes_("Energy")
        with pytest.warns(ReaderWarning, match="energy mode not stated"):
            data = PeakH5Reader(f).read()
        assert data.metadata.energy_scale == "Kinetic"
        (record,) = [t for t in data.transforms if t.name == "energy_scale_assumed"]
        assert record.parameters == {"scale": "Kinetic"}

    @pytest.mark.parametrize("unit, factor", [("meV", 1e-3), ("keV", 1e3), ("eV", 1.0)])
    def test_the_axis_is_returned_in_ev(self, tmp_path, unit, factor):
        f = _peak(tmp_path, energy=_energy() / factor)
        with h5py.File(f, "r+") as h:
            h[self.AXIS].attrs["units"] = np.bytes_(unit)
        data = PeakH5Reader(f).read()
        np.testing.assert_allclose(data.energy, _energy(), rtol=1e-12)
        records = [t for t in data.transforms if t.name == "energy_unit_conversion"]
        if unit == "eV":
            assert not records
        else:
            assert records[0].parameters == {"from": unit, "to": "eV", "factor": factor}

    @pytest.mark.parametrize("unit", ["MeV", "nm", "1/cm", "ev"])
    def test_an_energy_unit_that_is_not_known_is_refused(self, tmp_path, unit):
        f = _peak(tmp_path)
        with h5py.File(f, "r+") as h:
            h[self.AXIS].attrs["units"] = np.bytes_(unit)
        with pytest.raises(ValueError, match="energy axis unit"):
            PeakH5Reader(f).read()

    def test_an_axis_without_a_unit_is_taken_as_ev_and_that_is_reported(self, tmp_path):
        f = _peak(tmp_path)
        with h5py.File(f, "r+") as h:
            del h[self.AXIS].attrs["units"]
        with pytest.warns(ReaderWarning, match="states no unit"):
            data = PeakH5Reader(f).read()
        np.testing.assert_allclose(data.energy, _energy(), rtol=0, atol=1e-12)
        (record,) = [t for t in data.transforms if t.name == "energy_unit_assumed"]
        assert record.parameters == {"unit": "eV"}


class TestSettingsInOtherUnits:
    PATHS = {
        "excitation_energy": "instrument/analyser/excitation_source/energy",
        "pass_energy": "acquisition/spectrum_definition/pass_energy",
    }

    @pytest.mark.parametrize("field, value", [("excitation_energy", 1486.7), ("pass_energy", 100.0)])
    def test_a_setting_is_returned_in_ev(self, tmp_path, field, value):
        path = self.PATHS[field]
        f = _peak(tmp_path, **{field: value / 1000.0})
        with h5py.File(f, "r+") as h:
            h[path].attrs["units"] = np.bytes_("keV")
        data = PeakH5Reader(f).read()
        assert getattr(data.metadata, field) == pytest.approx(value)
        (record,) = [t for t in data.transforms if t.name == "energy_unit_conversion"]
        assert record.parameters == {"field": path, "from": "keV", "to": "eV", "factor": 1e3}

    @pytest.mark.parametrize("field", ["excitation_energy", "pass_energy"])
    def test_a_setting_in_an_unknown_unit_is_left_unknown(self, tmp_path, field):
        path = self.PATHS[field]
        f = _peak(tmp_path)
        with h5py.File(f, "r+") as h:
            h[path].attrs["units"] = np.bytes_("nm")
        with pytest.warns(ReaderWarning, match="left unknown"):
            md = PeakH5Reader(f).read().metadata
        assert getattr(md, field) is None
        assert field not in md.field_origins
        assert path in md.vendor_metadata


class TestMetadataDefaults:
    def test_unstated_settings_are_none_not_zero(self, tmp_path):
        f = _peak(tmp_path, excitation_energy=None, pass_energy=None, loop_count=None,
                  start_time=None)
        md = PeakH5Reader(f).read().metadata
        assert md.excitation_energy is None
        assert md.pass_energy is None
        assert md.datetime is None
        assert md.n_sweeps == 1
        assert set(md.field_origins) == {"lens_mode", "n_slices"}

    def test_zero_excitation_energy_is_not_a_fact(self, tmp_path):
        md = PeakH5Reader(_peak(tmp_path, excitation_energy=0.0)).read().metadata
        assert md.excitation_energy is None
        assert "excitation_energy" not in md.field_origins
        assert md.vendor_metadata["instrument/analyser/excitation_source/energy"] == 0.0

    def test_malformed_start_time_warns_and_stays_in_vendor_metadata(self, tmp_path):
        f = _peak(tmp_path, start_time="yesterday")
        with pytest.warns(ReaderWarning, match="start_time"):
            md = PeakH5Reader(f).read().metadata
        assert md.datetime is None
        assert md.vendor_metadata["acquisition/spectrum_log/start_time"] == "yesterday"

    def test_everything_else_is_kept_as_vendor_metadata(self, tmp_path):
        vendor = PeakH5Reader(_peak(tmp_path)).read().metadata.vendor_metadata
        assert vendor["sample/name"] == "synthetic sample"
        assert vendor["user/name"] == "synthetic user"
        assert vendor["instrument/analyser/model"] == "SYNTH"
        assert vendor["acquisition/spectrum_definition/acquisition_mode"] == "Image"
        assert vendor["@vendor"] == "Scienta Omicron"
        assert vendor["acquisition/spectrum/data/y_axis@label"] == "PositionX"
        assert vendor["acquisition/spectrum/data/y_axis@units"] == "mm"
        # Adopted values are not repeated, and the arrays are not copied in.
        assert "acquisition/spectrum_definition/pass_energy" not in vendor
        assert "acquisition/spectrum/data/data" not in vendor
        assert "acquisition/spectrum/data/x_axis" not in vendor

    def test_reader_surface(self, tmp_path):
        reader = PeakH5Reader(_peak(tmp_path))
        assert reader.n_regions == 1
        assert reader.region_names == ["Si 2p"]
        with pytest.raises(IndexError):
            reader.read(1)


class TestImporter:
    def test_import_file_end_to_end(self, tmp_path):
        f = _peak(tmp_path, detector_unit="deg", lens_mode="Angular")
        result = import_file(f, tmp_path / "out", ImportConfig(element="Si2p", compress=False))
        assert result.output_path.name == "Si2p_in_peak.h5"
        assert (result.n_energy, result.n_spectra) == (N_E, N_D)
        assert result.metadata["source_format"] == "scienta_peak_h5"
        assert result.metadata["original_shape"] == [N_D, N_E]
        assert result.metadata["dimension_roles"] == ["emission_angle", "energy"]
        with h5py.File(result.output_path, "r") as h:
            # Toyomacro layout: the energy axis, then one row per spectrum.
            np.testing.assert_allclose(h["specdata"][0], _energy())
            np.testing.assert_allclose(h["xytdata"][0], _detector())
            np.testing.assert_allclose(h["specdata"][1:], _image().T)
            # The detector role is found beside "energy", wherever it sits.
            assert int(np.ravel(h["misc/dim0_is_angle"][()])[0]) == 1
        assert not is_peak_h5(result.output_path)

    def test_position_axis_is_not_marked_as_angle(self, tmp_path):
        result = import_file(_peak(tmp_path), tmp_path / "out",
                             ImportConfig(element="Si2p", compress=False))
        with h5py.File(result.output_path, "r") as h:
            assert int(np.ravel(h["misc/dim0_is_angle"][()])[0]) == 0

    def test_import_folder_does_not_let_one_export_replace_another(self, tmp_path, capsys):
        # One measurement exported twice gives the same output name.
        src = tmp_path / "in"
        src.mkdir()
        _peak(src, name="0314 Si 2p.h5")
        _peak(src, name="0314 Si 2p.hdf5", image=_image() + 1.0)
        results = import_folder(src, tmp_path / "out", ImportConfig(element="Si2p", compress=False))
        assert [r.output_path.name for r in results] == ["Si2p_0314 Si 2p_peak.h5"]
        out = capsys.readouterr().out
        assert "0314 Si 2p.hdf5 FAILED" in out and "already exists" in out
        with h5py.File(results[0].output_path, "r") as h:
            np.testing.assert_allclose(h["specdata"][1:], _image().T)

    def test_ensure_h5_returns_other_hdf5_untouched(self, tmp_path):
        f = _toyomacro_h5(tmp_path)
        before = f.read_bytes()
        assert ensure_h5(f) == [f]
        assert f.read_bytes() == before

    def test_import_folder_takes_peak_files_and_skips_other_hdf5(self, tmp_path, capsys):
        src = tmp_path / "in"
        src.mkdir()
        _peak(src, name="0001 Si 2p.h5")
        _toyomacro_h5(src, name="Si2p_fitted.h5")
        results = import_folder(src, tmp_path / "out", ImportConfig(element="Si2p", compress=False))
        assert [r.output_path.name for r in results] == ["Si2p_0001 Si 2p_peak.h5"]
        assert "FAILED" not in capsys.readouterr().out

    def test_cli_accepts_the_format(self, tmp_path, monkeypatch):
        from toyomacro.cli import main

        f = _peak(tmp_path)
        out = tmp_path / "out"
        monkeypatch.setattr("sys.argv", ["toyomacro", "import", str(f), "-e", "Si2p",
                                         "-o", str(out), "--format", "peak", "--no-compress"])
        with warnings.catch_warnings():
            warnings.simplefilter("error", ReaderWarning)
            main()
        assert (out / "Si2p_in_peak.h5").exists()
