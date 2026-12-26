"""What the importer may replace, and what it may hand out as converted.

A PEAK measurement file shares ``.h5`` with Toyomacro's own files, so it can
stand where an output would go. It is never replaced, by any format, and
neither is a file converted from one. The conversion of a PEAK file replaces
nothing at all and is reused by content. The other formats keep the rules
they had before: a new import replaces the earlier output, and
:func:`ensure_h5` reuses by name and modification time.

Every input carries its own intensity level, so a test can say whose data a
file holds, not only that a file exists.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import warnings
from contextlib import contextmanager

import h5py
import numpy as np
import pytest

import toyomacro.io.compression as compression
from tests._synthetic_files import vamas_iso_block, write_ibw, write_peak_h5, write_vamas_iso
from toyomacro.io.compression import convert_folder
from toyomacro.io.hdf5_cache import HDF5Cache
from toyomacro.io.importer import (
    ImportConfig,
    RegionImportWarning,
    ensure_h5,
    import_file,
    import_folder,
)
from toyomacro.io.readers import create_reader, is_peak_h5
from toyomacro.io.writers.hdf5_writer import HDF5Writer
from toyomacro.io.writers.streaming_writer import StreamingFitparaWriter, StreamingWriterConfig
from toyomacro.voigtfit.h5io import compress_h5_file
from toyomacro.voigtfit.integration import DepthProfilerBridge

N_E, N_D = 16, 3


def _image(level: float) -> np.ndarray:
    return (level + np.arange(N_E)[:, None] + np.zeros((1, N_D))).astype(np.float32)


def _ibw(path, level: float):
    return write_ibw(path, _image(level), "")


def _peak(path, level: float, **kwargs):
    return write_peak_h5(path, _image(level), 100.0 + 0.5 * np.arange(N_E),
                         np.linspace(-1.0, 1.0, N_D), **kwargs)


def _vms(path, level: float):
    block = vamas_iso_block("Si 2p", n_energy=N_E, variables=(("Counts", "d"),),
                            ordinates=[str(level + i) for i in range(N_E)])
    return write_vamas_iso(path, blocks=[block])


def _level(path) -> float:
    """Lowest intensity in an output, plain or compressed: the level of its input."""
    with h5py.File(path, "r") as h:
        spectra = h["specdata_uint16"][()] if "specdata_uint16" in h else h["specdata"][1:]
    return float(np.min(spectra))


def _cfg(compress: bool = False, **kwargs) -> ImportConfig:
    return ImportConfig(element="Si2p", compress=compress, **kwargs)


def _mark_fitted(path) -> None:
    with h5py.File(path, "r+") as h:
        h["fitpara"][0, 0, 0] = 42.125


def _fit_value(path) -> float:
    with h5py.File(path, "r") as h:
        return float(h["fitpara"][0, 0, 0])


def _newer(path, than) -> None:
    os.utime(path, (than.stat().st_mtime + 10,) * 2)


@contextmanager
def _held_open(path, mode):
    """Another process has the file open. A lock may not be enforced everywhere."""
    code = ("import h5py, sys; f = h5py.File(sys.argv[1], sys.argv[2]); "
            "print('open', flush=True); sys.stdin.read()")
    with subprocess.Popen([sys.executable, "-c", code, str(path), mode], text=True,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        assert p.stdout.readline().strip() == "open"
        try:
            yield
        finally:
            p.stdin.close()


def _names(directory) -> list[str]:
    return sorted(p.name for p in directory.iterdir())


class TestOtherFormatsKeepTheirRules:
    @pytest.mark.parametrize("compress", [False, True])
    def test_a_new_import_replaces_the_earlier_output(self, tmp_path, compress):
        src = _ibw(tmp_path / "Si2p.ibw", 100.0)
        first = import_file(src, tmp_path, _cfg(compress)).output_path
        _ibw(src, 900.0)
        again = import_file(src, tmp_path, _cfg(compress)).output_path
        assert again == first
        assert _level(again) == 900.0

    def test_ensure_h5_reuses_until_the_input_is_newer(self, tmp_path):
        src = _ibw(tmp_path / "Si2p.ibw", 100.0)
        (out,) = ensure_h5(src)
        _mark_fitted(out)
        assert ensure_h5(src) == [out]
        assert _fit_value(out) == 42.125
        _ibw(src, 900.0)
        _newer(src, out)
        assert ensure_h5(src) == [out]
        assert _level(out) == 900.0

    def test_a_copy_beside_the_output_is_not_returned_for_it(self, tmp_path):
        src = _ibw(tmp_path / "Si2p.ibw", 100.0)
        (plain,) = ensure_h5(src)
        fitted, packed = tmp_path / "Si2p_voigtfit.h5", tmp_path / "Si2p_compressed.h5"
        for copy in (fitted, packed):
            shutil.copy2(plain, copy)
        compress_h5_file(packed, compression="standard", repack=True)
        for copy in (fitted, packed):
            _newer(copy, plain)
        assert ensure_h5(src) == [plain]

    def test_a_fitted_plain_file_is_returned_not_a_lossy_copy(self, tmp_path):
        src = _ibw(tmp_path / "Si2p.ibw", 100.0)
        (plain,) = ensure_h5(src)
        _mark_fitted(plain)
        assert ensure_h5(src, compress=True) == [plain]
        assert _fit_value(plain) == 42.125

    def test_scan_folder_lists_the_current_input(self, tmp_path):
        src = _ibw(tmp_path / "O1s.ibw", 100.0)
        HDF5Cache().scan_folder(tmp_path, auto_import=True)
        _ibw(src, 900.0)
        _newer(src, tmp_path / "O1s.h5")
        (found,) = HDF5Cache().scan_folder(tmp_path, auto_import=True)
        assert _level(found.path) == 900.0


    def test_an_empty_file_left_by_a_failed_compression_is_replaced(self, tmp_path):
        src, out = _ibw(tmp_path / "Si2p.ibw", 100.0), tmp_path / "out"
        packed = import_file(src, out, _cfg(True)).output_path
        packed.write_bytes(b"")
        _ibw(src, 900.0)
        assert import_file(src, out, _cfg(True)).output_path == packed
        assert _level(packed) == 900.0

    def test_after_an_import_while_the_compressed_copy_was_open(self, tmp_path):
        src, out = _ibw(tmp_path / "Si2p.ibw", 100.0), tmp_path / "out"
        packed = import_file(src, out, _cfg(True)).output_path
        with _held_open(packed, "r"):
            import_file(src, out, _cfg(True))
        _ibw(src, 900.0)
        assert _level(import_file(src, out, _cfg(True)).output_path) == 900.0

    @pytest.mark.parametrize(
        "name", ["Si2p.h5", "Si2p_compressed.h5"], ids=["plain", "compressed"])
    def test_a_folder_at_an_output_name_stops_the_import_first(self, tmp_path, name):
        src, out = _ibw(tmp_path / "Si2p.ibw", 100.0), tmp_path / "out"
        (out / name).mkdir(parents=True)
        if name != "Si2p.h5":
            _mark_fitted(import_file(src, out, _cfg()).output_path)
        with pytest.raises(ValueError, match="cannot be opened as HDF5"):
            import_file(src, out, _cfg(True))
        if name != "Si2p.h5":
            assert _fit_value(out / "Si2p.h5") == 42.125

    @pytest.mark.parametrize("given", ["data", "reader"])
    def test_an_input_that_is_gone_after_it_was_read(self, tmp_path, given):
        src, out = _ibw(tmp_path / "Si2p.ibw", 100.0), tmp_path / "out"
        reader = create_reader(src)
        kwargs = {"reader": reader} if given == "reader" else {"data": reader.read()}
        reader.read()
        first = import_file(src, out, _cfg(), **kwargs).output_path
        src.unlink()
        assert import_file(src, out, _cfg(), **kwargs).output_path == first
        assert _level(first) == 100.0


class TestProtectedFilesAreNotReplaced:
    @pytest.mark.parametrize("name", ["Si2p.h5", "Si2p_compressed.h5"],
                             ids=["plain", "compressed"])
    def test_a_peak_measurement_at_an_output_name(self, tmp_path, name):
        src = _ibw(tmp_path / "Si2p.ibw", 100.0)
        original = _peak(tmp_path / name, 700.0)
        before = original.read_bytes()
        with pytest.raises(ValueError, match="PEAK measurement file"):
            import_file(src, tmp_path, _cfg(compress=True))
        assert original.read_bytes() == before
        assert _names(tmp_path) == sorted(["Si2p.ibw", name])

    @pytest.mark.parametrize("kind", ["symbolic", "hard"])
    @pytest.mark.parametrize("name", ["Si2p.h5", "Si2p_compressed.h5"],
                             ids=["plain", "compressed"])
    def test_a_link_to_a_peak_measurement(self, tmp_path, kind, name):
        original = _peak(tmp_path / "original.h5", 700.0)
        before = original.read_bytes()
        out = tmp_path / "out"
        out.mkdir()
        try:
            if kind == "symbolic":
                (out / name).symlink_to(original)
            else:
                os.link(original, out / name)
        except OSError:
            pytest.skip("this file system has no such links")
        with pytest.raises(ValueError, match="PEAK measurement file"):
            import_file(_ibw(tmp_path / "Si2p.ibw", 100.0), out, _cfg(compress=True))
        assert original.read_bytes() == before

    def test_a_file_that_cannot_be_opened(self, tmp_path):
        src = _ibw(tmp_path / "Si2p.ibw", 100.0)
        (tmp_path / "Si2p.h5").write_bytes(b"in use, or damaged")
        with pytest.raises(ValueError, match="cannot be opened as HDF5"):
            import_file(src, tmp_path, _cfg())
        assert (tmp_path / "Si2p.h5").read_bytes() == b"in use, or damaged"

    def test_the_conversion_of_a_peak_file(self, tmp_path):
        # "Si2p_peak.ibw" would write, and by name find, the output of "Si2p.h5".
        (out,) = ensure_h5(_peak(tmp_path / "Si2p.h5", 700.0))
        _mark_fitted(out)
        other = _ibw(tmp_path / "Si2p_peak.ibw", 100.0)
        _newer(out, other)
        with pytest.raises(ValueError, match="converted from a PEAK file"):
            ensure_h5(other)
        assert (_level(out), _fit_value(out)) == (700.0, 42.125)

    @pytest.mark.parametrize("state", ["gone", "unreadable", "in use"])
    def test_peak_data_whose_file_cannot_be_opened_now(self, tmp_path, state, monkeypatch):
        import toyomacro.io.importer as importer

        out = tmp_path / "out"
        kept = import_file(_ibw(tmp_path / "0001.ibw", 100.0), out, _cfg()).output_path
        _mark_fitted(kept)
        src = _peak(tmp_path / "0001.h5", 300.0)
        data = create_reader(src).read()
        if state == "gone":
            src.unlink()
        elif state == "unreadable":
            src.write_bytes(b"in use, or damaged")
        else:  # as a file locked by another program looks to this one
            monkeypatch.setattr(importer, "is_peak_h5", lambda path: False)
        with pytest.raises(ValueError, match="gone or cannot be opened"):
            import_file(src, out, _cfg(), data=data)
        assert (_level(kept), _fit_value(kept)) == (100.0, 42.125)
        assert _names(out) == [kept.name]

    def test_a_newer_peak_file_is_not_taken_for_an_output(self, tmp_path):
        src = _ibw(tmp_path / "0001.ibw", 100.0)
        original = _peak(tmp_path / "0001.h5", 700.0)
        _newer(original, src)
        (out,) = ensure_h5(src, element="Si2p")
        assert out != original
        assert _level(out) == 100.0


class TestConversionOfAPeakFile:
    @pytest.mark.parametrize("compress", [False, True])
    def test_it_can_stand_beside_its_input(self, tmp_path, compress):
        src = _peak(tmp_path / "Si2p_0001.h5", 100.0)
        before = src.read_bytes()
        (out,) = ensure_h5(src, compress=compress)
        assert out.name == ("Si2p_0001_peak_compressed.h5" if compress else "Si2p_0001_peak.h5")
        assert _level(out) == 100.0
        assert src.read_bytes() == before
        assert ensure_h5(src, compress=compress) == [out]

    def test_reuse_goes_by_content_not_by_time(self, tmp_path):
        src = _peak(tmp_path / "Si2p.h5", 100.0)
        (out,) = ensure_h5(src)
        _mark_fitted(out)
        _newer(src, out)
        assert ensure_h5(src) == [out]
        assert ensure_h5(src, compress=True) == [out]  # as it is, fit results and all
        assert _fit_value(out) == 42.125

    @pytest.mark.parametrize("times", ["equal", "other_newer"])
    @pytest.mark.parametrize("fitted", ["plain", "packed"])
    def test_of_two_forms_the_fitted_one_is_returned(self, tmp_path, fitted, times):
        src = _peak(tmp_path / "Si2p.h5", 100.0)
        packed = import_file(src, tmp_path, _cfg(True)).output_path
        plain = tmp_path / "Si2p_peak.h5"
        assert ensure_h5(src, compress=True) == [packed]  # neither is fitted
        chosen, other = (plain, packed) if fitted == "plain" else (packed, plain)
        with h5py.File(chosen, "r+") as h:
            values = np.full((N_D, 6, 9), np.nan, np.float32)
            values[:, 0, :] = 42.125
            if "fitpara" in h:
                h["fitpara"][...] = values
            else:
                del h["fitpara_compressed"]
                h["fitpara"] = values
        os.utime(chosen, (1e9, 1e9))
        os.utime(other, (1e9, 1e9 if times == "equal" else 1e9 + 10))
        assert ensure_h5(src, compress=True) == [chosen]
        assert ensure_h5(src) == [plain]

    def test_of_two_fitted_forms_the_later_one_is_returned(self, tmp_path):
        src = _peak(tmp_path / "Si2p.h5", 100.0)
        out = import_file(src, tmp_path, _cfg()).output_path
        _mark_fitted(out)
        packed = tmp_path / "Si2p_peak_compressed.h5"
        compression.compress_h5_file_streaming(out, packed)  # takes the fit along
        for later, earlier in ((out, packed), (packed, out)):
            os.utime(earlier, (1e9, 1e9))
            os.utime(later, (1e9 + 10, 1e9 + 10))
            assert ensure_h5(src, compress=True) == [later]
        os.utime(out, (1e9 + 10, 1e9 + 10))
        assert ensure_h5(src, compress=True) == [packed]

    def test_a_changed_input_neither_reuses_nor_replaces(self, tmp_path):
        src = _peak(tmp_path / "Si2p.h5", 100.0)
        (out,) = ensure_h5(src)
        _mark_fitted(out)
        _peak(src, 900.0)
        os.utime(src, (out.stat().st_mtime - 10,) * 2)  # an older time stamp does not help
        with pytest.raises(ValueError, match="already exists"):
            ensure_h5(src)
        assert (_level(out), _fit_value(out)) == (100.0, 42.125)

    def test_a_file_of_the_same_name_from_another_directory(self, tmp_path):
        for d, level in (("a", 100.0), ("b", 900.0)):
            (tmp_path / d).mkdir()
            _peak(tmp_path / d / "Si2p.h5", level)
        (out,) = ensure_h5(tmp_path / "a" / "Si2p.h5", output_dir=tmp_path)
        with pytest.raises(ValueError, match="already exists"):
            ensure_h5(tmp_path / "b" / "Si2p.h5", output_dir=tmp_path)
        assert _level(out) == 100.0

    @pytest.mark.parametrize("compress", [False, True])
    def test_a_second_import_file_is_refused(self, tmp_path, compress):
        src = _peak(tmp_path / "Si2p.h5", 100.0)
        out = import_file(src, tmp_path, _cfg(compress)).output_path
        before = out.read_bytes()
        with pytest.raises(ValueError, match="already exists"):
            import_file(src, tmp_path, _cfg(compress))
        assert out.read_bytes() == before

    def test_any_file_at_the_compressed_name_stops_it_before_writing(self, tmp_path):
        src = _peak(tmp_path / "Si2p.h5", 100.0)
        with h5py.File(tmp_path / "Si2p_peak_compressed.h5", "w") as h:
            h["mine"] = 1.0
        names = _names(tmp_path)
        with pytest.raises(ValueError, match="not replaced"):
            import_file(src, tmp_path, _cfg(compress=True))
        assert _names(tmp_path) == names

    def test_a_dangling_link_is_not_written_through(self, tmp_path):
        src = _peak(tmp_path / "Si2p.h5", 100.0)
        try:
            (tmp_path / "Si2p_peak.h5").symlink_to(tmp_path / "elsewhere.h5")
        except OSError:
            pytest.skip("this file system has no symbolic links")
        with pytest.raises(ValueError, match="already exists"):
            import_file(src, tmp_path, _cfg())
        assert not (tmp_path / "elsewhere.h5").exists()

    @pytest.mark.parametrize("what", ["handed_in", "converted_axis"])
    def test_only_what_ensure_h5_would_make_is_reused(self, tmp_path, what):
        src = _peak(tmp_path / "Si2p.h5", 100.0)
        if what == "handed_in":
            data = create_reader(src).read()
            data.specdata = data.specdata + 5.0
            out = import_file(src, tmp_path, _cfg(), data=data).output_path
        else:
            out = import_file(src, tmp_path, _cfg(energy_scale="KE")).output_path
        before = out.read_bytes()
        with pytest.raises(ValueError, match="already exists"):
            ensure_h5(src)
        assert out.read_bytes() == before

    def test_a_failed_write_leaves_nothing_behind(self, tmp_path, monkeypatch):
        src = _peak(tmp_path / "Si2p.h5", 100.0)

        def fail(*args, **kwargs):
            raise OSError("disk full")

        with monkeypatch.context() as m:
            m.setattr(HDF5Writer, "write_xytdata_batch", fail)
            with pytest.raises(OSError, match="disk full"):
                import_file(src, tmp_path, _cfg(compress=True))
        assert _names(tmp_path) == ["Si2p.h5"]
        assert _level(ensure_h5(src)[0]) == 100.0

    def test_a_failed_compression_leaves_the_plain_file(self, tmp_path, monkeypatch):
        src = _peak(tmp_path / "Si2p.h5", 100.0)

        def fail(*args, **kwargs):
            raise RuntimeError("no codec")

        monkeypatch.setattr(compression, "compress_h5_file_streaming", fail)
        (out,) = ensure_h5(src, compress=True)
        assert _names(tmp_path) == ["Si2p.h5", "Si2p_peak.h5"]
        assert ensure_h5(src, compress=True) == [out]

    def test_an_input_that_changes_meanwhile_is_not_recorded(self, tmp_path, monkeypatch):
        src = _peak(tmp_path / "Si2p.h5", 100.0)
        write = HDF5Writer.write_xytdata_batch

        def and_change(self, *args, **kwargs):
            write(self, *args, **kwargs)
            _peak(src, 900.0)

        with monkeypatch.context() as m:
            m.setattr(HDF5Writer, "write_xytdata_batch", and_change)
            with pytest.raises(ValueError, match="changed while"):
                ensure_h5(src)
        assert _names(tmp_path) == ["Si2p.h5"]
        assert _level(ensure_h5(src)[0]) == 900.0

    def test_a_file_that_appears_after_the_check_is_kept(self, tmp_path, monkeypatch):
        import toyomacro.io.importer as importer

        src = _peak(tmp_path / "Si2p.h5", 100.0)
        check, late = importer._check_output_target, tmp_path / "Si2p_peak.h5"

        def then_appear(*args):
            check(*args)
            if not late.exists():
                with h5py.File(late, "w") as h:
                    h["mine"] = 1.0

        monkeypatch.setattr(importer, "_check_output_target", then_appear)
        with pytest.raises(ValueError, match="already exists"):
            import_file(src, tmp_path, _cfg())
        with h5py.File(late, "r") as h:
            assert "mine" in h


    @pytest.mark.parametrize("fails", [False, True])
    @pytest.mark.parametrize("compress", [False, True])
    def test_its_name_is_taken_from_the_start(self, tmp_path, monkeypatch, compress, fails):
        import toyomacro.io.importer as importer

        src = _peak(tmp_path / "Si2p.h5", 700.0)
        stem = "Si2p_peak_compressed" if compress else "Si2p_peak"
        other = _ibw(tmp_path / f"{stem}.ibw", 100.0)
        writer, refused = importer.HDF5Writer, []

        def meanwhile(*args, **kwargs):
            monkeypatch.setattr(importer, "HDF5Writer", writer)
            with pytest.raises(ValueError, match="cannot be opened as HDF5"):
                import_file(other, tmp_path, _cfg())
            refused.append(True)
            if fails:
                raise OSError("disk full")
            return writer(*args, **kwargs)

        monkeypatch.setattr(importer, "HDF5Writer", meanwhile)
        if fails:
            with pytest.raises(OSError, match="disk full"):
                import_file(src, tmp_path, _cfg(compress))
            assert _names(tmp_path) == sorted([src.name, other.name])
        else:
            assert _level(import_file(src, tmp_path, _cfg(compress)).output_path) == 700.0
        assert refused


class TestFolders:
    def test_exports_of_one_measurement_beside_its_peak_file(self, tmp_path, capsys):
        src, out = tmp_path / "in", tmp_path / "out"
        src.mkdir()
        _peak(src / "0001.h5", 100.0)
        _ibw(src / "0001.ibw", 200.0)
        results = import_folder(src, out, _cfg())
        assert {r.output_path.name: _level(r.output_path) for r in results} == {
            "Si2p_0001_peak.h5": 100.0, "Si2p_0001.h5": 200.0}
        assert "FAILED" not in capsys.readouterr().out

    def test_a_vms_export_too(self, tmp_path):
        _peak(tmp_path / "0001.h5", 100.0)
        (vms,) = ensure_h5(_vms(tmp_path / "0001.vms", 300.0))
        (peak,) = ensure_h5(tmp_path / "0001.h5")
        assert (_level(vms), _level(peak)) == (300.0, 100.0)

    def test_an_hdf5_file_that_cannot_be_opened_is_named(self, tmp_path, capsys):
        _peak(tmp_path / "Si2p.h5", 100.0)
        (tmp_path / "locked.h5").write_bytes(b"in use, or damaged")
        assert len(import_folder(tmp_path, tmp_path / "out", _cfg())) == 1
        assert "locked.h5 SKIPPED: cannot be opened" in capsys.readouterr().out

    def test_convert_leaves_peak_files_out(self, tmp_path, capsys):
        src = tmp_path / "in"
        src.mkdir()
        _peak(src / "0001.h5", 100.0)
        import_file(_ibw(tmp_path / "Si2p.ibw", 200.0), src, _cfg())
        stats = convert_folder(src, tmp_path / "out", verbose=False)
        assert len(stats["files"]) == 1
        assert _names(tmp_path / "out") == ["Si2p.h5"]
        assert "Skipped 0001.h5" in capsys.readouterr().out

    def test_convert_does_not_write_over_a_peak_file_in_the_output_folder(
        self, tmp_path, capsys
    ):
        """`convert A -o B` with a measurement file of the same name in B."""
        src, raw = tmp_path / "conv", tmp_path / "raw"
        src.mkdir()
        raw.mkdir()
        import_file(_ibw(tmp_path / "Si2p.ibw", 200.0), src, _cfg())
        measurement = _peak(raw / "Si2p.h5", 100.0)
        before = (raw / "Si2p.h5").read_bytes()
        stats = convert_folder(src, raw, verbose=False)
        assert (raw / "Si2p.h5").read_bytes() == before
        assert is_peak_h5(raw / "Si2p.h5")
        assert "not written over" in stats["files"][0]["error"]
        out = capsys.readouterr().out
        assert "REFUSED" in out and "Not converted: 1 of 1" in out
        del measurement
        dry = convert_folder(src, raw, dry_run=True, verbose=False)
        assert (dry["files"], dry["refused"]) == ([], ["Si2p.h5"])

    def test_convert_leaves_a_file_it_cannot_open_at_the_output_name(self, tmp_path):
        """A damaged measurement file is not recognisable as one; like the
        importer, convert does not write over what it cannot open."""
        src, raw = tmp_path / "conv", tmp_path / "raw"
        src.mkdir()
        raw.mkdir()
        import_file(_ibw(tmp_path / "Si2p.ibw", 200.0), src, _cfg())
        whole = _peak(tmp_path / "whole.h5", 100.0).read_bytes()
        (raw / "Si2p.h5").write_bytes(whole[: len(whole) // 2])
        before = (raw / "Si2p.h5").read_bytes()
        stats = convert_folder(src, raw, verbose=False)
        assert (raw / "Si2p.h5").read_bytes() == before
        assert "cannot be opened as HDF5" in stats["files"][0]["error"]

    def test_convert_still_replaces_its_own_earlier_output(self, tmp_path):
        src, out = tmp_path / "conv", tmp_path / "out"
        src.mkdir()
        import_file(_ibw(tmp_path / "Si2p.ibw", 200.0), src, _cfg())
        first = convert_folder(src, out, verbose=False)
        second = convert_folder(src, out, verbose=False)
        assert "error" not in first["files"][0] and "error" not in second["files"][0]


def _regions(path, names=("Si 2p", "C 1s", "O 1s")):
    return write_vamas_iso(path, blocks=[
        vamas_iso_block(n, n_energy=N_E, variables=(("Counts", "d"),),
                        ordinates=[str(100.0 * (k + 1) + i) for i in range(N_E)])
        for k, n in enumerate(names)])


class TestARegionWhoseNameIsTaken:
    def test_it_is_named_with_every_call(self, tmp_path):
        original = _peak(tmp_path / "Si2p_0001.h5", 700.0)
        before = original.read_bytes()
        src = _regions(tmp_path / "0001.vms")
        for _ in range(3):
            with pytest.warns(RegionImportWarning, match="region 0 .*PEAK measurement") as rec:
                out = ensure_h5(src)
            assert [p.name for p in out] == ["C1s_0001.h5", "O1s_0001.h5"]
            assert len(rec) == 1
        assert original.read_bytes() == before

    def test_the_warning_says_how_to_get_it(self, tmp_path):
        # Two C 1s regions: without the name override the second would
        # replace the output of the first.
        original = _peak(tmp_path / "C1s_2_0001.h5", 700.0)
        src = _regions(tmp_path / "0001.vms", ("C 1s", "C 1s", "O 1s"))
        with pytest.warns(RegionImportWarning):
            first, _ = ensure_h5(src)
        _mark_fitted(first)
        with pytest.warns(RegionImportWarning) as rec:
            ensure_h5(src)
        call = str(rec[0].message).split("ImportConfig(")[1].split("))")[0]
        original.rename(tmp_path / "elsewhere.h5")
        config = eval(f"ImportConfig({call})")  # noqa: S307 - the text under test
        out = import_file(src, tmp_path, config).output_path
        assert (out.name, _level(out)) == ("C1s_2_0001.h5", 200.0)
        assert (_level(first), _fit_value(first)) == (100.0, 42.125)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RegionImportWarning)
            assert len(ensure_h5(src)) == 3

    def test_a_peak_file_with_no_regions_name_is_no_reason_to_warn(self, tmp_path):
        src = _regions(tmp_path / "0001.vms")
        _peak(tmp_path / "0001.h5", 700.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RegionImportWarning)
            assert len(ensure_h5(src)) == 3
            assert len(ensure_h5(src)) == 3

    def test_an_output_in_use_is_still_returned(self, tmp_path):
        src = _regions(tmp_path / "0001.vms")
        out = sorted(ensure_h5(src))
        with warnings.catch_warnings(), _held_open(out[0], "r+"):
            warnings.simplefilter("error", RegionImportWarning)
            assert ensure_h5(src) == out

    def test_an_input_that_cannot_be_read_any_more(self, tmp_path):
        src = _regions(tmp_path / "0001.vms")
        _peak(tmp_path / "0001.h5", 700.0)
        out, stamp = sorted(ensure_h5(src)), src.stat()
        src.write_bytes(src.read_bytes()[:300])
        os.utime(src, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert ensure_h5(src) == out


class TestARegionWhoseNameMakesNoFileName:
    """As "S: survey" on Windows, where the colon is that of a drive."""

    @pytest.fixture(autouse=True)
    def refuse(self, monkeypatch):
        import toyomacro.io.importer as importer

        path = importer._output_path

        def output_path(element, input_path, output_dir, region, peak):
            if region.startswith("S"):
                raise ValueError("leaves the output directory")
            return path(element, input_path, output_dir, region, peak)

        monkeypatch.setattr(importer, "_output_path", output_path)

    def test_the_other_regions_are_imported(self, tmp_path):
        src = _regions(tmp_path / "0001.vms", ("O 1s", "S: survey", "C 1s"))
        with pytest.warns(RegionImportWarning, match="leaves the output directory") as rec:
            out = ensure_h5(src)
        assert len(rec) == 1
        assert _names(tmp_path) == ["0001.vms", "C1s_0001.h5", "O1s_0001.h5"]
        with warnings.catch_warnings():
            warnings.simplefilter("error", RegionImportWarning)
            assert sorted(ensure_h5(src)) == sorted(out)

    def test_another_region_whose_name_is_taken_is_still_named(self, tmp_path):
        _peak(tmp_path / "C1s_0001.h5", 700.0)
        src = _regions(tmp_path / "0001.vms", ("O 1s", "S: survey", "C 1s"))
        with pytest.warns(RegionImportWarning):
            ensure_h5(src)
        with pytest.warns(RegionImportWarning, match="region 2 .*PEAK measurement"):
            ensure_h5(src)


class TestAFitOfACompressedFileIsTheOnlyOne:
    def test_through_the_bridge(self, tmp_path):
        packed = import_file(_ibw(tmp_path / "Si2p.ibw", 100.5), tmp_path / "out",
                             _cfg(True)).output_path
        fit = tmp_path / "fit.h5"
        DepthProfilerBridge().process_xps_file_streaming(
            str(packed), np.array([8.0]), np.array([1.0]), output_path=str(fit))
        with h5py.File(fit, "r") as h:
            assert [k for k in h if k.startswith("fitpara")] == ["fitpara"]
            assert "misc" in h

    def test_through_the_streaming_writer(self, tmp_path):
        packed = import_file(_ibw(tmp_path / "Si2p.ibw", 100.5), tmp_path / "out",
                             _cfg(True)).output_path
        fit = tmp_path / "fit.h5"
        config = StreamingWriterConfig(str(fit), n_spectra=N_D, n_components=1)
        with StreamingFitparaWriter(config, input_path=str(packed)):
            pass
        with h5py.File(fit, "r") as h:
            assert [k for k in h if k.startswith("fitpara")] == ["fitpara"]
            assert "misc" in h

    @pytest.mark.parametrize("compress_on_close", [False, True])
    def test_in_place_with_the_streaming_writer(self, tmp_path, compress_on_close):
        """The old compressed fit must not stay beside the new one: readers
        take the compressed form first."""
        from toyomacro.io.compression import _encode_fitpara_to_h5, decode_fitpara_from_h5

        path = tmp_path / "fit.h5"
        old = np.full((N_D, 1, 9), 1.0, dtype=np.float32)
        new = np.full((N_D, 1, 9), 5.0, dtype=np.float32)
        with h5py.File(path, "w") as h:
            _encode_fitpara_to_h5(h, old, dataset_name="fitpara_compressed")
        config = StreamingWriterConfig(str(path), n_spectra=N_D, n_components=1,
                                       write_mode="inplace",
                                       compress_on_close=compress_on_close)
        with StreamingFitparaWriter(config) as writer:
            writer.write_batch(0, 0, new)
        with h5py.File(path, "r") as h:
            kept = [k for k in h if k.startswith("fitpara")]
            if compress_on_close:
                assert kept == ["fitpara_compressed"]
                np.testing.assert_allclose(decode_fitpara_from_h5(h), new)
            else:
                assert kept == ["fitpara"]
                np.testing.assert_array_equal(h["fitpara"][()], new)

    def test_in_place_with_the_voigtfit_writer(self, tmp_path):
        from toyomacro.io.compression import _encode_fitpara_to_h5
        from toyomacro.voigtfit import h5io

        path = tmp_path / "fit.h5"
        with h5py.File(path, "w") as h:
            _encode_fitpara_to_h5(h, np.full((N_D, 1, 9), 1.0, dtype=np.float32),
                                  dataset_name="fitpara_compressed")
        config = h5io.StreamingWriterConfig(str(path), n_spectra=N_D, n_components=1,
                                            write_mode="inplace")
        with h5io.StreamingFitparaWriter(config):
            pass
        with h5py.File(path, "r") as h:
            assert [k for k in h if k.startswith("fitpara")] == ["fitpara"]

    def test_a_failed_in_place_fit_keeps_the_earlier_one(self, tmp_path):
        from toyomacro.io.compression import _encode_fitpara_to_h5, decode_fitpara_from_h5

        path = tmp_path / "fit.h5"
        old = np.full((N_D, 1, 9), 1.0, dtype=np.float32)
        with h5py.File(path, "w") as h:
            _encode_fitpara_to_h5(h, old, dataset_name="fitpara_compressed")
        config = StreamingWriterConfig(str(path), n_spectra=N_D, n_components=1,
                                       write_mode="inplace")
        with pytest.raises(RuntimeError), StreamingFitparaWriter(config):
            raise RuntimeError("stopped")
        with h5py.File(path, "r") as h:
            np.testing.assert_allclose(decode_fitpara_from_h5(h), old)
            assert h.attrs["_toyomacro_incomplete"]


class TestIntensitiesThatAreNotCounts:
    """uint16 is for whole numbers; anything else stays float32."""

    @pytest.mark.parametrize("make, name", [(_ibw, "Si2p.ibw"), (_peak, "Si2p.h5")],
                             ids=["ibw", "peak"])
    def test_fractions_survive_compression(self, tmp_path, make, name):
        out = import_file(make(tmp_path / name, 0.25), tmp_path / "out", _cfg(True)).output_path
        assert out.stem.endswith("_compressed")
        with h5py.File(out, "r") as h:
            assert "specdata_uint16" not in h
            np.testing.assert_array_equal(h["specdata"][1:], _image(0.25).T)

    def test_whole_numbers_are_still_packed(self, tmp_path):
        out = import_file(_peak(tmp_path / "Si2p.h5", 12.0), tmp_path, _cfg(True)).output_path
        with h5py.File(out, "r") as h:
            assert "specdata" not in h
            np.testing.assert_array_equal(h["specdata_uint16"][()], _image(12.0).T)

    def test_a_fraction_in_a_later_chunk(self, tmp_path):
        image = _image(12.0)
        image[-1, -1] = 12.7
        plain = import_file(write_ibw(tmp_path / "Si2p.ibw", image, ""), tmp_path, _cfg())
        packed = tmp_path / "packed.h5"
        stats = compression.compress_h5_file_streaming(plain.output_path, packed, chunk_size=1)
        assert stats["specdata"] == {"skipped": True, "reason": "not_integer"}
        with h5py.File(packed, "r") as h:
            assert not [k for k in h if k.startswith("specdata_uint16")]
            np.testing.assert_array_equal(h["specdata"][1:], image.T)

    def test_compression_in_place(self, tmp_path):
        out = import_file(_ibw(tmp_path / "Si2p.ibw", 0.25), tmp_path, _cfg()).output_path
        stats = compress_h5_file(out, compression="full")
        assert stats["specdata"] == {"skipped": True, "reason": "not_integer"}
        assert _level(out) == 0.25


def test_a_conversion_is_not_itself_a_peak_file(tmp_path):
    (out,) = ensure_h5(_peak(tmp_path / "Si2p.h5", 100.0))
    assert not is_peak_h5(out)
    assert ensure_h5(out) == [out]
