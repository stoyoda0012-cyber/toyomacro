"""The importer never replaces a file it did not make from the same input.

An existing output is replaced only by a new import of the same input file
and region. Everything else at an output path is left as it was and the
import fails before writing: an instrument's own HDF5 file, a link to
another file, the output of another input, and a name another input or
region of the same run has taken, also when the names differ only in case
or when one input's plain output meets another's ``_compressed`` copy.

Every input and region carries its own intensity level, so a test can say
whose data a file holds, not only that a file exists.
"""

from __future__ import annotations

import hashlib
import os

import h5py
import numpy as np
import pytest

from tests._synthetic_files import vamas_iso_block, write_ibw, write_vamas_iso
from toyomacro.io.importer import (
    ImportConfig,
    RegionImportWarning,
    ensure_h5,
    import_file,
    import_folder,
)

N_E = 16


def _ibw(path, level: float):
    image = level + np.arange(N_E, dtype=np.float32)[:, None] + np.zeros((1, 3), np.float32)
    return write_ibw(path, image, "")


def _block(name: str, level: float) -> list[str]:
    return vamas_iso_block(name, n_energy=N_E, variables=(("Counts", "d"),),
                           ordinates=[str(level + i) for i in range(N_E)])


def _vms(path, regions: dict[str, float]):
    return write_vamas_iso(path, blocks=[_block(n, lv) for n, lv in regions.items()])


def _level(path) -> float:
    """Lowest intensity in an uncompressed output: the level of its input."""
    with h5py.File(path, "r") as h:
        return float(np.min(h["specdata"][1:]))


def _source(path) -> tuple[str, int]:
    """Recorded input name and region index of an output, plain or compressed."""
    with h5py.File(path, "r") as h:
        assert "specdata" in h or "specdata_uint16" in h
        name = h["misc/source_file"][()]
        return name.decode() if isinstance(name, bytes) else str(name), int(
            h["provenance"].attrs["source_region_index"])


def _is_compressed(path) -> bool:
    with h5py.File(path, "r") as h:
        return "specdata_uint16" in h


def _compressed_name_of(path) -> str:
    return path.stem + "_compressed" + path.suffix


def _sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _names(directory) -> list[str]:
    return sorted(p.name for p in directory.iterdir())


def _folds_case(directory) -> bool:
    (directory / "CaseProbe").write_text("")
    folds = (directory / "caseprobe").exists()
    (directory / "CaseProbe").unlink()
    return folds


def _cfg(compress: bool = False, **kwargs) -> ImportConfig:
    return ImportConfig(element="Si2p", compress=compress, **kwargs)


class TestForeignFilesAreNotReplaced:
    def test_an_instrument_hdf5_at_the_output_name_is_kept(self, tmp_path, capsys):
        src = _ibw(tmp_path / "Si2p.ibw", 100.0)
        other = tmp_path / "Si2p.h5"
        with h5py.File(other, "w") as h:
            h["instrument/counts"] = np.arange(5.0)
        before = {p.name: _sha(p) for p in (src, other)}

        assert import_folder(tmp_path, tmp_path, _cfg()) == []
        assert "Si2p.ibw FAILED" in capsys.readouterr().out
        with pytest.raises(ValueError, match="not a file converted by Toyomacro"):
            import_file(src, tmp_path, _cfg())

        assert {p.name: _sha(p) for p in (src, other)} == before
        assert _names(tmp_path) == ["Si2p.h5", "Si2p.ibw"]

    @pytest.mark.parametrize("kind", ["symlink", "hardlink"])
    def test_a_link_at_the_compressed_name_is_not_written_through(self, tmp_path, kind):
        src = _ibw(tmp_path / "Si2p.ibw", 100.0)
        other = _ibw(tmp_path / "other.ibw", 900.0)
        link = tmp_path / "Si2p_compressed.h5"
        try:
            if kind == "symlink":
                link.symlink_to(other)
            else:
                os.link(other, link)
        except (OSError, NotImplementedError):
            pytest.skip(f"{kind} not available here")
        before = {p.name: _sha(p) for p in (src, other)}

        with pytest.raises(ValueError, match="is a link to another file"):
            import_file(src, tmp_path, _cfg(compress=True))

        assert {p.name: _sha(p) for p in (src, other)} == before
        assert link.is_symlink() if kind == "symlink" else link.stat().st_nlink == 2
        assert link.samefile(other)
        # Stopped before the plain output was started: nothing is half done.
        assert _names(tmp_path) == ["Si2p.ibw", "Si2p_compressed.h5", "other.ibw"]

    @pytest.mark.parametrize("compress", [False, True])
    def test_the_same_input_replaces_its_own_output(self, tmp_path, compress):
        src = _ibw(tmp_path / "Si2p.ibw", 100.0)
        first = import_file(src, tmp_path, _cfg(compress))
        second = import_file(src, tmp_path, _cfg(compress))
        assert second.output_path == first.output_path
        assert _is_compressed(second.output_path) is compress
        assert _level(tmp_path / "Si2p.h5") == 100.0

    def test_a_changed_input_of_the_same_name_does_not_replace_the_output(self, tmp_path):
        src = _ibw(tmp_path / "Si2p.ibw", 100.0)
        import_file(src, tmp_path, _cfg())
        out = tmp_path / "Si2p.h5"
        before = _sha(out)
        _ibw(src, 200.0)
        with pytest.raises(ValueError, match="a different file named 'Si2p.ibw'"):
            import_file(src, tmp_path, _cfg())
        assert _sha(out) == before and _level(out) == 100.0


class TestNamesThatDifferOnlyInCase:
    def test_batch_keeps_the_first_input(self, tmp_path, capsys):
        src = tmp_path / "in"
        src.mkdir()
        _ibw(src / "Si2p_RUN.ibw", 100.0)
        _vms(src / "Si2p_run.vms", {"Si 2p": 900.0})
        out = tmp_path / "out"
        out.mkdir()
        folds = _folds_case(out)

        results = import_folder(src, out, _cfg())
        printed = capsys.readouterr().out
        paths = [r.output_path for r in results]
        assert [p.name.casefold() for p in paths][0] == "si2p_run.h5"
        assert (_source(paths[0]), _level(paths[0])) == (("Si2p_RUN.ibw", 0), 100.0)
        if folds:
            assert len(paths) == 1
            assert "Si2p_run.vms FAILED" in printed and "already written" in printed
            assert _names(out) == ["Si2p_RUN.h5"]
        else:
            assert len(paths) == 2 and not paths[0].samefile(paths[1])
            assert (_source(paths[1]), _level(paths[1])) == (("Si2p_run.vms", 0), 900.0)

    def test_regions_are_numbered_apart(self, tmp_path, recwarn):
        f = _vms(tmp_path / "run.vms", {"Survey": 100.0, "survey": 900.0})
        first, second = ensure_h5(f)
        assert not first.samefile(second)
        assert first.name.casefold() != second.name.casefold()
        assert (_source(first), _level(first)) == (("run.vms", 0), 100.0)
        assert (_source(second), _level(second)) == (("run.vms", 1), 900.0)
        assert not recwarn.list


class TestPlainAndCompressedNamesCrossing:
    def test_batch_keeps_both_files_of_the_first_input(self, tmp_path, capsys):
        src = tmp_path / "in"
        src.mkdir()
        _ibw(src / "A_compressed.ibw", 100.0)
        _ibw(src / "Z_A.ibw", 900.0)
        out = tmp_path / "out"

        results = import_folder(src, out, _cfg(compress=True, region_name_override="Z"))
        printed = capsys.readouterr().out

        # The second input's compressed copy would be "Z_A_compressed.h5",
        # which is the first input's plain output.
        assert [r.output_path.name for r in results] == ["Z_A_compressed_compressed.h5"]
        assert "Z_A.ibw FAILED" in printed and "already written" in printed
        assert _names(out) == ["Z_A_compressed.h5", "Z_A_compressed_compressed.h5"]
        plain, packed = out / "Z_A_compressed.h5", out / "Z_A_compressed_compressed.h5"
        assert (_source(plain), _level(plain)) == (("A_compressed.ibw", 0), 100.0)
        assert not _is_compressed(plain)
        assert _source(packed) == ("A_compressed.ibw", 0) and _is_compressed(packed)

    def test_regions_get_four_separate_files(self, tmp_path, recwarn):
        f = _vms(tmp_path / "compressed.vms", {"Survey": 100.0, "Survey_compressed": 900.0})
        first, second = ensure_h5(f, compress=True)

        outputs = [p for p in tmp_path.iterdir() if p.suffix == ".h5"]
        assert len(outputs) == 4
        assert len({p.name.casefold() for p in outputs}) == 4
        assert _is_compressed(first) and _source(first) == ("compressed.vms", 0)
        assert _is_compressed(second) and _source(second) == ("compressed.vms", 1)
        plain = {_source(p)[1]: _level(p) for p in outputs if not _is_compressed(p)}
        assert plain == {0: 100.0, 1: 900.0}
        assert not recwarn.list


class TestAnotherInputWithTheSameName:
    def test_output_of_one_format_is_not_taken_for_another(self, tmp_path):
        ibw = _ibw(tmp_path / "Si2p.ibw", 100.0)
        vms = _vms(tmp_path / "Si2p.vms", {"Si 2p": 900.0})
        out = import_file(ibw, tmp_path, _cfg()).output_path
        assert out.name == "Si2p.h5"
        newer = max(ibw.stat().st_mtime, vms.stat().st_mtime) + 10
        os.utime(out, (newer, newer))
        before = _sha(out)

        def unchanged() -> bool:
            return (_sha(out), _source(out), _level(out)) == (before, ("Si2p.ibw", 0), 100.0)

        with pytest.raises(ValueError, match="was converted from 'Si2p.ibw'"):
            ensure_h5(vms)
        assert unchanged()
        with pytest.raises(ValueError, match="was converted from 'Si2p.ibw'"):
            import_file(vms, tmp_path, _cfg())
        assert unchanged()
        # Control: the input it was made from still finds it.
        assert ensure_h5(ibw) == [out]
        assert unchanged()


class TestSameNameInAnotherDirectory:
    @pytest.mark.parametrize("compress", [False, True])
    def test_another_measurement_is_neither_reused_nor_replaced(self, tmp_path, compress):
        a, b, out = tmp_path / "a", tmp_path / "b", tmp_path / "out"
        for d in (a, b, out):
            d.mkdir()
        _ibw(a / "Si2p.ibw", 100.0)
        _ibw(b / "Si2p.ibw", 900.0)
        (first,) = ensure_h5(a / "Si2p.ibw", output_dir=out, compress=compress)
        before = {p.name: _sha(p) for p in out.iterdir()}

        with pytest.raises(ValueError, match="a different file named 'Si2p.ibw'"):
            ensure_h5(b / "Si2p.ibw", output_dir=out, compress=compress)
        with pytest.raises(ValueError, match="a different file named 'Si2p.ibw'"):
            import_file(b / "Si2p.ibw", out, _cfg(compress))

        assert {p.name: _sha(p) for p in out.iterdir()} == before
        assert ensure_h5(a / "Si2p.ibw", output_dir=out, compress=compress) == [first]
        # The recorded identifier holds no path.
        with h5py.File(first, "r") as h:
            assert str(tmp_path) not in str(h["misc/source_fingerprint"][()])

    def test_a_moved_copy_of_the_input_still_finds_its_output(self, tmp_path):
        a, b, out = tmp_path / "a", tmp_path / "b", tmp_path / "out"
        for d in (a, b, out):
            d.mkdir()
        _ibw(a / "Si2p.ibw", 100.0)
        (b / "Si2p.ibw").write_bytes((a / "Si2p.ibw").read_bytes())
        (first,) = ensure_h5(a / "Si2p.ibw", output_dir=out)
        assert ensure_h5(b / "Si2p.ibw", output_dir=out) == [first]


class TestFailedConversionKeepsEarlierOutput:
    def _two_files(self, tmp_path):
        src = _ibw(tmp_path / "Si2p.ibw", 100.0)
        import_file(src, tmp_path, _cfg(compress=True))
        plain, packed = tmp_path / "Si2p.h5", tmp_path / "Si2p_compressed.h5"
        return src, plain, packed

    def test_failure_while_writing_spectra(self, tmp_path, monkeypatch):
        src, plain, packed = self._two_files(tmp_path)
        before = {p.name: _sha(p) for p in tmp_path.iterdir()}

        def fail(self, *args, **kwargs):
            raise OSError("disk full")

        monkeypatch.setattr("toyomacro.io.importer.HDF5Writer.write_spectra_batch", fail)
        with pytest.raises(OSError, match="disk full"):
            import_file(src, tmp_path, _cfg(compress=True))

        assert {p.name: _sha(p) for p in tmp_path.iterdir()} == before  # nothing left over
        assert _level(plain) == 100.0
        monkeypatch.undo()
        assert ensure_h5(src, compress=True) == [packed]
        assert ensure_h5(src) == [plain]

    def test_failure_while_compressing(self, tmp_path, monkeypatch):
        src, plain, packed = self._two_files(tmp_path)
        packed_before = _sha(packed)

        def fail(input_path, output_path, **kwargs):
            open(output_path, "wb").write(b"partial")  # as a crash would leave it
            raise OSError("interrupted")

        monkeypatch.setattr("toyomacro.io.compression.compress_h5_file_streaming", fail)
        result = import_file(src, tmp_path, _cfg(compress=True))

        # The plain file is the result, as before; the earlier compressed
        # copy is not damaged and no partial file is left.
        assert result.output_path == plain and not result.compressed
        assert _sha(packed) == packed_before and _is_compressed(packed)
        assert _names(tmp_path) == ["Si2p.h5", "Si2p.ibw", "Si2p_compressed.h5"]
        monkeypatch.undo()
        # The copy that stayed is of the conversion before this one: it is
        # neither handed out as the compressed form of the new plain file
        # nor written over.
        with pytest.raises(ValueError, match="an earlier conversion"):
            ensure_h5(src, compress=True)
        assert _sha(packed) == packed_before
        assert ensure_h5(src) == [plain]


class TestOutputsWithoutAUsableRecord:
    @pytest.mark.parametrize("damage", ["no_provenance", "no_region_index", "fractional_index",
                                        "negative_index", "no_fingerprint", "no_form",
                                        "unknown_form", "no_conversion", "no_count"])
    def test_such_an_output_is_neither_reused_nor_replaced(self, tmp_path, damage):
        src = _ibw(tmp_path / "Si2p.ibw", 100.0)
        (out,) = ensure_h5(src)
        with h5py.File(out, "a") as h:
            if damage == "no_provenance":
                del h["provenance"]
            elif damage == "no_region_index":
                del h["provenance"].attrs["source_region_index"]
            elif damage == "fractional_index":
                h["provenance"].attrs["source_region_index"] = 0.75
            elif damage == "negative_index":
                h["provenance"].attrs["source_region_index"] = np.int64(-1)
            elif damage == "no_form":
                del h["provenance"].attrs["output_form"]
            elif damage == "unknown_form":
                h["provenance"].attrs["output_form"] = "other"
            elif damage == "no_conversion":
                del h["provenance"].attrs["conversion_id"]
            elif damage == "no_count":
                del h["misc/source_n_regions"]
            else:
                del h["misc/source_fingerprint"]
        before = _sha(out)

        with pytest.raises(ValueError, match="already exists"):
            ensure_h5(src)
        with pytest.raises(ValueError, match="already exists"):
            import_file(src, tmp_path, _cfg())
        assert _sha(out) == before and _names(tmp_path) == ["Si2p.h5", "Si2p.ibw"]


class TestCacheCoversTheRequest:
    def test_a_missing_region_is_converted_not_skipped(self, tmp_path, recwarn):
        f = _vms(tmp_path / "run.vms", {"Survey": 100.0, "Wide": 900.0})
        # Only region 1 has been converted so far.
        import_file(f, tmp_path, ImportConfig(element="Wide", compress=False, region_index=1))

        paths = ensure_h5(f)

        assert len(paths) == 2 and not paths[0].samefile(paths[1])
        assert [(_source(p)[1], _level(p)) for p in paths] == [(0, 100.0), (1, 900.0)]
        assert not recwarn.list

    def test_the_form_asked_for_is_the_form_returned(self, tmp_path):
        f = _vms(tmp_path / "compressed.vms", {"Survey": 100.0, "Survey_compressed": 900.0})
        packed = ensure_h5(f, compress=True)
        assert len(packed) == 2 and all(_is_compressed(p) for p in packed)
        # The same call again returns the same two files, not the four on disk.
        assert ensure_h5(f, compress=True) == packed
        plain = ensure_h5(f)
        assert len(plain) == 2 and not any(_is_compressed(p) for p in plain)
        assert [_source(p)[1] for p in plain] == [0, 1]
        assert [_level(p) for p in plain] == [100.0, 900.0]


class TestInputsThatDifferOnlyInTheMiddle:
    """Two measurements with the same settings share size, header and trailer."""

    @pytest.mark.parametrize("compress", [False, True])
    def test_one_changed_value_is_another_input(self, tmp_path, compress):
        a, b, out = tmp_path / "a", tmp_path / "b", tmp_path / "out"
        for d in (a, b, out):
            d.mkdir()
        image = np.full((N_E, 40960), 100.0, np.float32)
        write_ibw(a / "Si2p.ibw", image, "")
        image[N_E // 2, 20480] = 900.0
        write_ibw(b / "Si2p.ibw", image, "")
        raw_a, raw_b = (a / "Si2p.ibw").read_bytes(), (b / "Si2p.ibw").read_bytes()
        mib = 1 << 20
        assert len(raw_a) == len(raw_b) > 2 * mib and raw_a != raw_b
        assert raw_a[:mib] == raw_b[:mib] and raw_a[-mib:] == raw_b[-mib:]

        ensure_h5(a / "Si2p.ibw", output_dir=out, compress=compress)
        before = {p.name: _sha(p) for p in out.iterdir()}
        with pytest.raises(ValueError, match="a different file named 'Si2p.ibw'"):
            ensure_h5(b / "Si2p.ibw", output_dir=out, compress=compress)
        with pytest.raises(ValueError, match="a different file named 'Si2p.ibw'"):
            import_file(b / "Si2p.ibw", out, _cfg(compress))
        assert {p.name: _sha(p) for p in out.iterdir()} == before


class TestPublishingIsAllOrNone:
    def test_a_failed_second_rename_gives_back_the_first(self, tmp_path, monkeypatch):
        src = _ibw(tmp_path / "Si2p.ibw", 100.0)
        import_file(src, tmp_path, _cfg(compress=True, max_components=6))
        before = {p.name: _sha(p) for p in tmp_path.iterdir()}
        real, calls = os.replace, []

        def replace(a, b):
            calls.append(b)
            if len(calls) == 2:
                raise OSError("no space left")
            return real(a, b)

        monkeypatch.setattr("toyomacro.io.importer.os.replace", replace)
        with pytest.raises(OSError, match="no space left"):
            import_file(src, tmp_path, _cfg(compress=True, max_components=3))
        monkeypatch.undo()

        # Both earlier files are back, byte for byte, and nothing else is left.
        assert {p.name: _sha(p) for p in tmp_path.iterdir()} == before
        for name in ("Si2p.h5", "Si2p_compressed.h5"):
            with h5py.File(tmp_path / name, "r") as h:
                assert int(np.ravel(h["misc/maxcomp"][()])[0]) == 6
            assert os.stat(tmp_path / name).st_nlink == 1

    def test_a_first_output_that_fails_to_publish_leaves_nothing(self, tmp_path, monkeypatch):
        src = _ibw(tmp_path / "Si2p.ibw", 100.0)
        real, calls = os.replace, []

        def replace(a, b):
            calls.append(b)
            if len(calls) == 2:
                raise OSError("no space left")
            return real(a, b)

        monkeypatch.setattr("toyomacro.io.importer.os.replace", replace)
        with pytest.raises(OSError):
            import_file(src, tmp_path, _cfg(compress=True))
        assert _names(tmp_path) == ["Si2p.ibw"]


class TestEarlierResultsSurviveACompletion:
    def test_a_region_already_converted_is_not_made_again(self, tmp_path, recwarn):
        f = _vms(tmp_path / "run.vms", {"Survey": 100.0, "Wide": 900.0})
        done = import_file(
            f, tmp_path, ImportConfig(element="Wide", compress=False, region_index=1)
        ).output_path
        with h5py.File(done, "a") as h:  # a fit result saved since
            h["fitpara"][0, 0, 0] = 42.125
        kept = _sha(done)

        paths = ensure_h5(f)

        assert [_source(p)[1] for p in paths] == [0, 1] and paths[1] == done
        assert _sha(done) == kept
        with h5py.File(done, "r") as h:
            assert float(h["fitpara"][0, 0, 0]) == 42.125
        assert _level(paths[0]) == 100.0 and not recwarn.list
        assert ensure_h5(f) == paths


class TestTheFormIsRecorded:
    def test_spectra_too_large_for_16_bits(self, tmp_path):
        # Such spectra stay in ``specdata`` in the compressed copy too.
        src = _ibw(tmp_path / "Si2p.ibw", 70000.0)
        (packed,) = ensure_h5(src, compress=True)
        assert packed.name == "Si2p_compressed.h5"
        stamp = {p.name: (_sha(p), p.stat().st_mtime_ns) for p in tmp_path.iterdir()}

        assert ensure_h5(src, compress=True) == [packed]
        (plain,) = ensure_h5(src)
        assert plain.name == "Si2p.h5"
        assert {p.name: (_sha(p), p.stat().st_mtime_ns) for p in tmp_path.iterdir()} == stamp

    @pytest.mark.parametrize("compress", [False, True])
    def test_a_file_at_the_other_forms_name_is_not_replaced(self, tmp_path, compress):
        src = _ibw(tmp_path / "Si2p.ibw", 100.0)
        import_file(src, tmp_path, _cfg(compress=True))
        plain, packed = tmp_path / "Si2p.h5", tmp_path / "Si2p_compressed.h5"
        victim = packed if compress else plain
        other = plain if compress else packed
        victim.write_bytes(other.read_bytes())  # the wrong form under this name
        before = _sha(victim)
        with pytest.raises(ValueError, match="already exists"):
            import_file(src, tmp_path, _cfg(compress=True))
        assert _sha(victim) == before


class TestTheRegionCountIsChecked:
    def test_a_count_smaller_than_the_input_holds_is_not_believed(self, tmp_path):
        f = _vms(tmp_path / "run.vms", {"Survey": 100.0, "Wide": 900.0})
        first = import_file(
            f, tmp_path, ImportConfig(element="Survey", compress=False, region_index=0)
        ).output_path
        with h5py.File(first, "a") as h:
            h["misc/source_n_regions"][...] = 1
        before = _sha(first)

        with pytest.warns(RegionImportWarning, match="region 0"):
            paths = ensure_h5(f)

        # The file is neither taken as the whole conversion nor replaced.
        assert first not in paths and _sha(first) == before
        assert [(_source(p)[1], _level(p)) for p in paths] == [(1, 900.0)]

    def test_an_output_without_a_count_is_not_replaced(self, tmp_path):
        src = _ibw(tmp_path / "Si2p.ibw", 100.0)
        (out,) = ensure_h5(src)
        with h5py.File(out, "a") as h:
            del h["misc/source_n_regions"]
        before = _sha(out)
        with pytest.raises(ValueError, match="already exists"):
            ensure_h5(src)
        with pytest.raises(ValueError, match="already exists"):
            import_file(src, tmp_path, _cfg())
        assert _sha(out) == before


class TestCompressedCopyOfAConvertedFile:
    """Asking for the compressed form later must not import the plain file again."""

    def _fitted(self, tmp_path):
        src = _ibw(tmp_path / "Si2p.ibw", 100.0)
        (plain,) = ensure_h5(src)
        with h5py.File(plain, "a") as h:  # a fit result saved since
            h["fitpara"][0, 0, 0] = 42.125
        return src, plain, _sha(plain)

    def test_the_plain_file_and_its_fit_results_are_kept(self, tmp_path):
        from toyomacro.io.compression import decode_fitpara_from_h5

        src, plain, kept = self._fitted(tmp_path)
        (packed,) = ensure_h5(src, compress=True)

        assert packed.name == "Si2p_compressed.h5" and _is_compressed(packed)
        assert _sha(plain) == kept
        with h5py.File(packed, "r") as h:  # the copy carries the fit too
            assert decode_fitpara_from_h5(h)[0, 0, 0] == pytest.approx(42.125, abs=0.01)
        assert ensure_h5(src, compress=True) == [packed]
        assert ensure_h5(src) == [plain] and _sha(plain) == kept

    def test_also_when_the_compression_fails(self, tmp_path, monkeypatch):
        src, plain, kept = self._fitted(tmp_path)

        def fail(input_path, output_path, **kwargs):
            open(output_path, "wb").write(b"partial")
            raise OSError("interrupted")

        monkeypatch.setattr("toyomacro.io.compression.compress_h5_file_streaming", fail)
        assert ensure_h5(src, compress=True) == [plain]
        assert _sha(plain) == kept and _names(tmp_path) == ["Si2p.h5", "Si2p.ibw"]

    def test_each_region_of_a_file(self, tmp_path, recwarn):
        f = _vms(tmp_path / "run.vms", {"Survey": 100.0, "Wide": 900.0})
        plain = ensure_h5(f)
        with h5py.File(plain[1], "a") as h:
            h["fitpara"][0, 0, 0] = 42.125
        kept = [_sha(p) for p in plain]

        packed = ensure_h5(f, compress=True)

        assert [_sha(p) for p in plain] == kept and not recwarn.list
        assert [p.name for p in packed] == [p.stem + "_compressed.h5" for p in plain]
        assert [_source(p)[1] for p in packed] == [0, 1]
        assert ensure_h5(f, compress=True) == packed and ensure_h5(f) == plain

    def test_any_caller_of_the_compression_marks_the_copy(self, tmp_path):
        from toyomacro.io.compression import compress_h5_file_streaming

        src = _ibw(tmp_path / "Si2p.ibw", 100.0)
        (plain,) = ensure_h5(src)
        other = tmp_path / "elsewhere"
        other.mkdir()
        compress_h5_file_streaming(plain, other / plain.name)  # as `toyomacro convert` does

        with h5py.File(other / plain.name, "r") as h:
            assert h["provenance"].attrs["output_form"] == "compressed"
        # It is not handed out as the plain file of the input.
        (made,) = ensure_h5(src, output_dir=other / "new")
        assert not _is_compressed(made)
        with pytest.raises(ValueError, match="is the compressed copy"):
            ensure_h5(src, output_dir=other)


class TestRegionsBehindASkippedBlock:
    """A VAMAS reader numbers what it returns; the file numbers every block."""

    @pytest.mark.parametrize("compress", [False, True])
    def test_a_second_call_returns_the_same_regions(self, tmp_path, compress):
        f = write_vamas_iso(tmp_path / "run.vms", blocks=[
            vamas_iso_block("Auger", n_energy=N_E, technique="AES diff"),
            _block("B", 100.0), _block("C", 900.0)])

        with pytest.warns(UserWarning):
            first = ensure_h5(f, compress=compress)
        assert [_source(p)[1] for p in first] == [1, 2]
        stamp = {p.name: _sha(p) for p in tmp_path.iterdir()}
        with pytest.warns(UserWarning):
            second = ensure_h5(f, compress=compress)

        assert second == first and len(set(first)) == 2
        assert {p.name: _sha(p) for p in tmp_path.iterdir()} == stamp
        if not compress:
            assert [_level(p) for p in second] == [100.0, 900.0]


class TestACopyThatCannotBePutBackIsKept:
    def test_renames_that_keep_failing(self, tmp_path, monkeypatch):
        src = _ibw(tmp_path / "Si2p.ibw", 100.0)
        import_file(src, tmp_path, _cfg(compress=True, max_components=6))
        real, calls = os.replace, []

        def replace(a, b):
            calls.append(b)
            if len(calls) >= 2:
                raise OSError("device gone")
            return real(a, b)

        monkeypatch.setattr("toyomacro.io.importer.os.replace", replace)
        with pytest.raises(OSError, match="could not be put back.*Si2p.h5.*kept as") as error:
            import_file(src, tmp_path, _cfg(compress=True, max_components=3))
        monkeypatch.undo()

        # The earlier plain file is still there, under the name the error gives.
        (copy,) = [p for p in tmp_path.iterdir() if p.name.startswith(".")]
        assert copy.name in str(error.value)
        with h5py.File(copy, "r") as h:
            assert int(np.ravel(h["misc/maxcomp"][()])[0]) == 6
        with h5py.File(tmp_path / "Si2p_compressed.h5", "r") as h:
            assert int(np.ravel(h["misc/maxcomp"][()])[0]) == 6


class TestImportsFromDataHandedIn:
    def _data(self, src):
        from toyomacro.io.readers.base_reader import create_reader

        return create_reader(src).read(0)

    def test_such_an_output_is_replaced_only_by_another(self, tmp_path):
        src = _ibw(tmp_path / "Si2p.ibw", 100.0)
        out = import_file(src, tmp_path, _cfg(), data=self._data(src)).output_path
        assert import_file(src, tmp_path, _cfg(), data=self._data(src)).output_path == out
        before = _sha(out)

        with pytest.raises(ValueError, match="no region count"):
            import_file(src, tmp_path, _cfg())
        with pytest.raises(ValueError, match="no region count"):
            ensure_h5(src)  # nor is it taken for the conversion of the file
        assert _sha(out) == before

    def test_it_does_not_replace_an_output_that_lost_its_count(self, tmp_path):
        src = _ibw(tmp_path / "Si2p.ibw", 100.0)
        (out,) = ensure_h5(src)
        with h5py.File(out, "a") as h:
            h["fitpara"][0, 0, 0] = 42.125
            del h["misc/source_n_regions"]
        before = _sha(out)
        with pytest.raises(ValueError, match="already exists"):
            import_file(src, tmp_path, _cfg(), data=self._data(src))
        assert _sha(out) == before

    def test_nor_the_output_of_an_import_through_a_reader(self, tmp_path):
        src = _ibw(tmp_path / "Si2p.ibw", 100.0)
        (out,) = ensure_h5(src)
        before = _sha(out)
        with pytest.raises(ValueError, match="no region count"):
            import_file(src, tmp_path, _cfg(), data=self._data(src))
        assert _sha(out) == before

    @pytest.mark.parametrize("compress", [False, True])
    def test_with_a_reader_too_it_is_not_made_again_by_ensure_h5(self, tmp_path, compress):
        from toyomacro.io.readers.base_reader import create_reader

        src = _ibw(tmp_path / "Si2p.ibw", 100.0)
        reader = create_reader(src)
        out = import_file(src, tmp_path, _cfg(), reader=reader, data=reader.read(0)).output_path
        with h5py.File(out, "a") as h:  # a fit result saved since
            h["fitpara"][0, 0, 0] = 42.125
        before = _sha(out)

        # Which region of the reader the data is was not checked, so the
        # file is not the conversion of a region, and is not written over.
        with pytest.raises(ValueError, match="no region count"):
            ensure_h5(src, compress=compress)
        with pytest.raises(ValueError, match="no region count"):
            import_file(src, tmp_path, _cfg(compress), reader=reader)

        assert _sha(out) == before and _names(tmp_path) == ["Si2p.h5", "Si2p.ibw"]
        # Control: the same kind of import still replaces its own output.
        again = import_file(src, tmp_path, _cfg(), reader=reader, data=reader.read(0))
        assert again.output_path == out and again.n_regions == 1


class TestAnInstrumentFileIsNeverAConvertedFile:
    def test_also_when_it_carries_the_record_of_one(self, tmp_path):
        src = _ibw(tmp_path / "Si2p.ibw", 100.0)
        (out,) = ensure_h5(src)
        with h5py.File(out, "a") as h:  # the marks of a PEAK spectrum file
            h.attrs["vendor"] = np.bytes_("Scienta Omicron")
            h.attrs["type"] = np.bytes_("Spectrum")
            h["acquisition/spectrum/data/data"] = np.zeros((3, N_E), np.float32)
        before = _sha(out)

        with pytest.raises(ValueError, match="PEAK measurement file"):
            ensure_h5(src)
        assert _sha(out) == before and _names(tmp_path) == ["Si2p.h5", "Si2p.ibw"]


class TestOutputsOfAnEarlierRevision:
    """Before data handed in was told apart, a reader passed with it gave a count."""

    @pytest.mark.parametrize("path", ["ensure", "ensure_compressed", "import_file"])
    def test_a_count_without_a_reader_index_is_not_replaced(self, tmp_path, path):
        from toyomacro.io.readers.base_reader import create_reader

        src = _ibw(tmp_path / "Si2p.ibw", 100.0)
        reader = create_reader(src)
        out = import_file(src, tmp_path, _cfg(), reader=reader, data=reader.read(0)).output_path
        with h5py.File(out, "a") as h:
            h["misc/source_n_regions"][...] = 1  # as that revision recorded it
            assert "reader_region_index" not in h["provenance"].attrs
            h["fitpara"][0, 0, 0] = 42.125
        before = _sha(out)

        with pytest.raises(ValueError, match="does not record which region of the reader"):
            if path == "import_file":
                import_file(src, tmp_path, _cfg(), reader=reader)
            else:
                ensure_h5(src, compress=path == "ensure_compressed")

        assert _sha(out) == before and _names(tmp_path) == ["Si2p.h5", "Si2p.ibw"]
        # Nor is it the output of an import from data handed in.
        with pytest.raises(ValueError, match="already exists"):
            import_file(src, tmp_path, _cfg(), data=reader.read(0))
        assert _sha(out) == before


class TestACompressedCopyOfAnotherConversionBesideTheValidOne:
    def test_the_valid_copy_is_returned_as_it_is(self, tmp_path):
        from toyomacro.io.compression import decode_fitpara_from_h5

        src = _ibw(tmp_path / "Si2p.ibw", 100.0)
        (plain,) = ensure_h5(src)
        with h5py.File(plain, "a") as h:
            h["fitpara"][0, 0, 0] = 42.125
        (packed,) = ensure_h5(src, compress=True)
        with h5py.File(plain, "a") as h:  # the plain file alone goes on
            h["fitpara"][0, 0, 0] = 7.5
        kept = {p.name: _sha(p) for p in (plain, packed)}
        # A compressed copy of the same input from another conversion, newer.
        elsewhere = tmp_path / "elsewhere"
        (other,) = ensure_h5(src, compress=True, output_dir=elsewhere)
        stray = tmp_path / "stray.h5"
        stray.write_bytes(other.read_bytes())
        later = max(p.stat().st_mtime for p in tmp_path.iterdir()) + 10
        os.utime(stray, (later, later))

        assert ensure_h5(src, compress=True) == [packed]

        assert {p.name: _sha(p) for p in (plain, packed)} == kept
        with h5py.File(packed, "r") as h:
            assert decode_fitpara_from_h5(h)[0, 0, 0] == pytest.approx(42.125, abs=0.01)
        assert ensure_h5(src) == [plain]


class TestTheInputsTimestampIsNotItsIdentity:
    """A copied, restored or touched input is the same input: its content says so."""

    def _later(self, src):
        src.write_bytes(src.read_bytes())  # the same bytes, written again
        later = max(p.stat().st_mtime for p in src.parent.iterdir()) + 10
        os.utime(src, (later, later))

    def _fit(self, packed) -> float:
        from toyomacro.io.compression import decode_fitpara_from_h5

        with h5py.File(packed, "r") as h:
            return float(decode_fitpara_from_h5(h)[0, 0, 0])

    def test_a_fitted_plain_file_outlives_a_newer_input(self, tmp_path):
        src = _ibw(tmp_path / "Si2p.ibw", 100.0)
        (plain,) = ensure_h5(src)
        with h5py.File(plain, "a") as h:
            h["fitpara"][0, 0, 0] = 42.125
        kept = _sha(plain)
        self._later(src)

        assert ensure_h5(src) == [plain] and _sha(plain) == kept
        (packed,) = ensure_h5(src, compress=True)
        assert _sha(plain) == kept and _is_compressed(packed)
        assert self._fit(packed) == pytest.approx(42.125, abs=0.01)

    def test_a_copy_of_an_earlier_conversion_stays_refused(self, tmp_path):
        src = _ibw(tmp_path / "Si2p.ibw", 100.0)
        (plain,) = ensure_h5(src)
        with h5py.File(plain, "a") as h:
            h["fitpara"][0, 0, 0] = 42.125
        (packed,) = ensure_h5(src, compress=True)
        import_file(src, tmp_path, _cfg())  # the plain file alone, again
        kept = _sha(packed)
        with pytest.raises(ValueError, match="an earlier conversion"):
            ensure_h5(src, compress=True)
        self._later(src)

        with pytest.raises(ValueError, match="an earlier conversion"):
            ensure_h5(src, compress=True)
        assert _sha(packed) == kept
        assert self._fit(packed) == pytest.approx(42.125, abs=0.01)


class TestCompressedNamesOfRegionsConvertedEarlier:
    def test_a_copy_does_not_take_another_regions_name(self, tmp_path, recwarn):
        # The compressed copy of "Survey" would be named as the plain file
        # of "Survey_compressed" is.
        f = _vms(tmp_path / "compressed.vms", {"Survey": 100.0, "Survey_compressed": 900.0})
        plain = ensure_h5(f)
        assert _compressed_name_of(plain[0]) == plain[1].name
        kept = [_sha(p) for p in plain]

        packed = ensure_h5(f, compress=True)

        assert not recwarn.list
        assert len(packed) == 2 and all(_is_compressed(p) for p in packed)
        assert [_source(p)[1] for p in packed] == [0, 1]
        assert [_sha(p) for p in plain] == kept
        outputs = [p for p in tmp_path.iterdir() if p.suffix == ".h5"]
        assert len(outputs) == 4 and len({p.name.casefold() for p in outputs}) == 4
        assert all(p.name.endswith("_compressed.h5") for p in packed)
        assert ensure_h5(f, compress=True) == packed and ensure_h5(f) == plain
        assert [_sha(p) for p in plain] == kept
