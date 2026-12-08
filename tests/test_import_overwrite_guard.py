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
        _ibw(src, 200.0)
        second = import_file(src, tmp_path, _cfg(compress))
        assert second.output_path == first.output_path
        assert _is_compressed(second.output_path) is compress
        assert _level(tmp_path / "Si2p.h5") == 200.0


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
