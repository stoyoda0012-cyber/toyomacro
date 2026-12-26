"""Bundled binding energies against the primary sources they rest on.

The table follows the LBNL X-ray Data Booklet (Table 1-1), whose metal
values marked with a dagger come from Fuggle & Martensson, J. Electron
Spectrosc. Relat. Phenom. 21, 275 (1980), doi:10.1016/0368-2048(80)85056-0.
Where the Booklet and its source disagree, the source wins.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from toyomacro.data import BindingEnergy

TABLE = Path(__file__).parents[1] / "src" / "toyomacro" / "data" / "_cache" / "binding_energy.json"


def test_co_3p_is_unresolved_as_fuggle_and_martensson_print_it():
    """Fuggle & Martensson 1980, Table 2: Co 3p is one unresolved level,
    58.8 eV (instrument A) and 59.0 eV (instrument D), printed between the
    3p1/2 and 3p3/2 columns as for Mn (47.2, 47.2) and Fe (52.8, 52.6). The
    Booklet lists Mn and Fe under both columns with one value, but Co as
    58.9 / 59.9: a misprint of 58.9, which put 3p3/2 above 3p1/2. Bearden &
    Burr 1967 (Rev. Mod. Phys. 39, 125, Table I) also give one Co M_II,III
    level, 59.5 +/- 0.3 eV. The table stores integer eV: 59 for both.
    """
    assert BindingEnergy.lookup("Co", "3p1/2") == 59.0
    assert BindingEnergy.lookup("Co", "3p3/2") == 59.0
    assert BindingEnergy.lookup("Co", "3p") == 59.0
    # The resolved neighbours keep their order (same source, same table)
    assert BindingEnergy.lookup("Ni", "3p1/2") == 68.0 and BindingEnergy.lookup("Ni", "3p3/2") == 66.0
    assert BindingEnergy.lookup("Cu", "3p1/2") == 77.0 and BindingEnergy.lookup("Cu", "3p3/2") == 75.0


def test_no_spin_orbit_pair_is_stored_inverted():
    """Over the whole table, the j = l - 1/2 member is never less bound
    than the j = l + 1/2 member. Equal values are stored for unresolved
    pairs, and for the pairs of Md-Lr, which the table stores collapsed."""
    elements = json.loads(TABLE.read_text(encoding="utf-8"))["elements"]
    inverted = []
    for el, v in elements.items():
        o = v["orbitals"]
        for n in "1234567":
            for l, (lo, hi) in {"p": ("1/2", "3/2"), "d": ("3/2", "5/2"),
                                "f": ("5/2", "7/2")}.items():
                a, b = o.get(f"{n}{l}{lo}"), o.get(f"{n}{l}{hi}")
                if a is not None and b is not None and a < b:
                    inverted.append(f"{el} {n}{l}: {a} < {b}")
    assert inverted == []
    assert all(re.fullmatch(r"\d[spdf](\d/2)?", k)
               for v in elements.values() for k in v["orbitals"])


CACHE = TABLE.parent
_PAIRS = {"p": ("1/2", "3/2"), "d": ("3/2", "5/2"), "f": ("5/2", "7/2")}
NP_FM = ("Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm")


def _printed():
    """Binding energies as the 2018 and 2019 Trzhaskovskaya tables print them."""
    out = {}
    for name, fname in (("trzh2018", "trzh2018_haxpes.json"), ("trzh2019", "trzh2019_inner.json")):
        data = json.loads((CACHE / fname).read_text(encoding="utf-8"))["data"]
        for el, lines in data.items():
            for label, rec in lines.items():
                assert (el, label) not in out
                out[(el, label)] = (rec["binding_energy"], name)
    return out


def _doublets(orbitals):
    for nl in sorted({k[:2] for k in orbitals if re.fullmatch(r"\d[pdf]\d/2", k)}):
        lo, hi = (nl + j for j in _PAIRS[nl[1]])
        if lo in orbitals and hi in orbitals:
            yield nl, lo, hi


def test_np_fm_doublets_hold_the_values_the_papers_print():
    """Trzhaskovskaya & Yarzhemsky, ADNDT 119, 99 (2018) and 129-130, 101280
    (2019): every member of every p, d, f doublet of Np-Fm is the printed
    binding energy, and the element's ``sources`` entry names the table.
    Nothing else carries a ``sources`` entry."""
    elements = json.loads(TABLE.read_text(encoding="utf-8"))["elements"]
    printed = _printed()
    n = 0
    for el in NP_FM:
        orbitals, sources = elements[el]["orbitals"], elements[el]["sources"]
        labels = [lab for _, lo, hi in _doublets(orbitals) for lab in (lo, hi)]
        assert sorted(sources) == sorted(labels)
        for lab in labels:
            assert (orbitals[lab], sources[lab]) == printed[(el, lab)]
            n += 1
    assert n == 96
    assert [el for el, v in elements.items() if "sources" in v] == list(NP_FM)
    # as printed (2018, Z = 93; 2019 for the 4p1/2 of Bk-Fm, above 1.5 keV)
    assert BindingEnergy.lookup("Np", "4f7/2") == 403.4
    assert BindingEnergy.lookup("Np", "4f5/2") == 414.3
    assert BindingEnergy.lookup("Np", "4p") == 1086.0
    assert BindingEnergy.lookup("Np", "4p1/2") == 1327.7
    assert BindingEnergy.lookup("Fm", "4p1/2") == 1743.0
    assert elements["Fm"]["sources"]["4p1/2"] == "trzh2019"
    assert round(BindingEnergy.get_spin_orbit_split("Np", "4f"), 6) == 10.9


def test_the_equal_pairs_are_the_recorded_ones():
    """77 of 472 doublets store one value: 59 in the rows that follow the
    Booklet (H-U), 18 in the rows of Md, No and Lr; none in Np-Fm."""
    elements = json.loads(TABLE.read_text(encoding="utf-8"))["elements"]
    total, equal = 0, {}
    for el, v in elements.items():
        for nl, lo, hi in _doublets(v["orbitals"]):
            total += 1
            if v["orbitals"][lo] == v["orbitals"][hi]:
                equal.setdefault(nl, []).append(el)
    assert total == 472
    heavy = {"Md", "No", "Lr"}
    assert {nl: len([e for e in els if e not in heavy]) for nl, els in sorted(equal.items())} == {
        "2p": 4, "3d": 3, "3p": 10, "4d": 9, "4f": 10, "4p": 8, "5d": 7, "5p": 6, "6p": 2,
    }
    assert sum(e in heavy for els in equal.values() for e in els) == 18
    assert not any(e in NP_FM for els in equal.values() for e in els)


def test_the_equal_pairs_are_the_listed_elements_and_the_rest_is_yeh_lindau():
    """The 59 equal pairs of H-U by element, and every value of Np-Lr that
    was not replaced equal to the energy the bundled Yeh-Lindau table
    stores with the line of the same subshell (it has no j)."""
    elements = json.loads(TABLE.read_text(encoding="utf-8"))["elements"]
    equal = {}
    for el, v in elements.items():
        if v["Z"] <= 92:
            for nl, lo, hi in _doublets(v["orbitals"]):
                if v["orbitals"][lo] == v["orbitals"][hi]:
                    equal.setdefault(nl, []).append(el)
    assert equal == {
        "2p": ["Ne", "Na", "Mg", "Al"],
        "3p": ["Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co"],
        "3d": ["Zn", "Ga", "As"],
        "4p": ["Kr", "Cd", "In", "Sn", "Sb", "Te", "I", "Pm"],
        "4d": ["Pr", "Nd", "Pm", "Sm", "Tb", "Dy", "Ho", "Er", "Tm"],
        "4f": ["Pr", "Nd", "Sm", "Gd", "Po", "At", "Rn", "Fr", "Ra", "Ac"],
        "5p": ["Pr", "Nd", "Sm", "Eu", "Dy", "Pa"],
        "5d": ["Po", "At", "Rn", "Fr", "Ra", "Ac", "Pa"],
        "6p": ["Fr", "Ra"],
    }
    yeh_lindau = json.loads((CACHE / "cross_section.json").read_text(encoding="utf-8"))["data"]
    kept = 0
    for el, v in elements.items():
        if v["Z"] < 93:
            continue
        for label, value in v["orbitals"].items():
            if label not in v.get("sources", {}):
                assert value == yeh_lindau[el][label[:2]]["binding_energy"], (el, label)
                kept += 1
    assert kept == 94
    # left by choice: the 2019 paper prints Np 4s at 1500.1 eV
    assert BindingEnergy.lookup("Np", "4s") == 1171.7


def test_np_fm_thresholds_follow_the_replaced_values():
    """Np 4p at Mg K-alpha (1253.6 eV): 4p3/2 (1086.0) is open, 4p1/2
    (1327.7) is closed, so the bare label is 4p3/2 alone. Cf 4p3/2 is at
    1291.5 eV, so the Yeh-Lindau cell printed at 1253.6 eV is withheld."""
    from toyomacro.data import CrossSection

    r = CrossSection.lookup_with_status("Np", "4p", 1253.6, "scofield")
    by = {c.orbital: c for c in r.components}
    assert (by["4p1/2"].status, by["4p1/2"].threshold_eV) == ("below_threshold", 1327.7)
    assert (by["4p3/2"].status, by["4p3/2"].threshold_eV) == ("tabulated", 1086.0)
    assert r.status == "tabulated" and r.value > 0
    cf = CrossSection.lookup_with_status("Cf", "4p", 1253.6, "yeh_lindau")
    assert (cf.value, cf.status) == (0.0, "below_threshold")
    # printed Scofield cells against the replaced values
    assert CrossSection.lookup_with_status("Np", "4p3/2", 1078.3, "scofield").status == "below_threshold"
    assert CrossSection.lookup_with_status("Es", "4d3/2", 1031.1, "scofield").status == "below_threshold"
    assert CrossSection.lookup_with_status("Es", "4d5/2", 1000.0, "scofield").status == "tabulated"
