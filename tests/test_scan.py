"""Scan geometries: our 'contact' mode must reproduce the S22x5 geometries.

Reference nuclear repulsion energies (hartree) from Psi4 1.11 databases/S22by5.py
(Grafova et al., JCTC 6, 2365 (2010)); they are independent of the frame.
The ~2e-7 E_h offset is a slightly different bohr/angstrom constant in Psi4's qcdb.
"""

from pathlib import Path

import numpy as np
import pytest

from dmtools.geometry import (Geometry, contact_pair, dimer_psi4_string, nuclear_repulsion,
                              scan_shift)
from dmtools.units import ANGSTROM_TO_BOHR

XYZ = Path(__file__).parents[1] / "data" / "xyz"

S22X5_NRE = {
    "h2o": {0.9: 38.01573644, 1.0: 36.66284785, 1.2: 34.45708029, 1.5: 32.00182680, 2.0: 29.24367241},
    "formamide": {0.9: 235.63918473, 1.2: 222.48256856, 1.5: 212.56291415, 2.0: 200.48924225},
}
TAG = {"h2o": "s22_2", "formamide": "s22_4"}


def monomers(name):
    return (Geometry.from_xyz(XYZ / f"{name}_A_{TAG[name]}.xyz"),
            Geometry.from_xyz(XYZ / f"{name}_B_{TAG[name]}.xyz"))


@pytest.mark.parametrize("name", ["h2o", "formamide"])
def test_contact_scan_reproduces_s22x5(name):
    A, B = monomers(name)
    for f, nre in S22X5_NRE[name].items():
        shift, info = scan_shift(A, B, f, mode="contact")
        assert nuclear_repulsion(A, B.translate(shift)) == pytest.approx(nre, abs=2e-6), f
        assert info["R_ref_pair"] == pytest.approx(f * info["ref_distance"], rel=1e-12)
        assert info["R_min_contact"] <= info["R_ref_pair"] + 1e-12


def test_contact_pairs_are_the_hydrogen_bonds():
    A, B = monomers("h2o")
    i, j, d = contact_pair(A, B)
    assert (A.symbols[i], B.symbols[j]) == ("H", "O")
    assert d / ANGSTROM_TO_BOHR == pytest.approx(1.9516, abs=1e-4)
    A, B = monomers("formamide")
    i, j, d = contact_pair(A, B)
    assert {A.symbols[i], B.symbols[j]} == {"O", "H"}
    assert d / ANGSTROM_TO_BOHR == pytest.approx(1.8406, abs=1e-4)


def test_com_and_vector_modes():
    A, B = monomers("h2o")
    s, info = scan_shift(A, B, 1.5, mode="com")
    assert info["R_com"] == pytest.approx(1.5 * info["ref_distance"])
    ne = Geometry.from_xyz(XYZ / "ne.xyz")
    R = 3.09 * ANGSTROM_TO_BOHR
    s, info = scan_shift(ne, ne, 1.2, mode="vector", direction=[0, 0, 2], ref_distance=R)
    np.testing.assert_allclose(ne.translate(s).coords[0], [0, 0, 1.2 * R])
    assert info["R_com"] == pytest.approx(1.2 * R)
    with pytest.raises(ValueError):
        scan_shift(ne, ne, 1.0, mode="vector")
    with pytest.raises(ValueError):
        scan_shift(A, B, 1.0, mode="sideways")


def test_dimer_psi4_string():
    A, B = monomers("h2o")
    s = dimer_psi4_string(A, B)
    assert s.count("--") == 1 and s.count("0 1") == 2 and "no_reorient" in s and "units bohr" in s
