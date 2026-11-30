"""Tests for dmtools.geometry."""

import numpy as np
import pytest

from dmtools.geometry import Geometry, read_xyz, write_xyz
from dmtools.units import ANGSTROM_TO_BOHR

XYZ = """3
water, test
O    0.000000    0.000000    0.117300
H    0.000000    0.757200   -0.469200
h    0.000000   -0.757200   -0.469200
"""


def test_read_write_roundtrip(tmp_path):
    p = tmp_path / "w.xyz"
    p.write_text(XYZ)
    sym, xyz, comment = read_xyz(p)
    assert sym == ["O", "H", "h"] and comment == "water, test"
    g = Geometry.from_xyz(p)
    assert g.symbols == ["O", "H", "H"] and g.name == "w"
    np.testing.assert_allclose(g.coords, xyz * ANGSTROM_TO_BOHR)
    q = tmp_path / "w2.xyz"
    g.to_xyz(q)
    g2 = Geometry.from_xyz(q)
    np.testing.assert_allclose(g2.coords, g.coords, atol=1e-9)
    assert write_xyz(["He"], [[0, 0, 1.0]]).splitlines()[0] == "1"


def test_properties_and_psi4_string(tmp_path):
    p = tmp_path / "w.xyz"
    p.write_text(XYZ)
    g = Geometry.from_xyz(p)
    assert g.nelectrons == 10 and list(g.numbers) == [8, 1, 1]
    assert g.site_labels() == ["O1", "H1", "H2"]
    com = g.center_of_mass()
    assert com[0] == pytest.approx(0.0) and com[1] == pytest.approx(0.0)
    s = g.psi4_string()
    for word in ("units bohr", "symmetry c1", "no_com", "no_reorient"):
        assert word in s
    assert s.splitlines()[0] == "0 1"


def test_rotate_translate():
    g = Geometry(["O", "H", "H"], [[0, 0, 0.2], [0, 1.4, -0.9], [0, -1.4, -0.9]])
    c = g.center_of_mass()
    th = 0.4
    R = np.array([[1, 0, 0], [0, np.cos(th), -np.sin(th)], [0, np.sin(th), np.cos(th)]])
    gr = g.rotate(R)
    np.testing.assert_allclose(gr.center_of_mass(), c, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(gr.coords - c, axis=1), np.linalg.norm(g.coords - c, axis=1))
    np.testing.assert_allclose(g.translate([1, 2, 3]).coords, g.coords + [1, 2, 3])


def test_bad_input(tmp_path):
    with pytest.raises(ValueError):
        Geometry(["Xx"], [[0, 0, 0]])
    p = tmp_path / "bad.xyz"
    p.write_text("3\ncomment\nO 0 0 0\n")
    with pytest.raises(ValueError):
        read_xyz(p)
