"""Molecular pictures: bonds, geometries from arrays, and the figure builders (no rendering)."""

from pathlib import Path

import numpy as np
import pytest

from dmtools.geometry import Geometry
from dmtools.viz import bonds, geometry_from_arrays

ROOT = Path(__file__).resolve().parents[1]


def test_water_bonds_and_arrays():
    g = Geometry.from_xyz(ROOT / "data/xyz/h2o_A_s22_2.xyz")
    assert sorted(bonds(g.symbols, g.coords_angstrom)) == [(0, 1), (0, 2)]
    g2 = geometry_from_arrays(g.numbers, g.coords)
    assert g2.symbols == g.symbols and np.allclose(g2.coords, g.coords)


def test_dimer_has_no_intermolecular_bond():
    g = Geometry.from_xyz(ROOT / "data/xyz/h2o_dimer_s22_2.xyz")
    assert len(bonds(g.symbols, g.coords_angstrom)) == 4          # two O-H bonds per water, no O...H bond


def test_plotly_surface_figure():
    pytest.importorskip("plotly")
    from dmtools.viz import plotly_surface_figure
    f = ROOT / "data/esp/h2o_A_s22_2_avtz.npz"
    if not f.exists():
        pytest.skip("no stored ESP data")
    d = np.load(f)
    g = geometry_from_arrays(d["numbers"], d["coordinates"])
    fig = plotly_surface_figure(d["iso_verts"], d["iso_faces"], [{"values": d["iso_V"], "title": "V"}], geom=g)
    assert len(fig.data) == 1 + 2 + 1                                 # surface, two bonds, atoms


def test_show_structure():
    pytest.importorskip("py3Dmol")
    from dmtools.viz import show_structure
    view = show_structure(ROOT / "data/xyz/h2o_A_s22_2.xyz", ROOT / "data/xyz/h2o_B_s22_2.xyz", labels=True)
    assert view is not None
