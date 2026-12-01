"""The stored exact-ESP data of Notebook 2 agree with the stored multipole moments far from the molecule."""

from pathlib import Path

import numpy as np
import pytest

from dmtools.io_formats import from_json
from dmtools.potential import multipole_potential

ROOT = Path(__file__).resolve().parents[1]
STEMS = ["h2o_A_s22_2_avtz", "formamide_A_s22_4_avtz"]


@pytest.mark.parametrize("stem", STEMS)
def test_far_field_matches_moments(stem):
    f = ROOT / "data/esp" / f"{stem}.npz"
    if not f.exists():
        pytest.skip("no stored ESP data")
    d = np.load(f)
    P, V = d["line_points"][-5:], d["line_V"][-5:]               # 7.6-8 angstrom beyond the atom
    for tag in ("total", "mbis", "lisa"):
        m = from_json(ROOT / "data/precomputed" / f"{stem}_{tag}.json")
        m = m if tag == "total" else m.neutralised()
        # hartree/e: distributed ~5e-3 kJ/mol/e; the single-centre rank-4 truncation of formamide leaves ~0.03 there
        tol = 2e-5 if tag == "total" else 2e-6
        assert np.max(np.abs(multipole_potential(m, P) - V)) < tol


@pytest.mark.parametrize("stem", STEMS + ["ne_avtz"])
def test_point_sets_are_consistent(stem):
    f = ROOT / "data/esp" / f"{stem}.npz"
    if not f.exists():
        pytest.skip("no stored ESP data")
    d = np.load(f)
    n = len(d["plane_u"])
    assert d["plane_points"].shape == (n * n, 3) and d["plane_V"].shape == (n * n,)
    assert d["iso_verts"].shape[0] == d["iso_V"].shape[0] > 100
    for k in d["shell_factors"]:
        assert d[f"shell_{k:.1f}_points"].shape[0] == d[f"shell_{k:.1f}_V"].shape[0] > 20
