"""Spherical-atom penetration: exact hydrogen results, and the stored pro-atoms."""

from pathlib import Path

import numpy as np
import pytest

from dmtools.io_formats import from_json
from dmtools.penetration import (SphericalAtom, pair_penetration_energy, penetration_profile, spherical_atoms)

ROOT = Path(__file__).resolve().parents[1]


def hydrogen():
    r0 = np.geomspace(1e-4, 20.0, 240)
    r, P, rho = penetration_profile(r0, np.exp(-2 * r0) / np.pi, 1.0)
    return SphericalAtom(1.0, 0.0, r, rho, P)


def test_hydrogen_potential():
    h = hydrogen()
    sel = h.r < 12
    assert np.allclose(h.P[sel], ((1 + 1 / h.r) * np.exp(-2 * h.r))[sel], rtol=1e-3, atol=1e-14)


@pytest.mark.parametrize("R", [1.0, 2.0, 4.0, 8.0])
def test_hydrogen_pair_energy(R):
    exact = np.exp(-2 * R) * (1 / R + 5 / 8 - 3 * R / 4 - R**2 / 6)
    assert pair_penetration_energy(hydrogen(), hydrogen(), R) == pytest.approx(exact, rel=2e-3)


def test_charged_atoms_vanish_at_long_range():
    f = ROOT / "data/precomputed/formamide_A_s22_4_avtz_lisa.json"
    if not f.exists():
        pytest.skip("no stored aVTZ data")
    atoms = spherical_atoms(from_json(f).neutralised())
    C, N = atoms[0], atoms[2]
    assert abs(C.q) > 0.3 and abs(N.q) > 0.3
    assert abs(pair_penetration_energy(C, N, 14.0)) < 1e-8          # no spurious charge-charge residue
    assert pair_penetration_energy(C, N, 5.0) < 0                     # attractive at overlap
