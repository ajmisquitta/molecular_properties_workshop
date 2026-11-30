"""Tests for dmtools.io_formats and dmtools.units, using real GDMA and BS-ISA files for water."""

from pathlib import Path

import numpy as np
import pytest

from dmtools import harmonics as h
from dmtools import units as U
from dmtools.io_formats import from_json, read_punch, to_json, write_punch
from dmtools.moments import SiteMultipoles

DATA = Path(__file__).parent / "data"
GDMA = DATA / "h2o_gdma_Z4_L5.mom"       # GDMA, d-aug-cc-pVTZ, rank 5
BSISA = DATA / "h2o_bsisa_L4.mom"        # BS-ISA (CamCASP), rank 4


def com(model):
    masses = np.array([U.ATOMIC_MASSES["".join(c for c in n if c.isalpha())] for n in model.labels])
    return masses @ model.positions / masses.sum()


# --------------------------------------------------------------------------
# Units
# --------------------------------------------------------------------------

def test_energy_conversions():
    assert U.convert_energy(1.0, "hartree", "kJ/mol") == pytest.approx(2625.4996394799)
    assert U.convert_energy(1.0, "kcal/mol", "kJ/mol") == pytest.approx(4.184, rel=1e-9)
    assert U.convert_energy(np.array([1.0, 2.0]), "eV", "hartree")[1] == pytest.approx(2 / 27.211386245988)
    with pytest.raises(ValueError):
        U.convert_energy(1.0, "hartree", "furlongs")


def test_lengths_and_moments():
    assert U.BOHR_TO_ANGSTROM * U.ANGSTROM_TO_BOHR == pytest.approx(1.0)
    assert U.moment_to_si_like(1.0, 1) == pytest.approx(2.541746473)
    assert U.moment_to_si_like(1.0, 2) == pytest.approx(2.541746473 * 0.529177210903)


# --------------------------------------------------------------------------
# Reading the real files
# --------------------------------------------------------------------------

def test_read_gdma_file():
    m = read_punch(GDMA)
    assert m.labels == ["O1", "H1", "H2"] and m.lmax == 5
    assert m.meta["site_ranks"] == [5, 5, 5]
    assert m.meta["comments"] == ["H2O_vib", "Basis: d-aug-cc-pVTZ"]
    np.testing.assert_allclose(m.positions[1], [-1.45365196, 0.0, -1.12168732])
    assert m.moment("O1", "00") == pytest.approx(-0.4062899133)
    assert m.moment("O1", "10") == pytest.approx(-0.3715704882)
    assert m.moment("O1", "22c") == pytest.approx(1.1963932369)
    assert m.moment("H1", "11c") == pytest.approx(0.0207702647)
    assert m.moment("O1", "44c") == pytest.approx(-0.6824851144)
    assert m.moment("O1", "54c") == pytest.approx(4.5271627751)
    assert m.moment("O1", "55s") == pytest.approx(0.0)
    assert m.charge == pytest.approx(0.0, abs=1e-6)   # file charges sum to -7e-8


def test_read_orient_style_file():
    m = read_punch(BSISA)
    assert m.lmax == 4 and m.meta["site_types"] == ["O", "H", "H"]
    assert m.moment("O1", "00") == pytest.approx(-0.837729)
    assert m.moment("O1", "31c") == pytest.approx(0.0)       # continuation lines parsed in order
    assert m.moment("O1", "33c") == pytest.approx(-0.0)
    assert m.moment("O1", "42c") == pytest.approx(0.353660)
    assert m.moment("O1", "44c") == pytest.approx(0.078819)
    assert m.moment("H1", "41c") == pytest.approx(-0.000108)
    assert m.moment("H2", "41c") == pytest.approx(0.000108)


def test_two_partitionings_same_total_moments():
    """DMA and BS-ISA charges differ by a factor of two, but the molecular dipole is the same."""
    g, b = read_punch(GDMA), read_punch(BSISA)
    assert g.moment("O1", "00") == pytest.approx(-0.406, abs=1e-3)
    assert b.moment("O1", "00") == pytest.approx(-0.838, abs=1e-3)
    tg, tb = g.total(com(g), lmax=4), b.total(com(b), lmax=4)
    np.testing.assert_allclose(tg.Q[0, :4], tb.Q[0, :4], atol=2e-4)       # q and mu
    assert abs(tg.Q[0, 1]) * U.EA0_TO_DEBYE == pytest.approx(1.866, abs=2e-3)
    np.testing.assert_allclose(tg.Q[0, 4:9], tb.Q[0, 4:9], atol=1e-2)     # quadrupole


def test_read_with_lower_lmax_and_units(tmp_path):
    m = read_punch(GDMA, lmax=2)
    assert m.lmax == 2 and m.Q.shape == (3, 9)
    text = GDMA.read_text().replace("\nO1", "\nUnits angstrom\nO1", 1)
    p = tmp_path / "ang.mom"
    p.write_text(text)
    ma = read_punch(p)
    np.testing.assert_allclose(ma.positions[1:], read_punch(GDMA).positions[1:] * U.ANGSTROM_TO_BOHR)


def test_read_errors(tmp_path):
    p = tmp_path / "bad.mom"
    p.write_text("! nothing here\n")
    with pytest.raises(ValueError):
        read_punch(p)
    p.write_text("X 0 0 0 Rank 1\n 1.0\n 0.0 0.0\n")
    with pytest.raises(ValueError):
        read_punch(p)


# --------------------------------------------------------------------------
# Writing and round trips
# --------------------------------------------------------------------------

def test_gdma_file_reproduced_exactly():
    m = read_punch(GDMA)
    text = write_punch(m, title="H2O_vib", comments=["Basis: d-aug-cc-pVTZ"])
    assert text == GDMA.read_text().rstrip("\n") + "\n"


@pytest.mark.parametrize("style", ["gdma", "orient"])
def test_punch_round_trip(tmp_path, style):
    m = read_punch(BSISA)
    p = tmp_path / f"rt_{style}.mom"
    write_punch(m, p, style=style, title="round trip")
    m2 = read_punch(p)
    assert m2.labels == m.labels
    np.testing.assert_allclose(m2.positions, m.positions, atol=1e-8)
    np.testing.assert_allclose(m2.Q, m.Q, atol=1e-6 if style == "orient" else 1e-10)


def test_json_round_trip(tmp_path):
    m = read_punch(GDMA)
    m.meta.update({"method": "GDMA", "basis": "d-aug-cc-pVTZ", "array": np.arange(3)})
    p = tmp_path / "m.json"
    to_json(m, p)
    m2 = from_json(p)
    assert m2.labels == m.labels and m2.lmax == m.lmax
    np.testing.assert_array_equal(m2.Q, m.Q)
    np.testing.assert_array_equal(m2.positions, m.positions)
    assert m2.meta["method"] == "GDMA" and m2.meta["array"] == [0, 1, 2]
    # also from text, and labelled components are human-readable
    m3 = from_json(to_json(m))
    np.testing.assert_array_equal(m3.Q, m.Q)
    assert '"22c"' in to_json(m)


def test_json_text_longer_than_path_limits():
    """Regression: long JSON text must not be treated as a file name (macOS ENAMETOOLONG)."""
    m = read_punch(GDMA)
    m.meta["note"] = "x" * 5000            # exceed PATH_MAX on macOS (1024) and Linux (4096)
    text = to_json(m)
    assert len(text) > 4096
    np.testing.assert_array_equal(from_json(text).Q, m.Q)
    np.testing.assert_array_equal(from_json("  \n" + text).Q, m.Q)


def test_json_rejects_wrong_schema():
    with pytest.raises(ValueError):
        from_json('{"schema": "something-else"}')


def test_write_punch_bad_style():
    m = SiteMultipoles(["a"], [[0, 0, 0]], [[1.0]], 0)
    with pytest.raises(ValueError):
        write_punch(m, style="xyz")
    assert h.ncomp(0) == 1
