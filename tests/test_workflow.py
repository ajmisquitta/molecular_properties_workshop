"""Tests of dmtools.workflow (Notebooks 7a and 7b) that need neither Psi4 nor a network."""

import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from dmtools import workflow as wf
from dmtools.io_formats import from_json
from dmtools.penetration import fit_tail_exponent, tail_fitted_atoms
from dmtools.psi4_driver import raw_from_oeprop_arrays, total_moments_from_raw
from dmtools.references import load_sapt

ROOT = Path(__file__).resolve().parents[1]
XYZ = {"A": ROOT / "data/xyz/h2o_A_s22_2.xyz", "B": ROOT / "data/xyz/h2o_B_s22_2.xyz"}
FCHK = ROOT / "data/precomputed/h2o_A_s22_2_avtz.fchk"


@pytest.fixture
def monomers(tmp_path):
    return wf.setup_monomers("water_dimer", XYZ, work_root=tmp_path)


def test_psi4_input_fixes_frame_and_writes_results(monomers):
    text = wf.psi4_input_text(monomers["A"], wf.Psi4Settings(grac_shift="compute"))
    for line in ("units bohr", "symmetry c1", "no_com", "no_reorient", 'fchk(wfn, "h2o_A_s22_2.fchk")',
                 'oeprop(wfn, "MULTIPOLE(4)"', "psi4_results.json", "cation.set_multiplicity(2)"):
        assert line in text
    stored = wf.psi4_input_text(monomers["A"], wf.Psi4Settings(grac_shift="stored"))
    assert "grac_shift = 0.1293637106" in stored and "cation" not in stored
    none = wf.psi4_input_text(monomers["A"], wf.Psi4Settings(grac_shift=None))
    assert "no asymptotic correction" in none


def test_write_input_keeps_edited_files(tmp_path):
    path = tmp_path / "input.dat"
    assert wf.write_input(path, "first")
    path.write_text("edited by hand")
    assert not wf.write_input(path, "second")
    assert path.read_text() == "edited by hand"
    assert wf.write_input(path, "second", overwrite=True) and path.read_text() == "second"


def test_moments_from_cartesian_arrays_match_psi4():
    """Cartesian moments integrated on a grid, converted as the workflow converts Psi4's, give Psi4's moments."""
    pytest.importorskip("gbasis")
    hd = pytest.importorskip("dmtools.horton_driver")
    density = hd.load_density(FCHK, preset="fine", nrad=150)
    pts, Z, X = density.grid.points, density.numbers, density.coordinates

    def moment(i, j, k):
        nuclear = float(np.sum(Z * X[:, 0] ** i * X[:, 1] ** j * X[:, 2] ** k))
        return nuclear - density.grid.integrate(density.rho * pts[:, 0] ** i * pts[:, 1] ** j * pts[:, 2] ** k)

    arrays = {}
    for l in range(1, 5):
        tensor = np.zeros((3,) * l)
        for idx in itertools.product(range(3), repeat=l):
            tensor[idx] = moment(idx.count(0), idx.count(1), idx.count(2))
        arrays[l] = tensor.reshape(-1)
    psi4 = from_json(ROOT / "data/precomputed/h2o_A_s22_2_avtz_total.json")
    raw = raw_from_oeprop_arrays(arrays, 0.0)
    model = total_moments_from_raw(raw, psi4.positions[0], 4)
    assert np.allclose(model.Q[0, 1:4], psi4.Q[0, 1:4], atol=1e-4)              # dipole
    assert np.allclose(model.Q[0, 4:9], psi4.Q[0, 4:9], atol=1e-3)              # quadrupole (grid precision)
    assert np.allclose(model.Q[0, 9:], psi4.Q[0, 9:], rtol=5e-3, atol=1e-3)     # higher ranks: grid precision


def test_stored_route_horton_input_and_models(monomers):
    pytest.importorskip("horton_part")
    A = monomers["A"]
    assert wf.use_stored_psi4_results(A, "aug-cc-pvtz")
    total = wf.total_moments(A)
    assert abs(total.Q[0, 0]) < 1e-8
    wf.write_input(A.path("horton_input"), wf.horton_input_text(A, wf.HortonSettings(methods=("mbis",), preset="coarse",
                                                                                         nrad=60)))
    settings = wf.read_horton_input(A)
    assert settings["methods"] == ["mbis"] and settings["grid"]["nrad"] == 60
    models = wf.run_horton_part(A)
    assert abs(models["mbis"].Q[:, 0].sum()) < 1e-2
    assert set(wf.load_models(A)) == {"total", "mbis"}
    assert wf.multipole_magnitudes(models["mbis"]).shape == (3, 5)


def test_tail_fit_recovers_mbis_outer_exponent():
    model = from_json(ROOT / "data/precomputed/h2o_A_s22_2_avtz_mbis.json")
    atoms, fits = tail_fitted_atoms(model)
    outer = min(s for _, s in model.meta["proatoms"]["mbis_shells"][0])
    assert abs(fits[0]["zeta"] - outer) < 1e-3                      # MBIS tails are pure exponentials
    r = np.linspace(1, 8, 200)
    fit = fit_tail_exponent(r, 3.0 * np.exp(-2.5 * r))
    assert abs(fit["zeta"] - 2.5) < 1e-8 and abs(fit["A"] - 3.0) < 1e-6
    assert len(atoms) == 3 and all(np.all(a.P >= 0) for a in atoms)


def test_stored_sapt_lookup_matches_reference(monomers):
    A, B = monomers["A"].geometry, monomers["B"].geometry
    shifts = wf.dimer_shifts(A, B, (1.0, 1.5))
    energies = wf.stored_sapt_energy(A, B, shifts, "aug-cc-pvtz")
    scan = load_sapt(ROOT / "data/reference/sapt_water_dimer_avtz.json")
    i = int(np.argmin(np.abs(scan["R_factor"] - 1.0)))
    assert set(energies) == {1.0, 1.5}
    assert abs(energies[1.0] - scan["elst1"][i] * 2625.4996394799) < 1e-6


def test_sapt_input_contains_grac_and_frame(monomers):
    A, B = monomers["A"].geometry, monomers["B"].geometry
    text = wf.sapt_input_text(A, B, 0.13, 0.12, wf.SaptSettings(), 1.0, "sapt_f1.000.json")
    assert "sapt_dft_grac_shift_a" in text and "0.1300000000" in text and "--" in text
    assert 'energy("sapt(dft)", molecule=dimer)' in text and "sapt_f1.000.json" in text
    json.dumps(wf.Psi4Settings().options)                           # settings are plain data


def test_container_layout_and_manifest(tmp_path):
    container = tmp_path / "my calculations"
    monomers = wf.setup_monomers("water_dimer", XYZ, work_root=container)
    A = monomers["A"]
    assert A.path("xyz").exists() and A.path("xyz").parent.name == "input"
    assert A.path("fchk").parent.name == "output" and A.path("record").parent == A.folder
    wf.save_manifest("water_dimer", monomers, wf.Psi4Settings(), wf.HortonSettings(), work_root=container)
    moved = tmp_path / "moved"
    (container).rename(moved)                                          # a container can be moved
    again, doc = wf.load_manifest("water_dimer", moved)
    assert np.allclose(again["B"].geometry.coords, monomers["B"].geometry.coords)
    assert "water_dimer" in wf.directory_tree(moved / "water_dimer")


def test_molecule_record_round_trip(monomers):
    pytest.importorskip("horton_part")
    pytest.importorskip("gbasis")
    from dmtools import records

    A = monomers["A"]
    wf.use_stored_psi4_results(A, "aug-cc-pvtz")
    wf.write_input(A.path("horton_input"), wf.horton_input_text(A, wf.HortonSettings(methods=("mbis",), preset="coarse",
                                                                                         nrad=60)))
    wf.run_horton_part(A)
    record = records.read_record(wf.write_molecule_record(A))
    assert record["schema"] == records.SCHEMA and record["molecule"]["formula"] == "H2O"
    assert record["wavefunction"]["n_basis_functions"] == 92 and record["wavefunction"]["homo_hartree"] < 0
    aim = record["aim"]["mbis"]
    assert aim["converged"] and aim["kl_divergence"] > 0 and isinstance(aim["settings"]["threshold"], float)
    oxygen = aim["sites"][0]
    assert abs(oxygen["local_IP_hartree"] - oxygen["tail_exponent_per_bohr"] ** 2 / 8) < 1e-12
    models = records.record_models(record)
    original = wf.load_models(A)
    for name in ("total", "mbis"):
        assert np.allclose(models[name].Q, original[name].Q) and np.allclose(models[name].positions,
                                                                              original[name].positions)
    assert np.allclose(records.record_geometry(record).coords, A.geometry.coords, atol=1e-9)
    with pytest.raises(ValueError):
        records.read_record(A.path("total"))                           # not a record
