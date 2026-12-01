"""End-to-end tests of the Psi4 and horton-part drivers (skipped if either is missing).

A water molecule is rotated and displaced so that *every* multipole component
is non-zero; this tests component order and phase, not just magnitudes.
Psi4 HF/cc-pVDZ (pure d functions) keeps it fast; run time ~10-30 s.
"""

import numpy as np
import pytest

psi4 = pytest.importorskip("psi4")
pytest.importorskip("horton_part")

from dmtools import harmonics as h  # noqa: E402
from dmtools import horton_driver as hd  # noqa: E402
from dmtools import psi4_driver as pd  # noqa: E402
from dmtools.geometry import Geometry  # noqa: E402
from dmtools.potential import multipole_potential  # noqa: E402


def _rotation(a, b, c):
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    Rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


@pytest.fixture(scope="module")
def water(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("psi4")
    pd.setup(memory="1 GB", threads=2, output_file=str(tmp / "psi4.out"))
    base = Geometry(["O", "H", "H"], [[0.0, 0.0, 0.2217], [0.0, 1.4309, -0.8867], [0.0, -1.4309, -0.8867]],
                    name="water_rot")
    geom = base.rotate(_rotation(0.3, 0.7, 1.1)).translate([0.4, -0.3, 0.25])
    E, wfn = pd.run_scf(geom, "hf", "cc-pvdz")
    fchk = pd.write_fchk(wfn, tmp / "water.fchk")
    dens = hd.load_density(fchk, preset="fine", nrad=150)
    return {"geom": geom, "E": E, "wfn": wfn, "fchk": fchk, "dens": dens, "tmp": tmp}


def _cmp_by_rank(Qa, Qb, tol_by_rank, what):
    for l, tol in enumerate(tol_by_rank):
        sl = slice(l * l, (l + 1) ** 2)
        diff = np.max(np.abs(Qa[sl] - Qb[sl]))
        assert diff < tol, (f"{what}: rank {l} differs by {diff:.2e} (tol {tol:g})\n"
                            f"  a = {np.round(Qa[sl], 6)}\n  b = {np.round(Qb[sl], 6)}")


def test_all_components_nonzero(water):
    tot = pd.total_moments(water["wfn"], water["geom"], "COM", lmax=4)
    # every rank >= 1 should have most components non-zero in this low-symmetry frame
    for l in range(1, 5):
        comps = tot.Q[0, l * l:(l + 1) ** 2]
        assert np.sum(np.abs(comps) > 1e-4) >= 2 * l, f"rank {l}: too many zero components {comps}"


def test_density_integrates_to_nelectrons(water):
    assert water["dens"].nelectrons == pytest.approx(10.0, abs=1e-5)
    d = water["dens"]
    np.testing.assert_allclose(d.density_at(d.grid.points[:500]), d.rho[:500], rtol=1e-10, atol=1e-14)


def test_psi4_moments_equal_grid_moments(water):
    """Psi4 OEProp (raw Cartesian -> Stone) vs direct grid integration, ranks 0-4.

    If Psi4's arrays were traceless rather than raw, rank 2 would differ by ~50%.
    """
    com = water["geom"].center_of_mass()
    p = pd.total_moments(water["wfn"], water["geom"], "COM", lmax=4).Q[0]
    g = hd.grid_moments(water["dens"], com, lmax=4).Q[0]
    _cmp_by_rank(p, g, [1e-5, 1e-4, 2e-4, 5e-4, 2e-3], "Psi4 vs grid")


def test_origin_handling(water):
    wfn, geom = water["wfn"], water["geom"]
    o = np.array([0.3, -1.2, 0.8])
    a = pd.total_moments(wfn, geom, o, lmax=4).Q[0]
    b = hd.grid_moments(water["dens"], o, lmax=4).Q[0]
    _cmp_by_rank(a, b, [1e-5, 1e-4, 2e-4, 5e-4, 2e-3], "Psi4 vs grid at an arbitrary origin")
    z = pd.total_moments(wfn, geom, "zero", lmax=2)
    np.testing.assert_allclose(z.positions[0], 0.0)


@pytest.mark.parametrize("method", ["mbis", "lisa"])
def test_distributed_moments_sum_to_psi4_totals(water, method):
    """Atomic moments from horton-part, shifted to the COM and summed = molecular moments."""
    model, part = hd.partition(water["dens"], method, lmax=4)
    assert model.labels == ["O1", "H1", "H2"]
    assert model.charge == pytest.approx(0.0, abs=1e-4)
    assert -1.0 < model.moment("O1", "00") < -0.3
    com = water["geom"].center_of_mass()
    tot = model.total(com).Q[0]
    ref = pd.total_moments(water["wfn"], water["geom"], "COM", lmax=4).Q[0]
    _cmp_by_rank(tot, ref, [1e-4, 2e-4, 5e-4, 2e-3, 5e-3], f"{method} summed vs Psi4")
    assert model.meta["method"] == method and model.meta["grid"]["preset"] == "fine"


def test_esp_matches_multipoles_far_away(water):
    wfn, geom = water["wfn"], water["geom"]
    tot = pd.total_moments(wfn, geom, "COM", lmax=4)
    d = np.array([[0.3, 0.5, 0.81], [-0.7, 0.1, 0.7], [0.2, -0.9, -0.4]])
    d /= np.linalg.norm(d, axis=1)[:, None]
    pts = geom.center_of_mass() + 25.0 * d
    V_exact = pd.esp_on_points(wfn, pts, workdir=water["tmp"] / "esp")
    V_mult = multipole_potential(tot, pts)
    np.testing.assert_allclose(V_exact, V_mult, rtol=2e-3)
    # close to the molecule they must differ (penetration + truncation)
    near = geom.coords[0] + np.array([0.0, 0.0, 1.0])
    assert abs(pd.esp_on_points(wfn, near) - multipole_potential(tot, near)) > 1e-3


def test_gbasis_esp_matches_psi4(water):
    """DensityOnGrid.esp_at (gbasis, from the fchk) equals Psi4's GRID_ESP, close to and far from the molecule.

    Notebooks 2 and 5 use esp_at as the exact potential, so it must agree with Psi4 to integral accuracy.
    """
    geom, dens = water["geom"], water["dens"]
    rng = np.random.default_rng(7)
    u = rng.normal(size=(12, 3)); u /= np.linalg.norm(u, axis=1)[:, None]
    r = np.repeat([2.5, 4.0, 8.0, 15.0], 3)[:, None]
    pts = geom.center_of_mass() + r * u                         # inside the density as well as outside
    V_psi4 = pd.esp_on_points(water["wfn"], pts, workdir=water["tmp"] / "esp_cmp")
    np.testing.assert_allclose(dens.esp_at(pts), V_psi4, rtol=1e-6, atol=1e-7)


def test_grac_shift_is_sensible(water):
    res = pd.grac_shift(water["geom"], "pbe0", "cc-pvdz")
    assert 0.3 < res["IP"] < 0.6                      # water IP ~ 0.46 E_h
    assert 0.03 < res["shift"] < 0.3, res
    E, wfn = pd.run_scf(water["geom"], "pbe0", "cc-pvdz", grac_shift=res["shift"])
    assert np.isfinite(E)


def test_grac_rejected_for_hf(water):
    with pytest.raises(ValueError):
        pd.run_scf(water["geom"], "hf", "cc-pvdz", grac_shift=0.1)


def test_esp_independent_of_input_units(water):
    """GRID_ESP reads grid.dat in the molecule's input units; esp_on_points must handle both."""
    geom = water["geom"]
    lines = ["0 1"] + [f"{s} {x:.12f} {y:.12f} {z:.12f}" for s, (x, y, z) in zip(geom.symbols, geom.coords_angstrom)]
    lines += ["units angstrom", "symmetry c1", "no_com", "no_reorient"]
    mol_ang = psi4.geometry("\n".join(lines), name="water_angstrom")
    pd._set_options("cc-pvdz", None)
    _, wfn_ang = psi4.energy("hf", molecule=mol_ang, return_wfn=True)
    assert str(wfn_ang.molecule().units()).lower().startswith("ang")
    pts = geom.center_of_mass() + np.array([[0.0, 0.0, 6.0], [4.0, -3.0, 2.0], [1.0, 1.0, -5.0]])
    V_bohr_input = pd.esp_on_points(water["wfn"], pts)
    V_ang_input = pd.esp_on_points(wfn_ang, pts)
    np.testing.assert_allclose(V_ang_input, V_bohr_input, rtol=1e-6, atol=1e-9)


_ISA_XFAIL = pytest.mark.xfail(reason="ISA pro-atoms come from a radial spline; mismatch with horton-part's "
                                      "stored weights still to be quantified", strict=False)


@pytest.mark.parametrize("method", ["mbis", "lisa", pytest.param("isa", marks=_ISA_XFAIL), "gisa"])
def test_aim_weights_at_points_match_horton(water, method):
    """Our w_a(r) at arbitrary points reproduces horton-part's own weights on its atomic grids."""
    _, part = hd.partition(water["dens"], method, lmax=2)
    for a in range(part.natom):
        grid = part.get_grid(a)
        ref = np.asarray(part.cache.load(f"at_weights_{a}"))
        if ref.shape[0] != grid.points.shape[0]:
            pytest.skip("weights stored on a different grid for this method")
        sel = slice(0, None, 7)                            # a subset is plenty
        ours = hd.aim_weights_at(part, grid.points[sel])[:, a]
        np.testing.assert_allclose(ours, ref[sel], atol=2e-6)
    w = hd.aim_weights_at(part, water["geom"].coords + 0.3)
    np.testing.assert_allclose(w.sum(axis=1), 1.0)


@pytest.mark.parametrize("method", ["mbis", "lisa", "isa", "gisa"])
def test_proatom_profiles(water, method):
    """Pro-atom profiles are stored with the moments; populations are close to Z - q at convergence."""
    model, part = hd.partition(water["dens"], method, lmax=2)
    prof = model.meta["proatoms"]
    assert len(prof["rho"]) == 3 and len(prof["r_bohr"]) == len(prof["rho"][0])
    pops = np.array(prof["populations"])
    np.testing.assert_allclose(pops, water["dens"].numbers - model.Q[:, 0], atol=2e-3)
    if method == "mbis":
        shells = prof["mbis_shells"]
        assert len(shells[0]) == 2 and len(shells[1]) == 1          # O: K and L shells; H: one shell
        assert abs(sum(n for n, _ in shells[0]) - pops[0]) < 1e-4      # radial integral accurate to ~1e-6
