"""Partitioning of a stored density (fchk) with horton-part; no Psi4 needed.

Checks the Becke counter-example of Notebook 1 ("false alley" 2): geometric weights satisfy the
sum rule as well as any stockholder method, and the stored Becke moments are reproducible.
"""
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("horton_part")
pytest.importorskip("gbasis")

from dmtools import horton_driver as hd  # noqa: E402
from dmtools.io_formats import from_json  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data" / "precomputed"
STEM = DATA / "h2o_A_s22_2_avdz"


@pytest.fixture(scope="module")
def dens():
    if not Path(f"{STEM}.fchk").exists():
        pytest.skip("stored water fchk not present")
    return hd.load_density(f"{STEM}.fchk", preset="fine", nrad=150)


@pytest.fixture(scope="module")
def becke(dens):
    model, _ = hd.partition(dens, "becke", lmax=4)
    return model


def test_becke_is_registered():
    assert "becke" in hd.METHODS and "becke" in hd.NON_STOCKHOLDER


def test_becke_satisfies_the_sum_rule(becke):
    total = from_json(f"{STEM}_total.json")
    summed = becke.total(total.positions[0], 4).Q[0]
    for l in range(5):
        sl = slice(l * l, (l + 1) ** 2)
        scale = max(1.0, np.max(np.abs(total.Q[0, sl])))
        assert np.max(np.abs(summed[sl] - total.Q[0, sl])) < 1e-2 * scale, l


def test_becke_charges_are_small_and_neutral(becke):
    q = becke.Q[:, 0]
    assert abs(q.sum()) < 1e-4
    assert -0.3 < q[0] < -0.1            # O: about -0.16 e, versus -0.86 e from MBIS


def test_stored_becke_file_is_reproduced(becke):
    stored = from_json(f"{STEM}_becke.json")
    assert np.allclose(stored.Q, becke.Q, atol=1e-6)


def test_becke_weights_match_qc_grid(dens):
    """dmtools' numpy Becke weights equal those horton-part gets from qc-grid."""
    from grid.becke import BeckeWeights
    radii = {int(z): hd.BECKE_RADII_ANGSTROM[int(z)] / 0.529177210903 for z in dens.numbers}
    bw = BeckeWeights(radii, 3)
    pts = dens.coordinates.mean(axis=0) + np.random.default_rng(0).normal(size=(500, 3)) * 2.0
    ref = np.column_stack([bw.compute_atom_weight(pts, dens.coordinates, dens.numbers, a)
                           for a in range(len(dens.numbers))])
    assert np.allclose(hd.becke_weights_at(dens.coordinates, dens.numbers, pts), ref, atol=1e-12)


def test_becke_weights_are_used_inside_horton_part(dens):
    """The weights horton-part stores on each atomic grid are the dmtools Becke weights."""
    _, part = hd.partition(dens, "becke", lmax=1)
    grid0 = part.get_grid(0)
    stored = np.asarray(part.cache.load("at_weights_0"))
    mine = hd.becke_weights_at(dens.coordinates, dens.numbers, grid0.points)[:, 0]
    assert np.allclose(stored, mine, atol=1e-10)


def test_weights_from_stored_profiles_match_horton_part(dens):
    """Precomputed-mode stockholder weights (from stored profiles) agree with the live MBIS object."""
    model, part = hd.partition(dens, "mbis", lmax=1)
    pts = dens.coordinates.mean(axis=0) + np.random.default_rng(1).normal(size=(300, 3)) * 1.5
    assert np.allclose(hd.stockholder_weights_from_profiles(model, pts), hd.aim_weights_at(part, pts), atol=2e-3)


def test_exact_esp_matches_total_moments_far_away(dens):
    """The analytic ESP (gbasis) equals the potential of the Psi4 total moments far from the molecule."""
    from dmtools.potential import multipole_potential
    total = from_json(f"{STEM}_total.json")
    rng = np.random.default_rng(3)
    u = rng.normal(size=(20, 3)); u /= np.linalg.norm(u, axis=1)[:, None]
    pts = total.positions[0] + 25.0 * u                     # 25 bohr from the centre of mass
    V = dens.esp_at(pts)
    assert np.allclose(V, multipole_potential(total, pts), rtol=0, atol=2e-6)


def test_robustness_variant_spec():
    import importlib.util
    spec = importlib.util.spec_from_file_location("rd", Path(__file__).resolve().parents[1] / "scripts" / "robustness_data.py")
    rd = importlib.util.module_from_spec(spec); spec.loader.exec_module(rd)
    assert rd.variant_spec("lisa:slater") == ("lisa-slater", "lisa", {"basis_func": "slater"})
    assert rd.variant_spec("lisa:/x/set2.json")[0] == "lisa-set2"
    assert rd.variant_spec("mbis") == ("mbis", "mbis", {})
    assert rd.grid_tag("fine:150") == ("fine-150", "fine", 150)


def test_set2_library_basis_converts_and_loads():
    """The CamCASP set2 files convert to the JSON in the library, and horton-part reads it."""
    import importlib.util
    import json
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("cb", root / "scripts" / "camcasp_basis_to_json.py")
    cb = importlib.util.module_from_spec(spec); spec.loader.exec_module(cb)
    data, skipped = cb.convert(root / "data" / "lisa_bases" / "camcasp_isa_set2", "set2")
    stored = json.loads((root / "data" / "lisa_bases" / "set2.json").read_text())
    assert data["elements"] == stored["elements"]
    assert set(skipped) == {"X", "Y", "Y-a"}
    assert stored["elements"]["1"]["exponents"] == [32.0, 16.0, 8.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.125]
    from horton_part.core.basis import load_params
    orders, exps, inits = load_params(str(root / "data" / "lisa_bases" / "set2.json"))
    assert np.all(orders[8] == 2) and len(exps[8]) == 12 and np.isclose(inits[8].sum(), 8.0)


def test_lisa_defaults_to_set2(dens):
    model, _ = hd.partition(dens, "lisa", lmax=1)
    assert model.meta["lisa_basis"] == "set2"
    isa, _ = hd.partition(dens, "isa", lmax=1)
    assert np.allclose(model.Q[:, 0], isa.Q[:, 0], atol=5e-3)     # set2 L-ISA is close to ISA
