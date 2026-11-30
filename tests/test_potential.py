"""Tests for dmtools.potential."""

import numpy as np
import pytest

from dmtools import moments as M
from dmtools.moments import SiteMultipoles
from dmtools.potential import multipole_potential, point_charge_potential

rng = np.random.default_rng(7)


def neutral_cluster(n=8, spread=0.5, centre=(0.0, 0.0, 0.0)):
    q = rng.normal(size=n)
    q -= q.mean()
    return q, rng.normal(size=(n, 3)) * spread + np.asarray(centre)


def single_centre(q, pos, lmax, origin=(0.0, 0.0, 0.0)):
    Q = M.point_charge_moments(q, pos, origin=origin, lmax=lmax)
    return SiteMultipoles(["c"], [origin], Q[None, :], lmax)


def directions(n=6):
    d = rng.normal(size=(n, 3))
    return d / np.linalg.norm(d, axis=1)[:, None]


def test_point_charge_and_dipole():
    m = SiteMultipoles(["q"], [[1.0, 0, 0]], [[0.5, 0, 0, 0]], 1)
    assert multipole_potential(m, [1.0, 0, 3.0]) == pytest.approx(0.5 / 3.0)
    # dipole mu = (0, 0, 0.3) at origin: V = mu . r / r^3
    m = SiteMultipoles(["d"], [[0, 0, 0]], [[0, 0.3, 0, 0]], 1)
    r = np.array([1.0, 2.0, 2.0])
    assert multipole_potential(m, r) == pytest.approx(0.3 * 2.0 / 27.0)


def test_converges_to_exact_far_away():
    q, pos = neutral_cluster()
    sc = single_centre(q, pos, 12)
    pts = 6.0 * directions()
    np.testing.assert_allclose(multipole_potential(sc, pts), point_charge_potential(q, pos, pts), rtol=1e-8)


@pytest.mark.parametrize("L", [1, 2, 3, 4])
def test_error_falls_off_as_r_to_minus_L_plus_2(L):
    """Truncation error of the single-centre expansion ~ r^-(L+2)."""
    q, pos = neutral_cluster()
    sc = single_centre(q, pos, L)
    u = directions(1)[0]
    errs = []
    for r in (40.0, 80.0):
        p = r * u
        errs.append(abs(multipole_potential(sc, p) - point_charge_potential(q, pos, p)))
    slope = np.log(errs[1] / errs[0]) / np.log(2.0)
    assert slope == pytest.approx(-(L + 2), abs=0.15)


def three_atom_model(lmax):
    centres = np.array([[0.0, 0.0, 0.0], [0.0, 1.5, -1.1], [0.0, -1.5, -1.1]])
    qs, ps, Qs = [], [], []
    for c in centres:
        q, p = neutral_cluster(n=5, spread=0.25, centre=c)
        q = q + rng.normal() * 0.3 / 5      # give each 'atom' a small net charge
        qs.append(q)
        ps.append(p)
        Qs.append(M.point_charge_moments(q, p, origin=c, lmax=lmax))
    sm = SiteMultipoles(["O", "H1", "H2"], centres, np.array(Qs), lmax)
    return sm, np.concatenate(qs), np.vstack(ps)


def test_distributed_beats_single_centre_close_in():
    """Near the 'molecule' the distributed model is far more accurate at equal rank."""
    L = 4
    dm, q, pos = three_atom_model(L)
    sc = dm.total(np.zeros(3))
    pts = 3.0 * directions(40)          # r = 3 bohr: inside the single-centre sphere
    exact = point_charge_potential(q, pos, pts)
    err_dm = np.sqrt(np.mean((multipole_potential(dm, pts) - exact) ** 2))
    err_sc = np.sqrt(np.mean((multipole_potential(sc, pts) - exact) ** 2))
    assert err_dm < 0.05 * err_sc
    # and far away the two models agree
    far = 50.0 * directions(5)
    np.testing.assert_allclose(multipole_potential(dm, far), multipole_potential(sc, far), rtol=1e-6)


def test_by_rank_and_by_site_decompositions():
    dm, _, _ = three_atom_model(3)
    pts = 4.0 * directions(5)
    V = multipole_potential(dm, pts)
    np.testing.assert_allclose(multipole_potential(dm, pts, by_rank=True).sum(axis=1), V)
    np.testing.assert_allclose(multipole_potential(dm, pts, by_site=True).sum(axis=1), V)
    both = multipole_potential(dm, pts, by_rank=True, by_site=True)
    assert both.shape == (5, 3, 4)
    np.testing.assert_allclose(both.sum(axis=(1, 2)), V)
    # lower lmax = partial sum over ranks
    np.testing.assert_allclose(multipole_potential(dm, pts, lmax=1),
                               multipole_potential(dm, pts, by_rank=True)[:, :2].sum(axis=1))


def test_rotation_consistency():
    dm, _, _ = three_atom_model(4)
    A = rng.normal(size=(3, 3))
    R, _ = np.linalg.qr(A)
    if np.linalg.det(R) < 0:
        R[:, 0] *= -1
    pts = 5.0 * directions(5)
    np.testing.assert_allclose(multipole_potential(dm.rotate(R), pts @ R.T), multipole_potential(dm, pts), rtol=1e-9)


def test_errors():
    m = SiteMultipoles(["q"], [[0, 0, 0]], [[1.0]], 0)
    with pytest.raises(ValueError):
        multipole_potential(m, [0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        multipole_potential(m, [1.0, 0, 0], lmax=2)
    with pytest.raises(ValueError):
        point_charge_potential([1.0], [[0, 0, 0]], [0, 0, 0])
