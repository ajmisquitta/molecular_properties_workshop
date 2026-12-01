"""Tests for dmtools.moments: shifting, rotation, totals of distributed models."""

import math

import numpy as np
import pytest

from dmtools import harmonics as h
from dmtools import moments as M
from dmtools.moments import SiteMultipoles

rng = np.random.default_rng(42)


def random_rotation():
    A = rng.normal(size=(3, 3))
    Qm, R = np.linalg.qr(A)
    Qm = Qm @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Qm) < 0:
        Qm[:, 0] *= -1
    return Qm


def cluster(n=8, spread=0.6, neutral=False):
    q = rng.normal(size=n)
    if neutral:
        q -= q.mean()
    return q, rng.normal(size=(n, 3)) * spread


def rot_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


# --------------------------------------------------------------------------
# Shifting
# --------------------------------------------------------------------------

@pytest.mark.parametrize("lmax", [1, 2, 4, 6])
def test_shift_matches_direct(lmax):
    q, pos = cluster()
    a = rng.normal(size=3)          # site position
    O = rng.normal(size=3)          # new origin
    Q_site = M.point_charge_moments(q, pos + a, origin=a, lmax=lmax)
    Q_direct = M.point_charge_moments(q, pos + a, origin=O, lmax=lmax)
    np.testing.assert_allclose(M.shift(Q_site, a - O), Q_direct, rtol=1e-10, atol=1e-10)


def test_shift_low_rank_formula():
    """Q'_1 = mu + q d (components ordered z, x, y)."""
    Q = np.zeros(4)
    Q[0], Q[1:] = 0.7, [0.1, -0.2, 0.3]
    d = np.array([1.0, 2.0, -0.5])
    Qp = M.shift(Q, d)
    np.testing.assert_allclose(Qp[1:], Q[1:] + 0.7 * np.array([d[2], d[0], d[1]]))


def test_shift_composition_and_inverse():
    Q = rng.normal(size=h.ncomp(4))
    d1, d2 = rng.normal(size=(2, 3))
    np.testing.assert_allclose(M.shift(M.shift(Q, d1), d2), M.shift(Q, d1 + d2), atol=1e-10)
    np.testing.assert_allclose(M.shift(M.shift(Q, d1), -d1), Q, atol=1e-10)


def test_first_nonzero_moment_is_origin_independent():
    # neutral: dipole is invariant
    q, pos = cluster(neutral=True)
    Q = M.point_charge_moments(q, pos, lmax=3)
    Qs = M.shift(Q, rng.normal(size=3))
    np.testing.assert_allclose(Qs[1:4], Q[1:4], atol=1e-12)
    assert not np.allclose(Qs[4:9], Q[4:9])
    # neutral and dipole-free (quadrupolar, CO2-like): quadrupole invariant
    qq = np.array([-1.0, 2.0, -1.0])
    pp = np.array([[0, 0, -1.2], [0, 0, 0], [0, 0, 1.2]])
    Q = M.point_charge_moments(qq, pp, lmax=3)
    Qs = M.shift(Q, rng.normal(size=3))
    np.testing.assert_allclose(Qs[4:9], Q[4:9], atol=1e-12)


def test_shift_matrix_block_lower_triangular():
    W = M.shift_matrix(rng.normal(size=3), 4)
    for l in range(5):
        assert np.allclose(W[l * l:(l + 1) ** 2, (l + 1) ** 2:], 0.0)
        np.testing.assert_allclose(W[l * l:(l + 1) ** 2, l * l:(l + 1) ** 2], np.eye(2 * l + 1), atol=1e-12)


# --------------------------------------------------------------------------
# Totals of distributed models
# --------------------------------------------------------------------------

def three_site_model(lmax=4):
    """Split a point-charge 'molecule' into three 'atoms' with their own moments."""
    centres = np.array([[0.0, 0.0, 0.2], [0.0, 1.4, -0.9], [0.0, -1.4, -0.9]])
    sites_Q, all_q, all_p = [], [], []
    for c in centres:
        q, p = cluster(n=5, spread=0.3)
        all_q.append(q)
        all_p.append(p + c)
        sites_Q.append(M.point_charge_moments(q, p + c, origin=c, lmax=lmax))
    sm = SiteMultipoles(["O", "H1", "H2"], centres, np.array(sites_Q), lmax)
    return sm, np.concatenate(all_q), np.vstack(all_p)


def test_total_equals_direct_moments():
    sm, q, p = three_site_model()
    O = np.array([0.1, -0.2, 0.05])
    tot = sm.total(O)
    np.testing.assert_allclose(tot.Q[0], M.point_charge_moments(q, p, origin=O, lmax=4), atol=1e-10)
    assert tot.nsite == 1 and tot.labels == ["total"]
    np.testing.assert_allclose(tot.positions[0], O)


def test_total_lower_rank_and_charge():
    sm, q, p = three_site_model()
    tot2 = sm.total(np.zeros(3), lmax=2)
    assert tot2.lmax == 2 and tot2.Q.shape == (1, 9)
    assert sm.charge == pytest.approx(q.sum())


# --------------------------------------------------------------------------
# Rotation
# --------------------------------------------------------------------------

def test_rotation_matrices_orthogonal_and_l1():
    R = random_rotation()
    Ds = M.rotation_matrices(R, 6)
    for l, D in enumerate(Ds):
        np.testing.assert_allclose(D @ D.T, np.eye(2 * l + 1), atol=1e-10)
    # rank 1 is the Cartesian rotation in the (z, x, y) ordering
    perm = [2, 0, 1]
    np.testing.assert_allclose(Ds[1], R[np.ix_(perm, perm)], atol=1e-12)


def test_rotation_matches_direct():
    q, pos = cluster()
    R = random_rotation()
    Q = M.point_charge_moments(q, pos, lmax=6)
    Q_rot_direct = M.point_charge_moments(q, pos @ R.T, lmax=6)
    sm = SiteMultipoles(["c"], [[0, 0, 0]], Q[None, :], 6)
    np.testing.assert_allclose(sm.rotate(R).Q[0], Q_rot_direct, atol=1e-9)


def test_rotation_about_z_mixes_only_same_m():
    """Rotation by a about z: (Q_lmc, Q_lms) rotate by angle m*a; Q_l0 unchanged."""
    a = 0.37
    Q = rng.normal(size=h.ncomp(4))
    sm = SiteMultipoles(["c"], [[0, 0, 0]], Q[None, :], 4)
    Qr = sm.rotate(rot_z(a)).Q[0]
    for l in range(5):
        assert Qr[h.index(l, 0)] == pytest.approx(Q[h.index(l, 0)])
        for m in range(1, l + 1):
            c, s = Q[h.index(l, m, "c")], Q[h.index(l, m, "s")]
            assert Qr[h.index(l, m, "c")] == pytest.approx(math.cos(m * a) * c - math.sin(m * a) * s)
            assert Qr[h.index(l, m, "s")] == pytest.approx(math.sin(m * a) * c + math.cos(m * a) * s)


def test_rotation_preserves_rank_magnitudes_and_composes():
    Q = rng.normal(size=h.ncomp(4))
    sm = SiteMultipoles(["c"], [[0, 0, 0]], Q[None, :], 4)
    R1, R2 = random_rotation(), random_rotation()
    np.testing.assert_allclose(M.rank_magnitudes(sm.rotate(R1).Q), M.rank_magnitudes(sm.Q), atol=1e-10)
    np.testing.assert_allclose(sm.rotate(R1).rotate(R2).Q, sm.rotate(R2 @ R1).Q, atol=1e-9)


def test_rotating_distributed_model_about_centre():
    sm, q, p = three_site_model()
    R = random_rotation()
    c = np.array([0.3, -0.1, 0.4])
    rot = sm.rotate(R, center=c)
    p_rot = (p - c) @ R.T + c
    O = np.array([0.0, 0.5, 0.0])
    np.testing.assert_allclose(rot.total(O).Q[0], M.point_charge_moments(q, p_rot, origin=O, lmax=4), atol=1e-9)


def test_rotation_rejects_non_orthogonal():
    with pytest.raises(ValueError):
        M.rotation_matrices(np.diag([1.0, 2.0, 1.0]), 2)


# --------------------------------------------------------------------------
# Container behaviour
# --------------------------------------------------------------------------

def test_translate_moves_sites_only():
    sm, q, p = three_site_model()
    d = np.array([0.0, 0.0, 5.0])
    tr = sm.translate(d)
    np.testing.assert_allclose(tr.Q, sm.Q)
    np.testing.assert_allclose(tr.positions, sm.positions + d)
    np.testing.assert_allclose(tr.total(d).Q, sm.total(np.zeros(3)).Q, atol=1e-10)


def test_truncate_copy_moment_and_validation():
    sm, _, _ = three_site_model()
    t = sm.truncate(2)
    assert t.Q.shape == (3, 9) and t.lmax == 2
    with pytest.raises(ValueError):
        sm.truncate(5)
    c = sm.copy()
    c.Q[0, 0] = 99.0
    assert sm.Q[0, 0] != 99.0
    assert sm.moment("H1", "21c") == sm.Q[1, h.index(2, 1, "c")]
    assert "O" in sm.table(lmax=1)
    with pytest.raises(ValueError):
        SiteMultipoles(["a", "b"], np.zeros((2, 3)), np.zeros((2, 4)), lmax=2)


def test_from_point_charges_total():
    q, p = cluster(n=4)
    sm = SiteMultipoles.from_point_charges(q, p, lmax=3)
    np.testing.assert_allclose(sm.total(np.zeros(3)).Q[0], M.point_charge_moments(q, p, lmax=3), atol=1e-12)


def test_extend_pads_with_zeros_and_total_matches_point_charges():
    q, p = cluster(n=5)
    sm = SiteMultipoles.from_point_charges(q, p, lmax=0)
    big = sm.extend(6)
    assert big.lmax == 6 and np.all(big.Q[:, 1:] == 0.0)
    np.testing.assert_allclose(big.total(np.zeros(3)).Q[0], M.point_charge_moments(q, p, lmax=6), atol=1e-10)
    with pytest.raises(ValueError):
        big.extend(3)


def test_total_beyond_site_rank_uses_zero_higher_moments():
    """A charges-only model still has a molecular dipole and quadrupole about another origin."""
    pos = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    m = SiteMultipoles.from_point_charges([1.0, -1.0], pos, lmax=0)
    t = m.total([0.0, 0.0, 0.0], lmax=2)
    assert t.lmax == 2
    assert np.isclose(t.Q[0, 1], 2.0)                    # Q10 = sum q z = 2
    assert np.allclose(t.Q[0], m.extend(2).total([0, 0, 0], 2).Q[0])


def test_neutralised_removes_net_charge_only():
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    m = SiteMultipoles.from_point_charges([-0.8, 0.4, 0.4003], pos, lmax=2)
    n = m.neutralised()
    assert abs(n.Q[:, 0].sum()) < 1e-15
    assert np.allclose(n.Q[:, 1:], m.Q[:, 1:])
    assert np.isclose(n.meta["neutralised"], 3e-4)


def test_radial_population_on_log_grid():
    """Populations of Slater shells integrated on the pro-atom grid (an oxygen 1s shell is the hard case)."""
    from dmtools.horton_driver import PROATOM_R, radial_population
    for N, S in [(1.64, 17.66), (7.22, 2.44), (0.57, 2.78)]:
        rho = N * S**3 * np.exp(-S * PROATOM_R) / (8 * np.pi)
        assert abs(radial_population(PROATOM_R, rho) - N) < 1e-5
