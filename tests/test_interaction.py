"""Tests for dmtools.interaction."""

import numpy as np
import pytest

from dmtools import harmonics as h
from dmtools import moments as M
from dmtools.interaction import (T_matrix, coulomb_derivatives, interaction_by_rank,
                                 interaction_by_site_pair, interaction_energy,
                                 interaction_terms, point_charge_energy)
from dmtools.moments import SiteMultipoles

rng = np.random.default_rng(2026)


def random_rotation():
    Qm, R = np.linalg.qr(rng.normal(size=(3, 3)))
    Qm = Qm @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Qm) < 0:
        Qm[:, 0] *= -1
    return Qm


def cluster(n=6, spread=0.5, centre=(0, 0, 0), neutral=True):
    q = rng.normal(size=n)
    if neutral:
        q -= q.mean()
    return q, rng.normal(size=(n, 3)) * spread + np.asarray(centre, dtype=float)


def single_centre(q, pos, origin, lmax):
    Q = M.point_charge_moments(q, pos, origin=origin, lmax=lmax)
    return SiteMultipoles(["c"], [origin], Q[None, :], lmax)


# --------------------------------------------------------------------------
# Derivatives of 1/R and the T functions
# --------------------------------------------------------------------------

def test_coulomb_derivatives_low_order_and_laplace():
    R = np.array([0.7, -1.1, 0.4])
    X, Y, Z = R
    r = np.linalg.norm(R)
    D = coulomb_derivatives(R, 6)
    assert D[(0, 0, 0)][0] == pytest.approx(1 / r)
    assert D[(1, 0, 0)][0] == pytest.approx(-X / r**3)
    assert D[(1, 1, 0)][0] == pytest.approx(3 * X * Y / r**5)
    assert D[(2, 0, 0)][0] == pytest.approx((3 * X * X - r * r) / r**5)
    assert D[(1, 1, 1)][0] == pytest.approx(-15 * X * Y * Z / r**7)
    # 1/R is harmonic: every Laplacian of a derivative vanishes
    for (i, j, k) in [key for key in D if sum(key) <= 4]:
        lap = D[(i + 2, j, k)] + D[(i, j + 2, k)] + D[(i, j, k + 2)]
        assert abs(lap[0]) < 1e-10


def test_coulomb_derivatives_finite_difference():
    R = np.array([1.3, 0.2, -0.8])
    D = coulomb_derivatives(R, 4)
    eps = 1e-5
    for key in [(2, 1, 0), (0, 2, 1), (1, 1, 1)]:
        # numerical d/dX of the (key - e_x) derivative ... use d/dZ where needed
        d = 0 if key[0] > 0 else 2
        lower = list(key)
        lower[d] -= 1
        lower = tuple(lower)
        e = np.zeros(3)
        e[d] = eps
        num = (coulomb_derivatives(R + e, 4)[lower] - coulomb_derivatives(R - e, 4)[lower]) / (2 * eps)
        assert num[0] == pytest.approx(D[key][0], rel=1e-6)


def test_T_low_rank_hand_values():
    R = np.array([0.3, -0.4, 1.2])
    X, Y, Z = R
    r = np.linalg.norm(R)
    T = T_matrix(R, 2, 2)
    assert T[0, 0] == pytest.approx(1 / r)
    assert T[0, 1] == pytest.approx(-Z / r**3)          # charge a, dipole_z b
    assert T[1, 0] == pytest.approx(+Z / r**3)          # dipole_z a, charge b
    assert T[0, 2] == pytest.approx(-X / r**3)          # Q11c = mu_x
    assert T[0, 4] == pytest.approx((3 * Z**2 - r**2) / (2 * r**5))


def test_dipole_dipole_and_charge_dipole_cartesian():
    R = np.array([0.5, 1.0, 3.0])
    r = np.linalg.norm(R)
    Rh = R / r
    muA, muB = rng.normal(size=(2, 3))
    qA, qB = 0.3, -0.7
    A = SiteMultipoles(["a"], [[0, 0, 0]], [[qA, muA[2], muA[0], muA[1]]], 1)
    B = SiteMultipoles(["b"], [R], [[qB, muB[2], muB[0], muB[1]]], 1)
    E = interaction_by_rank(A, B)
    assert E[0, 0] == pytest.approx(qA * qB / r)
    assert E[0, 1] == pytest.approx(-qA * muB @ R / r**3)
    assert E[1, 0] == pytest.approx(+qB * muA @ R / r**3)
    assert E[1, 1] == pytest.approx((muA @ muB - 3 * (muA @ Rh) * (muB @ Rh)) / r**3)


def test_T_symmetry_under_exchange():
    """T^{ab}_{tu}(R) = T^{ba}_{ut}(-R): swapping the molecules."""
    R = rng.normal(size=3) * 2
    T = T_matrix(R, 3, 2)
    Tswap = T_matrix(-R, 2, 3)
    np.testing.assert_allclose(T, Tswap.T, atol=1e-12)


def test_T_vectorised_matches_single():
    Rs = rng.normal(size=(4, 3)) * 3
    Tv = T_matrix(Rs, 2, 3)
    for p in range(4):
        np.testing.assert_allclose(Tv[p], T_matrix(Rs[p], 2, 3), atol=1e-14)


# --------------------------------------------------------------------------
# Energies against exact Coulomb sums
# --------------------------------------------------------------------------

def test_single_centre_converges_to_exact():
    qA, pA = cluster()
    qB, pB = cluster(centre=(1.0, -2.0, 6.0))
    exact = point_charge_energy(qA, pA, qB, pB)
    errs = []
    for L in range(1, 9):
        A = single_centre(qA, pA, np.zeros(3), L)
        B = single_centre(qB, pB, np.array([1.0, -2.0, 6.0]), L)
        errs.append(abs(interaction_energy(A, B, truncation="total", L=L + 1) - exact))
    # geometric convergence: (r_A + r_B)/R ~ 0.3 here, so ~5 decades by L = 8
    assert errs[-1] < 1e-4 * abs(exact)
    assert errs[-1] < 1e-3 * errs[0]


def test_per_site_and_total_truncations_both_converge():
    qA, pA = cluster()
    cB = np.array([0.0, 0.0, 7.0])
    qB, pB = cluster(centre=cB)
    exact = point_charge_energy(qA, pA, qB, pB)
    A = single_centre(qA, pA, np.zeros(3), 10)
    B = single_centre(qB, pB, cB, 10)
    assert interaction_energy(A, B, truncation="per_site") == pytest.approx(exact, rel=1e-7)
    # 'total' keeps fewer terms (l1 + l2 <= 11) than 'per_site' at lmax = 10
    assert interaction_energy(A, B, truncation="total", L=11) == pytest.approx(exact, rel=1e-5)
    # at low rank the two schemes differ
    assert interaction_energy(A, B, lmax=2) != pytest.approx(interaction_energy(A, B, truncation="total", L=2))


def three_atom(centre, lmax, rot=None):
    centres = np.array([[0.0, 0.0, 0.0], [0.0, 1.5, -1.1], [0.0, -1.5, -1.1]])
    if rot is not None:
        centres = centres @ rot.T
    centres = centres + centre
    qs, ps, Qs = [], [], []
    for c in centres:
        q, p = cluster(n=4, spread=0.25, centre=c, neutral=False)
        qs.append(q)
        ps.append(p)
        Qs.append(M.point_charge_moments(q, p, origin=c, lmax=lmax))
    return SiteMultipoles(["O", "H1", "H2"], centres, np.array(Qs), lmax), np.concatenate(qs), np.vstack(ps)


def test_distributed_model_converges_where_single_centre_fails():
    """At short range DM converges to the exact energy; SC does not improve with rank."""
    L = 6
    A, qA, pA = three_atom(np.zeros(3), L)
    B, qB, pB = three_atom(np.array([0.0, 0.0, 4.5]), L, rot=random_rotation())
    exact = point_charge_energy(qA, pA, qB, pB)
    e_dm = abs(interaction_energy(A, B) - exact)
    scA, scB = A.total(np.zeros(3)), B.total(np.array([0.0, 0.0, 4.5]))
    e_sc = abs(interaction_energy(scA, scB) - exact)
    assert e_dm < 1e-4 * abs(exact)
    assert e_sc > 10 * e_dm


def test_invariance_rotation_translation_exchange():
    L = 4
    A, _, _ = three_atom(np.zeros(3), L)
    B, _, _ = three_atom(np.array([0.5, 0.0, 6.0]), L, rot=random_rotation())
    U = interaction_energy(A, B)
    R = random_rotation()
    c = rng.normal(size=3)
    assert interaction_energy(A.rotate(R, c), B.rotate(R, c)) == pytest.approx(U, rel=1e-10)
    d = rng.normal(size=3) * 10
    assert interaction_energy(A.translate(d), B.translate(d)) == pytest.approx(U, rel=1e-12)
    assert interaction_energy(B, A) == pytest.approx(U, rel=1e-12)


def test_decompositions_and_rank_limits():
    A, _, _ = three_atom(np.zeros(3), 4)
    B, _, _ = three_atom(np.array([0.0, 0.0, 6.0]), 4)
    U = interaction_energy(A, B)
    E = interaction_terms(A, B)
    assert E.shape == (3, 3, 5, 5)
    assert E.sum() == pytest.approx(U)
    assert interaction_by_rank(A, B).sum() == pytest.approx(U)
    assert interaction_by_site_pair(A, B).sum() == pytest.approx(U)
    assert interaction_energy(A, B, lmax=2) == pytest.approx(interaction_by_rank(A, B)[:3, :3].sum())
    assert interaction_energy(A, B, lmaxA=1, lmaxB=3) == pytest.approx(interaction_by_rank(A, B)[:2, :4].sum())
    with pytest.raises(ValueError):
        interaction_energy(A, B, lmax=6)
    with pytest.raises(ValueError):
        interaction_energy(A, B, truncation="bogus")


def test_spherical_neutral_atoms_have_zero_multipole_energy():
    """Ne-like atoms: all Q_lk = 0, so U_mult = 0 for every rank (penetration is all there is)."""
    A = SiteMultipoles(["Ne"], [[0, 0, 0]], np.zeros((1, h.ncomp(4))), 4)
    B = A.translate([0, 0, 5.8])
    assert interaction_energy(A, B) == 0.0


def test_coincident_sites_raise():
    A = SiteMultipoles(["a"], [[0, 0, 0]], [[1.0]], 0)
    with pytest.raises(ValueError):
        interaction_energy(A, A)
