"""Tests for dmtools.harmonics against Stone (2013), App. B, and exact identities."""

import math

import numpy as np
import pytest

from dmtools import harmonics as h

rng = np.random.default_rng(20261130)
S3 = math.sqrt(3.0)


# --------------------------------------------------------------------------
# Labels and indexing
# --------------------------------------------------------------------------

def test_labels_and_index_roundtrip():
    labs = h.labels(4)
    assert labs[:9] == ["00", "10", "11c", "11s", "20", "21c", "21s", "22c", "22s"]
    assert len(labs) == h.ncomp(4) == 25
    for i, lab in enumerate(labs):
        l, m, cs = h.parse_label(lab)
        assert h.index(l, m, cs) == i
        assert h.label(l, m, cs) == lab


# --------------------------------------------------------------------------
# Explicit forms (Stone, App. B)
# --------------------------------------------------------------------------

def stone_table(x, y, z):
    """Closed forms of R_lk for l <= 3 and selected l = 4 components."""
    r2 = x * x + y * y + z * z
    return {
        "00": 1.0,
        "10": z, "11c": x, "11s": y,
        "20": 0.5 * (3 * z * z - r2),
        "21c": S3 * x * z, "21s": S3 * y * z,
        "22c": 0.5 * S3 * (x * x - y * y), "22s": S3 * x * y,
        "30": 0.5 * (5 * z**3 - 3 * z * r2),
        "31c": math.sqrt(3 / 8) * x * (5 * z * z - r2),
        "31s": math.sqrt(3 / 8) * y * (5 * z * z - r2),
        "32c": 0.5 * math.sqrt(15) * z * (x * x - y * y),
        "32s": math.sqrt(15) * x * y * z,
        "33c": math.sqrt(5 / 8) * x * (x * x - 3 * y * y),
        "33s": math.sqrt(5 / 8) * y * (3 * x * x - y * y),
        "40": (35 * z**4 - 30 * z * z * r2 + 3 * r2 * r2) / 8,
        "44c": math.sqrt(35) / 8 * (x**4 - 6 * x * x * y * y + y**4),
        "44s": math.sqrt(35) / 2 * x * y * (x * x - y * y),
    }


def test_explicit_forms_match_stone():
    pts = rng.normal(size=(20, 3))
    vals = h.regular(4, pts)
    labs = h.labels(4)
    for p, row in zip(pts, vals):
        ref = stone_table(*p)
        for lab, v in ref.items():
            assert row[labs.index(lab)] == pytest.approx(v, rel=1e-12, abs=1e-12), lab


def test_single_point_shape():
    assert h.regular(3, [0.1, 0.2, 0.3]).shape == (16,)
    assert h.regular(3, [[0.1, 0.2, 0.3]]).shape == (1, 16)


# --------------------------------------------------------------------------
# Identities that fix normalisation and phase for all l
# --------------------------------------------------------------------------

def legendre(l, c):
    return np.polynomial.legendre.legval(c, [0] * l + [1])


@pytest.mark.parametrize("l", range(0, 9))
def test_addition_theorem(l):
    """sum_k R_lk(r) R_lk(r') = r^l r'^l P_l(cos gamma)."""
    a, b = rng.normal(size=(2, 10, 3))
    Ra, Rb = h.regular(l, a), h.regular(l, b)
    sl = slice(l * l, (l + 1) ** 2)
    lhs = np.sum(Ra[:, sl] * Rb[:, sl], axis=1)
    ra, rb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    cosg = np.sum(a * b, axis=1) / (ra * rb)
    rhs = ra**l * rb**l * legendre(l, cosg)
    np.testing.assert_allclose(lhs, rhs, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("l", range(0, 9))
def test_harmonic(l):
    """Every R_lk is a homogeneous harmonic polynomial of degree l."""
    for l_, m, cs in [(l, 0, "")] + [(l, m, c) for m in range(1, l + 1) for c in "cs"]:
        coeffs = h.solid_harmonic_coeffs(l_, m, cs)
        assert all(sum(key) == l for key in coeffs)
        lap = {}
        for (i, j, k), c in coeffs.items():
            for d, n in enumerate((i, j, k)):
                if n >= 2:
                    key = [i, j, k]
                    key[d] -= 2
                    key = tuple(key)
                    lap[key] = lap.get(key, 0.0) + c * n * (n - 1)
        assert all(abs(v) < 1e-9 for v in lap.values()), (l_, m, cs)


def test_laplace_expansion_of_coulomb_kernel():
    """1/|r - r'| = sum_lk R_lk(r') I_lk(r) for r' < r (fixes I normalisation)."""
    L = 24
    rp = rng.normal(size=(5, 3))
    rp *= 0.6 / np.linalg.norm(rp, axis=1)[:, None]   # |r'| = 0.6
    r = rng.normal(size=(5, 3))
    r *= 2.0 / np.linalg.norm(r, axis=1)[:, None]     # |r| = 2   -> ratio 0.3
    series = np.sum(h.regular(L, rp) * h.irregular(L, r), axis=1)
    exact = 1.0 / np.linalg.norm(r - rp, axis=1)
    np.testing.assert_allclose(series, exact, rtol=1e-11)


def test_irregular_at_origin_raises():
    with pytest.raises(ValueError):
        h.irregular(2, [0.0, 0.0, 0.0])


# --------------------------------------------------------------------------
# Moments
# --------------------------------------------------------------------------

def point_charges(n=6, spread=0.7):
    q = rng.normal(size=n)
    pos = rng.normal(size=(n, 3)) * spread
    return q, pos


def raw_cartesian(q, pos, lmax):
    raw = {}
    for i in range(lmax + 1):
        for j in range(lmax + 1 - i):
            for k in range(lmax + 1 - i - j):
                raw[(i, j, k)] = float(np.sum(q * pos[:, 0] ** i * pos[:, 1] ** j * pos[:, 2] ** k))
    return raw


def test_cartesian_to_spherical_matches_direct():
    q, pos = point_charges()
    lmax = 4
    direct = q @ h.regular(lmax, pos)
    via_cart = h.cartesian_to_spherical(raw_cartesian(q, pos, lmax), lmax)
    np.testing.assert_allclose(via_cart, direct, rtol=1e-12, atol=1e-12)


def test_cartesian_to_spherical_missing_moment():
    with pytest.raises(KeyError):
        h.cartesian_to_spherical({(0, 0, 0): 1.0}, 1)


def test_rank2_cartesian_relations():
    q, pos = point_charges()
    Q = q @ h.regular(2, pos)
    mu = q @ pos
    r2 = np.sum(pos**2, axis=1)
    theta = 0.5 * np.einsum("i,ia,ib->ab", q, 3 * pos, pos) - 0.5 * np.sum(q * r2) * np.eye(3)
    np.testing.assert_allclose(h.spherical_from_cartesian_rank2(q.sum(), mu, theta), Q, atol=1e-12)
    q2, mu2, th2 = h.cartesian_rank2_from_spherical(Q)
    assert q2 == pytest.approx(q.sum())
    np.testing.assert_allclose(mu2, mu, atol=1e-12)
    np.testing.assert_allclose(th2, theta, atol=1e-12)
    # explicit Stone relations, e.g. Q21c = (2/sqrt3) Theta_xz
    assert Q[h.index(2, 1, "c")] == pytest.approx(2 / S3 * theta[0, 2])
    assert Q[h.index(2, 2, "c")] == pytest.approx((theta[0, 0] - theta[1, 1]) / S3)


def test_potential_of_point_charges_far_field():
    """V(r) = sum Q_lk I_lk(r) converges to the exact potential outside the charges."""
    q, pos = point_charges(spread=0.4)
    L = 16
    Q = q @ h.regular(L, pos)
    r = rng.normal(size=(4, 3))
    r *= 5.0 / np.linalg.norm(r, axis=1)[:, None]
    V_series = h.irregular(L, r) @ Q
    V_exact = np.array([np.sum(q / np.linalg.norm(p - pos, axis=1)) for p in r])
    np.testing.assert_allclose(V_series, V_exact, rtol=1e-9)
