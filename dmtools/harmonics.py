r"""Real regular and irregular solid harmonics in Stone's convention.

Conventions (Stone, *The Theory of Intermolecular Forces*, 2nd ed., App. B)
--------------------------------------------------------------------------
* Racah normalisation: R_lm(r) = r^l C_lm(theta, phi), with
  C_lm = sqrt(4 pi / (2l+1)) Y_lm, so that R_l0 = r^l P_l(cos theta).
* Real combinations, labelled kappa = 0, 1c, 1s, ..., lc, ls.  For m > 0

      R_lmc = sqrt(2 (l-m)!/(l+m)!) r^l P_l^m(cos theta) cos(m phi)
      R_lms = sqrt(2 (l-m)!/(l+m)!) r^l P_l^m(cos theta) sin(m phi)

  where P_l^m carries *no* Condon-Shortley phase, so that R_11c = x,
  R_11s = y, R_10 = z.
* Irregular solid harmonics: I_lk(r) = R_lk(r) / r^(2l+1).
* Storage order within rank l: [l0, l1c, l1s, l2c, l2s, ..., llc, lls];
  ranks are concatenated, so a set of moments up to rank L is a vector of
  length (L+1)^2.  Label strings are '00', '10', '11c', '11s', '20', ...

With these conventions the addition theorem reads

      sum_k R_lk(r) R_lk(r') = r^l r'^l P_l(cos gamma),

the Laplace expansion of the Coulomb kernel is

      1/|r - r'| = sum_lk R_lk(r') I_lk(r),      r' < r,

the multipole moments are Q_lk = \int rho(r) R_lk(r) d^3r and the potential
outside the charge distribution is V(r) = sum_lk Q_lk I_lk(r).

Implementation
--------------
Each R_lk is generated once as an exact polynomial in x, y, z (rational
coefficients times one square-root normalisation), stored as a dictionary
{(i, j, k): coefficient} for the monomial x^i y^j z^k.  Everything else
(evaluation, Cartesian -> spherical conversion of moments, and later the
interaction tensors) is built from these coefficients.
"""

from __future__ import annotations

import math
from fractions import Fraction
from functools import lru_cache

import numpy as np

__all__ = [
    "labels",
    "label",
    "index",
    "parse_label",
    "ncomp",
    "solid_harmonic_coeffs",
    "regular",
    "irregular",
    "cartesian_to_spherical",
    "spherical_from_cartesian_rank2",
    "cartesian_rank2_from_spherical",
]


# ---------------------------------------------------------------------------
# Labels and indexing
# ---------------------------------------------------------------------------

def label(l: int, m: int, cs: str = "") -> str:
    """Stone label for component (l, m, c/s): label(2, 1, 'c') -> '21c'."""
    if m == 0:
        return f"{l}0"
    if cs not in ("c", "s"):
        raise ValueError("for m > 0, cs must be 'c' or 's'")
    return f"{l}{m}{cs}"


def labels(lmax: int) -> list[str]:
    """All labels up to rank lmax in storage order: ['00','10','11c','11s',...]."""
    out = []
    for l in range(lmax + 1):
        out.append(label(l, 0))
        for m in range(1, l + 1):
            out.append(label(l, m, "c"))
            out.append(label(l, m, "s"))
    return out


def ncomp(lmax: int) -> int:
    """Number of components up to and including rank lmax: (lmax+1)^2."""
    return (lmax + 1) ** 2


def index(l: int, m: int = 0, cs: str = "") -> int:
    """Position of component (l, m, cs) in the storage vector."""
    if not 0 <= m <= l:
        raise ValueError(f"need 0 <= m <= l, got l={l}, m={m}")
    base = l * l
    if m == 0:
        return base
    return base + 2 * m - 1 + (1 if cs == "s" else 0)


def parse_label(lab: str) -> tuple[int, int, str]:
    """Inverse of :func:`label`.  Valid for l, m <= 9 (single-digit labels)."""
    lab = lab.strip()
    if lab.endswith(("c", "s")):
        return int(lab[0]), int(lab[1:-1]), lab[-1]
    if len(lab) == 2 and lab[1] == "0":
        return int(lab[0]), 0, ""
    raise ValueError(f"cannot parse multipole label {lab!r}")


# ---------------------------------------------------------------------------
# Exact polynomial coefficients
# ---------------------------------------------------------------------------

def _legendre_coeffs(l: int) -> dict[int, Fraction]:
    """P_l(c) = sum_n a_n c^n (exact)."""
    out: dict[int, Fraction] = {}
    for k in range(l // 2 + 1):
        n = l - 2 * k
        a = Fraction((-1) ** k * math.comb(l, k) * math.comb(2 * l - 2 * k, l), 2**l)
        out[n] = out.get(n, Fraction(0)) + a
    return out


def _r2_power(n: int) -> dict[tuple[int, int, int], int]:
    """(x^2 + y^2 + z^2)^n as {(i, j, k): integer coefficient}."""
    out = {}
    for a in range(n + 1):
        for b in range(n + 1 - a):
            c = n - a - b
            coef = math.factorial(n) // (math.factorial(a) * math.factorial(b) * math.factorial(c))
            out[(2 * a, 2 * b, 2 * c)] = coef
    return out


@lru_cache(maxsize=None)
def _exact_coeffs(l: int, m: int, cs: str) -> tuple[tuple[tuple[int, int, int], Fraction], ...]:
    """Rational part of R_lmk as a tuple of ((i,j,k), Fraction) pairs.

    R_lmk = norm(l, m) * sum (coefficient * x^i y^j z^k).
    """
    # m-th derivative of P_l: d^m/dc^m sum a_n c^n = sum a_n n!/(n-m)! c^(n-m)
    pl = _legendre_coeffs(l)
    dpl = {
        n - m: a * Fraction(math.factorial(n), math.factorial(n - m))
        for n, a in pl.items()
        if n >= m
    }
    # r^(l-m) * dP(z/r) = sum_p b_p z^p (r^2)^((l-m-p)/2)
    zr_poly: dict[tuple[int, int, int], Fraction] = {}
    for p, b in dpl.items():
        n = (l - m - p) // 2
        for (i, j, k), c in _r2_power(n).items():
            key = (i, j, k + p)
            zr_poly[key] = zr_poly.get(key, Fraction(0)) + b * c
    # (x + i y)^m: real part (cos) or imaginary part (sin)
    xy_poly: dict[tuple[int, int, int], int] = {}
    if m == 0:
        xy_poly[(0, 0, 0)] = 1
    else:
        for j in range(m + 1):
            if cs == "c" and j % 2 == 0:
                sign = (-1) ** (j // 2)
            elif cs == "s" and j % 2 == 1:
                sign = (-1) ** ((j - 1) // 2)
            else:
                continue
            xy_poly[(m - j, j, 0)] = sign * math.comb(m, j)
    # product
    prod: dict[tuple[int, int, int], Fraction] = {}
    for (i1, j1, k1), c1 in zr_poly.items():
        for (i2, j2, k2), c2 in xy_poly.items():
            key = (i1 + i2, j1 + j2, k1 + k2)
            prod[key] = prod.get(key, Fraction(0)) + c1 * c2
    return tuple(sorted((key, c) for key, c in prod.items() if c != 0))


def _norm(l: int, m: int) -> float:
    if m == 0:
        return 1.0
    return math.sqrt(2.0 * math.factorial(l - m) / math.factorial(l + m))


@lru_cache(maxsize=None)
def solid_harmonic_coeffs(l: int, m: int = 0, cs: str = "") -> dict[tuple[int, int, int], float]:
    """Monomial coefficients of R_lmk: {(i, j, k): c} with R = sum c x^i y^j z^k.

    Examples
    --------
    >>> solid_harmonic_coeffs(1, 1, 'c')
    {(1, 0, 0): 1.0}
    """
    if m == 0:
        cs = ""
    elif cs not in ("c", "s"):
        raise ValueError("for m > 0, cs must be 'c' or 's'")
    nrm = _norm(l, m)
    return {key: nrm * float(c) for key, c in _exact_coeffs(l, m, cs)}


def _components(lmax: int):
    """Yield (l, m, cs) in storage order."""
    for l in range(lmax + 1):
        yield l, 0, ""
        for m in range(1, l + 1):
            yield l, m, "c"
            yield l, m, "s"


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def regular(lmax: int, xyz) -> np.ndarray:
    """Regular solid harmonics R_lk at points xyz.

    Parameters
    ----------
    lmax : int
    xyz : array_like, shape (3,) or (npts, 3)

    Returns
    -------
    ndarray, shape ((lmax+1)^2,) or (npts, (lmax+1)^2), in storage order.
    """
    pts = np.asarray(xyz, dtype=float)
    single = pts.ndim == 1
    pts = np.atleast_2d(pts)
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    # powers up to lmax
    xp = np.ones((lmax + 1, len(pts)))
    yp = np.ones_like(xp)
    zp = np.ones_like(xp)
    for n in range(1, lmax + 1):
        xp[n] = xp[n - 1] * x
        yp[n] = yp[n - 1] * y
        zp[n] = zp[n - 1] * z
    out = np.zeros((len(pts), ncomp(lmax)))
    for col, (l, m, cs) in enumerate(_components(lmax)):
        acc = np.zeros(len(pts))
        for (i, j, k), c in solid_harmonic_coeffs(l, m, cs).items():
            acc += c * xp[i] * yp[j] * zp[k]
        out[:, col] = acc
    return out[0] if single else out


def irregular(lmax: int, xyz) -> np.ndarray:
    """Irregular solid harmonics I_lk(r) = R_lk(r) / r^(2l+1). Same shapes as :func:`regular`."""
    pts = np.asarray(xyz, dtype=float)
    single = pts.ndim == 1
    pts = np.atleast_2d(pts)
    r = np.linalg.norm(pts, axis=1)
    if np.any(r == 0.0):
        raise ValueError("irregular solid harmonics are singular at the origin")
    reg = regular(lmax, pts)
    lvec = np.array([l for l, _, _ in _components(lmax)])
    out = reg / r[:, None] ** (2 * lvec[None, :] + 1)
    return out[0] if single else out


# ---------------------------------------------------------------------------
# Cartesian <-> spherical moments
# ---------------------------------------------------------------------------

def cartesian_to_spherical(raw: dict[tuple[int, int, int], float], lmax: int) -> np.ndarray:
    """Spherical moments Q_lk from raw Cartesian moments.

    Parameters
    ----------
    raw : dict
        {(i, j, k): M_ijk} with M_ijk = \\int rho x^i y^j z^k d^3r (not traceless,
        no prefactors; this is what Psi4's OEProp reports and what one gets by
        direct integration).  All monomials with i+j+k <= lmax must be present.
    lmax : int

    Returns
    -------
    ndarray of length (lmax+1)^2 in storage order.

    Because R_lk is a homogeneous polynomial of degree l, Q_lk = sum c_ijk M_ijk
    exactly.
    """
    out = np.zeros(ncomp(lmax))
    for col, (l, m, cs) in enumerate(_components(lmax)):
        val = 0.0
        for key, c in solid_harmonic_coeffs(l, m, cs).items():
            if key not in raw:
                raise KeyError(f"raw Cartesian moment {key} needed for rank {l}")
            val += c * raw[key]
        out[col] = val
    return out


def spherical_from_cartesian_rank2(q: float, mu, theta) -> np.ndarray:
    """Q_lk (l <= 2) from charge q, dipole mu (3,) and Stone's traceless quadrupole Theta (3,3).

    Theta_ab = (1/2) \\int rho (3 r_a r_b - r^2 delta_ab).  Relations (Stone App. B):
    Q20 = Theta_zz, Q21c = (2/sqrt3) Theta_xz, Q21s = (2/sqrt3) Theta_yz,
    Q22c = (1/sqrt3)(Theta_xx - Theta_yy), Q22s = (2/sqrt3) Theta_xy.
    """
    mu = np.asarray(mu, dtype=float)
    th = np.asarray(theta, dtype=float)
    s3 = math.sqrt(3.0)
    return np.array([
        q,
        mu[2], mu[0], mu[1],
        th[2, 2],
        2.0 / s3 * th[0, 2],
        2.0 / s3 * th[1, 2],
        (th[0, 0] - th[1, 1]) / s3,
        2.0 / s3 * th[0, 1],
    ])


def cartesian_rank2_from_spherical(Q) -> tuple[float, np.ndarray, np.ndarray]:
    """Inverse of :func:`spherical_from_cartesian_rank2`: returns (q, mu, Theta)."""
    Q = np.asarray(Q, dtype=float)
    if Q.shape[0] < 9:
        raise ValueError("need at least the 9 components up to rank 2")
    s3 = math.sqrt(3.0)
    q = Q[0]
    mu = np.array([Q[2], Q[3], Q[1]])
    tzz = Q[4]
    txz = s3 / 2.0 * Q[5]
    tyz = s3 / 2.0 * Q[6]
    txy = s3 / 2.0 * Q[8]
    d = s3 * Q[7]              # Theta_xx - Theta_yy
    s = -tzz                   # Theta_xx + Theta_yy (traceless)
    txx = 0.5 * (s + d)
    tyy = 0.5 * (s - d)
    theta = np.array([[txx, txy, txz], [txy, tyy, tyz], [txz, tyz, tzz]])
    return q, mu, theta
