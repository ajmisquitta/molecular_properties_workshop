r"""Electrostatic interaction energy between two multipole models.

Notation (Stone, *The Theory of Intermolecular Forces*, 2nd ed., ch. 3)
----------------------------------------------------------------------
For sites a (molecule A) and b (molecule B) with moments Q^a_t, Q^b_u about
their own positions,

    U = sum_{a in A} sum_{b in B} sum_{t,u} Q^a_t T^{ab}_{tu} Q^b_u,

with t = (l1, k1), u = (l2, k2) and R = R_b - R_a.  The interaction
functions are generated from

    T^{ab}_{l1k1, l2k2}(R) = (-1)^l1 / [(2l1-1)!! (2l2-1)!!]
                             * R_{l1k1}(nabla) R_{l2k2}(nabla) (1/R),

which follows from Hobson's theorem, I_lk(r) = (-1)^l/(2l-1)!! R_lk(nabla)(1/r),
together with the Taylor expansion of the potential of a over the charge
distribution of b.  Low-rank cases:

    T_{00,00} = 1/R,   T_{00,10} = -R_z/R^3,   T_{10,00} = +R_z/R^3,
    T_{00,20} = (3 R_z^2 - R^2) / (2 R^5),

so for example U(q_a, mu_b) = -q_a mu_b . R / R^3.

Each term of rank pair (l1, l2) falls off as R^-(l1+l2+1).  Two truncation
schemes are offered:

* ``"per_site"`` (default): all terms with l1 <= L_A and l2 <= L_B;
* ``"total"``: all terms with l1 + l2 <= L (Stone's consistent truncation in
  powers of 1/R).

Implementation: the Cartesian derivatives d^i_x d^j_y d^k_z (1/R) are
generated with the recurrence for f_n = ((1/R) d/dR)^n (1/R) =
(-1)^n (2n-1)!!/R^(2n+1):

    T^(n)_{i+1,j,k} = X T^(n+1)_{i,j,k} + i T^(n+1)_{i-1,j,k}

(and likewise in y, z), then contracted with the polynomial coefficients of
the solid harmonics.  Everything is vectorised over site pairs.  Atomic units:
positions in bohr, energies in hartree.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from . import harmonics as h
from .moments import SiteMultipoles

__all__ = [
    "coulomb_derivatives",
    "T_matrix",
    "interaction_terms",
    "interaction_energy",
    "interaction_by_rank",
    "interaction_by_site_pair",
    "point_charge_energy",
]


def _dfact(n: int) -> int:
    """Double factorial with (-1)!! = 1."""
    return 1 if n <= 0 else n * _dfact(n - 2)


@lru_cache(maxsize=None)
def _monos_upto(n: int) -> tuple[tuple[int, int, int], ...]:
    """All monomial exponents (i, j, k) with i + j + k <= n, by increasing degree."""
    out = []
    for d in range(n + 1):
        for i in range(d, -1, -1):
            for j in range(d - i, -1, -1):
                out.append((i, j, d - i - j))
    return tuple(out)


def coulomb_derivatives(R, order: int) -> dict[tuple[int, int, int], np.ndarray]:
    """d^i/dX^i d^j/dY^j d^k/dZ^k (1/|R|) for all i+j+k <= order.

    Parameters
    ----------
    R : (3,) or (npair, 3) array of separation vectors (bohr)
    order : maximum total derivative order

    Returns
    -------
    dict {(i, j, k): array (npair,)}
    """
    R = np.atleast_2d(np.asarray(R, dtype=float))
    X, Y, Z = R[:, 0], R[:, 1], R[:, 2]
    r2 = X * X + Y * Y + Z * Z
    if np.any(r2 == 0.0):
        raise ValueError("zero separation: interaction functions are singular")
    rinv = 1.0 / np.sqrt(r2)
    # f_n(R) = (-1)^n (2n-1)!! / R^(2n+1)
    f = [rinv]
    for n in range(1, order + 1):
        f.append(f[-1] * (-(2 * n - 1)) * rinv * rinv)
    # T[n][(i,j,k)] for i+j+k <= order - n
    T = [dict() for _ in range(order + 1)]
    for n in range(order + 1):
        T[n][(0, 0, 0)] = f[n]
    comps = (X, Y, Z)
    for deg in range(1, order + 1):
        for n in range(order - deg + 1):
            for (i, j, k) in _monos_upto(deg)[len(_monos_upto(deg - 1)):]:
                # pick a direction to lower
                if i > 0:
                    d, lower = 0, (i - 1, j, k)
                elif j > 0:
                    d, lower = 1, (i, j - 1, k)
                else:
                    d, lower = 2, (i, j, k - 1)
                val = comps[d] * T[n + 1][lower]
                m = lower[d]
                if m > 0:
                    lower2 = list(lower)
                    lower2[d] -= 1
                    val = val + m * T[n + 1][tuple(lower2)]
                T[n][(i, j, k)] = val
    return T[0]


@lru_cache(maxsize=None)
def _coeff_matrix(lmax: int) -> tuple[np.ndarray, tuple]:
    """C[t, mono] = coefficient of monomial `mono` in R_t, for all t up to lmax."""
    monos = _monos_upto(lmax)
    pos = {m: i for i, m in enumerate(monos)}
    C = np.zeros((h.ncomp(lmax), len(monos)))
    row = 0
    for l in range(lmax + 1):
        for m in range(l + 1):
            for cs in ([""] if m == 0 else ["c", "s"]):
                for key, c in h.solid_harmonic_coeffs(l, m, cs).items():
                    C[row, pos[key]] = c
                row += 1
    return C, monos


@lru_cache(maxsize=None)
def _sum_index(l1max: int, l2max: int):
    """Monomials up to degree l1max + l2max, and idx[a, b] = position of m1[a] + m2[b] among them."""
    m1, m2 = _monos_upto(l1max), _monos_upto(l2max)
    order_monos = _monos_upto(l1max + l2max)
    pos = {m: i for i, m in enumerate(order_monos)}
    idx = np.array([[pos[(a[0] + b[0], a[1] + b[1], a[2] + b[2])] for b in m2] for a in m1], dtype=np.intp)
    return order_monos, idx


def T_matrix(R, l1max: int, l2max: int) -> np.ndarray:
    """Interaction functions T^{ab}_{tu}(R), R = R_b - R_a.

    Returns an array of shape (ncomp(l1max), ncomp(l2max)) for a single R,
    or (npair, ncomp(l1max), ncomp(l2max)) for an array of R.
    """
    R = np.asarray(R, dtype=float)
    single = R.ndim == 1
    R = np.atleast_2d(R)
    D = coulomb_derivatives(R, l1max + l2max)
    C1, _ = _coeff_matrix(l1max)
    C2, _ = _coeff_matrix(l2max)
    # Dmat[p, a, b] = d^(m1[a] + m2[b]) (1/R) for pair p, gathered with a cached index table
    order_monos, idx = _sum_index(l1max, l2max)
    Darr = np.stack([D[m] for m in order_monos], axis=1)          # (npair, nmono(l1max + l2max))
    Dmat = Darr[:, idx]                                           # (npair, nmono(l1max), nmono(l2max))
    s1 = np.array([(-1) ** l / _dfact(2 * l - 1) for l in range(l1max + 1) for _ in range(2 * l + 1)])
    s2 = np.array([1.0 / _dfact(2 * l - 1) for l in range(l2max + 1) for _ in range(2 * l + 1)])
    # T[p] = C1 @ Dmat[p] @ C2^T  (two matrix products; a single 4-index einsum is ~1000x slower at high rank)
    T = np.matmul(np.matmul(C1[None, :, :], Dmat), C2.T[None, :, :]) * s1[None, :, None] * s2[None, None, :]
    return T[0] if single else T


def _rank_blocks(lmax: int) -> list[slice]:
    return [slice(l * l, (l + 1) ** 2) for l in range(lmax + 1)]


def interaction_terms(A: SiteMultipoles, B: SiteMultipoles,
                      lmaxA: int | None = None, lmaxB: int | None = None) -> np.ndarray:
    """All contributions E[a, b, l1, l2] (hartree) from site pair (a, b) and rank pair (l1, l2)."""
    lA = A.lmax if lmaxA is None else lmaxA
    lB = B.lmax if lmaxB is None else lmaxB
    if lA > A.lmax or lB > B.lmax:
        raise ValueError("requested rank exceeds the rank held by the model")
    Rab = B.positions[None, :, :] - A.positions[:, None, :]         # (nA, nB, 3)
    T = T_matrix(Rab.reshape(-1, 3), lA, lB).reshape(A.nsite, B.nsite, h.ncomp(lA), h.ncomp(lB))
    QA = A.Q[:, : h.ncomp(lA)]
    QB = B.Q[:, : h.ncomp(lB)]
    full = np.einsum("at,abtu,bu->abtu", QA, T, QB)
    out = np.zeros((A.nsite, B.nsite, lA + 1, lB + 1))
    for l1, s1 in enumerate(_rank_blocks(lA)):
        for l2, s2 in enumerate(_rank_blocks(lB)):
            out[:, :, l1, l2] = full[:, :, s1, s2].sum(axis=(2, 3))
    return out


def _mask(lA: int, lB: int, truncation: str, L: int | None) -> np.ndarray:
    l1 = np.arange(lA + 1)[:, None]
    l2 = np.arange(lB + 1)[None, :]
    if truncation == "per_site":
        return np.ones((lA + 1, lB + 1), dtype=bool)
    if truncation == "total":
        if L is None:
            L = max(lA, lB)
        return (l1 + l2) <= L
    raise ValueError("truncation must be 'per_site' or 'total'")


def interaction_energy(A: SiteMultipoles, B: SiteMultipoles, lmax: int | None = None,
                       truncation: str = "per_site", L: int | None = None,
                       lmaxA: int | None = None, lmaxB: int | None = None) -> float:
    """Electrostatic interaction energy (hartree) between models A and B.

    Parameters
    ----------
    lmax : rank limit applied to both molecules (default: each model's own lmax);
        lmaxA / lmaxB override it per molecule.
    truncation : 'per_site' (l1 <= lmaxA, l2 <= lmaxB) or 'total' (l1 + l2 <= L)
    L : total-rank limit for truncation='total' (default max(lmaxA, lmaxB))
    """
    lA = lmaxA if lmaxA is not None else (lmax if lmax is not None else A.lmax)
    lB = lmaxB if lmaxB is not None else (lmax if lmax is not None else B.lmax)
    E = interaction_terms(A, B, lA, lB)
    return float(E[:, :, _mask(lA, lB, truncation, L)].sum())


def interaction_by_rank(A: SiteMultipoles, B: SiteMultipoles, lmax: int | None = None) -> np.ndarray:
    """Matrix E[l1, l2] summed over site pairs (hartree)."""
    lA = A.lmax if lmax is None else lmax
    lB = B.lmax if lmax is None else lmax
    return interaction_terms(A, B, lA, lB).sum(axis=(0, 1))


def interaction_by_site_pair(A: SiteMultipoles, B: SiteMultipoles, lmax: int | None = None) -> np.ndarray:
    """Matrix E[a, b] summed over rank pairs (hartree)."""
    lA = A.lmax if lmax is None else lmax
    lB = B.lmax if lmax is None else lmax
    return interaction_terms(A, B, lA, lB).sum(axis=(2, 3))


def point_charge_energy(qA, posA, qB, posB) -> float:
    """Exact Coulomb energy sum_ij qA_i qB_j / |r_i - r_j| (hartree, bohr)."""
    qA, qB = np.atleast_1d(qA).astype(float), np.atleast_1d(qB).astype(float)
    posA, posB = np.atleast_2d(posA).astype(float), np.atleast_2d(posB).astype(float)
    d = np.linalg.norm(posA[:, None, :] - posB[None, :, :], axis=2)
    return float(np.sum(qA[:, None] * qB[None, :] / d))
