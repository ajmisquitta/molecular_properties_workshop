r"""Multipole moments of single-centre and distributed (multi-site) models.

Conventions (Stone, *The Theory of Intermolecular Forces*, 2nd ed.)
-------------------------------------------------------------------
* Q_lk = \int rho(r) R_lk(r - a) d^3r for a site at position a, with rho the
  *total* charge density (nuclei positive, electrons negative) assigned to
  that site.
* Moments are stored as a vector of length (lmax+1)^2 in the order of
  :func:`dmtools.harmonics.labels`.
* Positions are in bohr and moments in e a0^l (atomic units) throughout.

Three operations are provided:

* :func:`shift` -- re-express a site's moments about a different origin
  (translation of the expansion centre, Stone sec. 2.7).  This is exact rank
  by rank: the moments of rank l about the new origin depend only on the
  moments of rank <= l about the old one.
* :func:`rotation_matrices` / :meth:`SiteMultipoles.rotate` -- moments of a
  rotated charge distribution.  Each rank transforms among its own 2l+1
  components through an orthogonal matrix D^l(R).
* :meth:`SiteMultipoles.total` -- sum a distributed model into a single-centre
  model about any origin.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from . import harmonics as h

__all__ = [
    "SiteMultipoles",
    "point_charge_moments",
    "shift",
    "shift_matrix",
    "rotation_matrices",
    "rank_magnitudes",
]


# ---------------------------------------------------------------------------
# Elementary constructions
# ---------------------------------------------------------------------------

def point_charge_moments(q, pos, origin=(0.0, 0.0, 0.0), lmax: int = 4) -> np.ndarray:
    """Moments Q_lk about `origin` of point charges q at positions pos (bohr)."""
    q = np.atleast_1d(np.asarray(q, dtype=float))
    pos = np.atleast_2d(np.asarray(pos, dtype=float)) - np.asarray(origin, dtype=float)
    return q @ h.regular(lmax, pos)


def rank_magnitudes(Q, lmax: int | None = None) -> np.ndarray:
    """|Q_l| = sqrt(sum_k Q_lk^2) for each rank l (rotationally invariant).

    Q may be a single moment vector or an array (nsite, ncomp); the result
    then has shape (lmax+1,) or (nsite, lmax+1).
    """
    Q = np.asarray(Q, dtype=float)
    if lmax is None:
        lmax = int(round(math.sqrt(Q.shape[-1]))) - 1
    out = [np.sqrt(np.sum(Q[..., l * l:(l + 1) ** 2] ** 2, axis=-1)) for l in range(lmax + 1)]
    return np.stack(out, axis=-1)


def _lmax_of(Q: np.ndarray) -> int:
    n = Q.shape[-1]
    lmax = int(round(math.sqrt(n))) - 1
    if (lmax + 1) ** 2 != n:
        raise ValueError(f"moment vector length {n} is not a perfect square (lmax+1)^2")
    return lmax


# ---------------------------------------------------------------------------
# Shifting the origin
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _monomials(n: int) -> tuple[tuple[int, int, int], ...]:
    return tuple((i, j, n - i - j) for i in range(n, -1, -1) for j in range(n - i, -1, -1))


@lru_cache(maxsize=None)
def _projector(l: int) -> tuple[dict, np.ndarray]:
    """Pseudo-inverse mapping a degree-l harmonic polynomial onto the R_lk basis."""
    mons = _monomials(l)
    pos = {m: i for i, m in enumerate(mons)}
    B = np.zeros((len(mons), 2 * l + 1))
    col = 0
    for m in range(l + 1):
        for cs in ([""] if m == 0 else ["c", "s"]):
            for key, c in h.solid_harmonic_coeffs(l, m, cs).items():
                B[pos[key], col] = c
            col += 1
    return pos, np.linalg.pinv(B)


def _components(lmax):
    for l in range(lmax + 1):
        yield l, 0, ""
        for m in range(1, l + 1):
            yield l, m, "c"
            yield l, m, "s"


def shift_matrix(d, lmax: int) -> np.ndarray:
    r"""Matrix W(d) with R_lk(r + d) = sum_{l'k'} W[lk, l'k'] R_{l'k'}(r).

    W is block lower-triangular in rank (l' <= l).  If a site's moments about
    its own position are Q, its moments about a new origin O' are W(d) @ Q,
    where d = (site position) - O'.
    """
    d = np.asarray(d, dtype=float)
    n = h.ncomp(lmax)
    W = np.zeros((n, n))
    dpow = np.ones((lmax + 1, 3))
    for p in range(1, lmax + 1):
        dpow[p] = dpow[p - 1] * d
    for row, (l, m, cs) in enumerate(_components(lmax)):
        # expand R_lk(r + d) = sum_c c (x+dx)^i (y+dy)^j (z+dz)^k as a polynomial in r
        poly: dict[tuple[int, int, int], float] = {}
        for (i, j, k), c in h.solid_harmonic_coeffs(l, m, cs).items():
            for a in range(i + 1):
                ca = c * math.comb(i, a) * dpow[i - a, 0]
                for b in range(j + 1):
                    cb = ca * math.comb(j, b) * dpow[j - b, 1]
                    for e in range(k + 1):
                        key = (a, b, e)
                        poly[key] = poly.get(key, 0.0) + cb * math.comb(k, e) * dpow[k - e, 2]
        # each homogeneous part (degree l') is harmonic in r: project onto R_l'k'
        for lp in range(l + 1):
            pos, pinv = _projector(lp)
            vec = np.zeros(len(pos))
            for key, c in poly.items():
                if sum(key) == lp:
                    vec[pos[key]] = c
            W[row, lp * lp:(lp + 1) ** 2] = pinv @ vec
    return W


def shift(Q, d, lmax: int | None = None) -> np.ndarray:
    """Moments about a new origin O' of a site whose moments about itself are Q.

    Parameters
    ----------
    Q : array, length (lmax+1)^2
    d : (3,) array, site position minus the new origin O' (bohr)

    Notes
    -----
    Low-rank check: Q'_1 = mu + q d, i.e. Q'_10 = Q_10 + q d_z, etc.  The
    result is exact for all ranks <= lmax.
    """
    Q = np.asarray(Q, dtype=float)
    if lmax is None:
        lmax = _lmax_of(Q)
    return shift_matrix(d, lmax) @ Q[: h.ncomp(lmax)]


# ---------------------------------------------------------------------------
# Rotation
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _unit_points(npts: int) -> np.ndarray:
    """Deterministic, well-spread points on the unit sphere (Fibonacci lattice)."""
    i = np.arange(npts) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / npts)
    theta = math.pi * (1.0 + math.sqrt(5.0)) * i
    return np.column_stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)])


def rotation_matrices(Rmat, lmax: int) -> list[np.ndarray]:
    r"""Real rotation matrices D^l for l = 0..lmax, in Stone's real basis.

    Defined by R_lk(Rmat @ s) = sum_k' D^l[k, k'] R_lk'(s).  For a charge
    distribution rotated actively by Rmat (rho'(r) = rho(Rmat^T r)), the
    moments transform as Q'_l = D^l @ Q_l.  Each D^l is orthogonal.
    """
    Rmat = np.asarray(Rmat, dtype=float)
    if not np.allclose(Rmat @ Rmat.T, np.eye(3), atol=1e-10):
        raise ValueError("Rmat is not orthogonal")
    pts = _unit_points(max(4 * (2 * lmax + 1), 16))
    A = h.regular(lmax, pts)            # R(s)
    B = h.regular(lmax, pts @ Rmat.T)   # R(Rmat s)
    out = []
    for l in range(lmax + 1):
        sl = slice(l * l, (l + 1) ** 2)
        # B_l = A_l @ D^T  -> least squares (exact up to rounding)
        Dt, *_ = np.linalg.lstsq(A[:, sl], B[:, sl], rcond=None)
        out.append(Dt.T)
    return out


def _rotate_vector(Q: np.ndarray, Ds: list[np.ndarray]) -> np.ndarray:
    out = np.empty_like(Q)
    for l, D in enumerate(Ds):
        sl = slice(l * l, (l + 1) ** 2)
        out[..., sl] = Q[..., sl] @ D.T
    return out


# ---------------------------------------------------------------------------
# Container
# ---------------------------------------------------------------------------

@dataclass
class SiteMultipoles:
    """A single-centre or distributed multipole model of one molecule.

    Attributes
    ----------
    labels : list of site names, e.g. ['O', 'H1', 'H2'] or ['COM']
    positions : (nsite, 3) site positions in bohr
    Q : (nsite, (lmax+1)^2) moments of each site about its own position, e a0^l
    lmax : maximum rank held
    meta : free-form provenance (molecule, method, basis, origin, versions, ...)
    """

    labels: list
    positions: np.ndarray
    Q: np.ndarray
    lmax: int
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.labels = list(self.labels)
        self.positions = np.atleast_2d(np.asarray(self.positions, dtype=float))
        self.Q = np.atleast_2d(np.asarray(self.Q, dtype=float))
        n = len(self.labels)
        if self.positions.shape != (n, 3):
            raise ValueError(f"positions must have shape ({n}, 3), got {self.positions.shape}")
        if self.Q.shape[0] != n:
            raise ValueError(f"Q must have {n} rows, got {self.Q.shape[0]}")
        if self.Q.shape[1] < h.ncomp(self.lmax):
            raise ValueError(f"Q has {self.Q.shape[1]} columns; lmax={self.lmax} needs {h.ncomp(self.lmax)}")
        self.Q = self.Q[:, : h.ncomp(self.lmax)].copy()

    # -- constructors ----------------------------------------------------
    @classmethod
    def from_point_charges(cls, q, pos, lmax: int = 4, labels=None, meta=None) -> "SiteMultipoles":
        """One site per point charge (rank 0 only non-zero); handy for tests and teaching."""
        q = np.atleast_1d(np.asarray(q, dtype=float))
        pos = np.atleast_2d(np.asarray(pos, dtype=float))
        Q = np.zeros((len(q), h.ncomp(lmax)))
        Q[:, 0] = q
        labels = labels if labels is not None else [f"q{i}" for i in range(len(q))]
        return cls(labels, pos, Q, lmax, dict(meta or {}))

    # -- basic properties --------------------------------------------------
    @property
    def nsite(self) -> int:
        """Number of expansion sites."""
        return len(self.labels)

    @property
    def charge(self) -> float:
        """Total charge: sum of the rank-0 moments of all sites."""
        return float(np.sum(self.Q[:, 0]))

    def copy(self) -> "SiteMultipoles":
        """Deep copy (positions, moments and meta are not shared)."""
        return SiteMultipoles(list(self.labels), self.positions.copy(), self.Q.copy(), self.lmax, dict(self.meta))

    def neutralised(self, total: float = 0.0) -> "SiteMultipoles":
        """Copy whose site charges add up exactly to `total`, the excess shared equally between the sites.

        Numerical integration leaves the atomic charges of a neutral molecule summing to a small
        non-zero number (1e-5 to 1e-3 e). Its potential, excess/r, decays more slowly than any other
        error and dominates comparisons at long range, so remove it before testing convergence.
        """
        out = self.copy()
        out.Q[:, 0] -= (self.Q[:, 0].sum() - total) / self.nsite
        out.meta = dict(self.meta, neutralised=float(self.Q[:, 0].sum() - total))
        return out

    def truncate(self, lmax: int) -> "SiteMultipoles":
        """Same sites, moments kept only up to rank lmax (<= self.lmax)."""
        if lmax > self.lmax:
            raise ValueError(f"cannot truncate to lmax={lmax} > {self.lmax}")
        return SiteMultipoles(list(self.labels), self.positions.copy(), self.Q[:, : h.ncomp(lmax)], lmax, dict(self.meta))

    def extend(self, lmax: int) -> "SiteMultipoles":
        """Same sites with moments padded by zeros up to rank lmax (>= self.lmax).

        Useful for re-expanding a distributed model about one centre to high rank: the
        single-centre moments of rank l > self.lmax then come only from shifting the
        lower-rank site moments (e.g. q_a d^l).
        """
        if lmax < self.lmax:
            raise ValueError(f"cannot extend to lmax={lmax} < {self.lmax}; use truncate()")
        Q = np.zeros((self.nsite, h.ncomp(lmax)))
        Q[:, : self.Q.shape[1]] = self.Q
        return SiteMultipoles(list(self.labels), self.positions.copy(), Q, lmax, dict(self.meta))

    def moment(self, site, lab: str) -> float:
        """Single component, e.g. m.moment('O', '21c') or m.moment(0, '10')."""
        i = self.labels.index(site) if isinstance(site, str) else int(site)
        return float(self.Q[i, h.labels(self.lmax).index(lab)])

    def table(self, lmax: int | None = None, fmt: str = "{:12.6f}") -> str:
        """Plain-text table of the moments (sites as columns)."""
        lmax = self.lmax if lmax is None else lmax
        labs = h.labels(lmax)
        head = "Q_lk  " + "".join(f"{s:>12s}" for s in self.labels)
        rows = [head]
        for i, lab in enumerate(labs):
            rows.append(f"{lab:<6s}" + "".join(fmt.format(v) for v in self.Q[:, i]))
        return "\n".join(rows)

    # -- rigid-body operations ---------------------------------------------
    def translate(self, d) -> "SiteMultipoles":
        """Rigid translation by d (bohr): sites move, site moments unchanged."""
        out = self.copy()
        out.positions = out.positions + np.asarray(d, dtype=float)
        return out

    def rotate(self, Rmat, center=(0.0, 0.0, 0.0)) -> "SiteMultipoles":
        """Active rigid rotation by Rmat about `center`: positions and moments rotate."""
        Rmat = np.asarray(Rmat, dtype=float)
        center = np.asarray(center, dtype=float)
        Ds = rotation_matrices(Rmat, self.lmax)
        out = self.copy()
        out.positions = (self.positions - center) @ Rmat.T + center
        out.Q = _rotate_vector(self.Q, Ds)
        return out

    # -- single-centre model ---------------------------------------------
    def total(self, origin, lmax: int | None = None, label: str = "total") -> "SiteMultipoles":
        """Single-centre model: all site moments shifted to `origin` and summed.

        Exact up to lmax (default self.lmax); this is how distributed moments
        are checked against the total moments of the molecule. lmax may exceed
        self.lmax: the missing site moments are taken as zero (see extend), and
        the lower site moments still generate higher moments about the origin
        (e.g. point charges give a molecular dipole, quadrupole, ...).
        """
        lmax = self.lmax if lmax is None else lmax
        if lmax > self.lmax:
            return self.extend(lmax).total(origin, lmax, label)
        origin = np.asarray(origin, dtype=float)
        Qtot = np.zeros(h.ncomp(lmax))
        for pos, Q in zip(self.positions, self.Q):
            Qtot += shift(Q[: h.ncomp(lmax)], pos - origin, lmax)
        meta = dict(self.meta)
        meta["origin"] = origin.tolist()
        meta["derived_from"] = f"sum of {self.nsite} sites"
        return SiteMultipoles([label], origin[None, :], Qtot[None, :], lmax, meta)
