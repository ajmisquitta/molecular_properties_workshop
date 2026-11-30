r"""Electrostatic potential of single-centre and distributed multipole models.

In Stone's notation the potential of a site a with moments Q^a_lk (about its
own position R_a) is

    V_a(r) = sum_{l<=L} sum_k Q^a_lk I_lk(r - R_a),    I_lk(r) = R_lk(r) / r^(2l+1),

and a distributed model is the sum over sites.  Atomic units throughout:
positions in bohr, V in hartree per unit charge (E_h / e).

The *exact* potential of a molecular charge density (nuclei plus electrons
from a wavefunction) is computed elsewhere (Psi4 / gbasis wrappers, added in
step 7); here we provide the multipole model and an exact point-charge
reference used in the tests and in the teaching examples.
"""

from __future__ import annotations

import numpy as np

from . import harmonics as h
from .moments import SiteMultipoles

__all__ = ["multipole_potential", "point_charge_potential"]


def multipole_potential(model: SiteMultipoles, points, lmax: int | None = None,
                        by_rank: bool = False, by_site: bool = False) -> np.ndarray:
    """Potential of a multipole model at `points` (bohr).

    Parameters
    ----------
    model : SiteMultipoles
    points : (npts, 3) or (3,) array, bohr
    lmax : highest rank included (default model.lmax)
    by_rank : return contributions of each rank, shape (npts, lmax+1)
    by_site : return contributions of each site, shape (npts, nsite)
        (by_rank and by_site together: shape (npts, nsite, lmax+1))

    Returns
    -------
    V : (npts,) array (or shapes above), E_h / e.  A scalar input point gives
        an output without the leading npts axis.

    Raises
    ------
    ValueError if a point coincides with a site (the expansion is singular there).
    """
    lmax = model.lmax if lmax is None else lmax
    if lmax > model.lmax:
        raise ValueError(f"lmax={lmax} exceeds the model's lmax={model.lmax}")
    pts = np.asarray(points, dtype=float)
    single = pts.ndim == 1
    pts = np.atleast_2d(pts)
    n = h.ncomp(lmax)
    lvec = np.array([l for l in range(lmax + 1) for _ in range(2 * l + 1)])

    contrib = np.zeros((len(pts), model.nsite, lmax + 1))
    for s, (pos, Q) in enumerate(zip(model.positions, model.Q)):
        I = h.irregular(lmax, pts - pos)                  # (npts, n)
        terms = I * Q[:n][None, :]                        # (npts, n)
        for l in range(lmax + 1):
            contrib[:, s, l] = terms[:, lvec == l].sum(axis=1)

    if by_rank and by_site:
        out = contrib
    elif by_rank:
        out = contrib.sum(axis=1)
    elif by_site:
        out = contrib.sum(axis=2)
    else:
        out = contrib.sum(axis=(1, 2))
    return out[0] if single else out


def point_charge_potential(q, pos, points) -> np.ndarray:
    """Exact potential sum_i q_i / |r - r_i| of point charges (bohr, E_h/e)."""
    q = np.atleast_1d(np.asarray(q, dtype=float))
    pos = np.atleast_2d(np.asarray(pos, dtype=float))
    pts = np.asarray(points, dtype=float)
    single = pts.ndim == 1
    pts = np.atleast_2d(pts)
    dist = np.linalg.norm(pts[:, None, :] - pos[None, :, :], axis=2)
    if np.any(dist == 0.0):
        raise ValueError("a field point coincides with a point charge")
    V = (q[None, :] / dist).sum(axis=1)
    return V[0] if single else V
