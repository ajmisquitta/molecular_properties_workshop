"""Spherical-atom penetration corrections built from stockholder pro-atoms (Notebooks 2, 3 and 6).

A spherical atom (nucleus Z, N electrons with radial density rho(r)) has the exact potential

    V(r) = q/r + P(r),   P(r) = (N - n(r))/r - int_r^inf 4 pi r' rho(r') dr',   q = Z - N,

where n(r) is the number of electrons within r. P > 0 is the *penetration potential*: the part a point-charge (or
any multipole) model misses. For hydrogen, P = (1 + 1/r) exp(-2r).

For two spherical atoms a, b at distance R the exact Coulomb energy minus the charge-charge term is

    E_pen(a, b) = Z_b P_a(R) + q_a P_b(R) - int rho_b(r) <P_a>(r) d^3r,

with <P_a>(r) the average of P_a over the sphere of radius r about b. Only P and rho enter; the long-range
q/r parts cancel analytically, which keeps the result accurate at large R.

The pro-atoms are read from ``model.meta["proatoms"]`` (radial grid ``r_bohr`` and densities ``rho``), as stored by
``horton_driver.proatom_profiles``; atomic numbers from ``model.meta["site_Z"]``. Atomic units throughout.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .moments import SiteMultipoles

_MU, _WMU = np.polynomial.legendre.leggauss(96)


@dataclass
class SphericalAtom:
    """A spherical atom: nucleus Z, charge q, radial density rho and penetration potential P on the grid r."""

    Z: float
    q: float
    r: np.ndarray
    rho: np.ndarray
    P: np.ndarray

    def P_at(self, d):
        """Penetration potential at distances d (bohr); interpolated in ln P, zero beyond the grid."""
        lp = np.log(np.maximum(self.P, 1e-300))
        return np.exp(np.interp(d, self.r, lp, right=-700.0))


def penetration_profile(r, rho, N, dr: float = 0.02):
    """P(r) of a spherical cloud of N electrons with radial density rho given on the increasing grid r > 0.

    The density is interpolated (in ln rho) onto a grid that is logarithmic below 1 bohr and uniform (spacing dr)
    above, because a logarithmic grid is too coarse in the tail for P. rho is renormalised to N electrons.
    Returns (r_new, P, rho_new) on the new grid.
    """
    r = np.asarray(r, dtype=float)
    lrho = np.log(np.maximum(np.asarray(rho, dtype=float), 1e-300))
    rmin, rmax = r[0], r[-1]
    rn = np.concatenate([np.geomspace(rmin, 1.0, 200, endpoint=False), np.arange(1.0, rmax + 1e-9, dr)])
    rho_n = np.exp(np.interp(rn, r, lrho))             # ln rho is close to linear in r in the tail
    lnr = np.log(rn)
    rho_n = rho_n * N / np.trapezoid(4 * np.pi * rn**3 * rho_n, lnr)
    # P(r_i) = int_{r_i}^inf 4 pi r'^2 rho(r') (1/r_i - 1/r') dr': a positive integrand, so no cancellation
    g = 4 * np.pi * rn[None, :] ** 3 * rho_n[None, :] * (1 / rn[:, None] - 1 / rn[None, :])   # (i, j), in d ln r'
    g = np.triu(g)                                     # keep j >= i only
    return rn, np.trapezoid(g, lnr, axis=1), rho_n


def spherical_atoms(model: SiteMultipoles, scale: float = 1.0) -> list[SphericalAtom]:
    """The pro-atoms of a stockholder model as spherical atoms, normalised to the model's charges (Z_a - q_a electrons).

    `scale` contracts every pro-atom, rho(r) -> s^3 rho(s r) (s > 1 more compact); the population is unchanged.
    """
    prof = model.meta.get("proatoms")
    if not prof:
        raise ValueError("this model has no stored pro-atom profiles (meta['proatoms'])")
    r0 = np.asarray(prof["r_bohr"], dtype=float)
    Z = np.asarray(model.meta["site_Z"], dtype=float)
    atoms = []
    for a in range(model.nsite):
        N = Z[a] - model.Q[a, 0]
        rho0 = np.asarray(prof["rho"][a], dtype=float) * scale**3
        r, P, rho = penetration_profile(r0 / scale, rho0, N)
        atoms.append(SphericalAtom(Z[a], float(model.Q[a, 0]), r, rho, P))
    return atoms


def penetration_potential(atoms, positions, points) -> np.ndarray:
    """Sum of the atoms' penetration potentials at points (bohr); hartree/e."""
    pts = np.atleast_2d(np.asarray(points, dtype=float))
    V = np.zeros(len(pts))
    for atom, pos in zip(atoms, np.atleast_2d(positions)):
        V += atom.P_at(np.linalg.norm(pts - pos, axis=1))
    return V


def pair_penetration_energy(a: SphericalAtom, b: SphericalAtom, R: float) -> float:
    """Exact Coulomb energy of two spherical atoms at distance R minus q_a q_b / R (hartree)."""
    r = b.r
    t = np.sqrt(R**2 + r[:, None] ** 2 - 2 * R * r[:, None] * _MU[None, :])
    P_avg = 0.5 * (a.P_at(t) * _WMU).sum(axis=1)
    return float(b.Z * a.P_at(R) + a.q * b.P_at(R) - np.trapezoid(4 * np.pi * r**3 * b.rho * P_avg, np.log(r)))


def penetration_energy(atoms_A, pos_A, atoms_B, pos_B) -> float:
    """Sum of the pair penetration energies of two sets of spherical atoms (hartree)."""
    return float(sum(pair_penetration_energy(a, b, float(np.linalg.norm(pb - pa)))
                     for a, pa in zip(atoms_A, np.atleast_2d(pos_A))
                     for b, pb in zip(atoms_B, np.atleast_2d(pos_B))))


# ---------------------------------------------------------------------------
# Tail-fitted atoms (Notebook 6, model T; used by the workflow notebooks 07a/07b)
# ---------------------------------------------------------------------------

def fit_tail_exponent(r, rho, window=(1e-3, 1e-5)) -> dict:
    """Fit ln rho = ln A - zeta r over the part of a radial density that lies inside `window`.

    window : (upper, lower) density values (a.u.); the fit uses the points with lower <= rho <= upper.
    Returns {"zeta": exponent (bohr^-1), "A": prefactor, "r_range": (r_min, r_max) of the fit (bohr),
    "npoints": number of points used}.
    """
    r, rho = np.asarray(r, dtype=float), np.asarray(rho, dtype=float)
    upper, lower = window
    sel = (rho <= upper) & (rho >= lower)
    if sel.sum() < 3:
        raise ValueError(f"fewer than 3 points with {lower:g} <= rho <= {upper:g}")
    slope, intercept = np.polyfit(r[sel], np.log(rho[sel]), 1)
    return {"zeta": float(-slope), "A": float(np.exp(intercept)),
            "r_range": (float(r[sel].min()), float(r[sel].max())), "npoints": int(sel.sum())}


def tail_fitted_atoms(model: SiteMultipoles, window=(1e-3, 1e-5)) -> tuple[list[SphericalAtom], list[dict]]:
    """Spherical atoms whose density tails are single exponentials fitted to the AIM pro-atoms.

    For each atom the pro-atom density is kept up to the point where it falls to window[0]; beyond that point it is
    replaced by A exp(-zeta r), with zeta fitted to the pro-atom over the window and A chosen so that the two pieces
    join continuously. The atom is normalised to Z_a - q_a electrons, as in spherical_atoms. This is model T of
    Notebook 6, a variant of the Slater-ISA approach (Van Vleet et al., JCTC 12, 3851 (2016)): the overlap of the
    tails decides the penetration energy at long range, and one exponent per atom describes it.

    Returns (atoms, fits): the SphericalAtom objects and, for each atom, the dict of fit_tail_exponent.
    """
    prof = model.meta.get("proatoms")
    if not prof:
        raise ValueError("this model has no stored pro-atom profiles (meta['proatoms'])")
    r = np.asarray(prof["r_bohr"], dtype=float)
    Z = np.asarray(model.meta["site_Z"], dtype=float)
    atoms, fits = [], []
    for a in range(model.nsite):
        rho = np.asarray(prof["rho"][a], dtype=float)
        fit = fit_tail_exponent(r, rho, window)
        start = int(np.argmax(rho <= window[0]))                 # first grid point inside the window
        tail = rho.copy()
        tail[start:] = rho[start] * np.exp(-fit["zeta"] * (r[start:] - r[start]))
        rr, P, rn = penetration_profile(r, tail, Z[a] - model.Q[a, 0])
        atoms.append(SphericalAtom(Z[a], float(model.Q[a, 0]), rr, rn, P))
        fits.append(fit)
    return atoms, fits
