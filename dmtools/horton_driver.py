"""From a formatted checkpoint (fchk) file to distributed multipoles with horton-part.

Pipeline (all in one Cartesian frame, bohr):

    fchk --iodata--> basis + density matrix --gbasis--> rho(r) on a Becke-Lebedev
    MolGrid (qc-grid) --horton-part--> AIM weights --> atomic multipoles Q^a_lk

horton-part's ``pure_multipoles`` are -\\int rho_a(r) R_lk(r - R_a) d^3r plus
Z_a for l = 0, with qc-grid's real Racah-normalised solid harmonics in the
order 0, 1c, 1s, 2c, 2s, ...  This is Stone's convention; the tests verify it
by summing the atomic moments and comparing with the molecule's total moments.
"""

from __future__ import annotations

import contextlib
import io
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import harmonics as h
from .geometry import ATOMIC_NUMBERS
from .moments import SiteMultipoles

__all__ = ["DensityOnGrid", "load_density", "grid_moments", "partition", "METHODS", "NON_STOCKHOLDER",
           "becke_weights_at", "stockholder_weights_from_profiles",
           "proatom_density", "aim_weights_at", "mbis_shells", "proatom_profiles", "radial_population",
           "PROATOM_R"]

# radial grid (bohr) on which pro-atom profiles are stored with the moments (for plots in precomputed mode)
PROATOM_R = np.logspace(-3, np.log10(15.0), 240)

_SYMBOLS = {z: s for s, z in ATOMIC_NUMBERS.items()}

METHODS = {
    "mbis": ("MBISWPart", "Minimal Basis Iterative Stockholder (Verstraelen et al. 2016)"),
    "lisa": ("LinearISAWPart", "Linear approximation of ISA, local version (Cheng et al. 2025)"),
    "isa": ("ISAWPart", "Iterative Stockholder Analysis on the grid (Lillestolen & Wheatley 2008)"),
    "gisa": ("GaussianISAWPart", "Gaussian ISA (Verstraelen et al. 2012)"),
    # Not a stockholder method: Becke's fuzzy Voronoi cells, built from the nuclear positions and
    # Bragg-Slater radii only, the density plays no part in choosing the weights. Included as a
    # counter-example (NB1, "false alley" 2): it satisfies the sum rule exactly, yet gives poor atoms.
    "becke": ("BeckeWPart", "Becke fuzzy-cell partitioning, geometric weights (Becke 1988)"),
}

# Default pro-atom basis of L-ISA in this tutorial: the set2 basis of BS-ISA (CamCASP), which reproduces ISA
# closely; horton-part's own default ("gauss") gives poor hydrogen atoms (Notebook 5). Override with basis_func=.
DEFAULT_LISA_BASIS = str(Path(__file__).resolve().parents[1] / "data" / "lisa_bases" / "set2.json")

# methods whose weights are not built from pro-atoms (no pro-atom profiles to store)
NON_STOCKHOLDER = {"becke"}


@dataclass
class DensityOnGrid:
    """Molecular density on an integration grid."""

    mol: object          # iodata.IOData
    grid: object         # grid.MolGrid
    rho: np.ndarray      # electron density at grid points (positive)
    fchk: str
    preset: str
    nrad: int
    basis: object = None     # gbasis basis (for evaluating rho at arbitrary points)
    rdm: np.ndarray = None   # one-particle density matrix in that basis

    @property
    def nelectrons(self) -> float:
        """Integral of the electron density on the grid (should equal N)."""
        return float(self.grid.integrate(self.rho))

    @property
    def numbers(self) -> np.ndarray:
        """Atomic numbers from the fchk file."""
        return np.asarray(self.mol.atnums)

    @property
    def coordinates(self) -> np.ndarray:
        """Nuclear coordinates (bohr) from the fchk file; the frame Psi4 used."""
        return np.asarray(self.mol.atcoords)

    def density_at(self, points, chunk: int = 20000) -> np.ndarray:
        """Electron density at arbitrary points (bohr), e.g. on a plotting plane."""
        from gbasis.evals.eval import evaluate_basis

        pts = np.atleast_2d(np.asarray(points, dtype=float))
        out = np.empty(len(pts))
        for start in range(0, len(pts), chunk):
            b = evaluate_basis(self.basis, pts[start:start + chunk])
            out[start:start + chunk] = np.einsum("ab,bp,ap->p", self.rdm, b, b, optimize=True)
        return out

    def esp_at(self, points, chunk: int = 2000) -> np.ndarray:
        """Exact electrostatic potential of the molecule (nuclei + electrons) at points (bohr), hartree/e.

        Analytic one-electron integrals from gbasis, with the density matrix of the fchk file: the
        reference against which multipole potentials are tested (no grid, no multipole expansion).
        Valid everywhere except exactly on a nucleus.
        """
        from gbasis.evals.electrostatic_potential import electrostatic_potential

        pts = np.atleast_2d(np.asarray(points, dtype=float))
        out = np.empty(len(pts))
        for start in range(0, len(pts), chunk):
            out[start:start + chunk] = electrostatic_potential(
                self.basis, self.rdm, pts[start:start + chunk], self.coordinates,
                np.asarray(self.mol.atcorenums, dtype=float))
        return out

    def site_labels(self) -> list[str]:
        """GDMA-style site labels numbered per element (O1, H1, H2, ...)."""
        count: dict[str, int] = {}
        out = []
        for z in self.numbers:
            s = _SYMBOLS.get(int(z), f"X{z}")
            count[s] = count.get(s, 0) + 1
            out.append(f"{s}{count[s]}")
        return out


def load_density(fchk, preset: str = "fine", nrad: int = 150, rmin: float = 5e-4,
                 rmax: float = 20.0) -> DensityOnGrid:
    """Read an fchk file and evaluate the electron density on an atom-centred grid.

    preset : qc-grid angular preset ('coarse', 'medium', 'fine', 'veryfine',
             'ultrafine', 'insane'); nrad radial points on an exponential
             grid from rmin to rmax bohr.
    """
    from gbasis.evals.eval import evaluate_basis
    from gbasis.wrappers import from_iodata
    from grid import BeckeWeights, ExpRTransform, MolGrid, UniformInteger
    from iodata import load_one

    mol = load_one(str(fchk))
    rgrid = ExpRTransform(rmin, rmax, nrad - 1).transform_1d_grid(UniformInteger(nrad))
    grid = MolGrid.from_preset(mol.atnums, mol.atcoords, preset, rgrid, BeckeWeights(),
                               rotate=False, store=True)
    rdm = mol.one_rdms.get("post_scf", mol.one_rdms.get("scf"))
    if rdm is None:
        raise ValueError(f"{fchk}: no density matrix found")
    basis = from_iodata(mol)
    if isinstance(basis, tuple):          # older gbasis returned (basis, coord_types)
        basis = basis[0]
    bvals = evaluate_basis(basis, grid.points)
    rho = np.einsum("ab,bp,ap->p", rdm, bvals, bvals, optimize=True)
    return DensityOnGrid(mol, grid, rho, str(fchk), preset, nrad, basis, rdm)


def grid_moments(dens: DensityOnGrid, origin, lmax: int = 4) -> SiteMultipoles:
    """Total moments of the molecule about `origin` (bohr) by direct grid integration.

    Q_lk = sum_a Z_a R_lk(R_a - O) - \\int rho(r) R_lk(r - O) d^3r.  An
    independent check on Psi4's OEProp moments and on summed AIM moments.
    """
    o = np.asarray(origin, dtype=float)
    Q = dens.numbers @ h.regular(lmax, dens.coordinates - o)
    Rg = h.regular(lmax, dens.grid.points - o)
    Q = Q - np.array([dens.grid.integrate(dens.rho * Rg[:, i]) for i in range(h.ncomp(lmax))])
    return SiteMultipoles(["total"], o[None, :], Q[None, :], lmax,
                          {"source": "grid integration", "fchk": dens.fchk, "grid": dens.preset})


def partition(dens: DensityOnGrid | str | Path, method: str = "mbis", lmax: int = 4,
              threshold: float = 1e-8, maxiter: int = 1000, verbose: bool = False,
              **kwargs) -> tuple[SiteMultipoles, object]:
    """Partition the density with horton-part and return the distributed moments.

    Parameters
    ----------
    dens : DensityOnGrid, or an fchk path (then loaded with default grid settings)
    method : 'mbis', 'lisa', 'isa', 'gisa', or 'becke' (geometric weights; a counter-example)
    lmax : highest rank of the atomic multipoles
    threshold, maxiter : convergence controls passed to horton-part
    verbose : show horton-part's own output
    kwargs : extra keyword arguments for the horton-part class (e.g. solver='sc' for L-ISA). For L-ISA,
             basis_func defaults to DEFAULT_LISA_BASIS (set2); pass basis_func="gauss" for horton-part's default.

    Returns
    -------
    (SiteMultipoles, part) -- the moments in Stone's convention, and the
    horton-part object (for weights, convergence history, etc.).
    """
    import horton_part

    if not isinstance(dens, DensityOnGrid):
        dens = load_density(dens)
    key = method.lower().replace("-", "")
    if key not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {sorted(METHODS)}")
    cls = getattr(horton_part, METHODS[key][0])
    args = dict(coordinates=dens.coordinates, numbers=dens.numbers, pseudo_numbers=dens.numbers.astype(float),
                grid=dens.grid, moldens=dens.rho, lmax=lmax)
    if key not in NON_STOCKHOLDER:         # Becke is not iterative: it takes no convergence controls
        args.update(threshold=threshold, maxiter=maxiter)
    if key == "lisa":
        kwargs.setdefault("basis_func", DEFAULT_LISA_BASIS)
    args.update(kwargs)
    t0 = time.time()
    sink = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
    with sink:
        part = cls(**args)
        part.do_all()
    elapsed = time.time() - t0
    Q = np.asarray(part.cache["pure_multipoles"], dtype=float)[:, : h.ncomp(lmax)]
    try:
        niter = int(np.asarray(part.cache["niter"]))
    except Exception:  # noqa: BLE001
        niter = None
    meta = {"method": key, "method_description": METHODS[key][1], "lmax": lmax,
            "charges": np.asarray(part.cache["charges"]).tolist(), "niter": niter,
            "time_s": elapsed, "threshold": threshold, "fchk": dens.fchk,
            "grid": {"preset": dens.preset, "nrad": dens.nrad, "npoints": int(dens.grid.size)},
            "horton_part_version": getattr(horton_part, "__version__", None),
            "site_Z": dens.numbers.tolist()}
    if key == "lisa":
        bf = kwargs["basis_func"]
        meta["lisa_basis"] = Path(bf).stem if isinstance(bf, str) and bf.endswith(".json") else str(bf)
    if key not in NON_STOCKHOLDER:         # pro-atom radial profiles, stored for plotting (a few kB)
        try:
            meta["proatoms"] = proatom_profiles(part)
        except Exception as exc:  # noqa: BLE001  -- never let a plotting aid break a partitioning
            meta["proatoms_error"] = f"{type(exc).__name__}: {exc}"
    model = SiteMultipoles(dens.site_labels(), dens.coordinates, Q, lmax, meta)
    return model, part


# ---------------------------------------------------------------------------
# Pro-atoms and AIM weight functions at arbitrary points (for plots)
# ---------------------------------------------------------------------------

def proatom_density(part, index: int, r) -> np.ndarray:
    """Spherical pro-atom density rho0_a(r) of atom `index` at distances r (bohr).

    MBIS: sum over Slater shells N S^3 exp(-S r) / (8 pi) from the fitted parameters.
    GISA, L-ISA: analytic basis-function expansion with the fitted shell populations
                 (exactly what horton-part evaluates internally; splines of these
                 functions oscillate in the far tail, where weights are ratios of tiny numbers).
    ISA (numerical pro-atoms): horton-part's radial spline.
    """
    r = np.asarray(r, dtype=float)
    if type(part).__name__ == "MBISWPart":
        propars = np.asarray(part.cache.load("propars"))
        lo = part._ranges[index]
        out = np.zeros_like(r)
        for ishell in range(part._nshells[index]):
            N, S = propars[lo + 2 * ishell: lo + 2 * ishell + 2]
            out += N * S**3 * np.exp(-S * r) / (8 * np.pi)
        return out
    if hasattr(part, "bs_helper") and getattr(part, "_ranges", None) is not None:
        propars = np.asarray(part.cache.load("propars"))
        populations = propars[part._ranges[index]: part._ranges[index + 1]]
        return np.asarray(part.bs_helper.compute_proatom_dens(int(part.numbers[index]), populations, r, 0),
                          dtype=float)
    spline = part.get_proatom_spline(index)
    return np.maximum(np.asarray(spline(r), dtype=float), 0.0)


# Radii (angstrom) used by horton-part's BeckeWPart: Bragg-Slater radii, with Becke's 0.35 A for H.
BECKE_RADII_ANGSTROM = {1: 0.35, 2: 0.35, 3: 1.45, 4: 1.05, 5: 0.85, 6: 0.70, 7: 0.65, 8: 0.60, 9: 0.50,
                        10: 0.58, 11: 1.80, 12: 1.50, 13: 1.25, 14: 1.10, 15: 1.00, 16: 1.00, 17: 1.00, 18: 1.06}


def becke_weights_at(coordinates, numbers, points, k: int = 3, cutoff: float = 0.45) -> np.ndarray:
    """Becke's fuzzy-cell weights w_a(r) at points (bohr); shape (npts, natom).  Needs only numpy.

    Becke, J. Chem. Phys. 88, 2547 (1988), with the atomic-size adjustment of his appendix, as in
    horton-part's BeckeWPart (and the qc-grid BeckeWeights class it calls):
      mu_ab  = (|r - R_a| - |r - R_b|) / R_ab                (-1 on atom a, +1 on atom b)
      nu_ab  = mu_ab + a_ab (1 - mu_ab^2),   a_ab from the radius ratio (clipped at +-cutoff)
      s(nu)  = (1 - p(p(p(nu)))) / 2,        p(x) = 3x/2 - x^3/2   (k = 3 iterations)
      P_a    = prod_{b != a} s(nu_ab),       w_a = P_a / sum_b P_b
    The weights depend only on the nuclear positions and the radii: the density plays no part.
    """
    from .units import BOHR_TO_ANGSTROM
    R = np.asarray(coordinates, dtype=float)
    pts = np.atleast_2d(np.asarray(points, dtype=float))
    rad = np.array([BECKE_RADII_ANGSTROM[int(z)] for z in numbers]) / BOHR_TO_ANGSTROM
    n = len(R)
    dist = np.linalg.norm(pts[:, None, :] - R[None, :, :], axis=2)            # (npts, natom)
    u = (rad[:, None] - rad[None, :]) / (rad[:, None] + rad[None, :])
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.clip(u / (u**2 - 1.0), -cutoff, cutoff)
    P = np.ones((len(pts), n))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            mu = (dist[:, i] - dist[:, j]) / np.linalg.norm(R[i] - R[j])
            nu = mu + a[i, j] * (1.0 - mu**2)
            for _ in range(k):
                nu = 1.5 * nu - 0.5 * nu**3
            P[:, i] *= 0.5 * (1.0 - nu)
    return P / P.sum(axis=1, keepdims=True)


def stockholder_weights_from_profiles(model: SiteMultipoles, points) -> np.ndarray:
    """Stockholder weights at points (bohr) from the pro-atom profiles stored in model.meta["proatoms"].

    Works without horton-part (precomputed mode). The pro-atom densities are interpolated in
    log(rho) on the stored radial grid, which is accurate to plotting precision.
    """
    prof = model.meta.get("proatoms")
    if not prof:
        raise ValueError("this model has no stored pro-atom profiles")
    r0 = np.asarray(prof["r_bohr"])
    pts = np.atleast_2d(np.asarray(points, dtype=float))
    cols = []
    for a, rho in enumerate(prof["rho"]):
        lr = np.log(np.maximum(np.asarray(rho), 1e-300))
        d = np.linalg.norm(pts - model.positions[a], axis=1)
        cols.append(np.exp(np.interp(np.clip(d, r0[0], r0[-1]), r0, lr)))
    pro = np.column_stack(cols) + 1e-300
    return pro / pro.sum(axis=1, keepdims=True)


def aim_weights_at(part, points) -> np.ndarray:
    """AIM weights w_a(r) at points (bohr); shape (npts, natom).

    Stockholder methods: w_a = rho0_a / sum_b rho0_b. Becke: the geometric fuzzy-cell weights.
    """
    pts = np.atleast_2d(np.asarray(points, dtype=float))
    if type(part).__name__ == "BeckeWPart":
        return becke_weights_at(part.coordinates, part.numbers, pts, k=part.k)
    pro = np.column_stack([proatom_density(part, a, np.linalg.norm(pts - part.coordinates[a], axis=1))
                           for a in range(part.natom)]) + 1e-100
    return pro / pro.sum(axis=1, keepdims=True)


def mbis_shells(part, index: int) -> list[tuple[float, float]]:
    """MBIS Slater shells of atom `index` as (population N, exponent S) pairs, innermost first.

    Each shell contributes N S^3 exp(-S r) / (8 pi) to the pro-atom density.
    """
    if type(part).__name__ != "MBISWPart":
        raise TypeError("mbis_shells needs an MBISWPart object")
    propars = np.asarray(part.cache.load("propars"))
    lo = part._ranges[index]
    return [tuple(map(float, propars[lo + 2 * k: lo + 2 * k + 2])) for k in range(part._nshells[index])]


def radial_population(r, rho) -> float:
    """4 pi int r^2 rho(r) dr for a profile on a logarithmic radial grid (r > 0, increasing).

    The trapezoidal rule is applied in ln r (dr = r dln r), where the integrand is smooth; on PROATOM_R this is
    accurate to about 1e-6 electrons, whereas the trapezoidal rule in r is off by ~2e-3 for an oxygen 1s shell.
    """
    r = np.asarray(r, dtype=float)
    y = 4 * np.pi * r**3 * np.asarray(rho, dtype=float)
    trap = getattr(np, "trapezoid", None) or np.trapz
    return float(trap(y, np.log(r)))


def proatom_profiles(part, r=None) -> dict:
    """Pro-atom densities of all atoms on a radial grid, as a JSON-friendly dict.

    Returns {"r_bohr": [...], "rho": [[...] per atom], "populations": [...]} and, for MBIS,
    "mbis_shells": [[(N, S), ...] per atom]. Populations are 4 pi \\int r^2 rho0(r) dr on the grid.
    """
    r = PROATOM_R if r is None else np.asarray(r, dtype=float)
    rho = [proatom_density(part, a, r) for a in range(part.natom)]
    pops = [radial_population(r, p) for p in rho]
    out = {"r_bohr": r.tolist(), "rho": [p.tolist() for p in rho], "populations": pops}
    if type(part).__name__ == "MBISWPart":
        out["mbis_shells"] = [mbis_shells(part, a) for a in range(part.natom)]
    return out
