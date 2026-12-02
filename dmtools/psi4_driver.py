"""Thin, explicit wrappers around Psi4 for the tutorial.

Everything here follows three rules:

1. The molecular frame is fixed (``no_com``, ``no_reorient``, ``symmetry c1``,
   coordinates passed in bohr), so Psi4, horton-part and dmtools share one
   Cartesian frame.
2. Psi4 multipoles are taken about Psi4's origin (0, 0, 0) and then moved to
   any other origin *exactly* with :func:`dmtools.moments.shift`, rather than
   relying on the PROPERTIES_ORIGIN option.
3. Psi4's raw Cartesian moments M_ijk = <x^i y^j z^k> (nuclei + electrons)
   are converted to Stone's Q_lk with the exact solid-harmonic polynomials.
   The tests check this against moments integrated directly on a grid.

Facts established with Psi4 1.11 (install/check_install.py):
* after ``oeprop(wfn, "MULTIPOLE(4)", title=T)`` the arrays are the
  variables ``T DIPOLE``, ``T QUADRUPOLE``, ``T OCTUPOLE``, ``T HEXADECAPOLE``;
* GRID_ESP reads ``grid.dat`` in the *units of the molecule input* (bohr for
  molecules built here, angstrom for an angstrom input) and writes
  ``grid_esp.dat`` in E_h/e;
* ``dft_grac_shift`` is accepted; the GDMA add-on is not built in.
"""

from __future__ import annotations

import contextlib
import itertools
import os
import tempfile
from pathlib import Path

import numpy as np

from . import harmonics as h
from .geometry import Geometry
from .moments import SiteMultipoles, shift
from .units import BOHR_TO_ANGSTROM

__all__ = ["setup", "molecule", "run_scf", "grac_shift", "total_moments",
           "raw_cartesian_moments", "raw_from_oeprop_arrays", "total_moments_from_raw", "write_fchk",
           "esp_on_points"]

_RANK_NAMES = {1: "DIPOLE", 2: "QUADRUPOLE", 3: "OCTUPOLE", 4: "HEXADECAPOLE"}

DEFAULT_OPTIONS = {
    "scf_type": "df",
    "e_convergence": 1e-10,
    "d_convergence": 1e-9,
    "dft_radial_points": 99,
    "dft_spherical_points": 590,
}


def _psi4():
    try:
        import psi4
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("Psi4 is not available in this environment; use RUN_MODE='precomputed' "
                          "or the dmtut conda environment.") from exc
    return psi4


@contextlib.contextmanager
def _in_directory(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def setup(memory: str = "2 GB", threads: int | None = None, output_file: str | None = "psi4_output.dat",
          append: bool = False):
    """Set Psi4 memory, threads and output file. Returns the psi4 module."""
    psi4 = _psi4()
    psi4.set_memory(memory)
    psi4.set_num_threads(threads or max(1, (os.cpu_count() or 2) // 2))
    if output_file:
        Path(output_file).resolve().parent.mkdir(parents=True, exist_ok=True)   # Psi4 cannot create directories
        psi4.core.set_output_file(str(Path(output_file).resolve()), append)
    return psi4


def molecule(geom: Geometry, name: str | None = None):
    """Psi4 molecule from a Geometry (bohr, fixed frame)."""
    psi4 = _psi4()
    return psi4.geometry(geom.psi4_string(), name=name or geom.name)


def _set_options(basis: str, extra: dict | None):
    psi4 = _psi4()
    psi4.core.clean_options()
    opts = dict(DEFAULT_OPTIONS)
    opts["basis"] = basis
    opts.update(extra or {})
    psi4.set_options(opts)


def run_scf(geom: Geometry, method: str = "pbe0", basis: str = "aug-cc-pvtz",
            grac_shift: float | None = None, options: dict | None = None):
    """SCF (HF or DFT) in a fixed frame. Returns (energy, wavefunction).

    grac_shift : GRAC asymptotic-correction shift in E_h (DFT only), e.g. from
                 :func:`grac_shift`.  None means no correction.
    """
    psi4 = _psi4()
    extra = dict(options or {})
    if geom.multiplicity != 1:
        extra.setdefault("reference", "uhf" if method.lower() in ("hf", "scf") else "uks")
    if grac_shift is not None:
        if method.lower() in ("hf", "scf"):
            raise ValueError("the GRAC shift applies to DFT functionals, not HF")
        extra["dft_grac_shift"] = float(grac_shift)
    _set_options(basis, extra)
    mol = molecule(geom)
    E, wfn = psi4.energy(method, molecule=mol, return_wfn=True)
    return E, wfn


def grac_shift(geom: Geometry, functional: str = "pbe0", basis: str = "aug-cc-pvtz",
               options: dict | None = None) -> dict:
    """GRAC shift = IP - |eps_HOMO| from a Delta-SCF ionisation potential.

    Both the neutral and the cation are computed with the uncorrected
    functional, in the same basis.  Returns a dict with all the ingredients (E_h).
    """
    E0, wfn0 = run_scf(geom, functional, basis, None, options)
    eps = np.asarray(wfn0.epsilon_a().np)
    homo = float(eps[wfn0.nalpha() - 1])
    cation = Geometry(geom.symbols, geom.coords, geom.charge + 1,
                      2 if geom.multiplicity == 1 else geom.multiplicity - 1, geom.name + "_cation")
    Ep, _ = run_scf(cation, functional, basis, None, options)
    ip = Ep - E0
    return {"functional": functional, "basis": basis, "E_neutral": E0, "E_cation": Ep,
            "IP": ip, "eps_HOMO": homo, "shift": ip + homo}


def raw_from_oeprop_arrays(arrays: dict, net_charge: float) -> dict:
    """Raw Cartesian moments {(i, j, k): M_ijk} from Psi4 OEProp multipole arrays (no Psi4 needed).

    arrays : {l: flat array of the full rank-l tensor, 3**l numbers}, as Psi4 stores the variables
             "<title> DIPOLE", "<title> QUADRUPOLE", ... (l = 1 ... 4), about Psi4's origin (0, 0, 0)
    net_charge : M_000, the total charge (nuclei minus electrons)
    """
    raw = {(0, 0, 0): float(net_charge)}
    for l, values in arrays.items():
        arr = np.asarray(values, dtype=float).reshape(-1)
        if arr.size != 3**l:
            raise ValueError(f"unexpected size {arr.size} for rank {l} (expected {3**l})")
        tensor = arr.reshape((3,) * l)
        for idx in itertools.product(range(3), repeat=l):
            key = (idx.count(0), idx.count(1), idx.count(2))
            if key not in raw:
                raw[key] = float(tensor[idx])
    return raw


def raw_cartesian_moments(wfn, lmax: int = 4, title: str = "DMTUT") -> dict:
    """Raw Cartesian moments M_ijk about (0,0,0) from Psi4 OEProp, i+j+k <= lmax.

    Includes the nuclear contribution. M_000 is the net charge.
    """
    psi4 = _psi4()
    if not 1 <= lmax <= 4:
        raise ValueError("Psi4 OEProp multipoles are handled here for 1 <= lmax <= 4")
    psi4.oeprop(wfn, f"MULTIPOLE({lmax})", title=title)
    mol = wfn.molecule()
    Z = np.array([mol.Z(i) for i in range(mol.natom())])
    nel = wfn.nalpha() + wfn.nbeta()
    arrays = {l: np.asarray(wfn.variable(f"{title} {_RANK_NAMES[l]}"), dtype=float) for l in range(1, lmax + 1)}
    return raw_from_oeprop_arrays(arrays, Z.sum() - nel)


def total_moments_from_raw(raw: dict, origin, lmax: int = 4, meta: dict | None = None) -> SiteMultipoles:
    """Single-centre model (one site at `origin`, bohr) from raw Cartesian moments about (0, 0, 0)."""
    Q0 = h.cartesian_to_spherical(raw, lmax)                # about (0, 0, 0)
    o = np.asarray(origin, dtype=float)
    Q = shift(Q0, -o, lmax)                                 # site (0,0,0) seen from o
    return SiteMultipoles(["total"], o[None, :], Q[None, :], lmax, dict(meta or {}))


def total_moments(wfn, geom: Geometry | None = None, origin="COM", lmax: int = 4,
                  title: str = "DMTUT") -> SiteMultipoles:
    """Single-centre moments Q_lk of the whole molecule about `origin`.

    origin : "COM" (needs geom), "zero", or a 3-vector in bohr.
    """
    raw = raw_cartesian_moments(wfn, lmax, title)
    if isinstance(origin, str):
        if origin.upper() == "COM":
            if geom is None:
                raise ValueError("origin='COM' needs the Geometry")
            o = geom.center_of_mass()
        elif origin.lower() == "zero":
            o = np.zeros(3)
        else:
            raise ValueError("origin must be 'COM', 'zero' or a vector")
    else:
        o = np.asarray(origin, dtype=float)
    meta = {"source": "psi4 oeprop", "origin": o.tolist(), "origin_label": origin if isinstance(origin, str) else "custom",
            "psi4_version": _psi4().__version__}
    if geom is not None:
        meta["molecule"] = geom.name
    return total_moments_from_raw(raw, o, lmax, meta)


def write_fchk(wfn, path) -> Path:
    """Write a formatted checkpoint file for horton-part. Returns the path."""
    psi4 = _psi4()
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    psi4.fchk(wfn, str(path))
    return path


def esp_on_points(wfn, points_bohr, workdir=None) -> np.ndarray:
    """Exact electrostatic potential (nuclei + electrons, E_h/e) at points given in bohr.

    Uses Psi4's GRID_ESP, which reads grid.dat in the units of the molecule
    input (queried from the wavefunction's molecule, so this works for bohr
    and angstrom inputs alike).  The files are written in a scratch directory.
    """
    psi4 = _psi4()
    pts = np.atleast_2d(np.asarray(points_bohr, dtype=float))
    tmp = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="dmtut_esp_"))
    tmp.mkdir(parents=True, exist_ok=True)
    with _in_directory(tmp):
        units = str(wfn.molecule().units()).lower()
        scale = BOHR_TO_ANGSTROM if units.startswith("ang") else 1.0
        np.savetxt("grid.dat", pts * scale, fmt="%.12f")
        psi4.oeprop(wfn, "GRID_ESP")
        V = np.loadtxt("grid_esp.dat").reshape(-1)
    if V.size != len(pts):
        raise RuntimeError(f"GRID_ESP returned {V.size} values for {len(pts)} points")
    return V
