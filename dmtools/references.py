"""Reference-data files: naming, the GRAC-shift cache, and SAPT(DFT) scan files.

SAPT scan files follow the ``dmtools-sapt/1`` schema (see
docs/plans/07_reference_data_production.md); energies are stored in hartree only.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np

__all__ = ["basis_code", "grac_key", "load_grac_cache", "lookup_grac", "store_grac",
           "SAPT_SCHEMA", "load_sapt", "write_json_atomic", "DEFAULT_FACTORS", "S22X5_FACTORS",
           "PREFERRED_BASES", "stored_basis"]

SAPT_SCHEMA = "dmtools-sapt/1"
S22X5_FACTORS = [0.9, 1.0, 1.2, 1.5, 2.0]
DEFAULT_FACTORS = [0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.20, 1.30, 1.40,
                   1.50, 1.75, 2.00, 2.25, 2.50]

_BASIS_CODES = {"aug-cc-pvdz": "avdz", "aug-cc-pvtz": "avtz", "aug-cc-pvqz": "avqz",
                "d-aug-cc-pvdz": "davdz", "d-aug-cc-pvtz": "davtz",
                "cc-pvdz": "vdz", "cc-pvtz": "vtz", "jun-cc-pvdz": "jvdz", "sto-3g": "sto3g"}


def basis_code(basis: str) -> str:
    """Short tag for file names: 'aug-cc-pVTZ' -> 'avtz'."""
    b = basis.lower()
    return _BASIS_CODES.get(b, re.sub(r"[^a-z0-9]+", "", b))


def write_json_atomic(path, obj) -> None:
    """Write JSON via a temporary file and rename, so an interrupted run never leaves half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# GRAC shift cache: {key: {...}} with key = "<molecule>|<functional>|<basis>"
# ---------------------------------------------------------------------------

def grac_key(molecule: str, functional: str, basis: str) -> str:
    """Cache key '<molecule>|<functional>|<basis>' (lower-case functional and basis)."""
    return f"{molecule}|{functional.lower()}|{basis.lower()}"


def load_grac_cache(path) -> dict:
    """The whole GRAC cache as a dict ({} if the file does not exist)."""
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else {}


def lookup_grac(path, molecule: str, functional: str, basis: str) -> dict | None:
    """Cached GRAC entry for (molecule, functional, basis), or None."""
    return load_grac_cache(path).get(grac_key(molecule, functional, basis))


def store_grac(path, molecule: str, result: dict) -> None:
    """Add or replace the entry for `molecule` (result from psi4_driver.grac_shift)."""
    cache = load_grac_cache(path)
    cache[grac_key(molecule, result["functional"], result["basis"])] = {"molecule": molecule, **result}
    write_json_atomic(path, cache)


# ---------------------------------------------------------------------------
# SAPT scan files
# ---------------------------------------------------------------------------

def load_sapt(path) -> dict:
    """Load a SAPT scan file and return arrays sorted by R_factor.

    Returns a dict with 'meta' (everything except the points), 'R_factor',
    'R_com_bohr', 'R_ref_bohr', 'shift_bohr' (translation of monomer B for each
    point, shape (npts, 3)) and one array per component in hartree
    ('elst1', 'exch1', 'ind2', 'disp2', 'total', ... whatever was stored).
    """
    doc = json.loads(Path(path).read_text())
    if doc.get("schema") != SAPT_SCHEMA:
        raise ValueError(f"{path}: not a {SAPT_SCHEMA} file")
    pts = sorted(doc["points"], key=lambda p: p["R_factor"])
    out = {"meta": {k: v for k, v in doc.items() if k != "points"},
           "R_factor": np.array([p["R_factor"] for p in pts]),
           "R_com_bohr": np.array([p["R_com_bohr"] for p in pts]),
           "R_ref_bohr": np.array([p.get("R_ref_bohr", np.nan) for p in pts]),
           "shift_bohr": np.array([p.get("shift_bohr", [np.nan] * 3) for p in pts])}
    keys = sorted({k for p in pts for k in p["components_hartree"]})
    for k in keys:
        out[k] = np.array([p["components_hartree"].get(k, np.nan) for p in pts])
    return out


# The default level of theory of the stored data (Alston, 1 Dec 2026): aug-cc-pVTZ densities, L-ISA with the set2
# pro-atom basis. aug-cc-pVDZ data (L-ISA with horton-part's gauss basis) are the fallback until aVTZ data exist.
PREFERRED_BASES = ("aug-cc-pvtz", "aug-cc-pvdz")


def stored_basis(root, preferred=PREFERRED_BASES, verbose=True) -> str:
    """The first basis in `preferred` for which the stored core data exist (monomer moments and SAPT scans).

    Lets the notebooks default to aug-cc-pVTZ and fall back to aug-cc-pVDZ while the aVTZ data are being made.
    """
    from pathlib import Path
    root = Path(root)
    for basis in preferred:
        code = basis_code(basis)
        need = [root / "data/precomputed" / f"h2o_A_s22_2_{code}_total.json",
                root / "data/reference" / f"sapt_water_dimer_{code}.json"]
        if all(p.exists() for p in need):
            if verbose and basis != preferred[0]:
                print(f"note: no stored {preferred[0]} data yet; using {basis}")
            return basis
    raise FileNotFoundError(f"no stored data for any of {preferred} under {root}")

