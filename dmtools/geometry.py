"""Molecular geometries: XYZ files, centres of mass, Psi4 input strings.

Coordinates are held in bohr internally; XYZ files are in angstrom.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .units import ANGSTROM_TO_BOHR, ATOMIC_MASSES, BOHR_TO_ANGSTROM

__all__ = ["Geometry", "read_xyz", "write_xyz", "ATOMIC_NUMBERS", "contact_pair",
           "scan_shift", "nuclear_repulsion", "dimer_psi4_string"]

ATOMIC_NUMBERS = {s: i + 1 for i, s in enumerate(
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar".split())}


def _clean_symbol(s: str) -> str:
    s = "".join(ch for ch in s if ch.isalpha())
    return s[:1].upper() + s[1:].lower()


@dataclass
class Geometry:
    """A molecule: element symbols, coordinates (bohr), charge, multiplicity."""

    symbols: list
    coords: np.ndarray                 # (natom, 3) bohr
    charge: int = 0
    multiplicity: int = 1
    name: str = "molecule"
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.symbols = [_clean_symbol(s) for s in self.symbols]
        self.coords = np.atleast_2d(np.asarray(self.coords, dtype=float))
        if self.coords.shape != (len(self.symbols), 3):
            raise ValueError("coords must have shape (natom, 3)")
        for s in self.symbols:
            if s not in ATOMIC_NUMBERS:
                raise ValueError(f"unsupported element {s!r}")

    # -- constructors ----------------------------------------------------
    @classmethod
    def from_xyz(cls, path, charge: int = 0, multiplicity: int = 1, name: str | None = None) -> "Geometry":
        """Read an XYZ file (angstrom) into a Geometry (bohr); `name` defaults to the file stem."""
        symbols, coords_ang, comment = read_xyz(path)
        name = name or Path(path).stem
        return cls(symbols, coords_ang * ANGSTROM_TO_BOHR, charge, multiplicity, name, {"comment": comment, "source": str(path)})

    # -- properties --------------------------------------------------------
    @property
    def natom(self) -> int:
        """Number of atoms."""
        return len(self.symbols)

    @property
    def numbers(self) -> np.ndarray:
        """Atomic numbers Z_a."""
        return np.array([ATOMIC_NUMBERS[s] for s in self.symbols])

    @property
    def masses(self) -> np.ndarray:
        """Most-abundant-isotope masses (u), used for the centre of mass."""
        return np.array([ATOMIC_MASSES[s] for s in self.symbols])

    @property
    def coords_angstrom(self) -> np.ndarray:
        """Coordinates converted to angstrom."""
        return self.coords * BOHR_TO_ANGSTROM

    @property
    def nelectrons(self) -> int:
        """Number of electrons: sum of Z_a minus the molecular charge."""
        return int(self.numbers.sum() - self.charge)

    def center_of_mass(self) -> np.ndarray:
        """Centre of mass (bohr), most-abundant-isotope masses."""
        m = self.masses
        return m @ self.coords / m.sum()

    def site_labels(self) -> list[str]:
        """Labels numbered per element, as GDMA does: O1, H1, H2, C1, ..."""
        count: dict[str, int] = {}
        out = []
        for s in self.symbols:
            count[s] = count.get(s, 0) + 1
            out.append(f"{s}{count[s]}")
        return out

    # -- transformations -----------------------------------------------------
    def translate(self, d_bohr) -> "Geometry":
        """Return a copy moved rigidly by d_bohr (3-vector, bohr)."""
        return Geometry(self.symbols, self.coords + np.asarray(d_bohr, float), self.charge,
                        self.multiplicity, self.name, dict(self.meta))

    def rotate(self, Rmat, center=None) -> "Geometry":
        """Return a copy rotated actively by Rmat about `center` (default: the centre of mass)."""
        c = self.center_of_mass() if center is None else np.asarray(center, float)
        return Geometry(self.symbols, (self.coords - c) @ np.asarray(Rmat, float).T + c,
                        self.charge, self.multiplicity, self.name, dict(self.meta))

    # -- output ---------------------------------------------------------------
    def psi4_string(self, extra: str = "") -> str:
        """Psi4 molecule block in bohr with the frame fixed (no_com, no_reorient, c1)."""
        lines = [f"{self.charge} {self.multiplicity}"]
        for s, (x, y, z) in zip(self.symbols, self.coords):
            lines.append(f"{s:<2s} {x:20.12f} {y:20.12f} {z:20.12f}")
        lines += ["units bohr", "symmetry c1", "no_com", "no_reorient"]
        if extra:
            lines.append(extra)
        return "\n".join(lines) + "\n"

    def to_xyz(self, path=None, comment: str | None = None) -> str:
        """Write the geometry as an XYZ file (angstrom); returns the text."""
        return write_xyz(self.symbols, self.coords_angstrom, path, comment if comment is not None else self.name)


def read_xyz(path) -> tuple[list[str], np.ndarray, str]:
    """Read a standard XYZ file: (symbols, coordinates in angstrom, comment line)."""
    lines = Path(path).read_text().splitlines()
    if not lines:
        raise ValueError(f"{path}: empty file")
    n = int(lines[0].split()[0])
    comment = lines[1].strip() if len(lines) > 1 else ""
    symbols, coords = [], []
    for line in lines[2:2 + n]:
        t = line.split()
        symbols.append(t[0])
        coords.append([float(v) for v in t[1:4]])
    if len(symbols) != n:
        raise ValueError(f"{path}: expected {n} atoms, found {len(symbols)}")
    return symbols, np.array(coords), comment


def write_xyz(symbols, coords_angstrom, path=None, comment: str = "") -> str:
    """Write an XYZ file (angstrom). Returns the text."""
    coords_angstrom = np.atleast_2d(coords_angstrom)
    lines = [str(len(symbols)), comment]
    lines += [f"{s:<2s} {x:16.10f} {y:16.10f} {z:16.10f}" for s, (x, y, z) in zip(symbols, coords_angstrom)]
    text = "\n".join(lines) + "\n"
    if path is not None:
        Path(path).write_text(text)
    return text


# ---------------------------------------------------------------------------
# Dimers and rigid-body scans
# ---------------------------------------------------------------------------

def contact_pair(A: Geometry, B: Geometry) -> tuple[int, int, float]:
    """Indices (i in A, j in B) and distance (bohr) of the closest intermolecular atom pair."""
    D = np.linalg.norm(A.coords[:, None, :] - B.coords[None, :, :], axis=2)
    i, j = np.unravel_index(int(D.argmin()), D.shape)
    return int(i), int(j), float(D[i, j])


def scan_shift(A: Geometry, B: Geometry, factor: float, mode: str = "contact",
               direction=None, ref_distance: float | None = None) -> tuple[np.ndarray, dict]:
    """Rigid translation of B (bohr) for one point of a radial scan.

    mode = "contact" : S22x5 convention (Grafova et al., JCTC 6, 2365 (2010)).
                       B moves along the vector from atom i of A to atom j of B
                       (the closest contact in the input geometry) so that this
                       distance becomes factor * d_contact.
    mode = "com"     : B moves along COM_A -> COM_B so the COM-COM distance
                       becomes factor * R_com.
    mode = "vector"  : B's COM is placed at COM_A + factor * ref_distance * u,
                       with u = `direction` (unit vector) and ref_distance in
                       bohr.  Used for atoms (e.g. Ne2 built from two copies of
                       one atom at the origin).

    Returns (shift, info) where info records the reference distance, the
    direction and the resulting COM-COM and contact distances.
    """
    comA, comB = A.center_of_mass(), B.center_of_mass()
    if mode == "contact":
        i, j, d0 = contact_pair(A, B)
        u = (B.coords[j] - A.coords[i]) / d0
        shift = (factor - 1.0) * d0 * u
        info = {"mode": mode, "contact_atoms": [i, j], "ref_distance": d0}
    elif mode == "com":
        v = comB - comA
        d0 = float(np.linalg.norm(v))
        u = v / d0
        shift = (factor - 1.0) * d0 * u
        info = {"mode": mode, "ref_distance": d0}
    elif mode == "vector":
        if direction is None or ref_distance is None:
            raise ValueError("mode='vector' needs direction and ref_distance")
        u = np.asarray(direction, dtype=float)
        u = u / np.linalg.norm(u)
        shift = comA + factor * ref_distance * u - comB
        d0 = float(ref_distance)
        info = {"mode": mode, "ref_distance": d0}
    else:
        raise ValueError("mode must be 'contact', 'com' or 'vector'")
    Bs = B.translate(shift)
    info.update({"factor": float(factor), "direction": u.tolist(), "shift": shift.tolist(),
                 "R_com": float(np.linalg.norm(Bs.center_of_mass() - comA)),
                 "R_min_contact": contact_pair(A, Bs)[2]})
    if mode == "contact":
        i, j = info["contact_atoms"]
        info["R_ref_pair"] = float(np.linalg.norm(Bs.coords[j] - A.coords[i]))   # = factor * d_contact
    return shift, info


def nuclear_repulsion(*geoms: Geometry) -> float:
    """Nuclear repulsion energy (hartree) of the combined system."""
    Z = np.concatenate([g.numbers for g in geoms]).astype(float)
    X = np.vstack([g.coords for g in geoms])
    D = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
    iu = np.triu_indices(len(Z), 1)
    return float(np.sum(Z[iu[0]] * Z[iu[1]] / D[iu]))


def dimer_psi4_string(A: Geometry, B: Geometry) -> str:
    """Psi4 dimer block (two fragments separated by --), bohr, fixed frame."""
    def frag(g):
        """Lines of one Psi4 fragment: charge/multiplicity and atoms in bohr."""
        return [f"{g.charge} {g.multiplicity}"] + [f"{s:<2s} {x:20.12f} {y:20.12f} {z:20.12f}"
                                                  for s, (x, y, z) in zip(g.symbols, g.coords)]
    lines = frag(A) + ["--"] + frag(B) + ["units bohr", "symmetry c1", "no_com", "no_reorient"]
    return "\n".join(lines) + "\n"
