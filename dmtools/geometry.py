"""Molecular geometries: XYZ files, centres of mass, Psi4 input strings.

Coordinates are held in bohr internally; XYZ files are in angstrom.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .units import ANGSTROM_TO_BOHR, ATOMIC_MASSES, BOHR_TO_ANGSTROM

__all__ = ["Geometry", "read_xyz", "write_xyz", "ATOMIC_NUMBERS"]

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
        symbols, coords_ang, comment = read_xyz(path)
        name = name or Path(path).stem
        return cls(symbols, coords_ang * ANGSTROM_TO_BOHR, charge, multiplicity, name, {"comment": comment, "source": str(path)})

    # -- properties --------------------------------------------------------
    @property
    def natom(self) -> int:
        return len(self.symbols)

    @property
    def numbers(self) -> np.ndarray:
        return np.array([ATOMIC_NUMBERS[s] for s in self.symbols])

    @property
    def masses(self) -> np.ndarray:
        return np.array([ATOMIC_MASSES[s] for s in self.symbols])

    @property
    def coords_angstrom(self) -> np.ndarray:
        return self.coords * BOHR_TO_ANGSTROM

    @property
    def nelectrons(self) -> int:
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
        return Geometry(self.symbols, self.coords + np.asarray(d_bohr, float), self.charge,
                        self.multiplicity, self.name, dict(self.meta))

    def rotate(self, Rmat, center=None) -> "Geometry":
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
