"""Physical constants and unit conversions (CODATA 2018).

dmtools works in atomic units internally: lengths in bohr, energies in
hartree, moments in e a0^l, potentials in E_h/e.  Convert only for display.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "BOHR_TO_ANGSTROM", "ANGSTROM_TO_BOHR",
    "HARTREE_TO_KJMOL", "HARTREE_TO_KCALMOL", "HARTREE_TO_EV", "HARTREE_TO_CM1",
    "EA0_TO_DEBYE", "convert_energy", "moment_to_si_like", "ATOMIC_MASSES",
]

BOHR_TO_ANGSTROM = 0.529177210903
ANGSTROM_TO_BOHR = 1.0 / BOHR_TO_ANGSTROM

HARTREE_TO_KJMOL = 2625.4996394799
HARTREE_TO_KCALMOL = 627.5094740631
HARTREE_TO_EV = 27.211386245988
HARTREE_TO_CM1 = 219474.6313632

EA0_TO_DEBYE = 2.541746473          # 1 e a0 in debye

_ENERGY = {
    "hartree": 1.0, "eh": 1.0, "au": 1.0,
    "kj/mol": HARTREE_TO_KJMOL, "kjmol": HARTREE_TO_KJMOL,
    "kcal/mol": HARTREE_TO_KCALMOL, "kcalmol": HARTREE_TO_KCALMOL,
    "ev": HARTREE_TO_EV,
    "cm-1": HARTREE_TO_CM1, "cm^-1": HARTREE_TO_CM1,
}


def convert_energy(value, frm: str = "hartree", to: str = "kJ/mol"):
    """Convert energies between hartree, kJ/mol, kcal/mol, eV and cm^-1."""
    f, t = frm.lower().replace(" ", ""), to.lower().replace(" ", "")
    if f not in _ENERGY or t not in _ENERGY:
        raise ValueError(f"unknown energy unit; choose from {sorted(set(_ENERGY))}")
    return np.asarray(value, dtype=float) * _ENERGY[t] / _ENERGY[f] if np.ndim(value) else value * _ENERGY[t] / _ENERGY[f]


def moment_to_si_like(value, l: int):
    """Rank-l moment in e a0^l -> debye angstrom^(l-1) (D, D A, D A^2, ...)."""
    return value * EA0_TO_DEBYE * BOHR_TO_ANGSTROM ** (l - 1)


# Most-abundant-isotope masses (u), enough for centres of mass of tutorial molecules.
ATOMIC_MASSES = {
    "H": 1.00782503223, "He": 4.00260325413, "Li": 7.0160034366, "Be": 9.012183065,
    "B": 11.00930536, "C": 12.0, "N": 14.00307400443, "O": 15.99491461957,
    "F": 18.99840316273, "Ne": 19.9924401762, "Na": 22.989769282, "Mg": 23.985041697,
    "Al": 26.98153853, "Si": 27.97692653465, "P": 30.97376199842, "S": 31.9720711744,
    "Cl": 34.968852682, "Ar": 39.9623831237,
}
