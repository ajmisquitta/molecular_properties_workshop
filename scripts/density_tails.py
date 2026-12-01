#!/usr/bin/env python
"""Data for Notebook 5, Section 9: the asymptotic decay of the molecular density.

For each fchk file, the electron density is evaluated from the wavefunction (no grid) along a line that starts at
the heaviest atom and points away from the centroid of the nuclei (for an atom: along z), from 0.25 to 14 bohr.
The output, one JSON file for all molecules, also records the HOMO eigenvalue read from the fchk file.

    python scripts/density_tails.py data/precomputed/{h2o_A_s22_2,formamide_A_s22_4,ne}_avtz.fchk \\
        --out data/reference/density_tails_avtz.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from dmtools.horton_driver import load_density


def tail_line(fchk, rmin=0.25, rmax=14.0, npts=551):
    dens = load_density(fchk, preset="coarse", nrad=50)    # the grid is not used; rho comes from the basis
    mol = dens.mol
    X, Z = np.asarray(mol.atcoords), np.asarray(mol.atnums)
    a = int(np.argmax(Z))
    u = X[a] - X.mean(axis=0)
    u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-6 else np.array([0.0, 0.0, 1.0])
    r = np.linspace(rmin, rmax, npts)
    rho = dens.density_at(X[a] + r[:, None] * u)
    occ, eps = np.asarray(mol.mo.occs), np.asarray(mol.mo.energies)
    return {"atom_index": a, "atom_Z": int(Z[a]), "direction": u.tolist(), "r_bohr": r.tolist(),
            "rho": rho.tolist(), "eps_HOMO": float(eps[occ > 0].max())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fchk", nargs="+")
    ap.add_argument("--out", default="data/reference/density_tails_avtz.json")
    args = ap.parse_args()
    out = {"units": {"r": "bohr", "rho": "e/bohr^3", "eps": "hartree"},
           "note": "density along a line from the heaviest atom, away from the centroid of the nuclei"}
    for f in args.fchk:
        stem = Path(f).stem
        out[stem] = tail_line(f)
        print(f"{stem}: eps_HOMO = {out[stem]['eps_HOMO']:.4f} hartree")
    Path(args.out).write_text(json.dumps(out, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
