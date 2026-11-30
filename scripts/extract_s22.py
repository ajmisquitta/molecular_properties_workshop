#!/usr/bin/env python
"""Extract all S22 dimers (and their monomers, in the dimer frame) as XYZ files.

Source: the S22 database module shipped with Psi4 (share/psi4/databases/S22.py),
geometries from Jurecka et al., PCCP 8, 1985 (2006); reference interaction
energies S22B from Marshall et al., JCP 135, 194102 (2011).

    python scripts/extract_s22.py [path/to/S22.py] [--out data/xyz/s22]

If no path is given, the file is located through psi4.core.get_datadir().
Every dimer and monomer is checked against the database's nuclear repulsion
energies; the script stops if any disagrees.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dmtools.geometry import Geometry, contact_pair, nuclear_repulsion, write_xyz  # noqa: E402
from dmtools.units import ANGSTROM_TO_BOHR, BOHR_TO_ANGSTROM, HARTREE_TO_KJMOL  # noqa: E402


def locate_s22() -> Path:
    """Path of databases/S22.py inside the installed Psi4."""
    import psi4  # noqa: PLC0415
    return Path(psi4.core.get_datadir()) / "databases" / "S22.py"


def slug(text: str) -> str:
    """File-name-safe lower-case version of a system name."""
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def main():
    """Command-line entry point (see the module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("s22", nargs="?", help="path to Psi4's databases/S22.py")
    ap.add_argument("--out", default=str(ROOT / "data" / "xyz" / "s22"))
    args = ap.parse_args()
    src_path = Path(args.s22) if args.s22 else locate_s22()
    src = src_path.read_text()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    groups = {}
    for g in ("HB", "MX", "DD"):
        m = re.search(rf"^{g} = \[([0-9, ]+)\]", src, re.M)
        for n in m.group(1).split(","):
            groups[int(n)] = g
    names = dict((int(n), t) for n, t in re.findall(r"TAGL\['%s-%s-dimer'\s*% \(dbse,\s*(\d+)\)\]\s*=\s*'([^']+)'", src))
    bind = dict((int(n), float(v)) for n, v in re.findall(r"BIND_S22B\['%s-%s' % \(dbse,\s*(\d+)\)\]\s*=\s*(-?[0-9.]+)", src))
    nre = {k: float(v) for k, v in re.findall(r"DATA\['NUCLEAR REPULSION ENERGY'\]\['(S22-[^']+)'\]\s*=\s*([0-9.]+)", src)}

    index = []
    for n in range(1, 23):
        m = re.search(r"GEOS\['%s-%s-dimer' % \(dbse, '" + str(n) + r"'\)\] = qcdb.Molecule\(\"\"\"(.*?)\"\"\"\)", src, re.S)
        frags, cur = [], []
        for line in m.group(1).strip().splitlines():
            t = line.split()
            if line.strip() == "--":
                frags.append(cur)
                cur = []
            elif len(t) == 4 and t[0].isalpha():
                cur.append((t[0], [float(x) for x in t[1:]]))
        frags.append(cur)
        if len(frags) != 2:
            raise SystemExit(f"S22-{n}: expected two fragments")
        A = Geometry([s for s, _ in frags[0]], [[c * ANGSTROM_TO_BOHR for c in x] for _, x in frags[0]])
        B = Geometry([s for s, _ in frags[1]], [[c * ANGSTROM_TO_BOHR for c in x] for _, x in frags[1]])
        checks = {"dimer": nuclear_repulsion(A, B), "monoA-unCP": nuclear_repulsion(A), "monoB-unCP": nuclear_repulsion(B)}
        for key, val in checks.items():
            ref = nre[f"S22-{n}-{key}"]
            if abs(val - ref) > 1e-6 * max(1.0, ref):
                raise SystemExit(f"S22-{n} {key}: nuclear repulsion {val:.8f} != database {ref:.8f}")
        name = names[n]
        stem = f"s22_{n:02d}_{slug(name)}"
        cite = "S22 (Jurecka et al., PCCP 8, 1985 (2006)), from Psi4 databases/S22.py"
        write_xyz(A.symbols + B.symbols, [*A.coords_angstrom, *B.coords_angstrom], out / f"{stem}_dimer.xyz",
                  f"S22-{n} {name}; monomer A = first {A.natom} atoms; {cite}")
        write_xyz(A.symbols, A.coords_angstrom, out / f"{stem}_A.xyz", f"S22-{n} {name}: monomer A in the dimer frame")
        write_xyz(B.symbols, B.coords_angstrom, out / f"{stem}_B.xyz", f"S22-{n} {name}: monomer B in the dimer frame")
        i, j, d = contact_pair(A, B)
        index.append({"n": n, "name": name, "type": groups[n], "stem": stem,
                      "natom_A": A.natom, "natom_B": B.natom,
                      "nelec": A.nelectrons + B.nelectrons,
                      "E_int_S22B_kcalmol": bind[n],
                      "E_int_S22B_kJmol": round(bind[n] * 4.184, 3),
                      "contact": f"{A.symbols[i]}{i + 1}(A)...{B.symbols[j]}{j + 1}(B)",
                      "R_contact_angstrom": round(d * BOHR_TO_ANGSTROM, 4),
                      "R_com_angstrom": round(float(((B.center_of_mass() - A.center_of_mass()) ** 2).sum() ** 0.5) * BOHR_TO_ANGSTROM, 4)})
        print(f"S22-{n:2d} {name:<36s} {groups[n]}  {A.natom:2d}+{B.natom:2d} atoms  NRE ok")

    (out / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    typ = {"HB": "hydrogen-bonded", "MX": "mixed", "DD": "dispersion-dominated"}
    lines = ["# S22 dimers", "",
             "Geometries: Jurecka, Sponer, Cerny & Hobza, *PCCP* **8**, 1985 (2006). Reference interaction",
             "energies (S22B): Marshall, Burns & Sherrill, *JCP* **135**, 194102 (2011). Extracted from Psi4's",
             "`databases/S22.py` by `scripts/extract_s22.py` and checked against the database's nuclear",
             "repulsion energies. For each system: `<stem>_dimer.xyz`, and `<stem>_A.xyz`, `<stem>_B.xyz`",
             "(monomers in the dimer frame, ready for `run_monomer.py` and `run_sapt_scan.py`).", "",
             "Types: HB = hydrogen-bonded, MX = mixed, DD = dispersion-dominated. Cost grows steeply with",
             "size: systems with more than ~12 atoms per monomer need hours for aug-cc-pVTZ SAPT(DFT);",
             "start with aug-cc-pVDZ.", "",
             "| # | System | Type | Atoms A+B | Electrons | E_int S22B (kJ/mol) | Closest contact (Å) | COM–COM (Å) | File stem |",
             "|---:|---|:---:|:---:|---:|---:|---|---:|---|"]
    for e in index:
        lines.append(f"| {e['n']} | {e['name']} | {e['type']} | {e['natom_A']}+{e['natom_B']} | {e['nelec']} | "
                     f"{e['E_int_S22B_kJmol']:.2f} | {e['contact']} {e['R_contact_angstrom']:.3f} | "
                     f"{e['R_com_angstrom']:.3f} | `{e['stem']}` |")
    lines += [
        "", "## Suggested systems for experimentation", "",
        "Small and quick (aug-cc-pVDZ in minutes, aug-cc-pVTZ within an evening):", "",
        "* **1, ammonia dimer** (HB): compare with water; a weaker, less linear H-bond.",
        "* **3, formic acid dimer** (HB): two strong H-bonds; large electrostatics and penetration.",
        "* **8, methane dimer** (DD): the leading multipole term is octupole-octupole (R^-7), so the",
        "  multipole electrostatic energy is tiny and penetration dominates E(1)elst, much like Ne2.",
        "* **16, ethene-ethyne** (MX): quadrupole-quadrupole electrostatics.",
        "* **17, benzene-water** (MX): the benzene quadrupole interacting with the water dipole;",
        "  a good test of single-centre versus distributed models for a large, flat molecule.", "",
        "## No stored SAPT(DFT) data for these systems: how to generate it", "",
        "Stored reference energies are provided only for the core tutorial systems (water dimer,",
        "formamide dimer, Ne2). For any S22 system, run the same pipeline yourself, in the `dmtut`",
        "environment, from the repository root. Replace `<stem>` with the file stem from the table.", "",
        "```bash",
        "# 1. monomer moments (Psi4 PBE0-GRAC + horton-part); also computes and stores the GRAC shifts",
        "python scripts/run_monomer.py data/xyz/s22/<stem>_A.xyz --basis aug-cc-pvdz --methods mbis lisa",
        "python scripts/run_monomer.py data/xyz/s22/<stem>_B.xyz --basis aug-cc-pvdz --methods mbis lisa",
        "",
        "# 2. SAPT(DFT) radial scan (restartable; S22x5 'contact' convention)",
        "python scripts/run_sapt_scan.py --A data/xyz/s22/<stem>_A.xyz --B data/xyz/s22/<stem>_B.xyz \\",
        "       --basis aug-cc-pvdz --out data/reference/mine/sapt_<stem>_avdz.json",
        "```", "",
        "Then set `REFERENCE_SOURCE = \"mine\"` in NB3 and point it at your files. Practical advice:", "",
        "* Start with **aug-cc-pVDZ** and a few scan points (`--factors 0.9 1.0 1.2 1.5 2.0`, the S22x5",
        "  points) to gauge the cost before an overnight aug-cc-pVTZ run.",
        "* Long runs are best started from a terminal (with `nohup ... &`), not from a notebook.",
        "  The scan script writes each point as it finishes, so an interrupted run can be restarted",
        "  with the same command.",
        "* For monomers with more than ~12 atoms, aug-cc-pVTZ SAPT(DFT) needs a workstation (tens of GB",
        "  of memory and hours); check `--memory` and `--threads`.", ""]
    (out / "README.md").write_text("\n".join(lines))
    print(f"wrote {len(index)} systems to {out}")


if __name__ == "__main__":
    main()
