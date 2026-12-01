#!/usr/bin/env python
"""Convert a CamCASP ISA auxiliary basis (one file per element) to horton-part's L-ISA basis JSON.

CamCASP ISA bases (e.g. camcasp/basis/auxiliary/ISA/set2, used by BS-ISA) list uncontracted s-type
Gaussians, one per block:

    ! comment lines
       1  s
     256.0     1.0          <- exponent alpha (bohr^-2), contraction coefficient (must be a single primitive)

horton-part's L-ISA expands each pro-atom in normalised functions N(alpha, n) exp(-alpha r^n); a Gaussian
s function is n = 2 with the same alpha. The initial populations are spread equally over the functions of
each element (Z/nfunc); L-ISA is a convex problem, so they affect only the number of iterations.

    python scripts/camcasp_basis_to_json.py /path/to/ISA/set2 data/lisa_bases/set2.json --name set2

Files whose names are not element symbols (CamCASP's X, Y, ... dummy-site bases) are skipped and reported.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# element symbols up to Xe (CamCASP's set2 goes up to I)
_SYMBOLS = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
            "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe").split()
ATOMIC_NUMBERS = {s: i + 1 for i, s in enumerate(_SYMBOLS)}


def read_camcasp_s_basis(path: Path) -> list[float]:
    """Exponents of the uncontracted s Gaussians in one CamCASP basis file (comments '!' ignored)."""
    lines = [ln.split("!")[0].strip() for ln in path.read_text().splitlines()]
    lines = [ln for ln in lines if ln]
    exps = []
    k = 0
    while k < len(lines):
        head = lines[k].split()
        if len(head) != 2 or head[1].lower() != "s":
            raise ValueError(f"{path.name}: expected '<nprim> s', got {lines[k]!r}")
        nprim = int(head[0])
        if nprim != 1:
            raise ValueError(f"{path.name}: contracted functions ({nprim} primitives) are not supported")
        alpha, coeff = (float(x.replace("D", "E").replace("d", "e")) for x in lines[k + 1].split()[:2])
        if abs(coeff - 1.0) > 1e-12:
            raise ValueError(f"{path.name}: coefficient {coeff} != 1 for a single primitive")
        exps.append(alpha)
        k += 2
    return exps


def convert(folder: Path, name: str) -> tuple[dict, list[str]]:
    """Return the aim-lisa-basis-v1 dictionary and the list of skipped files."""
    elements, skipped = {}, []
    for f in sorted(folder.iterdir()):
        if f.name.startswith(".") or not f.is_file():
            continue
        z = ATOMIC_NUMBERS.get(f.name) if f.name == f.name.capitalize() else None   # "Y" is yttrium, but
        if f.name in ("X", "Y", "Y-a"):                                               # CamCASP uses X, Y for dummy sites
            z = None
        if z is None:
            skipped.append(f.name)
            continue
        exps = sorted(read_camcasp_s_basis(f), reverse=True)
        n = len(exps)
        elements[str(z)] = {"symbol": f.name.capitalize(), "orders": [2] * n, "exponents": exps,
                            "initials": [z / n] * n}
    data = {"format": "aim-lisa-basis-v1", "name": name,
            "description": f"CamCASP ISA auxiliary basis '{name}' (uncontracted s Gaussians), converted for L-ISA",
            "source": str(folder.name), "units": "exponents in bohr^-2 (Gaussian, order 2)",
            "elements": dict(sorted(elements.items(), key=lambda kv: int(kv[0])))}
    return data, skipped


def main(argv=None):
    """Command-line entry point (see the module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--name", default=None)
    args = ap.parse_args(argv)
    data, skipped = convert(args.folder, args.name or args.folder.name)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {args.out}: {len(data['elements'])} elements "
          f"({', '.join(v['symbol'] + ':' + str(len(v['exponents'])) for v in data['elements'].values())})")
    if skipped:
        print("skipped (not element symbols):", ", ".join(skipped))
    return 0


if __name__ == "__main__":
    sys.exit(main())
