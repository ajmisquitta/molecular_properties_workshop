#!/usr/bin/env python
"""Data for Notebook 5: how distributed multipoles depend on the integration grid and on the basis sets.

For each fchk file (one monomer; Psi4 is not needed, the density is read from the file) this script

1. partitions the density with every requested *variant* (method and, for L-ISA, the pro-atom basis)
   on every requested integration grid, and writes the moments as dmtools JSON files:
       <out>/<stem>/<grid>__<variant>.json            e.g. fine-150__lisa-gauss.json
2. computes the *exact* electrostatic potential of the molecule (analytic integrals over the
   wavefunction's basis, no grid and no multipole expansion) along probe lines, and writes
       <out>/<stem>/esp_lines.json
   (normal to the molecular plane through the centroid of the nuclei, and outwards through each atom).
   These are the reference for the rank-convergence tests (a point charge scanned along a line,
   as in Mulvey, Jordan and Misquitta, 2026).

Variants: mbis, isa, gisa, becke, and lisa:<basis> with <basis> = gauss | slater | path/to/basis.json
(an L-ISA pro-atom basis in horton-part's JSON format; see scripts/README.md for the format).

    python scripts/robustness_data.py data/precomputed/h2o_A_s22_2_avdz.fchk \\
        --grids medium:100 fine:150 ultrafine:250 --variants mbis lisa:gauss lisa:slater
    python scripts/robustness_data.py data/precomputed/*_avdz.fchk --grids fine:150 --variants isa

The main basis set (that of the wavefunction) enters through the fchk file: run the same command on
the aug-cc-pVTZ fchk files to compare basis sets.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from dmtools.io_formats import to_json  # noqa: E402
from dmtools.units import BOHR_TO_ANGSTROM  # noqa: E402

DEFAULT_OUT = ROOT / "data" / "robustness"


def variant_spec(text: str) -> tuple[str, str, dict]:
    """'lisa:slater' -> ('lisa-slater', 'lisa', {'basis_func': 'slater'}); 'mbis' -> ('mbis', 'mbis', {})."""
    if ":" in text:
        method, basis = text.split(":", 1)
        tag = Path(basis).stem if basis.endswith(".json") else basis
        return f"{method}-{tag}", method, {"basis_func": basis}
    return text, text, {}


def grid_tag(spec: str) -> tuple[str, str, int]:
    """'fine:150' -> ('fine-150', 'fine', 150)."""
    preset, nrad = spec.split(":")
    return f"{preset}-{nrad}", preset, int(nrad)


def molecular_frame(coords):
    """Centroid of the nuclei and an orthonormal frame: e1, e2 in the best molecular plane, e3 normal to it."""
    centre = coords.mean(axis=0)
    _, _, vt = np.linalg.svd(coords - centre)
    return centre, vt[0], vt[1], vt[2]


def probe_lines(dens, start=1.5, stop=10.0, npts=69):
    """Probe lines (bohr): along the normal to the molecular plane through the centroid of the nuclei,
    and outwards from the centroid through each atom, starting `start` angstrom beyond the atom."""
    coords = dens.coordinates
    centre, _, _, normal = molecular_frame(coords)
    s = np.linspace(start, stop, npts) / BOHR_TO_ANGSTROM
    labels = dens.site_labels()
    lines = {"normal": {"origin": centre, "direction": normal, "label": "normal to the molecular plane"}}
    for a in range(len(coords)):
        u = coords[a] - centre
        u /= np.linalg.norm(u)
        lines[f"through-{labels[a]}"] = {"origin": coords[a], "direction": u, "label": f"outwards through {labels[a]}"}
    out = {}
    for name, ln in lines.items():
        pts = ln["origin"] + s[:, None] * ln["direction"]
        out[name] = {"label": ln["label"], "origin_bohr": ln["origin"].tolist(),
                     "direction": ln["direction"].tolist(), "s_angstrom": (s * BOHR_TO_ANGSTROM).tolist(),
                     "points_bohr": pts.tolist(), "V_exact": dens.esp_at(pts).tolist()}
    return out


def main(argv=None):
    """Command-line entry point (see the module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fchk", nargs="+", type=Path)
    ap.add_argument("--grids", nargs="+", default=["fine:150"], help="preset:nrad")
    ap.add_argument("--variants", nargs="+", default=["mbis", "lisa:gauss", "lisa:slater"])
    ap.add_argument("--lmax", type=int, default=4)
    ap.add_argument("--threshold", type=float, default=1e-8)
    ap.add_argument("--no-esp", action="store_true", help="skip the exact-ESP probe lines")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    from dmtools import horton_driver as hd  # noqa: PLC0415

    for fchk in args.fchk:
        stem = fchk.stem
        folder = args.out / stem
        folder.mkdir(parents=True, exist_ok=True)
        print(f"== {fchk}")
        for gspec in args.grids:
            gtag, preset, nrad = grid_tag(gspec)
            t0 = time.time()
            dens = hd.load_density(fchk, preset=preset, nrad=nrad)
            print(f"   grid {gtag}: {dens.grid.size} points, N = {dens.nelectrons:.8f} [{time.time() - t0:.1f} s]")
            if not args.no_esp and not (folder / "esp_lines.json").exists():
                t0 = time.time()
                lines = probe_lines(dens)
                (folder / "esp_lines.json").write_text(json.dumps({"fchk": str(fchk.name), "lines": lines}, indent=1) + "\n")
                print(f"   exact ESP on {len(lines)} probe lines [{time.time() - t0:.1f} s]")
            for vspec in args.variants:
                vtag, method, extra = variant_spec(vspec)
                path = folder / f"{gtag}__{vtag}.json"
                t0 = time.time()
                try:
                    model, _ = hd.partition(dens, method, lmax=args.lmax, threshold=args.threshold, **extra)
                except Exception as exc:  # noqa: BLE001  -- record and continue
                    print(f"      {vtag:14s} FAILED: {type(exc).__name__}: {exc}")
                    continue
                model.meta.pop("proatoms", None)                 # keep these files small
                model.meta.update({"variant": vtag, "grid_tag": gtag, "fchk": fchk.name,
                                   "aim_basis": extra.get("basis_func")})
                to_json(model, path)
                print(f"      {vtag:14s} q = {np.round(model.Q[:, 0], 4)}  [{time.time() - t0:.1f} s, "
                      f"{model.meta.get('niter')} it]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
