#!/usr/bin/env python
"""Partition an existing fchk density with horton-part (no Psi4 needed).

Use this to add a method to a monomer that has already been computed by run_monomer.py, e.g.
the Becke counter-example used in Notebook 1:

    python scripts/partition_fchk.py data/precomputed/h2o_A_s22_2_avdz.fchk --methods becke

Writes <stem>_<method>.json and .mom next to the fchk (or in --out), using the same grid
settings as run_monomer.py (read from <stem>_run.json when present), and prints the sum-rule
check: the atomic moments summed about the centre of mass, against the Psi4 total moments
(<stem>_total.json).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from dmtools import horton_driver as hd  # noqa: E402
from dmtools.io_formats import from_json, to_json, write_punch  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fchk", type=Path)
    ap.add_argument("--methods", nargs="+", default=["becke"], choices=sorted(hd.METHODS))
    ap.add_argument("--lmax", type=int, default=4)
    ap.add_argument("--grid", default=None, help="angular grid preset (default: as in <stem>_run.json, else 'fine')")
    ap.add_argument("--nrad", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    stem = args.fchk.with_suffix("")
    out = args.out or args.fchk.parent
    out.mkdir(parents=True, exist_ok=True)
    run_file = Path(f"{stem}_run.json")
    run = json.loads(run_file.read_text()) if run_file.exists() else {}
    grid = args.grid or run.get("grid", {}).get("preset", "fine")
    nrad = args.nrad or run.get("grid", {}).get("nrad", 150)
    dens = hd.load_density(args.fchk, preset=grid, nrad=nrad)
    total_file = Path(f"{stem}_total.json")
    total = from_json(total_file) if total_file.exists() else None
    print(f"{args.fchk.name}: grid {grid}/{nrad}, N = {dens.nelectrons:.6f}")
    for method in args.methods:
        model, _ = hd.partition(dens, method, lmax=args.lmax)
        model.meta.update({k: run[k] for k in ("molecule", "functional", "basis", "grac_shift") if k in run})
        tag = out / f"{stem.name}_{method}"
        to_json(model, f"{tag}.json")
        write_punch(model, f"{tag}.mom", title=f"{run.get('molecule', stem.name)} {method.upper()} distributed moments",
                    comments=[f"{run.get('functional', '')}/{run.get('basis', '')}, horton-part"])
        q = " ".join(f"{lab}{v:+.4f}" for lab, v in zip(model.labels, model.Q[:, 0]))
        line = f"  {method:6s}: {q}"
        if total is not None:
            summed = model.total(total.positions[0], args.lmax).Q[0]
            err = [float(np.max(np.abs(summed[l*l:(l+1)**2] - total.Q[0, l*l:(l+1)**2]))) for l in range(args.lmax + 1)]
            line += "; |sum - Psi4| by rank " + " ".join(f"{e:.1e}" for e in err)
        print(line)


if __name__ == "__main__":
    main()
