#!/usr/bin/env python
"""Convergence of distributed (atomic) multipoles with integration grid and L-ISA basis.

The sum rule (atomic moments add up to the molecular moments) only tests the integration of the
*total* density: it holds for any weights. This script tests the atomic moments themselves.

    python scripts/convergence_study.py data/precomputed/h2o_B_s22_2_avdz.fchk
    python scripts/convergence_study.py data/precomputed/formamide_A_s22_4_avdz.fchk \\
           --grids fine:150 veryfine:200 ultrafine:250 insane:300 --lisa-bases gauss slater my_set2.json

For every grid (qc-grid angular preset : radial points) it runs ISA, MBIS, GISA and L-ISA with each
basis, and reports, rank by rank, the largest change of any atomic moment relative to the finest
grid, and how far each L-ISA basis is from grid-based ISA (the complete-basis limit of L-ISA).
Results are also written to a JSON file next to the fchk.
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

from dmtools.moments import rank_magnitudes  # noqa: E402


def rank_change(Qa, Qb, lmax):
    """Max over atoms of |Q^a_l(a) - Q^a_l(b)| (norm over kappa), for each rank l."""
    out = []
    for l in range(lmax + 1):
        sl = slice(l * l, (l + 1) ** 2)
        out.append(float(np.max(np.linalg.norm(Qa[:, sl] - Qb[:, sl], axis=1))))
    return out


def main(argv=None):
    """Command-line entry point (see the module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fchk")
    ap.add_argument("--grids", nargs="+", default=["fine:150", "veryfine:200", "ultrafine:250"],
                    help="preset:nrad, coarsest first; the last is the reference")
    ap.add_argument("--rmax", type=float, default=20.0)
    ap.add_argument("--methods", nargs="+", default=["isa", "mbis", "gisa"])
    ap.add_argument("--lisa-bases", nargs="+",
                    default=["gauss", "slater", str(ROOT / "data" / "lisa_bases" / "set2.json")])
    ap.add_argument("--lmax", type=int, default=4)
    ap.add_argument("--threshold", type=float, default=1e-8)
    ap.add_argument("--out", help="JSON output (default: <fchk stem>_convergence.json)")
    args = ap.parse_args(argv)

    from dmtools import horton_driver as hd  # noqa: PLC0415

    variants = [(m, {}) for m in args.methods] + \
               [(f"lisa[{Path(b).stem if b.endswith('.json') else b}]", {"basis_func": b}) for b in args.lisa_bases]
    results = {}          # grid -> variant -> dict
    for spec in args.grids:
        preset, nrad = spec.split(":")
        t0 = time.time()
        dens = hd.load_density(args.fchk, preset=preset, nrad=int(nrad), rmax=args.rmax)
        print(f"== grid {spec}: {dens.grid.size} points, N = {dens.nelectrons:.8f}  [{time.time() - t0:.1f} s]")
        results[spec] = {}
        for name, extra in variants:
            method = name.split("[")[0]
            t0 = time.time()
            try:
                model, _ = hd.partition(dens, method, lmax=args.lmax, threshold=args.threshold, **extra)
            except Exception as exc:  # noqa: BLE001
                print(f"   {name:16s} FAILED: {type(exc).__name__}: {exc}")
                continue
            dt = time.time() - t0
            results[spec][name] = {"Q": model.Q.tolist(), "labels": model.labels, "time_s": dt,
                                   "niter": model.meta.get("niter"), "npoints": int(dens.grid.size)}
            print(f"   {name:16s} charges {np.round(model.Q[:, 0], 5)}  [{dt:.1f} s, {model.meta.get('niter')} it]")

    ref_grid = args.grids[-1]
    lmax = args.lmax
    print(f"\n== Grid convergence: max over atoms of |Q^a_l(grid) - Q^a_l({ref_grid})|, e a0^l")
    print(f"{'method':16s} {'grid':16s} " + " ".join(f"{'l=' + str(l):>9s}" for l in range(lmax + 1)))
    summary = {"reference_grid": ref_grid, "grid_change": {}, "lisa_vs_isa": {}}
    for name, _ in variants:
        if name not in results.get(ref_grid, {}):
            continue
        Qref = np.array(results[ref_grid][name]["Q"])
        summary["grid_change"][name] = {}
        for spec in args.grids[:-1]:
            if name in results[spec]:
                d = rank_change(np.array(results[spec][name]["Q"]), Qref, lmax)
                summary["grid_change"][name][spec] = d
                print(f"{name:16s} {spec:16s} " + " ".join(f"{x:9.1e}" for x in d))
        mags = np.max(rank_magnitudes(Qref), axis=0)
        print(f"{'':16s} {'(max |Q^a_l|)':16s} " + " ".join(f"{x:9.3f}" for x in mags))

    if "isa" in results.get(ref_grid, {}):
        Qisa = np.array(results[ref_grid]["isa"]["Q"])
        print(f"\n== Distance from grid-based ISA on {ref_grid}: max over atoms of |Q^a_l - Q^a_l(ISA)|")
        for name, _ in variants:
            if name == "isa" or name not in results[ref_grid]:
                continue
            d = rank_change(np.array(results[ref_grid][name]["Q"]), Qisa, lmax)
            summary["lisa_vs_isa"][name] = d
            print(f"{name:16s} " + " ".join(f"{x:9.1e}" for x in d))

    out = Path(args.out) if args.out else Path(args.fchk).with_name(Path(args.fchk).stem + "_convergence.json")
    out.write_text(json.dumps({"fchk": str(args.fchk), "grids": args.grids, "rmax": args.rmax,
                               "results": results, "summary": summary}, indent=1) + "\n")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
