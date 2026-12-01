#!/usr/bin/env python
"""XYZ file -> total and distributed multipole moments (Psi4 PBE0-GRAC + horton-part).

    python scripts/run_monomer.py data/xyz/h2o_A_s22_2.xyz --basis aug-cc-pvtz --methods mbis lisa

Steps
  1. GRAC shift (IP - |eps_HOMO|, Delta-SCF) -- taken from the cache file if already computed
  2. PBE0 + GRAC SCF in a fixed frame; total moments about the centre of mass (Psi4 OEProp)
  3. fchk -> density on a grid -> horton-part partitioning for each method
  4. checks: grid-integrated vs Psi4 total moments; sum of distributed moments vs Psi4 totals

Outputs, in --outdir (default data/moments), with <tag> = <name>_<basis code>:
  <tag>.fchk                 wavefunction (needed for exact ESPs in NB2)
  <tag>_total.json / .mom    single-centre moments about the COM
  <tag>_<method>.json / .mom distributed moments
  <tag>_run.json             energies, GRAC shift, timings and the checks
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from dmtools import harmonics as h  # noqa: E402
from dmtools.geometry import Geometry  # noqa: E402
from dmtools.horton_driver import DEFAULT_LISA_BASIS, METHODS  # noqa: E402
from dmtools.io_formats import to_json, write_punch  # noqa: E402
from dmtools.references import basis_code, lookup_grac, store_grac, write_json_atomic  # noqa: E402


def rank_diffs(Qa, Qb, lmax):
    """Max |difference| of the components of each rank (e a0^l)."""
    return [float(np.max(np.abs(Qa[l * l:(l + 1) ** 2] - Qb[l * l:(l + 1) ** 2]))) for l in range(lmax + 1)]


def rank_rel_diffs(Qa, Qb, lmax):
    """|Q_l(a) - Q_l(b)| / max(|Q_l(b)|, 1e-3): relative error of each rank (rotationally invariant norms)."""
    out = []
    for l in range(lmax + 1):
        sl = slice(l * l, (l + 1) ** 2)
        out.append(float(np.linalg.norm(Qa[sl] - Qb[sl]) / max(np.linalg.norm(Qb[sl]), 1e-3)))
    return out


def main(argv=None):
    """Command-line entry point (see the module docstring). Returns the exit status."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("xyz", help="monomer geometry (angstrom)")
    ap.add_argument("--name", help="molecule name (default: XYZ file stem)")
    ap.add_argument("--charge", type=int, default=0)
    ap.add_argument("--mult", type=int, default=1)
    ap.add_argument("--functional", default="pbe0")
    ap.add_argument("--basis", default="aug-cc-pvtz")
    ap.add_argument("--grac", default="auto",
                    help="'auto' (cache, else compute), 'none', or a value in hartree")
    ap.add_argument("--grac-file", default=str(ROOT / "data" / "reference" / "grac_shifts.json"))
    ap.add_argument("--methods", nargs="+", default=["mbis", "lisa"], choices=sorted(METHODS))
    ap.add_argument("--lmax", type=int, default=4)
    ap.add_argument("--grid", default="fine", help="qc-grid angular preset")
    ap.add_argument("--nrad", type=int, default=150, help="radial points per atom")
    ap.add_argument("--rmax", type=float, default=20.0, help="outermost radial point (bohr)")
    ap.add_argument("--lisa-basis", default=DEFAULT_LISA_BASIS,
                    help="L-ISA basis: 'gauss' (horton-part default, small), 'slater', or a JSON basis file")
    ap.add_argument("--outdir", default=str(ROOT / "data" / "moments"))
    ap.add_argument("--memory", default="4 GB")
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args(argv)
    lisa_tag = Path(args.lisa_basis).stem if str(args.lisa_basis).endswith(".json") else str(args.lisa_basis)

    from dmtools import horton_driver as hd  # noqa: PLC0415  (needs horton-part)
    from dmtools import psi4_driver as pd  # noqa: PLC0415  (needs Psi4)

    geom = Geometry.from_xyz(args.xyz, args.charge, args.mult, args.name)
    tag = f"{geom.name}_{basis_code(args.basis)}"
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    pd.setup(args.memory, args.threads, str(out / f"{tag}_psi4.out"))
    run = {"molecule": geom.name, "xyz": str(args.xyz), "functional": args.functional, "basis": args.basis,
           "lmax": args.lmax, "grid": {"preset": args.grid, "nrad": args.nrad, "rmax": args.rmax},
           "lisa_basis": lisa_tag, "timings_s": {}}
    print(f"== {geom.name}: {geom.natom} atoms, {geom.nelectrons} electrons; {args.functional}/{args.basis}")

    # 1. GRAC shift
    t0 = time.time()
    if args.grac == "none":
        shift = None
    elif args.grac == "auto":
        cached = lookup_grac(args.grac_file, geom.name, args.functional, args.basis)
        if cached:
            shift = cached["shift"]
            print(f"   GRAC shift {shift:.6f} E_h (from {args.grac_file})")
        else:
            res = pd.grac_shift(geom, args.functional, args.basis)
            store_grac(args.grac_file, geom.name, res)
            shift = res["shift"]
            print(f"   GRAC shift {shift:.6f} E_h  (IP {res['IP']:.6f}, eps_HOMO {res['eps_HOMO']:.6f})")
    else:
        shift = float(args.grac)
    run["grac_shift"] = shift
    run["timings_s"]["grac"] = time.time() - t0

    # 2. SCF and total moments
    t0 = time.time()
    E, wfn = pd.run_scf(geom, args.functional, args.basis, grac_shift=shift)
    tot = pd.total_moments(wfn, geom, "COM", lmax=args.lmax)
    tot.meta.update({"method": "total (Psi4 OEProp)", "functional": args.functional, "basis": args.basis,
                     "grac_shift": shift, "energy": E})
    to_json(tot, out / f"{tag}_total.json")
    write_punch(tot, out / f"{tag}_total.mom", title=f"{geom.name} total moments about the COM",
                comments=[f"{args.functional}/{args.basis}, GRAC {shift}"])
    fchk = pd.write_fchk(wfn, out / f"{tag}.fchk")
    run.update({"energy": E, "fchk": str(fchk), "dipole_au": tot.Q[0, 1:4].tolist()})
    run["timings_s"]["scf"] = time.time() - t0
    print(f"   E = {E:.10f} E_h; |mu| = {np.linalg.norm(tot.Q[0, 1:4]):.6f} e a0  [{run['timings_s']['scf']:.1f} s]")

    # 3. density on the grid, and check against Psi4
    t0 = time.time()
    dens = hd.load_density(fchk, preset=args.grid, nrad=args.nrad, rmax=args.rmax)
    com = geom.center_of_mass()
    gm = hd.grid_moments(dens, com, args.lmax)
    run["checks"] = {"nelectrons_grid": dens.nelectrons,
                     "grid_vs_psi4_max_by_rank": rank_diffs(gm.Q[0], tot.Q[0], args.lmax)}
    run["timings_s"]["density"] = time.time() - t0
    print(f"   grid: N = {dens.nelectrons:.6f}; |grid - Psi4| by rank "
          + " ".join(f"{d:.1e}" for d in run["checks"]["grid_vs_psi4_max_by_rank"]))

    # 4. partitioning
    run["methods"] = {}
    run["failed_methods"] = {}
    for method in args.methods:
        t0 = time.time()
        try:
            extra = {"basis_func": args.lisa_basis} if method == "lisa" else {}
            model, _ = hd.partition(dens, method, lmax=args.lmax, **extra)
        except Exception as exc:  # noqa: BLE001  -- record and carry on with the other methods
            run["failed_methods"][method] = f"{type(exc).__name__}: {exc}"
            print(f"   {method:5s}: FAILED ({type(exc).__name__}: {exc}); continuing")
            continue
        model.meta.update({"molecule": geom.name, "functional": args.functional, "basis": args.basis,
                           "grac_shift": shift})
        if method == "lisa":
            model.meta["lisa_basis"] = lisa_tag
        to_json(model, out / f"{tag}_{method}.json")
        write_punch(model, out / f"{tag}_{method}.mom", title=f"{geom.name} {method.upper()} distributed moments",
                    comments=[f"{args.functional}/{args.basis}, GRAC {shift}, horton-part"])
        summed = model.total(com, args.lmax).Q[0]
        diffs = rank_diffs(summed, tot.Q[0], args.lmax)
        rel = rank_rel_diffs(summed, tot.Q[0], args.lmax)
        dt = time.time() - t0
        run["methods"][method] = {"charges": model.Q[:, 0].tolist(), "sum_vs_psi4_max_by_rank": diffs,
                                  "sum_vs_psi4_rel_by_rank": rel,
                                  "niter": model.meta.get("niter"), "time_s": dt}
        q = " ".join(f"{lab}{v:+.4f}" for lab, v in zip(model.labels, model.Q[:, 0]))
        print(f"   {method:5s}: {q}; rel. error of summed Q_l vs Psi4 " + " ".join(f"{d:.1e}" for d in rel)
              + f"  [{dt:.1f} s]")
    write_json_atomic(out / f"{tag}_run.json", run)
    worst = max(max(m["sum_vs_psi4_rel_by_rank"][1:]) for m in run["methods"].values()) if run["methods"] else 0.0
    if worst > 2e-3:
        print(f"   WARNING: summed distributed moments differ from Psi4 by up to {worst:.1e} (relative); "
              "try --grid veryfine")
    if run["failed_methods"]:
        print(f"   FAILED methods: {sorted(run['failed_methods'])} (details in {tag}_run.json)")
    print(f"   wrote {out}/{tag}_*")
    return 0


if __name__ == "__main__":
    sys.exit(main())
