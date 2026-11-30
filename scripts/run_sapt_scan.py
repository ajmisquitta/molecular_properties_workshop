#!/usr/bin/env python
"""Radial SAPT(DFT) scan of a dimer built from two monomer XYZ files (restartable).

    python scripts/run_sapt_scan.py --A data/xyz/h2o_A_s22_2.xyz --B data/xyz/h2o_B_s22_2.xyz \\
           --basis aug-cc-pvtz --out data/reference/sapt_h2o_dimer_avtz.json

Geometry: monomer B is translated rigidly; A stays fixed (see dmtools.geometry.scan_shift).
  --mode contact (default) S22x5 convention: along the closest-contact vector, scaling that distance;
                           factors 0.9, 1.0, 1.2, 1.5, 2.0 reproduce the S22x5 geometries
  --mode com               along COM_A -> COM_B, scaling the COM-COM distance
  --mode vector            COM_B = COM_A + factor * ref_distance * direction (e.g. Ne2:
                           --A ne.xyz --B ne.xyz --mode vector --direction 0 0 1 --ref-distance 3.09)

SAPT(DFT): PBE0 (default) with GRAC shifts for both monomers, taken from the cache written by
run_monomer.py (data/reference/grac_shifts.json) or computed here.  Each point is written to the
output file as soon as it finishes; rerunning the same command skips completed points.
Use --dry-run to print the scan geometries without running Psi4.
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

from dmtools.geometry import Geometry, dimer_psi4_string, scan_shift  # noqa: E402
from dmtools.references import (DEFAULT_FACTORS, SAPT_SCHEMA, lookup_grac, store_grac,  # noqa: E402
                                write_json_atomic)
from dmtools.units import ANGSTROM_TO_BOHR, BOHR_TO_ANGSTROM, HARTREE_TO_KJMOL  # noqa: E402

COMPONENTS = {  # our key: Psi4 variable names in order of preference
    "elst1": ["SAPT ELST10,R ENERGY", "SAPT ELST ENERGY"],
    "exch1": ["SAPT EXCH10 ENERGY"],
    "exch1_s2": ["SAPT EXCH10(S^2) ENERGY"],
    "ind2": ["SAPT IND20,R ENERGY"],
    "exch-ind2": ["SAPT EXCH-IND20,R ENERGY"],
    "disp2": ["SAPT DISP20 ENERGY"],
    "exch-disp2": ["SAPT EXCH-DISP20 ENERGY"],
    "delta_hf": ["SAPT(DFT) DELTA HF", "SAPT HF(2) ENERGY", "SAPT HF DELTA ENERGY"],
    "elst": ["SAPT ELST ENERGY"],
    "exch": ["SAPT EXCH ENERGY"],
    "ind": ["SAPT IND ENERGY"],
    "disp": ["SAPT DISP ENERGY"],
    "total": ["SAPT TOTAL ENERGY", "SAPT(DFT) TOTAL ENERGY"],
}
# Note: in SAPT(DFT) 'SAPT ELST ENERGY' is exactly E(1)elst (= Elst10,r); 'SAPT IND ENERGY'
# includes the delta-HF correction (Psi4 1.11).


def build(args):
    """Monomers A, B and the list of (factor, translated B, scan info) for the requested scan."""
    A = Geometry.from_xyz(args.A, args.charge_A, args.mult_A)
    B = Geometry.from_xyz(args.B, args.charge_B, args.mult_B)
    direction = np.array(args.direction, float) if args.direction else None
    ref = args.ref_distance * ANGSTROM_TO_BOHR if args.ref_distance else None
    points = []
    for f in args.factors:
        shift, info = scan_shift(A, B, f, args.mode, direction, ref)
        points.append((f, B.translate(shift), info))
    return A, B, points


def main(argv=None):
    """Command-line entry point (see the module docstring). Returns the exit status."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--A", required=True)
    ap.add_argument("--B", required=True)
    ap.add_argument("--out", required=True, help="output JSON (dmtools-sapt/1)")
    ap.add_argument("--name", help="system name (default: derived from the XYZ stems)")
    ap.add_argument("--charge-A", type=int, default=0)
    ap.add_argument("--mult-A", type=int, default=1)
    ap.add_argument("--charge-B", type=int, default=0)
    ap.add_argument("--mult-B", type=int, default=1)
    ap.add_argument("--functional", default="pbe0")
    ap.add_argument("--basis", default="aug-cc-pvtz")
    ap.add_argument("--grac-A", type=float, default=None, help="GRAC shift for A (E_h); default: cache/compute")
    ap.add_argument("--grac-B", type=float, default=None)
    ap.add_argument("--grac-file", default=str(ROOT / "data" / "reference" / "grac_shifts.json"))
    ap.add_argument("--factors", type=float, nargs="+", default=DEFAULT_FACTORS)
    ap.add_argument("--mode", choices=["contact", "com", "vector"], default="contact")
    ap.add_argument("--direction", type=float, nargs=3, help="unit vector for --mode vector")
    ap.add_argument("--ref-distance", type=float, help="reference distance in angstrom for --mode vector")
    ap.add_argument("--options", default="{}", help="extra Psi4 options as JSON, e.g. '{\"sapt_dft_do_dhf\": false}'")
    ap.add_argument("--memory", default="8 GB")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true", help="print the scan geometries and exit")
    args = ap.parse_args(argv)

    A, B, points = build(args)
    name = args.name or f"{A.name}+{B.name}"
    print(f"== {name}: {A.natom}+{B.natom} atoms; mode {args.mode}; {len(points)} points")
    print("   factor   R_ref/A   R_com/A   R_min_contact/A")
    for f, _, info in points:
        print(f"   {f:6.3f}  {info['ref_distance'] * f * BOHR_TO_ANGSTROM if args.mode != 'vector' else info['R_com'] * BOHR_TO_ANGSTROM:8.4f}"
              f"  {info['R_com'] * BOHR_TO_ANGSTROM:8.4f}  {info['R_min_contact'] * BOHR_TO_ANGSTROM:8.4f}")
    if args.dry_run:
        return 0

    from dmtools import psi4_driver as pd  # noqa: PLC0415
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    psi4 = pd.setup(args.memory, args.threads, str(out.with_suffix(".psi4.out")), append=True)

    # GRAC shifts
    shifts = {}
    for label, geom, given in (("A", A, args.grac_A), ("B", B, args.grac_B)):
        if given is not None:
            shifts[label] = given
            continue
        cached = lookup_grac(args.grac_file, geom.name, args.functional, args.basis)
        if cached is None:
            print(f"   computing GRAC shift for {geom.name} ...")
            cached = pd.grac_shift(geom, args.functional, args.basis)
            store_grac(args.grac_file, geom.name, cached)
        shifts[label] = cached["shift"]
    print(f"   GRAC shifts: A {shifts['A']:.6f}, B {shifts['B']:.6f} E_h")

    options = {"basis": args.basis, "scf_type": "df", "sapt_dft_functional": args.functional,
               "sapt_dft_grac_shift_a": shifts["A"], "sapt_dft_grac_shift_b": shifts["B"]}
    options.update(json.loads(args.options))
    header = {"schema": SAPT_SCHEMA, "system": name, "method": "SAPT(DFT)", "functional": args.functional,
              "basis": args.basis, "grac_shift": shifts, "options": options,
              "monomer_xyz": {"A": str(args.A), "B": str(args.B)},
              "scan": {"mode": args.mode, "ref_distance_bohr": points[0][2]["ref_distance"],
                       "direction": points[0][2]["direction"],
                       "contact_atoms": points[0][2].get("contact_atoms")},
              "psi4_version": psi4.__version__}

    # restart
    done = []
    if out.exists():
        old = json.loads(out.read_text())
        for key in ("basis", "functional", "grac_shift", "monomer_xyz"):
            if old.get(key) != header[key]:
                raise SystemExit(f"{out} exists with a different {key!r}: {old.get(key)} vs {header[key]}; "
                                 "use a new --out file")
        done = old.get("points", [])
    finished = {round(p["R_factor"], 8) for p in done}

    for f, Bs, info in points:
        if round(f, 8) in finished:
            print(f"   factor {f:.3f}: done (skipped)")
            continue
        t0 = time.time()
        psi4.core.clean()
        psi4.core.clean_variables()
        psi4.core.clean_options()
        psi4.set_options(options)
        dimer = psi4.geometry(dimer_psi4_string(A, Bs), name=f"{name}_{f:.3f}")
        _, wfn = psi4.energy("sapt(dft)", molecule=dimer, return_wfn=True)
        # Psi4 1.11 keeps only summed components as globals; individual terms (Elst10,r,
        # Exch10(S^2), ...) may live on the wavefunction, so collect both.
        raw = dict(psi4.core.variables())
        try:
            raw.update({k: v for k, v in wfn.variables().items() if k not in raw})
        except Exception:  # noqa: BLE001
            pass
        allvars = {k: float(v) for k, v in raw.items()
                   if "SAPT" in k and isinstance(v, (int, float, np.floating))}
        comps = {}
        for key, names in COMPONENTS.items():
            for n in names:
                if n in allvars:
                    comps[key] = allvars[n]
                    break
        point = {"R_factor": f, "R_com_bohr": info["R_com"],
                 "R_ref_bohr": info.get("R_ref_pair", info["R_com"]),
                 "R_min_contact_bohr": info["R_min_contact"], "shift_bohr": info["shift"],
                 "components_hartree": comps, "psi4_variables": allvars, "wall_time_s": time.time() - t0}
        done.append(point)
        write_json_atomic(out, {**header, "points": sorted(done, key=lambda p: p["R_factor"])})
        e = comps.get("elst1", float("nan")) * HARTREE_TO_KJMOL
        tot = comps.get("total", float("nan")) * HARTREE_TO_KJMOL
        print(f"   factor {f:.3f}: E(1)elst {e:10.4f} kJ/mol, total {tot:10.4f} kJ/mol  [{point['wall_time_s']:.0f} s]",
              flush=True)
    print(f"   wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
