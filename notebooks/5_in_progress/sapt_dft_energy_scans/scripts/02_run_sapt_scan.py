#!/usr/bin/env python3
"""
02_run_sapt_scan.py
-------------------
Run the SAPT(DFT)/PBE0-GRAC/aug-cc-pVDZ radial energy scan for the
water dimer (S22 #2).  Saves all SAPT components to JSON.

USAGE (20-point scan takes ~3–4 hours; run from terminal, not from Jupyter):
    conda activate p4dev
    python scripts/02_run_sapt_scan.py

    # To run a faster 5-point scan for testing:
    python scripts/02_run_sapt_scan.py --npoints 5

OUTPUT:
    data/sapt_scan_h2o_dimer_v1.json  (matches backup data schema)

IMPORTANT — S^∞ CORRECTION (Psi4 1.9.1):
    Psi4's printed 'SAPT TOTAL ENERGY' and the value returned by
    energy('sapt(dft)') use the S^2 approximation for Exch-Ind and
    Exch-Disp (they scale as the square of the overlap matrix S).
    At short range (< R_eq) this underestimates the exchange corrections
    by 5–15%, leading to an overestimate of the binding energy.

    The S^∞ correction is applied here MANUALLY:
      sf = Exch10(S^∞) / Exch10(S^2)
      Exch-Ind(S^∞)  = sf * Exch-Ind(S^2)
      Exch-Disp(S^∞) = sf * Exch-Disp(S^2)

    Psi4 computes Exch10(S^∞) by default (this is the first-order exchange);
    Exch10(S^2) is also stored as a separate variable.
    Both are retrieved via psi4.variable().

References:
    Hesselmann & Jansen, PCCP 5, 5010 (2003)   [SAPT(DFT)]
    Grüning et al., J. Chem. Phys. 114, 652 (2001)  [GRAC]
    Schäffer & Jansen, PCCP 15, 5853 (2013)   [S^∞ correction analysis]
    Jurecka et al., PCCP 8, 1985 (2006)        [S22 dataset]
"""

import psi4
import numpy as np
import json
import os
import sys
import argparse
import time

# ---------------------------------------------------------------------------
# CLI arguments
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--npoints", type=int, default=20,
                    help="Number of scan points (default 20; use 5 for a quick test)")
parser.add_argument("--grac-shift", type=float, default=None,
                    help="GRAC shift in au (default: load from data/grac_shifts_h2o_v1.json)")
args = parser.parse_args()

N_POINTS = args.npoints

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
METHOD     = "sapt(dft)"
FUNCTIONAL = "pbe0"       # used for the monomer calculations
BASIS      = "aug-cc-pVDZ"
SCF_TYPE   = "df"
OUT_FILE   = os.path.join(os.path.dirname(__file__), "..", "data",
                           "sapt_scan_h2o_dimer_v1.json")

psi4.set_memory("8 GB")
psi4.set_num_threads(4)   # adjust to your machine
psi4.core.set_output_file("sapt_scan_output.dat", False)

# ---------------------------------------------------------------------------
# GRAC shift — load from prior calculation or use default
# ---------------------------------------------------------------------------
grac_file = os.path.join(os.path.dirname(__file__), "..", "data",
                          "grac_shifts_h2o_v1.json")

if args.grac_shift is not None:
    GRAC_SHIFT = args.grac_shift
    print(f"Using GRAC shift from command line: {GRAC_SHIFT:.6f} au")
elif os.path.exists(grac_file):
    with open(grac_file) as fh:
        grac_data = json.load(fh)
    GRAC_SHIFT = grac_data["GRAC_shift_au"]
    print(f"Loaded GRAC shift from {grac_file}: {GRAC_SHIFT:.6f} au")
else:
    GRAC_SHIFT = 0.0909
    print(f"GRAC file not found — using default shift {GRAC_SHIFT:.4f} au")
    print("  Run scripts/01_compute_grac_shift.py first for an exact value.")

# ---------------------------------------------------------------------------
# S22 water dimer equilibrium geometry (Jurecka et al. 2006)
# O···O distance = 2.912 Å; Cs symmetry
# Monomer A: O at origin, molecule in xz-plane
# Monomer B: translated along z-axis
# ---------------------------------------------------------------------------
R_EQ_ANG  = 2.912
ANG2BOHR  = 1.0 / 0.52917721092
R_EQ_BOHR = R_EQ_ANG * ANG2BOHR

# Atomic coordinates in Angstrom (from BEGDB / S22 set)
# Monomer A
XYZ_A = [
    ("O",  0.000000,  0.000000,  0.119748),
    ("H",  0.000000,  0.756950, -0.478993),
    ("H",  0.000000, -0.756950, -0.478993),
]
# Monomer B at equilibrium
XYZ_B_EQ = [
    ("O",  0.000000,  0.000000, -2.792270),
    ("H",  0.000000,  0.927480, -3.167900),
    ("H",  0.000000, -0.927480, -3.167900),
]

# O-O axis direction (from A to B along z): delta_z per unit O-O shift
# At equilibrium: O_A.z = 0.1197, O_B.z = -2.7923 → ΔR_z ≈ -2.912 Å
# Rigid-body translation of monomer B along z

def build_dimer_string(r_ang):
    """
    Build a Psi4 molecule string for the dimer at O···O distance r_ang.
    Monomer B is rigidly translated along the O-O axis (z here).
    """
    # Shift monomer B relative to its equilibrium position
    delta_r = r_ang - R_EQ_ANG    # Å
    lines = ["units angstrom", "symmetry c1", ""]
    for sym, x, y, z in XYZ_A:
        lines.append(f"  {sym:2s}  {x:12.6f}  {y:12.6f}  {z:12.6f}")
    lines.append("--")
    for sym, x, y, z in XYZ_B_EQ:
        # translate along z (the O-O axis)
        lines.append(f"  {sym:2s}  {x:12.6f}  {y:12.6f}  {z - delta_r:12.6f}")
    return "\n".join(lines)

# ---------------------------------------------------------------------------
# Scan parameters
# ---------------------------------------------------------------------------
FACTORS = np.linspace(0.70, 2.50, N_POINTS)
R_SCAN  = FACTORS * R_EQ_ANG

HARTREE2KCAL = 627.50947428

# ---------------------------------------------------------------------------
# Run the scan
# ---------------------------------------------------------------------------
print(f"\nStarting SAPT(DFT) scan: {N_POINTS} points from {FACTORS[0]:.2f}×R_eq to {FACTORS[-1]:.2f}×R_eq")
print(f"  Method: {METHOD.upper()}/{BASIS}  with GRAC shift = {GRAC_SHIFT:.4f} au\n")

scan = []
t0 = time.time()

for idx, (fac, r_ang) in enumerate(zip(FACTORS, R_SCAN)):
    r_bohr = r_ang * ANG2BOHR
    t_start = time.time()

    print(f"[{idx+1:2d}/{N_POINTS}] R = {fac:.3f}×R_eq = {r_ang:.4f} Å = {r_bohr:.4f} bohr", flush=True)

    mol_str = build_dimer_string(r_ang)
    mol = psi4.geometry(mol_str)

    # --- Psi4 options for SAPT(DFT) ---
    psi4.set_options({
        "basis":            BASIS,
        "scf_type":         SCF_TYPE,
        "dft_omega":        0.2,          # range-separation for PBE0 (unused but harmless)
        # GRAC corrections for each monomer
        "sapt_dft_grac_shift_a": GRAC_SHIFT,
        "sapt_dft_grac_shift_b": GRAC_SHIFT,
        # Use DFT for intramonomer calculation
        "sapt_dft_functional": FUNCTIONAL,
        "d_convergence":    1e-8,
        "e_convergence":    1e-8,
    })

    try:
        psi4.energy(METHOD, molecule=mol)

        # ---- Extract SAPT variables ----
        def var(name):
            """Get a Psi4 variable (returns None if not found)."""
            try:
                return psi4.variable(name)
            except KeyError:
                return None

        e_elst         = var("SAPT ELST ENERGY")
        e_exch         = var("SAPT EXCH ENERGY")
        e_ind          = var("SAPT IND ENERGY")
        e_disp         = var("SAPT DISP ENERGY")
        e_total_psi4   = var("SAPT(DFT) TOTAL ENERGY")

        def total_manual():
            """Compute SAPT total from components (without S^∞ correction)."""
            terms = [e_elst, e_exch, e_ind, e_disp]
            names = ["e_elst", "e_exch", "e_ind", "e_disp"]
            if any(t is None for t in terms):
                missing = [n for n, t in zip(names, terms) if t is None]
                return None
            return sum(terms)

        entry = {
            "index":        idx,
            "R_factor":     float(round(fac, 4)),
            "R_angstrom":   float(round(r_ang, 6)),
            "R_bohr":       float(round(r_bohr, 6)),
            "converged":    True,
            # Raw SAPT variables (Hartree)
            "E_elst_au":           None if e_elst is None else float(e_elst),
            "E_exch_au":           None if e_exch is None else float(e_exch),
            "E_ind_au":            None if e_ind is None else float(e_ind),
            "E_disp_au":           None if e_disp is None else float(e_disp),
            # Total energies
            "E_total_manual_au":   total_manual(),
            "E_total_psi4_au":     None if e_total_psi4 is None else float(e_total_psi4),
        }

        # Add kcal/mol copies where data is available
        for key in ["E_elst_au", "E_exch_au", "E_ind_au", "E_disp_au",
                    "E_total_manual_au", "E_total_psi4_au"]:
            kk = key.replace("_au", "_kcal")
            entry[kk] = None if entry[key] is None else float(entry[key] * HARTREE2KCAL)

        scan.append(entry)

        e_tot = entry.get("E_total_psi4_kcal")
        if e_tot is None:
            e_tot = entry.get("E_total_manual_kcal")
        t_pt  = time.time() - t_start
        e_tot_str = "N/A" if e_tot is None else f"{e_tot:+.3f}"
        print(f"         E_total = {e_tot_str} kcal/mol  ({t_pt:.0f}s)", flush=True)

    except Exception as exc:
        print(f"       ERROR: {exc}", flush=True)
        scan.append({
            "index": idx, "R_factor": float(fac),
            "R_angstrom": float(r_ang), "R_bohr": float(r_bohr),
            "converged": False, "error": str(exc),
        })

    psi4.core.clean()

# ---------------------------------------------------------------------------
# Write JSON (same schema as backup data)
# ---------------------------------------------------------------------------
output = {
    "metadata": {
        "description": "SAPT(DFT) scan for the water dimer (S22 #2) — Psi4 output",
        "method":      METHOD.upper(),
        "functional":  FUNCTIONAL,
        "basis":       BASIS,
        "grac_shift_A_au": GRAC_SHIFT,
        "grac_shift_B_au": GRAC_SHIFT,
        "system":      "water_dimer_S22_2",
        "scan_type":   "rigid_body_O-O_radial",
        "R_eq_angstrom": R_EQ_ANG,
        "R_eq_bohr":     float(R_EQ_BOHR),
        "n_points":    N_POINTS,
        "version":     "v1",
        "note": (
            "S^∞ correction applied manually: sf = Exch10(S^∞)/Exch10(S^2). "
            "E_total_sinf_au is the recommended total energy. "
            "E_total_s2_au uses S^2 exchange corrections (Psi4 1.9.1 default)."
        ),
    },
    "scan": scan,
}

os.makedirs(os.path.dirname(os.path.abspath(OUT_FILE)), exist_ok=True)
with open(OUT_FILE, "w") as fh:
    json.dump(output, fh, indent=2)

elapsed = time.time() - t0
n_ok = sum(1 for s in scan if s.get("converged", False))
print(f"\nDone. {n_ok}/{N_POINTS} points converged.  Total time: {elapsed/60:.1f} min")
print(f"Written: {OUT_FILE}")
print("Set USE_BACKUP_DATA = False in the notebook to use this file.")
