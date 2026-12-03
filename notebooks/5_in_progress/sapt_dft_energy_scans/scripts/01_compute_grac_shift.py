#!/usr/bin/env python3
"""
01_compute_grac_shift.py
------------------------
Compute the GRAC asymptotic-correction shift for each monomer.

  GRAC shift = IP_vert - |ε_HOMO|

where IP_vert is computed via ΔSCF (cation minus neutral DFT energy) and
ε_HOMO is the HOMO eigenvalue from the neutral KS calculation.

USAGE (must activate the Psi4 conda environment first):
    conda activate p4dev
    python scripts/01_compute_grac_shift.py

OUTPUT:
    Prints GRAC shifts to stdout.
    Writes data/grac_shifts_h2o_v1.json.

NOTE:
    The GRAC shift depends on the functional AND the basis set.
    For PBE0/aug-cc-pVDZ and H2O, the expected shift is ~0.090–0.095 au.
    Re-run this script if you change the functional or basis.

BACKGROUND:
    Standard DFT/GGA exchange-correlation potentials (Vxc) decay too fast
    in the outer molecular region.  The exact Vxc satisfies:
        Vxc(r) → -1/r  as  r → ∞
    whereas PBE0 and similar functionals give an exponential tail.
    This means the HOMO eigenvalue ε_HOMO ≠ -IP (Koopmans' theorem fails).

    The GRAC (Gradient-Regulated Asymptotic Correction, Grüning et al. 2001)
    smoothly splices the approximate Vxc at short range onto a -1/r + Δ tail
    at long range, where Δ = IP_vert - |ε_HOMO|.

    Other asymptotic corrections exist, e.g.:
      • LB94  (van Leeuwen & Baerends, Phys. Rev. A 49, 2421, 1994)
      • CS00  (Casida & Salahub, Phys. Rev. A 61, 062511, 2000)
      • SAOP  (van Gisbergen et al., Phys. Chem. Chem. Phys. 1, 777, 1999)
    There is NO unique asymptotic correction; GRAC is used here because it
    is implemented in the CAMCASP code that interfaces with Psi4 for SAPT(DFT).

References:
    Grüning, Gritsenko, van Gisbergen, Baerends,
    J. Chem. Phys. 114, 652 (2001).  [GRAC]

    Hesselmann, Jansen,
    Phys. Chem. Chem. Phys. 5, 5010 (2003).  [SAPT(DFT) with AC]
"""

import psi4
import json
import os
import numpy as np

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
METHOD  = "pbe0"
BASIS   = "aug-cc-pVDZ"
SCF_TYPE = "df"      # density-fitting (much faster; remove for exact integrals)
OUT_FILE = os.path.join(os.path.dirname(__file__), "..", "data", "grac_shifts_h2o_v1.json")

# ---------------------------------------------------------------------------
# Psi4 configuration
# ---------------------------------------------------------------------------
psi4.set_memory("4 GB")
psi4.set_num_threads(4)   # adjust to your machine

# ---------------------------------------------------------------------------
# Monomer geometry: H2O at the S22 water-dimer geometry
# (monomer A, O at origin)
# ---------------------------------------------------------------------------
h2o_geom = psi4.geometry("""
  O    0.000000   0.000000   0.119748
  H    0.000000   0.756950  -0.478993
  H    0.000000  -0.756950  -0.478993
units angstrom
symmetry c1
""")

# ---------------------------------------------------------------------------
# Helper: compute GRAC shift for one monomer
# ---------------------------------------------------------------------------
def compute_grac_shift(mol, label="monomer"):
    """
    Returns (grac_shift, IP_vert, eps_HOMO) in atomic units.

    Strategy:
      1. Run KS-DFT on the neutral molecule → E0, wfn0.
         Extract ε_HOMO (last occupied alpha eigenvalue).
      2. Run KS-DFT on the cation (+1, doublet) → E_cation.
      3. IP_vert = E_cation - E0
      4. GRAC shift = IP_vert - |ε_HOMO|
    """
    psi4.core.clean()
    psi4.set_options({
        "basis":           BASIS,
        "scf_type":        SCF_TYPE,
        "reference":       "RKS",
        "d_convergence":   1e-10,
        "e_convergence":   1e-10,
    })

    # --- neutral ---
    mol.set_molecular_charge(0)
    mol.set_multiplicity(1)
    E0, wfn0 = psi4.energy(METHOD, molecule=mol, return_wfn=True)

    # ε_HOMO: last occupied alpha orbital (index = nalpha - 1, 0-based)
    # Psi4 uses Hartree for eigenvalues
    eps_a = wfn0.epsilon_a_subset("AO", "ALL").np
    n_occ = wfn0.nalpha()
    eps_homo = float(eps_a[n_occ - 1])

    # --- cation (closed-shell molecule → doublet upon ionisation) ---
    psi4.core.clean()
    psi4.set_options({
        "basis":           BASIS,
        "scf_type":        SCF_TYPE,
        "reference":       "UKS",
        "d_convergence":   1e-10,
        "e_convergence":   1e-10,
    })
    mol.set_molecular_charge(1)
    mol.set_multiplicity(2)
    E_cation = psi4.energy(METHOD, molecule=mol)

    IP_vert   = float(E_cation - E0)
    grac_shift = IP_vert - abs(eps_homo)

    # Reset to neutral
    mol.set_molecular_charge(0)
    mol.set_multiplicity(1)

    return grac_shift, IP_vert, eps_homo


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
psi4.core.set_output_file("grac_shift_output.dat", False)

print(f"Computing GRAC shifts for H2O at {METHOD}/{BASIS}")
print("=" * 55)

grac, IP, eps_h = compute_grac_shift(h2o_geom, label="H2O")

HARTREE2EV   = 27.2114
HARTREE2KCAL = 627.509

print(f"\nResults for H2O ({METHOD}/{BASIS}):")
print(f"  E(HOMO) = {eps_h:+.6f} au  = {eps_h * HARTREE2EV:+.4f} eV")
print(f"  IP_vert = {IP:+.6f} au  = {IP * HARTREE2EV:+.4f} eV  ({IP * HARTREE2KCAL:+.2f} kcal/mol)")
print(f"  GRAC shift = IP_vert - |ε_HOMO| = {grac:+.6f} au  = {grac * HARTREE2EV:+.4f} eV")

if abs(grac - 0.0909) > 0.010:
    print(f"\n  ⚠ WARNING: shift deviates from expected ~0.0909 au.")
    print(f"     Check geometry, method and basis.")

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
result = {
    "method":        METHOD,
    "basis":         BASIS,
    "molecule":      "H2O (S22 water-dimer monomer geometry)",
    "HOMO_energy_au": eps_h,
    "IP_vert_au":     IP,
    "GRAC_shift_au":  grac,
    "GRAC_shift_eV":  grac * HARTREE2EV,
    "note": (
        "GRAC shift = IP_vert - |eps_HOMO|.  "
        "For the symmetric water dimer both monomers use the same shift."
    ),
}
with open(OUT_FILE, "w") as fh:
    json.dump(result, fh, indent=2)
print(f"\nWritten: {OUT_FILE}")
