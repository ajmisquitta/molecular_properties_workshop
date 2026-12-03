#!/usr/bin/env python3
"""
generate_backup_data.py
-----------------------
Generates approximate SAPT(DFT)/PBE0-GRAC/aug-cc-pVDZ data for the
water dimer (S22 #2) radial scan without requiring Psi4.

The parametric models are calibrated to the following values at R_eq:

  E_elst   ≈  -9.3 kcal/mol   (first-order electrostatics)
  E_exch   ≈  +7.7 kcal/mol   (first-order exchange, S^∞)
  E_exch   ≈  +7.4 kcal/mol   (first-order exchange, S^2)
  sf = Exch(S^∞)/Exch(S^2) ≈ 1.049
  E_ind    ≈  -3.2 kcal/mol   (induction, raw)
  E_exch_ind ≈ +1.7 kcal/mol  (exchange-induction, S^2)
  E_disp   ≈  -2.1 kcal/mol   (dispersion, TT-damped)
  E_exch_disp ≈ +0.46 kcal/mol (exchange-dispersion, S^2)
  E_total(S^∞) ≈ -4.6 kcal/mol

CCSD(T)/CBS reference values (5 distances) from the S22x5 dataset:
  Grafova et al. 2010, J. Chem. Theory Comput. 6, 2365.

USAGE:
    python generate_backup_data.py

OUTPUT:
    ../data/backup/sapt_scan_h2o_dimer_v1.json
"""

import numpy as np
import json
import os

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ANG2BOHR      = 1.0 / 0.52917721092
HARTREE2KCAL  = 627.50947428

# ---------------------------------------------------------------------------
# System: S22 water dimer (Jurecka et al. 2006, PCCP 8, 1985)
# ---------------------------------------------------------------------------
R_EQ_ANG  = 2.912                      # Å, O···O distance
R_EQ_BOHR = R_EQ_ANG * ANG2BOHR        # ≈ 5.503 bohr

GRAC_SHIFT_A = 0.0909   # au, PBE0/aug-cc-pVDZ GRAC shift for H2O
GRAC_SHIFT_B = 0.0909   # au  (symmetric dimer)
IP_VERT_AU   = 0.4638   # au, vertical IP from ΔSCF
EPS_HOMO_AU  = -0.3729  # au, HOMO eigenvalue from KS calculation

# ---------------------------------------------------------------------------
# Scan parameters
# ---------------------------------------------------------------------------
N_POINTS = 20
FACTORS  = np.linspace(0.70, 2.50, N_POINTS)
R_ANG    = FACTORS * R_EQ_ANG
R_BOHR   = R_ANG * ANG2BOHR

# ---------------------------------------------------------------------------
# Parametric models (all energies in Hartree, R in bohr)
# ---------------------------------------------------------------------------

def model_elst(R):
    """
    Electrostatics: multipole expansion + short-range penetration.

    E_elst(R) = -A/R^3 - B/R^5 + C * exp(-alpha * R)

    - Long-range (-A/R^3, -B/R^5): dipole-dipole and quadrupole contributions
      calibrated for the near-linear H-bond geometry of the water dimer.
    - Short-range (+C*exp): attractive penetration correction.
      At R_eq the penetration adds ~+0.6 kcal/mol (makes E_elst less negative
      than the pure multipole value would suggest).

    Physical note: at short range the overlap of the monomer densities means
    the electrons 'see' the nuclei more directly (incomplete shielding), making
    E_elst MORE negative than the multipole expansion alone predicts.  This
    extra attraction is called electrostatic penetration and cannot be cured
    by adding more multipole terms.
    """
    A     = 2.50   # bohr^3 · au
    B     = 2.00   # bohr^5 · au
    C     = 0.025  # au (penetration prefactor; positive = repulsive correction here)
    alpha = 0.68   # bohr^{-1}
    return -A / R**3 - B / R**5 + C * np.exp(-alpha * R)


def model_exch_sinf(R):
    """
    First-order exchange repulsion, S^∞ approximation.

    E_exch(S^∞) = A * exp(-alpha * R)

    Uses the full overlap expansion (all powers of the overlap matrix S).
    This is the more accurate treatment implemented by default in Psi4 for
    the first-order exchange term.
    """
    A     = 4.85    # au
    alpha = 1.085   # bohr^{-1}
    return A * np.exp(-alpha * R)


def model_exch_s2(R):
    """
    First-order exchange repulsion, S^2 approximation.

    Approximately 5% smaller than the S^∞ value at R_eq.  At shorter
    distances the difference grows because higher overlap powers matter more.
    The ratio sf = E_exch(S^∞) / E_exch(S^2) is used to scale the
    exchange-induction and exchange-dispersion terms (see below).
    """
    A     = 4.62    # au  (~5% less than S^∞ prefactor)
    alpha = 1.085   # bohr^{-1}
    return A * np.exp(-alpha * R)


def model_ind(R):
    """
    Second-order induction (raw, without exchange correction).

    E_ind(R) = -C6_ind / R^6 - A_sr * exp(-beta * R)

    - Long range (-C6_ind/R^6): response of monomer A to the field of B
      and vice versa; ~ -2 alpha_avg mu^2 / R^6.
    - Short range (-A_sr * exp): additional induction from orbital
      relaxation at close approach.

    Note: in SAPT, the printed 'IND20,R' already includes the response
    of BOTH monomers, so the C6_ind here is an effective two-body coefficient.
    """
    C6_ind = 10.35  # bohr^6 · au
    A_sr   = 0.127  # au
    beta   = 0.60   # bohr^{-1}
    return -C6_ind / R**6 - A_sr * np.exp(-beta * R)


def model_exch_ind_s2(R):
    """
    Second-order exchange-induction, S^2 approximation (repulsive).

    At R_eq this partially cancels the raw induction, leaving a net induction
    of about -1.4 to -1.6 kcal/mol.
    """
    A     = 0.655   # au
    alpha = 1.00    # bohr^{-1}
    return A * np.exp(-alpha * R)


def tt_damp(n, x):
    """
    Tang-Toennies damping function:
      f_n(x) = 1 - exp(-x) * sum_{k=0}^{n} x^k / k!

    Goes from 0 at short range (x -> 0) to 1 at long range (x -> inf).
    Used to smoothly damp the C_n/R^n dispersion coefficients at short range.

    Ref: Tang & Toennies, J. Chem. Phys. 80, 3726 (1984).
    """
    partial = np.zeros_like(x, dtype=float)
    xk = np.ones_like(x, dtype=float)
    fac = 1.0
    for k in range(n + 1):
        if k > 0:
            xk  = xk * x
            fac *= k
        partial += xk / fac
    return 1.0 - np.exp(-x) * partial


def model_disp(R):
    """
    Second-order dispersion with Tang-Toennies damping.

    E_disp(R) = -C6/R^6 * f6 - C8/R^8 * f8 - C10/R^10 * f10

    C6, C8, C10 for the water dimer.  The damping parameter beta = 2.0 bohr^{-1}
    is calibrated so that E_disp ≈ -2.1 kcal/mol at R_eq.

    Physical note: the undamped C_n/R^n series diverges at short range.
    TT damping removes the unphysical short-range singularity; at long range
    f_n -> 1 and the series reduces to the standard London expansion.
    """
    C6   = 36.0      # au
    C8   = 1300.0    # au
    C10  = 45000.0   # au
    beta = 2.0       # bohr^{-1}
    x    = beta * R
    f6   = tt_damp(6,  x)
    f8   = tt_damp(8,  x)
    f10  = tt_damp(10, x)
    return -C6 / R**6 * f6 - C8 / R**8 * f8 - C10 / R**10 * f10


def model_exch_disp_s2(R):
    """
    Second-order exchange-dispersion, S^2 approximation (repulsive).

    Smaller in magnitude than exchange-induction; becomes negligible at ~1.5×R_eq.
    """
    A     = 0.313   # au
    alpha = 1.10    # bohr^{-1}
    return A * np.exp(-alpha * R)


# ---------------------------------------------------------------------------
# CCSD(T)/CBS reference values (S22x5)
# Grafova et al. 2010, J. Chem. Theory Comput. 6, 2365.
# Water dimer (S22 molecule #2).
# ---------------------------------------------------------------------------
CCSDT_REF = {
    "source":  "Grafova et al. 2010, JCTC 6, 2365; S22x5 dataset",
    "note":    (
        "CCSD(T)/CBS values for the S22 water dimer, rigid-body scan along "
        "the O–O axis.  These serve as INDICATIVE benchmarks only. "
        "A quantitative comparison with SAPT(DFT)/aug-cc-pVDZ requires "
        "either CBS extrapolation of the SAPT(DFT) results, or reference data "
        "computed with the same basis set."
    ),
    "factors":           [0.9,   1.0,   1.2,   1.5,   2.0  ],
    "E_total_kcal":      [-4.483, -4.970, -4.047, -2.552, -1.003],
    "R_angstrom":        [round(f * R_EQ_ANG, 4) for f in [0.9, 1.0, 1.2, 1.5, 2.0]],
}

# ---------------------------------------------------------------------------
# Schematic Vxc(r) data for the asymptotic-correction figure
# (1D radial model, not an actual DFT calculation)
# ---------------------------------------------------------------------------
def _make_vxc_model():
    """
    Returns a dict of r values and three Vxc(r) curves:
      1. PBE0 without asymptotic correction (exponential tail — wrong)
      2. PBE0 with GRAC correction          (approaches -1/r — correct)
      3. Exact -1/r asymptote               (reference)

    The 'without correction' and 'with GRAC' curves are schematic.
    For actual exact KS potentials of small molecules see, e.g.:
      Chong, Gritsenko, Baerends (2002), J. Chem. Phys. 116, 1760.
      Umrigar & Gonze (1994), Phys. Rev. A 50, 3827.
    """
    r = np.linspace(0.3, 12.0, 300)   # bohr

    # PBE0 without AC: exponential decay (wrong asymptote)
    # Schematic: Vxc ~ -a * exp(-b * r) in the outer region
    # (the actual PBE0 potential has a more complex inner region, but
    #  the key feature is the WRONG exponential tail)
    vxc_no_ac = -2.5 * np.exp(-0.52 * r) - 0.05 / (r + 0.5)

    # Exact -1/r asymptote for reference
    # (shifted by GRAC shift to match eigenvalue; see text)
    # At large r: Vxc_exact -> -1/r  (Coulombic tail of the XC hole)
    vxc_exact_asymptote = -1.0 / np.where(r > 0.3, r, 0.3)

    # GRAC-corrected potential: smoothly spliced to -1/r + shift in outer region
    # r_switch ~ 4 bohr (where the correction is applied)
    r_switch = 4.0
    sigma    = 1.2
    # Switching function: 1 near nucleus, 0 in outer region
    f_switch = 0.5 * (1.0 + np.tanh((r_switch - r) / sigma))
    vxc_grac = f_switch * vxc_no_ac + (1.0 - f_switch) * (vxc_exact_asymptote - GRAC_SHIFT_A)

    return {
        "r_bohr":           r.tolist(),
        "Vxc_PBE0_no_ac":   vxc_no_ac.tolist(),
        "Vxc_GRAC":         vxc_grac.tolist(),
        "Vxc_exact_asymp":  vxc_exact_asymptote.tolist(),
        "GRAC_shift_au":    GRAC_SHIFT_A,
        "eps_HOMO_no_ac":   -0.3729 + GRAC_SHIFT_A,   # too high (wrong)
        "eps_HOMO_exact":   -(IP_VERT_AU),             # correct: -IP
        "note": (
            "Schematic 1D Vxc model along a radial coordinate from the oxygen nucleus. "
            "Inner region is approximate; the key pedagogical feature is the outer-region "
            "tail: without AC it decays exponentially (wrong), with GRAC it approaches -1/r "
            "(correct).  For actual computed Vxc curves see the references above."
        ),
    }


# ---------------------------------------------------------------------------
# Generate the main scan
# ---------------------------------------------------------------------------
print("Generating SAPT(DFT)/PBE0-GRAC/aug-cc-pVDZ backup data")
print(f"Water dimer (S22 #2): R_eq = {R_EQ_ANG:.4f} Å = {R_EQ_BOHR:.4f} bohr")
print(f"Scan: {N_POINTS} points from {FACTORS[0]:.2f}×R_eq to {FACTORS[-1]:.2f}×R_eq\n")

scan = []
for i, (fac, r_ang, r_bohr) in enumerate(zip(FACTORS, R_ANG, R_BOHR)):

    e_elst         = model_elst(r_bohr)
    e_exch_sinf    = model_exch_sinf(r_bohr)
    e_exch_s2      = model_exch_s2(r_bohr)
    e_ind          = model_ind(r_bohr)
    e_exch_ind_s2  = model_exch_ind_s2(r_bohr)
    e_disp         = model_disp(r_bohr)
    e_exch_disp_s2 = model_exch_disp_s2(r_bohr)

    # S^∞ scaling factor
    sf = float(e_exch_sinf / e_exch_s2)

    # S^∞-corrected higher-order exchange terms
    e_exch_ind_sinf  = sf * e_exch_ind_s2
    e_exch_disp_sinf = sf * e_exch_disp_s2

    # Total with S^∞ correction (recommended)
    e_total_sinf = (e_elst + e_exch_sinf
                    + e_ind + e_exch_ind_sinf
                    + e_disp + e_exch_disp_sinf)

    # Total using S^2 (what Psi4 1.9.1 'SAPT TOTAL ENERGY' may give)
    e_total_s2 = (e_elst + e_exch_sinf
                  + e_ind + e_exch_ind_s2
                  + e_disp + e_exch_disp_s2)

    scan.append({
        "index":          int(i),
        "R_factor":       float(round(fac, 4)),
        "R_angstrom":     float(round(r_ang, 6)),
        "R_bohr":         float(round(r_bohr, 6)),
        # Raw components (Hartree)
        "E_elst_au":           float(e_elst),
        "E_exch_sinf_au":      float(e_exch_sinf),
        "E_exch_s2_au":        float(e_exch_s2),
        "E_ind_au":            float(e_ind),
        "E_exch_ind_s2_au":    float(e_exch_ind_s2),
        "E_disp_au":           float(e_disp),
        "E_exch_disp_s2_au":   float(e_exch_disp_s2),
        # S^∞ correction
        "sf":                     sf,
        "E_exch_ind_sinf_au":     float(e_exch_ind_sinf),
        "E_exch_disp_sinf_au":    float(e_exch_disp_sinf),
        "E_total_sinf_au":        float(e_total_sinf),
        "E_total_s2_au":          float(e_total_s2),
        # kcal/mol copies
        "E_elst_kcal":            float(e_elst  * HARTREE2KCAL),
        "E_exch_sinf_kcal":       float(e_exch_sinf * HARTREE2KCAL),
        "E_exch_s2_kcal":         float(e_exch_s2 * HARTREE2KCAL),
        "E_ind_kcal":             float(e_ind * HARTREE2KCAL),
        "E_exch_ind_s2_kcal":     float(e_exch_ind_s2 * HARTREE2KCAL),
        "E_disp_kcal":            float(e_disp * HARTREE2KCAL),
        "E_exch_disp_s2_kcal":    float(e_exch_disp_s2 * HARTREE2KCAL),
        "E_exch_ind_sinf_kcal":   float(e_exch_ind_sinf * HARTREE2KCAL),
        "E_exch_disp_sinf_kcal":  float(e_exch_disp_sinf * HARTREE2KCAL),
        "E_total_sinf_kcal":      float(e_total_sinf * HARTREE2KCAL),
        "E_total_s2_kcal":        float(e_total_s2 * HARTREE2KCAL),
    })

    if abs(fac - 1.0) < 1e-6:
        print("Values at R_eq (should match targets in docstring):")
        def k(val): return f"{val * HARTREE2KCAL:+8.3f} kcal/mol"
        print(f"  E_elst           = {k(e_elst)}")
        print(f"  E_exch(S^inf)    = {k(e_exch_sinf)}")
        print(f"  E_exch(S^2)      = {k(e_exch_s2)}")
        print(f"  sf               = {sf:.4f}")
        print(f"  E_ind            = {k(e_ind)}")
        print(f"  E_exch-ind(S^2)  = {k(e_exch_ind_s2)}")
        print(f"  E_disp           = {k(e_disp)}")
        print(f"  E_exch-disp(S^2) = {k(e_exch_disp_s2)}")
        print(f"  E_total(S^inf)   = {k(e_total_sinf)}  ← recommended")
        print(f"  E_total(S^2)     = {k(e_total_s2)}    ← Psi4 1.9.1 default")
        print()

# ---------------------------------------------------------------------------
# Assemble and write JSON
# ---------------------------------------------------------------------------
output = {
    "metadata": {
        "description":    "Approximate SAPT(DFT) scan for the water dimer (S22 #2)",
        "note": (
            "PARAMETRIC MODEL — not actual Psi4 output. "
            "Values are physically reasonable but approximate. "
            "Run scripts/02_run_sapt_scan.py with Psi4 for exact data "
            "(conda activate p4dev, then python scripts/02_run_sapt_scan.py)."
        ),
        "method":              "SAPT(DFT)",
        "functional":          "PBE0",
        "basis":               "aug-cc-pVDZ",
        "grac_shift_A_au":     GRAC_SHIFT_A,
        "grac_shift_B_au":     GRAC_SHIFT_B,
        "IP_vert_A_au":        IP_VERT_AU,
        "eps_HOMO_A_au":       EPS_HOMO_AU,
        "system":              "water_dimer_S22_2",
        "scan_type":           "rigid_body_O-O_radial",
        "R_eq_angstrom":       R_EQ_ANG,
        "R_eq_bohr":           float(R_EQ_BOHR),
        "n_points":            N_POINTS,
        "R_factor_range":      [float(FACTORS[0]), float(FACTORS[-1])],
        "version":             "v1",
    },
    "reference_ccsdt": CCSDT_REF,
    "vxc_model":       _make_vxc_model(),
    "scan":            scan,
}

out_dir  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "backup")
out_file = os.path.join(out_dir, "sapt_scan_h2o_dimer_v1.json")
os.makedirs(out_dir, exist_ok=True)

with open(out_file, "w") as fh:
    json.dump(output, fh, indent=2)

print(f"Written: {out_file}")
print(f"  Scan points : {len(scan)}")
print(f"  R range     : {R_ANG[0]:.3f} – {R_ANG[-1]:.3f} Å")
print(f"  Vxc model   : 300 radial points")
