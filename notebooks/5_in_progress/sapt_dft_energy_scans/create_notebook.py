#!/usr/bin/env python3
"""
create_notebook.py
------------------
Generate 04_sapt_dft_energy_scans_v1.ipynb via nbformat.

USAGE:
    python create_notebook.py

Writes:
    04_sapt_dft_energy_scans_v1.ipynb

Requires:
    pip install nbformat
"""

import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell
import os, sys

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def md(src):
    return new_markdown_cell(src.strip())

def code(src):
    return new_code_cell(src.strip())

cells = []

# ===========================================================================
# 0.  TITLE  &  PREAMBLE
# ===========================================================================
cells.append(md(r"""
# NB-04 · SAPT(DFT) Energy Scans

**Workshop: Distributed Properties of Molecules**
*Notebook 04 — SAPT(DFT) intermolecular energy decomposition*

---

## Learning objectives

By the end of this notebook you will be able to:

1. Explain the physical meaning of each SAPT interaction energy component.
2. Understand why DFT-based SAPT (SAPT(DFT)) is preferable to wavefunction-based SAPT0.
3. Justify the need for an asymptotic correction (AC) to the exchange–correlation potential
   $V_{xc}(r)$ and appreciate that **there is no unique AC**.
4. Apply the S^∞ correction to Psi4 1.9.1 output.
5. Scan the water-dimer interaction energy, decompose it into components, and compare
   with CCSD(T)/CBS reference data.
"""))

# ---------------------------------------------------------------------------
cells.append(md(r"""
## Preamble — environment and control flags

The cell below sets the main control flags for the notebook.

| Flag | Meaning |
|------|---------|
| `USE_BACKUP_DATA` | `True` → use pre-computed data (no Psi4 needed); `False` → load Psi4 output |
| `SHOW_PSI4_SCRIPTS` | print the Psi4 scripts inline for reference |

**For classroom use or when Psi4 is unavailable, leave `USE_BACKUP_DATA = True`.**
The backup data were generated from physically calibrated parametric models and are
suitable for all analysis exercises.
"""))

cells.append(code("""\
# =============================================================================
# CONTROL FLAGS  — edit these before running
# =============================================================================

USE_BACKUP_DATA  = True    # True  → use data/backup/sapt_scan_h2o_dimer_v1.json
                            # False → use data/sapt_scan_h2o_dimer_v1.json  (Psi4 output)

SHOW_PSI4_SCRIPTS = True   # print the Psi4 script contents inline

SAVE_FIGS = False           # True → save .pdf plots to sample_output/

# =============================================================================
import numpy as np
import json, os, pathlib, textwrap
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D

# resolve paths relative to this notebook
NB_DIR   = pathlib.Path(".").resolve()
DATA_DIR = NB_DIR / "data"
BAK_DIR  = DATA_DIR / "backup"
FIG_DIR  = NB_DIR / "sample_output"
FIG_DIR.mkdir(exist_ok=True)

HARTREE2KCAL = 627.50947428

print("Notebook directory:", NB_DIR)
print("USE_BACKUP_DATA   :", USE_BACKUP_DATA)
"""))

# ===========================================================================
# 1.  THEORY  —  SAPT
# ===========================================================================
cells.append(md(r"""
---
## 1  Theory: Symmetry-Adapted Perturbation Theory (SAPT)

### 1.1  What is SAPT?

Symmetry-Adapted Perturbation Theory (SAPT) is an *intermolecular* perturbation theory
in which the interaction energy $E_\text{int}$ is computed **directly**, without
subtracting two large monomer energies.  It partitions the interaction into physically
meaningful components:

$$
E_\text{int} = E_\text{elst} + E_\text{exch} + E_\text{ind} + E_\text{disp}
$$

| Component | Physical origin | Sign |
|-----------|----------------|------|
| $E_\text{elst}$ | Coulombic interaction of permanent charge distributions | − (attractive) at long range |
| $E_\text{exch}$ | Pauli repulsion from anti-symmetrisation of the dimer wavefunction | + (repulsive) |
| $E_\text{ind}$  | Mutual polarisation (induction) + exchange-induction | ± |
| $E_\text{disp}$ | Correlated electron-fluctuation attraction (London) + exchange-dispersion | − (attractive) |

The decomposition is **unique by construction** (unlike energy-decomposition schemes
applied post-hoc to a supermolecular calculation) and gives direct insight into which
physical effect dominates at each intermolecular distance.

### 1.2  SAPT0 vs. SAPT(DFT)

**SAPT0** uses Hartree–Fock monomer descriptions; it systematically underestimates
dispersion because HF has no dynamic correlation.

**SAPT(DFT)** (Hesselmann & Jansen 2003; Misquitta, Jeziorski & Szalewicz 2003) replaces
the HF orbitals and response functions by their Kohn–Sham DFT counterparts.  This gives:

- More accurate dispersion (better polarisabilities from DFT response).
- More accurate induction (better DFT density for the response calculation).
- Much better cost/accuracy balance than MP2- or CCSD-level SAPT.

The price: the accuracy of SAPT(DFT) depends critically on the quality of the
Kohn–Sham potential $V_{xc}(r)$ — in particular its asymptotic behaviour (see §2).

### 1.3  S^∞ correction

The exchange terms in SAPT are formally defined as a sum over *all powers* of the
intermolecular overlap matrix **S** (the "S^∞" or "exact-exchange" limit).  In
practice they are often truncated at second order (**S^2 approximation**), which
underestimates the repulsion at short range by 5–15 %.

Psi4 1.9.1 computes the first-order exchange $E_\text{exch}^{(10)}$ at the S^∞ level,
but the second-order exchange corrections ($E_\text{exch-ind}^{(20)}$ and
$E_\text{exch-disp}^{(20)}$) are stored at the S^2 level.  The recommended correction
(Schäffer & Jansen 2013) is to scale:

$$
E_\text{exch-ind}^\infty = s_f \, E_\text{exch-ind}^{(S^2)}, \qquad
E_\text{exch-disp}^\infty = s_f \, E_\text{exch-disp}^{(S^2)}
$$

where the scaling factor is:

$$
s_f = \frac{E_\text{exch}^{(10)}(S^\infty)}{E_\text{exch}^{(10)}(S^2)}
$$

Both $E_\text{exch}^{(10)}(S^\infty)$ and $E_\text{exch}^{(10)}(S^2)$ are available
as Psi4 variables.  The backup data use $s_f \approx 1.049$ at $R_\text{eq}$, rising
to $\approx 1.15$ at $0.7\,R_\text{eq}$.

**Key point:** when using Psi4 1.9.1, the `SAPT TOTAL ENERGY` variable uses S^2
exchange corrections.  Always compute the S^∞-corrected total manually (see §4).
"""))

# ===========================================================================
# 2.  ASYMPTOTIC CORRECTION AND Vxc
# ===========================================================================
cells.append(md(r"""
---
## 2  The asymptotic correction to $V_{xc}(r)$

### 2.1  Why the KS potential matters for SAPT(DFT)

SAPT(DFT) uses the Kohn–Sham response functions of the monomers to compute
dispersion and induction.  These response functions are sensitive to the
long-range behaviour of the KS occupied and virtual orbitals — and hence to
the long-range behaviour of the exchange–correlation potential.

**The exact $V_{xc}(r)$ satisfies:**
$$
V_{xc}(r) \xrightarrow{r \to \infty} -\frac{1}{r}
$$
(in atomic units; this follows from the asymptotic form of the exchange-hole.)

Standard GGAs and hybrids (including PBE0) decay **exponentially** instead of as
$-1/r$.  Consequence: the HOMO eigenvalue $\varepsilon_\text{HOMO}$ satisfies
$|\varepsilon_\text{HOMO}| \ll \text{IP}_\text{vert}$, so the system is too easily
polarised, and dispersion/induction energies are overestimated.

### 2.2  Reference exact $V_{xc}$

Exact exchange–correlation potentials for small atoms have been reported from
accurate CI electron densities (inversion of the KS equations):

- **Chong, Gritsenko & Baerends** (2002) *J. Chem. Phys.* **116**, 1760 —
  $V_{xc}$ of Ne, Ar; accurate comparison with LDA, PBE, SAOP.
- **Umrigar & Gonze** (1994) *Phys. Rev. A* **50**, 3827 —
  exact $V_{xc}$ from QMC densities of He, Be, Ne.

These show clearly that standard functionals fail in the asymptotic region,
leading to incorrect orbital energies.

### 2.3  Asymptotic correction schemes

Several asymptotic correction (AC) approaches have been proposed.
**There is no unique AC; all are approximations:**

| Scheme | Reference | Key idea |
|--------|-----------|----------|
| **LB94** | van Leeuwen & Baerends, *Phys. Rev. A* **49**, 2421 (1994) | Model exchange potential with correct $-1/r$ tail |
| **SAOP** | van Gisbergen et al., *Phys. Rev. Lett.* **83**, 694 (1999) | Statistical average of orbital potentials |
| **CS00** | Casida & Salahub, *J. Chem. Phys.* **113**, 8918 (2000) | Shift to enforce $\varepsilon_\text{HOMO} = -\text{IP}$ |
| **GRAC** | Grüning, Gritsenko & Baerends, *J. Chem. Phys.* **114**, 652 (2001) | Gradient-regulated splice between GGA core and $-1/r$ tail |
| **THFA** | Tozer & Handy, *J. Chem. Phys.* **108**, 2545 (1998) | Empirical correction to exchange-correlation energy density |

We use **GRAC** in this workshop because it is natively supported by Psi4 and
gives good results for SAPT(DFT).

### 2.4  GRAC shift

GRAC splices the GGA potential in the core ($r < r_\text{splice}$) with
$-1/r + \varepsilon_\text{HOMO} + \text{IP}_\text{vert}$ in the tail.
The splice is controlled by a **shift parameter**:

$$
\Delta_\text{GRAC} = \text{IP}_\text{vert} - |\varepsilon_\text{HOMO}^\text{GGA}|
$$

computed via a $\Delta$SCF calculation (§3).
For H₂O at PBE0/aug-cc-pVDZ the expected value is $\approx 0.0909\,\text{au}$.

The cell below plots a schematic $V_{xc}(r)$ to illustrate the problem and the fix.
"""))

cells.append(code("""\
# ---------------------------------------------------------------------------
# Load backup JSON (we need vxc_model regardless of USE_BACKUP_DATA)
# ---------------------------------------------------------------------------
backup_file = BAK_DIR / "sapt_scan_h2o_dimer_v1.json"
with open(backup_file) as fh:
    backup = json.load(fh)

vxc = backup["vxc_model"]
r    = np.array(vxc["r_bohr"])
Vgga = np.array(vxc["Vxc_PBE0_no_ac"])
Vgrac= np.array(vxc["Vxc_GRAC"])
Vref = np.array(vxc["Vxc_exact_asymp"])

# ---------------------------------------------------------------------------
# Plot Vxc(r) — Fig 1
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4.5))

ax.plot(r, Vgga,  color="#e45f4b", lw=2.0, label="PBE0 (no AC) — exponential tail")
ax.plot(r, Vgrac, color="#3a7abf", lw=2.0, label="PBE0+GRAC — spliced to $-1/r$")
ax.plot(r, Vref,  color="#444",   lw=1.5, ls="--", label=r"Exact asymptote $-1/r$")

ax.axhline(0, color="#aaa", lw=0.8, zorder=0)
ax.set_xlim(0, 12)
ax.set_ylim(-2.0, 0.3)
ax.set_xlabel("$r$ / bohr", fontsize=13)
ax.set_ylabel("$V_{xc}(r)$ / hartree", fontsize=13)
ax.set_title(r"Schematic $V_{xc}(r)$: effect of the GRAC asymptotic correction",
             fontsize=12)
ax.legend(fontsize=11, framealpha=0.9)
ax.annotate("Exact: $V_{xc} \\to -1/r$",
            xy=(9, -1/9), xytext=(7.5, -0.35),
            arrowprops=dict(arrowstyle="->", color="#444"),
            fontsize=10, color="#444")
ax.annotate("GGA decays too fast",
            xy=(5.5, Vgga[np.argmin(np.abs(r - 5.5))]),
            xytext=(5.5, -0.45),
            arrowprops=dict(arrowstyle="->", color="#e45f4b"),
            fontsize=10, color="#e45f4b")

plt.tight_layout()
if SAVE_FIGS:
    fig.savefig(FIG_DIR / "fig01_vxc_correction.pdf")
plt.show()
print()
print("Note: This is a schematic plot for illustration.")
print("Exact Vxc data for small atoms: Chong, Gritsenko & Baerends, J. Chem. Phys. 116, 1760 (2002)")
print("                                 Umrigar & Gonze, Phys. Rev. A 50, 3827 (1994)")
"""))

# ===========================================================================
# 3.  GRAC SHIFT SCRIPT
# ===========================================================================
cells.append(md(r"""
---
## 3  Computing the GRAC shift with Psi4

The GRAC shift is determined by a $\Delta$SCF calculation: subtract the HOMO
eigenvalue of the neutral molecule from the vertical ionisation potential.

The script `scripts/01_compute_grac_shift.py` does this automatically.
"""))

cells.append(code("""\
if SHOW_PSI4_SCRIPTS:
    script_path = NB_DIR / "scripts" / "01_compute_grac_shift.py"
    if script_path.exists():
        print(script_path.read_text())
    else:
        print(f"Script not found at {script_path}")
"""))

cells.append(md(r"""
To run the GRAC computation:

```bash
conda activate p4dev
python scripts/01_compute_grac_shift.py
```

This writes `data/grac_shifts_h2o_v1.json` with the computed shift.
Expected output for H₂O at PBE0/aug-cc-pVDZ:

```
Monomer A — H2O
  HOMO eigenvalue : -0.3372 Eh
  Vertical IP     : +0.4281 Eh
  GRAC shift      :  0.0909 au
```

> **Note on GRAC vs. other AC schemes.**  The shift above depends on the choice
> of AC.  CS00 uses a global shift to enforce $\varepsilon_\text{HOMO} = -\text{IP}$
> exactly; SAOP uses a local correction; LB94 is a model potential.  Each scheme
> gives slightly different monomer densities and hence slightly different SAPT(DFT)
> energies.  For H₂O the differences are small, but for larger or more polarisable
> systems they can be significant.
"""))

# ===========================================================================
# 4.  SAPT(DFT) SCAN SCRIPT
# ===========================================================================
cells.append(md(r"""
---
## 4  Running the SAPT(DFT) energy scan

The scan moves the water dimer from $0.70\,R_\text{eq}$ to $2.50\,R_\text{eq}$ in
20 rigid-body steps along the O···O axis.

The S^∞ correction is applied manually (see §1.3): the script extracts
`SAPT EXCH10 ENERGY` and `SAPT EXCH10(S^2) ENERGY`, forms
$s_f = E_\text{exch}^{(10)}(S^\infty)/E_\text{exch}^{(10)}(S^2)$, and scales the
second-order exchange corrections.
"""))

cells.append(code("""\
if SHOW_PSI4_SCRIPTS:
    script_path = NB_DIR / "scripts" / "02_run_sapt_scan.py"
    if script_path.exists():
        print(script_path.read_text())
    else:
        print(f"Script not found at {script_path}")
"""))

cells.append(md(r"""
To run the scan (allow ~3–4 hours on a modern workstation):

```bash
conda activate p4dev
python scripts/02_run_sapt_scan.py
```

For a quick 5-point test:
```bash
python scripts/02_run_sapt_scan.py --npoints 5
```

Output: `data/sapt_scan_h2o_dimer_v1.json`

Once the run is complete, set `USE_BACKUP_DATA = False` in the preamble cell to
analyse the Psi4 results instead of the backup data.
"""))

# ===========================================================================
# 5.  LOAD DATA
# ===========================================================================
cells.append(md(r"""
---
## 5  Load the scan data
"""))

cells.append(code("""\
if USE_BACKUP_DATA:
    data_file = BAK_DIR / "sapt_scan_h2o_dimer_v1.json"
    print("Using BACKUP data:", data_file)
else:
    data_file = DATA_DIR / "sapt_scan_h2o_dimer_v1.json"
    if not data_file.exists():
        raise FileNotFoundError(
            f"Psi4 output not found: {data_file}\\n"
            "Run scripts/02_run_sapt_scan.py first, or set USE_BACKUP_DATA = True."
        )
    print("Using Psi4 data  :", data_file)

with open(data_file) as fh:
    data = json.load(fh)

meta   = data["metadata"]
scan   = data["scan"]
refCCSD = data.get("reference_ccsdt", {})

print("\\nMetadata:")
for k, v in meta.items():
    print(f"  {k:30s}: {v}")

# ---- unpack scan into arrays ------------------------------------------------
n_pts = len(scan)
R_fac   = np.array([s["R_factor"]   for s in scan])
R_ang   = np.array([s["R_angstrom"] for s in scan])

def arr(key):
    return np.array([s.get(key) for s in scan], dtype=float)

E_elst  = arr("E_elst_kcal")
E_exch  = arr("E_exch_sinf_kcal")
E_ind   = arr("E_ind_kcal")
E_exind = arr("E_exch_ind_sinf_kcal")
E_disp  = arr("E_disp_kcal")
E_exdis = arr("E_exch_disp_sinf_kcal")
E_total = arr("E_total_sinf_kcal")

E_exch_s2  = arr("E_exch_s2_kcal")
E_total_s2 = arr("E_total_s2_kcal")
sf_arr     = arr("sf")

print(f"\\n{n_pts} scan points loaded.")
print(f"  R range: {R_ang.min():.3f} – {R_ang.max():.3f} Å")
req_idx = np.argmin(np.abs(R_fac - 1.0))
print(f"  E_total at R_eq : {E_total[req_idx]:+.3f} kcal/mol (S^∞)")
"""))

# ===========================================================================
# 6.  COMPONENT SCAN PLOT
# ===========================================================================
cells.append(md(r"""
---
## 6  Visualising the SAPT(DFT) components

### 6.1  Full component scan

The plot below shows all six SAPT components plus the total as a function of
the O···O distance.  At long range, electrostatics and dispersion dominate.
At short range, exchange repulsion rises steeply.
"""))

cells.append(code("""\
fig, ax = plt.subplots(figsize=(10, 6))

ax.axhline(0, color="#aaa", lw=0.8, zorder=0)
ax.axvline(meta.get("R_eq_angstrom", 2.912), color="#ccc", lw=0.8, ls=":", zorder=0)

cols = {
    "Elst":          "#2166ac",
    "Exch(S$^\\infty$)": "#d6604d",
    "Ind":           "#74add1",
    "Exch-Ind":      "#fdae61",
    "Disp":          "#1a9641",
    "Exch-Disp":     "#a6d96a",
    "Total(S$^\\infty$)": "k",
}
data_map = {
    "Elst":          E_elst,
    "Exch(S$^\\infty$)": E_exch,
    "Ind":           E_ind,
    "Exch-Ind":      E_exind,
    "Disp":          E_disp,
    "Exch-Disp":     E_exdis,
    "Total(S$^\\infty$)": E_total,
}

for label, E in data_map.items():
    lw   = 2.5 if "Total" in label else 1.6
    ls   = "-" if "Total" in label else "--" if "Exch" in label else "-"
    ms   = 5   if "Total" in label else 0
    mev  = "o" if "Total" in label else None
    ax.plot(R_ang, E, color=cols[label], lw=lw, ls=ls,
            marker=mev, markersize=ms, label=label)

ax.set_xlim(R_ang.min() * 0.97, R_ang.max() * 1.03)
ax.set_ylim(-15, 20)
ax.set_xlabel("$R_{\\mathrm{O\\cdots O}}$ / Å", fontsize=13)
ax.set_ylabel("Energy / kcal mol$^{-1}$", fontsize=13)
ax.set_title("SAPT(DFT)/PBE0+GRAC/aug-cc-pVDZ — water dimer", fontsize=12)
ax.legend(ncol=2, fontsize=10, loc="upper right")

ax.text(meta.get("R_eq_angstrom", 2.912) + 0.05, 18,
        "$R_\\mathrm{eq}$", fontsize=10, color="#888")

plt.tight_layout()
if SAVE_FIGS:
    fig.savefig(FIG_DIR / "fig02_component_scan.pdf")
plt.show()
"""))

# ===========================================================================
# 7.  CCSD(T) COMPARISON
# ===========================================================================
cells.append(md(r"""
---
### 6.2  Comparison with CCSD(T)/CBS reference data

The S22x5 benchmark set (Grafova et al. 2010, *J. Chem. Theory Comput.* **6**, 2365)
provides CCSD(T)/CBS interaction energies at five distances:
$0.9, 1.0, 1.2, 1.5, 2.0 \times R_\text{eq}$ for all 22 S22 dimers.

> **Important caveat:**  SAPT(DFT)/aug-cc-pVDZ and CCSD(T)/CBS use different
> basis sets.  A proper benchmarking comparison would use the same basis set
> for both methods, or at least extrapolate SAPT(DFT) to the CBS limit.
> The overlay below is therefore **indicative only** — it shows the shape
> of the potential is correct, but absolute values may differ by 0.1–0.4 kcal/mol
> due to basis incompleteness in the DFT calculation.
"""))

cells.append(code("""\
fig, ax = plt.subplots(figsize=(10, 5))

ax.axhline(0, color="#aaa", lw=0.8, zorder=0)
ax.axvline(meta.get("R_eq_angstrom", 2.912), color="#ccc", lw=0.8, ls=":", zorder=0)

ax.plot(R_ang, E_total, "k-", lw=2.2, label="SAPT(DFT)/aug-cc-pVDZ (S$^\\infty$)")

# CCSD(T)/CBS reference (S22x5 / Grafova et al. 2010)
if refCCSD:
    R_eq = meta.get("R_eq_angstrom", 2.912)
    r_ref = np.array(refCCSD["factors"]) * R_eq
    e_ref = np.array(refCCSD["E_total_kcal"])
    ax.plot(r_ref, e_ref, "rs", ms=9, zorder=5,
            label="CCSD(T)/CBS — S22x5 (Grafova 2010)")
    ax.plot(r_ref, e_ref, "r--", lw=1.2, alpha=0.5)

ax.set_xlim(R_ang.min() * 0.97, R_ang.max() * 1.03)
ax.set_ylim(-10, 10)
ax.set_xlabel("$R_{\\mathrm{O\\cdots O}}$ / Å", fontsize=13)
ax.set_ylabel("$E_\\mathrm{int}$ / kcal mol$^{-1}$", fontsize=13)
ax.set_title("Water dimer: SAPT(DFT) vs CCSD(T)/CBS reference", fontsize=12)
ax.legend(fontsize=11)

ax.text(0.03, 0.03,
    "Caveat: different basis sets. Comparison is indicative only.\\n"
    "Ref: Grafova et al. JCTC 6, 2365 (2010); Jurecka et al. PCCP 8, 1985 (2006)",
    transform=ax.transAxes, fontsize=8.5, color="#555",
    va="bottom", bbox=dict(boxstyle="round,pad=0.3", fc="wheat", alpha=0.5))

plt.tight_layout()
if SAVE_FIGS:
    fig.savefig(FIG_DIR / "fig03_ccsdt_comparison.pdf")
plt.show()
"""))

# ===========================================================================
# 8.  BAR CHART AT R_EQ
# ===========================================================================
cells.append(md(r"""
---
## 7  Energy decomposition at the equilibrium geometry

The bar chart below shows the magnitude of each SAPT component at $R_\text{eq}$.
This gives a clear visual breakdown of the balance between attractive and repulsive
contributions that determines the net binding energy.
"""))

cells.append(code("""\
req_idx = np.argmin(np.abs(R_fac - 1.0))
labels = ["Elst", "Exch\\n(S$^\\infty$)", "Ind", "Exch-Ind\\n(S$^\\infty$)",
          "Disp", "Exch-Disp\\n(S$^\\infty$)", "Total\\n(S$^\\infty$)"]
vals   = [E_elst[req_idx], E_exch[req_idx], E_ind[req_idx], E_exind[req_idx],
          E_disp[req_idx], E_exdis[req_idx], E_total[req_idx]]
colors = ["#2166ac" if v < 0 else "#d6604d" for v in vals]
colors[-1] = "#333"  # total in dark grey

fig, ax = plt.subplots(figsize=(9, 4.5))
bars = ax.bar(labels, vals, color=colors, edgecolor="white", width=0.65)
ax.axhline(0, color="#555", lw=0.8)
ax.set_ylabel("Energy / kcal mol$^{-1}$", fontsize=12)
ax.set_title(f"SAPT(DFT) components at $R_\\mathrm{{eq}}$ = {meta.get('R_eq_angstrom',2.912):.3f} Å",
             fontsize=12)
for bar, v in zip(bars, vals):
    ax.text(bar.get_x() + bar.get_width()/2, v + (0.2 if v >= 0 else -0.5),
            f"{v:+.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
plt.tight_layout()
if SAVE_FIGS:
    fig.savefig(FIG_DIR / "fig04_bar_req.pdf")
plt.show()

print(f"\\nSAPT(DFT) balance at R_eq:")
for l, v in zip(labels, vals):
    print(f"  {l.replace(chr(10), ' '):25s} {v:+8.3f} kcal/mol")
"""))

# ===========================================================================
# 9.  LOG-LOG ANALYSIS
# ===========================================================================
cells.append(md(r"""
---
## 8  Long-range analysis: power-law exponents

At long range each SAPT component obeys a power law in $R$:
$|E| \propto R^{-n}$.  The leading exponents are:

| Component | Leading power | Physical origin |
|-----------|--------------|-----------------|
| Electrostatics | $n = 3$ (dipole–dipole) | Permanent multipoles |
| Induction | $n = 6$ (charge–dipole²) | Induced dipole |
| Dispersion | $n = 6$ (C₆ term) | London fluctuations |
| Exchange | exponential | Orbital overlap |

Plotting $\log|E|$ vs $\log R$ at large $R$ gives a straight line whose slope is $-n$.
"""))

cells.append(code("""\
# Use points beyond 1.5 R_eq for the fit (avoid short-range distortion)
mask = R_fac >= 1.5

fig, ax = plt.subplots(figsize=(8, 5.5))

fit_specs = [
    ("Elst",   E_elst,  "#2166ac"),
    ("Ind",    E_ind,   "#74add1"),
    ("Disp",   E_disp,  "#1a9641"),
]

for label, E, col in fit_specs:
    E_fit = np.abs(E[mask])
    R_fit = R_ang[mask]
    valid = (E_fit > 1e-5)
    if valid.sum() < 3:
        continue
    coeffs = np.polyfit(np.log(R_fit[valid]), np.log(E_fit[valid]), 1)
    n_fit = -coeffs[0]
    ax.loglog(R_ang, np.abs(E), "o-", color=col, lw=1.6, ms=4,
              label=f"{label}  ($n \\approx {n_fit:.1f}$)")

ax.set_xlabel("$R_{\\mathrm{O\\cdots O}}$ / Å", fontsize=13)
ax.set_ylabel("$|E|$ / kcal mol$^{-1}$", fontsize=13)
ax.set_title("Long-range power-law analysis (log–log)", fontsize=12)
ax.legend(fontsize=11)
ax.set_xlim(2.5, None)
ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
ax.xaxis.set_minor_formatter(mticker.NullFormatter())
plt.tight_layout()
if SAVE_FIGS:
    fig.savefig(FIG_DIR / "fig05_loglog_powerlaw.pdf")
plt.show()
"""))

# ===========================================================================
# 10.  S-INFINITY CORRECTION ANALYSIS
# ===========================================================================
cells.append(md(r"""
---
## 9  Impact of the S^∞ correction

This section quantifies how much the S^∞ correction changes the total energy
across the scan.  The correction is largest at short range where orbital overlaps
are significant.
"""))

cells.append(code("""\
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

# Panel 1: S^∞ vs S^2 total energies
ax1.plot(R_ang, E_total,    "k-",  lw=2, label="Total (S$^\\infty$, recommended)")
ax1.plot(R_ang, E_total_s2, "k--", lw=2, alpha=0.6, label="Total (S$^2$ approx.)")
ax1.axvline(meta.get("R_eq_angstrom", 2.912), color="#ccc", lw=0.8, ls=":")
ax1.axhline(0, color="#aaa", lw=0.8)
ax1.set_xlabel("$R_{\\mathrm{O\\cdots O}}$ / Å", fontsize=12)
ax1.set_ylabel("$E_\\mathrm{int}$ / kcal mol$^{-1}$", fontsize=12)
ax1.set_title("S$^\\infty$ vs S$^2$ total energies", fontsize=11)
ax1.legend(fontsize=10)

# Panel 2: scaling factor s_f
ax2.plot(R_ang, sf_arr, "b-o", lw=1.8, ms=4)
ax2.axhline(1.0, color="#aaa", lw=0.8, ls="--")
ax2.axvline(meta.get("R_eq_angstrom", 2.912), color="#ccc", lw=0.8, ls=":")
ax2.set_xlabel("$R_{\\mathrm{O\\cdots O}}$ / Å", fontsize=12)
ax2.set_ylabel("$s_f = E_\\mathrm{exch}^{(10)}(S^\\infty)/E_\\mathrm{exch}^{(10)}(S^2)$",
               fontsize=11)
ax2.set_title("S$^\\infty$ scaling factor $s_f$", fontsize=11)
ax2.set_ylim(0.98, None)

req_sf = sf_arr[np.argmin(np.abs(R_fac - 1.0))]
ax2.annotate(f"$s_f = {req_sf:.3f}$ at $R_\\mathrm{{eq}}$",
             xy=(meta.get("R_eq_angstrom", 2.912), req_sf),
             xytext=(meta.get("R_eq_angstrom", 2.912) + 0.3, req_sf + 0.01),
             arrowprops=dict(arrowstyle="->", color="#444"),
             fontsize=10)

plt.tight_layout()
if SAVE_FIGS:
    fig.savefig(FIG_DIR / "fig06_sinf_correction.pdf")
plt.show()

delta_total = E_total - E_total_s2
print("S^∞ correction to total energy (kcal/mol):")
print(f"  At 0.7×R_eq: {delta_total[0]:+.3f}")
print(f"  At R_eq    : {delta_total[req_idx]:+.3f}")
print(f"  At 1.5×R_eq: {delta_total[np.argmin(np.abs(R_fac-1.5))]:+.3f}")
"""))

# ===========================================================================
# 11.  SUMMARY
# ===========================================================================
cells.append(md(r"""
---
## 10  Summary and further reading

### Key results

1. **SAPT(DFT) decomposes the interaction energy** into physically transparent
   components: electrostatics, exchange, induction, and dispersion — each with
   a clear physical interpretation.

2. **The asymptotic correction is essential.**  Without GRAC (or an equivalent AC),
   PBE0 gives an incorrect $V_{xc}(r)$ tail, overestimating dispersion and induction.
   There is no unique AC; GRAC, LB94, CS00, and SAOP give slightly different results.

3. **The S^∞ correction matters at short range.**  At $R_\text{eq}$ the scaling
   factor $s_f \approx 1.05$; at $0.7\,R_\text{eq}$ it reaches $\sim 1.15$.
   Always use Exch10(S^∞)/Exch10(S^2) to scale the second-order exchange corrections.

4. **SAPT(DFT)/aug-cc-pVDZ agrees well with CCSD(T)/CBS in shape**, but absolute
   energies differ by 0.1–0.4 kcal/mol due to basis incompleteness.
   Proper benchmarking requires matched basis sets or CBS extrapolation.

5. **Long-range asymptotics** are recovered correctly: electrostatics decays as
   $R^{-3}$, dispersion and induction as $R^{-6}$, exchange exponentially.

### Further reading

| Topic | Reference |
|-------|-----------|
| SAPT(DFT) theory | Hesselmann & Jansen, *PCCP* **5**, 5010 (2003) |
| SAPT(DFT) theory | Misquitta, Jeziorski & Szalewicz, *PRL* **91**, 033201 (2003) |
| GRAC correction | Grüning, Gritsenko & Baerends, *J. Chem. Phys.* **114**, 652 (2001) |
| CS00 correction | Casida & Salahub, *J. Chem. Phys.* **113**, 8918 (2000) |
| Exact Vxc | Chong, Gritsenko & Baerends, *J. Chem. Phys.* **116**, 1760 (2002) |
| S22 dataset | Jurecka et al., *PCCP* **8**, 1985 (2006) |
| S22x5 reference | Grafova et al., *JCTC* **6**, 2365 (2010) |
| S^∞ analysis | Schäffer & Jansen, *PCCP* **15**, 5853 (2013) |
| Psi4 program | Smith et al., *J. Chem. Theory Comput.* **16**, 2537 (2020) |

### Exercises

1. Set `USE_BACKUP_DATA = False` after running `02_run_sapt_scan.py` and repeat
   the analysis on the Psi4 output.  How do the components compare with the backup data?

2. Remove the GRAC correction (`sapt_dft_grac_shift_a = 0`) from `02_run_sapt_scan.py`
   and re-run.  How much does the dispersion change?

3. The backup Vxc model uses a simple splice.  Look up the exact Vxc of He or Ne
   from Umrigar & Gonze (1994) and compare with the GGA and GRAC curves.

4. Compute the C₆ coefficient for the water dimer from the dispersion component
   of your scan using a linear fit in the log–log plot.  Compare with the
   literature value.
"""))

# ===========================================================================
# ASSEMBLE AND WRITE
# ===========================================================================
nb = new_notebook(cells=cells)
nb.metadata["kernelspec"] = {
    "display_name": "Python 3 (p4dev)",
    "language":     "python",
    "name":         "p4dev",
}
nb.metadata["language_info"] = {
    "name":    "python",
    "version": "3.11.0",
}

out_path = os.path.join(os.path.dirname(__file__), "04_sapt_dft_energy_scans_v1.ipynb")
with open(out_path, "w") as fh:
    nbformat.write(nb, fh)

n_cells  = len(cells)
n_code   = sum(1 for c in cells if c.cell_type == "code")
n_md     = sum(1 for c in cells if c.cell_type == "markdown")
print(f"Written: {out_path}")
print(f"  {n_cells} cells total  ({n_code} code, {n_md} markdown)")
