"""Build notebooks/5_in_progress/03_electrostatic_energies_penetration.ipynb.  Run: python notebooks/_build/build_nb03.py

Conventions for the notebook text: every code cell is preceded by a short "what and why" note; "Your turn"
cells ask students to write or change code; hints sit directly below each exercise; solutions and references
are at the end. References carry an invisible <!-- CHECK-REF --> tag (search for it to verify citations).
"""

from pathlib import Path

from nbtools import code, hint, md, solution, write

HERE = Path(__file__).resolve().parent
cells = []

# =============================================================================
cells += [md(r"""
# Notebook 3: Electrostatic interaction energies and the penetration energy

**Distributed multipole models with Psi4 and horton-part.** Notation: Stone, *The Theory of Intermolecular
Forces*, 2nd ed. [1]. Atomic units inside the code; energies shown in kJ/mol (kcal/mol in some tables).

**Where we are going.** In Notebook 1 you computed single-centre and distributed multipoles for monomers. A model
of the *interaction* between molecules is what we actually need, for example in a force field or to understand
a hydrogen bond. In this notebook you will

1. use the multipoles to compute the **electrostatic interaction energy** of two molecules, at any rank;
2. compare it with the exact first-order electrostatic energy $E^{(1)}_{\rm elst}$ from **SAPT(DFT)** [2–4, 17] along
   radial scans of three dimers (water, formamide, neon);
3. see the single-centre expansion **break down** for a molecule as small as formamide, which is the sphere of
   divergence you met with point charges, now for a real molecule;
4. find what *no* multipole expansion can describe: the **penetration energy**.
5. *(advanced)* compare how quickly two partitioning methods, MBIS and L-ISA, converge with rank.
6. *(advanced)* put the penetration back with a parameter-free model built from the atoms' own spherical densities.

No quantum-chemistry calculation is needed: the SAPT(DFT) reference energies and the monomer moments are
stored in `data/`. (Optional notebook A shows how to compute your own.)

**How to use this notebook.** Run the cells in order. Cells marked **Your turn** ask you to write or change code;
each has a collapsed hint below it, and worked solutions are at the end. **Time:** about 3 hours.
"""),
md(r"""
### Set-up

**What:** imports, the choices you may want to change, and where the data live. **Why:** everything below
reads from these settings, so changing `BASIS` or the data source here changes the whole notebook.

* `REFERENCE_SOURCE`: use the stored SAPT(DFT) scans (`"stored"`) or your own from optional notebook A (`"mine"`).
* `MOMENTS_SOURCE`: use stored monomer moments, or your own from Notebook 1.
* `LMAX`: the highest rank used in the multipole models (the stored moments go up to 4).
* `METHODS`: the partitioning methods of Notebook 1 (MBIS, L-ISA, ISA, GISA).
* `DM_METHODS`: the distributed models used in the main analyses. We follow two: MBIS (compact, few parameters)
  and L-ISA (a flexible approximation to ISA). They usually agree to about 1 kJ/mol; Section 9 compares how quickly
  each converges with rank.
"""),
code(r"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator          # integer tick labels for ranks

ROOT = Path.cwd().resolve()                         # find the repository root (the folder with pyproject.toml)
while not (ROOT / "pyproject.toml").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent

from dmtools.interaction import (interaction_by_rank, interaction_by_site_pair, interaction_energy,
                                 point_charge_energy)
from dmtools.io_formats import from_json
from dmtools.moments import SiteMultipoles, point_charge_moments, rank_magnitudes
from dmtools.potential import multipole_potential
from dmtools.references import basis_code, load_grac_cache, load_sapt, stored_basis
from dmtools.units import BOHR_TO_ANGSTROM, HARTREE_TO_KCALMOL, HARTREE_TO_KJMOL as KJ

# ---- choices you can change ------------------------------------------------
REFERENCE_SOURCE = "stored"      # "stored": data/reference;  "mine": data/reference/mine (optional notebook A)
MOMENTS_SOURCE = "stored"        # "stored": data/precomputed; "mine": data/moments (Notebook 1)
BASIS = "auto"                   # "auto": aug-cc-pvtz if stored, else aug-cc-pvdz; or name one
LMAX = 4                         # highest rank used in the multipole models
METHODS = ["mbis", "lisa", "isa", "gisa"]
DM_METHODS = ["mbis", "lisa"]    # the distributed models followed throughout (Section 9 compares them)
DM_STYLE = {"mbis": ("C3", "MBIS"), "lisa": ("C4", "L-ISA")}   # colour ("C3" = matplotlib's 4th default colour, red;
                                                               # "C4" = purple) and label of each in the plots
DM_METHOD = "mbis"                      # the distributed model used in the cells that show only one; try "lisa"
# ------------------------------------------------------------------------------

if BASIS == "auto":
    BASIS = stored_basis(ROOT)
CODE = basis_code(BASIS)         # short tag used in file names, e.g. "avtz"
REF_DIR = ROOT / ("data/reference" if REFERENCE_SOURCE == "stored" else "data/reference/mine")
MOMENTS_DIR = ROOT / ("data/precomputed" if MOMENTS_SOURCE == "stored" else "data/moments")
# the three dimers: SAPT file stem, monomer file stems, and a label for plots
SYSTEMS = {
    "water":     {"sapt": "sapt_water_dimer",     "A": "h2o_A_s22_2",       "B": "h2o_B_s22_2",       "label": "(H$_2$O)$_2$ (S22-2)"},
    "formamide": {"sapt": "sapt_formamide_dimer", "A": "formamide_A_s22_4", "B": "formamide_B_s22_4", "label": "(HCONH$_2$)$_2$ (S22-4)"},
    "neon":      {"sapt": "sapt_neon_dimer",      "A": "ne",                "B": "ne",                "label": "Ne$_2$"},
}
print(f"references: {REF_DIR.relative_to(ROOT)}   moments: {MOMENTS_DIR.relative_to(ROOT)}   basis: {BASIS}")
"""),
md(r"""
### Loading the data, and checking that it belongs together

**What:** for each dimer, `load_system` reads the SAPT(DFT) scan and the multipole models of both monomers
(single-centre `"total"` and each distributed method). `scan_energy` then computes the multipole interaction energy
at every point of the scan, moving monomer B exactly as in the SAPT(DFT) calculation.

**Why the checks?** A comparison is only meaningful if the multipoles describe the *same* monomers, with the same
geometry, basis set and GRAC-corrected functional, as the reference. Otherwise differences could come from the
mismatch rather than from the model. The `assert` statements stop the notebook if the files do not match.
"""),
code(r"""
def load_system(name):
    # Load the SAPT(DFT) scan and the monomer models for one dimer, and check they belong together.
    system = dict(SYSTEMS[name])
    system["sapt"] = load_sapt(REF_DIR / f"{system['sapt']}_{CODE}.json")
    meta = system["sapt"]["meta"]
    system["models"] = {}                                   # kind -> (model of A, model of B)
    for kind in ["total"] + METHODS:
        file_A, file_B = MOMENTS_DIR / f"{system['A']}_{CODE}_{kind}.json", MOMENTS_DIR / f"{system['B']}_{CODE}_{kind}.json"
        if file_A.exists() and file_B.exists():
            system["models"][kind] = (from_json(file_A), from_json(file_B))
    # provenance checks: same monomer geometries, basis and GRAC shifts as the SAPT reference
    assert Path(meta["monomer_xyz"]["A"]).stem == system["A"] and Path(meta["monomer_xyz"]["B"]).stem == system["B"]
    assert meta["basis"].lower() == BASIS.lower()
    total_A, total_B = system["models"]["total"]
    for total, key in ((total_A, "A"), (total_B, "B")):
        if abs(total.meta["grac_shift"] - meta["grac_shift"][key]) > 1e-6:
            print(f"WARNING ({name}): GRAC shift of monomer {key} differs from the SAPT reference")
    system["R"] = system["sapt"]["R_com_bohr"]                  # COM-COM distance at each scan point (bohr)
    system["f"] = system["sapt"]["R_factor"]                    # f = R/R_eq (S22x5 definition, see Section 3)
    system["E1"] = system["sapt"]["elst1"]                      # SAPT(DFT) E(1)elst at each point (hartree)
    return system


def scan_energy(system, kind, lmax=LMAX, truncation="per_site", L=None):
    # Multipole electrostatic energy (hartree) at every scan point.
    # B.translate(shift) moves every site of B rigidly, exactly as in the SAPT(DFT) run;
    # the moments themselves do not change because B is not rotated.
    model_A, model_B = system["models"][kind]
    return np.array([interaction_energy(model_A, model_B.translate(shift), lmax=lmax, truncation=truncation, L=L)
                     for shift in system["sapt"]["shift_bohr"]])


def scan_index(system, f):
    # index of the scan point closest to f = R/R_eq
    return int(np.argmin(np.abs(system["f"] - f)))


dimers = {name: load_system(name) for name in SYSTEMS}
for name, system in dimers.items():
    meta = system["sapt"]["meta"]
    print(f"{name:9s}: {len(system['f'])} points, R_com {system['R'].min() * BOHR_TO_ANGSTROM:.2f}-{system['R'].max() * BOHR_TO_ANGSTROM:.2f} A; "
          f"SAPT(DFT) {meta['functional']}/{meta['basis']}, Psi4 {meta['psi4_version']}; models: {', '.join(system['models'])}")
""")]

# =============================================================================
cells += [md(r"""
## 1. Theory

**The exact first-order electrostatic energy.** Two molecules with *unperturbed* total charge densities
$\rho_A$ and $\rho_B$ (nuclei and electrons) interact through

$$E^{(1)}_{\rm elst} = \iint \frac{\rho_A(\mathbf r_1)\,\rho_B(\mathbf r_2)}{|\mathbf r_1-\mathbf r_2|}\, d^3r_1\,d^3r_2
= \int \rho_A(\mathbf r)\, V_B(\mathbf r)\, d^3r .$$

This is the first-order term of symmetry-adapted perturbation theory (SAPT). SAPT(DFT) [2–4, 17] computes it exactly
from Kohn–Sham monomer densities: here PBE0 [5] with the GRAC asymptotic correction [6], as in Notebook 1.

**The multipole expansion** (Stone [1], ch. 3). If the two charge distributions do not overlap, the same energy
is a sum over the multipoles of $A$ and $B$:

$$U_{\rm elst} = \sum_{l_1\kappa_1}\sum_{l_2\kappa_2} Q^A_{l_1\kappa_1}\, T^{AB}_{l_1\kappa_1,l_2\kappa_2}(\mathbf R)\, Q^B_{l_2\kappa_2},
\qquad \mathbf R = \mathbf R_B - \mathbf R_A,$$

$$T^{AB}_{l_1\kappa_1,l_2\kappa_2}(\mathbf R) = \frac{(-1)^{l_1}}{(2l_1-1)!!\,(2l_2-1)!!}\;
R_{l_1\kappa_1}(\nabla)\,R_{l_2\kappa_2}(\nabla)\,\frac1R ,$$

where $R_{l\kappa}(\nabla)$ is the solid harmonic with $x,y,z$ replaced by $\partial_X,\partial_Y,\partial_Z$
(this follows from Hobson's theorem [7]). Every term with ranks $(l_1, l_2)$ falls off as $R^{-(l_1+l_2+1)}$.
Familiar special cases:

$$U_{qq} = \frac{q_Aq_B}{R},\qquad U_{q\mu} = -\frac{q_A\,\boldsymbol\mu_B\cdot\mathbf R}{R^3},\qquad
U_{\mu\mu} = \frac{\boldsymbol\mu_A\cdot\boldsymbol\mu_B - 3(\boldsymbol\mu_A\cdot\hat{\mathbf R})(\boldsymbol\mu_B\cdot\hat{\mathbf R})}{R^3}.$$

For **distributed** multipoles the same formula is applied to every pair of sites $a\in A$, $b\in B$, with
$\mathbf R = \mathbf R_b - \mathbf R_a$, and summed. In `dmtools` this is `interaction_energy(model_A, model_B, lmax=...)`.

**Truncation.** We keep all terms with $l_1 \le L$ and $l_2 \le L$ ("per site", the default, $L = 4$). An
alternative keeps all terms with $l_1 + l_2 \le L$, that is all terms up to $R^{-(L+1)}$ (`truncation="total"`).

**When does the expansion converge?** Recall the point-charge notebook of this series
(`01_multipole_expansion_point_charges.ipynb`): the multipole expansion of the potential of a charge distribution
converges only *outside* the smallest sphere that encloses all of its charge, the **sphere of divergence**. For the
interaction of two distributions, the series converges if the two enclosing spheres do not overlap. Real molecules
have exponentially decaying electron densities with no edge, so strictly their spheres always overlap a little.
We define the **penetration energy** as what the multipole model misses:

$$E_{\rm pen}(R) = E^{(1)}_{\rm elst}(R) - U_{\rm elst}^{\rm mult}(R).$$

This is a working definition. In practice the multipole energy is truncated at some rank $L_{\max}$, so
$E_{\rm pen}(R; L_{\max}) = E^{(1)}_{\rm elst}(R) - U_{L_{\max}}(R)$ contains two parts: the true penetration (exponential
in $R$), and whatever the multipole series beyond $L_{\max}$ would still add (a power law in $R$). It therefore
depends on $L_{\max}$, weakly once the series has converged. We use $L_{\max} = 4$ unless stated otherwise. Notebook 2,
Section 5.1 shows the two parts in the potential, and Notebook 5 uses the $L_{\max}$ dependence to judge partitionings.
""")]

# =============================================================================
cells += [md(r"""
## 2. First, test the machinery on point charges

**What:** two neutral "molecules" of four point charges each, 8 bohr apart. We compute their exact Coulomb
energy, then the single-centre multipole energy with increasing rank $L$.

**Why:** for point charges the exact answer is a simple sum, so we can check the `dmtools` code and watch the
expansion converge before we trust it with real molecules. This is a reminder of the point-charge notebook.
"""),
code(r"""
rng = np.random.default_rng(1)                       # fixed seed: everyone gets the same charges
charges_A = rng.normal(size=4); charges_A -= charges_A.mean()             # four charges summing to zero (a neutral "molecule")
positions_A = rng.normal(size=(4, 3)) * 0.7                   # positions around the origin (bohr)
charges_B = rng.normal(size=4); charges_B -= charges_B.mean()
separation = 8.0                                            # distance between the two expansion centres (bohr)
positions_B = rng.normal(size=(4, 3)) * 0.7 + [0.0, 0.0, separation]
exact_energy = point_charge_energy(charges_A, positions_A, charges_B, positions_B)          # sum_ij qA_i qB_j / r_ij
radius_A = np.linalg.norm(positions_A, axis=1).max()                # radius of the sphere enclosing A's charges
radius_B = np.linalg.norm(positions_B - [0, 0, separation], axis=1).max()
print(f"exact Coulomb energy: {exact_energy:.10f} E_h;   r_A + r_B = {radius_A + radius_B:.2f} bohr,  R = {separation} bohr")
print(" L   U_mult (single centre)   error")
for L in range(0, 9):
    # single-centre models: the moments of all four charges about each molecule's centre, up to rank L
    model_A = SiteMultipoles(["A"], [[0, 0, 0]], point_charge_moments(charges_A, positions_A, [0, 0, 0], L)[None, :], L)
    model_B = SiteMultipoles(["B"], [[0, 0, separation]], point_charge_moments(charges_B, positions_B, [0, 0, separation], L)[None, :], L)
    U = interaction_energy(model_A, model_B)
    print(f"{L:2d}   {U:+.10f}         {U - exact_energy:+.2e}")
"""),
md(r"""
**Analysis.** The error falls by roughly the same factor with each rank: the expansion converges geometrically, with a ratio of
order $(r_A + r_B)/R$.

> **Exercise 2.1 (Your turn).** Change `separation` to `3.0` and rerun the cell. What happens to the convergence? Compare
> $R$ with $r_A + r_B$ and explain, using what you learned about the sphere of divergence.
"""),
hint(r"""
**What to do.** In the cell above, change the line `separation = 8.0` to `separation = 3.0` and run the cell again. Watch
whether the error in the last column keeps decreasing as $L$ grows. The printout also gives $r_A + r_B$, the sum of the
radii of the spheres enclosing the two sets of charges: compare it with $R$. Are the two spheres still separated when
$R = 3$ bohr?
""", label="Hint: what to do"),
hint(r"""
Convergence is a matter of geometry. Once the spheres enclosing the two charge distributions overlap, adding ranks no
longer helps, even though the first terms may still look reasonable. You will meet exactly this with real molecules in
Section 6.
""", label="Analysis (open after you have tried the exercise)")]

# =============================================================================
cells += [md(r"""
## 3. The reference: SAPT(DFT) electrostatic energies

**What:** plot the reference energies $E^{(1)}_{\rm elst}$ for the three dimers along their scans.

**Why:** this is the "truth" we will test the multipole models against. The scans start at the S22 equilibrium
geometries [8] and move monomer B rigidly away along the shortest intermolecular contact (the hydrogen bond for water
and formamide), as in the S22×5 database [9]. The factor $f = R/R_{\rm eq}$ scales that contact distance, with $f = 1$ at
equilibrium. We plot against the centre-of-mass (COM) distance $R$, which is what the single-centre model uses.
"""),
code(r"""
fig, ax = plt.subplots(figsize=(7, 4))
for name, system in dimers.items():
    ax.plot(system["R"] * BOHR_TO_ANGSTROM, system["E1"] * KJ, "o-", ms=4, label=system["label"])
ax.axhline(0, color="k", lw=0.6)
ax.set(xlabel="centre-of-mass distance R / Å", ylabel=r"$E^{(1)}_{\rm elst}$ / kJ mol$^{-1}$",
       title="SAPT(DFT) first-order electrostatic energy", ylim=(-130, 5))
ax.legend(); plt.show()
for name, system in dimers.items():
    i = scan_index(system, 1.0)
    print(f"{name:9s}  R_eq(COM) = {system['R'][i] * BOHR_TO_ANGSTROM:.3f} A   E1elst(R_eq) = {system['E1'][i] * KJ:9.3f} kJ/mol"
          f" = {system['E1'][i] * HARTREE_TO_KCALMOL:8.3f} kcal/mol")
"""),
md(r"""
**Analysis.** Note the neon dimer: its electrostatic energy is small but **not zero**, and it is attractive. Keep that in mind:
every multipole moment of a neon atom is zero.
""")]

# =============================================================================
cells += [md(r"""
## 4. Long range: everything agrees

**What:** compare SAPT(DFT) with the single-centre (SC) and distributed (DM) models on a log–log plot, then
split the distributed energy at $f = 2$ into contributions from each total rank $l_1 + l_2$.

**Why:** far apart, there is no overlap, so *any* correct multipole model must reproduce $E^{(1)}_{\rm elst}$.
This checks the whole chain (Psi4 → horton-part → `dmtools`) before we look at short range. On a log–log plot a power
law $R^{-n}$ is a straight line of slope $-n$; for two dipolar molecules the leading term is dipole–dipole, $n = 3$.
"""),
code(r"""
system = dimers["water"]
U_sc = scan_energy(system, "total")                     # single-centre, L = 4
U_dm = scan_energy(system, DM_METHOD)                          # distributed (DM), L = 4
fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.loglog(system["R"] * BOHR_TO_ANGSTROM, -system["E1"] * KJ, "ko", label="SAPT(DFT) $E^{(1)}_{\\rm elst}$")
ax.loglog(system["R"] * BOHR_TO_ANGSTROM, -U_sc * KJ, "s--", mfc="none", label="single-centre, L = 4")
ax.loglog(system["R"] * BOHR_TO_ANGSTROM, -U_dm * KJ, "^-", mfc="none", label=f"distributed ({DM_STYLE[DM_METHOD][1]}), L = 4")
R_guide = np.array([4.0, 6.0])
ax.loglog(R_guide, 8.0 * (R_guide / 4.0) ** -3, "k:", label="slope -3")       # a guide to the eye
ax.set(xlabel="R / Å", ylabel=r"$-E$ / kJ mol$^{-1}$", title="water dimer"); ax.legend(fontsize=8); plt.show()

i = scan_index(system, 2.0)
model_A, model_B = system["models"][DM_METHOD]
energy_by_rank = interaction_by_rank(model_A, model_B.translate(system["sapt"]["shift_bohr"][i])) * KJ    # Er[l1, l2], summed over site pairs
print(f"distributed ({DM_STYLE[DM_METHOD][1]}) energy at f = 2.0 by total rank l1 + l2 (kJ/mol):")
for rank_sum in range(2 * LMAX + 1):
    print(f"  l1 + l2 = {rank_sum}:  {sum(energy_by_rank[l1, rank_sum - l1] for l1 in range(LMAX + 1) if 0 <= rank_sum - l1 <= LMAX):+9.4f}")
print(f"  sum: {energy_by_rank.sum():+.4f}    SAPT: {system['E1'][i] * KJ:+.4f}")
"""),
md(r"""
**Analysis.** Far apart (beyond about 4 Å) both models lie on the SAPT(DFT) points, along a line of slope $-3$: the $R^{-3}$ law of the
dipole–dipole interaction. Closer in, both are too weakly attractive, and the gap widens as $R$ decreases; at
equilibrium (2.9 Å) both miss about a quarter of $E^{(1)}_{\rm elst}$. The decomposition at $f = 2$ shows the distributed
series converging. The charge–charge term ($-5.0$ kJ/mol) is corrected by the charge–dipole ($+2.0$) and
dipole–dipole-like ($-0.5$) terms, the rest is negligible, and the sum ($-3.53$) matches SAPT(DFT) ($-3.55$).
"""),
md(r"""
> **Exercise 4.1.** For the distributed model the largest contribution at long range is $l_1+l_2 = 0$, the interaction
> of the *atomic charges*. For the single-centre model both molecules are neutral, so the first non-zero term is
> $l_1 + l_2 = 2$ (dipole–dipole). Both add up to the same total. How can that be?
"""),
hint(r"""
**What to do.** A short written argument; no code.

Think about what the single-centre dipole is made of: shift the atomic charges and atomic dipoles to the COM
(Notebook 1, Section 8). Which atomic terms end up in the molecular dipole?
""", label="Hint: what to do"),
md(r"""
> **Exercise 4.2 (Your turn).** Make the same rank decomposition at $f = 2$ for the **single-centre** model. In the cell
> below, use `interaction_by_rank` with the `"total"` models instead of `DM_METHOD`. Which total ranks are zero, and why?
"""),
code(r"""
# Your turn (Exercise 4.2): rank decomposition of the single-centre energy at f = 2
"""),
hint(r"""
**What to do.** Repeat the rank decomposition of the cell above (the part after the plot) with the single-centre models:
take the water dimer at $f = 2$, compute the energy for every pair of ranks $(l_1, l_2)$, and add up the terms with the
same total rank $l_1 + l_2$. Then look at which totals are zero.

**Useful objects.** `dimers["water"]` holds everything for the water dimer: `["models"]["total"]` is the pair of
single-centre models (A, B), and `["sapt"]["shift_bohr"]` the shift of B at each scan point. `scan_index(system, 2.0)` is
the index of the scan point $f = 2$. `interaction_by_rank(model_A, model_B)` returns the energy as a matrix
`[l1, l2]` (hartree).
""", label="Hint: what to do"),
hint(r"""
```python
system = dimers["water"]
model_A, model_B = system["models"]["total"]                           # single-centre models
shift = system["sapt"]["shift_bohr"][scan_index(system, 2.0)]
energy_by_rank = interaction_by_rank(model_A, model_B.translate(shift)) * KJ
for rank_sum in range(2 * LMAX + 1):
    terms = [energy_by_rank[l1, rank_sum - l1] for l1 in range(LMAX + 1) if 0 <= rank_sum - l1 <= LMAX]
    print(f"l1 + l2 = {rank_sum}: {sum(terms):+9.4f} kJ/mol")
```
""", label="Hint: code"),
hint(r"""
The single-centre and distributed expansions share out the same long-range energy differently among the ranks. For
neutral molecules the single-centre series starts at dipole–dipole; the distributed series starts with large
charge–charge terms that the higher terms then correct. Far apart, both reach the same total.
""", label="Analysis (open after you have tried the exercise)")]

# =============================================================================
cells += [md(r"""
## 5. The main comparison

**What:** the multipole energy along the whole scan for SC models ($L = 2, 4$) and DM models ($L = 0, 2, 4$),
together with SAPT(DFT); below each, the error $U_{\rm mult} - E^{(1)}_{\rm elst}$.

**Why:** this is the central question of the notebook: how close to $E^{(1)}_{\rm elst}$ can a multipole model get,
and where does it fail? Watch three things: how the error changes with $R$, with rank, and between SC and DM.
"""),
code(r"""
fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
for col, name in enumerate(["water", "formamide"]):
    system = dimers[name]
    f_values = system["f"]
    ax, ax_error = axes[0, col], axes[1, col]              # energies (top) and errors (bottom)
    ax.plot(f_values, system["E1"] * KJ, "k-", lw=2.5, label="SAPT(DFT)")
    for L, line_style in zip([2, 4], [":", "--"]):            # single-centre models in blue
        U = scan_energy(system, "total", lmax=L)
        ax.plot(f_values, U * KJ, "C0" + line_style, label=f"SC, L={L}")
        ax_error.plot(f_values, (U - system["E1"]) * KJ, "C0" + line_style, label=f"SC, L={L}")
    for L, line_style in zip([0, 2, 4], [":", "-.", "-"]):    # the distributed model DM, in its own colour
        U = scan_energy(system, DM_METHOD, lmax=L)
        ax.plot(f_values, U * KJ, DM_STYLE[DM_METHOD][0] + line_style, label=f"DM ({DM_STYLE[DM_METHOD][1]}), L={L}")
        ax_error.plot(f_values, (U - system["E1"]) * KJ, DM_STYLE[DM_METHOD][0] + line_style, label=f"DM ({DM_STYLE[DM_METHOD][1]}), L={L}")
    for method in DM_METHODS:                               # the other distributed models at L = 4, thin lines
        if method == DM_METHOD:
            continue
        U = scan_energy(system, method)
        ax.plot(f_values, U * KJ, DM_STYLE[method][0] + "-", lw=1, label=f"DM ({DM_STYLE[method][1]}), L=4")
        ax_error.plot(f_values, (U - system["E1"]) * KJ, DM_STYLE[method][0] + "-", lw=1, label=f"DM ({DM_STYLE[method][1]}), L=4")
    ax.set(title=system["label"], ylabel=r"$E$ / kJ mol$^{-1}$", ylim=(1.3 * system["E1"].min() * KJ, 5))
    ax_error.axhline(0, color="k", lw=0.6)
    ax_error.set(xlabel=r"$f = R/R_{\rm eq}$", ylabel=r"$U_{\rm mult} - E^{(1)}_{\rm elst}$ / kJ mol$^{-1}$")
    ax_error.set_ylim(-0.5 * abs(system["E1"].min()) * KJ, 0.5 * abs(system["E1"].min()) * KJ)
axes[0, 0].legend(fontsize=8); plt.tight_layout(); plt.show()
"""),
md(r"""
**Analysis.** **Water:** beyond $f \approx 1.5$ every model agrees with SAPT(DFT). Closer in, every model is too weakly attractive,
and the error (lower panel) rises steeply. The distributed charges alone ($L = 0$) do surprisingly well, but they
overshoot slightly at long range. **Formamide:** the two single-centre curves bracket the reference, one too weak
($L = 2$) and one too strong ($L = 4$): a first sign that this series is not converging. The distributed models at
$L = 2$ and 4 agree with each other and approach SAPT(DFT) from above, with an error that grows rapidly at short range.
Section 7 identifies that error.
"""),
md(r"""
**What:** the same comparison as numbers, at the equilibrium geometry ($f = 1$), for every method.
**Why:** plots show trends; a table lets you compare methods and ranks quantitatively.
"""),
code(r"""
print("Energies at the S22 equilibrium geometry (f = 1), kJ/mol")
print(f"{'model':22s}" + "".join(f"{n:>13s}" for n in ("water", "formamide")))
rows = [("SAPT(DFT) E1elst", None, None)] + [(f"SC, L={L}", "total", L) for L in (1, 2, 4)] + \
       [(f"DM {method.upper()}, L={L}", method, L) for method in METHODS for L in (0, 4)]
for label, kind, L in rows:
    line = f"{label:22s}"
    for name in ("water", "formamide"):
        system = dimers[name]
        i = scan_index(system, 1.0)
        if kind is None:
            energy = system["E1"][i]
        else:
            model_A, model_B = system["models"][kind]
            energy = interaction_energy(model_A, model_B.translate(system["sapt"]["shift_bohr"][i]), lmax=L)
        line += f"{energy * KJ:13.3f}"
    print(line)
"""),
md(r"""
**Analysis.** For water every distributed model gives $-25.7 \pm 0.1$ kJ/mol at $L = 4$, about 8 kJ/mol less attractive than
SAPT(DFT). The methods agree to 0.1 kJ/mol at $L = 4$ even though their charges alone ($L = 0$) differ by 2.3 kJ/mol:
what one method puts in the charges, another puts in the higher moments. For formamide the distributed models again
agree with one another ($-78.3$ to $-78.9$) and miss about 28 kJ/mol. The single-centre column behaves differently, and
the next part looks at it closely.
"""),
md(r"""
### A false alley: is the single-centre model better for formamide?

Look at the formamide column. The single-centre model with $L = 4$ gives $-123.7$ kJ/mol, 17 kJ/mol from SAPT(DFT)
($-106.5$). The distributed models with $L = 4$ give $-78.3$ (MBIS) and $-78.5$ (L-ISA), 28 kJ/mol away. On this evidence the simple
single-centre model wins, and perhaps a few more ranks would make it excellent.

> **Predict (before you run the next cells).** If we add ranks 5, 6, …, 12 to the single-centre model of formamide,
> will its energy at $f = 1$ (a) approach SAPT(DFT), (b) approach the distributed value, or (c) do something else?
"""),
code(r"""
my_prediction = None        # "a", "b" or "c"
"""),
md(r"""
**What:** Psi4 gave us molecular moments only up to rank 4. To continue the series we re-expand the distributed MBIS
model about each COM, to rank 12: `model.extend(12).total(com, 12)` places every atomic multipole at the COM using the
exact shift formula. Up to rank 4 this reproduces the Psi4 moments (the sum rule of Notebook 1); beyond rank 4 it gives
the molecular moments implied by the distributed model. `interaction_by_rank` returns the energy split into
$(l_1, l_2)$ blocks, and the partial sums over $l_1, l_2 \le L$ give the single-centre energy for each $L$.

**Why:** this is the cheapest way to see what the higher ranks of the single-centre series do.
"""),
code(r"""
SC_RANK_MAX = 12
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, name in zip(axes, ["water", "formamide"]):
    system = dimers[name]
    i = scan_index(system, 1.0); shift = system["sapt"]["shift_bohr"][i]
    dm_A, dm_B = system["models"][DM_METHOD]
    com_A, com_B = system["models"]["total"][0].positions[0], system["models"]["total"][1].positions[0]   # the COMs
    energy_by_rank = interaction_by_rank(dm_A.extend(SC_RANK_MAX).total(com_A, SC_RANK_MAX), dm_B.extend(SC_RANK_MAX).total(com_B, SC_RANK_MAX).translate(shift), lmax=SC_RANK_MAX)
    U_sc = np.array([energy_by_rank[:L + 1, :L + 1].sum() for L in range(SC_RANK_MAX + 1)]) * KJ
    print(f"{name:9s} SC energy, L = 0..{SC_RANK_MAX}: " + " ".join(f"{u:7.1f}" for u in U_sc))
    ax.plot(range(SC_RANK_MAX + 1), U_sc, "C0o-", label="single centre, rank $L$")
    ax.axhline(system["E1"][i] * KJ, color="k", lw=2, label="SAPT(DFT)")
    ax.axhline(interaction_energy(dm_A, dm_B.translate(shift)) * KJ, color="C3", ls="--", label="DM (MBIS), L = 4")
    lisa_A, lisa_B = system["models"]["lisa"]
    ax.axhline(interaction_energy(lisa_A, lisa_B.translate(shift)) * KJ, color="C4", ls=":", label="DM (L-ISA), L = 4")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set(xlabel="single-centre rank L", ylabel=r"$E$ / kJ mol$^{-1}$", title=f"{system['label']}, f = 1")
axes[0].legend(fontsize=8); plt.tight_layout(); plt.show()
"""),
md(r"""
**The puzzle.** For formamide it gets more tempting before it gets worse: at $L = 5$ the single-centre energy is
$-105.6$ kJ/mol, within 1 kJ/mol of SAPT(DFT). Then it jumps to $-49.1$ ($L = 6$), $-165.2$ ($L = 7$), and on to
$+191$ ($L = 11$) and $-388$ kJ/mol ($L = 12$). For water, by contrast, the series settles on the distributed value,
$-25.7$ kJ/mol, and stays there. Not one of the formamide values can be trusted, including the ones that happened to
agree with SAPT(DFT). How can adding *more* information make a model worse?

Section 6 shows what is going on. (Hint: you have met it in the point-charge notebook.)
"""),
md(r"""
> **Exercise 5.1.** At $f = 1$, which is better: the single-centre model with $L = 4$, or the distributed model with
> only atomic charges ($L = 0$)? Is the answer the same for water and formamide?
"""),
hint(r"""
**What to do.** Read the table above; no new code is needed.

Compare each with the SAPT(DFT) value in the first row. For formamide, look also at how the SC energy changes from
$L = 2$ to $L = 4$, and keep that in mind for Section 6.
""", label="Hint: what to do"),
md(r"""
> **Exercise 5.2.** How much do the four partitioning methods differ at $L = 4$? And at $L = 0$? What does that tell you
> about the method dependence of the atomic moments?
"""),
hint(r"""
**What to do.** Read the table above; no new code is needed.

Read the spread (largest minus smallest) of the four DM values at $L=0$ and at $L=4$ for each dimer. Different methods
put different amounts of the molecular charge distribution into the charges and into the higher atomic moments.
""", label="Hint: what to do"),
md(r"""
> **Exercise 5.3 (Your turn).** Write your own function `charge_energy(model_A, model_B)` that computes the charge–charge energy
> $\sum_{a\in A}\sum_{b\in B} q_a q_b / r_{ab}$ from two `SiteMultipoles` objects with numpy (the charges are `model_A.Q[:, 0]`,
> the positions `model_A.positions`, in bohr). Check that it equals `interaction_energy(model_A, model_B, lmax=0)` for the MBIS water dimer at $f = 1$.
"""),
code(r"""
# Your turn (Exercise 5.3)
def charge_energy(model_A, model_B):
    ...

"""),
hint(r"""
**What to do.** Inside the function: (1) take the charges of the two models; (2) compute the distance between every site
of A and every site of B, as a matrix; (3) add up $q_a q_b / r_{ab}$ over all pairs. Then test it on the MBIS water dimer
at $f = 1$: move B to the scan geometry first, and compare with `interaction_energy(model_A, B_shifted, lmax=0)`.

**Useful objects.** `model.Q[:, 0]` are the charges and `model.positions` the sites (bohr). Broadcasting gives all pairs
at once: `positions_B[None, :, :] - positions_A[:, None, :]` has shape (sites of A, sites of B, 3).
`dimers["water"]["models"]["mbis"]` is the pair of models, and `model_B.translate(shift)` moves B.
""", label="Hint: what to do"),
hint(r"""
```python
def charge_energy(model_A, model_B):
    charges_A, charges_B = model_A.Q[:, 0], model_B.Q[:, 0]
    r_ab = np.linalg.norm(model_B.positions[None, :, :] - model_A.positions[:, None, :], axis=2)   # r_ab[a, b]
    return float(np.sum(charges_A[:, None] * charges_B[None, :] / r_ab))

system = dimers["water"]
model_A, model_B = system["models"]["mbis"]
B_shifted = model_B.translate(system["sapt"]["shift_bohr"][scan_index(system, 1.0)])
print(charge_energy(model_A, B_shifted) * KJ, interaction_energy(model_A, B_shifted, lmax=0) * KJ)
```
""", label="Hint: code"),
hint(r"""
Writing the charge–charge sum yourself shows what $L = 0$ means: a double loop over the sites with $q_aq_b/R_{ab}$, nothing
more. Every higher term has the same structure, with the interaction function $T$ in place of $1/R$.
""", label="Analysis (open after you have tried the exercise)"),
md(r"""
> **Exercise 5.4 (Your turn).** Recompute the water and formamide energies at $f = 1$ with the other truncation scheme,
> `truncation="total", L=5` (all terms up to $R^{-6}$), and compare with the default (`per_site`, $L = 4$).
"""),
code(r"""
# Your turn (Exercise 5.4)
"""),
hint(r"""
**What to do.** For each of the two dimers at $f = 1$, compute the distributed energy twice: with the default truncation
(rank $L = 4$ on every site) and with `truncation="total", L=5` (every term with $l_1 + l_2 \le 5$). Compare the two.

**Useful objects.** `interaction_energy(model_A, B_shifted, truncation="total", L=5)` uses the other truncation. The
models hold moments up to rank 4, so with `truncation="total"` the terms kept are those with $l_1, l_2 \le 4$ and
$l_1 + l_2 \le 5$. The pair of models is `dimers[name]["models"][DM_METHOD]`.
""", label="Hint: what to do"),
hint(r"""
```python
for name in ("water", "formamide"):
    system = dimers[name]
    model_A, model_B = system["models"][DM_METHOD]
    B_shifted = model_B.translate(system["sapt"]["shift_bohr"][scan_index(system, 1.0)])
    print(name, interaction_energy(model_A, B_shifted) * KJ,
          interaction_energy(model_A, B_shifted, truncation="total", L=5) * KJ)
```
""", label="Hint: code"),
hint(r"""
When an expansion has converged, the way it is truncated hardly matters. When it has not, the truncation scheme
changes the answer, which is itself a warning sign.
""", label="Analysis (open after you have tried the exercise)"),
md(r"""
### Convergence with rank at fixed separation

**What:** at fixed geometries, add ranks one at a time and plot the relative error.
**Why:** a convergent series settles down as $L$ grows; a divergent (asymptotic) series first improves and then gets
worse. This tells us whether adding ranks can ever fix the remaining error.
"""),
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, name in zip(axes, ["water", "formamide"]):
    system = dimers[name]
    for f_value, colour in zip([0.9, 1.0, 1.5], ["C3", "C1", "C0"]):
        i = scan_index(system, f_value)
        shift = system["sapt"]["shift_bohr"][i]
        def relative_error(kind):
            model_A, model_B = system["models"][kind]
            U = [interaction_energy(model_A, model_B.translate(shift), lmax=L) for L in range(LMAX + 1)]
            return (np.array(U) - system["E1"][i]) / abs(system["E1"][i])
        ax.plot(range(LMAX + 1), relative_error("total"), colour + "s--", mfc="none", label=f"SC, f={f_value}")
        ax.plot(range(LMAX + 1), relative_error("mbis"), colour + "o-", label=f"DM MBIS, f={f_value}")
        ax.plot(range(LMAX + 1), relative_error("lisa"), colour + "^:", label=f"DM L-ISA, f={f_value}")
    ax.axhline(0, color="k", lw=0.6)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))       # ranks are integers
    ax.set(xlabel="rank L", ylabel=r"$(U_L - E^{(1)}_{\rm elst})/|E^{(1)}_{\rm elst}|$", title=system["label"], ylim=(-1.0, 1.0))
axes[1].legend(fontsize=7, ncol=2); plt.tight_layout(); plt.show()
"""),
md(r"""
**Analysis.** Both distributed models converge quickly with rank, and to nearly the same value, but **not to zero error** at short
range: they converge to the wrong answer. That remaining difference cannot be fixed by more ranks. It is the penetration energy (Section 7).

**Which atom pairs matter?** **What:** the distributed energy of the water dimer at equilibrium split into site pairs.
**Why:** it shows that the total is a small difference of large site–site terms, which is why the *atomic* moments must be accurate.
"""),
code(r"""
system = dimers["water"]
i = scan_index(system, 1.0)
model_A, model_B = system["models"][DM_METHOD]
energy_by_site_pair = interaction_by_site_pair(model_A, model_B.translate(system["sapt"]["shift_bohr"][i])) * KJ     # P[a, b] in kJ/mol
print("MBIS, L = 4, kJ/mol      " + "".join(f"{'B:' + label_B:>10s}" for label_B in model_B.labels))
for label_A, row in zip(model_A.labels, energy_by_site_pair):
    print(f"{'A:' + label_A:24s} " + "".join(f"{value:10.3f}" for value in row))
print(f"sum = {energy_by_site_pair.sum():.3f} kJ/mol")
"""),
md(r"""
**Analysis.** The site-pair terms are large and of both signs: $+367$ kJ/mol between the two oxygens, about $-150$ to $-270$ between O
and H, and $+68$ to $+110$ between hydrogens. The total, $-25.7$ kJ/mol, is a small remainder of large cancelling
contributions. This is why the total converges well while individual pair terms depend strongly on the partitioning:
moving charge between atoms changes many pairs, in compensating ways.
""")]

# =============================================================================
cells += [md(r"""
## 6. When the single-centre expansion breaks down

This section resolves the false alley at the end of Section 5. In the point-charge notebook you saw that a multipole
expansion about one centre converges only outside the sphere that encloses all the charges. Here is the same lesson
for a real molecule, and it is dramatic.

**What:** take the distributed MBIS model of each monomer, which is a set of point multipoles at the atoms, and
re-expand it about the molecule's COM up to a high rank, $L = 12$ (`model.extend(12).total(com, 12)`). Then compute
the single-centre interaction energy for $L = 0, 1, \dots, 12$ and compare it with the distributed energy of the
*same* model.

**Why:** the single-centre expansion of this model is exact as $L \to \infty$ *if* it converges. Comparing with the
distributed energy of the same model isolates the convergence question: there is no penetration and no
partitioning error here, only the mathematics of the expansion. The series converges if the spheres enclosing the
sites of A and B, with radii $r_A$ and $r_B$ about their COMs, do not overlap, that is if $R > r_A + r_B$.
"""),
code(r"""
SC_RANK_MAX = 12                                              # highest single-centre rank to try
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
for ax, name in zip(axes, ["formamide", "water"]):
    system = dimers[name]
    dm_A, dm_B = system["models"][DM_METHOD]                       # distributed models (sites at the atoms)
    com_A, com_B = system["models"]["total"][0].positions[0], system["models"]["total"][1].positions[0]   # the COMs
    radius_A = np.linalg.norm(dm_A.positions - com_A, axis=1).max()   # radius of the sphere enclosing A's sites
    radius_B = np.linalg.norm(dm_B.positions - com_B, axis=1).max()
    sc_A = dm_A.extend(SC_RANK_MAX).total(com_A, SC_RANK_MAX)              # re-expand the distributed model about the COM
    sc_B = dm_B.extend(SC_RANK_MAX).total(com_B, SC_RANK_MAX)
    print(f"{name}: r_A + r_B = {(radius_A + radius_B) * BOHR_TO_ANGSTROM:.2f} A")
    for f_value in (0.8, 1.0, 1.2, 1.5, 2.0):
        i = scan_index(system, f_value)
        shift = system["sapt"]["shift_bohr"][i]
        U_dm = interaction_energy(dm_A, dm_B.translate(shift))                  # the "exact" energy of this model
        energy_by_rank = interaction_by_rank(sc_A, sc_B.translate(shift), lmax=SC_RANK_MAX)       # E[l1, l2]: compute once ...
        U_sc = np.array([energy_by_rank[:L + 1, :L + 1].sum() for L in range(SC_RANK_MAX + 1)])   # ... then partial sums for each L
        R_scan = system["R"][i]
        convergence = "converges" if R_scan > radius_A + radius_B else "diverges"
        ax.semilogy(range(SC_RANK_MAX + 1), np.abs(U_sc - U_dm) * KJ + 1e-6, "o-", ms=4,
                    label=f"f={f_value}: R = {R_scan * BOHR_TO_ANGSTROM:.2f} Å ({convergence})")
        if f_value in (0.8, 1.0, 1.5):
            print(f"  f = {f_value}: U_DM = {U_dm * KJ:8.1f};  U_SC(L = 4, 8, 12) = "
                  + ", ".join(f"{U_sc[L] * KJ:9.1f}" for L in (4, 8, 12)) + "  kJ/mol")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set(xlabel="single-centre rank L", title=f"{system['label']}:  $r_A + r_B$ = {(radius_A + radius_B) * BOHR_TO_ANGSTROM:.2f} Å")
    ax.legend(fontsize=8)
axes[0].set_ylabel(r"$|U_{\rm SC}(L) - U_{\rm DM}|$ / kJ mol$^{-1}$")
plt.tight_layout(); plt.show()
"""),
md(r"""
**Analysis.** For formamide the atoms lie up to 2 Å from the COM, so $r_A + r_B \approx 4$ Å, larger than the equilibrium COM–COM
distance of 3.2 Å. Near equilibrium the single-centre series **diverges**: adding ranks makes it worse, without limit
(hundreds or thousands of kJ/mol at $L = 12$). Beyond $R \approx 4$ Å it converges, to the distributed result. The
distributed expansion is not affected, because its "spheres" are atomic in size.

Close to the boundary, convergence is slow: the error falls roughly like $\left((r_A + r_B)/R\right)^L$, with
odd–even oscillations. For water at $f = 0.8$ the ratio is $1.84/2.52 = 0.73$, so even $L = 12$ leaves an error of
a few tenths of a kJ/mol. The same ratio governed the point charges of Section 2 and of the point-charge notebook.

**The way out of the false alley.** The single-centre $L = 4$ and $L = 5$ energies for formamide in Section 5
landed near SAPT(DFT) by accident: they are partial sums of a divergent series, which wander over a wide range of
values as $L$ grows. For water the series converges (Exercise 6.1), and it converges to the *distributed* value, not
to SAPT(DFT): even a convergent multipole series misses something at this distance (Section 7). Two lessons:
agreement with a reference is not evidence that a model is right, and a series must be tested for convergence by
adding terms.

> **Exercise 6.1.** Why does the single-centre series converge for water at all the separations shown, even at
> $f = 0.8$? What would happen for a larger molecule, for example benzene?
"""),
hint(r"""
**What to do.** A short estimate with pencil and paper, using the numbers printed above.

Compare $R$ at $f = 0.8$ with $r_A + r_B$ for water, printed above. For benzene, estimate the distance of the H atoms
from the ring centre (C–C 1.39 Å, C–H 1.09 Å), and compare $2r$ with typical intermolecular distances (3.5–5 Å).
""", label="Hint: what to do"),
md(r"""
> **Exercise 6.2 (Your turn).** Repeat the analysis with a different partitioning method (for example `"gisa"`), or with
> $L$ up to 16. Does the divergence depend on the method? Why or why not?
"""),
code(r"""
# Your turn (Exercise 6.2)
"""),
hint(r"""
**What to do.** Copy the cell above into the cell below and run it with another distributed model (and, if you like, a
higher maximum rank). Then ask whether the *convergence criterion* $R > r_A + r_B$ depends on the method.

**Useful objects.** In the copied cell, the distributed model is chosen by `DM_METHOD` (in
`system["models"][DM_METHOD]`) and the highest single-centre rank by `SC_RANK_MAX`. Set them at the top of the copied
cell, e.g. `DM_METHOD = "gisa"` (remember to set it back afterwards: other cells use it too).
""", label="Hint: what to do"),
hint(r"""
At the top of the copied cell:

```python
DM_METHOD = "gisa"          # any of METHODS
SC_RANK_MAX = 16
```
""", label="Hint: code"),
hint(r"""
Whether the expansion converges is decided by the positions of the sites, not by the partitioning method. The method
changes the size of the terms, not the radius of convergence.
""", label="Analysis (open after you have tried the exercise)")]

# =============================================================================
cells += [md(r"""
## 7. The penetration energy

### A false alley: two neon atoms

A neon atom is closed-shell, spherical and neutral, so every one of its multipole moments is zero. Any multipole
model, at any rank, gives $U_{\rm mult} = 0$ for two neon atoms.

> **Predict.** What is the electrostatic energy $E^{(1)}_{\rm elst}$ of two neon atoms at their equilibrium distance
> (3.09 Å)? Zero? Attractive? Repulsive? And at shorter distance?
"""),
code(r"""
my_prediction = None        # "zero", "attractive" or "repulsive"
"""),
md(r"""
**What:** the stored neon moments, and the SAPT(DFT) $E^{(1)}_{\rm elst}$ along the Ne$_2$ scan. **Why:** check both
halves of the argument: are the moments really zero, and is the energy?
"""),
code(r"""
system = dimers["neon"]
model_A, model_B = system["models"]["mbis"]                       # only MBIS is stored for neon (any partitioning of an atom is the atom)
print(f"largest |Q_lk| of the Ne atom (MBIS, l <= 4): {np.abs(model_A.Q).max():.1e} e a0^l")
print(" f      R/Å     E1elst (SAPT(DFT)) / kJ/mol     U_mult (L = 4) / kJ/mol")
for f_value in (0.8, 0.9, 1.0, 1.2, 1.5):
    i = scan_index(system, f_value)
    U = interaction_energy(model_A, model_B.translate(system["sapt"]["shift_bohr"][i]))
    print(f"{f_value:4.2f}  {system['R'][i] * BOHR_TO_ANGSTROM:6.3f}   {system['E1'][i] * KJ:14.4f}               {U * KJ:12.1e}")
"""),
md(r"""
**The puzzle.** The moments are zero (to the precision of the integration grid), but the electrostatic energy is not:
$-0.12$ kJ/mol at equilibrium, attractive, and growing about fourfold for every 0.3 Å closer. Where does an
electrostatic energy come from when there are no multipoles?

**The way out (Gauss's law).** Outside a spherical charge distribution, the potential is that of a point charge at its
centre. A neon atom has total charge zero, so its potential would be exactly zero *outside* its electron cloud. But
the cloud has no edge. At a distance $r$ from nucleus B, only the electrons inside radius $r$ screen the nucleus, so
the potential of a neutral atom is **positive everywhere**, and grows as one gets closer to the nucleus. Write the
energy of A in the potential $V_B$ of B as
$$E^{(1)}_{\rm elst} = Z_A V_B(\mathbf R_A) - \int \rho^e_A(\mathbf r)\, V_B(\mathbf r)\, d^3 r .$$
The first term (A's nucleus) is repulsive, the second (A's electrons) attractive. When the clouds overlap, A's
electrons reach into the region near B's nucleus where $V_B$ is large, while A's nucleus is still far away. The
electron term wins, and the energy is attractive. This is the **penetration energy**: a multipole model cannot
describe it, because the multipole expansion assumes that the charge distributions do not overlap.

### A second false alley: "so two neutral atoms always attract"

The argument seems general: overlap brings electrons near an incompletely screened nucleus, so the electrostatic
energy of two neutral, spherical atoms should always be attractive. (We believed this ourselves while writing this
tutorial.)

> **Predict.** Two ground-state hydrogen atoms: is $E^{(1)}_{\rm elst}$ attractive at every distance?

For hydrogen atoms everything can be done exactly. The potential of an H atom (nucleus plus 1s electron) is
$V(r) = (1 + 1/r)\,e^{-2r}$, and the integral above gives
$$E^{(1)}_{\rm elst}(R) = e^{-2R}\left(\frac1R + \frac58 - \frac{3R}{4} - \frac{R^2}{6}\right)$$
(atomic units). **What:** plot it and find where it changes sign. **Why:** to test the "always attractive" claim on a
case with no numerical approximation at all.
"""),
code(r"""
from scipy.optimize import brentq
def E1_HH(R):
    # exact first-order electrostatic energy of two ground-state H atoms (hartree; R in bohr)
    return np.exp(-2 * R) * (1 / R + 5 / 8 - 3 * R / 4 - R**2 / 6)

R_zero = brentq(E1_HH, 0.5, 3.0)                       # the zero crossing
R = np.linspace(0.4, 5.0, 400)
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(R, E1_HH(R) * KJ); ax.axhline(0, color="k", lw=0.6); ax.axvline(R_zero, color="C3", ls=":")
ax.set(xlabel="R / bohr", ylabel=r"$E^{(1)}_{\rm elst}$ / kJ mol$^{-1}$", ylim=(-60, 80), title="two H atoms")
plt.show()
i_min = np.argmin(E1_HH(R))
print(f"E1elst changes sign at R = {R_zero:.3f} bohr = {R_zero * BOHR_TO_ANGSTROM:.3f} Å; "
      f"most attractive: {E1_HH(R[i_min]) * KJ:.1f} kJ/mol at R = {R[i_min]:.2f} bohr")
"""),
md(r"""
**The puzzle.** Attractive at large $R$, as for neon, but **repulsive** inside $R = 1.38$ bohr (0.73 Å), and strongly
so as $R \to 0$.

**The way out.** Go back to the two terms. The nuclear term $Z_A V_B(R)$ behaves like $1/R$ as $R \to 0$: the nuclei
see each other almost unscreened. The electron term stays finite, because A's electrons are spread over a cloud and
only a small fraction of them are close to B's nucleus. So at very short distance the nuclear repulsion always wins;
at intermediate distance, where the clouds overlap but the nuclei are far apart, the electron attraction wins. "Always
attractive" was true only in the range we had looked at. At the separations of molecules in contact, the nuclei are
far enough apart that the attractive regime applies, which is why the penetration energies below are negative.

### Size and range of the penetration energy

**What:** $E_{\rm pen} = E^{(1)}_{\rm elst} - U^{\rm DM}_{L=4}$ for all three dimers, on a logarithmic scale against
$R$, with a straight-line (exponential) fit over $1 \le f \le 1.75$.

**Why:** the distributed model has converged with rank at these distances, so what remains is not a truncation error
but a physical effect the multipole model cannot describe. Its sign, size and range tell us what it is. A straight line
on a semilogarithmic plot means exponential decay, $E_{\rm pen} \propto e^{-\beta R}$.
"""),
code(r"""
grac_cache = load_grac_cache(ROOT / "data/reference/grac_shifts.json")
def ionisation_potential(molecule):
    # the Delta-SCF ionisation potential stored with the GRAC shift (hartree)
    for entry in grac_cache.values():
        if entry["molecule"] == molecule and entry["basis"].lower() == BASIS.lower():
            return entry["IP"]
    return np.nan

fig, ax = plt.subplots(figsize=(7.5, 4.5))
fits = {}
for name in ("water", "formamide", "neon"):
    system = dimers[name]
    R = system["R"]
    for method, marker in (("mbis", "o"), ("lisa", "^")):
        if method not in system["models"]:                # neon: one atom, MBIS only (every partitioning is the atom)
            continue
        E_pen = system["E1"] - scan_energy(system, method)
        in_window = (system["f"] >= 1.0) & (system["f"] <= 1.75) & (np.abs(E_pen) > 1e-7)      # fitting window
        slope, intercept = np.polyfit(R[in_window], np.log(np.abs(E_pen[in_window])), 1)          # ln|E_pen| = icpt + slope * R
        fits[name, method] = -slope
        if method == "mbis":
            line = ax.semilogy(R * BOHR_TO_ANGSTROM, np.abs(E_pen) * KJ, marker, label=system["label"])[0]
            ax.semilogy(R[in_window] * BOHR_TO_ANGSTROM, np.exp(intercept + slope * R[in_window]) * KJ, "-", color=line.get_color(), lw=1)
        else:
            ax.semilogy(R * BOHR_TO_ANGSTROM, np.abs(E_pen) * KJ, marker, mfc="none", color=line.get_color(), ms=7)
ax.set(xlabel="R / Å", ylabel=r"$|E_{\rm pen}|$ / kJ mol$^{-1}$",
       title=r"penetration energy $E^{(1)}_{\rm elst} - U^{\rm DM}_{L=4}$ (filled: MBIS; open: L-ISA)")
ax.legend(); plt.show()

for (name, method), beta in fits.items():
    system = dimers[name]
    I = ionisation_potential(system["A"])
    i = scan_index(system, 1.0)
    E_pen = (system["E1"] - scan_energy(system, method))[i]
    print(f"{name:9s} {method:4s}: E_pen(R_eq) = {E_pen * KJ:8.3f} kJ/mol ({100 * E_pen / system['E1'][i]:5.1f}% of E1elst);"
          f"  fitted beta = {beta:.2f} bohr^-1;  2*sqrt(2I) = {2 * np.sqrt(2 * I):.2f} bohr^-1")
"""),
md(r"""
**Analysis.**

* **Sign.** $E_{\rm pen}$ is *negative*: the true electrostatic interaction is **more attractive** than the multipole
  model predicts.
* **Range.** It decays exponentially, roughly like the overlap of the two electron densities, which decay as
  $e^{-2\sqrt{2I}\,r}$. No power series in $1/R$ can represent an exponential, so no multipole expansion captures it. The
  fitted $\beta$ are *smaller* than $2\sqrt{2I}$, by about 10% for the molecules and 3% for neon: an overlap of two
  exponential tails carries a polynomial prefactor ($\sim(1 + aR + \dots)e^{-aR}$), which flattens the apparent slope,
  and a Gaussian basis set does not reproduce the true asymptotic tail exactly (Exercise 7.3).
* **Size.** At equilibrium it is about a quarter of $E^{(1)}_{\rm elst}$ for the hydrogen-bonded dimers.
* **Neon.** $U_{\rm mult} = 0$ at every rank, so *all* of $E^{(1)}_{\rm elst}$ is penetration (the first false alley above).
* **Noise floor.** Beyond about 5 Å the points level off: numerical noise for water and neon (about $10^{-4}$ kJ/mol); for
  formamide also the neglected ranks $l > 4$ and the small difference between SAPT's dimer-basis monomer densities and
  our monomer-basis ones.

**Physical picture.** The neon argument above applies bond by bond to water and formamide: where the electron
clouds overlap, electrons of one molecule meet incompletely screened nuclei of the other. Models used in simulations add a damped
"charge-penetration" term to the multipole electrostatics for this reason [10–12].

> **Exercise 7.1 (Your turn).** Compute $E_{\rm pen}$ at $f = 0.9$, $1.0$ and $1.2$ for **all four** partitioning methods,
> for water and formamide, and print a table. Is the penetration energy a property of the molecules or of the model?
"""),
code(r"""
# Your turn (Exercise 7.1)
"""),
hint(r"""
**What to do.** For water and formamide, for each of the four partitioning methods and for $f$ = 0.9, 1.0 and 1.2,
compute $E_{\rm pen} = E^{(1)}_{\rm elst} - U_4$ and print one row per method. Then compare the rows.

**Useful objects.** `METHODS` lists the methods. For a dimer, `system = dimers[name]`: `system["E1"][i]` is
$E^{(1)}_{\rm elst}$ at scan point `i` (hartree), `system["models"][method]` the pair of models,
`system["sapt"]["shift_bohr"][i]` the shift of B, and `scan_index(system, f)` the index of the point nearest $f$.
""", label="Hint: what to do"),
hint(r"""
```python
for name in ("water", "formamide"):
    system = dimers[name]
    for f in (0.9, 1.0, 1.2):
        i = scan_index(system, f)
        shift = system["sapt"]["shift_bohr"][i]
        row = []
        for method in METHODS:
            model_A, model_B = system["models"][method]
            row.append((system["E1"][i] - interaction_energy(model_A, model_B.translate(shift))) * KJ)
        print(name, f, {method: round(float(e), 2) for method, e in zip(METHODS, row)})
```
""", label="Hint: code"),
hint(r"""
The penetration energy is defined relative to a model, so its value depends a little on the partitioning. Its size,
about a quarter of $E^{(1)}_{\rm elst}$ at equilibrium, its sign and its exponential decay are properties of the
molecules, and every method agrees on them.
""", label="Analysis (open after you have tried the exercise)"),
md(r"""
> **Exercise 7.2 (Your turn).** Check the H–H formula numerically, from the two terms of
> $E^{(1)}_{\rm elst} = Z_A V_B(R) - \int \rho^e_A V_B$, with $\rho^e_A(r) = e^{-2r}/\pi$ and $V_B(r) = (1 + 1/r)e^{-2r}$.
> Use spherical coordinates about nucleus **B**: $d^3r = 2\pi d^2\, dd\, d(\cos\theta)$, where $d$ is the distance from B,
> and the distance from A is $r_A = \sqrt{d^2 + R^2 - 2dR\cos\theta}$. Plot the two terms separately against $R$:
> which one wins where? (Why centre the coordinates on B rather than on A? Try both.)
"""),
code(r"""
# Your turn (Exercise 7.2)
"""),
hint(r"""
**What to do.** Do the volume integral numerically on a 2D grid in $(d, \cos\theta)$ about nucleus B (the integral over
the azimuth gives $2\pi$). For each separation $R$: (1) compute the distance $r_A$ of every grid point from nucleus A;
(2) evaluate the integrand $\rho^e_A(r_A)\,V_B(d)\,2\pi d^2$; (3) integrate over $\cos\theta$ and then over $d$ with the
trapezoidal rule. The electron term is minus this integral; the nuclear term is $Z_A V_B(R) = V_B(R)$. Plot both and their
sum, and compare the sum with `E1_HH(R)`. Then try the grid centred on A.

**Useful objects.** `np.meshgrid(d, cos_theta, indexing="ij")` makes the 2D grids. `np.trapezoid(y, x, axis=...)`
integrates along one axis (`np.trapz` in older numpy). `E1_HH(R)` is the exact formula (hartree). $V_B$ has a $1/d$
singularity at nucleus B; the factor $d^2$ of the volume element cancels it only if the coordinates are centred on B.
""", label="Hint: what to do"),
hint(r"""
```python
def V_H(d):
    return (1 + 1 / d) * np.exp(-2 * d)

trapezoid = getattr(np, "trapezoid", None) or np.trapz
d = np.linspace(1e-6, 15, 3000)                  # distance from nucleus B, bohr
cos_theta = np.linspace(-1, 1, 801)
d_grid, cos_grid = np.meshgrid(d, cos_theta, indexing="ij")
separations = np.linspace(0.5, 4, 15)
nuclear_term, electron_term = [], []
for R in separations:
    r_A = np.sqrt(d_grid**2 + R**2 - 2 * d_grid * R * cos_grid)          # distance from nucleus A
    integrand = (np.exp(-2 * r_A) / np.pi) * V_H(d_grid) * 2 * np.pi * d_grid**2
    nuclear_term.append(V_H(R))
    electron_term.append(-trapezoid(trapezoid(integrand, cos_theta, axis=1), d))
total = np.array(nuclear_term) + np.array(electron_term)
print("largest difference from the formula:", np.max(np.abs(total - E1_HH(separations))), "hartree")
```
""", label="Hint: code"),
hint(r"""
For two hydrogen atoms the multipole energy is zero at every distance, so $E^{(1)}_{\rm elst}$ is all penetration. The
nuclear term wins at very short range and the electron term at intermediate range. Numerically, the choice of
coordinates (centring on the singularity) decides the accuracy.
""", label="Analysis (open after you have tried the exercise)"),
md(r"""
> **Exercise 7.3.** Repeat the fit with the smaller basis set: set `BASIS = "aug-cc-pvdz"` in the set-up cell and rerun.
> How does $\beta$ change for each dimer? Why does the basis set matter most for neon?
"""),
hint(r"""
**What to do.** Change `BASIS` in the set-up cell, rerun the notebook down to the fit, and compare the printed $\beta$ values with those for aug-cc-pVTZ.

Diffuse basis functions control the density tail, and the penetration energy at long range samples the tails only.
""", label="Hint: what to do")]

# =============================================================================
cells += [md(r"""
## 8. Summary

**What:** a four-panel summary for the water dimer. **Why:** one figure that collects the main messages.
"""),
code(r"""
system = dimers["water"]
fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
f_values = system["f"]
U4_by_method = {method: scan_energy(system, method) for method in DM_METHODS}; U4_single_centre = scan_energy(system, "total")
ax = axes[0, 0]
ax.plot(f_values, system["E1"] * KJ, "k-", lw=2.5, label="SAPT(DFT)"); ax.plot(f_values, U4_single_centre * KJ, "C0--", label="SC, L=4")
for method in DM_METHODS:
    ax.plot(f_values, U4_by_method[method] * KJ, DM_STYLE[method][0] + "-", label=f"DM ({DM_STYLE[method][1]}), L=4")
ax.set(title="(a) energies", ylabel="kJ/mol"); ax.legend()
ax = axes[0, 1]
ax.plot(f_values, (U4_single_centre - system["E1"]) * KJ, "C0--", label="SC, L=4")
for method in DM_METHODS:
    ax.plot(f_values, (U4_by_method[method] - system["E1"]) * KJ, DM_STYLE[method][0] + "-", label=f"DM ({DM_STYLE[method][1]}), L=4")
ax.axhline(0, color="k", lw=0.6); ax.set(title=r"(b) $U - E^{(1)}_{\rm elst}$", ylabel="kJ/mol"); ax.legend()
ax = axes[1, 0]
i = scan_index(system, 1.0); shift = system["sapt"]["shift_bohr"][i]
for kind, colour, label in [("total", "C0", "SC")] + [(method, DM_STYLE[method][0], f"DM ({DM_STYLE[method][1]})") for method in DM_METHODS]:
    model_A, model_B = system["models"][kind]
    ax.plot(range(LMAX + 1), [interaction_energy(model_A, model_B.translate(shift), lmax=L) * KJ for L in range(LMAX + 1)], colour + "o-",
            label=label)
ax.axhline(system["E1"][i] * KJ, color="k", lw=2, label="SAPT(DFT)")
ax.xaxis.set_major_locator(MaxNLocator(integer=True))
ax.set(title="(c) rank convergence at f = 1", xlabel="rank L", ylabel="kJ/mol"); ax.legend()
ax = axes[1, 1]
for method in DM_METHODS:
    ax.semilogy(system["R"] * BOHR_TO_ANGSTROM, np.abs(system["E1"] - U4_by_method[method]) * KJ, DM_STYLE[method][0] + "o", mfc="none" if method == "lisa" else None,
                label=DM_STYLE[method][1])
ax.set(title=r"(d) $|E_{\rm pen}|$", xlabel="R / Å", ylabel="kJ/mol"); ax.legend()
for axis_ in axes[0]: axis_.set_xlabel(r"$f = R/R_{\rm eq}$")
plt.suptitle("Water dimer: what multipole models get right and wrong"); plt.tight_layout(); plt.show()
"""),
md(r"""
* **Right:** the long-range electrostatics, including its anisotropy, at very low cost. Distributed multipoles converge
  quickly with rank and remain valid at much shorter range than single-centre multipoles, whose expansion **diverges**
  once the molecules' enclosing spheres overlap (Section 6), already for a molecule the size of formamide.
* **Wrong:** the **penetration energy**, an attractive, exponentially decaying contribution that arises because real charge
  distributions overlap. It is invisible to any multipole expansion and is about a quarter of the electrostatic energy at
  equilibrium for hydrogen-bonded dimers.

Induction (from distributed polarisabilities) and dispersion are the subjects of later tutorials.

### Further exercises

1. The directory `data/xyz/s22/` contains 22 dimers. Choose one (e.g. the methane dimer, S22-8), compute its monomer moments
   with Notebook 1 and its SAPT(DFT) scan (see `data/xyz/s22/README.md`), and repeat this analysis. Is the methane dimer more
   like neon or more like water?
2. (Harder) Build a simple penetration model: give each atom a Slater-type electron density with the exponent of its outermost
   MBIS shell and the population that reproduces its charge, compute the overlap correction to the charge–charge energy, and
   compare with $E_{\rm pen}$ for water.
"""),
hint(r"""
1. Methane is non-polar: its first non-vanishing moment is the octupole. What does that make the leading multipole term,
   and how large will $U_{\rm mult}$ be compared with $E_{\rm pen}$?
2. Use the formula of Exercise 7.2 generalised to Slater densities with exponent $\zeta$: the potential of a nucleus $Z$ plus
   $N$ electrons in a $\zeta$-Slater cloud is $(Z-N)/r + N e^{-\zeta r}(1/r + \zeta/2)$. The MBIS shell parameters are in the
   horton-part object (`part.cache.load("propars")`, Notebook 1).
""", label="Hints for the further exercises")]

# =============================================================================
cells += [md(r"""
## 9. Advanced: MBIS or L-ISA? How quickly does each converge?

So far MBIS and L-ISA have given nearly the same answers at rank 4. But the reason for using distributed multipoles at
all is that a *few* ranks per atom should be enough, so the useful question is **how quickly** each model converges.
That is a property of the partitioning, and it is where the methods differ.

**Background.** Both are stockholder methods (Notebook 1, Section 6). **MBIS** [15] builds each pro-atom from a few
Slater functions, one per shell, with populations and exponents optimised: few parameters, robust, but a constrained
shape. **L-ISA** [14] expands each pro-atom in a larger basis of radial functions with linear coefficients; it is a
close approximation to the iterative stockholder analysis (**ISA** [16]), which places no constraint on the shape of the
spherical pro-atoms. The more flexible the pro-atom, the better the stockholder atom can follow the molecular
density, and the more nearly spherical (and compact in its multipole expansion) each atom is expected to be.

We compare three measures. None of them uses the SAPT(DFT) reference, because at short range the comparison with
$E^{(1)}_{\rm elst}$ mixes truncation error with penetration (Section 7); convergence is a property of the model alone.

**Measure 1: energy increments by total rank.** Group the terms of the interaction energy by $n = l_1 + l_2$; they
decay like $R^{-(n+1)}$. A well-converged model has small increments for large $n$.

**What:** $|\Delta U_n|$ for $n = 0 \dots 8$ at $f = 1.0$ and $f = 0.9$, for MBIS, L-ISA and ISA, from
`interaction_by_rank` (the $(l_1, l_2)$ blocks summed along each anti-diagonal). **Why:** this shows the convergence
term by term, rather than only through the partial sums.
"""),
code(r"""
COMPARED_METHODS = ["mbis", "lisa", "isa"]                              # ISA is the unconstrained reference for L-ISA
COMPARED_STYLE = {"mbis": ("C3", "o", "MBIS"), "lisa": ("C4", "^", "L-ISA"), "isa": ("C2", "s", "ISA")}
fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
for ax, name in zip(axes, ["water", "formamide"]):
    system = dimers[name]
    for f_value, line_style in ((1.0, "-"), (0.9, ":")):
        i = scan_index(system, f_value); shift = system["sapt"]["shift_bohr"][i]
        for method in COMPARED_METHODS:
            model_A, model_B = system["models"][method]
            energy_by_rank = interaction_by_rank(model_A, model_B.translate(shift)) * KJ                    # E[l1, l2], kJ/mol
            energy_by_rank_sum = [sum(energy_by_rank[l1, rank_sum - l1] for l1 in range(LMAX + 1) if 0 <= rank_sum - l1 <= LMAX) for rank_sum in range(2 * LMAX + 1)]
            colour, marker, label = COMPARED_STYLE[method]
            ax.semilogy(range(2 * LMAX + 1), np.abs(energy_by_rank_sum), colour + marker + line_style, mfc="none" if line_style == ":" else None,
                        label=f"{label}, f = {f_value}")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set(xlabel="$n = l_1 + l_2$", title=system["label"])
axes[0].set_ylabel(r"$|\Delta U_n|$ / kJ mol$^{-1}$"); axes[1].legend(fontsize=7, ncol=2)
plt.tight_layout(); plt.show()

print("Change in U from L = 3 to L = 4 (per site), kJ/mol: a direct measure of what rank 4 still adds")
for name in ("water", "formamide"):
    system = dimers[name]
    for f_value in (0.9, 1.0, 1.2):
        i = scan_index(system, f_value); shift = system["sapt"]["shift_bohr"][i]
        row = []
        for method in COMPARED_METHODS:
            model_A, model_B = system["models"][method]
            row.append(interaction_energy(model_A, model_B.translate(shift), lmax=4) - interaction_energy(model_A, model_B.translate(shift), lmax=3))
        print(f"  {name:9s} f = {f_value}: " + "   ".join(f"{COMPARED_STYLE[method][2]:5s} {change * KJ:+6.2f}" for method, change in zip(COMPARED_METHODS, row)))
"""),
md(r"""
**Analysis.** For water, rank 4 adds at most 0.1 kJ/mol for every method, at every distance. For formamide it still adds 0.7–2.4
kJ/mol near equilibrium. That is about twice as much for MBIS as for L-ISA and ISA, which agree closely with each other.
"""),
md(r"""
**Measure 2: the potential, rank by rank, on molecular surfaces.** **What:** the root-mean-square contribution of the
rank-$l$ atomic moments to the potential on surfaces at 1.4 and 2.0 times the van der Waals radii of monomer A
(`multipole_potential(..., by_rank=True)`). **Why:** this measures each monomer on its own, without a partner, in the
region where intermolecular contacts happen.
"""),
code(r"""
VDW_RADIUS = {"H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52}          # Bondi radii, angstrom
def surface_points(model, scale, rank_sum=400):
    # points on spheres of radius scale * vdW radius around each site, outside all the other spheres
    k = np.arange(rank_sum) + 0.5
    polar, azim = np.arccos(1 - 2 * k / rank_sum), np.pi * (1 + 5**0.5) * k
    unit = np.column_stack([np.cos(azim) * np.sin(polar), np.sin(azim) * np.sin(polar), np.cos(polar)])
    radii = np.array([VDW_RADIUS[label.rstrip("0123456789")] for label in model.labels]) / BOHR_TO_ANGSTROM
    points = []
    for site in range(model.nsite):
        sphere_points = model.positions[site] + scale * radii[site] * unit
        distances = np.linalg.norm(sphere_points[:, None, :] - model.positions[None, :, :], axis=2)
        points.append(sphere_points[(distances >= scale * radii[None, :] - 1e-9).all(axis=1)])
    return np.vstack(points)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
for ax, name in zip(axes, ["water", "formamide"]):
    system = dimers[name]
    for scale, line_style in ((1.4, "-"), (2.0, ":")):
        for method in COMPARED_METHODS:
            model_A = system["models"][method][0]
            V_by_rank = multipole_potential(model_A, surface_points(model_A, scale), by_rank=True)   # (npts, lmax+1)
            rms = np.sqrt(np.mean(V_by_rank**2, axis=0)) * 1000                          # milli-hartree per e
            colour, marker, label = COMPARED_STYLE[method]
            ax.semilogy(range(LMAX + 1), rms, colour + marker + line_style, mfc="none" if line_style == ":" else None, label=f"{label}, {scale} x vdW")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set(xlabel="rank $l$", title=f"{system['label']}: monomer A")
axes[0].set_ylabel(r"rms of the rank-$l$ potential / m$E_h\,e^{-1}$"); axes[1].legend(fontsize=7, ncol=2)
plt.tight_layout(); plt.show()
"""),
md(r"""
**Analysis.** The rank-$l$ contribution to the potential falls with $l$ on both surfaces, by more than two orders of magnitude
from $l = 0$ to 4 for water, and more slowly for formamide, where it flattens between $l = 2$ and 3. At $l = 4$ MBIS lies
above L-ISA and ISA, which coincide. On the $2.0\times$ vdW surface every contribution is smaller and falls off faster:
the higher ranks matter only close to the molecule.
"""),
md(r"""
**Measure 3: the atoms themselves.** **What:** $|Q_l|$ of each atom of formamide for the three methods.
**Why:** the energy and the potential are sums over atoms; this shows which atoms are responsible for slow convergence.
"""),
code(r"""
formamide_A_models = {method: dimers["formamide"]["models"][method][0] for method in COMPARED_METHODS}
print("formamide A, |Q_l| for l = 1 ... 4 (e a0^l)")
for site, label in enumerate(formamide_A_models["mbis"].labels):
    print(f"  {label:3s} " + "  ".join(f"{COMPARED_STYLE[method][2]:5s} " + " ".join(f"{x:5.2f}" for x in rank_magnitudes(formamide_A_models[method].Q[site], LMAX)[1:])
                               for method in COMPARED_METHODS))
"""),
md(r"""
**Analysis: what the three measures say** (aug-cc-pVTZ, L-ISA with the set2 basis):

* **L-ISA is nearly ISA.** With the set2 basis, L-ISA and ISA agree closely on every measure: charges to 0.001 $e$,
  rank magnitudes to 0.02 except the carbon hexadecapole (0.86 against 0.75), and energies to 0.02 kJ/mol. The comparison below is therefore
  between MBIS and the (near) ISA limit.
* **Water.** The per-site change from $L = 3$ to $L = 4$ is at most 0.1 kJ/mol for every method. On the surfaces the
  rank-1 and rank-4 contributions of L-ISA are smaller than those of MBIS (rank 4 by about 30%).
* **Formamide, energy.** From $L = 3$ to $L = 4$ the energy still changes by $-1.4$ kJ/mol with MBIS, but by $-0.8$ with
  L-ISA and $-0.7$ with ISA at $f = 1$ ($-2.4$, $-1.2$ and $-1.1$ at $f = 0.9$). Term by term (Measure 1), MBIS has the
  larger high-order terms: at $f = 0.9$, $|\Delta U_5| = 0.67$ and $|\Delta U_6| = 0.50$ kJ/mol against 0.20 and 0.19 for L-ISA.
* **Formamide, potential.** L-ISA's contributions of ranks 1 to 4 on the 1.4 × vdW surface are all smaller than MBIS's,
  by 13–21%.
* **Formamide, atoms.** MBIS gives C, N and O larger octupoles than L-ISA and ISA, and C a much larger hexadecapole
  ($|Q_4| = 1.48$ against 0.86 and 0.75). All the pro-atoms are spherical; what differs is their radial shape, which decides
  how the bonding density is shared out. A plausible reading is that MBIS's one-Slater-function-per-shell pro-atoms
  share the density around the trigonal carbon less well than the more flexible L-ISA and ISA pro-atoms.
* **The pro-atom basis matters.** With horton-part's small default Gaussian basis instead of set2, L-ISA's hydrogens get
  hexadecapoles of 0.2–0.26 $e\,a_0^4$ (a few Gaussians cannot represent a hydrogen atom's cusp and tail), and the
  high-order terms suffer. Notebook 5 explores this; `scripts/run_monomer.py --lisa-basis` selects the basis.

**Conclusion.** With a good pro-atom basis, L-ISA is the ISA, and it converges faster than MBIS, but not by much:
the differences are about 1 kJ/mol in the rank-4 terms for formamide at equilibrium. MBIS remains a robust, cheap and
reasonable choice. The differences matter most for larger molecules with trigonal or conjugated atoms, and when only
low ranks are kept, as in most force fields (Exercise 9.2).

> **Exercise 9.1 (Your turn).** Add GISA to `COMPARED_METHODS` (pick a colour and marker in `COMPARED_STYLE`) and rerun the three
> measures. GISA also uses Gaussian pro-atoms: what do you expect for its hydrogen atoms, and is that what you see?
"""),
code(r"""
# Your turn (Exercise 9.1)
"""),
hint(r"""
**What to do.** Add GISA to the list of compared methods, give it a colour, a marker and a label, and rerun the three
cells of this section (the energy increments, the potential on the surfaces, and the table of moments). Look at the H
rows of the moments table and at rank 4 of the potential.

**Useful objects.** `COMPARED_METHODS` is the list of methods compared in this section, and `COMPARED_STYLE` maps each
to (colour, marker, label).
""", label="Hint: what to do"),
hint(r"""
```python
COMPARED_METHODS = ["mbis", "lisa", "isa", "gisa"]
COMPARED_STYLE["gisa"] = ("C1", "D", "GISA")
```
""", label="Hint: code"),
hint(r"""
Increments of the energy at one geometry can hide large atomic moments whose contributions cancel. GISA's small
Gaussian basis gives the hydrogens large hexadecapoles, yet its $L = 3 \to 4$ energy change is the smallest. Look at
the moments and the potential as well as the energy.
""", label="Analysis (open after you have tried the exercise)"),
md(r"""
> **Exercise 9.2.** Most force fields keep only charges, or charges and dipoles. Which of MBIS and L-ISA gives the better
> energy for the formamide dimer at $f = 1$ and $f = 1.5$ when truncated at $L = 0$, 1 and 2? Is the "better converged"
> method also the better one at low rank? Why need these two questions have the same answer?
"""),
hint(r"""
**What to do.** For the formamide dimer at $f = 1$ and $f = 1.5$, compute the MBIS and L-ISA energies at $L$ = 0, 1, 2
and 4. Compare each low-rank value with the $L = 4$ value of the *same* method, and the two methods with each other.

**Useful objects.** `dimers["formamide"]` with `scan_index(system, f)`, `system["models"][method]` and
`system["sapt"]["shift_bohr"][i]`; `interaction_energy(model_A, B_shifted, lmax=L)`.
""", label="Hint: what to do"),
hint(r"""
```python
system = dimers["formamide"]
for f_value in (1.0, 1.5):
    shift = system["sapt"]["shift_bohr"][scan_index(system, f_value)]
    for method in ("mbis", "lisa"):
        model_A, model_B = system["models"][method]
        U = {L: interaction_energy(model_A, model_B.translate(shift), lmax=L) * KJ for L in (0, 1, 2, 4)}
        print(f_value, method, {L: round(u, 2) for L, u in U.items()})
```
""", label="Hint: code"),
hint(r"""
Fast convergence means that the higher ranks add little; it does not guarantee that the low ranks alone are closest to
the converged answer. That depends on how each method shares the density between the charges and the higher moments,
so a method chosen for a charges-only model should be tested at that rank.
""", label="Analysis (open after you have tried the exercise)")]

# =============================================================================
cells += [md(r"""
## 10. Advanced: putting the penetration back, without parameters

Notebook 2 (Section 10) added to each atom's multipoles the exact potential of its *spherical* pro-atom, and the error
of the potential on the molecular surface fell by a factor of three. Here the same atoms give a model of the energy.
For two spherical atoms $a$ and $b$ at distance $R$ (nuclear charges $Z$, net charges $q$, electron densities $\rho$,
penetration potentials $P$ as in Notebook 2), the exact Coulomb energy minus the charge–charge term is
$$E^{\rm pen}_{ab}(R) = Z_b P_a(R) + q_a P_b(R) - \int \rho_b(\mathbf r)\, \langle P_a\rangle(r)\, d^3r ,$$
where $\langle P_a\rangle(r)$ is the average of $P_a$ over the sphere of radius $r$ about $b$. For two hydrogen atoms this is
the exact $E^{(1)}_{\rm elst}$ of Section 7. The model is
$$E^{(1)}_{\rm elst} \approx U_L + \sum_{a \in A}\sum_{b \in B} E^{\rm pen}_{ab}(R_{ab}) ,$$
with **no fitted parameters**: each method's own multipoles, charges and pro-atoms (`dmtools.penetration`). It
corrects only the spherical part of each atom; the penetration of the non-spherical parts is still missing.

**What:** $E^{(1)}_{\rm elst}$ from SAPT(DFT), the single-centre and distributed multipole energies at $L = 4$, and MBIS
and L-ISA with the penetration term, along the scans; below, the error of each model. **Why:** the final comparison:
how much of the penetration energy is the overlap of spherical atoms?
"""),
code(r"""
from dmtools.penetration import penetration_energy, spherical_atoms

def energy_models(system, L=LMAX):
    # kJ/mol along the scan: SAPT(DFT) E1elst, U_L for SC and each method, and U_L + spherical penetration
    out = {"SAPT(DFT)": np.asarray(system["E1"]) * KJ}
    shifts = system["sapt"]["shift_bohr"]
    for kind in ["total"] + DM_METHODS:
        if kind not in system["models"]:
            continue
        model_A, model_B = (monomer_model if kind == "total" else monomer_model.neutralised() for monomer_model in system["models"][kind])
        label = "single centre" if kind == "total" else DM_STYLE[kind][1]
        U = np.array([interaction_energy(model_A, model_B.translate(shift), lmax=L) for shift in shifts]) * KJ
        out[label] = U
        if kind != "total":
            atoms_A, atoms_B = spherical_atoms(model_A), spherical_atoms(model_B)
            penetration = np.array([penetration_energy(atoms_A, model_A.positions, atoms_B, model_B.translate(shift).positions) for shift in shifts]) * KJ
            out[label + " + pen"] = U + penetration
    return out

MODEL_STYLE = {"single centre": ("k", ":"), "MBIS": ("C3", "--"), "L-ISA": ("C4", "--"),
       "MBIS + pen": ("C3", "-"), "L-ISA + pen": ("C4", "-")}
names = ["water", "formamide", "neon"]
fig, axes = plt.subplots(2, 3, figsize=(15, 7.5), sharex="col", gridspec_kw={"height_ratios": [2, 1.3]})
results = {}
for j, name in enumerate(names):
    system = dimers[name]
    energies_by_model = results[name] = energy_models(system)
    R = np.asarray(system["R"]) * BOHR_TO_ANGSTROM
    shown = np.asarray(system["f"]) <= 2.0
    reference = energies_by_model["SAPT(DFT)"]
    axes[0, j].plot(R[shown], reference[shown], "ko", ms=4, label="SAPT(DFT) $E^{(1)}_{\\rm elst}$")
    for label, energies in energies_by_model.items():
        if label == "SAPT(DFT)":
            continue
        colour, line_style = MODEL_STYLE[label]
        axes[0, j].plot(R[shown], energies[shown], color=colour, ls=line_style, label=label)
        axes[1, j].plot(R[shown], (energies - reference)[shown], color=colour, ls=line_style)
    axes[1, j].axhline(0, color="0.5", lw=0.6)
    axes[0, j].set_title(system["label"]); axes[1, j].set_xlabel("R (centres of mass) / Å")
lims = {"water": (-6, 10), "formamide": (-15, 30), "neon": (-0.3, 0.6)}
for j, name in enumerate(names):
    axes[1, j].set_ylim(*lims[name])
axes[0, 0].set_ylabel(r"$E$ / kJ mol$^{-1}$"); axes[1, 0].set_ylabel("model − SAPT(DFT) / kJ mol$^{-1}$")
axes[0, 0].legend(fontsize=8)
plt.tight_layout(); plt.show()

print("error (model - SAPT) in kJ/mol at f = 0.9, 1.0, 1.2, 1.5")
for name in names:
    system, energies_by_model = dimers[name], results[name]
    scan_points = [scan_index(system, f) for f in (0.9, 1.0, 1.2, 1.5)]
    print(f"{name}:  SAPT(DFT) E1elst " + "  ".join(f"{energies_by_model['SAPT(DFT)'][i]:8.2f}" for i in scan_points))
    for label, energies in energies_by_model.items():
        if label != "SAPT(DFT)":
            print(f"   {label:16s}" + "  ".join(f"{(energies - energies_by_model['SAPT(DFT)'])[i]:8.2f}" for i in scan_points))
"""),
md(r"""
**Analysis** (aug-cc-pVTZ, $L = 4$).

* **Most of the penetration energy is the overlap of spherical atoms.** At equilibrium the distributed multipoles miss
  8.2 kJ/mol for water and 28 kJ/mol for formamide. With the parameter-free penetration term the error is 0.3 (MBIS) and
  $-1.4$ (L-ISA) for water, and 4.1 and 3.2 kJ/mol for formamide: from about a quarter of $E^{(1)}_{\rm elst}$ to a few
  per cent.
* **Which pro-atoms are best depends on the system.** For water the L-ISA term over-corrects slightly (too attractive)
  and MBIS is closer. For formamide L-ISA is closer at every distance. On the potential (Notebook 2) L-ISA was better
  for both. The remaining error also contains the penetration of the non-spherical parts of the atoms, and its sign
  differs between the systems, so no single measure orders the methods.
* **Neon** is the hard case. All of $E^{(1)}_{\rm elst}$ is penetration, and the MBIS term recovers only about 40 % of it
  ($-0.20$ against $-0.50$ kJ/mol at $f = 0.9$). Neon's MBIS pro-atom decays too fast: its outermost exponent is
  3.25 bohr$^{-1}$, against $2\sqrt{2I} = 2.51$ for the real density (Notebook 5, Section 9). For two weakly
  overlapping atoms only the far tails matter, and they are exactly what a fitted Slater shell gets wrong.
* **The single-centre model** cannot be rescued this way: for formamide it overshoots because the expansion diverges
  (Section 6), not because of penetration.

**Where next?** Practical penetration models use analytic (usually Slater-type) atoms with exponents fitted to the AIM
densities, so the results depend on how the fit is made. **Notebook 6** fits the tails of the L-ISA atoms, asks how
confident we can be in the fitted exponents, and carries that uncertainty into the penetration energy. For the
literature, see refs. [10–12] and Notebook 2, Section 10.

> **Exercise 10.1 (the rank again).** Repeat the comparison with $L = 2$ (`energy_models(system, L=2)`). Does the penetration
> term still help? Is the best combination of rank and penetration the same for the energy as for the potential on
> the molecular surface (Notebook 2, Section 10)?

> **Exercise 10.2.** Add ISA and GISA (`DM_METHODS = ["mbis", "lisa", "isa", "gisa"]` and two entries in `DM_STYLE`
> and `MODEL_STYLE`). Which pro-atoms give the best penetration energy? Is it the same order as for the potential?
"""),
code(r"""
# Your turn (Exercises 10.1-10.2)
"""),
hint(r"""
**What to do.**

* **10.1.** Call `energy_models(system, L=2)` for each dimer, and compare the errors (model minus SAPT(DFT)) with those
  of the default $L = 4$ printed above, for the models with and without the penetration term.
* **10.2.** Add ISA and GISA to `DM_METHODS`, give each a colour and label in `DM_STYLE` and line styles in `MODEL_STYLE`
  (for the plain model and the `" + pen"` model), and rerun the cell above.

**Useful objects.** `energy_models(system, L)` returns a dictionary: model label → energies along the scan (kJ/mol), with
the reference under `"SAPT(DFT)"`. `scan_index(system, f)` gives the index of a scan point.
""", label="Hint: what to do"),
hint(r"""
```python
# 10.1
for name in ("water", "formamide"):
    system = dimers[name]
    scan_points = [scan_index(system, f) for f in (0.9, 1.0, 1.2, 1.5)]
    energies_by_model = energy_models(system, L=2)
    for label, energies in energies_by_model.items():
        if label != "SAPT(DFT)":
            print(name, f"{label:16s}", np.round((energies - energies_by_model["SAPT(DFT)"])[scan_points], 2))

# 10.2: then rerun the cell above
DM_METHODS = ["mbis", "lisa", "isa", "gisa"]
DM_STYLE.update({"isa": ("C2", "ISA"), "gisa": ("C0", "GISA")})
MODEL_STYLE.update({"ISA": ("C2", "--"), "ISA + pen": ("C2", "-"), "GISA": ("C0", "--"), "GISA + pen": ("C0", "-")})
```
""", label="Hint: code"),
hint(r"""
The penetration term corrects overlap, not truncation, so it pays off only once the multipoles have converged. The
pro-atoms that describe the penetration best are not the same for every system. A pro-atom that is too diffuse
(GISA) over-corrects everywhere.
""", label="Analysis (open after you have tried the exercise)"),
]

cells += [md(r"""
## Solutions

Try the exercises first. Each solution is collapsed; click to expand. Numbers are for the stored aug-cc-pVTZ data (L-ISA with
the set2 basis).
"""),
solution("2.1", r"""
With `separation = 3.0` the errors no longer decrease steadily: they stall around $10^{-3}$ E$_h$ and change sign from rank to rank.
The printout gives $r_A + r_B = 3.22$ bohr, larger than $R = 3$ bohr: the spheres enclosing the two sets of charges overlap,
so we are inside the region where the expansion is not guaranteed to converge, exactly as in the point-charge notebook. The
early terms can still look reasonable (an asymptotic series), but adding ranks does not help.
"""),
solution("4.1", r"""
The single-centre dipole of a neutral molecule *contains* the atomic charges: shifting each atomic charge $q_a$ from its
nucleus to the COM gives a contribution $q_a\mathbf d_a$ to the molecular dipole, in addition to the atomic dipoles. So the
large charge–charge terms of the distributed model, together with the charge–dipole and dipole–dipole terms, are
re-arranged by the single-centre expansion into molecular dipole–dipole, dipole–quadrupole, … terms. At long range both
expansions converge to the same energy; they just distribute it differently among the ranks.
"""),
solution("4.2", r"""
```python
system = dimers["water"]
model_A, model_B = system["models"]["total"]
energy_by_rank = interaction_by_rank(model_A, model_B.translate(system["sapt"]["shift_bohr"][scan_index(system, 2.0)])) * KJ
for rank_sum in range(2 * LMAX + 1):
    print(rank_sum, sum(energy_by_rank[l1, rank_sum - l1] for l1 in range(LMAX + 1) if 0 <= rank_sum - l1 <= LMAX))
```
The totals $l_1 + l_2 = 0$ and $1$ are zero because both molecules are neutral ($Q_{00} = 0$). The leading term is
$l_1+l_2 = 2$ (dipole–dipole), followed by dipole–quadrupole ($l_1 + l_2 = 3$) and so on. The sum is close to the distributed
value: at $f = 2$ both expansions converge.
"""),
solution("5.1", r"""
* **Water:** the distributed charges alone ($L = 0$: $-29.6$ kJ/mol with MBIS, $-27.3$ with L-ISA) are closer to SAPT(DFT)
  ($-33.8$) than the single-centre model at $L = 4$ ($-23.2$).
* **Formamide:** the single-centre $L = 4$ value ($-123.7$) *seems* closer to SAPT(DFT) ($-106.5$) than the distributed
  charges ($-71.0$, MBIS; $-69.7$, L-ISA). But the SC series jumps from $-41.6$ ($L = 2$) to $-123.7$ ($L = 4$): it is not
  converging. Section 6 shows that it diverges at this distance ($-105.6$ at $L = 5$, $-49.1$ at $L = 6$, $-388$ at $L = 12$), so
  its apparent success at $L = 4$ (and $L = 5$) is an accident.
"""),
solution("5.2", r"""
At $L = 4$ the four methods agree to within about 0.1 kJ/mol for water and 0.6 kJ/mol for formamide. At $L = 0$ they differ
by about 2.3 kJ/mol (water) and 3.3 kJ/mol (formamide); L-ISA and ISA agree with each other to 0.02 kJ/mol at both ranks. The methods distribute the molecular charge density differently among
the ranks: what one method puts in the charges another puts in the atomic dipoles and quadrupoles. Once the higher atomic
moments are included, the description of the molecule's field outside the overlap region is nearly method independent.
"""),
solution("5.3", r"""
```python
def charge_energy(model_A, model_B):
    charges_A, charges_B = model_A.Q[:, 0], model_B.Q[:, 0]
    r_ab = np.linalg.norm(model_B.positions[None, :, :] - model_A.positions[:, None, :], axis=2)   # r_ab[a, b]
    return float(np.sum(charges_A[:, None] * charges_B[None, :] / r_ab))

system = dimers["water"]; i = scan_index(system, 1.0)
model_A, model_B = system["models"][DM_METHOD]
B_shifted = model_B.translate(system["sapt"]["shift_bohr"][i])
print(charge_energy(model_A, B_shifted) * KJ, interaction_energy(model_A, B_shifted, lmax=0) * KJ)    # both -29.575 kJ/mol
```
"""),
solution("5.4", r"""
```python
for name in ("water", "formamide"):
    system = dimers[name]; i = scan_index(system, 1.0); model_A, model_B = system["models"][DM_METHOD]
    B_shifted = model_B.translate(system["sapt"]["shift_bohr"][i])
    print(name, interaction_energy(model_A, B_shifted) * KJ, interaction_energy(model_A, B_shifted, truncation="total", L=5) * KJ)
```
Water: $-25.662$ (per site, $L = 4$) vs $-25.660$ kJ/mol (total, $L = 5$); formamide: $-78.324$ vs $-78.546$. The distributed
expansion has converged, so the truncation scheme hardly matters. For the single-centre model it would matter much more.
"""),
solution("6.1", r"""
For water $r_A + r_B = 1.84$ Å: the hydrogen atoms are only 0.9 Å from the COM. Even at $f = 0.8$, $R = 2.52$ Å $> r_A + r_B$,
so the single-centre series converges (slowly). Benzene is much larger: the H atoms are about $1.39 + 1.09 = 2.48$ Å from the
ring centre, so $r_A + r_B \approx 5$ Å, larger than typical benzene–benzene distances (3.5–5 Å). Its single-centre expansion
would diverge at all relevant separations, which is why single-centre models are not used for molecules of that size.
"""),
solution("6.2", r"""
Set `DM_METHOD` to another method (e.g. `"gisa"`). The **convergence criterion does not depend on the
method**: $r_A$ and $r_B$ are set by the positions of the *sites* (the nuclei), which are the same for all methods. The size of
the divergent terms depends a little on the atomic moments, but the series diverges for the same separations.
"""),
solution("7.1", r"""
```python
for name in ("water", "formamide"):
    system = dimers[name]
    for f in (0.9, 1.0, 1.2):
        i = scan_index(system, f); shift = system["sapt"]["shift_bohr"][i]
        row = []
        for method in METHODS:
            model_A, model_B = system["models"][method]
            row.append((system["E1"][i] - interaction_energy(model_A, model_B.translate(shift))) * KJ)
        print(name, f, np.round(row, 2))
```
At $f = 1$: water $-8.17$ (MBIS), $-8.12$ (L-ISA), $-8.10$ (ISA), $-8.05$ (GISA) kJ/mol; formamide $-28.2$, $-27.9$, $-27.9$, $-27.5$.
The penetration energy is defined *relative to a model*: its value at short range depends (a little) on how the density was
partitioned, because there the multipole expansion of the different partitionings is no longer exact. Physically, though,
the attractive, exponentially decaying overlap effect is a property of the molecules, and all methods agree that it is about
a quarter of $E^{(1)}_{\rm elst}$ at equilibrium.
"""),
solution("7.2", r"""
```python
def V_H(d):
    return (1 + 1 / d) * np.exp(-2 * d)

d = np.linspace(1e-6, 15, 3000); cos_theta = np.linspace(-1, 1, 801)     # coordinates centred on nucleus B
d_grid, cos_grid = np.meshgrid(d, cos_theta, indexing="ij")
trapezoid = getattr(np, "trapezoid", None) or np.trapz
separations = np.linspace(0.5, 4, 15)
nuclear_term, electron_term = [], []
for R in separations:
    r_A = np.sqrt(d_grid**2 + R**2 - 2 * d_grid * R * cos_grid)          # distance of each point from nucleus A
    integrand = (np.exp(-2 * r_A) / np.pi) * V_H(d_grid) * 2 * np.pi * d_grid**2
    nuclear_term.append(V_H(R)); electron_term.append(-trapezoid(trapezoid(integrand, cos_theta, axis=1), d))
nuclear_term, electron_term = np.array(nuclear_term), np.array(electron_term)
print(np.max(np.abs(nuclear_term + electron_term - E1_HH(separations))))   # about 5e-6 hartree: the formula is reproduced
plt.plot(separations, nuclear_term * KJ, label="nucleus A in V_B"); plt.plot(separations, electron_term * KJ, label="electron A in V_B")
plt.plot(separations, (nuclear_term + electron_term) * KJ, "k", label="total"); plt.ylim(-200, 300); plt.legend(); plt.show()
```
The numerical sum agrees with the formula to about $5\times10^{-6}$ hartree. Centred on A instead, the $1/d$ singularity
of $V_B$ is not cancelled and the same grid gives errors of about $5\times10^{-3}$ hartree: the choice of coordinates matters.
The nuclear term is positive and grows like $1/R$ at short range; the electron term is negative and stays finite (it tends
to $-\langle (1 + 1/r)e^{-2r}\rangle$ of the 1s density as the nuclei merge). Their sum changes sign at 1.38 bohr. A multipole
model gives zero at every $R$: a hydrogen atom has no moments, so all of $E^{(1)}_{\rm elst}$ is penetration, as for neon.
"""),
solution("7.3", r"""
With aug-cc-pVDZ the fitted $\beta$ (MBIS) are 1.74 (water), 1.59 (formamide) and 1.84 bohr$^{-1}$ (neon), against 1.70, 1.59 and
2.44 with aug-cc-pVTZ; $2\sqrt{2I}$ hardly changes (1.93, 1.72, 2.52). For the molecules the basis makes little difference; for
neon it is decisive, and only aug-cc-pVTZ comes close to $2\sqrt{2I}$. Neon's penetration energy is tiny and comes entirely from
the overlap of the outermost tails, which are described by the most diffuse basis functions; the molecules' penetration energy
at these distances comes from denser regions as well.
"""),
solution("9.1", r"""
With `COMPARED_METHODS = ["mbis", "lisa", "isa", "gisa"]`: GISA's N–H hydrogens have hexadecapoles of 0.48 and 0.23 $e\,a_0^4$, against 0.02
for L-ISA and ISA, and its rank-4 potential on the 1.4 × vdW surface of formamide is about twice that of L-ISA (0.31 against
0.16 m$E_h/e$). GISA expands its pro-atoms in a few Gaussians, too few to represent a hydrogen atom's cusp and tail; L-ISA with
the set2 basis has nine for H. (Notebook 5 shows that L-ISA with horton-part's small default Gaussian basis has the same
problem.) Note that the per-site change from $L = 3$ to $L = 4$ is *smallest* for GISA at $f = 1$ ($-0.51$ kJ/mol): increments of the energy at one geometry can hide large moments whose contributions cancel. That is why we
use several measures.
"""),
solution("9.2", r"""
```python
system = dimers["formamide"]
for f_value in (1.0, 1.5):
    i = scan_index(system, f_value); shift = system["sapt"]["shift_bohr"][i]
    for method in ("mbis", "lisa"):
        model_A, model_B = system["models"][method]
        U = {L: interaction_energy(model_A, model_B.translate(shift), lmax=L) * KJ for L in (0, 1, 2, 4)}
        print(f_value, method, {L: round(u, 2) for L, u in U.items()}, " error of L = 0, 1, 2 vs own L = 4:",
              [round(U[L] - U[4], 2) for L in (0, 1, 2)])
```
At $f = 1$: MBIS gives $-71.0, -67.0, -72.8$ ($L = 0, 1, 2$) against $-78.3$ at $L = 4$; L-ISA gives $-69.7, -66.7, -73.0$
against $-78.5$. So at $f = 1$ the MBIS charges are closer to their converged value (7.3 against 8.9 kJ/mol), while at $L = 2$
the two are equal (5.6 and 5.5). At $f = 1.5$ the L-ISA charges are slightly closer (0.25 against 0.32 kJ/mol). Neither
method is uniformly better at low rank, even though L-ISA converges faster overall. The two questions are different: fast
convergence says that high ranks add little, not that the charges alone are good; that depends on how each method shares
the density between the charges and the higher moments.
"""),
solution("for the further exercises", r"""
1. Methane is non-polar, with the octupole as its first non-vanishing moment, so the leading multipole term is octupole–octupole,
   $\propto R^{-7}$, and $U_{\rm mult}$ is tiny. Like neon, its electrostatic energy is dominated by penetration.
2. For each atom, use $(Z_a - N_a)/r + N_a e^{-\zeta_a r}(1/r + \zeta_a/2)$ with $N_a$ the electron population of the outer shell
   model and $\zeta_a$ its exponent. The charge–charge energy between such smeared atoms minus the point-charge energy
   $q_a q_b/r_{ab}$ is an exponentially decaying, attractive correction that recovers a large part of $E_{\rm pen}$; fitting one
   scale factor per element is the basis of the models in refs. [10–12].
""")]

# =============================================================================
cells += [solution("10.1", r"""
```python
for name in ("water", "formamide"):
    system = dimers[name]; scan_points = [scan_index(system, f) for f in (0.9, 1.0, 1.2, 1.5)]
    for L in (2, 3, 4):
        energies_by_model = energy_models(system, L=L)
        for label, energies in energies_by_model.items():
            if label != "SAPT(DFT)":
                print(name, L, f"{label:16s}", np.round((energies - energies_by_model["SAPT(DFT)"])[scan_points], 2))
```
For water the rank hardly matters once $L \ge 2$: at $f = 1$ the MBIS + pen error is 0.47, 0.28 and 0.25 kJ/mol for
$L$ = 2, 3, 4. For formamide it matters a lot: L-ISA + pen gives 8.7, 4.0 and 3.2 kJ/mol. The penetration term
corrects overlap, not truncation, so it helps only once the multipoles have converged. For the energy the best rank is
4, while on the molecular surface (Notebook 2) $L = 3$ was marginally better. The two tests weight different
regions, which is another reason a parameter fitted at one rank, or to one property, should not be carried over to
another.
"""),
solution("10.2", r"""
Errors at $f$ = 0.9, 1.0, 1.2, 1.5 (kJ/mol): ISA + pen behaves like L-ISA + pen (water $-3.2, -1.6, -0.4, -0.05$;
formamide $3.0, 3.0, 1.6, 0.5$). GISA + pen over-corrects strongly: water $-4.5, -2.8, -1.0, -0.1$, and formamide
$-10.4, -6.4, -2.5, -0.3$. Its Gaussian pro-atoms are too diffuse in the overlap region, as on the potential, where
they had to be contracted by 6 %. The order is the same as for the potential for GISA (worst). It differs between
MBIS and L-ISA/ISA, which swap places between water and formamide.
"""),
md(r"""
## References

<!-- CHECK-REF: every entry below was written from memory; verify journal, volume, page and year. -->

1. A. J. Stone, *The Theory of Intermolecular Forces*, 2nd ed. (Oxford University Press, 2013). <!-- CHECK-REF -->
2. A. J. Misquitta and K. Szalewicz, *Chem. Phys. Lett.* **357**, 301 (2002). <!-- CHECK-REF -->
3. A. J. Misquitta, R. Podeszwa, B. Jeziorski and K. Szalewicz, *J. Chem. Phys.* **123**, 214103 (2005). <!-- CHECK-REF -->
4. A. Hesselmann, G. Jansen and M. Schütz, *J. Chem. Phys.* **122**, 014103 (2005). <!-- CHECK-REF -->
5. C. Adamo and V. Barone, *J. Chem. Phys.* **110**, 6158 (1999) (PBE0). <!-- CHECK-REF -->
6. M. Grüning, O. V. Gritsenko, S. J. A. van Gisbergen and E. J. Baerends, *J. Chem. Phys.* **114**, 652 (2001) (GRAC). <!-- CHECK-REF -->
7. E. W. Hobson, *The Theory of Spherical and Ellipsoidal Harmonics* (Cambridge University Press, 1931). <!-- CHECK-REF -->
8. P. Jurečka, J. Šponer, J. Černý and P. Hobza, *Phys. Chem. Chem. Phys.* **8**, 1985 (2006) (S22). <!-- CHECK-REF -->
9. L. Gráfová, M. Pitoňák, J. Řezáč and P. Hobza, *J. Chem. Theory Comput.* **6**, 2365 (2010) (S22×5). <!-- CHECK-REF -->
10. J.-P. Piquemal, N. Gresh and C. Giessner-Prettre, *J. Phys. Chem. A* **107**, 10353 (2003). <!-- CHECK-REF -->
11. B. Wang and D. G. Truhlar, *J. Chem. Theory Comput.* **6**, 3330 (2010). <!-- CHECK-REF -->
12. J. A. Rackers, Q. Wang, C. Liu, J.-P. Piquemal, P. Ren and J. W. Ponder, *Phys. Chem. Chem. Phys.* **19**, 276 (2017). <!-- CHECK-REF -->
13. D. G. A. Smith *et al.*, *J. Chem. Phys.* **152**, 184108 (2020) (Psi4 1.4). <!-- CHECK-REF -->
14. Y. Cheng, E. Cancès, V. Ehrlacher, A. J. Misquitta and B. Stamm, *J. Chem. Phys.* **162**, 074116 (2025) (horton-part, L-ISA). <!-- CHECK-REF -->
15. T. Verstraelen *et al.*, *J. Chem. Theory Comput.* **12**, 3894 (2016) (MBIS). <!-- CHECK-REF -->
16. T. C. Lillestolen and R. J. Wheatley, *Chem. Commun.* 5909 (2008) (ISA). <!-- CHECK-REF -->
17. A. J. Misquitta, *A symmetry-adapted perturbation theory based on density functional description of monomers*,
    PhD thesis, University of Delaware (2004) (the development of SAPT(DFT)).
""")]

write(HERE.parent / "5_in_progress" / "03_electrostatic_energies_penetration.ipynb", cells)
