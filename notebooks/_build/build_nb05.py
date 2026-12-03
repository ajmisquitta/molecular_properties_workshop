"""Build notebooks/5_in_progress/05_advanced_robustness_and_model_choice.ipynb.  Run: python notebooks/_build/build_nb05.py

Notebook 5 (advanced): how distributed multipoles depend on the integration grid and on the basis sets, and how
to choose between models when the atomic moments are not observables (rank convergence; rank convergence of
the penetration energy). Plan: docs/plans/10_plan_nb05_robustness.md.

Conventions as in the other builders: a what/why note before every code cell, "Your turn" cells with collapsed
hints, solutions and references at the end, references tagged <!-- CHECK-REF -->.
"""

from pathlib import Path

from nbtools import code, hint, md, solution, write

HERE = Path(__file__).resolve().parent
cells = []

# =============================================================================
cells += [md(r"""
# Notebook 5 (advanced): How robust are distributed multipoles, and how do we choose between them?

Atomic multipoles are not observables. Notebook 1 gave you four stockholder methods, and each comes with numerical
choices: the integration grid, the basis set of the wavefunction and, for L-ISA, the basis in which the pro-atoms
are expanded. All of them reproduce the molecular moments (the sum rule), and all give different atoms. So two
questions:

1. **How much do the atomic multipoles depend on these choices?** If a choice changes them more than the
   differences between methods, it matters.
2. **How do we decide which model is better,** when there is no experiment to compare with?

For the second we follow an argument made for graphene and the polycyclic aromatic hydrocarbons by Mulvey, Jordan and
Misquitta [1]. With no external benchmark for the atoms themselves, we impose criteria on the *model*, in the spirit of
Occam's razor: prefer the simplest model that is accurate. Concretely, a good distributed multipole model

* **(A) is accurate at long range,** where the multipole expansion is valid;
* **(B) converges quickly with rank:** few ranks per atom are needed for that accuracy;
* **(C) gives a physically sensible penetration energy** at short range: decaying exponentially with distance and
  *insensitive to the rank* at which the expansion is truncated.

Criterion (C) is the subtle one. The penetration energy (Notebook 3) is the part of the electrostatic energy that no
multipole expansion contains; it comes from the overlap of the charge densities. If a model's atoms are good, the
remaining error at short range is mostly penetration, which does not depend on the rank. If the error swings with the
rank, the atomic moments are compensating for one another rather than describing the atoms.

**Plan**

1. Set-up, and the stored data for this notebook
2. The integration grid
3. The AIM basis set of L-ISA (and how it compares with the choice of method)
4. The basis set of the wavefunction
5. Criterion A and B: rank convergence at long range
6. Criterion C: rank convergence of the penetration energy
7. A scorecard, and what it does and does not tell us

Prerequisites: Notebooks 1 and 3; Notebook 4 helps with the code. Everything runs from stored data.
"""),
md(r"""
### Set-up

**What:** imports, and a small catalogue of the stored data in `data/robustness/`. Each monomer has a folder with one
JSON file per *grid* and *variant* (method, and AIM basis for L-ISA), e.g. `fine-150__lisa-gauss.json`, and a file
`esp_lines.json` with the exact electrostatic potential along a few probe lines (Section 5).
**Why:** the notebook discovers what is there, so new data (the set2 basis, aug-cc-pVTZ densities, your own molecules)
appear in every table and figure without changing the code. `scripts/robustness_data.py` makes the files (it needs
horton-part but not Psi4).
"""),
code(r"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

ROOT = Path.cwd().resolve()
while not (ROOT / "pyproject.toml").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent

from dmtools.interaction import interaction_energy
from dmtools.io_formats import from_json
from dmtools.moments import SiteMultipoles, rank_magnitudes
from dmtools.potential import multipole_potential
from dmtools.references import load_sapt
from dmtools.units import BOHR_TO_ANGSTROM, HARTREE_TO_KJMOL as KJ

ROBUSTNESS_DIR = ROOT / "data/robustness"
LMAX = 4
GRID = "fine-150"                      # the grid used everywhere except Section 2
# display order, colour and label of the variants (any other variant found on disk is added at the end)
VARIANT_STYLE = {"becke": ("C7", "Becke"), "mbis": ("C3", "MBIS"), "lisa-gauss": ("C4", "L-ISA / gauss"),
         "lisa-slater": ("C1", "L-ISA / slater"), "lisa-set2": ("C5", "L-ISA / set2"),
         "isa": ("C2", "ISA"), "gisa": ("C0", "GISA")}

def catalogue(stem):
    # {grid: [variants]} available for one monomer
    out = {}
    for path in sorted((ROBUSTNESS_DIR / stem).glob("*__*.json")):
        grid, variant = path.stem.split("__")
        out.setdefault(grid, []).append(variant)
    return out

def variants_on(stem, grid=GRID):
    found = catalogue(stem).get(grid, [])
    return [variant for variant in VARIANT_STYLE if variant in found] + [variant for variant in found if variant not in VARIANT_STYLE]

def load_variant(stem, variant, grid=GRID, neutral=True):
    # Distributed multipoles of one monomer; neutralised by default (Section 2 explains why).
    model = from_json(ROBUSTNESS_DIR / stem / f"{grid}__{variant}.json")
    return model.neutralised() if neutral else model

def variant_style(variant):
    return VARIANT_STYLE.get(variant, ("k", variant))

MONOMERS = sorted(p.name for p in ROBUSTNESS_DIR.iterdir() if p.is_dir())
# the main data: aug-cc-pVTZ densities (aug-cc-pVDZ if those are not there); the grid study of Section 2 used aug-cc-pVDZ
CODE = "avtz" if "h2o_A_s22_2_avtz" in MONOMERS else "avdz"
GRID_CODE = "avdz"
WATER, FORMAMIDE = f"h2o_A_s22_2_{CODE}", f"formamide_A_s22_4_{CODE}"
print("main data:", CODE, "  grid study:", GRID_CODE)
for stem in MONOMERS:
    print(f"{stem:28s}", {grid: len(variant) for grid, variant in catalogue(stem).items()}, "  variants on", GRID, ":", variants_on(stem))
""")]

# =============================================================================
cells += [md(r"""
## 2. The integration grid

This section uses the aug-cc-pVDZ densities (`GRID_CODE`), on which the grid study was done; all later sections use the
main data, aug-cc-pVTZ. horton-part integrates the density on an atom-centred grid (Notebook 1, Section 5): an angular preset (Lebedev points)
and a number of radial points. We have four grids, from `medium-100` (about 11 500 points for water) to
`ultrafine-250` (about 68 000).

**What:** for MBIS and the three L-ISA bases (Section 3), the largest change of any atomic moment of each rank when the grid is
changed, relative to `veryfine-200`. **Why:** if the grid changes the moments by less than the other choices do, we
can stop worrying about it.
"""),
code(r"""
REF_GRID = "veryfine-200"
GRIDS = ["medium-100", "fine-150", "ultrafine-250"]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
for ax, stem in zip(axes, [f"h2o_A_s22_2_{GRID_CODE}", f"formamide_A_s22_4_{GRID_CODE}"]):
    for variant in ["mbis", "lisa-gauss", "lisa-slater", "lisa-set2"]:
        reference_model = load_variant(stem, variant, REF_GRID, neutral=False)
        for grid, line_style in zip(GRIDS, [":", "-", "--"]):
            try:
                model = load_variant(stem, variant, grid, neutral=False)
            except FileNotFoundError:
                print(f"{stem}: no {grid} result for {variant}"); continue
            max_change = [np.max(np.linalg.norm(model.Q[:, l*l:(l+1)**2] - reference_model.Q[:, l*l:(l+1)**2], axis=1)) for l in range(LMAX + 1)]
            ax.semilogy(range(LMAX + 1), max_change, line_style, color=variant_style(variant)[0], marker="o", ms=3, label=f"{variant_style(variant)[1]}, {grid}")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set(title=stem, xlabel="rank $l$")
axes[0].set_ylabel(r"max over atoms $|\Delta Q^a_l|$ vs veryfine-200 / $e\,a_0^l$"); axes[1].legend(fontsize=7, ncol=1)
plt.tight_layout(); plt.show()
"""),
md(r"""
**Analysis.** Between `fine-150` (the default in this tutorial) and `veryfine-200` the atomic moments change by about $10^{-4}$ (water)
to $10^{-3}$ (formamide) for $l \le 2$, and by up to $2\times10^{-2}\,e\,a_0^4$ for the hexadecapoles. Keep these
numbers in mind: in Section 3 the AIM basis changes the same moments by 0.1–1.

One grid result is a warning rather than a number: on the `ultrafine-250` grid, L-ISA *failed* with the set2 basis for
both molecules and with the Slater basis for formamide, while it ran on all the other grids. horton-part stops when the
weighted density on one radial shell is not a finite number; the likely cause is that all the pro-atom densities
underflow to zero at the outermost points of this grid, so that the weights become 0/0. Finer is not automatically
safer: numerical choices can break an algorithm as well as improve it.

### The net charge

**What:** the sum of the atomic charges of each neutral monomer, for every grid and variant. **Why:** it should be zero.
Any excess $\delta q$ comes from the integration, and its potential $\delta q / r$ decays more slowly than any other
error.
"""),
code(r"""
for stem in [f"h2o_A_s22_2_{GRID_CODE}", f"formamide_A_s22_4_{GRID_CODE}"]:
    print(stem)
    available = catalogue(stem)
    for variant in ["mbis", "lisa-gauss", "lisa-slater", "lisa-set2"]:
        row = [f"{load_variant(stem, variant, grid, neutral=False).Q[:, 0].sum():+9.1e}" if variant in available.get(grid, []) else "     -   "
               for grid in GRIDS[:2] + [REF_GRID] + GRIDS[2:]]
        print(f"   {variant_style(variant)[1]:15s} " + "  ".join(row) + "     (grids: medium, fine, veryfine, ultrafine)")
"""),
md(r"""
**Analysis.** Up to $6\times10^{-4}\,e$ for formamide, and not even monotonic in the grid. At 5 Å this charge gives a potential of
$6\times10^{-4}/9.4\ a_0$, or 0.17 kJ/mol for a unit probe charge: larger than every other long-range error we are about
to measure. So before any comparison at long range we **neutralise** each model, sharing the excess equally between the
atoms: `model.neutralised()`. (This changes the charges by at most $10^{-4}\,e$ per atom; it removes an integration
artefact, not physics.)

> **Exercise 2.1 (Your turn).** Check the claim. For formamide with MBIS on the `fine-150` grid, compute the potential
> along the line `"normal"` of Section 5 beyond 4 Å with and without `neutralised()`, and compare both with the exact
> potential. (Come back to this after reading Section 5.)
"""),
code(r"""
# Your turn (Exercise 2.1)
"""),
hint(r"""
**What to do.** Read the probe line `"normal"` of formamide: its points, their distances from the molecule, and the exact
potential there. Compute the MBIS potential at the points twice, once from the raw model and once from the neutralised
one, and compare the rms difference from the exact potential beyond 4 Å (in kJ/mol/$e$). Also print the total charge of
the raw model.

**Useful objects.**

* `probe_line(stem, "normal")` returns the distances (Å), the points (bohr) and the exact potential (hartree/$e$) along
  the line (defined in Section 5; run that cell first). The stem of the grid study is
  `f"formamide_A_s22_4_{GRID_CODE}"`.
* `load_variant(stem, "mbis", neutral=False)` is the raw model, `load_variant(stem, "mbis")` the neutralised one;
  `.Q[:, 0].sum()` is a model's total charge.
* `multipole_potential(model, points)` is the potential of a model (hartree/$e$); multiply by `KJ` for kJ/mol/$e$.
""", label="Hint: what to do"),
hint(r"""
```python
stem = f"formamide_A_s22_4_{GRID_CODE}"
distance, points, V_exact = probe_line(stem, "normal")
far = distance >= 4
for neutral in (False, True):
    model = load_variant(stem, "mbis", neutral=neutral)
    V_model = multipole_potential(model, points)
    print(f"neutralised: {neutral}  total charge {model.Q[:, 0].sum():+.1e}  "
          f"rms error beyond 4 Å {np.sqrt(np.mean(((V_model - V_exact)[far] * KJ)**2)):.4f} kJ/mol/e")
```
""", label="Hint: code"),
hint(r"""
A tiny integration error in the total charge ($-6\times10^{-4}\,e$) dominates the potential far away, because the
potential of a charge falls as $1/s$ and everything else falls faster. Neutralising removes it. Check the total charge
before any comparison at long range.
""", label="Analysis (open after you have tried the exercise)")]

# =============================================================================
cells += [md(r"""
## 3. The AIM basis set of L-ISA

MBIS builds each pro-atom from a few Slater functions with free exponents. L-ISA instead expands each pro-atom in a
*fixed* basis of radial functions, $\rho^0_a(r) = \sum_k c_{ak} f_k(r)$, and optimises the coefficients [2]. horton-part
offers two built-in bases, normalised functions $f_k \propto e^{-\alpha_k r^n}$:

* `gauss` ($n = 2$), the default: 4 Gaussians for H, 6 for C, N and O, with optimised exponents;
* `slater` ($n = 1$): Slater functions with fixed exponents, 8 for H, 13 for C, 14 for N and O;

and it reads any other basis from a JSON file. We add a third:

* `set2` ($n = 2$): the ISA auxiliary basis of CamCASP used by BS-ISA [3]: even-tempered s Gaussians with exponents
  $\alpha = 256, 128, \dots, 0.125\ a_0^{-2}$ (12 functions) for C, N and O, and $32 \dots 0.125$ (9) for H.
  It is in the project's basis library, `data/lisa_bases/set2.json` (converted from the CamCASP files in
  `data/lisa_bases/camcasp_isa_set2/` by `scripts/camcasp_basis_to_json.py`), next to copies of `gauss.json` and
  `slater.json`.

As the basis grows towards completeness, L-ISA approaches ISA [4], which places no restriction on the shape of the
pro-atoms. Any basis file works: `scripts/run_monomer.py --lisa-basis data/lisa_bases/set2.json`, or
`horton_driver.partition(dens, "lisa", basis_func="data/lisa_bases/set2.json")`.

**What:** charges and per-atom rank magnitudes $|Q_l|$ for every variant on the default grid. **Why:** to see how much
the AIM basis changes the atoms, compared with changing the method.
"""),
code(r"""
for stem in [WATER, FORMAMIDE]:
    variants = variants_on(stem)
    site_labels = load_variant(stem, variants[0]).labels
    print(f"\n{stem}:  charge and |Q_1| |Q_2| |Q_3| |Q_4| of each atom (e a0^l)")
    print(f"{'variant':16s}" + "".join(f"{lab:>30s}" for lab in site_labels))
    for variant in variants:
        model = load_variant(stem, variant)
        print(f"{variant_style(variant)[1]:16s}" + "".join(
            f"{model.Q[atom, 0]:+7.3f} " + " ".join(f"{x:5.2f}" for x in rank_magnitudes(model.Q[atom], LMAX)[1:]) for atom in range(model.nsite)))
"""),
md(r"""
**Analysis.** This table is the raw material for Section 3. Becke stands apart at once, with small charges and large higher moments,
as in Notebook 1. Among the stockholder variants the differences are concentrated in the high ranks: the hexadecapoles
of the hydrogens and of the carbon of formamide. The next figure shows the pattern.
"""),
md(r"""
**What:** the same information for formamide as a picture: $|Q_l|$ of C, N and one N–H hydrogen for each variant.
**Why:** the pattern is easier to see than in the table.
"""),
code(r"""
stem = FORMAMIDE
variants = [variant for variant in variants_on(stem) if variant != "becke"]
sites = [("C1", 0), ("N1", 2), ("H1", 3)]
fig, axes = plt.subplots(1, len(sites), figsize=(12, 3.6), sharey=True)
bar_width = 0.8 / len(variants)
for ax, (label, atom) in zip(axes, sites):
    for k, variant in enumerate(variants):
        ax.bar(np.arange(LMAX + 1) + (k - (len(variants) - 1) / 2) * bar_width, rank_magnitudes(load_variant(stem, variant).Q[atom], LMAX), bar_width,
               color=variant_style(variant)[0], label=variant_style(variant)[1])
    ax.set(title=f"formamide, atom {label}", xlabel="rank $l$", yscale="log")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
axes[0].set_ylabel(r"$|Q_l|$ / $e\,a_0^l$"); axes[-1].legend(fontsize=7)
plt.tight_layout(); plt.show()
"""),
md(r"""
**Analysis.** What the AIM basis does (aug-cc-pVTZ densities):

* **The hydrogens.** With the `gauss` basis the N–H hydrogens of formamide carry hexadecapoles of 0.16–0.21 $e\,a_0^4$;
  with the `slater` basis 0.03, like MBIS (0.02–0.03) and ISA (0.02). A few Gaussians cannot represent the cusp and
  the exponential tail of a hydrogen atom's density, and the atom's shape takes the blame. GISA, also Gaussian, is worse
  (0.23–0.48).
* **The carbon.** With `slater`, the carbon hexadecapole becomes 1.70, close to MBIS (1.48) and far from ISA (0.75) and
  L-ISA/gauss (0.80). The charges move too: $q_{\rm C}$ = 0.53 (slater) against 0.66 (gauss), 0.64 (MBIS), 0.69 (ISA).
* So **neither built-in basis is uniformly closer to ISA**, and changing the L-ISA basis moves the atoms by about as
  much as changing the method. For water the differences are smaller (oxygen charges within 0.04 $e$).
* **set2 fixes both.** Its charges agree with ISA to 0.001 $e$ for both molecules, its hydrogen hexadecapoles are 0.02
  (ISA 0.02), and its carbon hexadecapole is 0.86 (ISA 0.75; gauss 0.80, slater 1.70). Over all atoms and ranks it is
  the closest L-ISA to ISA: largest difference 0.008 for $l \le 3$ and 0.09 for $l = 4$, against 0.08 and 0.51 (gauss)
  or 0.31 and 0.71 (slater). Many Gaussians with a wide spread of exponents can do what a few Gaussians cannot. The price
  is time: L-ISA with set2 needs about 540 iterations for formamide (gauss 165), and about 28 s instead of 6 s. This is
  why set2 is the default L-ISA basis of this tutorial.

Changes of this size are 100 times larger than the grid effects of Section 2. Which of these atoms should we prefer? The
magnitudes alone cannot say: the next sections apply the criteria.

> **Exercise 3.1.** The ISA result is the limit that L-ISA approaches as its basis becomes complete. For each atom of
> formamide, which L-ISA basis gives moments closer to ISA, rank by rank? Write a few lines of code that print
> $\max_\kappa |Q^a_{l\kappa}(\text{L-ISA}) - Q^a_{l\kappa}(\text{ISA})|$ for each atom and rank.
"""),
code(r"""
# Your turn (Exercise 3.1)
"""),
hint(r"""
**What to do.** For each L-ISA basis (`"lisa-gauss"`, `"lisa-slater"`, `"lisa-set2"`) and each atom of formamide, take
the difference between its moments and the ISA moments, and print the largest absolute difference within each rank
$l = 0 \dots 4$.

**Useful objects.** `load_variant(FORMAMIDE, variant)` returns a model; `model.Q[atom]` is the array of moments of one
atom, ordered by rank, and the components of rank $l$ are `model.Q[atom][l*l:(l+1)**2]`. `model.labels` names the atoms.
""", label="Hint: what to do"),
hint(r"""
```python
isa = load_variant(FORMAMIDE, "isa")
for variant in ("lisa-gauss", "lisa-slater", "lisa-set2"):
    model = load_variant(FORMAMIDE, variant)
    for atom, label in enumerate(model.labels):
        difference = np.abs(model.Q[atom] - isa.Q[atom])
        print(variant, label, [round(float(difference[l*l:(l+1)**2].max()), 3) for l in range(LMAX + 1)])
```
""", label="Hint: code"),
hint(r"""
Each small basis has its weak spot: `slater` the heavy atoms, `gauss` the hydrogens. set2 is close to ISA everywhere.
"Closer to ISA" is a meaningful target because ISA is the unconstrained limit that L-ISA approaches as its basis grows.
""", label="Analysis (open after you have tried the exercise)")]

# =============================================================================
cells += [md(r"""
## 4. The basis set of the wavefunction

The density itself depends on the basis set of the Psi4 calculation. Diffuse functions matter most for the tail of the
density, which the higher moments weight heavily ($r^l$), so we expect the hexadecapoles to change most from
aug-cc-pVDZ to aug-cc-pVTZ.

**What:** if aug-cc-pVTZ results are present (`*_avtz` folders), compare them with aug-cc-pVDZ, atom by atom and rank by
rank, for each variant. **Why:** to put the main basis on the same scale as the grid (Section 2) and the AIM basis
(Section 3). If the data are not there yet, the cell prints the commands that make them.
"""),
code(r"""
basis_pairs = [(s, s.replace("_avdz", "_avtz")) for s in MONOMERS if s.endswith("_avdz") and s.replace("_avdz", "_avtz") in MONOMERS]
if not basis_pairs:
    print("No aug-cc-pVTZ data yet. To make them (Psi4 + horton-part), for each monomer:")
    print("   python scripts/run_monomer.py data/xyz/h2o_A_s22_2.xyz --basis aug-cc-pvtz --methods mbis lisa")
    print("   python scripts/robustness_data.py data/moments/h2o_A_s22_2_avtz.fchk --grids fine:150 \\")
    print("          --variants mbis lisa:gauss lisa:slater isa")
for stem_avdz, stem_avtz in basis_pairs:
    print(f"\n{stem_avdz} -> {stem_avtz}: max over atoms |Q_l(aVTZ) - Q_l(aVDZ)|, l = 0..4")
    for variant in [variant for variant in variants_on(stem_avdz) if variant in variants_on(stem_avtz)]:
        model_avdz, model_avtz = load_variant(stem_avdz, variant), load_variant(stem_avtz, variant)
        max_change = [np.max(np.linalg.norm(model_avtz.Q[:, l*l:(l+1)**2] - model_avdz.Q[:, l*l:(l+1)**2], axis=1)) for l in range(LMAX + 1)]
        print(f"   {variant_style(variant)[1]:15s} " + " ".join(f"{x:8.1e}" for x in max_change))
"""),
md(r"""
**Analysis.** From aug-cc-pVDZ to aug-cc-pVTZ the atomic charges, dipoles and quadrupoles change by at most 0.02–0.05 for the
stockholder methods (GISA's charges by 0.16), the octupoles by 0.04–0.10 and the hexadecapoles by 0.13–0.30 (GISA 0.68):
the larger basis improves the tail of the density, and the high moments weight the tail most.

> **Exercise 4.1.** Rank the three effects (grid, AIM basis, main basis) by size for each rank $l$. Which numerical
> choice would you spend computer time on first?
"""),
hint(r"""
**What to do.** No code is needed. Collect the largest change in the moments at each rank from three places: Section 2
(the grid, fine-150 to veryfine-200), Section 3 (the L-ISA basis: between the bases, or between a basis and ISA) and this
section (the main basis, aVDZ to aVTZ). Put them in a small table, rank $l$ against effect, and compare.
""", label="Hint: what to do"),
hint(r"""
For the stockholder methods the grid effect is the smallest, by orders of magnitude, once the grid is "fine". The
AIM basis and the main basis matter more, and their relative size depends on the rank: the higher moments, which weight
the density tails, are the most sensitive to both. Computer time is best spent on the main basis and, for L-ISA, on a
good AIM basis.
""", label="Analysis (open after you have tried the exercise)")]

# =============================================================================
cells += [md(r"""
## 5. Criteria A and B: rank convergence at long range

**The test.** A point charge $q = -1$ (an anion probe, as in ref. [1]) moves along a line away from the molecule. Its
energy is $E(s) = qV(s)$. We know the *exact* potential: `esp_lines.json` holds $V$ computed analytically from the
wavefunction (one-electron integrals over the basis functions, with no grid and no multipole expansion; see
`DensityOnGrid.esp_at`). A multipole model truncated at rank $L$ on each atom gives $E_L(s)$. The error
$\Delta E_L = E_{\rm exact} - E_L$ contains two things: the truncation error (the missing ranks), which falls off as a
power of $1/s$, and the penetration energy, which falls off exponentially. Far away only truncation is left.

The lines: `normal` (perpendicular to the molecular plane through the centroid of the nuclei) and `through-X` (outwards
through atom X), from 1.5 to 10 Å beyond the starting point.

**What:** $|\Delta E_L|$ against distance for $L = 0 \dots 4$ and each variant, for formamide along the normal (the
geometry of ref. [1]) and outwards through O. **Why:** the curves show both regimes: penetration at short range and the
convergence with rank at long range.
"""),
code(r"""
def probe_line(stem, line):
    line_data = json.loads((ROBUSTNESS_DIR / stem / "esp_lines.json").read_text())["lines"][line]
    return np.array(line_data["s_angstrom"]), np.array(line_data["points_bohr"]), np.array(line_data["V_exact"])

def probe_errors(stem, variant, line, probe_charge=-1.0):
    # Delta E_L = q (V_exact - V_L) in kJ/mol, shape (npts, LMAX+1)
    distance, points, V_exact = probe_line(stem, line)
    V_L = np.cumsum(multipole_potential(load_variant(stem, variant), points, by_rank=True), axis=1)
    return distance, probe_charge * (V_exact[:, None] - V_L) * KJ

stem = FORMAMIDE
variants = variants_on(stem)
for line in ("normal", "through-O1"):
    fig, axes = plt.subplots(1, len(variants), figsize=(2.6 * len(variants), 3.4), sharey=True)
    for ax, variant in zip(axes, variants):
        distance, energy_error = probe_errors(stem, variant, line)
        for L in range(LMAX + 1):
            ax.semilogy(distance, np.abs(energy_error[:, L]), label=f"L = {L}", color=plt.cm.viridis(L / LMAX))
        ax.set(title=variant_style(variant)[1], xlabel="distance / Å", ylim=(1e-4, 3e2))
    axes[0].set_ylabel(r"$|\Delta E_L|$ / kJ mol$^{-1}$"); axes[-1].legend(fontsize=7)
    fig.suptitle(f"formamide: probe charge along '{line}'"); plt.tight_layout(); plt.show()
"""),
md(r"""
**Analysis.** Two regimes are visible in every panel: at short range the curves fall steeply (exponentially: penetration) and lie
close together; further out they separate and decay as powers of $1/s$, and each extra rank lowers them. The sharp dips
are places where $\Delta E_L$ changes sign (truncation error and penetration of opposite sign); they carry no meaning.
Becke's $L = 1$ curve stands out: its atomic dipoles make the potential *worse* than its charges alone.

**What:** a single number per variant and rank: the rms error $\Delta E_L$ over all points beyond 4 Å on all lines,
for both monomers. **Why:** criterion A is the $L = 4$ column; criterion B is how fast the row falls.
"""),
code(r"""
def far_rms(stem, variant, smin=4.0):
    lines = json.loads((ROBUSTNESS_DIR / stem / "esp_lines.json").read_text())["lines"]
    errors = []
    for line in lines:
        distance, energy_error = probe_errors(stem, variant, line)
        errors.append(energy_error[distance >= smin])
    return np.sqrt(np.mean(np.vstack(errors)**2, axis=0))

for stem in [WATER, FORMAMIDE]:
    print(f"\n{stem}: rms of Delta E_L beyond 4 Å, kJ/mol (probe charge -1)")
    print(f"{'variant':16s}" + "".join(f"{'L = ' + str(L):>10s}" for L in range(LMAX + 1)))
    for variant in variants_on(stem):
        print(f"{variant_style(variant)[1]:16s}" + "".join(f"{x:10.3f}" for x in far_rms(stem, variant)))
"""),
md(r"""
**Analysis.**

* **Criterion A.** At $L = 4$ every model, Becke included, reproduces the exact potential beyond 4 Å to about
  0.01 kJ/mol. That is the sum rule at work: all of them have the right molecular moments. Long-range accuracy at high
  rank does not discriminate.
* **Criterion B.** The stockholder models are converged to about 0.03 kJ/mol (water) at $L = 2$ and need $L = 3$ for
  formamide (0.08–0.14 kJ/mol at $L = 2$, about 0.01 at $L = 3$). Becke needs one more rank: 0.08 (water) and 0.20
  (formamide) at $L = 2$, and its charges alone are 3–6 times worse than the stockholder charges. Within the stockholder
  family the differences are small (hundredths of a kJ/mol); ISA, L-ISA/set2, L-ISA/gauss and GISA are marginally ahead
  of MBIS and L-ISA/slater.

**The same test with a real partner.** **What:** the dimer energies $U_L$ against SAPT(DFT) $E^{(1)}_{\rm elst}$ at
$f = 1.5$ and 2.0 (penetration small) for every variant available for both monomers. **Why:** the probe charge tests
one monomer; the dimer tests the product of two models.
"""),
code(r"""
DIMERS = {"water": (WATER, f"h2o_B_s22_2_{CODE}", f"sapt_water_dimer_{CODE}"),
          "formamide": (FORMAMIDE, f"formamide_B_s22_4_{CODE}", f"sapt_formamide_dimer_{CODE}")}

def dimer_scan(name, variant):
    # U_L (kJ/mol) for L = 0..LMAX at every scan point, and the SAPT(DFT) data
    monomer_a, monomer_b, sapt_file = DIMERS[name]
    sapt_scan = load_sapt(ROOT / "data/reference" / f"{sapt_file}.json")
    model_a, model_b = load_variant(monomer_a, variant), load_variant(monomer_b, variant)
    U = np.array([[interaction_energy(model_a, model_b.translate(shift), lmax=L) for L in range(LMAX + 1)] for shift in sapt_scan["shift_bohr"]])
    return U * KJ, sapt_scan

for name, (monomer_a, monomer_b, _) in DIMERS.items():
    variants = [variant for variant in variants_on(monomer_a) if variant in variants_on(monomer_b)]
    for f_value in (1.5, 2.0):
        print(f"\n{name}, f = {f_value}: U_L - E1elst (kJ/mol)")
        for variant in variants:
            U, sapt_scan = dimer_scan(name, variant)
            i_scan = int(np.argmin(np.abs(np.asarray(sapt_scan["R_factor"]) - f_value)))
            print(f"   {variant_style(variant)[1]:15s}" + "".join(f"{x:9.3f}" for x in U[i_scan] - sapt_scan["elst1"][i_scan] * KJ))
""")]

cells += [md(r"""
**Analysis.** A warning about the dimer numbers. At $f = 1.5$ every model is still 0.3 kJ/mol (water) or 1.5 kJ/mol (formamide) from
SAPT(DFT) at $L = 4$: penetration has not gone away. And Becke at $L = 2$ or 3 is *closer* to SAPT(DFT) than any
stockholder model, for both dimers. That is not a virtue: its truncation error happens to cancel the penetration
energy at these distances, and the cancellation disappears when a rank is added. Agreement with a reference at a few
geometries is not a criterion for a model (compare the single-centre formamide energies of Notebook 3, Section 5).
This is why the tests here use the *convergence* of a model with rank, and the exact monomer potential (no partner, no
basis-set mismatch) for criterion A.
""")]

# =============================================================================
cells += [md(r"""
## 6. Criterion C: rank convergence of the penetration energy

At short range the error $\Delta E_L$ of a good model should be dominated by penetration, which (i) decays
exponentially, so that $\ln|\Delta E_L|$ is a straight line against distance, and (ii) does not depend on $L$, once
the expansion has converged at the corresponding long-range distance. If the curves for different $L$ fan out at short
range, the atomic moments are not describing the atoms' densities well, and the model's "penetration energy" is partly
an artefact of truncation.

**What:** $\ln|\Delta E_L|$ for the probe charge over 1.5–3.5 Å, for $L = 1 \dots 4$ and each variant (formamide, normal
line and through N). **Why:** this is the test of Figure 3 of ref. [1], where it separated BS-ISA (curves on top of
each other, straight) from GDMA (curves spread, even of different sign).
"""),
code(r"""
stem = FORMAMIDE
variants = variants_on(stem)
for line in ("normal", "through-N1"):
    fig, axes = plt.subplots(1, len(variants), figsize=(2.6 * len(variants), 3.4), sharey=True)
    for ax, variant in zip(axes, variants):
        distance, energy_error = probe_errors(stem, variant, line)
        close = distance <= 3.5
        for L in range(1, LMAX + 1):
            ax.plot(distance[close], np.log(np.abs(energy_error[close, L])), label=f"L = {L}", color=plt.cm.viridis(L / LMAX))
        ax.set(title=variant_style(variant)[1], xlabel="distance / Å")
    axes[0].set_ylabel(r"$\ln|\Delta E_L / {\rm kJ\,mol^{-1}}|$"); axes[-1].legend(fontsize=7)
    fig.suptitle(f"formamide: penetration error of a probe charge along '{line}'"); plt.tight_layout(); plt.show()
"""),
md(r"""
**Analysis.** Along the normal to formamide, the ISA and L-ISA/set2 curves for different $L$ lie close together and are straight
(exponential). The MBIS and L-ISA/slater curves fan out from the start, and Becke's are spread widely. Through N,
close to the atoms, every model shows some spread. The summary after the next two cells puts numbers on this.
"""),
md(r"""
**What:** the same test for the dimers: $E_{\rm pen}(L) = E^{(1)}_{\rm elst} - U_L$ against the centre-of-mass distance,
for each variant. **Why:** here the reference is SAPT(DFT), and both molecules penetrate each other.
"""),
code(r"""
fig, axes = plt.subplots(2, 1 + len(variants_on(FORMAMIDE)), figsize=(16, 6.4), sharex="row", sharey="row",
                         squeeze=False)
for row, name in enumerate(DIMERS):
    monomer_a, monomer_b, _ = DIMERS[name]
    variants = [variant for variant in variants_on(monomer_a) if variant in variants_on(monomer_b)]
    for ax, variant in zip(axes[row], variants):
        U, sapt_scan = dimer_scan(name, variant)
        R = np.asarray(sapt_scan["R_com_bohr"]) * BOHR_TO_ANGSTROM
        E_pen = np.asarray(sapt_scan["elst1"])[:, None] * KJ - U
        in_range = np.asarray(sapt_scan["R_factor"]) <= 1.5
        for L in range(LMAX + 1):
            ax.plot(R[in_range], np.log(np.abs(E_pen[in_range, L])), "o-", ms=3, color=plt.cm.viridis(L / LMAX), label=f"L = {L}")
        ax.set_title(f"{name}: {variant_style(variant)[1]}", fontsize=9)
    for ax in axes[row, len(variants):]:
        ax.set_visible(False)
    axes[row, 0].set_ylabel(r"$\ln|E_{\rm pen}(L)|$")
for ax in axes[1]:
    ax.set_xlabel("R / Å")
axes[0, 0].legend(fontsize=7); plt.tight_layout(); plt.show()
"""),
md(r"""
**Analysis.** For the dimers every stockholder model gives straight lines with nearly the same slope. For water the curves for
$L \ge 2$ lie on top of each other; for formamide they come together by $L = 3$–4. Becke's curves for different $L$ are
spread over a factor of e or more: its "penetration energy" depends on where the expansion is cut.
"""),
md(r"""
**What:** two numbers per variant from the formamide dimer: the change of $E_{\rm pen}$ at equilibrium ($f = 1$) from
$L = 2$ to 4 and from $L = 3$ to 4, and the decay constant $\beta$ of the $L = 4$ penetration energy fitted over
$0.9 \le f \le 1.5$. **Why:** the first two measure criterion C (insensitivity to rank); $\beta$ checks that the
exponential decay is the same for all models, as it should be if it is a property of the densities.
"""),
code(r"""
print("formamide dimer: E_pen(f = 1) for L = 0..4 (kJ/mol); change L2->4 and L3->4; fitted beta of E_pen(L = 4)")
monomer_a, monomer_b, _ = DIMERS["formamide"]
for variant in [variant for variant in variants_on(monomer_a) if variant in variants_on(monomer_b)]:
    U, sapt_scan = dimer_scan("formamide", variant)
    f = np.asarray(sapt_scan["R_factor"]); R_bohr = np.asarray(sapt_scan["R_com_bohr"])
    E_pen = np.asarray(sapt_scan["elst1"])[:, None] * KJ - U
    i_eq = int(np.argmin(np.abs(f - 1.0)))
    in_range = (f >= 0.9) & (f <= 1.5)
    beta = -np.polyfit(R_bohr[in_range], np.log(np.abs(E_pen[in_range, 4])), 1)[0]
    print(f"   {variant_style(variant)[1]:15s}" + "".join(f"{x:8.2f}" for x in E_pen[i_eq]) +
          f"   |  {E_pen[i_eq, 4] - E_pen[i_eq, 2]:+6.2f} {E_pen[i_eq, 4] - E_pen[i_eq, 3]:+6.2f}   beta = {beta:.2f} bohr^-1")
"""),
md(r"""
**Analysis.** What criterion C says (aug-cc-pVTZ, default grid):

* **Becke fails it**, as GDMA did in ref. [1]: for the formamide dimer its penetration energy at equilibrium goes
  $-38.8, -21.4, -24.8$ kJ/mol for $L = 2, 3, 4$, and for both dimers the curves for different $L$ are spread over a factor of
  e or more. Its "penetration energy" depends on where the expansion is cut.
* **All the stockholder models pass it** qualitatively for the dimers: straight lines, the same $\beta$ (1.65–1.67
  bohr$^{-1}$), and for water the curves for $L \ge 2$ on top of each other.
* **The probe charge along the normal to formamide** (the direction of ref. [1]) separates them further. For ISA and
  L-ISA/set2 the curves for $L = 1$ and 2 coincide and those for $L = 3$ and 4 lie just below them, all straight; for
  L-ISA/gauss they coincide out to about 2.3 Å. For MBIS and L-ISA/slater they fan out from the start, each rank lowering
  the "penetration" error by roughly a factor of e (GISA's $L = 1$ curve breaks away beyond 2 Å): part of what these
  models call penetration in this direction is truncation error, i.e. their atoms are less compact out of the molecular
  plane. In the plane, close to the atoms (`through-N1`), every model shows some spread.
* **Quantitatively they fall into two groups, and the AIM basis decides the group.** For formamide at equilibrium,
  going from $L = 3$ to 4 still changes $E_{\rm pen}$ by 1.4 (MBIS) and 1.6 kJ/mol (L-ISA/slater), but by 0.5–0.8 kJ/mol
  for L-ISA/gauss, L-ISA/set2, ISA and GISA. The two models with the large carbon hexadecapole of Section 3 are the two
  that converge slowest. The Gaussian bases, whose hydrogens looked worse in Section 3, converge faster here: the large H
  hexadecapoles contribute little to the energy, while the carbon's contributes a lot. Within each group, do not read
  too much into the order: Section 8 shows why.
"""),
md(r"""
## 7. A scorecard, and what it does and does not tell us

**What:** one table that collects the three criteria for each variant: the long-range error of the probe charge at
$L = 4$ (A) and at $L = 1$ and 2 (B), worst of the two molecules; and the change of the formamide dimer's penetration
energy at equilibrium from $L = 2$ to 4 and from 3 to 4 (C). **Why:** to see the whole picture at once, and to have a table that fills itself in when new variants
(set2) or new densities (aVTZ) are added.
"""),
code(r"""
print("kJ/mol" + " " * 10 + f"{'A: far, L=4':>12s}{'B: far, L=1':>12s}{'B: far, L=2':>12s}"
      f"{'C: |dE_pen| 2->4':>18s}{'C: |dE_pen| 3->4':>18s}")
monomer_a, monomer_b, _ = DIMERS["formamide"]
for variant in [variant for variant in variants_on(monomer_a) if variant in variants_on(monomer_b)]:
    far_errors = np.maximum(far_rms(WATER, variant), far_rms(FORMAMIDE, variant))   # worst of the two molecules
    U, sapt_scan = dimer_scan("formamide", variant)
    i_eq = int(np.argmin(np.abs(np.asarray(sapt_scan["R_factor"]) - 1.0)))
    # E_pen(L) = E1elst - U_L, so E_pen(4) - E_pen(L) = U_L - U_4
    print(f"{variant_style(variant)[1]:16s}{far_errors[4]:12.3f}{far_errors[1]:12.3f}{far_errors[2]:12.3f}{abs(U[i_eq, 2] - U[i_eq, 4]):18.2f}{abs(U[i_eq, 3] - U[i_eq, 4]):18.2f}")
"""),
md(r"""
**Analysis: reading the scorecard.**

* The criteria separate a geometric partitioning (Becke) from the stockholder methods clearly, as they separated GDMA
  from BS-ISA for graphene [1]. They are a principled, external way to rank models whose atoms cannot be measured.
* Within the stockholder family the differences are real but modest, and they come in **groups, not a strict order**.
  On the last step of criterion C ($L = 3 \to 4$), for formamide at $f$ = 0.9–1.2 and with either basis set, the change
  is about twice as large for MBIS and L-ISA/slater (1.4–2.6 kJ/mol at $f \le 1$) as for ISA, L-ISA/set2, L-ISA/gauss
  and GISA (0.5–1.3 kJ/mol), and the probe charge along the normal agrees. The order *within* each group depends on the
  geometry, the grid and the step chosen: from $L = 2$ to 4 all the stockholder models change by 5.5–6.6 kJ/mol, and
  then ISA and L-ISA/set2 come first and GISA and L-ISA/gauss last, against 14.1 for Becke. For water, no stockholder
  model is distinguishable from another. The two models built from Slater-type pro-atoms, MBIS and L-ISA/slater, behave
  alike throughout.
* **The AIM basis.** Of the three L-ISA bases, only set2 is good on every count: it is closest to ISA in the moments
  (Section 3), it fixes the hydrogens of `gauss` and the carbon of `slater`, and on criterion C it is in the better group,
  with ISA, on every step. The basis is not a detail: with `slater`, L-ISA scores like MBIS; with set2, like ISA.
* **What the criteria do not do:** they do not make the atomic moments observable, and they do not tell us that one
  model is "true". They tell us which model describes the electrostatics most economically and most consistently, and
  that is what a model is for.
* **Caveats.** Two small molecules and one basis set. The probe-charge test uses the monomer's own exact potential; the
  dimer test uses SAPT(DFT), which also contains small differences between dimer- and monomer-basis densities. Before
  drawing conclusions for your own system, run the same tests on it (Exercise 7.2).

> **Exercise 7.1 (compute mode: design your own AIM basis).** Which functions of set2 matter? Copy
> `data/lisa_bases/set2.json` to `data/lisa_bases/set2_trimmed.json` and remove the most diffuse function (0.125) of
> every element, or the two tightest. Run
> `python scripts/robustness_data.py data/precomputed/{h2o,formamide}_{A,B}_s22_*_avtz.fchk --grids fine:150 --variants lisa:data/lisa_bases/set2_trimmed.json --no-esp`
> and rerun this notebook (the new variant appears as `lisa-set2_trimmed`). Which moments and which criteria change?

> **Exercise 7.2 (your own molecule).** Make an fchk file for a molecule of your choice (Notebook 1 or
> `scripts/run_monomer.py`), run `scripts/robustness_data.py` on it, and apply the probe-charge tests of Sections 5 and 6.
> Do the conclusions for formamide hold?

> **Exercise 7.3.** Criterion B depends on the distance range (beyond 4 Å), criterion C on the geometry ($f = 1$). Change
> them in the scorecard cell. Which conclusions are robust to these choices, and which are not?
"""),
code(r"""
# Your turn (Exercises 7.1-7.3)
"""),
hint(r"""
**What to do.**

* **7.1 (compute mode).** Make a trimmed copy of the set2 basis file and run the command in the exercise. In the copy, the
  lists `"orders"`, `"exponents"` and `"initials"` of each element must keep the same length (remove the same entry from
  all three), and the initial populations should still add up to about $Z$. Then rerun this notebook and compare the
  new variant with `lisa-set2` in every table.
* **7.2 (compute mode).** Follow Notebook 1 or Notebook 4 (Section 6) to make the fchk file, then
  `scripts/robustness_data.py` (without `--no-esp`, so that the probe lines are made), and rerun Sections 5 and 6 with
  your stem.
* **7.3.** Change the settings of the scorecard: the distance beyond which criterion B is measured, and the scan point of
  criterion C. See which rows change order.

**Useful objects.** `far_rms(stem, variant, smin=...)` is criterion B: the rms error beyond `smin` Å. In the scorecard
cell the scan point of criterion C is the `1.0` in `np.abs(... - 1.0)`; try 0.9 and 1.2.
""", label="Hint: what to do"),
hint(r"""
For 7.3, copy the scorecard cell and change two things:

```python
SMIN, F_C = 5.0, 0.9                  # try smin = 3, 5, 6 and f = 0.9, 1.2
monomer_a, monomer_b, _ = DIMERS["formamide"]
for variant in [v for v in variants_on(monomer_a) if v in variants_on(monomer_b)]:
    far_errors = np.maximum(far_rms(WATER, variant, smin=SMIN), far_rms(FORMAMIDE, variant, smin=SMIN))
    U, sapt_scan = dimer_scan("formamide", variant)
    i_scan = int(np.argmin(np.abs(np.asarray(sapt_scan["R_factor"]) - F_C)))
    print(f"{variant_style(variant)[1]:16s}{far_errors[4]:10.3f}{far_errors[1]:10.3f}{far_errors[2]:10.3f}"
          f"{abs(U[i_scan, 2] - U[i_scan, 4]):10.2f}{abs(U[i_scan, 3] - U[i_scan, 4]):10.2f}")
```
""", label="Hint: code"),
hint(r"""
Some conclusions survive any reasonable change of settings: Becke fails at every distance range and geometry, and the
stockholder methods fall into the same groups. The order within a group does not survive. Any ranking should come with
the measure and the settings that produced it.
""", label="Analysis (open after you have tried the exercise)")]

# =============================================================================
cells += [md(r"""
## 8. Discussion: how should a partitioning scheme be judged?

### 8.1 What criterion C measures, and what it does not

Criterion C has two parts, and it is worth separating them.

* **The number at one geometry.** Since $E_{\rm pen}(L) = E^{(1)}_{\rm elst} - U_L$, the change from one rank to the
  next is
  $$E_{\rm pen}(4) - E_{\rm pen}(3) = U_3 - U_4 ,$$
  minus the rank-4 contribution to the multipole energy. The SAPT(DFT) reference **cancels**: at a fixed geometry the
  scalar of the scorecard is simply rank convergence (criterion B), measured at short range rather than at long range.
  It is a useful number, but it is not new information about penetration.
* **The shape with distance.** What only criterion C tests is how $\ln|E_{\rm pen}(L)|$ depends on the separation:
  a straight line (exponential decay, as the overlap of two densities should give), with the same slope and nearly
  the same intercept for every $L$. That needs the reference and several geometries, and it is this part that
  separated Becke from the stockholder models so clearly in Section 6, and GDMA from BS-ISA in ref. [1].

Because the scalar is a difference of two small numbers, its ranking of similar models is fragile:

* it depends on the **step** ($3 \to 4$ and $2 \to 4$ order the stockholder models differently, Section 7);
* on the **grid** (Section 2: on the aug-cc-pVDZ grids the $3 \to 4$ value for MBIS moves by 0.04 kJ/mol and that for
  L-ISA/gauss by 0.09, three times the gap between L-ISA/gauss and L-ISA/set2 at aug-cc-pVTZ);
* less on the **geometry** than one might fear: for formamide (table below) the $3 \to 4$ order is the same from
  $f = 0.8$ to 1.3 and changes only at long range, where every value is below 0.25 kJ/mol;
* on the **molecule**: for the water dimer the stockholder models have rank-4 terms of about 0.1 kJ/mol or less (up to
  0.24 at $f = 0.8$), of mixed sign, and their order changes from one geometry to the next: the criterion cannot tell
  them apart;
* and a small rank-4 term need not mean compact atoms. It is a sum over pairs of sites, and contributions of different
  sign can cancel. GISA's very small value for formamide is partly of this kind (look at its site moments in Section 3).

So the defensible statement is about **groups**: Becke fails; MBIS and L-ISA/slater converge visibly more slowly for
formamide; ISA, L-ISA/set2, L-ISA/gauss and GISA are comparable. That this observation about the scalar was not
anticipated is itself a lesson: a criterion that seems to measure one thing (penetration) may, on inspection, measure
something else (rank convergence) in one of its parts.

**What:** the rank-4 contribution $U_3 - U_4$ for both dimers at every stored geometry, and the rank of each variant at
each geometry. **Why:** to see directly which conclusions survive a change of geometry and of molecule.
"""),
code(r"""
for name in DIMERS:
    monomer_a, monomer_b, _ = DIMERS[name]
    variants = [variant for variant in variants_on(monomer_a) if variant in variants_on(monomer_b)]
    scans = {variant: dimer_scan(name, variant) for variant in variants}
    f = np.asarray(scans[variants[0]][1]["R_factor"])
    scan_points = [k for k, x in enumerate(f) if x <= 1.5]
    print(f"{name} dimer: U_3 - U_4 = E_pen(4) - E_pen(3) in kJ/mol (rank among the stockholder models in brackets)")
    print(" " * 16 + "".join(f"{'f = %.2f' % f[k]:>14s}" for k in scan_points))
    pen_changes = {variant: np.array([scans[variant][0][k, 3] - scans[variant][0][k, 4] for k in scan_points]) for variant in variants}
    stockholder_variants = [variant for variant in variants if not variant.startswith("becke")]
    ranks = {variant: np.zeros(len(scan_points), int) for variant in stockholder_variants}
    for j in range(len(scan_points)):
        for rank, variant in enumerate(sorted(stockholder_variants, key=lambda variant: abs(pen_changes[variant][j])), start=1):
            ranks[variant][j] = rank
    for variant in variants:
        row = "".join(f"{x:9.3f}" + (f" ({ranks[variant][j]})  " if variant in ranks else "      ")
                      for j, x in enumerate(pen_changes[variant]))
        print(f"   {variant_style(variant)[1]:13s}{row}")
    print()
"""),
md(r"""
**Analysis.** For formamide the order of the stockholder models is the same at every geometry up to $f = 1.3$, and only the very small
values at long range change places. For water every value is about 0.1 kJ/mol or less, of mixed sign, and the order
changes from one geometry to the next: the criterion cannot single out a model.
"""),
md(r"""
### 8.2 The big picture: where are distributed multipoles used, and what does each use demand?

A model is good or bad *for something*. Before asking which partitioning is best, it is worth listing what models of
the electrostatic interaction are used for, because the demands differ, and a criterion that is decisive for one use
may be irrelevant for another.

| Application | What the electrostatic model must deliver | Demands on the model |
|---|---|---|
| Biomolecular and general-purpose force fields (fixed charges; AMOEBA-type multipoles) [9, 18] | Condensed-phase energies and structures, averaged over many conformations | Charge-only (or rank ≤ 2) models that most simulation codes accept; transferability between residues and molecules; stability to conformation; cheap to derive for thousands of molecules; consistent with polarization and the other terms |
| Crystal-structure prediction and lattice energies of organic molecules [17] | Relative lattice energies to 1–2 kJ/mol, across polymorphs that may differ in conformation | High rank (often 4) on atoms; conformation-dependent models; the effect of the crystal environment (polarization) on the moments |
| Accurate ab initio potentials for small systems (clusters, spectroscopy, virial coefficients) [6, 29] | Energies to about 1 % over the whole surface | Fast convergence with rank, penetration (damping) and induction treated consistently with the multipoles; the partitioning used for all terms (electrostatics, polarizabilities, dispersion, repulsion) |
| Transferable, physics-based force fields from SAPT (liquids, MOFs, ionic liquids) [15] | Liquid and adsorption properties without empirical fitting | Atoms with well-defined (exponential) density tails for the short-range terms; transferability; a modest number of parameters |
| Embedding and machine-learned potentials with explicit long-range electrostatics | Long-range energies for a short-range model that is learned from data | Moments that vary smoothly with geometry and environment and can be predicted; usually charges, sometimes dipoles |
| Analysis and interpretation (charge transfer, reactivity, comparison of molecules) | Chemical insight | Charges that behave as chemists expect and are stable to the basis set |

Two observations. First, **most applications constrain the form of the model** (rank, number of sites, which codes can
use it) before any question of accuracy. Second, **most of them need the model at more than one geometry**: the
demands are about families of molecules and conformations, not about one structure.

### 8.3 What comes before the partitioning

The partitioning is the last step of a chain, and the earlier steps can matter more:

* **The wavefunction.** The level of theory (HF, DFT with or without an asymptotic correction, coupled cluster)
  changes the molecular moments, typically by 5–10 % between HF and a correlated method, and it changes the density
  tail (Section 9, and Notebook 1, Section 3). No partitioning can repair the density it is given.
* **The basis set.** Section 4: the moments change from aug-cc-pVDZ to aug-cc-pVTZ, and some partitionings (the
  original DMA [7]) have no basis-set limit at all.
* **The choice of conformation.** Which conformer, and which geometry: gas-phase optimised, taken from a crystal, or
  from a simulation? The moments of a flexible molecule depend on its torsions, sometimes strongly.
* **The sampling of conformations.** If the molecule is flexible, which conformations are included when the model is
  derived, and with what weights (a Boltzmann average at which temperature, in which phase)?
* **The modelling of conformational effects.** A rigid model per conformer; one model averaged over conformations;
  moments defined in local axis frames so that they rotate with each fragment (the basis of transferability); or
  moments that are interpolated or learned as functions of the geometry (for example the kriging models of Popelier
  and co-workers [27]).
* **The environment.** Moments in a crystal or a liquid are polarized by the neighbours. Either the model includes
  polarization explicitly (distributed polarizabilities [16]), or the moments are computed in a model environment
  (a polarizable continuum), or the error is absorbed in fitting.

For the two rigid molecules of this notebook the differences between the stockholder schemes are of the order of
0.1–1 kJ/mol at the dimer minima; the effect of the basis set (Section 4) or a change of conformation can easily be
larger. A partitioning is therefore not judged only by its own errors, but by whether it **amplifies or damps** the
uncertainties of the earlier steps: a scheme whose moments are unstable to the basis set, the grid or a small change
of geometry makes every one of those choices matter more.

### 8.4 Charge-only models and off-atom sites

Most simulation codes accept only point charges, sometimes with extra *virtual* (off-atom) sites. The stockholder
partitionings give atoms with dipoles and quadrupoles (lone pairs, $\pi$ density, $\sigma$-holes), and truncating
them to charges throws these away. What can be done?

* **Use the atomic charges alone.** The $L = 0$ column of Section 5. How good this is depends on the partitioning:
  schemes with large charges and small atomic dipoles do best. Some schemes were designed or tuned for exactly this
  purpose (DDEC6 [14]).
* **Fit charges to the potential** (CHELPG [23], RESP [9]). The fit is global and ill-conditioned for buried atoms,
  and the charges vary strongly with conformation; RESP's restraints were introduced to tame this.
* **Add off-atom sites.** TIP4P's M site and TIP5P's lone-pair sites for water [19, 20], extra points for the
  $\sigma$-hole of a halogen. These sites are usually placed by hand and fitted to the potential.
* **Convert each atom's multipoles into a few local charges.** Every density-based partitioning gives each atom its own
  density, and therefore its own moments, so the conversion can be done **atom by atom**. This is well conditioned, unlike
  the global fit, and it carries over whatever transferability the atoms have [21, 22].

The simplest such conversion is a single displaced charge. An atom with charge $q$ and dipole $\boldsymbol\mu$ has no
dipole about the point $\mathbf r_a + \boldsymbol\mu/q$, so a charge $q$ placed there reproduces both. The quadrupole
changes by $O(q\,d^2)$, which is small if the displacement $d = |\boldsymbol\mu|/|q|$ is small. **The method fails for
nearly neutral atoms**, where $d$ becomes very large.

**What:** the far-field error (rms beyond 4 Å, as in Section 5) of three models of each variant: the full rank-4 model;
the atomic charges at the nuclei; and the atomic charges displaced by $\boldsymbol\mu/q$. The cell also prints the
displacements. **Why:** to see which partitionings lend themselves to charge-only models, and where the simplest
off-atom construction breaks down.
"""),
code(r"""
def dipoles_xyz(model):
    # Stone order of the rank-1 components: Q10 = mu_z, Q11c = mu_x, Q11s = mu_y
    return np.column_stack([model.Q[:, 2], model.Q[:, 3], model.Q[:, 1]])

def far_rms_model(stem, model, smin=4.0):
    # rms of q (V_exact - V_model) for a probe charge q = -1, beyond smin (angstrom) on all probe lines, for any model
    # (all ranks summed)
    errors = []
    for line_data in json.loads((ROBUSTNESS_DIR / stem / "esp_lines.json").read_text())["lines"].values():
        distance = np.array(line_data["s_angstrom"])
        points, V_exact = np.array(line_data["points_bohr"]), np.array(line_data["V_exact"])
        errors.append(-(V_exact - multipole_potential(model, points, by_rank=True).sum(axis=1))[distance >= smin] * KJ)
    return float(np.sqrt(np.mean(np.concatenate(errors)**2)))

for stem in [WATER, FORMAMIDE]:
    print(f"\n{stem}: rms error beyond 4 Å (kJ/mol, probe charge -1), and displacements |mu/q| (Å)")
    print(f"{'variant':16s}{'rank 4':>8s}{'charges':>9s}{'displaced':>11s}   displacements")
    for variant in variants_on(stem):
        model = load_variant(stem, variant)
        charges = model.Q[:, 0]
        displacement = dipoles_xyz(model) / charges[:, None]
        charges_only_model = SiteMultipoles.from_point_charges(charges, model.positions, lmax=model.lmax)
        displaced_model = SiteMultipoles.from_point_charges(charges, model.positions + displacement, lmax=model.lmax)
        displacement_length = np.linalg.norm(displacement, axis=1) * BOHR_TO_ANGSTROM
        print(f"{variant_style(variant)[1]:16s}{far_rms_model(stem, model):8.3f}{far_rms_model(stem, charges_only_model):9.3f}"
              f"{far_rms_model(stem, displaced_model):11.3f}   " + " ".join(f"{label}:{x:.2f}" for label, x in zip(model.labels, displacement_length)))
"""),
md(r"""
**Analysis** (aug-cc-pVTZ).

* **Charges alone** are poor for water with every model: about 2.1–2.6 kJ/mol rms beyond 4 Å, against about 0.002 at
  rank 4 (0.8–1.0 against 0.005 for formamide). ISA, L-ISA/set2 and L-ISA/gauss are the best of the stockholder models here, and Becke is three times worse
  (its charges are small, $-0.16$ on O, and its atomic dipoles are large).
* **One displaced charge per atom** removes most of that error for water (to 0.5–0.6 kJ/mol). The displacements are
  small, 0.12–0.14 Å for O and 0.04 Å for H, so these are sensible off-atom sites. The remaining error is the oxygen
  quadrupole, which is what TIP5P's lone-pair sites describe.
* **The order changes with the form of the model and with the molecule.** For water, with charges alone the ISA-like
  schemes are best; with displaced charges MBIS, L-ISA/slater and GISA are marginally better, because their atomic
  dipoles are larger and the displacement recovers more. For formamide, L-ISA/slater has the best charges alone
  (0.79 kJ/mol), and ISA and L-ISA/set2 the best displaced charges (0.58). "Which partitioning is best" depends on what the model will be truncated to, which
  is the point of Section 8.2.
* **The construction fails for the nearly neutral formyl hydrogen** of formamide (H3, $q \approx 0$): its displacement
  is 0.9–36 Å, depending on the scheme, which is meaningless. Its effect on the potential is small only because its
  charge is so small. A practical scheme must handle such atoms differently, for example by keeping them at the
  nucleus or by using two charges for the dipole. Becke fails for most atoms.
* **Which partitionings can be used for off-atom sites, then?** Any scheme that gives atomic densities can, atom by
  atom. The useful ones are those whose atomic moments converge quickly and whose charges are not near zero for
  chemically important atoms: compact atoms need few, nearby off-atom sites. Partitioning with pro-atoms placed at
  non-nuclear sites (bond centres, lone pairs) is also conceivable, but it is not explored here.

### 8.5 Criteria that have been used to compare partitioning schemes

Distributed multipoles, like atomic charges, are not observables, so every comparison of schemes needs an external
criterion. Many have been used, and most can be phrased as a kind of **robustness** or **economy**. The list below is
not complete, and the references are entry points rather than a review.

| Criterion | The question it asks | Some references | Where in this tutorial |
|---|---|---|---|
| Reproduction of the electrostatic potential | Do the moments give the molecule's own potential outside it, and how well at each rank? | [6, 9] | Notebook 2; Section 5 |
| Rank convergence (long and short range) | How quickly does the expansion converge, and is the short-range error penetration rather than truncation? | [1, 3] | Sections 5–6 |
| Main basis set | Do the moments settle down as the basis grows, and is there a basis-set limit at all? (The original DMA had none for diffuse bases; GDMA2 was introduced to fix this.) | [7, 8] | Section 4 |
| Numerical choices | Grid, AIM basis, convergence threshold: are the results stable to the parts of the method that are not physics? | [2, 3] | Sections 2–3 |
| Conformational sensitivity | Do the moments of a fragment stay nearly the same when a distant torsion changes? ESP-fitted charges are known to vary strongly here, which motivated RESP. | [9, 17] | Exercise 8.1 |
| Transferability across chemical space | Is a methyl group in ethane like one in propane? A model that transfers can be tabulated and reused, which is the basis of force fields. | [10, 11, 14, 15] | Exercise 8.2 |
| Reduction to simpler models | Do the moments lend themselves to charge-only or off-atom-site models that the target code can use? | [21, 22] | Section 8.4 |
| Physically correct atoms | Do the atomic densities have the right shape, for instance exponential tails with the right decay? This matters when the same atoms are used for the short-range terms. | [15, 24–26] | Section 9 |
| Chemical sense | Are the charges consistent with electronegativity, and do they behave as expected along a series? | [8, 14] | Section 3 (the moments themselves) |
| Uniqueness and convergence | Does the partitioning have a unique solution, and does the algorithm find it reliably? (ISA converges slowly; L-ISA is a convex problem.) | [2, 4, 13] | Notebook 3 |
| Use beyond electrostatics | Does the same partitioning give good distributed polarizabilities, dispersion coefficients and overlap (repulsion) models? A partitioning used for all terms of a force field must work for all of them. | [15, 16] | Notebook 3 (polarizabilities) |
| Cost | Can it be done for the molecules one cares about, and for many conformations? | | Notebook 4 |

**A remark on mathematical frameworks.** Several partitionings can be derived from a principle: the Hirshfeld family
minimises the information lost when the free atoms form the molecule [12, 13], and atoms can be defined to be maximally
transferable [11]. These frameworks are elegant and may prove useful, but there is no a priori reason to expect any
particular mathematical construction, however elegant, to give useful models. The logic runs the other way. If we can
say quantitatively what we mean by "simple" and "robust" (a low rank for a given accuracy, small changes with basis set
and conformation, transferability to within a stated tolerance), then we can test frameworks against those measures
and choose one that delivers them. That is why this notebook concentrates on measurable criteria.

Two further points stand out. First, the criteria form a **vector, not a score**: a model may be best on convergence
and worst on conformational stability, and Section 8.4 showed that even the ranking on one criterion depends on the
form the model will take. The weights come from the application (Section 8.2). Second, the criteria interact: the most
rapidly convergent model is useless if its moments are unstable to the grid, and a perfectly transferable model is
useless if it needs rank 6 everywhere.

### 8.6 The goal: the simplest useful model

Behind all of these is one aim: **the simplest model that describes the phenomena we care about across a range of
situations**, meaning different molecules, conformations, environments, distances and properties. "Simplest" means
lowest rank, fewest sites and fewest parameters to refit. "Useful" means accurate enough, *for the application*, for
the energies and properties at hand, and usable in the codes that will run it. "A range of situations" is what
distinguishes a model from a fit. The procedure suggested by this section is:

1. state the application and what it demands (Section 8.2);
2. fix the upstream choices that matter more than the partitioning, such as wavefunction, basis, conformations and
   environment (Section 8.3);
3. then compare partitionings on the criteria those demands select (Section 8.5), at the rank and form the
   application will use (Section 8.4).

For the two molecules and the criteria of this notebook:

* Becke is not a good basis for a model.
* ISA-like partitionings (ISA, and L-ISA with a flexible basis such as set2) are as good as anything tested.
* MBIS is close behind and cheaper to obtain. Its pro-atoms are analytic Slater functions, so its atoms have
  well-defined exponential tails, which is convenient if one wants a Slater-type representation of the atoms (for
  example for overlap models of the repulsion). Those tails are not the right ones, though: the decay constant is a
  compromise fitted to the whole atom, and the polynomial prefactor of the true asymptotic density is missing
  (Section 9).

Whether these conclusions hold for your molecules, and for your application, is for you to test.

> **Exercise 8.1 (compute mode: conformational sensitivity).** Make fchk files for two or three conformers of a flexible
> molecule (ethanol at H–O–C–C torsions of 60° and 180°, say) with `scripts/run_monomer.py` (Notebook 4), partition them
> with `scripts/robustness_data.py ... --no-esp`, and compare the moments of the methyl carbon and its hydrogens between
> conformers for each scheme. Which scheme changes least? Is that the same scheme that converges best?

> **Exercise 8.2 (compute mode: transferability).** Do the same for the methyl group of methanol, ethanol and
> 1-propanol (or for the amide group of formamide and N-methylformamide). Which moments transfer to within, say,
> 10 %? Does the answer depend on the scheme or on the AIM basis?

> **Exercise 8.3 (charge-only models).** (a) Make the displaced-charge model of Section 8.4 safe: keep an atom's charge
> at its nucleus when $|\boldsymbol\mu/q| > 0.3$ Å. How much do the formamide errors change? (b) For water, add two
> lone-pair charges on the oxygen, in the plane perpendicular to the molecular plane, at $\pm\theta$ from the
> bisector and distance $d$, with the oxygen charge adjusted to keep the molecule neutral. Fit $\theta$, $d$ and the
> lone-pair charge to the rank-4 potential of one variant (the far-field error is the measure). Is the fitted geometry
> close to TIP5P's (0.70 Å, tetrahedral)? Does it depend on the partitioning?

> **Exercise 8.4 (discussion).** Choose an application you know (a crystal structure, a liquid simulation, a binding
> energy). Which of the demands of Section 8.2 and criteria of Section 8.5 matter most for it, and which could you
> ignore?
"""),
code(r"""
# Your turn (Exercises 8.1-8.4)
"""),
hint(r"""
**What to do.**

* **8.1 and 8.2 (compute mode).** Make the fchk files with `scripts/run_monomer.py` (Notebook 4, Section 6), partition
  them with `scripts/robustness_data.py ... --no-esp`, and load the results with `load_variant(stem, variant)`. Match the
  atoms between molecules by their labels, and compare `rank_magnitudes(model.Q[atom], LMAX)` rank by rank.
* **8.3 (a).** Copy the cell of Section 8.4. Before building the displaced model, set the displacement of every atom
  whose displacement is longer than 0.3 Å to zero, and compare the far-field errors.
* **8.3 (b).** Build a five-site model for water: the MBIS H charges at the H nuclei, two lone-pair charges near O, and the
  O charge that makes the molecule neutral. Write a function of the three parameters ($\theta$, $d$, lone-pair charge)
  that returns the far-field error of that model, and minimise it, starting from TIP5P's geometry.
* **8.4.** No code: a short written answer.

**Useful objects.** `far_rms_model(stem, model)` is the far-field rms error of any model (kJ/mol).
`SiteMultipoles.from_point_charges(charges, positions)` builds a charge-only model. The molecular plane of water is
spanned by the two O–H bonds; its normal is their cross product (`np.cross`). `scipy.optimize.minimize(function, x0)`
minimises a function of several parameters.
""", label="Hint: what to do"),
hint(r"""
```python
# 8.3 (a): inside the loop of the Section 8.4 cell, before displaced_model is built
displacement[np.linalg.norm(displacement, axis=1) * BOHR_TO_ANGSTROM > 0.3] = 0.0

# 8.3 (b)
from scipy.optimize import minimize

def lone_pair_model(params, model):
    theta, distance, q_lp = params                          # radians, bohr, e
    O, H1, H2 = model.positions
    bisector = O - 0.5 * (H1 + H2); bisector /= np.linalg.norm(bisector)        # from the H atoms through O
    normal = np.cross(H1 - O, H2 - O); normal /= np.linalg.norm(normal)
    lone_pairs = [O + distance * (np.cos(theta) * bisector + sign * np.sin(theta) * normal) for sign in (1, -1)]
    q_H = model.Q[1:3, 0]
    charges = [-(q_H.sum() + 2 * q_lp), *q_H, q_lp, q_lp]
    return SiteMultipoles.from_point_charges(charges, np.vstack([O, H1, H2, *lone_pairs]))

model = load_variant(WATER, "mbis")
best = minimize(lambda p: far_rms_model(WATER, lone_pair_model(p, model)),
                x0=[np.radians(54.75), 0.70 / BOHR_TO_ANGSTROM, -0.24], method="Nelder-Mead")
print(np.degrees(best.x[0]), best.x[1] * BOHR_TO_ANGSTROM, best.x[2], best.fun)
```
""", label="Hint: code"),
hint(r"""
Robustness has several faces that need not agree. A scheme can converge well with the grid and the basis and still give
atomic moments that change with conformation or do not transfer between molecules, and the order of the schemes can be
different on each test. Simplified models inherit the choice too: the displaced-charge construction breaks down for
nearly neutral atoms, where $\boldsymbol\mu/q$ is long, and fitted lone-pair sites absorb whatever the partitioning put
in the atomic dipoles and quadrupoles, so their fitted geometry depends on the partitioning. Which test matters is set
by the application (Exercise 8.4).
""", label="Analysis (open after you have tried the exercise)"),
]

# =============================================================================
cells += [md(r"""
## 9. Advanced: the tails of atoms in molecules

### 9.1 How the exact density decays

Far from a molecule, the electron density decays as [24–26]
$$\rho(r) \sim A\, r^{2\beta} e^{-2\kappa r}, \qquad \kappa = \sqrt{2I}, \qquad \beta = \frac{Q}{\kappa} - 1 ,$$
where $I$ is the first ionization energy (atomic units) and $Q = Z_{\rm tot} - N + 1$ is the charge seen by the
outermost electron ($Q = 1$ for a neutral molecule). The *local decay rate*
$$k(r) = -\frac{d\ln\rho}{dr} \;\to\; 2\kappa - \frac{2\beta}{r}$$
tends to $2\kappa$, approached from below or above according to the sign of $\beta$. Two things therefore define the
tail: the exponent $2\kappa$, which is fixed by the ionization energy, and the polynomial prefactor $r^{2\beta}$.

Three things stand between this and the densities we actually use:

* **The functional.** In Kohn–Sham theory the density decays as $e^{-2\sqrt{2|\varepsilon_{\rm HOMO}|}\,r}$, and
  $\varepsilon_{\rm HOMO} = -I$ only for the exact functional. For PBE0 $|\varepsilon_{\rm HOMO}|$ is too small by
  about 0.13 hartree for water, so the density decays too slowly. This is the purpose of the asymptotic correction of
  Notebook 1, Section 3: with GRAC, $\varepsilon_{\rm HOMO} \approx -I$.
* **The basis set.** A Gaussian basis decays as $e^{-\alpha r^2}$, so at large $r$ the local decay rate grows linearly
  instead of settling at $2\kappa$. Diffuse functions push this failure outwards but do not remove it.
* **The pro-atoms.** The atoms in a molecule are $\rho_a = w_a \rho$, so in a region where one atom owns the tail its
  density follows the molecular density. But the weights, and so the sharing of the tail between atoms, are set by the
  pro-atoms, and the pro-atom of each method has its own tail:
  * **MBIS:** a sum of Slater functions $e^{-S r}$, so a single exponent at long range, with no polynomial prefactor,
    and with $S$ fitted to the whole atom rather than to its tail;
  * **ISA and L-ISA with a flexible basis:** the pro-atom is (close to) the spherical average of the atom's own
    density, so it inherits the tail of the molecular density, basis-set artefacts included;
  * **GISA:** Gaussians, whose decay rate grows with $r$.

**What:** the molecular density (PBE0-GRAC/aug-cc-pVTZ) along a line outwards from the heaviest atom of water,
formamide and neon, with its local decay rate. It is compared with $2\kappa$ (from the $\Delta$SCF ionization energy),
with $2\sqrt{2|\varepsilon_{\rm HOMO}|}$ of uncorrected PBE0, and with the local decay rate of the pro-atom of that atom
for each method. The data come from `scripts/density_tails.py` and from the pro-atom profiles stored with the moments.
**Why:** to see how good the tails are, and what the pro-atoms of the different methods impose.
"""),
code(r"""
density_tails = json.loads((ROOT / "data/reference/density_tails_avtz.json").read_text())
grac_data = json.loads((ROOT / "data/reference/grac_shifts.json").read_text())
PRECOMPUTED = ROOT / "data/precomputed"
PROATOM_STYLE = {"mbis": ("C3", "MBIS"), "lisa": ("C5", "L-ISA / set2"), "isa": ("C2", "ISA"), "gisa": ("C0", "GISA")}

def local_rate(r, rho):
    return -np.gradient(np.log(np.maximum(rho, 1e-300)), r)

systems = [name for name in ("h2o_A_s22_2_avtz", "formamide_A_s22_4_avtz", "ne_avtz") if name in density_tails]
fig, axes = plt.subplots(2, len(systems), figsize=(4.6 * len(systems), 7), sharex=True, squeeze=False)
for j, stem in enumerate(systems):
    tail = density_tails[stem]
    r, rho = np.array(tail["r_bohr"]), np.array(tail["rho"])
    grac_entry = grac_data[f"{stem.rsplit('_', 1)[0]}|pbe0|aug-cc-pvtz"]
    two_kappa = 2 * np.sqrt(2 * grac_entry["IP"])
    two_kappa_pbe0 = 2 * np.sqrt(2 * abs(grac_entry["eps_HOMO"]))       # PBE0 without the asymptotic correction
    beta = 1 / np.sqrt(2 * grac_entry["IP"]) - 1
    in_range = rho > 1e-10                                              # below this the basis-set density is noise
    ax = axes[0, j]
    ax.semilogy(r[in_range], rho[in_range], "k", lw=2, label="molecule (PBE0-GRAC)")
    i_match = np.argmin(np.abs(r - 5.0))                               # exact asymptotic form, matched at 5 bohr
    asymptotic = r**(2 * beta) * np.exp(-two_kappa * r); asymptotic *= rho[i_match] / asymptotic[i_match]
    ax.semilogy(r, asymptotic, "k:", label=r"$r^{2\beta}e^{-2\kappa r}$ (matched at 5 bohr)")
    ax = axes[1, j]
    ax.plot(r[in_range], local_rate(r, rho)[in_range], "k", lw=2, label="molecule (PBE0-GRAC)")
    ax.axhline(two_kappa, color="k", ls=":", label=r"$2\kappa = 2\sqrt{2I}$")
    ax.axhline(two_kappa_pbe0, color="0.5", ls="--", label=r"$2\sqrt{2|\varepsilon_{\rm HOMO}|}$, PBE0 without AC")
    print(f"{stem}: I = {grac_entry['IP']:.4f}, eps_HOMO(GRAC) = {tail['eps_HOMO']:.4f}, eps_HOMO(PBE0) = {grac_entry['eps_HOMO']:.4f} hartree;"
          f"  2 kappa = {two_kappa:.3f}, 2 beta = {2 * beta:+.3f}")
    for method, (colour, label) in PROATOM_STYLE.items():
        proatom_file = PRECOMPUTED / f"{stem}_{method}.json"
        if not proatom_file.exists():
            continue
        meta = json.loads(proatom_file.read_text())["meta"]
        atom = tail["atom_index"]
        r_proatom, rho_proatom = np.array(meta["proatoms"]["r_bohr"]), np.array(meta["proatoms"]["rho"][atom])
        keep = (r_proatom >= r[0]) & (r_proatom <= r[-1]) & (rho_proatom > 1e-10)
        axes[0, j].semilogy(r_proatom[keep], rho_proatom[keep], color=colour, lw=1, label=f"pro-atom, {label}")
        axes[1, j].plot(r_proatom[keep], local_rate(r_proatom, rho_proatom)[keep], color=colour, lw=1, label=f"pro-atom, {label}")
        if "mbis_shells" in meta["proatoms"]:
            outermost_exponent = min(exponent for _, exponent in meta["proatoms"]["mbis_shells"][atom])
            print(f"     MBIS outermost exponent S = {outermost_exponent:.3f} bohr^-1  ({100 * (outermost_exponent / two_kappa - 1):+.0f} % from 2 kappa)")
    axes[0, j].set(title=stem.replace("_avtz", ""), ylim=(1e-10, 10))
    axes[1, j].set(xlabel="r from the atom / bohr", ylim=(0, 6))
axes[0, 0].set_ylabel(r"$\rho$ / e bohr$^{-3}$"); axes[1, 0].set_ylabel(r"$-d\ln\rho/dr$ / bohr$^{-1}$")
axes[0, 0].legend(fontsize=7); axes[1, 0].legend(fontsize=7)
plt.tight_layout(); plt.show()
"""),
md(r"""
### 9.2 What the figures show

* **The functional.** With GRAC, $\varepsilon_{\rm HOMO}$ agrees with $-I$ to within 3 mhartree for all three systems.
  Without it, PBE0 gives $2\sqrt{2|\varepsilon_{\rm HOMO}|} = 1.63$ instead of $2\kappa = 1.92$ bohr$^{-1}$ for water
  (2.17 instead of 2.51 for neon): the density tail would be far too diffuse. This is the strongest single effect on the
  tail, and it is why the densities of this tutorial are asymptotically corrected.
* **The basis set.** Even with aug-cc-pVTZ the local decay rate of the molecular density never settles at $2\kappa$.
  It oscillates, crosses $2\kappa$ only in passing (between 5 and 8 bohr, where $\rho \approx 10^{-6}$–$10^{-8}$), and
  then rises as the most diffuse Gaussians take over.
* **The region that matters is not asymptotic.** Between 3 and 7 bohr from the atom, where molecules overlap at
  typical contact distances, the average local rate is 2.15 (water), 2.10 (formamide) and 2.42 bohr$^{-1}$ (neon),
  against $2\kappa$ = 1.92, 1.72 and 2.51. The density there is still shaped by the valence shell, so the *effective*
  exponent for overlap is not $2\kappa$. A correct asymptote is necessary for a correct model, but not sufficient.
* **The polynomial prefactor** is a small correction for neutral molecules with ionization energies like these: $2\beta$
  is $+0.08$ for water, $+0.32$ for formamide and $-0.41$ for neon, so $r^{2\beta}$ changes by tens of per cent between
  4 and 8 bohr while $e^{-2\kappa r}$ changes by three orders of magnitude. It becomes important when $\kappa$ is small
  (low ionization energies, diffuse systems) and for anions ($Q = 0$, $\beta = -1$, so $\rho \sim r^{-2}e^{-2\kappa r}$),
  and whenever the absolute size of the tail is fitted, as in overlap models of the repulsion.
* **The pro-atoms.** MBIS's outermost exponent is 2.43 bohr$^{-1}$ for O in water, 2.49 for O in formamide and 3.25 for
  Ne, which is 26 %, 45 % and 30 % larger than $2\kappa$. The Slater form gives MBIS atoms a well-defined exponential
  tail, but not the right one: the exponent is a compromise between the valence region, where the local rate is about
  2.3–2.7, and the tail, and there is no polynomial prefactor. In the overlap region the MBIS exponent is closer to the
  effective rate (2.43 against 2.15 for water), but further out the MBIS pro-atom falls well below the molecular density,
  so the weights give the outermost tail to whichever atom has the smallest exponent. The pro-atoms of ISA and L-ISA/set2 follow the
  molecular density, wiggles included. GISA's rate grows with $r$, as Gaussians must.

**Why this matters.** The high-rank moments weight the tails ($r^l$), so the tails affect criterion B; the decay of
the penetration energy reflects the overlap of the tails (Notebook 3, Exercise 7.3: $\beta$ for Ne$_2$ is 2.44
bohr$^{-1}$, against $2\kappa = 2.51$); and the same atoms, if they are used for the short-range terms (repulsion,
damping of dispersion and induction [15, 28]), carry their tails into those terms. A partitioning that imposes a
functional form on the tail is convenient for these models, provided that the form is right. A partitioning that
inherits the tail from the density is only as good as the density, and the figures above show that a Gaussian
basis limits that.

> **Exercise 9.1.** Fit a single exponential to the molecular density of water between 3 and 7 bohr. How does its
> exponent compare with $2\kappa$ and with MBIS's outermost exponent? Repeat with the fit range 5–8 bohr.

> **Exercise 9.2 (compute mode: no asymptotic correction).** Run water without GRAC,
> `python scripts/run_monomer.py data/xyz/h2o_A_s22_2.xyz --basis aug-cc-pvtz --grac none --name h2o_noac --methods mbis isa`,
> then `python scripts/density_tails.py data/moments/h2o_noac_avtz.fchk --out data/reference/density_tails_noac.json`,
> and compare the tails. How much does MBIS's outermost exponent change? How large are the changes in the moments?
"""),
code(r"""
# Your turn (Exercises 9.1-9.2)
"""),
hint(r"""
**What to do.**

* **9.1.** Take the radial density of water from the stored tails, select the points between 3 and 7 bohr, and fit a
  straight line to $\ln\rho$ against $r$; minus the slope is the exponent. Compare it with $2\kappa = 2\sqrt{2I}$ and with
  MBIS's outermost exponent (both printed by the cell above). Repeat for 5–8 bohr.
* **9.2 (compute mode).** Run the two commands in the exercise, then load the new tails file the same way and compare;
  compare the moments with `rank_magnitudes`.

**Useful objects.** `density_tails["h2o_A_s22_2_avtz"]` holds `"r_bohr"` and `"rho"` (the molecular density along a line
from the atom); `grac_data["h2o_A_s22_2|pbe0|aug-cc-pvtz"]["IP"]` is the ionisation energy $I$ (hartree);
`np.polyfit(x, y, 1)` fits a straight line.
""", label="Hint: what to do"),
hint(r"""
```python
tail = density_tails["h2o_A_s22_2_avtz"]
r, rho = np.array(tail["r_bohr"]), np.array(tail["rho"])
two_kappa = 2 * np.sqrt(2 * grac_data["h2o_A_s22_2|pbe0|aug-cc-pvtz"]["IP"])
for lo, hi in ((3, 7), (5, 8)):
    in_range = (r >= lo) & (r <= hi)
    exponent = -np.polyfit(r[in_range], np.log(rho[in_range]), 1)[0]
    print(f"{lo}-{hi} bohr: exponent {exponent:.3f} bohr^-1   2 kappa = {two_kappa:.3f}")
```
""", label="Hint: code"),
hint(r"""
An exponent fitted to the density depends on the window: inner windows see the valence shell, outer ones the tail.
Without the asymptotic correction the tail is too diffuse, and the higher moments, which weight the tail, change most.
""", label="Analysis (open after you have tried the exercise)"),
]

# =============================================================================
cells += [md(r"""
## Solutions

Numbers are for the stored aug-cc-pVDZ data on the `fine-150` grid.
"""),
solution("2.1", r"""
```python
stem = f"formamide_A_s22_4_{GRID_CODE}"           # the aug-cc-pVDZ density of Section 2
distance, points, V_exact = probe_line(stem, "normal")
far = distance >= 4
for neutral in (False, True):
    V_model = multipole_potential(load_variant(stem, "mbis", neutral=neutral), points)
    print(neutral, np.sqrt(np.mean(((V_model - V_exact)[far] * KJ)**2)))
```
Without neutralisation the rms error beyond 4 Å is 0.13 kJ/mol, falling off like $1/s$; with it, 0.004 kJ/mol. The excess charge, $-6\times10^{-4}\,e$, was the whole long-range error.
"""),
solution("3.1", r"""
```python
stem = FORMAMIDE
isa = load_variant(stem, "isa")
for variant in ("lisa-gauss", "lisa-slater", "lisa-set2"):
    model = load_variant(stem, variant)
    for atom, label in enumerate(model.labels):
        difference = np.abs(model.Q[atom] - isa.Q[atom])
        print(variant, label, [round(float(difference[l*l:(l+1)**2].max()), 3) for l in range(5)])
```
For C and O the `gauss` basis is closer to ISA at every rank (for C the charge is 0.03 $e$ away, against 0.17 for
`slater`; the hexadecapole 0.10 against 0.71). For N it is mixed: `gauss` is closer for $l = 1 \dots 3$, `slater` for the
charge and the hexadecapole. For the N–H hydrogens `slater` is closer at every rank (hexadecapole 0.02 away, against
0.13–0.18). Neither is uniformly closer: each basis has its own weak spot, the heavy atoms for `slater` and the hydrogens
for `gauss`. set2 is close to ISA everywhere: at most 0.008 for $l \le 3$, and 0.09 for the hexadecapole of C.
"""),
solution("4.1", r"""
For the stockholder methods, largest changes of an atomic moment (formamide, $e\,a_0^l$):

| rank | grid (fine → veryfine) | main basis (aVDZ → aVTZ) | AIM basis (L-ISA bases vs ISA) |
|---|---|---|---|
| 0–2 | $\le 4\times10^{-3}$ | 0.01–0.04 | up to 0.22 (slater) |
| 3 | $\approx 10^{-2}$ | 0.04–0.08 | up to 0.31 |
| 4 | $\approx 2\times10^{-2}$ | 0.2–0.3 | up to 0.7 |

The grid is the smallest effect by an order of magnitude; the main basis matters for the higher moments; the AIM basis
(or the choice of method) matters at every rank. Spend effort first on the partitioning (method and pro-atom basis), then
on the wavefunction basis; the default grid is adequate.
"""),
solution("7.3", r"""
Becke's $L = 1$ and $L = 2$ long-range errors stay several times those of the stockholder models for any `smin` from 3 to
6 Å, and its penetration energy changes by many kJ/mol between ranks at every $f$. The ordering inside the stockholder
family on criterion B can change with `smin` (the differences are of order 0.01 kJ/mol); on criterion C the grouping holds at $f$ = 0.9, 1.0 and 1.2: the $L = 3 \to 4$ change is about twice as large for MBIS and L-ISA/slater (2.4 and 2.6 kJ/mol at $f = 0.9$) as for GISA, ISA and the Gaussian L-ISA bases (0.8–1.3). The order *within* each group depends on the measure: the $L = 2 \to 4$ change puts ISA and L-ISA/set2 first, so state which measure you use (Section 8.1).
""")]

cells += [md(r"""
## References

<!-- CHECK-REF: every entry below was written from memory or supplied by the author; verify journal, volume, page and year. -->

1. D. M. Mulvey, K. D. Jordan and A. J. Misquitta, "Is the atomic quadrupole moment of a carbon in graphene zero?: The case
   for a rational definition of the properties of atoms in a molecule", *J. Phys. Chem. Lett.* (2026),
   doi:[10.1021/acs.jpclett.5c03649](https://doi.org/10.1021/acs.jpclett.5c03649). <!-- CHECK-REF: volume and pages -->
2. Y. Cheng, E. Cancès, V. Ehrlacher, A. J. Misquitta and B. Stamm, *J. Chem. Phys.* **162**, 074116 (2025) (L-ISA, horton-part). <!-- CHECK-REF -->
3. A. J. Misquitta, A. J. Stone and F. Fazeli, *J. Chem. Theory Comput.* **10**, 5405 (2014) (BS-ISA); the set2 basis is
   from the CamCASP distribution (`basis/auxiliary/ISA/set2`; A. J. Misquitta, A. J. Stone, M. Van Vleet). <!-- CHECK-REF -->
4. T. C. Lillestolen and R. J. Wheatley, *Chem. Commun.* 5909 (2008) (ISA). <!-- CHECK-REF -->
5. T. Verstraelen *et al.*, *J. Chem. Theory Comput.* **12**, 3894 (2016) (MBIS). <!-- CHECK-REF -->
6. A. J. Stone, *The Theory of Intermolecular Forces*, 2nd ed. (Oxford University Press, 2013). <!-- CHECK-REF -->
7. A. J. Stone, *J. Chem. Theory Comput.* **1**, 1128 (2005) (GDMA2: the basis-set dependence of the original DMA). <!-- CHECK-REF -->
8. K. B. Wiberg and P. R. Rablen, *J. Comput. Chem.* **14**, 1504 (1993) (comparison of atomic-charge schemes). <!-- CHECK-REF -->
9. C. I. Bayly, P. Cieplak, W. D. Cornell and P. A. Kollman, *J. Phys. Chem.* **97**, 10269 (1993) (RESP; conformational
   dependence of ESP-fitted charges). <!-- CHECK-REF -->
10. P. Bultinck, C. Van Alsenoy, P. W. Ayers and R. Carbó-Dorca, *J. Chem. Phys.* **126**, 144111 (2007) (Hirshfeld-I). <!-- CHECK-REF -->
11. P. W. Ayers, *J. Chem. Phys.* **113**, 10886 (2000) (atoms in molecules from maximal transferability). <!-- CHECK-REF -->
12. R. F. Nalewajski and R. G. Parr, *Proc. Natl. Acad. Sci. USA* **97**, 8879 (2000) (information theory and the
    Hirshfeld atom). <!-- CHECK-REF -->
13. F. Heidar-Zadeh *et al.*, *J. Phys. Chem. A* **122**, 4219 (2018) (information-theoretic AIM: the Hirshfeld family). <!-- CHECK-REF -->
14. T. A. Manz and N. Gabaldon Limas, *RSC Adv.* **6**, 47771 (2016) (DDEC6, with an explicit list of desired properties
    of a charge partitioning). <!-- CHECK-REF -->
15. M. J. Van Vleet, A. J. Misquitta, A. J. Stone and J. R. Schmidt,
    "Beyond Born–Mayer: improved models for short-range repulsion in *ab initio* force fields",
    *J. Chem. Theory Comput.* **12**, 3851 (2016) (the Slater-ISA force field: Slater-type atoms with exponents from
    the tails of the ISA densities). <!-- CHECK-REF -->
16. A. J. Misquitta and A. J. Stone, *J. Chem. Theory Comput.* **4**, 7 (2008) (distributed polarizabilities). <!-- CHECK-REF -->
17. S. L. Price *et al.*, *Phys. Chem. Chem. Phys.* **12**, 8478 (2010) (DMA-based potentials for organic crystals,
    including conformational change). <!-- CHECK-REF -->
18. J. W. Ponder *et al.*, *J. Phys. Chem. B* **114**, 2549 (2010) (the AMOEBA force field). <!-- CHECK-REF -->
19. W. L. Jorgensen, J. Chandrasekhar, J. D. Madura, R. W. Impey and M. L. Klein, *J. Chem. Phys.* **79**, 926 (1983) (TIP4P). <!-- CHECK-REF -->
20. M. W. Mahoney and W. L. Jorgensen, *J. Chem. Phys.* **112**, 8910 (2000) (TIP5P). <!-- CHECK-REF -->
21. G. G. Ferenczy, *J. Comput. Chem.* **12**, 913 (1991) (point charges derived from distributed multipoles). <!-- CHECK-REF -->
22. M. Devereux, S. Raghunathan, D. G. Fedorov and M. Meuwly, *J. Chem. Theory Comput.* **10**, 4229 (2014) (minimal
    distributed charge models with off-atom charges). <!-- CHECK-REF -->
23. C. M. Breneman and K. B. Wiberg, *J. Comput. Chem.* **11**, 361 (1990) (CHELPG). <!-- CHECK-REF -->
24. M. M. Morrell, R. G. Parr and M. Levy, *J. Chem. Phys.* **62**, 549 (1975) (asymptotic decay of the density). <!-- CHECK-REF -->
25. J. Katriel and E. R. Davidson, *Proc. Natl. Acad. Sci. USA* **77**, 4403 (1980) (asymptotic behaviour of atomic and
    molecular densities). <!-- CHECK-REF -->
26. M. Levy, J. P. Perdew and V. Sahni, *Phys. Rev. A* **30**, 2745 (1984) (the HOMO eigenvalue and the ionization
    energy in exact Kohn–Sham theory). <!-- CHECK-REF -->
27. P. L. A. Popelier, *Int. J. Quantum Chem.* **115**, 1005 (2015) (FFLUX: multipoles from machine learning). <!-- CHECK-REF -->
28. K. T. Tang and J. P. Toennies, *J. Chem. Phys.* **80**, 3726 (1984) (damping functions). <!-- CHECK-REF -->
29. A. J. Stone and A. J. Misquitta, *Int. Rev. Phys. Chem.* **26**, 193 (2007) (atom–atom potentials from ab initio
    calculations). <!-- CHECK-REF -->
""")]

write(HERE.parent / "5_in_progress" / "05_advanced_robustness_and_model_choice.ipynb", cells)
