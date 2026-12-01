# 013 — NB5: applications and their demands, charge-only models, and the tails of atoms

**Requests (AJM).**
1. MBIS: fair statement; it has well-defined density tails if a Slater representation is wanted, but imposes incorrect
   tails (the polynomial prefactor is missing). Put the asymptotic analysis of the density in an advanced section.
2. §8.2: information-theoretic measures are mathematical frameworks that may prove useful, but there is no a priori
   reason to expect any particular framework to give useful models. If we can quantify "simple" and "robust", a
   framework can then be chosen.
3. More important: wavefunction, basis sets, selection/sampling/modelling of conformations, etc. Give the big picture:
   where these models are used, what the applications demand, and what we need to satisfy those demands.
4. (mid-turn) Many codes need charge-only models, but ISA-based methods give local dipoles etc. Which methods could be
   used for off-atomic sites?

## What changed in NB5 (Section 8 restructured, new Section 9)

* **8.1** criterion C (unchanged from 012).
* **8.2 The big picture** (new): table of applications → what the model must deliver → demands (biomolecular FFs,
  CSP, accurate small-system potentials, SAPT-based transferable FFs, embedding/ML potentials, analysis). The form of
  the model is usually fixed by the application before accuracy is considered, and most applications need many geometries.
* **8.3 What comes before the partitioning** (new): wavefunction, basis, choice of conformation, sampling, modelling of
  conformational effects (rigid / averaged / local frames / learned, e.g. FFLUX), environment. A partitioning is judged
  by whether it amplifies or damps these upstream uncertainties.
* **8.4 Charge-only models and off-atom sites** (new, with computation). The options are charges alone, ESP fitting,
  hand-placed virtual sites, or atom-by-atom conversion of the multipoles into local charges. The simplest conversion
  displaces each charge by μ/q, which reproduces q and μ exactly. aVTZ, rms beyond 4 Å (kJ/mol):

  | | water rank 4 | charges | displaced | formamide charges | displaced |
  |---|---|---|---|---|---|
  | Becke | 0.002 | 6.84 | 4.98 | 5.40 | 5.38 |
  | MBIS | 0.002 | 2.56 | 0.50 | 0.96 | 0.68 |
  | L-ISA/gauss | 0.001 | 2.15 | 0.57 | 0.86 | 0.69 |
  | L-ISA/slater | 0.002 | 2.41 | 0.51 | 0.79 | 0.60 |
  | L-ISA/set2 | 0.001 | 2.18 | 0.56 | 0.86 | 0.58 |
  | ISA | 0.001 | 2.18 | 0.56 | 0.85 | 0.58 |
  | GISA | 0.001 | 2.37 | 0.52 | 1.04 | 0.81 |

  Displacements: O 0.12–0.14 Å and H 0.04 Å in water (sensible off-atom sites). The construction fails for the nearly
  neutral formyl H of formamide (0.9–36 Å). **The order of the schemes changes with the form of the model and with
  the molecule.** My answer to "which methods for off-atom sites": any density-based partitioning, atom by atom; the
  useful ones have quickly converging atoms and no chemically important near-neutral atoms. Pro-atoms at non-nuclear
  sites are mentioned as conceivable but not explored.
* **8.5 Criteria** (revised table): new rows "Reduction to simpler models" (→ 8.4) and "Physically correct atoms"
  (tails, → §9). The information-theory row is removed from the table and replaced by a paragraph in the spirit of AJM's
  comment: frameworks are tested against quantified simplicity and robustness, not chosen for elegance.
* **8.6 The simplest useful model**: the procedure is (1) application and demands, (2) upstream choices, then
  (3) the criteria at the rank and form to be used. The MBIS statement now includes the tails point.
* Exercises 8.1–8.4. The new 8.3 asks for (a) a safe displaced-charge model and (b) a TIP5P-like lone-pair fit for each
  scheme. Hint given; not run.
* **Section 9 (new, advanced): the tails of atoms in molecules.**
  * Theory: ρ ~ A r^{2β} e^{−2κr}, κ = √(2I), β = Q/κ − 1, with local rate k(r) → 2κ − 2β/r.
  * Three things stand between this and the densities we use: the functional (the KS HOMO, hence the AC), the
    Gaussian basis, and the pro-atoms.
  * Figure: ρ and k(r) along a line from the heaviest atom (water, formamide, Ne), with 2κ, the uncorrected-PBE0 rate,
    and the pro-atom rates of MBIS, L-ISA/set2, ISA and GISA.
  * New data: `scripts/density_tails.py` → `data/reference/density_tails_avtz.json`.
  * Exercises: 9.1 (fit an exponent); 9.2 (compute mode, `--grac none`).

## Findings worth your attention

* GRAC works: ε_HOMO = −0.4617 (water), −0.3707 (formamide), −0.7864 (Ne) against I = 0.4631, 0.3706, 0.7891.
  Uncorrected PBE0 would give a decay rate of 1.63 instead of 1.92 for water (2.17 instead of 2.51 for Ne). This is
  the largest single effect on the tail.
* **The polynomial prefactor is small for these systems:** 2β = +0.08 (water), +0.32 (formamide), −0.41 (Ne). The
  exponent matters more: MBIS's outermost exponent is 2.43 / 2.49 / 3.25 against 2κ = 1.92 / 1.72 / 2.51, i.e.
  26 / 45 / 30 % too large. The notebook therefore says both: MBIS has the wrong exponent *and* no prefactor. It also
  says the prefactor matters most for small κ, for anions (β = −1), and when the absolute size of the tail is fitted.
  **Please check that this is the emphasis you want.**
* **The overlap region is not asymptotic.** The mean local rate over 3–7 bohr is 2.15 / 2.10 / 2.42, so MBIS's
  exponent (2.43 for water) is closer to the *effective* rate there than to 2κ. Fitted exponents: water 3–7 bohr 2.17,
  5–8 bohr 1.94. A correct asymptote is necessary but not sufficient.
* With aVTZ the molecular local rate oscillates and only crosses 2κ in passing (5–8 bohr, ρ ~ 1e-6–1e-8), then rises
  (Gaussian). ISA and L-ISA/set2 pro-atoms follow it; GISA's rate rises linearly.

## References added (all CHECK-REF, from memory)

18 AMOEBA; 19 TIP4P; 20 TIP5P; 21 Ferenczy 1991; 22 Devereux et al. (MDCM) 2014; 23 CHELPG; 24 Morrell–Parr–Levy;
25 Katriel–Davidson; 26 Levy–Perdew–Sahni; 27 Popelier (FFLUX); 28 Tang–Toennies; 29 Stone & Misquitta 2007.
