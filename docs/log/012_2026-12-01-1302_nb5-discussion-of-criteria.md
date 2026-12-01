# 012 — NB5: discussion of the criteria, and other ways to judge partitioning schemes

**Request (AJM).** Include the observation of log 011 (at a fixed geometry the scalar of criterion C is rank
convergence at short range) as a discussion point in NB5, and survey other metrics that have been used to
differentiate distribution schemes: sensitivity to conformation and basis set, transferability across chemical space,
etc. The aim is the simplest useful model that describes phenomena across a range of situations.

## What changed in `notebooks/05_advanced_robustness_and_model_choice.ipynb`

1. **§6, last bullet**: "two groups, and the AIM basis decides the group" (MBIS, L-ISA/slater 1.4–1.6 kJ/mol at f = 1;
   L-ISA/gauss, L-ISA/set2, ISA, GISA 0.5–0.8). The order within a group is deferred to §8.
2. **§7, "Reading the scorecard"**: the strict order GISA < ISA < … is replaced by the grouping wording of log 011,
   including the L = 2 → 4 order (ISA, set2 first; GISA, gauss last) and the water null result. The set2 bullet now says
   "in the better group, with ISA, on every step" rather than "second only to ISA and GISA".
3. **New §8, "Discussion: how should a partitioning scheme be judged?"**
   * **8.1 What criterion C measures.** E_pen(4) − E_pen(3) = U_3 − U_4: SAPT cancels and the scalar is rank
     convergence at short range; what is specific to C is the distance dependence (straight ln|E_pen|, no fanning).
     Fragility of the scalar: step, grid, molecule; cancellation over site pairs (GISA). A new code cell tabulates
     U_3 − U_4 for both dimers at every f ≤ 1.5 with the rank among the stockholder models.
   * **8.2 Other criteria** (table): ESP reproduction; rank convergence; main basis (DMA → GDMA2); numerical choices;
     conformational sensitivity (RESP); transferability; chemical sense / information-theoretic minimality;
     uniqueness and convergence; use beyond electrostatics (polarizabilities, dispersion, repulsion); cost. Each
     row points to where the tutorial tests it. Criteria are a vector, not a score; they interact.
   * **8.3 The simplest useful model** — the closing framing, with the conclusion for these two molecules: Becke no;
     ISA-like (ISA, L-ISA/set2) as good as anything tested; MBIS close and cheaper.
   * Exercises 8.1 (conformational sensitivity, ethanol conformers), 8.2 (transferability of a methyl/amide group),
     8.3 (which criteria matter for your application).
4. **References 7–17** added (GDMA2, Wiberg–Rablen, RESP, Hirshfeld-I, Ayers, Nalewajski–Parr, Heidar-Zadeh, DDEC6,
   Van Vleet et al., Misquitta–Stone polarizabilities, Price et al.). **All CHECK-REF**: written from memory.

## A finding from the new table (aVTZ, default grid)

For formamide the 3 → 4 order is the *same* from f = 0.8 to 1.3
(GISA < ISA < L-ISA/set2 < L-ISA/gauss < MBIS < L-ISA/slater) and changes only at f ≥ 1.4, where all values are
< 0.25 kJ/mol. So the geometry is a weaker source of fragility than I suggested in log 011; the grid (gauss–set2 gap
0.03 kJ/mol vs grid noise 0.09 at aVDZ), the step (2 → 4 reorders) and the molecule (water: ranks shuffle with f) are
the real ones. The notebook text says this.

| formamide, U_3 − U_4 / kJ/mol | f = 0.8 | 0.9 | 1.0 | 1.2 | 1.5 |
|---|---|---|---|---|---|
| Becke | −16.62 | −7.21 | −3.44 | −0.96 | −0.19 |
| MBIS | 4.27 | 2.37 | 1.44 | 0.63 | 0.22 |
| L-ISA/gauss | 2.53 | 1.33 | 0.80 | 0.35 | 0.13 |
| L-ISA/slater | 4.77 | 2.62 | 1.58 | 0.69 | 0.24 |
| L-ISA/set2 | 2.20 | 1.24 | 0.77 | 0.34 | 0.12 |
| ISA | 1.79 | 1.06 | 0.67 | 0.30 | 0.10 |
| GISA | 1.29 | 0.76 | 0.51 | 0.27 | 0.12 |

## For you to check

* References 7–17 (journal/volume/page).
* Whether the list in §8.2 misses a criterion you use (e.g. the behaviour of the moments with the level of theory, or
  agreement with experiment for derived observables such as dipoles of clusters).
* Whether the §8.3 conclusion ("MBIS close behind and cheaper") is the message you want.
* Exercises 8.1–8.2 have not been run (compute mode; need Psi4).
