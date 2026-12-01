# 008 · aVTZ data committed; NB1, NB3, NB4, NB5 refreshed

**Request.** (Alston ran the aVTZ production and the Psi4 cross-check of the exact ESP; both fine.) Proceed towards NB2.

**Done.**
* aVTZ monomers (mbis, lisa/set2, isa, gisa, becke; Ne mbis), SAPT(DFT) scans (water, formamide, Ne) and GRAC shifts
  committed; Notebook 5's aVTZ robustness data generated (all seven variants, exact ESP on probe lines).
* Every quoted number and solution in NB1, NB3, NB4 and NB5 refreshed for aVTZ and checked by executing the solutions.
* Changes in the story: L-ISA/set2 ≈ ISA; the "L-ISA hydrogen anomaly" of NB3 §9 is gone (it was the gauss basis);
  Ne2 fitted β = 2.44 bohr⁻¹ against 2√(2I) = 2.51 (aVDZ gave 1.84), so NB3 Exercise 7.3 now asks for an aVDZ rerun;
  NB5 Section 4 (main basis) filled in.

**Key numbers (aVTZ).** Water dimer f = 1: E1elst −33.83, DM L = 4 −25.66 (MBIS) / −25.71 (L-ISA), SC L = 4 −23.17,
E_pen −8.2 (24%). Formamide: E1elst −106.47, DM −78.3 / −78.5, SC L = 4 −123.7. Ne2: −0.116 kJ/mol.

**Commits:** 98d3be8, e44cc40.

**Next:** Notebook 2 (potential), built at aVTZ from the start; merge Alston's NB1 comments.
