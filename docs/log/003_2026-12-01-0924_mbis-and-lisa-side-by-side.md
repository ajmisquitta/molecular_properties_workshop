# 003 · MBIS and L-ISA side by side; NB3 Section 9

**Request.** Use both L-ISA and MBIS in all analyses; MBIS converges a little less well than L-ISA; add comparisons,
perhaps in an Advanced section.

**Done.**
* NB1 §8.1, NB3 §5–8 (`DM_METHODS = ["mbis", "lisa"]`) and NB4 workflows show both.
* NB3 §9 (Advanced: MBIS or L-ISA?): three convergence measures without SAPT (energy increments by l1 + l2; rank-l
  potential on 1.4 and 2.0 × vdW surfaces; per-atom |Q_l|), ISA as the unconstrained reference; Exercises 9.1 (GISA)
  and 9.2 (low-rank truncation).
* Stored L-ISA/ISA/GISA files gained pro-atom profiles (moments unchanged).

**Current numbers (aVTZ, L-ISA/set2, after stage 008).** Formamide dimer f = 1, change from L = 3 to 4: MBIS −1.4,
L-ISA −0.8, ISA −0.7 kJ/mol. L-ISA/set2 ≈ ISA (charges to 0.001 e). At low rank neither MBIS nor L-ISA is uniformly
better (Exercise 9.2).

**Commit:** 3d44028 (numbers refreshed in e44cc40).
