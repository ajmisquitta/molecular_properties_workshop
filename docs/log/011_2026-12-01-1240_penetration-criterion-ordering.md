# 011 · What the "order of the methods on the penetration criterion" means, and how far it holds

**Question (Alston).** What is meant by "the order of the methods on the paper's penetration criterion is unchanged:
GISA < ISA < L-ISA/set2 ≈ L-ISA/gauss < MBIS ≈ L-ISA/slater, with Becke failing", and how is it justified?

## What the statement measured

* **"Unchanged"** meant: the same order with aug-cc-pVDZ and aug-cc-pVTZ densities.
* **The number behind it** is a single scalar: for the formamide dimer at a fixed geometry (f = 0.9, 1.0, 1.2), the
  change in the "penetration energy" E_pen(L) = E1elst − U_L when the atomic multipoles are extended from rank 3 to
  rank 4, |E_pen(4) − E_pen(3)|. "Smaller is better": the penetration energy should not depend on where the multipole
  series is cut.

## Data (fine grid, neutralised models; U_3 − U_4 in kJ/mol)

| density, f | Becke | MBIS | L-ISA/gauss | L-ISA/slater | L-ISA/set2 | ISA | GISA |
|---|---|---|---|---|---|---|---|
| aVDZ, 0.9 | −6.54 | 2.96 | 1.70 | 3.21 | 1.41 | 0.99 | 0.58 |
| aVDZ, 1.0 | −3.06 | 1.73 | 0.96 | 1.88 | 0.85 | 0.63 | 0.50 |
| aVDZ, 1.2 | −0.82 | 0.73 | 0.40 | 0.78 | 0.37 | 0.28 | 0.33 |
| aVTZ, 0.9 | −7.21 | 2.37 | 1.33 | 2.62 | 1.24 | 1.06 | 0.76 |
| aVTZ, 1.0 | −3.44 | 1.44 | 0.80 | 1.58 | 0.77 | 0.67 | 0.51 |
| aVTZ, 1.2 | −0.96 | 0.62 | 0.35 | 0.69 | 0.34 | 0.30 | 0.27 |

Grid sensitivity of the same quantity (formamide, aVDZ, f = 1; medium / fine / veryfine): MBIS 1.70 / 1.73 / 1.74;
L-ISA/gauss 1.05 / 0.96 / 1.03; L-ISA/set2 0.86 / 0.85 / 0.87.

## What holds, and what does not

1. **The grouping holds** at all three geometries and both basis sets: {GISA, ISA, L-ISA/set2, L-ISA/gauss} change by
   0.3–1.3 kJ/mol; {MBIS, L-ISA/slater} by about twice as much; Becke changes sign and is largest.
2. **The finer order does not deserve the weight the statement gave it.** L-ISA/set2 against L-ISA/gauss (0.77
   against 0.80) is within the grid noise of the gauss result (±0.05); GISA < ISA reverses at aVDZ, f = 1.2.
3. **It depends on the step chosen.** From L = 2 to 4 (aVTZ, f = 1) the order is ISA 5.45 ≈ L-ISA/set2 5.49 < MBIS 5.57
   < L-ISA/slater 5.76 < GISA 6.38 < L-ISA/gauss 6.61 (Becke 14.05): GISA and L-ISA/gauss move to the back.
4. **It is formamide only.** For the water dimer every stockholder model changes by less than 0.1 kJ/mol from L = 3 to 4,
   with mixed signs; there is no order (MBIS is among the smallest). Only Becke stands out (−2.2 kJ/mol at f = 1).
5. **The scalar is not a separate criterion.** Since E1elst is fixed at a given geometry, E_pen(4) − E_pen(3) = U_3 − U_4:
   it is the rank-4 contribution to the multipole energy, i.e. rank convergence (criterion B) evaluated at short range.
   The SAPT reference cancels. What is specific to the paper's penetration criterion is the *shape* with distance
   (a straight line in ln|ΔE| for every L, curves that do not fan out with L), which the figures in NB5 §6 show, not
   this number.
6. **A small rank-4 increment can come from cancellation.** GISA has the smallest L = 3 → 4 step but large hydrogen
   hexadecapoles (0.23–0.48) and a probe-charge curve at L = 1 that breaks away; the scalar alone would rank it best.

## Defensible wording

"For the formamide dimer at f = 0.9–1.2, with either basis set, the rank-4 contribution to the multipole energy
(equivalently the L = 3 → 4 change in the penetration energy) is about twice as large for MBIS and L-ISA/slater
(1.4–2.6 kJ/mol at f ≤ 1) as for ISA, L-ISA/set2, L-ISA/gauss and GISA (0.5–1.3 kJ/mol); Becke's changes sign. The
finer order within each group depends on the geometry, the grid and the step chosen. For water no stockholder model is
distinguishable."

**Proposed:** revise NB5 §6–7 (and log 004, 008) to this wording, and add the L = 2 → 4 order and the water result to
the scorecard discussion.
