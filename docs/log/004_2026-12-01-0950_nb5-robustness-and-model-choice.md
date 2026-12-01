# 004 · Notebook 5 (advanced): robustness and model choice

**Request.** Dependence of the multipoles on the grid and on the basis sets (main basis and AIM basis: L-ISA standard
and set2); numerical comparison of magnitudes; rank-convergence tests of energies and of the penetration energy,
as an Occam's-razor criterion (Mulvey, Jordan and Misquitta, J. Phys. Chem. Lett. 2026, doi:10.1021/acs.jpclett.5c03649).

**Done.** `05_advanced_robustness_and_model_choice.ipynb`, data in `data/robustness/`, script
`scripts/robustness_data.py`, plan `docs/plans/10_plan_nb05_robustness.md`.
* Criteria: (A) accurate at long range; (B) converges quickly with rank; (C) penetration energy exponential and
  insensitive to rank. Tests: a probe charge −1 along lines against the exact ESP (`DensityOnGrid.esp_at`, gbasis;
  verified against Psi4 GRID_ESP), and the dimers against SAPT(DFT). Becke plays the role GDMA plays in the paper.
* Net charge from integration (up to 6e-4 e) dominates long-range errors → `SiteMultipoles.neutralised()`.
* Warning in the text: Becke at L = 2–3 is *closer* to SAPT at f = 1.5–2 by error cancellation; agreement with a
  reference is not a criterion.

**Current numbers (aVTZ).** Criterion C, |ΔE_pen| from L = 3 to 4, formamide f = 1: GISA 0.51, ISA 0.67,
L-ISA/set2 0.77, L-ISA/gauss 0.80, MBIS 1.44, L-ISA/slater 1.58, Becke 3.44 kJ/mol (same order at f = 0.9, 1.2).

> Note (added at 012): these are ordered *values*; what they support is a grouping, not a strict ranking. See
> `011_2026-12-01-1240_penetration-criterion-ordering.md` and NB5 Section 8.
Effects on |Q_4|: grid ≈ 0.02, main basis (aVDZ → aVTZ) 0.2–0.3, AIM basis up to 0.7.

**Commit:** c8d9ee9 (aVTZ refresh in e44cc40).
