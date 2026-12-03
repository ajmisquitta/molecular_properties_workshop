# 034 — Introductory and AIM notebooks, version 2 (I1, I2, A1, A2)

**Request.** Bring the features of the newer notebooks into the older ones (I1, I2, A1, A2): more analysis after
each result, better hints for exercises followed by an analysis, more careful explanations of code with
self-explanatory names, and solutions to all problems at the bottom.

## What was done

* Version 1 of the four notebooks archived in `notebooks/archive/` (`*_v1.ipynb`).
* Each notebook now has a builder, `notebooks/_build/build_I1.py`, `build_I2.py`, `build_A1.py`, `build_A2.py`
  (edit the builder, then run it; the builders write into `1_introduction/` and `2_aim_introduction/`).
* Every code cell has a "what and why" note before it and an **Analysis** cell after it, written from the executed
  output. Every exercise has three collapsed blocks: Hint: what to do, Hint: code, Analysis. Solutions at the end.
* Names: e.g. `q_list, xz_list → charges, positions`; `QA_global → moments_A`; `U_sc, U_dma → energy_single_centre,
  energy_dma`; `x, P, Q → x_grid, density_P, density_Q`; `rhoA0 → proatom_A`; `kl, l1 → kl_divergence, l1_distance`.
* All notebooks execute without errors or warnings; every hint and solution code block was run (`/tmp/runtest.sh`).

### New exercises

| Notebook | Exercises |
|:---|:---|
| I1 | 3.1 linear quadrupole; 7.1 ranks needed for 1e-6; 8.1 choosing the origin; 9.1 the axial formula for off-axis charges (false alley) |
| I2 | 1.1 coefficient table and two dipoles; 2.1 site moments rebuild the global moments; 4.1 square vs triangle truncation; 5.1 predicting ranks from the convergence ratio; 6.1 (extra) polar pseudo-molecule |
| A1 | 3.1 bounded vs unbounded measures; 4.1 forward vs reverse KL fit; 5.1 different decay rate vs displacement |
| A2 | 2.1 cost of the Hirshfeld partition = KL(mol‖pro); 4.1 Becke sharpness and the dipole sum rule; 5.1 Hirshfeld-I and the ion library; 6.1 ISA on the bonded molecule |

## Errors found and fixed (please check)

**I1**
* **Section 9 (six charges) was wrong.** Four charges are off the z axis, but the moments and potential used the
  axial (Legendre, m = 0) formula, which treats each off-axis charge as a ring. The error stalled at ~0.2–0.5 for any
  L (also in the v1 figures), and the "dark lobes" explanation (portrait of P_{L+1}) did not describe that error.
  Now `full_multipole_potential` uses the addition theorem, Σ_i q_i Σ_l r_i^l/r^{l+1} P_l(cos ω_i) (all 2l+1
  components per rank). The old mistake is Exercise 9.1 (a false alley).
* Convergence law: relative error ≈ (a/r)^{L+1} (not ^{L+2}); verified on the polar axis to 3 digits.
* The derivation's Step 3 rewritten cleanly (no "Wait — that is not quite right").
* Claim "errors are largest near the equatorial plane" corrected: the error is exactly zero on z = 0 for the
  dipole pair; the *relative* error is largest near the equator.
* Literal TAB characters in plot labels (`\cos<TAB>heta`) fixed.

**I2**
* `exact_energy_1d` was called with positions and charges swapped in the Section 4 printout (gave −70.8 E_h).
* The R grid started at contact, where two like charges coincide; it now starts at R = 4 bohr.
* Convergence ratios now include both spheres: ρ_single = 2(b+δ)/R, ρ_DMA = 2δ/(R−2b) (were (b+δ)/R, δ/(R−2b)).
* **"DMA L = 2 beats single-centre L = 8" was false.** The DMA sites carry only odd moments; L = 2 equals L = 1 and
  is 15 % in error at 4.6 bohr (single centre L = 8: 11 %) and 1 % at 10 bohr. DMA with L = 3 (dipole + octupole)
  beats single-centre L = 8 out to ~12 bohr; beyond that the single centre wins. Text and summary changed.
* Analytic site moments corrected (site Q_2 = 0, not qδ²).
* One general `site_model_energy` function now handles both models (the single centre is a one-site model).

**A1**
* The tail fraction was computed with `trapezoid(local[mask], x[mask])`, which integrates across the gap
  between −2 and 2 and gave nonsense (KL "−5 % from the tail" for Laplace vs Gaussian). With `tail_fraction`
  (np.where) the forward KL takes 54 % of its value from |x| > 2: the original prose was right, the number was not.
* Section 7 (tail bump) analysed: only the forward KL increases with the tail weight; L1, L2 and the reverse KL
  decrease (P approaches Q near |x| ≈ 1).

**A2**
* The Section 2 "verification" scanned the reference width; it showed min KL(mol‖pro) over references (an ISA-type
  statement), not that the stockholder partition is the minimiser. Now the weights are perturbed with three shapes;
  the minimum is at ε = 0, and the cost equals KL(ρ_mol‖ρ_pro) (identity proved in 6.1). The width scan is Ex 2.1.
* The model molecule equalled its pro-molecule, so Hirshfeld returned the pro-atoms. It now has a 0.4 e bond charge.
* The dipole table compared Σμ_a with ∫xρ; now the sum rule Σ(q_a x_a + μ_a) = μ_mol is checked (holds for all).
* The "subset independence" demo was tautological and claimed Voronoi/L2 violate it (Voronoi does not). Replaced by
  the L2 partition, ρ_a = ρ_a^0 + (ρ_mol − ρ_pro)/2, which gives negative densities (−0.05 e for B).
* Hirshfeld-I explained: it converges to N_B = 3.897, not 4, because of the ion "library"; Ex 5.1 shows p = 0.776
  recovers 4.000.
* ISA symmetrisation vectorised (np.interp; mirror point off the grid → use the other value); KL(mol‖pro) shown to
  decrease monotonically.
* BS-ISA basis: "Slater-type functions" → s-type Gaussians (CamCASP ISA set2). "Misquitx" typo. Ayers reference
  changed to Theor. Chem. Acc. 115, 370 (2006). References carry `<!-- CHECK-REF -->`.
* Explorer: `ax.axhline(0.5, 'k--')` would have raised an error; fixed.

## Not done

* `5_in_progress/` (I1a variant, SAPT scans) not upgraded.
* Please check the A2 reference list and the statement that ISA minimises KL(ρ_mol‖ρ_pro) over spherical pro-atoms.
