# 016 — NB2 §9: L-ISA + penetration, and the link to the rank

**Request (AJM).** Include L-ISA + penetration (or leave it for an exercise?). These models are inevitably linked to the
maximum rank of the expansion, so an exercise or example should show this.

## What changed (NB2 §9)

* **The penetration term is now general.** V_pen(r) = (N − n(r))/r − ∫_r^∞ 4πr'ρ dr' is computed numerically from the
  stored pro-atom radial densities (`meta["proatoms"]`), normalised to Z_a − q_a.
  - The same code serves MBIS (Slater shells; it reproduces the analytic formula to 0.02 kJ/mol/e), L-ISA (set2
    Gaussians), ISA and GISA.
  - The Slater closed form and the H formula stay in the text.
* **L-ISA is included in the main example** (not left to an exercise). rms on the ρ = 10⁻³ surface, kJ/mol/e:

  | water | L=0 | 1 | 2 | 3 | 4 |
  |---|---|---|---|---|---|
  | MBIS | 32.3 | 12.6 | 8.1 | 7.9 | 7.9 |
  | MBIS + pen | 30.1 | 9.1 | 3.3 | 2.9 | 2.9 |
  | L-ISA | 29.2 | 13.4 | 8.1 | 7.9 | 7.9 |
  | L-ISA + pen | 26.9 | 9.3 | 2.9 | 2.6 | 2.6 |

  | formamide | L=0 | 1 | 2 | 3 | 4 |
  |---|---|---|---|---|---|
  | MBIS + pen | 13.8 | 7.5 | 4.7 | 2.4 | 2.6 |
  | L-ISA + pen | 12.9 | 6.0 | 3.1 | 1.8 | 2.0 |

  - Without the term MBIS and L-ISA cannot be told apart; with it L-ISA is clearly better.
  - The term helps little at L = 0 and fully from L = 2.
  - For formamide the best combined rank is 3, not 4.
* **Rank example (new code cell).** The scale s (pro-atoms contracted as ρ → s³ρ(sr)) that minimises the surface
  error, at each rank:

  | | L=0 | 1 | 2 | 3 | 4 |
  |---|---|---|---|---|---|
  | water MBIS | 0.897 | 0.952 | 0.972 | 0.975 | 0.974 |
  | water L-ISA | 0.950 | 0.988 | 1.014 | 1.017 | 1.017 |
  | formamide MBIS | 0.986 | 0.954 | 0.963 | 0.981 | 0.984 |
  | formamide L-ISA | 1.009 | 0.995 | 0.991 | 1.005 | 1.007 |

  - A fitted parameter depends on the rank, because at low rank it absorbs truncation error, so it is not
    transferable between ranks.
  - From L = 2 the scales settle within a few per cent of 1. For L-ISA the parameter-free model is essentially the
    fitted one.
* **Exercise 9.1 (new):** add ISA and GISA. Solution:
  - ISA = L-ISA (2.5 / 2.0).
  - GISA is worst with the term (4.2 / 4.3), although all four agree to 0.1 without it. GISA's best scale is 1.06,
    i.e. its Gaussian pro-atoms are too diffuse in the overlap region.
  - **A possible new criterion:** how well the pro-atom describes the penetration potential. It separates methods
    where the moments cannot. This may be worth a line in NB5 §8.5 later; I have not added it.
* Exercise 9.2 now also asks whether the best rank for the energy agrees with the best rank for the potential.
