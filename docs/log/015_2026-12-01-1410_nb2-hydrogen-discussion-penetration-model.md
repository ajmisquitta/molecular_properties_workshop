# 015 — NB2: the hydrogen atom, a Discussion section, and an advanced penetration model

**Request (AJM).**
- Put the neon note in a section titled "Discussion".
- Explain from theory why the multipole expansion cannot match E(1)elst, using the analytic potential of H.
- Lead from that to full models with an explicit penetration term whose parameters come from the AIM densities, as an
  advanced topic, and point students to Slipchenko and Gordon and others.

## Changes to `notebooks/02_potential_analysis.ipynb`

* **§1, new subsection "An exact example: the hydrogen atom".**
  - V_H(r) = (1 + 1/r) e^{−2r}. Every moment is zero, so the multipole expansion is zero at every rank; V_H is all
    penetration and decays like the density.
  - Generalised to atoms in molecules: q_a/r plus a positive exponential term.
  - Consequence for E(1)elst = Σ_b Z_b V_A(R_b) − ∫ρ_B V_A: a multipole model differs wherever the densities overlap,
    and they always overlap a little. Pointer to NB3 §7, which already has the exact H–H E(1)elst and its sign change.
* **§2:** a code cell checks V_H against numerical integration of the 1s density (agreement 3e-9 hartree), with a plot.
* **New §7 "Discussion":**
  - why multipoles cannot reproduce E(1)elst (H; the surface floor of 8–9 kJ/mol/e that does not move with rank);
  - **neon**: the plot stops at 4 Å because beyond ~4.5 Å V < 1e-6 kJ/mol/e. That is a small difference of large
    nuclear and electronic terms, below the precision of the Gaussian integrals, so V becomes noise and changes sign.
    The density has no such cancellation;
  - where the penetration error lives (where neighbours sit);
  - what can be done about it → §9.
* §8 Summary (was §7). Plan list updated.
* **New §9 (advanced) "Adding an explicit penetration term".**
  - Each atom = multipoles + the exact potential of its nucleus and spherical Slater shells:
    q_a/r + Σ_k N_k (1/r + ζ_k/2) e^{−ζ_k r}. This is exact for H.
  - No new parameters: it uses the stored **MBIS shells**, with populations scaled to Z_a − q_a.

  rms ΔV on the ρ = 10⁻³ surface, kJ/mol/e:

  | | MBIS L=2 | + pen | MBIS L=4 | + pen |
  |---|---|---|---|---|
  | water | 8.1 | 3.3 | 7.9 | 2.9 |
  | formamide | 11.1 | 4.7 | 9.2 | 2.6 |

  - The rest is the penetration of the non-spherical parts. The term fades by k ≈ 2.
  - For Ne the term is right close in but decays too fast (MBIS exponent 3.25 > the density's rate; NB5 §9).
  - Route to energies (Slater–Slater Coulomb integrals, damping of the higher terms), with references:
    Freitag–Gordon–Jensen–Stevens 2000 and Slipchenko–Gordon 2007 (EFP); Stone 2011 (damping functions);
    Piquemal–Gresh (SIBFA) 2003; Wang et al. 2015 and Rackers et al. 2017 (AMOEBA); Vandenbrande et al. 2017 (MEDFF,
    from MBIS); Van Vleet et al. 2016 (ISA force fields); Cisneros et al. 2006 (GEM). **All CHECK-REF.**
  - Ex 9.1 (scale the exponents), Ex 9.2 (→ E(1)elst model of the water dimer, linked to NB3 further exercise 2).
* **Finding (solution 9.1):** the best scale of the MBIS exponents is about 0.975 (2.6 vs 2.9 kJ/mol/e). Moving them
  towards 2κ (scale ~0.8) makes the surface error 20 kJ/mol/e. A penetration model needs the right density where
  molecules overlap, not the right asymptote. This is consistent with your point about MBIS tails (NB5 §9), and it
  sharpens it.

## Points to check

* Whether §9 should stay in NB2 (potential level, as now) or move to NB3 (energy level), or both.
* The reference list above (from memory).
