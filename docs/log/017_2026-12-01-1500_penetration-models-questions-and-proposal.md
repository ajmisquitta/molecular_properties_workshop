# 017 — Penetration models: answers, a prototype, and a proposal (nothing implemented in the notebooks)

**Request (AJM).**
- Add a final comparison of E(1)elst with the models (including penetration): a graph, with a panel of errors below.
- Are the penetration models derived self-consistently for each method?
- How is the penetration term fitted for L-ISA? Its AIM densities are not pure exponentials, so weights and fitting
  range change the exponents. Fit the AIM tails with a confidence, and carry that confidence into the penetration
  model.
- Give an opinion before implementing.

## Answers

1. **Self-consistent per method: yes.**
   - Each model uses its own multipoles, its own charges q_a, and its own pro-atom density, normalised to Z_a − q_a.
   - Caveat: the term uses the *pro-atom* (the method's spherical model of the atom), not the spherical average of the
     AIM density itself. For ISA the two coincide at convergence. For L-ISA the pro-atom is the best representation of
     the spherical average within the set2 basis. For MBIS it is a constrained Slater fit.
   - Using the spherical averages of the AIM densities directly would be fully self-consistent for every method. It
     needs compute mode, or a new stored quantity.
2. **No exponents are fitted, for L-ISA or for MBIS.** The pro-atom radial density is stored on a grid. The penetration
   potential comes from it by the Gauss's-law integrals, numerically. The only fitted number in §9 is the illustrative
   global scale s. So the window/weights problem does not arise in the current model. It arises as soon as an
   analytic (Slater-type) form is wanted, as in the EFP, AMOEBA or ISA-FF energy models.

## Prototype (scratch, not in the notebook): a parameter-free energy model

- E(1)elst ≈ U_L + Σ_{a∈A,b∈B} [E_sph(a,b; R_ab) − q_a q_b/R_ab]. E_sph is the exact Coulomb energy of two spherical
  atoms (nucleus + pro-atom cloud).
- It is computed with one-dimensional integrals: the spherical average of V_a over a sphere about b is
  (1/2Rr') ∫_{|R−r'|}^{R+r'} t V_a(t) dt.
- Checked against the exact H–H E(1)elst: 4e-4 relative at R = 1 bohr, 3e-3 at R = 8.

| kJ/mol | f | E1elst (SAPT) | U4 | U4 + pen |
|---|---|---|---|---|
| water, MBIS | 0.9 | −50.2 | −34.4 | −51.0 |
| | 1.0 | −33.8 | −25.7 | −33.1 |
| | 1.5 | −8.41 | −8.11 | −8.29 |
| | 2.0 | −3.55 | −3.53 | −3.42 |
| water, L-ISA | 1.0 | −33.8 | −25.7 | −34.8 |
| | 2.0 | −3.55 | −3.53 | −3.44 |
| formamide, MBIS | 1.0 | −106.5 | −78.4 | −102.5 |
| | 2.0 | −12.98 | −12.84 | −12.31 |
| formamide, L-ISA | 1.0 | −106.5 | −78.5 | −103.4 |
| | 2.0 | −12.98 | −12.85 | −12.30 |

- Near equilibrium the parameter-free term recovers ~90–110 % of the penetration energy.
- **A long-range artefact:** at f = 2 the term is *positive* (+0.1 water, +0.5 formamide), against the true
  E1 − U4 = −0.02 and −0.14. The likely cause is the pro-atom tails seen by the charged atoms (q_a × the tail of
  ρ_b beyond a's nucleus). That is exactly where the tails are least reliable (Gaussian basis, and Gaussian pro-atom
  functions; NB5 §9). This needs to be understood before the figure is final, and it supports the case for a
  confidence measure on the tails.

## Opinion on fitting the tails with a confidence

* Agreed it is worth doing, with one warning: the statistical σ of a least-squares fit of ln ρ = ln A − ζr will be
  tiny and misleading, because the residuals are systematic (the local decay rate wanders between 1.8 and 2.7 bohr⁻¹,
  NB5 §9), not noise.
* A more honest confidence is the **sensitivity to the fit window and weighting**:
  - fit ζ over physically defined windows, e.g. ρ between 10⁻² and 10⁻⁴, 10⁻³ and 10⁻⁵, 10⁻⁴ and 10⁻⁶ (the overlap
    region at contact and beyond);
  - try weights such as r²ρ or the integrand of the penetration energy;
  - report ζ as a range.
* Propagate the range: E_pen with ζ_min and ζ_max gives a band. The parameter-free numerical model is the reference,
  so the gap from the band is the cost of the Slater approximation.

## Proposal (awaiting AJM's decision)

1. A final comparison figure: E(1)elst (SAPT(DFT)) and U_L for SC, MBIS and L-ISA, and MBIS + pen and L-ISA + pen
   (parameter-free), against R for water and formamide, with an error panel below. Multipoles at L = 4; other ranks
   as an exercise.
2. Tail fits for the L-ISA (and ISA) atoms over several windows: a table of ζ ranges, and a band in the figure.
   MBIS needs no fit, since its shells are already Slater functions, which makes it a useful contrast.
3. First, resolve the long-range artefact.
4. **Placement:**
   - Option (a): NB2 §10 (energy).
   - Option (b, recommended for leanness): move the energy part to NB3 as an advanced section. NB3 already has the
     SAPT data, the dimer machinery, the penetration energy and the exact H–H E(1)elst. NB2 §9 would then stay at the
     level of the potential.
