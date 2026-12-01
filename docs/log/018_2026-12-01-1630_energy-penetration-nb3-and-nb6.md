# 018 — Penetration energy model in NB3 §10, a simpler NB2 §9, and Notebook 6 (tail fits and confidence)

**Request (AJM).**
- Put the energy part in NB3. Keep the simple model in NB2, with a pointer to the advanced analysis.
- Put the more advanced model, including the confidence of the tail fits, in a notebook of its own.

## Code: `dmtools/penetration.py` (new) + `tests/test_penetration.py`

- `spherical_atoms(model, scale)`, `penetration_potential`, `pair_penetration_energy`, `penetration_energy`,
  `penetration_profile`.
- **The long-range artefact of log 017 was numerical.** The prototype subtracted q_a q_b/R from a numerically
  computed Coulomb energy. The module uses the identity E_pen = Z_b P_a(R) + q_a P_b(R) − ∫ρ_b⟨P_a⟩, so the q/r parts
  cancel analytically.
- P(r) is integrated directly, from a positive integrand. This is done on a grid that is logarithmic below 1 bohr and
  uniform above, with ln ρ interpolated linearly in r.
- Tests:
  - exact H potential to 1e-3 relative;
  - H–H E(1)elst to 2e-3;
  - charged C–N pair < 1e-8 hartree at 14 bohr.
- Corrected numbers (kJ/mol), E1 − U4 vs the spherical penetration term:

  | | f = 1.0 | f = 1.5 | f = 2.0 |
  |---|---|---|---|
  | water, MBIS | −8.16 / −7.91 | | −0.02 / −0.00 |
  | water, L-ISA | −8.11 / −9.54 | | |
  | formamide, MBIS | −28.1 / −24.0 | −1.61 / −0.68 | |
  | formamide, L-ISA | −27.9 / −24.8 | −1.57 / −1.13 | −0.13 / −0.05 |

## NB2 §9 (simpler)

- Uses `dmtools.penetration` instead of inline integration code.
- The energy paragraph is replaced by a pointer to NB3 §10 and NB6, plus the reading list.
- New Ex 9.2: is the fitted scale a property of the atoms or of the fit points? On the k = 1.4 shell the best scales
  are MBIS 0.95 and L-ISA 1.00, against 0.975 and 1.02 on the surface.

## NB3 §10 (new): "Putting the penetration back, without parameters"

- **The final comparison figure:** E(1)elst (SAPT(DFT)) and the models for water, formamide and Ne₂, with an
  error panel below. The models are SC, MBIS and L-ISA at L = 4, and MBIS + pen and L-ISA + pen.
- Errors at f = 1 (kJ/mol):

  | | water | formamide |
  |---|---|---|
  | MBIS | 8.2 | 28.1 |
  | MBIS + pen | 0.25 | 4.1 |
  | L-ISA + pen | −1.4 | 3.2 |

  - Ne: MBIS + pen recovers only ~40 % (its tails are too compact).
  - For water MBIS + pen is better; for formamide L-ISA + pen is better. On the potential (NB2) L-ISA was better for
    both.
- Ex 10.1 (rank): for formamide the L-ISA + pen error is 8.7 / 4.0 / 3.2 at L = 2 / 3 / 4.
- Ex 10.2: ISA ≈ L-ISA; GISA over-corrects (−6.4 at f = 1 for formamide).

## Notebook 6 (new): `06_advanced_penetration_models_and_tail_fits.ipynb`

1. **Local decay rate of the L-ISA pro-atoms.** There is no single exponent: for C in formamide it goes from 2.6 to
   1.6 bohr⁻¹.
2. **Tail fits** in three density windows (10⁻²–10⁻⁴, 10⁻³–10⁻⁵, 10⁻⁴–10⁻⁶), unweighted and weighted by 4πr²ρ.
   - The statistical errors are 0.002–0.08 and misleading, because the residuals are systematic.
   - The spread over windows is the honest confidence: 0.08–0.10 for O and N, 0.3–0.9 for C and H.
3. **Two analytic models:**
   - S: core electrons at the nucleus, all valence electrons in one Slater cloud with the tail ζ;
   - T: the numerical pro-atom with only its tail replaced by the fit.
   - **Model S fails:** 1.5–3.5× too much penetration at equilibrium, and very window-dependent. A tail exponent
     cannot also hold the valence population.
   - **Model T** changes by < 5 % between windows at contact. Δζ = ±0.1 gives ±6–7 % at f = 1, 20 % at f = 1.5 and
     30 % at f = 1.75, roughly R·Δζ.
4. **Exercises and solutions (verified):**
   - 3.1: adding r^{2β} makes ζ *less* stable (spread 0.79 for O; even negative ζ for H and C), because ln r and r are
     collinear over a window.
   - 4.1: fitting the S exponents to the water energy (scale 1.105) does not transfer to formamide (30 % low at f = 1).
   - 4.2: MBIS has zero spread (pure exponentials by construction) but biased exponents: "precision without accuracy".
5. **Discussion:** a fitted exponent is a property of the fit as well as of the atom. The confidence in the energy
   depends on the model form. The question of fitting to tails or to energies. A simplest-useful-model view:
   parametrise only what the partitioning does not describe well (model T).

## Also

- README (Notebook 6), `docs/code_guide.md` (penetration module).
- Tests: 124 passed in the cloud.

## Points to check

* Model T as presented is my construction (numerical pro-atom + fitted tail), as a contrast to model S. Is that the
  framing you want, or would you prefer the comparison to be with a published form (e.g. the core + Slater-shell
  model of Wang et al. with exponents from the tails)?
* NB6 uses L-ISA pro-atoms as the "AIM densities". For L-ISA/ISA they are close to the spherical averages of the AIM
  densities, but not identical. Fitting the true spherical averages would need compute mode or new stored data.
