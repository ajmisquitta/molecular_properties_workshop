# Plan: "false alleys" (lead students to an apparent contradiction, then out of it)

Each episode follows one pattern, so students recognise it:

1. **Predict.** A markdown cell poses a question; students write their prediction in an empty cell *before* running anything.
2. **Compute.** The code gives a result that seems to confirm a plausible but wrong idea, or contradicts an obviously right one.
3. **Puzzle.** A short prompt makes the contradiction explicit ("but this cannot be right, because ...").
4. **Resolve.** A second computation (and a collapsed explanation) leads out of the alley.

Status legend: ✓ material already exists (only the framing is new); + needs new computation or data.

| # | NB | The false alley | The contradiction | The way out | Status |
|---|---|---|---|---|---|
| 1 | 1 | "Each atom has a charge; let us compute q_O." Different methods give −0.81 to −0.86 (stockholder) and −0.41 (GDMA). | Which one is *the* charge of oxygen? | The total dipole is identical (1.858 / 1.866 D): charges are not observables, only a way to share the density. Exercise 9.4 then shows how the dipole is split between charges and atomic dipoles. | ✓ |
| 2 | 1 | "The sum rule passed, so the partitioning is right." | Partition with **Becke weights** (purely geometric cells, `BeckeWPart` in horton-part): the sum rule passes *perfectly*, but the atomic moments are large and badly convergent. | The sum rule holds for *any* weights; it tests the integration, not the partitioning. Good partitioning is judged by the convergence of the atomic expansions (NB2, NB3). | + (one more method run; store its moments) |
| 3 | 1 | "Symmetry says these components are zero, yet they are 10⁻⁴: is water not C₂ᵥ?" | Small non-zero s components on O. | The integration grid is aligned with the lab axes, not with the molecule; 10⁻⁴ is the grid error. Refine the grid and watch it shrink (Exercise 9.5, reframed). | ✓ |
| 4 | 1 | "The single-centre moments grow with rank: water must be very anisotropic." | \|Q₄\| > \|Q₂\| > \|Q₁\| about the COM. | It is mostly the atomic charges seen from a distance d (q d^l): move the origin, and the "anisotropy" changes. The atomic moments do not grow (Exercise 9.1, reframed). | ✓ |
| 5 | 3 | "More ranks = better; and look, single-centre L = 4 for formamide is *closer* to SAPT than the distributed model." (−124.5 vs −106.7 vs −79.2 kJ/mol) | Is the single-centre model better after all? | Go to L = 6, 8, 12: −54.5, −69.8, −340 kJ/mol. The series diverges; L = 4 was an accident (Section 6). | ✓ (reorder Sections 5 and 6 into one episode) |
| 6 | 3 | "Every multipole of a neon atom is zero, so two neon atoms have no electrostatic interaction." | SAPT(DFT) gives −0.10 kJ/mol at R_eq, attractive. | Penetration: all of E(1)elst is overlap (Gauss's-law picture). | ✓ (add the explicit prediction) |
| 7 | 3 | "The distributed model has converged with rank, so its remaining error must be numerical." | Adding ranks changes nothing, but the error at R_eq is 24% of E(1)elst. | Not a truncation error: penetration, which no power series in 1/R can describe (exponential decay). | ✓ |
| 8 | 3 | "Two neutral spherical atoms always attract electrostatically" (generalising from 6). | H–H: E(1)elst becomes *repulsive* below 1.38 bohr. | Close enough, the nuclear repulsion of the incompletely screened nuclei wins (Exercise 7.2, reframed). We made this very mistake while writing the tutorial. | ✓ |
| 9 | 3 | "The penetration energy decays like the density, e^{−2√(2I) R}." | The fitted β is 10–30% smaller, and for Ne much smaller. | Overlap integrals carry a polynomial prefactor, and Gaussian basis sets have the wrong tail (Exercise 7.3, with aug-cc-pVTZ). | ✓ / + (aVTZ data) |
| 10 | 2 | "A higher-rank single-centre model gives a better potential everywhere." | Near the molecule, the single-centre ESP gets *worse* with L. | Sphere of divergence again, now in the potential; distributed models do not suffer from it. | done (NB2, Ex. 3.1 and §6) |
| 11 | 1 | "Rotating the molecule changed Q₁₁c, so the dipole changed." | Component values change under rotation. | Components depend on the axes; \|Q_l\| does not (rotation invariants). | ✓ |

**Suggested first set:** 2, 5, 6 and 8 (the strongest contradictions), then 1, 3, 4, 7 and 11 (reframing of existing
material), and 10 with NB2. Number 2 needs Becke partitioning added to the pipeline (horton-part's `BeckeWPart`).

## Status (1 December 2026)

Implemented: **2** (NB1 §8.1, with stored Becke moments and Exercise 8.2), **5** (NB3 end of §5, resolved in §6;
the re-expanded single-centre series for formamide gives −106.1 kJ/mol at L = 5, within 1 kJ/mol of SAPT(DFT), then
diverges), **6** and **8** (NB3 start of §7; Exercise 7.2 now checks the H–H formula numerically). While writing 6 the
Gauss's-law paragraph of NB3 was corrected: A's *nucleus* in B's potential is repelled; A's *electrons* are attracted.
Still to do: 1, 3, 4, 7, 11 (reframing of existing exercises), 9 (needs aVTZ data). Done since: 10 (NB2).

**MBIS and L-ISA together (1 Dec 2026, at Alston's request).** All main analyses now show both distributed models:
NB1 §8.1, NB3 §5–8 (`DM_METHODS`), NB4 workflows. NB3 has a new **Section 9 (Advanced): MBIS or L-ISA?** with three
convergence measures (energy increments by l1 + l2, per-rank potential on 1.4/2.0 × vdW surfaces, per-atom |Q_l|),
ISA as the unconstrained reference, and Exercises 9.1 (add GISA) and 9.2 (low-rank truncation: MBIS better at L <= 2).
Finding with the stored aVDZ data: L-ISA converges somewhat faster than MBIS for formamide (L 3 -> 4: -1.0 vs -1.7
kJ/mol at f = 1), equal for water; L-ISA's H hexadecapoles (0.2-0.26) are an artefact of the default Gaussian pro-atom
basis and should be revisited with the set2 basis.
