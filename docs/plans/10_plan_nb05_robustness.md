# Plan: Notebook 5 (advanced): How robust are distributed multipoles, and how do we choose between them?

Requested by Alston (1 Dec 2026): explore the dependence of the multipoles on the integration grid and on the basis
sets: the main (wavefunction) basis and, more usefully here, the AIM expansion basis of L-ISA (the standard basis and
the set2 basis taken from BS-ISA). Analyse the multipoles numerically (magnitudes), and the energies with a rank-convergence
test. Because distributed multipoles are not observables, an *exterior* criterion is needed to rank them: Occam's razor,
i.e. the model that is accurate at long range with the fewest ranks, and whose penetration energy is physically sensible
(exponential) and insensitive to rank, as argued in Mulvey, Jordan and Misquitta (2026) for graphene and the PAHs.

## Data (`data/robustness/<monomer stem>/`)
Produced by `scripts/robustness_data.py` from the stored fchk files (needs horton-part, not Psi4):
* `<grid>__<variant>.json`: moments (dmtools JSON) for grids medium-100, fine-150, veryfine-200, ultrafine-250 and
  variants mbis, lisa-gauss, lisa-slater (all grids); isa, gisa, becke (fine-150). lisa-set2 when the basis arrives.
* `esp_lines.json`: the exact electrostatic potential (analytic, gbasis) along probe lines: the normal to the molecular
  plane through the centroid, and outwards through each atom, 1.5–10 Å.
* Main basis: the same files for the aug-cc-pVTZ fchk files when they exist (Psi4 run on Alston's machine).

## Outline
0. Why: atomic multipoles are not observables; numerical choices; criteria (Occam's razor).
1. Set-up and data discovery (variants found by file name; set2 and aVTZ picked up automatically).
2. The integration grid: N and the net charge; changes of the atomic moments with grid; the net-charge error dominates
   long-range comparisons → `SiteMultipoles.neutralised()`.
3. The AIM basis (L-ISA gauss / slater / set2) against MBIS, ISA and GISA: charges and |Q_l| per atom.
4. The main basis (aVDZ → aVTZ), when the data exist; otherwise the commands to make them.
5. Criterion 1: rank convergence at long range: a point charge scanned along the probe lines against the exact ESP;
   the dimer energies against SAPT(DFT) at f = 1.5, 2.0.
6. Criterion 2: rank convergence of the penetration energy: ln|ΔE_L| at short range for the probe charge, and
   E1elst − U_L for the dimers, L = 0 … 4. Becke as the "bad model" contrast (the role GDMA plays in the paper).
7. Scorecard and discussion. Exercises (set2, grids, GISA, new molecule), solutions, references.

## Findings so far (aVDZ, fine grid unless stated)
* Grid: atomic moments change by ≤ 1e-3 (l ≤ 2) and ≤ 2e-2 (l = 4) between fine and veryfine; much smaller than the
  differences between methods or AIM bases (0.1–1). L-ISA with the Slater basis fails on ultrafine-250 for formamide
  (horton-part: "`y` must contain only finite values").
* Net charge: up to 6e-4 e (formamide, MBIS, fine); not monotone in the grid; it sets a 0.1 kJ/mol floor at 4–10 Å for a
  probe charge. Neutralised, every L = 4 model reproduces the exact ESP beyond 4 Å to ≈ 0.005 kJ/mol.
* AIM basis: L-ISA/gauss has large H hexadecapoles (0.2–0.26); L-ISA/slater removes them but gives C a large
  hexadecapole (1.72), like MBIS (1.55); ISA: H 0.01, C 0.68. The AIM basis matters as much as the method.
* Penetration rank convergence (formamide dimer, f = 1, L = 3 → 4): MBIS −1.7, L-ISA/slater −1.9, L-ISA/gauss −1.0,
  ISA −0.6, GISA −0.5 kJ/mol; Becke changes sign and size with L (fails, as GDMA does in the paper).

## set2 (added 1 Dec 2026)
CamCASP `basis/auxiliary/ISA/set2` (uncontracted s Gaussians, even-tempered ratio 2) converted with
`scripts/camcasp_basis_to_json.py` into the library `data/lisa_bases/` (with copies of horton-part's gauss and slater).
L-ISA/set2 reproduces ISA: charges to 0.003 e, |Q_4|(H) 0.02, |Q_4|(C, formamide) 0.84 (ISA 0.68); criterion C
(L 3->4, f = 1): 0.85 kJ/mol (ISA 0.63, gauss 0.96, MBIS 1.73). Cost: ~560 iterations for formamide (gauss 167).
Fails on ultrafine-250 (as slater does for formamide): pro-atom weights 0/0 at the outermost points (likely).
Paper: Mulvey, Jordan, Misquitta, J. Phys. Chem. Lett. (2026), doi:10.1021/acs.jpclett.5c03649.

## Waiting for
* aVTZ fchk files (main basis).

## aVTZ refresh (1 Dec 2026)
NB5 now uses aVTZ (L-ISA/set2 default) for Sections 3, 5–7; aVDZ for the grid study (Section 2) and as the other end
of the main-basis comparison (Section 4, new text and Exercise 4.1 solution). aVTZ numbers: criterion C (L 3→4,
formamide, f = 1): GISA 0.51, ISA 0.67, L-ISA/set2 0.77, gauss 0.80, MBIS 1.44, slater 1.58, Becke 3.44. Main basis
aVDZ→aVTZ changes |Q_4| by 0.2–0.3 (GISA 0.68); grid ≪ main basis ≲ AIM basis.
