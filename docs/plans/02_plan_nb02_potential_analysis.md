# Plan — Notebook 2: How good is a multipole model? The electrostatic potential

> **Status (1 Dec 2026): version 2** (log 024): §4 energies vs E(1)elst (residual exponential, weak in L; H atom as
> the way out), §5 line and surface, §6 formamide, §7 3D surfaces (plotly / mayavi; molecule inside; levels 1e-2,
> 1e-3, 1e-4), §§8–10 Discussion, Summary, Advanced. Version 1 is in `notebooks/archive/`.
>
> **Earlier status: built, lean version** (`notebooks/_build/build_nb02.py`; log 014). Kept: theory, exact ESP
> (gbasis, stored in `data/esp/`), plane maps (SC L = 1, 2, 4; MBIS L = 0, 2, 4; L-ISA L = 4), a line (power laws,
> penetration, Ne), isodensity surface and vdW shells, formamide, false alley 10 (Ex. 3.1). Dropped to keep it short:
> separate Psi4 GRID_ESP route (the test suite checks gbasis against it), perpendicular plane, rays from the COM,
> interactive widgets, 3D plotly view, ISA/GISA/Becke (Notebook 5 covers them), ESP-fitted charges (Notebook 5, §8.4).
> Exercises as planned, plus 6.1 (choice of origin). Off-atom-site charge models from ISA-type atoms: a separate
> project (AJM, 1 Dec).

**File:** `notebooks/02_potential_analysis.ipynb`
**Env:** `dmtut`, or `analysis-only` with pre-computed ESP grids
**Student time:** ~2 h
**Inputs:** moments JSON and fchk files from NB1 (or `data/precomputed/`)

## Learning objectives

1. Write the exact electrostatic potential of a molecule from its nuclei and electron density, and the multipole approximation to it: single-centre and distributed, truncated at rank L.
2. Compute the exact ESP from the wavefunction on arbitrary point sets.
3. Quantify the error of each model as a function of rank, distance and partitioning method.
4. Recognise three regimes: algebraic convergence far away, slow or no convergence at moderate distance (single-centre), and **penetration** close to the molecule, where no finite-rank model can be exact because the density has an exponential tail.

## Outline

### §1 Theory (markdown)
- Exact potential: V(r) = Σ_a Z_a/|r − R_a| − ∫ ρ_e(r′)/|r − r′| d³r′.
- Multipole potential (Stone): V(r) ≈ Σ_{l≤L} Σ_κ Q_lκ I_lκ(r − O), with I_lκ(r) = R_lκ(r)/r^{2l+1}. Distributed: Σ_a Σ_{l≤L} Σ_κ Q^a_lκ I_lκ(r − R_a).
- Where it comes from: the Laplace expansion of 1/|r − r′| converges for r > r′. For point charges this gives the sphere of divergence of the parent series. A molecular density has no edge, though: part of the density always lies outside any sphere. The expansion is therefore only asymptotic, and the leftover error, which decays exponentially, is the *penetration* error in the potential.
- Distributed expansions: each site's "sphere" is atomic-sized, so they converge faster and closer in, but they still show penetration where the atomic tails reach.

### §2 The exact ESP
- Primary route: Psi4 `oeprop(wfn, "GRID_ESP")` with points written to `grid.dat`, wrapped in `dmtools.potential.esp_psi4(wfn, points_bohr)`. Check units (Å vs bohr) against a far-field dipole test.
- Cross-check: gbasis `electrostatic_potential` from the fchk (`esp_gbasis`). Check its sign convention.
- Sanity checks: at 30 Å the exact V must match the dipole term (Q₁ I₁) to < 1%; at a nucleus V must blow up like Z/r.

### §3 Point sets
1. **Planes**: molecular plane (yz for our water frame) and the perpendicular plane, on a 0.1 Å grid with a ±6 Å window.
2. **Shells** at k × vdW radius (k = 1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0), using Fibonacci-sphere points around each atom with interior points removed. These are the classic CHELPG/MK fitting shells and simple to build.
3. **Isodensity surfaces** ρ = 10⁻³ and 10⁻⁴ a.u.: ρ on a cube grid → `skimage.measure.marching_cubes` → vertices. The 10⁻³ surface is the "molecular surface" that chemists use.
4. **Radial rays** from the COM along chosen directions (along O–H, along the C₂ axis, perpendicular to the plane).

### §4 Maps
- Panels: V_exact, then ΔV = V_model − V_exact for single-centre (SC) L = 1, 2, 4 and for distributed MBIS / L-ISA L = 0, 2, 4.
- Overlay the ρ = 10⁻³ contour and the circle of radius max_a|R_a − COM| (the "nuclear" sphere). Use a symmetric log colour scale for ΔV.
- Observations to steer students towards:
  (i) SC errors are huge inside and near the molecule and grow with L there: asymptotic, not convergent;
  (ii) distributed errors are small everywhere outside the ρ = 10⁻³ surface;
  (iii) all models fail inside the density, which is penetration in the potential.

### §5 Statistics
- RMSE and max |ΔV| on each shell and isodensity surface, as a function of L (0–4), for SC, MBIS, L-ISA, (ISA, GISA, GDMA). Report in kJ mol⁻¹ e⁻¹ (with a.u. alongside).
- Plots: RMSE vs L, one line per method, one panel per surface. Then RMSE vs shell factor k at L = 4: a log-scale plot showing the crossover from penetration-dominated to truncation-dominated error.
- Table at the 10⁻³ surface, L = 4 (the headline numbers).

### §6 Radial convergence
- Along a ray: |ΔV|(r) on log–log axes for SC L = 0…4. In the far field each curve has slope −(L+2), matching the next neglected term. Overlay the penetration error |V_exact − V_SC,L→large| on a log-linear plot to show exponential decay.
- Same for distributed models: the crossover radius moves inwards.
- **Interactive (ipywidgets):** choose the ray direction, method and L.

### §7 3D view (optional)
- plotly `Mesh3d` of the 10⁻³ isodensity surface coloured by V_exact, and a second figure coloured by ΔV for a chosen model (replacing the mayavi viewer in the workshop repo).

### §8 Partitioning dependence and what "good" means (markdown + small calc)
- Different partitionings give the same far field but different near-field errors. Rank the methods at the 10⁻³ surface.
- Charges-only models (L = 0) vs L = 4. Optional contrast: least-squares ESP-fitted charges on the shells (CHELPG-like, a few lines with numpy). They reproduce V well on the fitting shells but are poorly conditioned and conformation-dependent.

### §9 Formamide: when the single centre fails
- Repeat §5 for formamide. The SC expansion is poor even at the 10⁻³ surface for any L, while distributed L = 2–4 remains good. This motivates NB3.

### Exercises
1. For the Ne atom every Q_lκ vanishes (neutral and spherical), so every single-centre multipole model predicts V ≡ 0. Plot V_exact(r): this is pure penetration. Fit ln V against r. What sets the decay constant?
2. Show numerically that the SC error at large r scales as r^{−(L+2)}, and find the coefficient from the first neglected moment.
3. Which rank of distributed MBIS moments reproduces the 10⁻³-surface ESP of water as well as SC L = 4?
4. (Harder) Move the SC expansion origin from the COM to the O nucleus. How do the error maps change, and why?

## Pre-computed data needed
`data/precomputed/esp_<mol>_<pointset>.npz` (points and V_exact) for H₂O, Ne and formamide at aVTZ. The notebook can then run without Psi4.

## Support code used
`dmtools.potential.{multipole_potential, esp_psi4, esp_gbasis}`, `dmtools.geometry.{fibonacci_shell, vdw_shells, isodensity_surface}`, `dmtools.plotting`.
