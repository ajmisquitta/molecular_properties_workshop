# Plan — Notebook 1: From an XYZ file to total and distributed multipoles

**File:** `notebooks/01_multipoles_psi4_hortonpart.ipynb`
**Env:** `dmtut` (single env), or `psi4` + `horton` (split fallback), or pre-computed mode
**Student time:** ~2.5 h (including a ~10 min compute budget per molecule at aVTZ; ~1 min at aVDZ)
**Mode switch (first code cell):** `RUN_MODE = "compute" | "precomputed"` and `BASIS = "aug-cc-pVTZ" | "aug-cc-pVDZ"`

## Learning objectives

1. Write the multipole moments of a molecular charge density in Stone's notation Q_lκ and convert them to and from Cartesian q, μ_α, Θ_αβ, Ω_αβγ, Φ_αβγδ.
2. Set up a Psi4 calculation from an XYZ file with full control of the frame, origin and level of theory (PBE0 + GRAC asymptotic correction).
3. Obtain total (single-centre) moments about the centre of mass up to rank 4.
4. Explain stockholder partitioning: weights, pro-atoms, the ISA family (ISA, GISA, MBIS, L-ISA), and their information-theory basis.
5. Run horton-part on the Psi4 density and extract distributed moments Q^a_lκ up to rank 4.
6. Validate the distributed moments by shifting them to a common origin and comparing with Psi4's total moments.
7. Compare partitioning methods: charges, atomic dipoles, rank-by-rank size of atomic moments, and (optionally) basis-set sensitivity relative to GDMA.

## Outline

### §0 Introduction and set-up (markdown + 1 code cell)
- Where this sits: the point-charge notebooks (NB-01/02 of the parent series) showed the sphere-of-divergence problem; now we do it for real molecules.
- Imports from `dmtools`; `RUN_MODE`; checks that Psi4 and horton-part import (falls back to pre-computed with a clear message).

### §1 Theory recap: multipole moments in Stone's notation (markdown)
- Total charge density ρ(r) = Σ_a Z_a δ(r − R_a) − ρ_e(r). Sign conventions matter: electrons are negative.
- Q_lκ = ∫ ρ(r) R_lκ(r) d³r, with Racah-normalised real regular solid harmonics R_lκ and κ = 0, 1c, 1s, …, lc, ls.
- Table of R_lκ for l ≤ 2, plus a pointer to Stone App. B for l = 3, 4. Students check two entries symbolically with sympy (`dmtools.harmonics.solid_harmonic_polynomial(l, κ)`).
- Cartesian equivalents: Q₀₀ = q; (Q₁₀, Q₁₁c, Q₁₁s) = (μ_z, μ_x, μ_y); Q₂₀ = Θ_zz, Q₂₁c = (2/√3)Θ_xz, Q₂₁s = (2/√3)Θ_yz, Q₂₂c = (1/√3)(Θ_xx − Θ_yy), Q₂₂s = (2/√3)Θ_xy, with Θ_αβ = ½∫ρ(3r_αr_β − r²δ_αβ).
- Units: e a₀^l. Conversion: 1 e a₀ = 2.5417 D.
- Origin dependence: the first non-vanishing moment is origin-independent; everything above it is not. The default origin is the centre of mass, and we say why that is a convention, not physics.

### §2 From XYZ to a Psi4 molecule
- `dmtools.geometry.read_xyz("data/xyz/h2o.xyz")` → symbols and coordinates (Å). Print and draw it (py3Dmol or a matplotlib projection).
- Build the Psi4 molecule string with `units angstrom`, charge/multiplicity, `symmetry c1`, `no_com`, `no_reorient`.
- **Mini-exercise:** remove `no_reorient` and see Psi4 rotate the molecule. Why would that silently corrupt the comparison with horton-part and with the dimer geometries?

### §3 Level of theory and the GRAC shift
- Why PBE0, and why an asymptotic correction: the long-range tail of ρ, and hence the higher moments and ESP, depends on the asymptotic exchange–correlation potential. This is also what SAPT(DFT) uses, which we need for consistency in NB3.
- Compute shift = IP − |ε_HOMO|, with IP from ΔSCF (neutral and cation, both at PBE0/aVTZ) via `dmtools.psi4_driver.grac_shift(mol)`. Cache the value in the JSON output.
- Then run PBE0 with `dft_grac_shift` set: `E, wfn = psi4.energy("pbe0", return_wfn=True)`.
- Why diffuse functions: compare dipole and quadrupole at aVDZ vs aVTZ (pre-computed table).

### §4 Total (single-centre) multipoles from Psi4
- `psi4.oeprop(wfn, "MULTIPOLE(4)")` with `properties_origin ["COM"]`. Retrieve the arrays from `wfn.variable(...)`. The exact variable names must be checked against the installed Psi4 version and wrapped in `psi4_driver.total_moments()`.
- Psi4 returns raw Cartesian moments M_n = ∫ρ x^nx y^ny z^nz (including nuclei). Convert to Q_lκ exactly through the polynomial coefficients of R_lκ: Q_lκ = Σ_n c^{lκ}_n M_n. Show the conversion explicitly for the dipole and quadrupole. Use the library function for l = 3, 4.
- Table of non-zero Q_lκ for water. Discuss C₂ᵥ symmetry: which components vanish, and why.
- Compare μ and Θ with the CCSD(T)/d-aug-cc-pVQZ references in `mom_pol_benchmark_bruno` (copied into `data/reference/`) and with experiment (μ = 1.85 D).
- **Origin dependence:** repeat with the origin at O. Verify that μ is unchanged (neutral molecule) and that Q₂ changes as predicted by the shift formula (`dmtools.moments.shift`).

### §5 Handing the wavefunction to horton-part
- `psi4.fchk(wfn, "h2o.fchk")`. Explain what is in an fchk (basis, MO coefficients, density matrix).
- Load with `iodata.load_one`, build an atom-centred Becke–Lebedev `MolGrid` (`dmtools.horton_driver.make_grid(preset="fine")`), and evaluate ρ_e on the grid with gbasis.
- **Two sanity checks (both must pass):**
  1. ∫ρ_e = N_electrons to about 10⁻⁵.
  2. The dipole from the grid density equals Psi4's dipole. This catches basis-ordering or normalisation mistakes in the fchk round-trip.
- Plot ρ_e in the molecular plane (log scale) with the 10⁻³ a.u. contour.

### §6 Theory: stockholder partitioning (markdown)
- The problem: there is no unique "atom in a molecule". Any choice with Σ_a ρ_a = ρ is legitimate, but the choices differ in transferability and in how fast the moments converge.
- Stockholder form: ρ_a(r) = w_a(r) ρ(r), with w_a = ρ⁰_a / Σ_b ρ⁰_b.
- Hirshfeld (fixed free-atom pro-atoms) → ISA (pro-atoms = spherical averages of the AIM, iterated) → GISA (Gaussian expansion) → MBIS (Slater-type shells; the parameters have physical meaning) → L-ISA (linear combination of basis functions, convex optimisation; Cheng, Cancès, Ehrlacher, Misquitta & Stamm 2025).
- All of these minimise a Kullback–Leibler divergence between ρ_a and the pro-atom ρ⁰_a under constraints. Link to `notebooks/04_stockholder_kl.ipynb` and `slides/kl_divergence_aim.pdf`.
- Why ISA-family atoms give fast-converging distributed multipoles: the atoms are as spherical as possible, so high-rank atomic moments are small.

### §7 Running horton-part
- `dmtools.horton_driver.partition(fchk, method, lmax=4, grid="fine", threshold=1e-8)` wraps:
  `MBISWPart(**kw).do_all()`, `LinearISAWPart(**kw, solver="cvxopt" or "sc")`, `ISAWPart`, `GaussianISAWPart`.
- The code cell is shown unwrapped once, so students see the real horton-part API: `coordinates`, `numbers`, `pseudo_numbers`, `grid`, `moldens`, `lmax`, `threshold`.
- Timing for each method. Convergence history: `part.cache["history_charges"]` and `history_entropies` plotted against iteration.
- Results: `part.cache["charges"]` and `part.cache["pure_multipoles"]`. horton-part already includes the electron sign and the nuclear charge in Q₀₀, and its ordering (0, 1c, 1s, 2c, 2s, …) and Racah normalisation match Stone. The tests in `tests/test_horton_convention.py` verify this rather than assuming it.
- Save each method's result to `data/moments/h2o_<method>_<basis>.json` (`dmtools` schema) and to an ORIENT/GDMA-style `.mom` file.

### §8 Validation: recombining distributed moments
- Shift every site's moments to the COM with the regular-solid-harmonic addition theorem (`dmtools.moments.shift`), then sum over sites: Q^tot_lκ = Σ_a Σ_{l'≤l} (…) Q^a_{l'κ'}. This is exact rank by rank up to L_max.
- Compare with Psi4 (§4) for every method. Differences are integration-grid error, typically 10⁻⁴–10⁻³ e a₀^l. Show that a coarser grid makes them larger. The lesson: **different partitionings give the same total moments**.

### §9 Comparing partitioning methods
- Table: q_O and q_H for MBIS, L-ISA, ISA, GISA (and GDMA, Mulliken for contrast, if included).
- Bar chart of |Q^a_l| = (Σ_κ Q^a_lκ²)^½ against l for each site and method. This shows how fast atomic moments decay with rank (the "compactness" of the atoms).
- AIM weight functions w_O(r) and w_H(r) in the molecular plane, and spherically averaged AIM densities on a log scale: exponential tails, MBIS shell structure.
- **Optional, GDMA (deferred: no GDMA in conda-forge Psi4; would need Stone's stand-alone `gdma` on the fchk).** For now, load the stored water file `tests/data/h2o_gdma_Z4_L5.mom` with `read_punch` as an illustration. If stand-alone GDMA is added later: Repeat at aVDZ and aVTZ. DMA site charges move noticeably with basis; MBIS and L-ISA barely move. Discuss why: DMA partitions the basis set, while ISA partitions the density.

### §10 Summary and hand-off
- What we have: single-centre Q_lκ (COM) and distributed Q^a_lκ (several methods) for H₂O, Ne and formamide, all in one frame and one convention.
- Preview: NB2 asks how well each reproduces the potential; NB3 asks how well each reproduces the interaction energy.

### Exercises
1. Run the whole pipeline on a molecule of your choice from an XYZ file (NH₃, HF, CO₂, formamide). For CO₂, which is the leading moment, and is it origin-independent?
2. Basis-set convergence of total and MBIS moments: aVDZ → aVTZ (→ aVQZ, pre-computed).
3. Effect of the GRAC shift: rerun with `dft_grac_shift = 0`. Which moments change most, and why the higher ones?
4. Effect of method: HF vs PBE0 vs the CCSD(T) reference for μ and Θ of water.
5. (Harder) Prove that Q₁ of a neutral molecule is origin-independent using the shift formula, then show numerically that Q₂ is too for a molecule with zero dipole (CO₂).

## Pre-computed data needed
`data/precomputed/{h2o,ne,formamide}_{avdz,avtz}.fchk`, `…_total.json`, `…_{mbis,lisa,isa,gisa}.json (+ GDMA only if stand-alone gdma is added)`, grac shifts, timing table.

## Risks and checks
- **Psi4 OEProp variable names and conventions** (raw vs traceless) differ between versions. Mitigation: wrap them in `psi4_driver` and unit-test with a point-charge-like check and the grid dipole.
- **fchk → iodata round-trip for pure d/f functions.** Mitigation: the §5 sanity checks.
- **L-ISA solver availability** (cvxopt) on some platforms. Mitigation: use `solver="sc"` as the fallback.
