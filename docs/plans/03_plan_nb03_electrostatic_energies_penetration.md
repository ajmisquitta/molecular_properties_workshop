# Plan — Notebook 3: Electrostatic interaction energies and the penetration energy

**File:** `notebooks/03_electrostatic_energies_penetration.ipynb`
**Env:** `dmtut` or `analysis-only`. **Defaults to the stored SAPT(DFT) references** (`REFERENCE_SOURCE = "stored"`). Students who ran optional notebook A can set `REFERENCE_SOURCE = "mine"`.
**Student time:** ~2.5 h
**Inputs:** moments JSON from NB1, `data/reference/sapt_<dimer>_<basis>.json`, dimer XYZ files

## Learning objectives

1. Write the first-order electrostatic energy E⁽¹⁾_elst = ∬ ρ_A(r₁) ρ_B(r₂)/|r₁ − r₂| as the SAPT quantity it is.
2. Expand it in multipoles with Stone's T-functions, U = Σ_{tu} Q^A_t T^{AB}_{tu} Q^B_u, and its distributed form summed over site pairs, truncated at L_max (default 4, any value allowed).
3. Compute single-centre and distributed U_elst along dimer scans and decompose them by rank and by site pair.
4. Compare with SAPT(DFT) E⁽¹⁾_elst, define the penetration energy E_pen = E⁽¹⁾_elst − U_mult, and explain its sign, range and origin.

## Outline

### §1 Theory (markdown)
- E⁽¹⁾_elst between unperturbed monomer charge densities (nuclei + electrons). It is exactly the Coulomb energy of two rigid charge clouds, and also equals ∫ρ_A V_B.
- The multipole expansion (Stone ch. 3): U = Σ_{l₁κ₁,l₂κ₂} Q^A_{l₁κ₁} T^{AB}_{l₁κ₁,l₂κ₂} Q^B_{l₂κ₂}, where T ∝ R^{−(l₁+l₂+1)}. Show the familiar Cartesian terms (charge–charge, charge–dipole with the correct sign, dipole–dipole) as special cases.
- Explicit generating formula used by the code (see `04_*.md`): T = (−1)^{l₁}/[(2l₁−1)!!(2l₂−1)!!] · R_{l₁κ₁}(∇) R_{l₂κ₂}(∇) (1/R), with R = R_B − R_A.
- Distributed form: U = Σ_{a∈A} Σ_{b∈B} Σ Q^a_t T^{ab}_{tu} Q^b_u.
- **Truncation (state it explicitly in the notebook).** There are two schemes:
  - (i) per-site rank, l₁, l₂ ≤ L_max. This uses every moment supplied and is the default, with L_max = 4.
  - (ii) total rank, l₁ + l₂ ≤ L. This keeps every term up to R^{−(L+1)}, which is the consistent way to count powers of R.

  `interaction_energy(..., truncation="per_site" | "total")` supports both. The notebook reports the l₁ + l₂ decomposition so students can see the difference.
- Convergence: needs non-overlapping bounding spheres. With exponential density tails this never strictly holds, so define **penetration**: E_pen(R) = E⁽¹⁾_elst(R) − U_mult(R; L). It decays roughly as e^{−βR}, is usually attractive (negative) for closed-shell molecules, and is invisible to any finite multipole expansion.
- Gauss's-law picture: as a nucleus of B enters A's electron cloud, it sees A's nuclear charge less completely screened, so the interaction becomes more attractive than the point-multipole prediction.

### §2 Testing the support code (short, but essential)
- `dmtools.interaction` vs brute-force Coulomb sums for two well-separated point-charge clusters: agreement improves as L increases, exactly as in the parent series' NB-02.
- Invariance checks: rotating or translating the whole dimer leaves U unchanged, and swapping A and B (with R → −R) gives the same U.
- Low-rank T values vs Stone's tables of interaction functions (charge–dipole sign, dipole–dipole, charge–quadrupole).

### §3 Reference data: SAPT(DFT) (stored by default)
- First code cell: `REFERENCE_SOURCE = "stored"` (default) or `"mine"`, and `REFERENCE_BASIS = "aug-cc-pVTZ"`. Load `data/reference/sapt_<dimer>_<basis>.json` (schema and production in `07_reference_data_production.md`) for (H₂O)₂ (S22 #2), (formamide)₂ (S22 #4) and Ne₂, and plot E⁽¹⁾_elst(R).
- A short markdown box explains how the stored data were made: level of theory, geometries, Psi4 version read from the file metadata. It points to optional notebook A for students who want to run SAPT(DFT) themselves.
- A provenance check cell confirms that the reference file's monomer geometries and basis match the moments being used, and warns loudly if not.
- **Note on basis:** Psi4's SAPT(DFT) uses the dimer-centred basis for the monomer densities, whereas our multipoles come from monomer-centred densities. §8 quantifies the (small) difference.

### §4 Building the dimers from the monomer moments
- Default route: moments for A and B are computed in their own dimer-frame coordinates (NB1 run on the monomers cut from the dimer). A scan is then a pure translation: B's sites move and its moments are unchanged.
- Optional route (Exercise 4): rotate moments with real Wigner matrices (`dmtools.moments.rotate`), and validate against a direct calculation in the rotated frame. This links to Stone's local-axis ideas.

### §5 Long range: everything agrees
- R from 1.5 to 2.5 R_eq: E⁽¹⁾_elst, U_SC(L = 4) and U_DM(L = 4) coincide.
- Log–log plot of |E| vs R: the slope approaches −3 (dipole–dipole) for water.
- Rank decomposition table by l₁ + l₂ at 2 R_eq.

### §6 The main comparison
- Plot, for each dimer: E⁽¹⁾_elst (SAPT), U_SC for L = 1…4, U_DM for MBIS and L-ISA with L = 0…4, and optionally GDMA.
- Error plot U − E⁽¹⁾_elst vs R/R_eq, and a table at R_eq in kJ/mol (kcal/mol alongside).
- Rank convergence at fixed R: partial sums against L for SC and DM at R = 0.9, 1.0, 1.2 and 1.5 R_eq. SC oscillates or diverges at short R (worst for formamide); DM converges, but to the wrong limit (penetration).
- Site-pair decomposition for water at R_eq (O···H, O···O, …) for DM L = 4.

### §7 The penetration energy
- E_pen(R) = E⁽¹⁾_elst − U_DM(L = 4) for MBIS and L-ISA. Show it on a semilog plot of |E_pen| vs R, which is a straight line. Fit A e^{−βR} and interpret β via the density decay constants (2√(2 IP)).
- Its percentage of E⁽¹⁾_elst at R_eq: expect a sizeable fraction for H-bonded dimers. Students compute this; we do not quote numbers in advance.
- **Ne₂, the cleanest case:** U_mult ≡ 0 for every L and method (spherical neutral atoms), but E⁽¹⁾_elst < 0. All of it is penetration. Compare its β with the Ne density decay.
- Partition dependence: E_pen defined with DM L = 4 differs slightly between MBIS and L-ISA. Discuss why penetration is well-defined physically (relative to the convergent long-range expansion) but its numerical value at finite L carries a model label.

### §8 Computing E⁽¹⁾_elst ourselves (consistency check)
- E⁽¹⁾_elst = Σ_{a∈A} Z_a V_B(R_a) − ∫ ρ_e^A(r) V_B(r) d³r. V_B comes from Psi4 GRID_ESP (or gbasis), evaluated on A's Becke grid from NB1, in the *monomer-centred* basis.
- By default these grid-route values are also **loaded from storage** (`data/reference/elst_grid_*.json`). A `RECOMPUTE_GRID_ELST = False` switch lets students with Psi4 redo one or two points (seconds each).
- Compare with the SAPT(DFT) (dimer-basis) value along the scan. The differences should be small. This confirms that the penetration we see is physical and not a basis artefact.
- A pedagogical payoff: this is literally "the charge density of A sitting in the potential of B", the same V_B studied in NB2. Penetration in the energy is penetration in the potential, integrated over A's density.

### §9 Summary figure
A four-panel figure for water: (a) energies vs R; (b) errors vs R; (c) rank convergence at R_eq; (d) |E_pen| semilog with fit. Plus a closing markdown section on what multipole models get right (long-range, anisotropy, cheap) and wrong (penetration), and the next steps: damped models, induction from distributed polarizabilities, and dispersion.

### §10 Going further (optional)
- **Damped penetration model.** Use the MBIS Slater-shell parameters to build a Slater-type charge-density overlap model (core + valence-shell split, in the spirit of Piquemal / Wang / Rackers et al.). Fit one parameter per element to E_pen of water, and test it on formamide.
- **Angular scans.** Rotate B about an axis through its COM at fixed R (needs `rotate`). DM L = 4 follows the SAPT anisotropy much better than SC L = 4 or charges only. Requires SAPT references at those geometries, which can be pre-computed.

### Exercises
1. Derive the charge–dipole and dipole–dipole terms from the generating formula and check their signs against a two-point-charge calculation.
2. For formamide₂, find the smallest R/R_eq at which U_SC(L = 4) is within 1 kJ/mol of E⁽¹⁾_elst. Repeat for U_DM. Explain the difference using bounding-sphere radii.
3. How does E_pen change from aVDZ to aVTZ densities? Why might you expect diffuse functions to matter?
4. Rotate monomer B by 30° about its C₂ axis using `rotate`, and verify against a direct NB1 calculation in the rotated geometry.
5. (Harder) Show that for two spherical neutral atoms E⁽¹⁾_elst is negative at all R if each atom's electron density is a single exponential.

## Pre-computed data needed (see `07_reference_data_production.md`)
SAPT(DFT) scans (PBE0-GRAC/aVTZ; aVDZ for the fast mode) for (H₂O)₂, (formamide)₂ and Ne₂. Monomer moments for all methods. Optional: angular-scan SAPT points. Also the §8 grid E_elst values, so that §8 runs without Psi4.

## Support code used
`dmtools.interaction.{interaction_energy, interaction_by_rank, interaction_by_site_pair}`, `dmtools.moments.{SiteMultipoles, translate, rotate}`, `dmtools.potential.esp_psi4`, `dmtools.geometry.{com, scan_geometries}`, `dmtools.units`.
