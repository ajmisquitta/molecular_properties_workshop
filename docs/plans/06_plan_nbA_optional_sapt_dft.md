# Plan — Optional notebook A: Running SAPT(DFT) yourself

**File:** `notebooks/optional/A_running_sapt_dft.ipynb`
**Status in the unit:** optional. NB3 **defaults to the stored SAPT(DFT) references** in `data/reference/`. This notebook is for students who want to generate their own reference energies, or extend the unit to a new dimer.
**Env:** `dmtut` (needs Psi4)
**Student time:** ~1.5 h of reading and set-up. Compute time ranges from a few minutes (one aVDZ point) to hours (a full aVTZ scan, best run from a terminal).

## Learning objectives

1. Explain what SAPT(DFT) computes and where E⁽¹⁾_elst sits among the components (E⁽¹⁾_elst, E⁽¹⁾_exch, E⁽²⁾_ind, E⁽²⁾_disp, and the exchange counterparts).
2. Compute the GRAC shift for a monomer, and explain why SAPT(DFT) needs an asymptotically corrected functional.
3. Set up and run a SAPT(DFT) calculation in Psi4 for a dimer built from two monomer XYZ files.
4. Run a (small) radial scan and write the results in the same JSON format as the stored references, so NB3 can use them unchanged.
5. Check their own numbers against the stored references.

## Outline

### §1 SAPT(DFT) in one page (markdown)
- The interaction energy as a perturbation series in the intermolecular interaction operator. Monomers are described by Kohn–Sham DFT with an asymptotically corrected functional.
- The components and their physical content. E⁽¹⁾_elst is the Coulomb interaction of the two unperturbed monomer charge densities, which is the quantity NB3 compares with multipole models.
- Why E⁽¹⁾_elst needs no exchange or response: it is first order. So it is the cleanest test of a multipole model, with penetration as the only short-range effect.
- Key references: Misquitta, Podeszwa, Jeziorski & Szalewicz (2005); Hesselmann, Jansen & Schütz (2005); the Psi4 SAPT(DFT) documentation.

### §2 The GRAC shift
- shift = IP − |ε_HOMO|, with IP from ΔSCF (neutral and cation) at the same functional and basis.
- Run it for water with `dmtools.psi4_driver.grac_shift`. Compare with the stored value in `data/reference/grac_shifts.json`.
- **Discussion:** how sensitive is E⁽¹⁾_elst to the shift? Students can test this at one geometry (Exercise 2).

### §3 Building the dimer
- `dmtools.geometry.dimer_from_monomers("data/xyz/h2o_A.xyz", "data/xyz/h2o_B.xyz", R_scale=1.0)` → a Psi4 molecule string with the `--` separator, `symmetry c1`, `no_com`, `no_reorient`.
- Show the geometry and the COM–COM vector along which the scan runs.
- Explain why the monomers must be **exactly** the geometries used for the stored moments: any difference shows up as a spurious "penetration".

### §4 One SAPT(DFT) point
- Options: `sapt_dft_functional pbe0`, `sapt_dft_grac_shift_a/b`, `basis aug-cc-pVDZ` (fast) or `aug-cc-pVTZ`, matching `df_basis_*` RI sets, `scf_type df`.
- Run `psi4.energy("sapt(dft)", molecule=dimer)` at R_eq. Read the components from `psi4.variable(...)` via `dmtools.psi4_driver.sapt_components()`, which handles version-specific variable names.
- Compare with the stored aVDZ value at the same geometry (difference ≲ 10⁻⁶ E_h if the set-up is identical).
- Cost: report the wall time, and let students extrapolate to a full scan.

### §5 A scan, done properly
- The notebook shows the call. Students are told to run long scans from a terminal:
  `python scripts/run_sapt_scan.py --dimer water --basis aug-cc-pVDZ --points 0.8,0.9,1.0,1.2,1.5,2.0 --out data/reference/mine/sapt_water_avdz.json`
- The script is restartable: it skips completed points already in the output JSON. It logs progress and stores Psi4 version, options and timings.
- `run_sapt_scan.py` writes exactly the schema described in `07_reference_data_production.md`.

### §6 Checking your numbers
- Overlay the student's E⁽¹⁾_elst(R) on the stored reference curve and plot the differences.
- Explain the expected discrepancies:
  - zero for an identical set-up;
  - small for a different Psi4 version or DF basis;
  - large for a different geometry, basis or GRAC shift.

### §7 Using your data in NB3
- In NB3, set `REFERENCE_SOURCE = "mine"` and point to `data/reference/mine/…`. Everything else is unchanged.

### §8 Going further
- A new dimer of the student's choice. They need monomer XYZ files in the dimer frame, then NB1 for the moments, this notebook for SAPT, and NB3 for the comparison.
- Angular scans (rotate B about its COM at fixed R).
- Effect of basis on E⁽¹⁾_elst: aVDZ vs aVTZ.

### Exercises
1. Run SAPT(DFT)/aVDZ for the water dimer at R_eq and 1.5 R_eq, and compare with the stored references.
2. Change the GRAC shift by ±0.02 E_h at R_eq. Which components change most, and why is E⁽¹⁾_elst relatively insensitive?
3. Run the Ne₂ points at 0.9, 1.0 and 1.2 R_eq. Confirm that E⁽¹⁾_elst < 0 although every multipole moment of Ne is zero.

## Dependencies
`dmtools.psi4_driver.{grac_shift, sapt_components}`, `dmtools.geometry.dimer_from_monomers`, `scripts/run_sapt_scan.py`, `data/reference/*`.
