# 031: Workflow notebooks 7a and 7b, and dmtools/workflow.py

## Request
A simple workflow notebook that is the front end of a Python workflow:
1. read an XYZ structure and display it;
2. create a Psi4 input the user can alter;
3. create a horton-part input the user can alter;
4. run Psi4;
5. run horton-part;
6. show the total and distributed multipoles and their magnitudes;
7. optionally, the reference potential on selected isodensity surfaces;
8. the errors of the multipole expansion there;
9. a simple penetration model from the AIM density tails;
10. optionally, SAPT(DFT) E(1)elst compared with the multipole-only and multipole+penetration models.

No exercises; good explanations and well-documented code. Data generation may be separated from analysis.

## What was made
- **`dmtools/workflow.py`** (new). One function per step. Every step reads and writes plain files in
  `data/workflow/<system>/<monomer>/`, which is git-ignored.
  - `setup_monomers`; `save_manifest`/`load_manifest` (`workflow.json`, read by 7b).
  - `Psi4Settings` and `psi4_input_text`: a real Psi4 input (psithon). It fixes the frame, computes or takes the
    GRAC shift (`"stored"`/`"compute"`/number/None), runs PBE0-GRAC, writes the fchk and `psi4_results.json`
    (OEProp Cartesian moments about the origin).
  - `write_input`: never overwrites a hand-edited file unless asked.
  - `run_psi4` runs `psi4 -n N input output` as a program.
  - `use_stored_psi4_results`: stand-in when Psi4 is absent, for the molecules in `data/precomputed`.
  - `total_moments`: Cartesian → Stone spherical moments → centre of mass.
  - `HortonSettings`, `horton_input_text` (YAML with commented keys, following horton-part's part-gen/part-dens
    keys where they overlap), `read_horton_input`, `run_horton_part` (via `horton_driver`; writes `.json` and `.mom`),
    `load_models`, `multipole_magnitudes`.
  - `reference_potential_on_surfaces` (marching cubes; exact V by gbasis; at most `max_points` evaluated),
    `load_surfaces`, `potential_errors`.
  - `dimer_shifts` (S22x5 contact convention), `multipole_energies`, `penetration_energies`.
  - `SaptSettings`, `sapt_input_text` and `run_sapt`: SAPT(DFT) input per factor, with the GRAC shifts from step 4;
    results to JSON.
  - `stored_sapt_energy`: stored scan with the same XYZ names, basis and shift.
- **`dmtools/penetration.py`**: `fit_tail_exponent`, `tail_fitted_atoms` (model T of NB6: the pro-atom kept inside
  the window, a fitted exponential beyond).
- **`dmtools/surfaces.py`** (new): `isodensity_surface`, `fibonacci_sphere`, `vdw_shell`, `VDW_ANGSTROM`.
  `scripts/esp_data.py` now imports them (one implementation).
- **`dmtools/psi4_driver.py`**: `raw_from_oeprop_arrays` and `total_moments_from_raw` factored out (no Psi4 needed);
  `raw_cartesian_moments` and `total_moments` use them.
- **Notebook 7a** (`07a_workflow_data_generation.ipynb`), steps 1–6:
  - settings cell;
  - py3Dmol views (dimer, then each monomer with labels) and coordinate tables;
  - the Psi4 inputs printed, with an explanation of each part and how to edit them;
  - the YAML inputs, explained;
  - Psi4 run (or stored results), with energy and GRAC printed;
  - horton-part run, with a table of charges, iterations and times;
  - total and distributed moment tables, |Q_l| table and bar charts, sum-rule check;
  - summary of the files, with a script version.
- **Notebook 7b** (`07b_workflow_analysis_and_models.ipynb`), steps 7–10:
  - neutralised models;
  - isodensity surfaces with the exact V;
  - rms/max error table per model and rank, and plotly 3D views (exact V and ΔV, molecule inside; a KD-tree fills
    vertices without an exact V);
  - tail fits: table of ζ and fit ranges, plot of pro-atoms and fitted tails;
  - error table with the penetration potential, and 3D view;
  - dimer energies: SAPT(DFT) (run, or stored) against single-centre, MBIS and L-ISA multipoles, and against
    multipoles + penetration (tail-fitted and numerical atoms); table and plot of energies and errors.
- **Default system:** the S22 water dimer at aVTZ.
- README, `docs/code_guide.md` and `.gitignore` (`data/workflow/`) updated.

## Results (water dimer, stored Psi4 data; horton-part run here)
- Surface 1e-3, rms ΔV at L = 4: SC 9.1, MBIS 7.8, L-ISA 7.8 kJ/mol/e. With penetration: MBIS 2.9, L-ISA 2.5.
- Tail exponents: MBIS O 2.43, H 2.82 (MBIS's own outer exponents); L-ISA O 2.24, H 2.40.
- f = 1: E1elst −33.83; MBIS U4 −25.67, with penetration −33.58; L-ISA −25.71 → −35.28 (tail) / −35.26 (numerical).
  SC −23.17.

## Checks
- Both notebooks execute with no errors (7a with the stored Psi4 results; horton-part runs).
- The subset path of the surfaces (max_points < vertices) was tested at 1e-2 and 1e-4.
- Tests: 135 passed, 1 skipped. `tests/test_workflow.py` adds:
  - input contents;
  - hand-edited inputs are kept;
  - Cartesian→spherical conversion, checked against Psi4's moments using grid-integrated Cartesian moments;
  - the stored route, the YAML input and horton-part;
  - the tail fit recovers MBIS's exponent;
  - the stored SAPT lookup;
  - the SAPT input.

## Not tested here (no Psi4 in the cloud): please run on your machine
- The Psi4 inputs: monomer, with GRAC "stored" and "compute"; and SAPT(DFT).
- Psithon points to check:
  - `molecule.clone()`, `set_molecular_charge` and `set_multiplicity` for the cation;
  - `set_options({"reference": ...})` inside the input;
  - `wfn.variable("WORKFLOW DIPOLE")` → `np.asarray`;
  - `variable`/`has_variable` for the SAPT components;
  - `psi4 -n N input output` found next to the Python executable or on PATH.
- To run Psi4 for the default system, delete `data/workflow/water_dimer/` (or set `RERUN = True`).
