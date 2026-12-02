# 032 — Workflow notebook 7a: container directory and JSON data records

## Requests
1. "Save these versions of the notebooks."
2. Modify 7a:
   - All inputs and outputs go into a container directory whose location the user chooses, with a well-defined
     structure.
   - Important data are stored in a data-friendly structure (JSON): the molecule name, structure, wavefunction
     information, code versions, AIM information (KL divergence at convergence, AIM properties such as local IPs),
     and the multipoles (single-centre with its centre; distributed with the settings used).
   - Support code to write and read this structure. Keep it simple.

## Done
- **Version 1 archived** (commit 025d45b):
  - `notebooks/archive/07a_workflow_data_generation_v1.ipynb` and `07b_workflow_analysis_and_models_v1.ipynb`;
  - their builders `build_nb07a_v1.py` and `build_nb07b_v1.py`, which now write into `archive/`;
  - they use dmtools as of commit 783fe46.
- **Container layout** (`dmtools/workflow.py`):

  ```
  <CONTAINER>/<SYSTEM>/
      workflow.json
      <label>/input/{<name>.xyz, psi4_input.dat, horton_input.yaml}
      <label>/output/{psi4_output.dat, <name>.fchk, psi4_results.json, total.json, <method>.json|.mom, surface_*.npz}
      <label>/<name>_record.json
      sapt/
  ```

  - `Monomer.path(kind)` knows the layout; `input_dir` and `output_dir` properties added.
  - `setup_monomers(..., work_root=CONTAINER)` creates the folders and copies the XYZ file into `input/`.
  - `workflow.json` stores XYZ paths relative to the system folder, so a container can be moved; this is tested.
  - Psi4 runs in `output/` (`psi4 -n N <abs input> output`), so the fchk and `psi4_results.json` land there.
  - The horton-part YAML refers to `output/<name>.fchk`.
  - `directory_tree()` prints the container.
  - `run_horton_part` stores the KL divergence at convergence (`history_entropies[-1]`) and `maxiter` in the model
    metadata.
  - The YAML threshold is written as `1.0e-08`; the earlier `1e-08` was read back by PyYAML as a string.
- **`dmtools/records.py`** (new), schema `dmtools-molecule-record/1`. Sections:
  - `molecule`: name, label, formula, charge, multiplicity, electrons;
  - `structure`: symbols, labels, coordinates in Å and bohr, centre of mass;
  - `wavefunction`: functional, basis, energy, GRAC data, n_basis, HOMO and LUMO (from the fchk via iodata), the fchk
    path, and the source;
  - `code_versions`: python, numpy, scipy, dmtools (+ git commit), psi4, horton-part, qc-iodata, qc-grid, qc-gbasis;
  - `aim`, per method: settings, iterations, converged, KL divergence, time, the tail window; per site: Z, charge,
    population, tail exponent ζ, fit range, local IP = ζ²/8 in hartree and eV;
  - `multipoles`: convention, component labels, single-centre (origin, lmax, Q), distributed per method (sites with
    position and Q, the model file).
  - Functions: `build_record`, `write_record` (atomic), `read_record` (checks the schema and sections),
    `record_geometry`, `record_models`, `record_summary`, `code_versions`, `wavefunction_info`, `aim_info`.
  - The pro-atom densities are not in the record; they stay in the model files.
- **`workflow.write_molecule_record(monomer, methods, tail_window, notes)`** assembles the record.
- **Notebook 7a:**
  - `CONTAINER` setting, and the layout explained in the introduction;
  - paths printed relative to the container;
  - a new **section 6b**, "The data record": a table of the sections, an explanation of the KL divergence and of the
    local IP; records are written and summaries printed; the record is read back and shown as tables (wavefunction,
    AIM per site); the models are rebuilt and compared (difference 0);
  - the container tree at the end, and the script version updated.
- **Notebook 7b:** `CONTAINER` setting; `load_manifest(SYSTEM, CONTAINER)`; SAPT goes in `<CONTAINER>/<SYSTEM>/sapt`;
  surfaces go in `output/`.
- `docs/code_guide.md` and the README are updated.

## Numbers (water A, aVTZ)
| | KL divergence | local IP, O (eV) | local IP, H (eV) |
|---|---|---|---|
| MBIS | 0.060 | 20.1 | 27.0 / 26.7 |
| L-ISA | 0.034 | 17.0 | 19.6 |

Window 1e-3 to 1e-5 a.u. The molecular IP is 12.6 eV. The text explains why the local IPs are larger: the window is
not yet asymptotic (NB5 §9).

## Checks
- Both notebooks execute with no errors.
- Tests: 137 passed, 1 skipped. New tests: the container layout, moving a container, and a record round trip
  (schema, HOMO, KL divergence, IP = ζ²/8, models and geometry rebuilt, a non-record rejected).

## Open / to check
- Still untested with Psi4 (as in log 031): the generated monomer and SAPT inputs.
- The local IP is window dependent. Should the record also keep the asymptotic value, or values for several windows?
