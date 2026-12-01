# Plan: Notebook 4: Building your own workflows with dmtools

**Purpose:** show students the support code as a toolkit they can use for their own questions, not a black box behind
the notebooks. After this notebook a student should be able to write a short script that takes new molecules from XYZ
files to multipole models, energies and plots.

**Style:** as in NB1 and NB3: what/why notes, "Your turn" cells, collapsed hints, solutions at the end, and references.
Runs from stored data; Psi4 and horton-part are needed only for the parts marked *compute*.

## Outline

1. **The design in one picture.** The four layers (harmonics → moments → potential/interaction → files/geometry →
   drivers), and the one object that ties them together: `SiteMultipoles`. Where to find things (`help()`, docstrings,
   `docs/code_guide.md`).
2. **Multipole models from scratch.** Build `SiteMultipoles` by hand: point charges (`from_point_charges`), a
   dipole, a three-site water-like model. Inspect them with `table()` and `moment()`, and read and write them with
   `to_json`/`from_json` and the GDMA/ORIENT `.mom` format (`read_punch`/`write_punch`), using the GDMA file in `data/examples`.
3. **Transformations.** `shift` (moving the origin), `total(origin)` (distributed → single-centre), `rotate` and
   `translate` (rigid-body moves), `truncate` and `extend` (changing rank), and the invariants (`rank_magnitudes`).
4. **Physics.** `multipole_potential` (with by-rank and by-site decompositions), `T_matrix`, `interaction_energy` (both
   truncation schemes), `interaction_by_rank` and `interaction_by_site_pair`.
5. **Geometries and scans.** `Geometry.from_xyz`, `center_of_mass`, `scan_shift` (S22×5 contact, COM, vector modes),
   `dimer_psi4_string`, the S22 index (`data/xyz/s22/index.json`).
6. **The drivers** *(compute)*. `psi4_driver.run_scf`, `total_moments`, `write_fchk`, `esp_on_points`;
   `horton_driver.load_density`, `partition`, `aim_weights_at`, `proatom_profiles`; and the command-line scripts as ready-made recipes.
7. **Worked workflows.**
   * **(a) An angular scan.** Rotate water B about an axis through its COM at fixed R, and compute the DM and SC energies
     against angle: the anisotropy that charges-only models miss. New science from stored data.
   * **(b) A new dimer from S22** *(compute)*: XYZ → monomer moments → DM energy along the S22×5 points, all in one cell.
     For example the methane dimer (Exercise: compare with neon).
   * **(c) An electrostatic "map".** The energy of a probe charge or dipole around a molecule, from its distributed
     multipoles: where would a cation or a hydrogen-bond donor go?
   * **(d) Export to ORIENT** and read GDMA files: interoperating with Stone's programs.
8. **Writing your own function.** A guided exercise: a function `charges_only(model)` that returns a rank-0 copy, and
   `fit_charges(model, points)` that fits charges to the multipole ESP by least squares. This introduces ESP fitting
   and its pitfalls.
9. **Testing your code.** How the test suite checks the code against exact results (point charges), and how to write a
   small test for your own function: the habit that kept this tutorial honest.

## Data and code needed
Stored aVDZ data (in the repository); `data/examples`; nothing new in `dmtools` except, perhaps, small convenience
functions found to be missing while writing (added with tests).

## Status (1 December 2026)

Built: `notebooks/_build/build_nb04.py` → `notebooks/04_workflows_with_dmtools.ipynb` (71 cells), all nine sections.
Changes from the outline: workflow (c) uses the potential (cation probe) with a dipolar probe as Exercise 7.3, plus a
cut on circles about O; workflow (d) compares GDMA, BS-ISA and MBIS through rank magnitudes (frame-independent).
Runs in precomputed mode in about 2 s; workflow 7(b) runs the methane dimer only in compute mode (not yet tested
with Psi4). Solutions verified by execution. One library change: `SiteMultipoles.total` now accepts lmax > model.lmax.
