# Code guide: how the pieces fit together

This guide is for anyone reading or extending the tutorial's code: instructors, teaching assistants and
curious students. It explains the architecture, the data flow, the conventions (and where each one is
tested), the file formats, and what we learned about the external programs. Function-level details are in
the docstrings; every module starts with a docstring that states its conventions.

Notation and conventions follow A. J. Stone, *The Theory of Intermolecular Forces*, 2nd ed. (OUP, 2013).
Atomic units are used everywhere inside the code (bohr, hartree, e a0^l); conversion happens only for display.

---

## 1. Repository map

```
distributed_multipoles_tutorial/
├── dmtools/                  the support package (pip install -e .)
│   ├── harmonics.py          real regular/irregular solid harmonics; Cartesian <-> spherical moments
│   ├── moments.py            SiteMultipoles container; exact origin shift; rotation; totals
│   ├── potential.py          electrostatic potential of a multipole model
│   ├── interaction.py        interaction functions T; multipole interaction energies
│   ├── penetration.py        spherical-atom penetration potentials and energies from stored pro-atoms;
│   │                         tail-fitted atoms (fit_tail_exponent, tail_fitted_atoms)
│   ├── surfaces.py           isodensity surfaces (marching cubes) and van der Waals shells
│   ├── workflow.py           the step-by-step workflow behind Notebooks 7a/7b: Psi4 and horton-part input files,
│   │                         runs, multipoles, surface tests, penetration model, SAPT(DFT) comparison
│   ├── records.py            the JSON data record of a molecule (dmtools-molecule-record/1): write, read, rebuild
│   ├── viz.py                molecular structures (py3Dmol) and properties on surfaces (plotly; mayavi optional)
│   ├── geometry.py           Geometry (bohr), XYZ I/O, centre of mass, dimer scans (S22x5 convention)
│   ├── units.py              CODATA constants and conversions; atomic masses
│   ├── io_formats.py         JSON format for moments; GDMA/ORIENT/CamCASP .mom reader and writer
│   ├── references.py         file naming, GRAC-shift cache, SAPT scan files (dmtools-sapt/1)
│   ├── psi4_driver.py        Psi4: SCF with GRAC, total moments, fchk, exact ESP      [needs Psi4]
│   └── horton_driver.py      fchk -> grid density -> horton-part partitioning; AIM weights [needs horton-part]
├── scripts/                  command-line pipelines built from dmtools (see scripts/README.md)
├── notebooks/                the notebooks, in five folders (see the README, "Where to start"):
│   ├── 1_introduction/       I1, I2: the multipole expansion with point charges (stand-alone)
│   ├── 2_aim_introduction/   A1, A2: divergences and stockholder partitioning in 1D (stand-alone)
│   ├── 3_computational/      01, 02: multipoles of real molecules; the potential   (built from _build/)
│   ├── 4_workflow/           07a, 07b: the workflow front end                      (built from _build/)
│   ├── 5_in_progress/        03-06 (built from _build/), I1a, sapt_dft_energy_scans/
│   ├── _build/               the builders of notebooks 01-07 (edit these, not the .ipynb)
│   ├── archive/              earlier versions (NB2 v1, NB7a/7b v1)
│   └── figures/              images used by the notebooks
├── data/
│   ├── xyz/                  geometries (core systems; all 22 S22 dimers in xyz/s22/)
│   ├── examples/             water GDMA and BS-ISA moment files
│   ├── precomputed/          stored monomer results (fchk, moments)    -- produced by make_precomputed.sh
│   ├── reference/            stored SAPT(DFT) scans, GRAC shifts       -- produced by make_precomputed.sh
│   ├── moments/              students' own results (git-ignored)
│   ├── workflow/             work folders of Notebooks 7a/7b, one per system (git-ignored)
│   └── reference/mine/       students' own SAPT scans (git-ignored)
├── tests/                    pytest suite (section 8)
├── install/                  conda environments and check_install.py
└── docs/                     plans (docs/plans/) and this guide
```

## 2. Architecture

The code has four layers. Each layer uses only the layers below it.

```
 notebooks/  (teaching)            scripts/  (production pipelines)
        \                              /
         \__ psi4_driver   horton_driver __/      layer 3: drivers for external programs
                  |              |                         (import Psi4 / horton-part lazily)
       geometry  io_formats  references  units             layer 2: data, files, bookkeeping
                  |              |
        potential      interaction                         layer 1: physics of multipole models
                  \       /
                  moments                                  layer 0: mathematics
                     |
                 harmonics
```

* **Layer 0 (`harmonics`, `moments`)** is pure numpy. It knows nothing about molecules or programs: it
  defines solid harmonics and what happens to moments under translation and rotation.
* **Layer 1 (`potential`, `interaction`)** turns moments into physics: the potential of a model, and the
  interaction energy of two models.
* **Layer 2** handles geometry, units and files. `SiteMultipoles` objects go in and out of JSON and
  `.mom` files without loss.
* **Layer 3** talks to Psi4 and horton-part. Both drivers are imported *on demand* (not by
  `import dmtools`), so the analysis-only environment works without either program.

**The one shared data structure** is `moments.SiteMultipoles`: site labels, site positions (bohr),
moments `Q` (one row per site, `(lmax+1)^2` columns in Stone's order), `lmax`, and a free-form `meta`
dict for provenance. A single-centre model is simply a `SiteMultipoles` with one site.

**The workflow module** (`workflow.py`, Notebooks 7a/7b) sits on top of all four layers. All its files live in a
container directory chosen by the user (`work_root`, default `data/workflow`), as
`<container>/<system>/{workflow.json, <label>/{input/, output/, <name>_record.json}, sapt/}`; paths stored inside
are relative, so a container can be moved. Each step is a function that reads files written by an earlier step and
writes its own: `psi4_input_text` → `input/psi4_input.dat`, run by `run_psi4` in `output/` (the input writes the fchk
file and `psi4_results.json` with Psi4's Cartesian moments, converted by `total_moments` with
`psi4_driver.raw_from_oeprop_arrays`); `horton_input_text` → `input/horton_input.yaml`, run by `run_horton_part`
(models `output/<method>.json`, with the KL divergence at convergence); `reference_potential_on_surfaces` →
`output/surface_<level>.npz`. Input files edited by hand are never overwritten unless asked
(`write_input(..., overwrite=True)`). Without Psi4, `use_stored_psi4_results` and `stored_sapt_energy` use the
stored data.

**The data record** (`records.py`): `write_molecule_record` collects the results of one molecule into
`<name>_record.json`, with these sections:
* `molecule`, `structure`;
* `wavefunction` (functional, basis, energy, GRAC data, number of basis functions, HOMO/LUMO from the fchk file via
  iodata);
* `code_versions`;
* `aim` (per method: settings, iterations, convergence, KL divergence; per atom: charge, population, tail exponent ζ
  fitted over a density window, local ionisation energy ζ²/8);
* `multipoles` (single-centre with origin; distributed per method, with the path of the full model file).

`read_record` checks the schema; `record_geometry` and `record_models` rebuild `Geometry` and `SiteMultipoles`.
Pro-atom densities are not copied into the record; they stay in the model files. Tests: `tests/test_workflow.py`.

## 3. Data flow, end to end

```
data/xyz/<mol>.xyz
   │  Geometry.from_xyz                                  (angstrom -> bohr)
   ▼
psi4_driver.grac_shift ──► GRAC cache (data/reference/grac_shifts.json or data/moments/)
   │
psi4_driver.run_scf (PBE0 + GRAC, fixed frame)
   ├─► psi4_driver.total_moments ──► <tag>_total.json / .mom      single-centre Q about the COM
   └─► psi4_driver.write_fchk ──► <tag>.fchk
                                     │ horton_driver.load_density  (iodata + qc-grid + gbasis)
                                     ▼
                         DensityOnGrid ──► horton_driver.grid_moments  (independent check)
                                     │ horton_driver.partition(method)
                                     ▼
                         <tag>_<method>.json / .mom     distributed Q^a, one site per atom

monomers A, B (dimer frame) ──► geometry.scan_shift ──► run_sapt_scan.py ──► sapt_<system>_<basis>.json

Notebook 2:  potential.multipole_potential(model)  vs  psi4_driver.esp_on_points(wfn)
Notebook 3:  interaction.interaction_energy(A, B.translate(shift))  vs  SAPT E(1)elst
```

`<tag>` is `<molecule>_<basis code>`, for example `h2o_B_s22_2_avdz` (`references.basis_code`).

## 4. Conventions and where each one is checked

| Convention | Where implemented | Checked by |
|---|---|---|
| Real Racah-normalised solid harmonics, no Condon–Shortley phase; order 0, 1c, 1s, 2c, 2s, ... | `harmonics._exact_coeffs` | `test_harmonics.py`: Stone App. B forms to l = 4; addition theorem and Laplace equation to l = 8; Laplace expansion of 1/\|r-r'\| |
| Q_lk = ∫ρ R_lk(r - O) with ρ = nuclei - electrons | `moments.point_charge_moments`, drivers | `test_moments.py`, `test_drivers.py` |
| V(r) = Σ Q_lk I_lk(r - O), I = R / r^(2l+1) | `potential.multipole_potential` | `test_potential.py` (error ∝ r^-(L+2)) |
| U = Σ Q^a_t T^ab_tu Q^b_u with R = R_b - R_a; T = (-1)^l1 / [(2l1-1)!!(2l2-1)!!] R_l1k1(∇) R_l2k2(∇) (1/R) | `interaction.T_matrix` | `test_interaction.py`: hand values, Cartesian formulas, exact Coulomb sums to L = 8–10, invariances |
| Origin shift: R_lk(r + d) = Σ W(d) R_l'k'(r) | `moments.shift_matrix` | `test_moments.py` (vs direct, l <= 6) |
| Active rotation, real D^l | `moments.rotation_matrices` | `test_moments.py` |
| Psi4 multipoles are raw Cartesian moments | `psi4_driver.raw_cartesian_moments` | `test_drivers.py` (vs grid integration, ranks 0-4) |
| horton-part `pure_multipoles` are in Stone's convention | `horton_driver.partition` | `test_drivers.py` (sums vs Psi4 in a low-symmetry frame) |
| Scans: B translated along the closest-contact vector (S22x5) | `geometry.scan_shift` | `test_scan.py` (S22x5 nuclear repulsion energies) |

## 5. Key algorithms, briefly

* **Solid harmonics as exact polynomials.** Each R_lk is built once, with rational arithmetic, from
  Legendre polynomials and (x + iy)^m, then cached as `{(i, j, k): coefficient}`. Everything else (evaluation,
  the conversion of Psi4's raw moments, the T functions) reuses these coefficients, so all ranks share one definition.
* **Origin shift.** Expand R_lk(r + d) binomially. Each homogeneous part of degree l' is harmonic in r,
  so it is projected exactly onto the R_l'k' (a small pseudo-inverse per rank).
* **Rotation.** D^l is obtained by fitting R_lk(R s) = Σ D R_lk'(s) at well-spread points on the sphere
  (exact to rounding). This avoids Wigner-matrix phase conventions.
* **Interaction functions.** Cartesian derivatives of 1/R come from the recurrence
  T^(n)_{i+1,j,k} = X T^(n+1)_{i,j,k} + i T^(n+1)_{i-1,j,k}, then are contracted with the solid-harmonic
  coefficients. Two truncations: `per_site` (l1 <= L_A, l2 <= L_B) and `total` (l1 + l2 <= L).
* **Moments from Psi4.** OEProp moments are taken about (0, 0, 0) and moved exactly to the COM with
  `moments.shift`. Psi4's PROPERTIES_ORIGIN option is not used.
* **AIM weights at arbitrary points** (`horton_driver.aim_weights_at`). MBIS uses its Slater shells; GISA and L-ISA
  use the analytic basis expansion; ISA uses horton-part's radial spline; Becke uses `becke_weights_at`.
* **Becke partitioning** (`method="becke"`, horton-part's `BeckeWPart`). Not a stockholder method: the weights are
  Becke's fuzzy cells, built from nuclear positions and Bragg–Slater radii (0.35 Å for H) only. It is a teaching
  counter-example (it passes the sum rule exactly but gives slowly convergent atomic expansions; NB1 §8.1).
  `becke_weights_at` re-implements the weights in numpy (equal to qc-grid's to 1e-15; tested), so they can be
  plotted without horton-part. `NON_STOCKHOLDER` lists methods without pro-atoms.
* **Stockholder weights in precomputed mode** (`stockholder_weights_from_profiles`): w_a = rho0_a / sum_b rho0_b
  from the pro-atom profiles stored in `meta["proatoms"]`, interpolated in log(rho); agrees with the live
  horton-part object to plotting accuracy (tested).
* **Exact potential** (`DensityOnGrid.esp_at(points)`): analytic one-electron integrals (gbasis
  `electrostatic_potential`) with the fchk density matrix; nuclei included. Agrees with the Psi4 total moments to
  2e-6 at 25 bohr (tested). Used as the reference in Notebook 5.
* **Defaults.** L-ISA uses the set2 basis (`horton_driver.DEFAULT_LISA_BASIS`) unless `basis_func` is given; stored
  data default to aug-cc-pVTZ, with aug-cc-pVDZ as the fallback (`references.stored_basis`).
* **Net charge** (`SiteMultipoles.neutralised()`): integration leaves atomic charges summing to 1e-5–1e-3 e; this
  routine removes the excess equally from all sites. Do it before comparing potentials at long range.
* **Penetration of spherical atoms** (`dmtools.penetration`). From a pro-atom radial density (`meta["proatoms"]`,
  renormalised to Z_a - q_a electrons), P(r) = int_r^inf 4 pi r'^2 rho (1/r - 1/r') dr' is integrated directly (a
  positive integrand, no cancellation) on a grid that is logarithmic below 1 bohr and uniform (0.02 bohr) above;
  ln rho is interpolated linearly in r, which is exact for exponential tails. The pair energy uses
  E_pen(a,b) = Z_b P_a(R) + q_a P_b(R) - int rho_b <P_a>, with the sphere average by 96-point Gauss-Legendre. The
  q/r parts cancel analytically. An earlier version that subtracted the q_a q_b/R term numerically left a spurious
  ~1e-4 hartree residue for charged atoms at long range. Exact for two H atoms (tested). Used in NB2 §9, NB3 §10, NB6.
* **Totals beyond the stored rank.** `model.total(origin, lmax)` with lmax > model.lmax pads the sites with zero
  higher moments first (point charges still have a dipole about another origin).

## 6. File formats

* **Moments, JSON (`dmtools-multipoles/1`):** `{"schema", "convention": "Stone2013-real-Racah", "units",
  "lmax", "sites": [{"label", "position" (bohr), "Q": {"00": ..., "10": ..., "11c": ...}}], "meta"}`.
  Labelled components keep the files human-readable. Read and write with `io_formats.from_json` / `to_json`.
* **Moments, punch files (`.mom`):** GDMA layout (`label x y z Rank L`) or ORIENT/CamCASP layout
  (adds `Type`), positions in bohr. `io_formats.read_punch` is free-format and reads both.
* **SAPT scans (`dmtools-sapt/1`):** header (system, functional, basis, GRAC shifts, Psi4 options, monomer
  files, scan definition, Psi4 version) and `points`, each with `R_factor`, `R_com_bohr`, `R_ref_bohr`,
  `components_hartree` (`elst1`, `exch`, `ind`, `disp`, `total`, `delta_hf`) and all raw Psi4 SAPT variables.
  Energies are stored in hartree only. Load with `references.load_sapt`.
* **GRAC cache:** `{"<molecule>|<functional>|<basis>": {"IP", "eps_HOMO", "shift", ...}}`.
* **Run summaries (`<tag>_run.json`):** energy, GRAC shift, timings, grid settings, and the checks
  (grid vs Psi4 moments, summed distributed moments vs Psi4, by rank) for every method.

## 7. What we learned about the external programs

Established by `install/check_install.py` and the driver tests (macOS, osx-arm64):

* **Psi4 1.11** (conda-forge): OEProp variables `<title> DIPOLE`, `QUADRUPOLE`, `OCTUPOLE`, `HEXADECAPOLE` are
  raw Cartesian moments, nuclei included. `GRID_ESP` reads `grid.dat` in the *molecule's input units*.
  `dft_grac_shift` works. The GDMA add-on is not built in. In SAPT(DFT), the global variables hold only summed components:
  `SAPT ELST ENERGY` is exactly E(1)elst; `SAPT IND ENERGY` includes δHF (also stored as `SAPT(DFT) DELTA HF`).
  Psi4 cannot create the directory for its output file.
* **horton-part 1.2.0:** `part-dens` does not save multipoles, so we use the Python API. `pure_multipoles` already
  include the nuclear charge and the electron sign. L-ISA's default basis (`gauss`) is small; `slater` or a
  custom JSON basis can be passed as `basis_func`. L-ISA appeared to fail for a single atom (Ne). Radial-spline
  pro-atoms are inaccurate in the far tail.

## 8. Tests

Run `pytest` from the repository root. Tests that need Psi4 or horton-part skip themselves when those are missing.

| File | Covers |
|---|---|
| `test_harmonics.py` | solid harmonics, labels, Cartesian <-> spherical |
| `test_moments.py` | shift, rotation, totals, the container |
| `test_potential.py` | multipole potential, convergence, decompositions |
| `test_interaction.py` | derivatives of 1/R, T functions, energies vs exact Coulomb sums |
| `test_io_units.py` | units; JSON and punch files, using the water GDMA and BS-ISA files |
| `test_geometry.py`, `test_scan.py` | XYZ handling; S22x5 scan geometries |
| `test_scripts.py` | `--help` / `--dry-run` of the scripts; reference-file helpers |
| `test_drivers.py` | Psi4 and horton-part end to end (rotated water, HF/cc-pVDZ) |

## 9. How to extend

* **A new partitioning method:** add it to `horton_driver.METHODS` (name -> horton-part class) and to the
  `--methods` choices in `scripts/run_monomer.py`. The sum-rule check in `run_monomer.py` validates it automatically.
* **A method on an existing density:** `scripts/partition_fchk.py <fchk> --methods ...` partitions a stored fchk
  without rerunning Psi4 (used for the Becke moments).
* **A new molecule or dimer:** add monomer XYZ files in the dimer frame, run `scripts/run_monomer.py` for each
  monomer and `scripts/run_sapt_scan.py` for the dimer. `data/xyz/s22/README.md` has worked commands.
* **A notebook change:** edit `notebooks/_build/build_nbXX.py` and run it; do not edit the generated `.ipynb`.
  Then execute the notebook (section 10) before committing.
* **A new property** (for example polarisabilities): follow the pattern of `psi4_driver.total_moments`, which
  returns a `SiteMultipoles` with provenance in `meta`, and add a test that checks it against an independent route.

## 10. Workflow for developers

```bash
pip install -e ".[test]"; pytest                                  # tests
python notebooks/_build/build_nb01.py                             # regenerate a notebook
jupyter nbconvert --to notebook --execute notebooks/3_computational/01_*.ipynb --output-dir _scratch   # run it
python install/check_install.py                                   # environment check
BASIS=aug-cc-pvdz bash scripts/make_precomputed.sh                # stored data (instructors)
```

## 11. Known issues

* ISA weights evaluated at arbitrary points do not yet match horton-part's stored weights exactly (test marked
  xfail). MBIS, GISA and L-ISA weights match (confirmed on macOS).
* Grid and L-ISA basis convergence of the atomic moments: `scripts/convergence_study.py` to be run; the
  BS-ISA "set2" basis is to be added as a JSON basis file.
* Exact E(1)elst from the monomer densities (∫ρ_A V_B) is planned but not yet implemented.
