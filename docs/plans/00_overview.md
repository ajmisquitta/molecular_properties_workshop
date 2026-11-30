# Distributed Multipole Models with Psi4 and horton-part — Tutorial Overview

**Author:** A. J. Misquitta (QMUL CEPQT) · **Plan drafted:** 30 Nov 2026
**Audience:** advanced undergraduates / first-year graduate students (physics or chemistry)
**Notation:** A. J. Stone, *The Theory of Intermolecular Forces*, 2nd ed. (OUP, 2013) throughout — see `04_support_code_and_conventions.md`.

This tutorial is a self-contained unit with its own directory tree. It can be taught on its own, or as the "real molecules" sequel to the existing point-charge notebooks (`notebooks/01_*`, `02_*`) in the parent `properties/` tutorial series.

---

## 1. The notebooks at a glance (three core + one optional)

| NB | Title | Students do | Main outputs | Heavy compute? |
|---|---|---|---|---|
| 1 | From an XYZ file to total and distributed multipoles | XYZ → Psi4 PBE0(GRAC)/aug-cc-pVTZ → total moments (OEProp) → fchk → horton-part (MBIS, L-ISA, ISA/GISA) → distributed moments; optional GDMA comparison | `data/moments/<mol>_<method>.json` (+ ORIENT `.mom`) | Minutes per molecule |
| 2 | How good is a multipole model? The electrostatic potential | Exact ESP from the density vs ESP from single-centre and distributed multipoles, rank by rank, on planes, shells/isodensity surfaces and radial lines | Error maps, RMSE tables, convergence plots | Seconds–minutes |
| 3 | Electrostatic interaction energies and penetration | Multipole interaction energies (single-centre and distributed, L ≤ L_max) for dimer scans vs SAPT(DFT) E⁽¹⁾_elst; penetration energy; the Ne₂ "pure penetration" case | Energy curves, rank decomposition, E_pen(R) | None: **defaults to stored SAPT(DFT) references** |
| A (optional) | Running SAPT(DFT) yourself | GRAC shift, one SAPT(DFT) point, a small scan via `scripts/run_sapt_scan.py`, check against the stored references, then use own data in NB3 | `data/reference/mine/sapt_*.json` | Minutes (one aVDZ point) to hours (a full aVTZ scan) |

Each notebook can be run from **pre-computed data** if the Psi4/horton-part steps fail on a student machine, so no student is ever blocked by installation.

## 2. Learning outcomes (whole unit)

Students will be able to:

1. Define the spherical multipole moments Q_lκ of a molecular charge density in Stone's notation and relate them to the Cartesian forms (q, μ_α, Θ_αβ, …).
2. Run a Psi4 DFT calculation from an XYZ file with control of the molecular frame, and extract total moments about a chosen origin.
3. Explain the stockholder (Hirshfeld/ISA) family of density partitioning methods and run MBIS and L-ISA in horton-part.
4. Validate distributed moments by recombining them into total moments.
5. Assess a multipole model through its electrostatic potential and understand convergence, divergence and penetration in the potential.
6. Compute the electrostatic interaction between two molecules from single-centre or distributed multipoles of arbitrary rank using the T-functions.
7. Compare with SAPT(DFT) E⁽¹⁾_elst, and define, compute and physically interpret the electrostatic penetration energy.

## 3. Proposed directory structure

```
properties/distributed_multipoles_tutorial/
├── README.md                      # install + how to use the notebooks (see 05_*.md)
├── environment.yml                # single conda env: psi4 + horton-part + analysis (primary route)
├── install/
│   ├── env-psi4.yml               # fallback: split envs if psi4/horton-part conflict
│   ├── env-horton.yml
│   ├── env-analysis-only.yml      # lightweight: run NB2/NB3 from pre-computed data only
│   └── check_install.py           # smoke test: imports, tiny Psi4 + horton-part run, dmtools tests
├── notebooks/
│   ├── 01_multipoles_psi4_hortonpart.ipynb
│   ├── 02_potential_analysis.ipynb
│   ├── 03_electrostatic_energies_penetration.ipynb
│   └── optional/
│       └── A_running_sapt_dft.ipynb   # generate your own SAPT(DFT) references
├── dmtools/                       # support package (pip install -e .)
│   ├── __init__.py
│   ├── units.py                   # constants, unit conversions (bohr, Å, hartree, kJ/mol, kcal/mol, debye)
│   ├── geometry.py                # XYZ I/O, COM, rigid-body moves, dimer builders
│   ├── harmonics.py               # real regular/irregular solid harmonics (Racah, Stone order), polynomial coeffs
│   ├── moments.py                 # MultipoleSet / SiteMultipoles; Cartesian↔spherical; shifting; rotation
│   ├── potential.py               # V from multipoles; exact ESP wrappers (Psi4 GRID_ESP / gbasis)
│   ├── interaction.py             # T-functions, U_elst for site sets, rank decomposition
│   ├── psi4_driver.py             # XYZ → psi4 molecule, GRAC shift, SCF, OEProp, fchk
│   ├── horton_driver.py           # fchk → grid → density → horton-part (MBIS, LISA, ISA, GISA) → moments
│   ├── io_formats.py              # JSON schema, ORIENT/GDMA punch (.mom) writer/reader
│   └── plotting.py                # common plot styles
├── scripts/                       # command-line versions of the heavy steps
│   ├── run_monomer.py             # XYZ → moments (Psi4 + horton-part), writes JSON
│   ├── run_sapt_scan.py           # SAPT(DFT) scans → reference JSON
│   └── make_precomputed.sh        # regenerates everything in data/precomputed
├── data/
│   ├── xyz/                       # monomers (in dimer frame) + dimers: H2O, Ne, formamide, extras
│   ├── reference/                 # SAPT(DFT) scans, CCSD(T) monomer moments (from mom_pol_benchmark)
│   └── precomputed/               # fchk, moments JSON, ESP grids — the "safety net"
├── tests/                         # pytest: harmonics, shifting, rotation, interaction vs point charges
├── exercises/                     # optional extra problems; solutions kept separately
└── docs/
    ├── plans/                     # these plan files
    └── conventions.md             # Stone-notation cheat sheet for students (from 04_*.md)
```

## 4. Systems and level of theory

| Purpose | System | Why |
|---|---|---|
| Main example | H₂O, (H₂O)₂ (S22 #2) | Small, polar, three sites; everybody knows it |
| Pure penetration | Ne, Ne₂ | All multipoles vanish (spherical atoms), yet E⁽¹⁾_elst ≠ 0 — the cleanest demonstration of penetration |
| Single-centre failure | formamide, (formamide)₂ (S22 #4) | Larger molecule: single-centre expansion breaks down at H-bonding distances while distributed multipoles survive |
| Student exercises | NH₃, HF, CO₂, benzene (optional) | Quadrupolar/octupolar cases, a non-polar molecule |

- **Method:** PBE0 with the GRAC asymptotic correction (shift = IP − |ε_HOMO|), so the monomer densities are those used in SAPT(DFT). Use the same functional, shift and basis for monomer properties and for the SAPT(DFT) references.
- **Basis:** aug-cc-pVTZ for production/pre-computed data. aug-cc-pVDZ is the "fast mode" for students on laptops.
- **Frame:** `symmetry c1`, `no_com`, `no_reorient` everywhere, so Psi4, horton-part and the dimer geometries share one Cartesian frame.
- **Dimer geometries:** take S22 geometries from the database file bundled with Psi4 (`share/psi4/databases/S22.py`) or BEGDB rather than re-typing them. Monomers are cut from the dimer, and scans are rigid translations of B along the COM–COM vector (0.8–2.5 × R_eq, about 15 points, denser at short range).
- **Units:** atomic units internally. Energies are reported in kJ/mol (Stone's choice), with kcal/mol as a secondary column.

## 5. Data flow between notebooks

```
data/xyz/*.xyz ──NB1──► Psi4 (PBE0-GRAC) ──► total Q_lκ (COM)        ──┐
                           │                                            │
                           └─► .fchk ──► horton-part ──► site Q_lκ (MBIS, L-ISA, …) ──┤
                                                                        ▼
                                          data/moments/*.json  (dmtools schema)
                                                                        │
             NB2: exact ESP (Psi4 GRID_ESP / gbasis) vs Σ Q_lκ I_lκ ◄───┤
                                                                        │
             NB3: U_elst = Σ Q^a_t T^{ab}_{tu} Q^b_u  vs  SAPT(DFT) E⁽¹⁾_elst ◄──┘
                   (default: stored data/reference/sapt_*.json;
                    optional NB A → data/reference/mine/sapt_*.json)
```

## 6. Development order (suggested)

1. `dmtools.harmonics`, `moments`, `interaction`, `potential` and the `tests/` suite, validated against point-charge clusters (exact answers known) and Stone's interaction-function tables.
2. `psi4_driver`, `horton_driver`, `scripts/run_monomer.py`. Validate that Σ(site moments shifted to COM) equals the Psi4 OEProp total moments.
3. Build the single environment and test it on Linux, macOS (Intel and ARM) and Windows via WSL2. Fall back to split envs if needed.
4. Produce the stored reference data (monomer moments, ESP grids, SAPT(DFT) scans, grid-route E⁽¹⁾_elst) with `make_precomputed.sh`, following `07_reference_data_production.md`. **This must be done before NB2 and NB3 can be finalised.**
5. Write NB1 → NB2 → NB3 → optional NB A; then the README; then pilot with one or two students and time each section.

## 7. Problems found in existing material (please review)

1. **The existing water-dimer SAPT scan should not be reused.** `notebooks/04_sapt_dft_energy_scans/scripts/02_run_sapt_scan.py` is labelled "S22 #2", but its geometry is not S22. Monomer B has both H atoms at the same z with an H–O–H angle of roughly 135°, and the arrangement is not the linear H-bond. As a result E_elst ≈ −4.3 kcal/mol near "R_eq", about half the expected value of roughly −8 kcal/mol. Regenerate with the genuine S22 geometry.
2. **`docs/multipolar_models_theory.tex` departs from Stone in places.**
   - The Appendix E table gives Q₂₁c = √(1/3) Θ_xz. Stone's value is Q₂₁c = (2/√3) Θ_xz, and likewise for Q₂₁s.
   - The charge–dipole term is written U = +q_A(R·μ_B)/R³ with R = R_B − R_A. The correct sign is −q_A(R·μ_B)/R³.
   - The potential is written with a (−1)^m/(2l+1) prefactor, which is not Stone's form V = Σ Q_lκ I_lκ.

   Worth fixing before the theory document is shared alongside the new notebooks.
3. **The `distributed_properties_workshop` repo is not student-installable as it stands.** It needs four conda environments and pip-installs private `git+ssh://` repositories (qcp_*). It also depends on mayavi/VTK/PyQt pins. A further bug: `horton_capsule.load_horton_moments` always reads `LISA_moments.txt`, even for MBIS. The new tutorial keeps the *workflow* (Psi4 → fchk → horton-part → moments → ESP comparison) but uses only public packages.
4. **horton-part's `part-dens` CLI does not save multipoles.** The `cartesian_multipoles`/`pure_multipoles` lines in the npz output are commented out. We therefore drive horton-part through its Python API (`MBISWPart`, `LinearISAWPart`, …), which also suits teaching better.
5. **`plan_nb07_*.md` (older series)** uses Psi4 option names for Reg-SAPT (`sapt_regularization`, …) that do not exist, and its penetration table and sign discussion are internally inconsistent. Not used here, but flagged.
6. **BS-ISA is not in horton-part.** It is available in CamCASP. horton-part offers ISA, GISA, MBIS, GMBIS, L-ISA (local `LinearISAWPart`, global `GlobalLinearISAWPart`) and NLIS. The plans use MBIS and L-ISA as the core methods, with ISA/GISA as options.

## 8. Additions (agreed 30 Nov 2026, now part of the plan)

- **SAPT(DFT) references are stored and used by default** in NB3. Running SAPT(DFT) is moved to optional notebook A (`06_plan_nbA_optional_sapt_dft.md`). The production of all stored data is specified in `07_reference_data_production.md`.
- **GDMA (deferred, decided 30 Nov 2026).** Neither the conda-forge Psi4 1.11 nor the local Psi4 1.9.1 includes the GDMA add-on. GDMA is therefore **not part of the core pipeline**: the tutorial runs with the horton-part methods only. It can be added later with Stone's stand-alone `gdma` program reading the fchk files. The existing water GDMA file (`tests/data/h2o_gdma_Z4_L5.mom`) can already be used in NB1 as a stored illustration of the basis-partitioning approach (its total moments match BS-ISA's, while its charges differ by a factor of two).
- **The Ne₂ case** (spherical atoms, zero multipole energy, non-zero E⁽¹⁾_elst) is the most persuasive single demonstration of penetration, and it costs almost nothing.
- **Compute E⁽¹⁾_elst ourselves as ∫ρ_A V_B** on A's integration grid, using the same monomer densities as the multipoles. This removes the dimer- vs monomer-centred basis question from the penetration analysis, and it shows that "electrostatic energy = charge density of A in the potential of B".
- **Use the CCSD(T) reference moments in `mom_pol_benchmark_bruno`** to show students how good PBE0-GRAC/aVTZ total moments are.
- **Tie partitioning to information theory.** The KL-divergence material (`notebooks/03_divergences_1D`, `04_stockholder_kl`, `slides/kl_divergence_aim.tex`) is exactly the theory behind ISA/MBIS/L-ISA, so NB1 should link to it.
- **Natural follow-ups:** a damped/Slater-type penetration model built from MBIS shape parameters (one "going further" section in NB3), and distributed polarizabilities (the next tutorial).
- **Visualisation:** replace mayavi with plotly (Mesh3d) or py3Dmol. Both are pip-installable and work in JupyterLab and VS Code.
- **Testing:** add CI (GitHub Actions) that runs `pytest` and executes the notebooks in "pre-computed" mode, so the material doesn't rot as Psi4 and horton-part evolve. Pin versions in the YAML.

## 9. Open questions for Alston

1. Is `properties/distributed_multipoles_tutorial/` the right location and name, or should this be a separate git repo?
2. Should energies be reported in kJ/mol (Stone) or kcal/mol (SAPT literature)? The plan uses kJ/mol primary and kcal/mol secondary.
3. Should aug-cc-pVTZ be used everywhere, with aug-cc-pVDZ as the fast mode?
4. Should formamide₂ be the "large molecule" system, or would you prefer something else (e.g. pyridine–water, or a dimer from your own research)?

## Plan files

- `00_overview.md` (this file)
- `01_plan_nb01_multipoles_psi4_hortonpart.md`
- `02_plan_nb02_potential_analysis.md`
- `03_plan_nb03_electrostatic_energies_penetration.md`
- `04_support_code_and_conventions.md`
- `05_installation_and_readme_plan.md`
- `06_plan_nbA_optional_sapt_dft.md`
- `07_reference_data_production.md`
