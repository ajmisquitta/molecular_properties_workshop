# Plan — Installation (conda YAML) and README

## 1. Strategy

1. **Primary: one environment, `dmtut`.** Psi4 from conda-forge plus horton-part and its qc-* dependencies from PyPI, plus the analysis stack and `dmtools` (editable). One kernel for all three notebooks, and no subprocess juggling.
2. **Fallback: split environments** (`dm-psi4`, `dm-horton`), used only if (1) cannot be solved on a platform. They exchange data through `.fchk` and JSON. Notebooks call `scripts/run_monomer.py` in the other env via `conda run -n …` (configured in `dmtools/config.py`).
3. **Lightweight: `dm-analysis`** (numpy, scipy, matplotlib, plotly, ipywidgets, dmtools). Runs NB2 and NB3 fully, and NB1 in pre-computed mode. This is the guaranteed classroom route.

Windows users: use WSL2 (Ubuntu) for (1) and (2). (3) also works natively.
Everything must be tested on linux-64, osx-64, osx-arm64 and WSL2 **before** pinning versions. Psi4 conda-forge build availability (especially osx-arm64) and horton-part's Python range (3.10–3.13 per its README) decide the pins.

## 2. Draft `environment.yml` (versions to be pinned after testing)

```yaml
name: dmtut
channels:
  - conda-forge
dependencies:
  - python=3.12
  - psi4            # pin after testing, e.g. 1.10.*
  - numpy
  - scipy
  - sympy
  - pandas
  - matplotlib
  - plotly
  - scikit-image    # marching cubes for isodensity surfaces
  - ipywidgets
  - jupyterlab
  - ipykernel
  - pyyaml
  - pytest
  - cvxopt          # L-ISA solver
  - quadprog
  - pip
  - pip:
      - qc-iodata
      - qc-grid
      - qc-gbasis
      - horton-part     # pin to a tested release
      - py3Dmol
      - -e .            # installs dmtools from the tutorial root
```

`install/env-analysis-only.yml` is the same list without psi4, horton-part, the qc-* packages, cvxopt and quadprog.

## 3. `install/check_install.py`

- Print versions of python, numpy, psi4, horton_part, grid, iodata, gbasis and dmtools.
- Psi4: H₂O HF/sto-3g energy, OEProp dipole, fchk written.
- horton-part: MBIS on that fchk with lmax = 2; charges sum to 0.
- Run `pytest -q tests/`.
- Report a green/red summary and tell the student which RUN_MODE they can use.

## 4. README.md outline

1. **What this is:** three notebooks, the learning outcomes, prerequisites (QM at the level of SCF/DFT, electrostatics, Python/numpy), the time needed, and the link to Stone's book and the notation note.
2. **Quick start:**
   ```
   git clone … ; cd distributed_multipoles_tutorial
   conda env create -f environment.yml
   conda activate dmtut
   python install/check_install.py
   jupyter lab notebooks/
   ```
3. **If the full install fails:** the analysis-only env and `RUN_MODE="precomputed"`; or the split envs.
4. **How to use the notebooks:**
   - Order: 1 → 2 → 3, though NB2 and NB3 can start from pre-computed data.
   - NB3 uses the **stored SAPT(DFT) references by default**; no SAPT calculation is needed. Optional notebook A (`notebooks/optional/`) shows how to generate your own and switch NB3 to them.
   - `RUN_MODE` and `BASIS` switches.
   - Where outputs go (`data/moments/`, `data/esp/`).
   - Expected run times at aVDZ and aVTZ.
   - Running heavy steps from a terminal with `scripts/` (VS Code with one terminal per env, or `nohup`).
5. **For instructors:** regenerate all stored data with `scripts/make_precomputed.sh` (see `docs/plans/07_reference_data_production.md`); expected wall time; where results go.
6. **Running your own molecule:** drop an XYZ into `data/xyz/` and run `python scripts/run_monomer.py data/xyz/mymol.xyz --methods mbis lisa --lmax 4`. For SAPT references: `scripts/run_sapt_scan.py`.
7. **Conventions:** a short Stone-notation summary with a link to `docs/conventions.md`; units; frame (`no_reorient`).
8. **Troubleshooting:** solver errors in L-ISA (use `solver="sc"`); Psi4 memory/threads; grid too coarse (moments sum check fails); macOS ARM notes; Windows → WSL2; Jupyter kernel selection.
9. **References:** Stone (2013); Psi4 1.4 (Smith et al. 2020); horton-part (Cheng et al. 2025); MBIS (Verstraelen et al. 2016); ISA (Lillestolen & Wheatley 2008); GISA; L-ISA; qc-grid (Tehrani et al. 2024); gbasis (Kim et al. 2024); iodata; SAPT(DFT) (Misquitta, Podeszwa, Jeziorski & Szalewicz 2005; Hesselmann, Jansen & Schütz 2005); GRAC (Grüning et al. 2001); S22 (Jurečka et al. 2006); GDMA (Stone 2005).
10. **Licence and credits** (including B. von Brüning's original workshop pipeline).
