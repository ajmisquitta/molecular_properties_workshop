# Distributed multipole models with Psi4 and horton-part

Tutorial notebooks (in preparation) on single-centre and distributed multipole
models, their electrostatic potentials, electrostatic interaction energies and
the penetration energy. Notation follows A. J. Stone, *The Theory of
Intermolecular Forces*, 2nd ed. (OUP, 2013).

The full installation and usage guide will be written here; see
`docs/plans/05_installation_and_readme_plan.md` for the outline.

## Installation (draft; being tested)

```bash
conda env create -f environment.yml      # Psi4 1.11 + horton-part 1.2.0 + analysis tools
conda activate dmtut
pip install -e .                         # the tutorial's support package, dmtools
python install/check_install.py          # tells you which notebook modes will work
```

If `environment.yml` cannot be solved on your machine:

* `install/env-analysis-only.yml`: no Psi4/horton-part; run the notebooks from the stored data.
* `install/env-psi4.yml` + `install/env-horton.yml`: the two halves in separate environments.

Windows users: work inside WSL2 (Ubuntu).

## For developers

How the code is organised, the data flow, conventions and file formats: `docs/code_guide.md`.

## Developer quick start (support package only)

```bash
pip install -e ".[test]"
pytest
```
