# Distributed multipole models with Psi4 and horton-part

A tutorial for advanced undergraduates and starting graduate students on **multipole models of molecular
charge distributions**:

1. **Notebook 1:** from an XYZ file to total (single-centre) and distributed multipoles. Psi4 computes the
   wavefunction; horton-part partitions the density (MBIS, L-ISA, ISA, GISA).
2. **Notebook 2:** how well single-centre and distributed models reproduce the exact electrostatic potential, why a
   good potential still misses part of the interaction energy (penetration), and where the errors lie on the
   molecular surface (interactive 3D views with the molecule inside).
3. **Notebook 3:** electrostatic interaction energies of dimers compared with SAPT(DFT); where single-centre
   expansions diverge; the penetration energy.
4. **Notebook 4:** building your own workflows with the support code (`dmtools`): models from scratch, file
   formats, transformations, potentials and energies, scans, and worked workflows (an angular scan, a new S22
   dimer, a cation-binding map, exchange with GDMA/ORIENT); writing and testing your own functions.

5. **Notebook 5 (advanced):** how distributed multipoles depend on the integration grid, the AIM (pro-atom) basis
   and the wavefunction basis, and how to choose between models that cannot be measured: rank convergence at long
   range, and rank convergence of the penetration energy.
6. **Notebook 6 (advanced):** penetration models with analytic atoms: fitting the tails of the AIM densities, how
   confident we can be in the fitted exponents, and what that does to the penetration energy.
7. **Notebooks 7a and 7b (workflow):** the whole path for a molecule of your own, as a front end to
   `dmtools/workflow.py`. 7a: XYZ → structure → editable Psi4 and horton-part inputs → Psi4 → horton-part → total and
   distributed multipoles. 7b: the exact potential on isodensity surfaces, the errors of the models there, a
   penetration model from the AIM density tails, and $E^{(1)}_{\rm elst}$ from SAPT(DFT) compared with the models.
   All inputs and outputs go into a container directory of your choice, with a fixed layout, and the important
   results of each molecule into one JSON data record (`dmtools/records.py`). Without Psi4, the stored results of
   the S22 water and formamide dimers stand in for the Psi4 steps.

Each notebook contains "false alleys": short episodes in which students predict a result, meet an apparent
contradiction, and are led out of it (see `docs/plans/08_false_alleys.md`).

Notation and conventions follow A. J. Stone, *The Theory of Intermolecular Forces*, 2nd ed. (OUP, 2013).

> **Status (December 2026):** under development. The support package and Notebooks 1–7 work; the optional SAPT(DFT)
> notebook and the stored reference data are being prepared.

---

## Installation and test (one command)

**You need** conda on macOS or Linux, about 3 GB of disk space, and an internet connection for the first run.
If you do not have conda, install [Miniforge](https://conda-forge.org/download/). On **Windows**, use WSL2 (Ubuntu)
and run everything inside it.

```bash
git clone git@github.com:ajmisquitta/molecular_properties_workshop.git
cd molecular_properties_workshop
bash install/test_install.sh
```

The script:

1. finds conda;
2. creates the conda environment `dmtut` from `environment.yml` (Psi4 1.11, horton-part 1.2.0, Jupyter and the
   analysis tools), unless it already exists. **This takes 5–15 minutes** the first time;
3. installs the tutorial's support package (`dmtools`) into it;
4. runs `install/check_install.py`, which takes 1–2 minutes and checks:
   * that all packages import, and prints their versions;
   * the full test suite of the support package (about 110 tests);
   * a small Psi4 calculation (SCF, multipoles, GRAC option, electrostatic potential, fchk export);
   * a horton-part MBIS partitioning of that wavefunction;
   * end-to-end consistency: the density integrates to the right number of electrons, and the distributed
     multipoles add up to Psi4's molecular dipole.

**Success** ends with

```
INSTALLATION TEST PASSED (environment 'dmtut')
```

**If it fails**, the last lines say which step failed. Everything printed is also saved in
`install_test_report.txt`: please send that file. Options:

```bash
bash install/test_install.sh --recreate          # delete and rebuild the environment first
ENV_NAME=mytest bash install/test_install.sh     # use another environment name
bash install/test_install.sh --help
```

## Using the notebooks

```bash
conda activate dmtut
jupyter lab notebooks/
```

Open the notebooks in order. Each starts with a short set-up cell where you can change the molecule, basis set or
data source. Exercises have collapsed hints and worked solutions at the end. VS Code with the Jupyter extension works
just as well; select the `dmtut` kernel.

## Manual installation

If you prefer to do the steps yourself:

```bash
conda env create -f environment.yml
conda activate dmtut
pip install --no-deps -e .
python install/check_install.py
```

If `environment.yml` cannot be solved on your platform:

* `install/env-analysis-only.yml`: no Psi4 or horton-part. The notebooks then run from stored data only.
* `install/env-psi4.yml` + `install/env-horton.yml`: Psi4 and horton-part in two separate environments.

## Troubleshooting

* **`conda: command not found`.** Install Miniforge and open a new terminal (or run `conda init` once).
* **The environment cannot be solved.** Make sure you use the `conda-forge` channel (Miniforge does this by
  default), then try `--recreate`. Report the error from `install_test_report.txt`.
* **A test fails.** Send `install_test_report.txt`: it records the system, package versions and the failing check.
* **Psi4 or horton-part runs out of memory or is slow.** The installation test uses tiny calculations. For the
  notebooks, the memory and thread settings are in their set-up cells.

## Repository layout

| Path | Contents |
|---|---|
| `notebooks/` | the student notebooks (generated from `notebooks/_build/`; edit the builders, not the `.ipynb`) |
| `dmtools/` | the support package: solid harmonics, multipole models, potentials, interaction energies, Psi4 and horton-part drivers |
| `scripts/` | command-line pipelines: monomer moments, SAPT(DFT) scans, stored data, convergence study (see `scripts/README.md`) |
| `data/xyz/` | geometries, including all 22 S22 dimers in `data/xyz/s22/` (with instructions) |
| `tests/` | the test suite (`pytest`) |
| `install/` | conda environments and the installation test |
| `docs/` | `code_guide.md` (how the code fits together) and the development plans |

## For developers

How the code is organised, the data flow, the conventions and the file formats: `docs/code_guide.md`.

```bash
conda activate dmtut
pip install --no-deps -e .
pytest                                   # the test suite
python notebooks/_build/build_nb01.py    # regenerate a notebook after editing its builder
```

## Credits

A. J. Misquitta (Queen Mary University of London). The Psi4 → horton-part workflow builds on an earlier workshop
pipeline by B. von Brüning. Software: Psi4, horton-part, qc-grid, qc-gbasis, qc-iodata (see the references in the
notebooks).
