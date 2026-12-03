# Distributed multipole models with Psi4 and horton-part

A tutorial on **multipole models of molecular charge distributions**: what a multipole expansion is, how a
molecule's density is divided into atoms, how distributed multipoles are computed with Psi4 and horton-part and
tested against exact results, and how to turn all of this into a workflow for your own molecules.

## Where to start

The notebooks are in four groups, each in its own folder of `notebooks/`, plus a fifth folder of work in progress.
Choose your starting point by what you want to do.

| If you want to ... | start with | then |
|---|---|---|
| **understand the basics**: what a multipole expansion is, when it converges, why distributed multipoles help, and what an atom in a molecule is | **1. Introduction** | **2. Atoms in molecules** |
| **get into the computational side**: compute total and distributed multipoles of real molecules, test them against the exact potential and SAPT(DFT) energies, and learn where and why they fail | **3. Computational studies** (after 1 and 2, or with that background) | the notebooks in **5. In progress** |
| **build a scalable workflow**: you know the ideas and the codes, and want a clean, scriptable path from structures to tested models, with a fixed directory layout and machine-readable records | **4. Workflow** | `dmtools/workflow.py`, `dmtools/records.py` and `docs/code_guide.md` |

### 1. Introduction to the multipole expansion (`notebooks/1_introduction/`)

Point charges only: no quantum chemistry, no installation beyond numpy, scipy, matplotlib and ipywidgets.

* **I1** `I1_multipole_expansion_point_charges.ipynb`: the exact potential of point charges and its multipole
  expansion; Legendre polynomials; the sphere of divergence and its dependence on the origin; convergence with rank;
  distributed multipoles as the cure.
* **I2** `I2_interaction_energies.ipynb`: interaction energies from multipoles; the interaction tensor in a linear
  geometry; single-site against distributed expansions; why molecular size matters.

### 2. Introduction to atoms-in-molecules methods (`notebooks/2_aim_introduction/`)

One-dimensional models, so that every density and every integrand can be plotted.

* **A1** `A1_divergences_1D.ipynb`: measures of the difference between two densities (Kullback–Leibler and other
  divergences, norms), their asymmetry and their sensitivity to tails.
* **A2** `A2_stockholder_kl.ipynb`: the stockholder (Hirshfeld) partitioning as the minimum of a KL divergence, and its
  descendants: Hirshfeld-I, ISA, and the methods used in the rest of the tutorial.

### 3. Computational studies of atoms in molecules (`notebooks/3_computational/`)

Real molecules with Psi4 and horton-part. Without Psi4, the notebooks run from stored data.

* **01** `01_multipoles_psi4_hortonpart.ipynb`: from an XYZ file to total (single-centre) and distributed multipoles.
  Psi4 computes the wavefunction (with the GRAC asymptotic correction); horton-part partitions the density (MBIS,
  L-ISA, ISA, GISA, and Becke as a counter-example).
* **02** `02_potential_analysis.ipynb`: how well single-centre and distributed models reproduce the exact
  electrostatic potential; why a good potential still misses part of the interaction energy (penetration); where the
  errors lie on the molecular surface (interactive 3D views).

### 4. Workflow (`notebooks/4_workflow/`)

The whole path for a molecule of your own, as the front end of `dmtools/workflow.py`. No exercises: the notebooks
explain each step, and every step is one or two function calls that a script can make.

* **07a** `07a_workflow_data_generation.ipynb`: XYZ → structure → editable Psi4 and horton-part inputs → Psi4 →
  horton-part → total and distributed multipoles → a JSON data record for each molecule (`dmtools/records.py`). All
  inputs and outputs go into a container directory of your choice, with a fixed layout.
* **07b** `07b_workflow_analysis_and_models.ipynb`: the exact potential on isodensity surfaces, the errors of the
  models there, a penetration model from the AIM density tails, and $E^{(1)}_{\rm elst}$ from SAPT(DFT) compared with
  multipoles alone and with multipoles + penetration.

### 5. In progress (`notebooks/5_in_progress/`)

Working, but still being revised; expect changes.

* **03** electrostatic interaction energies of dimers against SAPT(DFT); where single-centre expansions diverge; the
  penetration energy.
* **04** building your own workflows with `dmtools`: models from scratch, file formats, transformations, scans, and
  worked examples (an angular scan, a new S22 dimer, a cation-binding map, exchange with GDMA/ORIENT).
* **05** (advanced) how distributed multipoles depend on the integration grid, the AIM basis and the wavefunction
  basis, and how to choose between models that cannot be measured.
* **06** (advanced) penetration models with analytic atoms: fitting the tails of the AIM densities, and how confident
  we can be in the fitted exponents.
* `I1a_multipole_expansion_point_charges_variant.ipynb`: a variant of I1, kept for comparison.
* `sapt_dft_energy_scans/`: an earlier stand-alone notebook on SAPT(DFT) energy scans, with its scripts and data.

The tutorial notebooks keep their numbers (01–07) wherever they sit, so a reference such as "Notebook 5, Section 2"
always means `05_...ipynb`.

The notebooks of groups 3 and 5 contain "false alleys": short episodes in which students predict a result, meet an apparent
contradiction, and are led out of it (see `docs/plans/08_false_alleys.md`).

Notation and conventions follow A. J. Stone, *The Theory of Intermolecular Forces*, 2nd ed. (OUP, 2013).

> **Status (December 2026):** under development. The support package and the notebooks of groups 1–4 work; the optional SAPT(DFT)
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

Choose a group of notebooks with the table in "Where to start", and open the notebooks of that group in order.
The notebooks of groups 3–5 start with a short set-up cell where you can change the molecule, basis set or data
source; exercises have collapsed hints and worked solutions at the end. VS Code with the Jupyter extension works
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
| `notebooks/` | the notebooks, in `1_introduction/`, `2_aim_introduction/`, `3_computational/`, `4_workflow/`, `5_in_progress/`; notebooks 01–07 are generated from `notebooks/_build/` (edit the builders, not the `.ipynb`); old versions in `notebooks/archive/` |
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

## Authors and licence

The authors and their contributions are listed in [`AUTHORS.md`](AUTHORS.md).

The code (`dmtools/`, `scripts/`, `tests/`, `install/` and the notebook builders) is released under the
[MIT licence](LICENSE). The teaching material (the notebooks' text and figures, and `docs/`) is released under the
[Creative Commons Attribution 4.0 licence (CC BY 4.0)](LICENSE-CONTENT.md): you may reuse and adapt it for your own
teaching, with credit.

Software used: Psi4 (LGPL-3.0), horton-part (GPL-3.0), qc-grid, qc-gbasis and qc-iodata (see the references in the
notebooks). These are installed separately and are not distributed with this repository.
