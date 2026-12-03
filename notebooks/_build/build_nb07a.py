"""Build notebooks/4_workflow/07a_workflow_data_generation.ipynb.  Run: python notebooks/_build/build_nb07a.py

Notebook 7a: the workflow, part 1 -- from an XYZ file to total and distributed multipoles (steps 1-6).
The code lives in dmtools/workflow.py; the notebook is its front end. No exercises.
"""

from pathlib import Path

from nbtools import code, md, write

HERE = Path(__file__).resolve().parent
cells = []

cells += [md(r"""
# Notebook 7a: A workflow, part 1. From a structure to multipoles

The earlier notebooks took the steps of a distributed-multipole calculation apart, one at a time. This notebook and
Notebook 7b put them together into one **workflow**, in the order in which you would carry them out for a molecule of
your own:

| step | what | notebook |
|---|---|---|
| 1 | read a structure (XYZ) and look at it | 7a |
| 2 | write the Psi4 input, which you may change | 7a |
| 3 | write the horton-part input, which you may change | 7a |
| 4 | run Psi4: the density, and the total (single-centre) multipoles | 7a |
| 5 | run horton-part: the distributed multipoles | 7a |
| 6 | look at the total and distributed multipoles | 7a |
| 7 | the exact potential on isodensity surfaces | 7b |
| 8 | the errors of the multipole models on these surfaces | 7b |
| 9 | a penetration model from the atomic density tails | 7b |
| 10 | $E^{(1)}_{\rm elst}$ from SAPT(DFT), compared with the models | 7b |

**How it is organised.** The work is done by the functions of `dmtools/workflow.py`; this notebook calls them and
shows what they do. Every step reads its input from files written by an earlier step and writes its own results to
files. So any step can be rerun on its own, every input file can be opened and changed, and the same functions can be
called from a script when you want to automate the workflow (Notebook 4 shows how such scripts look). Notebook 7a
generates the data; Notebook 7b reads them and builds and tests the models.

**Where the files go.** All inputs and outputs live in one **container directory**, which you choose (`CONTAINER` in
the settings; by default `data/workflow` in the repository). Inside it, each calculation (a *system*) has its own
folder, and each molecule of the system its own subfolder, always with the same layout:

```
<CONTAINER>/
└── <SYSTEM>/                       e.g. water_dimer
    ├── workflow.json               the settings of the calculation
    ├── A/                          one folder per molecule
    │   ├── input/                  what goes in: <name>.xyz (a copy), psi4_input.dat, horton_input.yaml
    │   ├── output/                 what comes out: psi4_output.dat, <name>.fchk, psi4_results.json, total.json,
    │   │                           <method>.json and <method>.mom (distributed multipoles), surface_*.npz (7b)
    │   └── <name>_record.json      the data record: everything important about the molecule, in one file
    ├── B/ ...
    └── sapt/                       SAPT(DFT) inputs and outputs (Notebook 7b)
```

A fixed layout means that a script, a colleague or you in six months can find any result without reading the code
that made it. The container holds a copy of every structure it uses, and all paths inside it are relative, so it can be
moved, copied or archived as a whole.

**The data record.** The many files of a calculation are needed to rerun or check it, but most uses need only a
few numbers from each. The last step of this notebook collects these into one JSON file per molecule,
`<name>_record.json`: the molecule, its structure, the wavefunction, the versions of the codes, the AIM information
(convergence, atomic charges and populations, the decay of each atom's density tail and the local ionisation energy
derived from it), and the single-centre and distributed multipoles with the settings that produced them. JSON is plain
text that any language can read; `dmtools/records.py` writes and reads it.

**Without Psi4.** If Psi4 is not installed (an analysis-only environment), step 4 uses the stored results of
`data/precomputed` instead, which exist for the S22 water and formamide monomers. Everything else, horton-part
included, runs as usual.

**The default system** is the water dimer of the S22 set: two monomers, A and B, each read from its own XYZ file in
the geometry of the dimer. The workflow treats each monomer separately in steps 1–9 and needs both for step 10. For a
single molecule, give one XYZ file and skip step 10.
"""),
md(r"""
## 0. Settings

**What:** every choice the workflow makes, in one cell. **Why:** to make a new calculation, change this cell and rerun
the notebook; nothing below needs to change.

* `CONTAINER` is the container directory (any folder; it is created if needed), and `SYSTEM` names the folder of this
  calculation inside it, `<CONTAINER>/<SYSTEM>/`.
* `XYZ_FILES` maps a label (`"A"`, `"B"`) to an XYZ file (ångström). For a dimer the two files must be in the same frame,
  that of the dimer. `CHARGES` and `MULTIPLICITIES` default to 0 and 1.
* `PSI4` holds the choices for the Psi4 input (step 2): functional, basis set, memory, threads, the GRAC shift
  (`"stored"`: from `data/reference/grac_shifts.json` if the molecule is there, else computed; `"compute"`; a number
  in hartree; or `None` for no asymptotic correction), and the Psi4 options.
* `HORTON` holds the choices for the horton-part input (step 3): the partitioning methods, the integration grid, the
  highest rank `lmax`, the convergence threshold and the L-ISA pro-atom basis.
* `RUN_PSI4`: `"auto"` runs Psi4 if it is installed and uses the stored results otherwise; `True` insists on Psi4;
  `False` always uses the stored results.
* `RERUN`: `False` keeps the results of steps 4 and 5 if they are already in the work folder; `True` recomputes them.
* `OVERWRITE_INPUTS`: `False` never replaces an input file you have edited by hand; `True` rewrites it from the settings.
"""),
code(r"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

ROOT = Path.cwd().resolve()                          # the repository root (the folder with pyproject.toml)
while not (ROOT / "pyproject.toml").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent

from dmtools import workflow as wf
from dmtools.units import BOHR_TO_ANGSTROM, EA0_TO_DEBYE, HARTREE_TO_KJMOL as KJ
from dmtools.viz import show_structure

# ---- choices you can change ------------------------------------------------
CONTAINER = ROOT / "data/workflow"      # the container directory, e.g. Path.home() / "calculations/multipoles"
SYSTEM = "water_dimer"
XYZ_FILES = {"A": ROOT / "data/xyz/h2o_A_s22_2.xyz",      # monomer A, in the frame of the dimer
             "B": ROOT / "data/xyz/h2o_B_s22_2.xyz"}      # monomer B
CHARGES = {}                                             # e.g. {"A": 0}; default 0
MULTIPLICITIES = {}                                      # e.g. {"A": 1}; default 1

PSI4 = wf.Psi4Settings(functional="pbe0", basis="aug-cc-pvtz", memory="4 GB", threads=4, grac_shift="stored")
HORTON = wf.HortonSettings(methods=("mbis", "lisa"), preset="fine", nrad=150, lmax=4, threshold=1e-8,
                           lisa_basis="set2")

RUN_PSI4 = "auto"            # "auto", True or False
RERUN = False                # recompute steps 4 and 5 even if their results exist
OVERWRITE_INPUTS = False     # replace input files that were edited by hand
# ------------------------------------------------------------------------------

CONTAINER = Path(CONTAINER).expanduser().resolve()
CONTAINER.mkdir(parents=True, exist_ok=True)

def shown(path):
    # a path written relative to the container directory, for printing
    return Path(path).relative_to(CONTAINER)

print("container:", CONTAINER)
print("this calculation:", shown(CONTAINER / SYSTEM))
print("Psi4 program:", wf.psi4_executable() or "not found (step 4 will use stored results)")
"""),
md(r"""
## 1. The structure

**What:** read each XYZ file into a `Geometry` object (coordinates converted to bohr) and draw the molecules, first
together, then one at a time. **Why:** to check the input before any calculation: the right atoms, a sensible geometry,
and, for a dimer, the two molecules where you expect them. `setup_monomers` also creates the folders of each molecule
(`input/` and `output/`) and copies the XYZ file into `input/`; `save_manifest` records the settings in
`<SYSTEM>/workflow.json` for Notebook 7b.
"""),
code(r"""
monomers = wf.setup_monomers(SYSTEM, XYZ_FILES, CHARGES, MULTIPLICITIES, work_root=CONTAINER)  # label -> Monomer
wf.save_manifest(SYSTEM, monomers, PSI4, HORTON, work_root=CONTAINER)

for label, monomer in monomers.items():
    g = monomer.geometry
    print(f"monomer {label}: {g.name}, {g.natom} atoms, charge {g.charge}, multiplicity {g.multiplicity}, "
          f"{g.nelectrons} electrons;  folder {shown(monomer.folder)}")
    table = pd.DataFrame(g.coords_angstrom, columns=["x / Å", "y / Å", "z / Å"], index=g.site_labels())
    display(table.round(4))

# all the molecules together (each in its own colour), then each one alone with its site labels
display(show_structure(*[m.geometry for m in monomers.values()], width=420, height=300))
for monomer in monomers.values():
    display(show_structure(monomer.geometry, labels=True, width=300, height=240))
"""),
md(r"""
**What to look for.** The site labels (O1, H1, H2, ...) are the names the multipoles will carry. For a dimer, the
coordinates of each monomer are those *in the dimer*: the molecules are not moved to their centres of mass or
rotated, now or later. This is what lets the multipoles of A and B be combined in step 10 without any rotation.

## 2. The Psi4 input

**What:** a Psi4 input file for each monomer, written to `psi4_input.dat` in its folder and printed below. **Why:**
it is the complete recipe for the density; reading it shows exactly what will be computed, and editing it is how you
change the calculation (any Psi4 option, another functional, another basis).

The input has three parts:

1. **The molecule and the options.** The coordinates are in bohr, with `symmetry c1`, `no_com` and `no_reorient`, so that
   Psi4 keeps the frame of the XYZ file (Notebook 1, Section 2). The `set` block holds the basis set and the SCF and
   DFT grid options.
2. **The GRAC asymptotic correction** (Notebook 1, Section 3). With `grac_shift = "stored"` and a stored value, the
   shift is written into the input. Otherwise the input computes it, $\Delta_{\rm GRAC} = I - |\varepsilon_{\rm HOMO}|$,
   from two uncorrected calculations: the neutral molecule and its cation.
3. **The density and the files for the next steps.** The corrected DFT calculation, then `fchk` (the density, for
   horton-part) and OEProp's multipoles up to rank 4. The last lines write the energy, the GRAC data and the
   Cartesian moments to `psi4_results.json`.

**How to change it.** Change `PSI4` in the settings cell and rerun this cell. Or open `psi4_input.dat` in an editor
(in Jupyter: File → Open) and edit it directly. An edited file is never overwritten unless `OVERWRITE_INPUTS = True`.
Step 4 runs whatever is in the file. Keep the frame lines and the last section, which the next steps rely on.
"""),
code(r"""
for label, monomer in monomers.items():
    text = wf.psi4_input_text(monomer, PSI4)                       # the input built from the settings
    written = wf.write_input(monomer.path("psi4_input"), text, overwrite=OVERWRITE_INPUTS)
    status = "written" if written else "kept (it was edited by hand; OVERWRITE_INPUTS = True replaces it)"
    print(f"===== monomer {label}: {shown(monomer.path('psi4_input'))}  [{status}] =====")
    print(monomer.path("psi4_input").read_text())
"""),
md(r"""
## 3. The horton-part input

**What:** a small YAML file for each monomer, `horton_input.yaml`, that says how to partition the density: which
methods, on which grid, up to which rank. **Why:** as for Psi4, a file you can read and change. The keys follow
horton-part's own configuration files (`part-gen`, `part-dens`) where they overlap.

* `grid`: the molecular integration grid: atom-centred radial grids (`nrad` points) times angular grids (`preset`).
  `fine` with 150 radial points gives atomic moments converged to about $10^{-3}$ (Notebook 5, Section 2).
* `methods`: the partitionings, each giving one distributed model. MBIS and L-ISA are the defaults; ISA and GISA can
  be added. Becke is a geometric partitioning, included only as a counter-example (Notebook 1, Section 8).
* `lmax`: the highest rank of the atomic multipoles; `threshold`, `maxiter`: the convergence of the iterative methods.
* `lisa`: the pro-atom basis of L-ISA (`set2`, the default of these notebooks, from `data/lisa_bases/`; or horton-part's
  `gauss` and `slater`).

Change `HORTON` in the settings cell, or edit the file; the same rules apply as for the Psi4 input.
"""),
code(r"""
for label, monomer in monomers.items():
    text = wf.horton_input_text(monomer, HORTON)
    written = wf.write_input(monomer.path("horton_input"), text, overwrite=OVERWRITE_INPUTS)
    status = "written" if written else "kept (it was edited by hand)"
    print(f"===== monomer {label}: {shown(monomer.path('horton_input'))}  [{status}] =====")
    print(monomer.path("horton_input").read_text())
"""),
md(r"""
## 4. Running Psi4

**What:** run each monomer's input with the `psi4` program, `psi4 -n <threads> ../input/psi4_input.dat
psi4_output.dat`, in the monomer's `output/` folder, exactly as you would at the command line, so that everything Psi4
writes lands in `output/`. **Why:** this makes the density (the fchk file) and the
total multipoles. With the aug-cc-pVTZ basis this takes a few minutes for water and longer for larger molecules; the
results are kept, and the step is skipped next time unless `RERUN = True`.

Without Psi4 (or with `RUN_PSI4 = False`), `use_stored_psi4_results` copies the stored fchk file and the stored Psi4
moments of the molecule from `data/precomputed`, if they exist. The output of a real run, `psi4_output.dat`, is worth a
look: it has the SCF iterations, the GRAC shift and the multipoles in Psi4's own units.
"""),
code(r"""
import time

def psi4_done(monomer):
    # are the results of step 4 already in the folder?
    return monomer.path("fchk").exists() and monomer.path("psi4_results").exists()

use_psi4 = RUN_PSI4 is True or (RUN_PSI4 == "auto" and wf.psi4_executable() is not None)
for label, monomer in monomers.items():
    if psi4_done(monomer) and not RERUN:
        print(f"monomer {label}: results found, not recomputed (RERUN = True recomputes)")
    elif use_psi4:
        print(f"monomer {label}: running Psi4 ...", flush=True)
        seconds = wf.run_psi4(monomer.path("psi4_input"), monomer.path("psi4_output"), threads=PSI4.threads)
        print(f"monomer {label}: Psi4 finished in {seconds:.0f} s")
    elif wf.use_stored_psi4_results(monomer, PSI4.basis):
        print(f"monomer {label}: Psi4 not run; using the stored results for {monomer.name} ({PSI4.basis})")
    else:
        raise RuntimeError(f"monomer {label}: Psi4 is not available and no stored results exist for {monomer.name}")

    results = json.loads(monomer.path("psi4_results").read_text())
    grac = results.get("grac") or {}
    energy = results.get("energy")
    print(f"   E = {energy if energy is None else f'{energy:.8f} hartree'};  GRAC shift = "
          f"{grac.get('shift', float('nan')):.5f} hartree"
          + (f"  (IP {grac['IP']:.5f}, eps_HOMO {grac['eps_HOMO']:.5f})" if "IP" in grac else ""))
"""),
md(r"""
## 5. Running horton-part

**What:** for each monomer, read `horton_input.yaml`, build the integration grid once, compute the density on it from
the fchk file, and partition it with each method. The distributed multipoles are written to `<method>.json` (the
format of `dmtools`) and `<method>.mom` (the GDMA/ORIENT punch format, readable by other programs). **Why:** this is
the distributed model, the subject of the whole tutorial. For water each method takes a few seconds.

The table lists the atomic charges, the number of iterations and the time of each partitioning. The charges add up to
the molecule's charge to within the integration error of the grid, about $10^{-4}\,e$.
"""),
code(r"""
rows = []
for label, monomer in monomers.items():
    methods = wf.read_horton_input(monomer)["methods"]
    if all(monomer.path(m).exists() for m in methods) and not RERUN:
        models = wf.load_models(monomer, methods)
        print(f"monomer {label}: results found, not recomputed")
    else:
        models = wf.run_horton_part(monomer)                       # writes <method>.json and <method>.mom
    for method in methods:
        model = models[method]
        rows.append({"monomer": label, "method": method, "iterations": model.meta.get("niter"),
                     "time / s": round(model.meta.get("time_s", float("nan")), 1),
                     "sum of charges": f"{model.Q[:, 0].sum():+.1e}",
                     **{f"q({site})": round(q, 4) for site, q in zip(model.labels, model.Q[:, 0])}})
display(pd.DataFrame(rows).set_index(["monomer", "method"]))
"""),
md(r"""
## 6. The total and the distributed multipoles

**What:** first the total (single-centre) moments of each monomer about its centre of mass, converted from Psi4's
Cartesian moments to Stone's spherical moments $Q_{l\kappa}$ (Notebook 1, Section 4); then the distributed moments of
each method, site by site. **Why:** these are the results of part 1; Notebook 7b tests them.

The individual components $Q_{l\kappa}$ depend on the orientation of the molecule; the **magnitudes**
$|Q_l| = \bigl(\sum_\kappa Q_{l\kappa}^2\bigr)^{1/2}$ do not, so they are the numbers to compare between molecules,
sites and methods.
"""),
code(r"""
LMAX_SHOWN = HORTON.lmax          # highest rank shown in the tables

total = {label: wf.total_moments(monomer, lmax=LMAX_SHOWN) for label, monomer in monomers.items()}
models = {label: wf.load_models(monomer, HORTON.methods) for label, monomer in monomers.items()}

for label, monomer in monomers.items():
    t = total[label]
    dipole = np.linalg.norm(t.Q[0, 1:4])
    print(f"===== monomer {label} ({monomer.name}): total moments about the centre of mass "
          f"(|mu| = {dipole:.4f} e a0 = {dipole * EA0_TO_DEBYE:.3f} D) =====")
    print(t.table(LMAX_SHOWN))
    for method, model in models[label].items():
        if method == "total":
            continue
        print(f"\n----- monomer {label}: {method.upper()} distributed moments (e a0^l) -----")
        print(model.table(LMAX_SHOWN))
"""),
md(r"""
**The magnitudes.** **What:** $|Q_l|$ of every site for each method, next to those of the single-centre model, as a
table and as bar charts (one panel per monomer, logarithmic scale). **Why:** this is the clearest summary of a
distributed model. The atomic moments stay small, or even fall, with rank. The single-centre moments grow with rank,
because they describe the whole molecule from one point. That growth is the reason the single-centre expansion
converges slowly or not at all near the molecule (Notebooks 2 and 3).
"""),
code(r"""
rows = []
for label in monomers:
    for method, model in models[label].items():
        for site, magnitudes in zip(model.labels, wf.multipole_magnitudes(model, LMAX_SHOWN)):
            rows.append({"monomer": label, "model": method, "site": site,
                         **{f"|Q_{l}|": magnitudes[l] for l in range(LMAX_SHOWN + 1)}})
magnitudes_table = pd.DataFrame(rows).set_index(["monomer", "model", "site"])
display(magnitudes_table.round(4))

fig, axes = plt.subplots(1, len(monomers), figsize=(6.5 * len(monomers), 3.8), sharey=True, squeeze=False)
for ax, label in zip(axes[0], monomers):
    bars = [(f"{method} {site}", mags) for method, model in models[label].items() if method != "total"
            for site, mags in zip(model.labels, wf.multipole_magnitudes(model, LMAX_SHOWN))]
    bars.append(("single centre", wf.multipole_magnitudes(total[label], LMAX_SHOWN)[0]))
    width = 0.85 / len(bars)
    for k, (name, mags) in enumerate(bars):
        hatch = "//" if name == "single centre" else None
        ax.bar(np.arange(LMAX_SHOWN + 1) + (k - (len(bars) - 1) / 2) * width, mags, width, label=name, hatch=hatch,
               color="0.75" if hatch else None, edgecolor="0.3" if hatch else None)
    ax.set(yscale="log", xlabel="rank l", title=f"monomer {label}: {monomers[label].name}")
    ax.set_xticks(range(LMAX_SHOWN + 1))
axes[0, 0].set_ylabel(r"$|Q_l|$ / $e\,a_0^l$"); axes[0, -1].legend(fontsize=7, ncol=2)
plt.tight_layout(); plt.show()
"""),
md(r"""
**A check: the sum rule.** **What:** the distributed moments of each method, moved to the centre of mass and added
up (`model.total(origin)`, Notebook 1, Section 8), compared with Psi4's total moments. **Why:** every partitioning
must give back the moments of the whole molecule. The differences are errors of the integration grid: for water
$10^{-5}$–$10^{-4}$ in atomic units at every rank, far below anything that matters for the potential.
"""),
code(r"""
rows = []
for label, monomer in monomers.items():
    reference = total[label]
    origin = reference.positions[0]                              # the centre of mass
    for method, model in models[label].items():
        if method == "total":
            continue
        summed = model.total(origin, LMAX_SHOWN).Q[0]
        rows.append({"monomer": label, "method": method,
                     **{f"max |dQ_{l}|": np.abs(summed[l * l:(l + 1) ** 2] - reference.Q[0, l * l:(l + 1) ** 2]).max()
                        for l in range(LMAX_SHOWN + 1)}})
display(pd.DataFrame(rows).set_index(["monomer", "method"]).map(lambda x: f"{x:.1e}"))
"""),
md(r"""
## 6b. The data record

**What:** for each molecule, collect the important results into one JSON file, `<name>_record.json`, in the
molecule's folder (`write_molecule_record`), and print a summary of it. **Why:** the files in `output/` are what you need
to rerun or check a calculation; the record is what you need to *use* it: in Notebook 7b, in a script, in a table of
many molecules, or in another program. It holds:

| section | contents |
|---|---|
| `molecule` | name, label, formula, charge, multiplicity, number of electrons |
| `structure` | symbols, site labels, coordinates (Å and bohr), centre of mass |
| `wavefunction` | program, functional, basis set, energy, the GRAC data (IP, $\varepsilon_{\rm HOMO}$, shift), number of basis functions, HOMO and LUMO energies, the fchk file |
| `code_versions` | Python, numpy, scipy, dmtools (and its git commit), Psi4, horton-part, qc-iodata, qc-grid, qc-gbasis |
| `aim` | for each method: the settings, iterations, convergence, the Kullback–Leibler divergence at convergence, and per atom the charge, population, tail exponent $\zeta_a$ and local ionisation energy $I_a$ |
| `multipoles` | the single-centre moments with their centre, and the distributed moments of each method (positions and $Q_{l\kappa}$ of every site), with the component labels and units |

**Two AIM quantities, briefly.**

* The **Kullback–Leibler divergence** $\sum_a \int \rho_a \ln(\rho_a / \rho^0_a)$ measures how far the atoms in the
  molecule are from their pro-atoms. Stockholder methods minimise it, each within the pro-atoms it allows, so its value
  at convergence says how well a method's pro-atom shapes can match the atoms (smaller is closer).
* Far from an atom its density decays as $e^{-2\sqrt{2I}\,r}$, with $I$ an ionisation energy (atomic units). Fitting
  $e^{-\zeta_a r}$ to the tail of each pro-atom therefore defines a **local ionisation energy**,
  $I_a = \zeta_a^2/8$. The fit is made over the densities where molecules overlap (`TAIL_WINDOW`, default
  $10^{-3}$–$10^{-5}$ a.u.), not in the far asymptotic tail, so $I_a$ describes the atom where it matters for
  penetration (Notebook 7b, step 9). It depends on the window (Notebook 6), and the record keeps the window with it.
"""),
code(r"""
from dmtools import records

TAIL_WINDOW = (1e-3, 1e-5)       # density range (a.u.) of the tail fits behind the local ionisation energies

record_files = {}
for label, monomer in monomers.items():
    record_files[label] = wf.write_molecule_record(monomer, HORTON.methods, TAIL_WINDOW,
                                                   notes=f"system {SYSTEM}, monomer {label}")
    print(f"written {shown(record_files[label])}")
    print(records.record_summary(records.read_record(record_files[label])), "\n")
"""),
md(r"""
**Reading a record.** **What:** read the record of the first molecule back, show its sections as tables, and rebuild
the structure and the multipole models from it alone. **Why:** a record is only useful if it can be read: this is how
a script, or Notebook 7b, gets at the results without touching the rest of the folder. The rebuilt models are compared
with the ones made above; the difference should be zero.
"""),
code(r"""
first = next(iter(monomers))
record = records.read_record(record_files[first])             # a plain dictionary, checked against the schema
print("sections:", list(record))
print("code versions:", {k: v for k, v in record["code_versions"].items() if v is not None})

wavefunction = {k: v for k, v in record["wavefunction"].items() if k != "grac"}
display(pd.DataFrame([wavefunction]).T.rename(columns={0: "wavefunction"}))

rows = [{"method": method, **{k: v for k, v in site.items() if k != "tail_fit_range_bohr"},
         "iterations": aim["iterations"], "KL divergence": aim["kl_divergence"]}
        for method, aim in record["aim"].items() for site in aim["sites"]]
display(pd.DataFrame(rows).set_index(["method", "label"]).round(4))

geometry = records.record_geometry(record)                     # Geometry (bohr)
rebuilt = records.record_models(record)                        # {"total": ..., "mbis": ..., ...}
original = wf.load_models(monomers[first], HORTON.methods)
for name, model in rebuilt.items():
    print(f"{name:6s}: {model.nsite} site(s), lmax {model.lmax}; largest difference from the files above: "
          f"{np.abs(model.Q - original[name].Q).max():.1e}")
"""),
md(r"""
**What to look for.** The local ionisation energies are atomic properties, not the molecule's ionisation energy
(12.6 eV for water). They are larger, because over the window the density falls faster than its asymptotic rate
$2\sqrt{2I}$: the far tail, set by the most loosely bound electron, takes over only further out (Notebook 5,
Section 9). They also differ between methods, because each method gives the atoms differently shaped tails. MBIS tails are single exponentials, so for MBIS $\zeta_a$ is the outermost
MBIS exponent; L-ISA tails bend, and their $\zeta_a$ depends more on the window.

## Summary, and the files for part 2

**What:** the container directory as it now stands. **Why:** everything Notebook 7b needs is in it, and nothing is
anywhere else.
"""),
code(r"""
print(wf.directory_tree(CONTAINER / SYSTEM))
"""),
md(r"""
Notebook 7b reads these files (set `CONTAINER` and `SYSTEM` there to the same values). It computes the exact potential
on isodensity surfaces, measures the errors of the models there, builds a penetration model from the pro-atom density
tails, and compares the interaction energies with SAPT(DFT).

To run the workflow for your own molecule, change the settings cell (a container, a name, an XYZ file) and rerun the
notebook. The same steps as a script:

```python
from dmtools import workflow as wf
container = "/path/to/my/calculations"
monomers = wf.setup_monomers("my_system", {"A": "my_molecule.xyz"}, work_root=container)
for m in monomers.values():
    wf.write_input(m.path("psi4_input"), wf.psi4_input_text(m, wf.Psi4Settings()))
    wf.write_input(m.path("horton_input"), wf.horton_input_text(m, wf.HortonSettings()))
    wf.run_psi4(m.path("psi4_input"), m.path("psi4_output"))
    wf.total_moments(m)
    wf.run_horton_part(m)
    wf.write_molecule_record(m)
```
"""),
]

write(HERE.parent / "4_workflow" / "07a_workflow_data_generation.ipynb", cells)
