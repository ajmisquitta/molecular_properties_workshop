"""Build notebooks/04_workflows_with_dmtools.ipynb.  Run: python notebooks/_build/build_nb04.py

Notebook 4 opens up the support code (dmtools) so that students can build their own workflows.
Conventions as in the other build scripts: every code cell is preceded by a short "what and why" note;
"Your turn" cells ask students to write or change code; hints sit directly below each exercise;
solutions and references are at the end, and references carry an invisible <!-- CHECK-REF --> tag.
"""

from pathlib import Path

from nbtools import code, hint, md, solution, write

HERE = Path(__file__).resolve().parent
cells = []

# =============================================================================
cells += [md(r"""
# Notebook 4: Building your own workflows with `dmtools`

In Notebooks 1–3 the support code did its work in the background. This notebook opens the toolbox. By the end you
should be able to write a short script that takes molecules of your choice from XYZ files to multipole models,
potentials, interaction energies and plots, and to add a function of your own and test it.

**Plan**

1. The design in one picture
2. Multipole models from scratch, and reading and writing them
3. Transformations: moving, rotating, re-expanding
4. Physics: potentials and interaction energies
5. Geometries and scans
6. The drivers: Psi4 and horton-part in a few lines *(compute mode)*
7. Worked workflows: (a) an angular scan, (b) a new dimer from S22, (c) where would a cation sit?,
   (d) talking to Stone's programs
8. Writing your own function: charges fitted to the potential
9. Testing your code

Everything except Section 6 and workflow 7(b) runs from the stored data in the repository. Stone's notation is used
throughout [1]: real, Racah-normalised solid harmonics, components ordered $00, 10, 11c, 11s, 20, \dots$, and atomic
units (bohr, hartree, $e\,a_0^l$).
"""),
md(r"""
### Set-up

**What:** imports, and the folders for stored data and for your own output. **Why:** as in the other notebooks,
stored results are read-only; anything you write goes to `data/moments/`, which git ignores.
"""),
code(r"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

ROOT = Path.cwd().resolve()                      # find the repository root
while not (ROOT / "pyproject.toml").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent

import dmtools
from dmtools import harmonics as h
from dmtools.geometry import Geometry, contact_pair, dimer_psi4_string, nuclear_repulsion, scan_shift
from dmtools.interaction import (T_matrix, interaction_by_rank, interaction_by_site_pair, interaction_energy,
                                 point_charge_energy)
from dmtools.io_formats import from_json, read_punch, to_json, write_punch
from dmtools.moments import SiteMultipoles, rank_magnitudes, shift
from dmtools.potential import multipole_potential, point_charge_potential
from dmtools.references import basis_code, load_sapt, stored_basis
from dmtools.units import BOHR_TO_ANGSTROM, EA0_TO_DEBYE, HARTREE_TO_KJMOL as KJ

BASIS = stored_basis(ROOT)                        # aug-cc-pvtz if stored, else aug-cc-pvdz
CODE = basis_code(BASIS)                         # e.g. "avtz", used in the stored file names
STORED = ROOT / "data/precomputed"               # stored monomer results (read-only)
REF = ROOT / "data/reference"                    # stored SAPT(DFT) scans (read-only)
MINE = ROOT / "data/moments"                     # your own output
MINE.mkdir(parents=True, exist_ok=True)

def _have(*mods):
    try:
        for m in mods:
            __import__(m)
        return True
    except ImportError:
        return False

COMPUTE = _have("psi4", "horton_part")           # can Section 6 and workflow 7(b) run here?
print(f"dmtools from {Path(dmtools.__file__).parent.relative_to(ROOT)};  Psi4 + horton-part available: {COMPUTE}")
""")]

# =============================================================================
cells += [md(r"""
## 1. The design in one picture

`dmtools` is built in layers. Each module uses only the ones below it, so you can use any layer on its own.

| Layer | Modules | What they do |
|---|---|---|
| drivers | `psi4_driver`, `horton_driver` | run Psi4 and horton-part, return `SiteMultipoles` (import explicitly) |
| data | `geometry`, `io_formats`, `references`, `units` | molecules and scans, file formats, stored reference data, constants |
| physics | `potential`, `interaction` | potential and interaction energy of multipole models |
| models | `moments` | **`SiteMultipoles`**: the multipole model, with shift, rotation and totals |
| maths | `harmonics` | solid harmonics in Stone's convention |

One object ties everything together. A `SiteMultipoles` is a list of sites, each with a position and a vector of
multipole moments:

| attribute | meaning |
|---|---|
| `labels` | site names, e.g. `["O1", "H1", "H2"]` |
| `positions` | array `(nsite, 3)`, bohr |
| `Q` | array `(nsite, (lmax+1)**2)`: the moments of each site, in Stone's order |
| `lmax` | highest rank stored |
| `meta` | a dictionary of provenance (method, basis, …) that travels with the model |

A single-centre model is just a `SiteMultipoles` with one site. Everything in Notebooks 1–3 was done with these
objects and a handful of functions.

**Finding your way.** Every function has a docstring: `help(interaction_energy)` or, in Jupyter,
`interaction_energy?`. The design, the conventions and the algorithms are described in `docs/code_guide.md`.

**What the next cell does:** print the component labels up to rank 2, and the docstring of one function.
**Why:** the labels tell you where each component lives in `Q`; reading docstrings is the habit to get into.
"""),
code(r"""
print("components up to rank 2:", h.labels(2))
print("index of '21s':", h.index(2, 1, "s"), "   number of components up to rank 4:", h.ncomp(4))
help(interaction_energy)
""")]

# =============================================================================
cells += [md(r"""
## 2. Multipole models from scratch

### A point-charge water model

**What:** build the TIP3P water model [2] by hand (O–H 0.9572 Å, H–O–H 104.52°, $q_{\rm O} = -0.834\,e$,
$q_{\rm H} = +0.417\,e$) as a `SiteMultipoles`, and print it. **Why:** point charges are the simplest multipole
model, and building one shows exactly what the object holds. Simulation force fields are made of such models.
"""),
code(r"""
r_OH, hoh = 0.9572 / BOHR_TO_ANGSTROM, np.radians(104.52)
pos = np.array([[0.0, 0.0, 0.0],                                         # O at the origin, molecule in the xz plane
                [ r_OH * np.sin(hoh / 2), 0.0, r_OH * np.cos(hoh / 2)],  # H1
                [-r_OH * np.sin(hoh / 2), 0.0, r_OH * np.cos(hoh / 2)]]) # H2
tip3p = SiteMultipoles.from_point_charges([-0.834, 0.417, 0.417], pos, lmax=4, labels=["O", "H1", "H2"],
                                          meta={"model": "TIP3P"})
print(tip3p.table(lmax=1))
print("total charge:", tip3p.charge)
"""),
md(r"""
**Analysis.** TIP3P is a pure point-charge model: every site has a charge and nothing else, so every component above $Q_{00}$ is
zero. The charges add up to zero, as they must for a neutral molecule.
"""),
md(r"""
**What:** the single-centre moments of TIP3P about its centre of mass, and its dipole moment in debye.
**Why:** `total` is the shift-and-sum of Notebook 1; even a charges-only model has a dipole, quadrupole, …
about any other point. Compare with the dipole of our PBE0 water, 1.86 D (the experimental gas-phase value is 1.85 D).
TIP3P was fitted to the liquid, where the dipole is enhanced by polarisation.
"""),
code(r"""
masses = np.array([15.9949, 1.00783, 1.00783])
com = (masses[:, None] * pos).sum(axis=0) / masses.sum()
t = tip3p.total(com, lmax=2)
print(f"TIP3P dipole: {np.linalg.norm(t.Q[0, 1:4]) * EA0_TO_DEBYE:.3f} D")
print(t.table())
"""),
md(r"""
**Analysis.** A set of point charges has non-zero molecular moments at every rank: charges at different positions make a dipole
(2.35 D) and a quadrupole. TIP3P's dipole is 26 % larger than that of an isolated water molecule (1.86 D, Notebook 1),
because it was fitted to liquid water, where every molecule is polarised by its neighbours. It is an *effective* model:
right for the liquid on average, wrong for any one molecule in the gas phase.
"""),
md(r"""
> **Exercise 2.1 (Your turn).** Build a model with a single site at the origin carrying only a dipole
> $Q_{10} = \mu_z = 1\,e\,a_0$. Use `multipole_potential` to compute its potential at the points $(0, 0, z)$ and
> $(x, 0, 0)$ for a few distances, and check them against the formula $V = \mu\cos\theta / r^2$.
"""),
code(r"""
# Your turn (Exercise 2.1)
"""),
hint(r"""
Start from `Q = np.zeros((1, h.ncomp(1)))`, set `Q[0, h.index(1, 0)] = 1.0`, and build
`SiteMultipoles(["d"], np.zeros((1, 3)), Q, 1)`. On the $z$ axis $\cos\theta = 1$; on the $x$ axis it is 0.
"""),
hint(r"""
The potential of a point dipole is anisotropic: largest along its axis, zero in the plane perpendicular to it, and
falling off as $1/r^2$. Every rank-$l$ term has the same structure, an angular pattern times $r^{-(l+1)}$.
""", label="Analysis (open after you have tried the exercise)")]

cells += [md(r"""
### Reading and writing

**What:** save a model as JSON (the `dmtools` format, which keeps `meta`) and in the GDMA/ORIENT punch format, and
read a GDMA file computed by Stone's program GDMA [3] (`data/examples/h2o_gdma_Z4_L5.mom`).
**Why:** your results should outlive the notebook, and other programs read and write the punch format. The JSON
format is plain text: open it in an editor and look.
"""),
code(r"""
to_json(tip3p, MINE / "tip3p.json")
write_punch(tip3p, MINE / "tip3p.mom", title="TIP3P water", comments=["built in Notebook 4"])
print((MINE / "tip3p.mom").read_text())
back = from_json(MINE / "tip3p.json")
print("round trip exact:", np.array_equal(back.Q, tip3p.Q), "  meta:", back.meta)

gdma = read_punch(ROOT / "data/examples/h2o_gdma_Z4_L5.mom")
print(f"\nGDMA file: sites {gdma.labels}, lmax = {gdma.lmax}; O charge {gdma.moment(0, '00'):+.4f}, "
      f"O Q20 {gdma.moment(0, '20'):+.4f} e a0^2")
"""),
md(r"""
**Analysis.** The same model in two formats. The JSON file (dmtools) keeps everything, including the metadata. The punch format of
GDMA and ORIENT lists each site with its rank and then its moments, rank by rank: the charge, then the dipole in the
order $z, x, y$, and so on. Writing files that other programs can read is how a model leaves this tutorial.
""")]

# =============================================================================
cells += [md(r"""
## 3. Transformations

The stored MBIS model of water molecule A of the S22 water dimer, and its Psi4 total moments, are our test object.

| method | what it does |
|---|---|
| `model.total(origin, lmax)` | single-centre model about `origin` (shift every site there and add) |
| `shift(Q, d, lmax)` | moments of one site re-expressed about a point displaced by $-\mathbf d$ (exact, Stone's formula) |
| `model.translate(d)` | rigid translation: positions move, moments unchanged |
| `model.rotate(R, center)` | rigid rotation: positions *and* moments rotate |
| `model.truncate(L)`, `model.extend(L)` | drop ranks above $L$, or pad with zeros up to $L$ |
| `rank_magnitudes(Q)` | $|Q_l| = \sqrt{\sum_\kappa Q_{l\kappa}^2}$ for each rank: rotation invariants |

**What:** reproduce the sum rule of Notebook 1 in two lines, then rotate the model and watch which numbers change.
**Why:** rotations and translations are how molecules are placed and moved in every workflow below.
"""),
code(r"""
wA = from_json(STORED / f"h2o_A_s22_2_{CODE}_mbis.json")
wA_tot = from_json(STORED / f"h2o_A_s22_2_{CODE}_total.json")         # Psi4 moments about the COM
com_A = wA_tot.positions[0]
err = np.abs(wA.total(com_A, 4).Q[0] - wA_tot.Q[0]).max()
print(f"sum rule: max |sum of MBIS sites - Psi4| = {err:.1e}")

def axis_angle(axis, angle):
    # Rotation matrix for a rotation by `angle` (radians) about `axis` (Rodrigues' formula).
    a = np.asarray(axis, dtype=float); a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K

Rz = axis_angle([0, 0, 1], np.radians(90))
wA_rot = wA.rotate(Rz, center=com_A)
print("\nO site, rank 1 and 2 components, before and after a 90 degree rotation about z:")
print("  before:", np.round(wA.Q[0, 1:9], 4))
print("  after: ", np.round(wA_rot.Q[0, 1:9], 4))
print("|Q_l| before:", np.round(rank_magnitudes(wA.Q[0]), 4))
print("|Q_l| after: ", np.round(rank_magnitudes(wA_rot.Q[0]), 4))
"""),
md(r"""
**Analysis.** The components change, the rank magnitudes do not: the components describe the molecule *in a frame*, the
magnitudes describe the molecule. A dipole that "changed" on rotation has only turned.

> **Exercise 3.1.** The total charge of a model does not depend on the origin, and for a neutral molecule nor
> does the dipole. Check both numerically for `wA` with a few random origins. Then show that the quadrupole *does*
> depend on the origin, and explain why from the shift formula.
"""),
code(r"""
# Your turn (Exercise 3.1)
"""),
hint(r"""
`wA.total(com_A + d, 2)` for a few random vectors `d = np.random.normal(size=3)`. The shift formula for rank 2 contains
products of the displacement with the rank-1 moments: they vanish only if the dipole vanishes.
"""),
hint(r"""
Only the first non-vanishing moment is independent of the origin. For a neutral polar molecule that is the dipole, so
quoting water's quadrupole without its origin is meaningless.
""", label="Analysis (open after you have tried the exercise)")]

# =============================================================================
cells += [md(r"""
## 4. Physics: potentials and interaction energies

| function | returns |
|---|---|
| `multipole_potential(model, points, lmax, by_rank, by_site)` | $V(\mathbf r) = \sum_a \sum_{l\kappa} Q^a_{l\kappa} I_{l\kappa}(\mathbf r - \mathbf a)$ at each point; optionally split by rank or by site |
| `interaction_energy(A, B, lmax, truncation, L)` | $U_{AB} = \sum_{a,b} \sum Q^a_{l_1\kappa_1} T^{ab}_{l_1\kappa_1, l_2\kappa_2} Q^b_{l_2\kappa_2}$ |
| `interaction_by_rank(A, B)` | the same, split into blocks $(l_1, l_2)$ |
| `interaction_by_site_pair(A, B)` | the same, split into site pairs $(a, b)$ |
| `T_matrix(R, l1max, l2max)` | the interaction functions $T_{l_1\kappa_1, l_2\kappa_2}$ for the vector $\mathbf R = \mathbf b - \mathbf a$ |

**What:** a check of `T_matrix` against a formula you can derive by hand: the energy of a charge $q$ at A and a dipole
$\boldsymbol\mu$ at B is $U = -q\,\boldsymbol\mu\cdot\mathbf R / R^3$ with $\mathbf R = \mathbf B - \mathbf A$.
**Why:** the sign conventions of interaction tensors are easy to get wrong. Checking one element against physics you
understand is the quickest way to trust (or distrust) a code.
"""),
code(r"""
Rvec = np.array([0.3, -0.4, 2.0])
q, mu = 1.0, np.array([0.2, 0.5, -0.7])                        # mu in Cartesian order x, y, z
T = T_matrix(Rvec, 0, 1)                                        # rows: rank 0 at A; columns: ranks 0, 1 at B
mu_stone = np.array([mu[2], mu[0], mu[1]])                       # Stone's order: 10 = z, 11c = x, 11s = y
U_T = q * T[0, 1:4] @ mu_stone
U_formula = -q * mu @ Rvec / np.linalg.norm(Rvec)**3
print(f"from T_matrix: {U_T:.10f}   from the formula: {U_formula:.10f}")
"""),
md(r"""
**Analysis.** The general interaction function and the closed-form expression agree to every printed digit. Comparing with one case
known in closed form is how this kind of code is tested (Section 9).
"""),
md(r"""
**What:** the potential of the MBIS water model along a line through O, away from the H atoms, split by rank, compared
with TIP3P placed on the same nuclei. **Why:** the by-rank split shows which atomic moments carry the potential at each
distance; it is what Notebook 2 builds on.
"""),
code(r"""
O, H1, H2 = wA.positions
u = O - 0.5 * (H1 + H2); u /= np.linalg.norm(u)                 # from the H-H midpoint through O, outwards
t_line = np.linspace(1.0, 6.0, 120) / BOHR_TO_ANGSTROM          # distance from O
pts = O + t_line[:, None] * u
V_rank = multipole_potential(wA, pts, by_rank=True)              # shape (npts, lmax+1)
tip3p_here = SiteMultipoles.from_point_charges([-0.834, 0.417, 0.417], wA.positions)
fig, ax = plt.subplots(figsize=(7.5, 4))
for l in range(wA.lmax + 1):
    ax.plot(t_line * BOHR_TO_ANGSTROM, V_rank[:, l], label=f"MBIS, rank {l} terms")
ax.plot(t_line * BOHR_TO_ANGSTROM, V_rank.sum(axis=1), "k", lw=2, label="MBIS, total")
ax.plot(t_line * BOHR_TO_ANGSTROM, multipole_potential(tip3p_here, pts), "k--", label="TIP3P charges")
ax.axhline(0, color="grey", lw=0.5)
ax.set(xlabel="distance from O along the lone-pair side of the C$_2$ axis / Å", ylabel="V / hartree $e^{-1}$")
ax.legend(fontsize=8); plt.tight_layout(); plt.show()
"""),
md(r"""
**Analysis.** On the lone-pair side of water the charges (rank 0) give a strongly negative potential, and the atomic dipoles (rank 1)
cancel a sizeable part of it, about a third at 1 Å. Ranks 2–4 matter only within about 1.5 Å. The TIP3P charges happen
to give a potential close to the MBIS charges alone, more negative than the full MBIS model at every distance: a
charge-only model cannot include the cancellation by the atomic dipoles, so it overestimates the potential where an H-bond
donor would approach.
"""),
md(r"""
**What:** the energy of the stored water dimer at its equilibrium geometry, split by rank and by site pair.
**Why:** these decompositions turn one number into an explanation.
"""),
code(r"""
sapt_w = load_sapt(REF / f"sapt_water_dimer_{CODE}.json")
i_eq = list(sapt_w["R_factor"]).index(1.0)
wB = from_json(STORED / f"h2o_B_s22_2_{CODE}_mbis.json").translate(sapt_w["shift_bohr"][i_eq])  # B at the S22 geometry
print(f"U(MBIS, L = 4) = {interaction_energy(wA, wB) * KJ:.2f} kJ/mol;  SAPT(DFT) E1elst = {sapt_w['elst1'][i_eq] * KJ:.2f}")
E_rank = interaction_by_rank(wA, wB) * KJ
print("by rank (rows l1 of A, columns l2 of B), kJ/mol:\n", np.round(E_rank, 2))
P = interaction_by_site_pair(wA, wB) * KJ
print("by site pair, kJ/mol:  B sites", wB.labels)
for a, row in zip(wA.labels, P):
    print(f"   A {a:3s}", np.round(row, 2))
"""),
md(r"""
**Analysis.** By rank, the charge–charge term ($-29.6$ kJ/mol) dominates. It is corrected by the charge–dipole terms ($+6.1$ and $+3.4$)
and smaller higher terms, and the sum is $-25.7$ kJ/mol. By site pair, large terms of both signs cancel: $+367$ kJ/mol
between the oxygens against about $-150$ to $-270$ between O and H. The difference from SAPT(DFT) ($-33.8$), about
8 kJ/mol, is not in any of these terms: it is penetration (Notebook 3).
""")]

# =============================================================================
cells += [md(r"""
## 5. Geometries and scans

`Geometry` holds a molecule (symbols, coordinates in bohr, charge, multiplicity) and knows its masses, centre of mass,
and how to write itself for Psi4. `scan_shift` produces the rigid translations of monomer B used for the S22×5
scans [4, 5]: by default along the closest intermolecular contact, scaled by the factor $f$.

The S22 set [4] is in `data/xyz/s22/`, with an index of names, types and reference energies in `index.json`.

**What:** list the S22 set, load one dimer (methane, a dispersion-bound case), and generate the scan geometries.
**Why:** this is the first step of every new dimer study (workflow 7(b)).
"""),
code(r"""
import json
s22 = json.loads((ROOT / "data/xyz/s22/index.json").read_text())
for e in s22:
    print(f"{e['n']:2d}  {e['name']:42s} {e['type']:5s}  E_int(S22B) = {e['E_int_S22B_kJmol']:7.2f} kJ/mol")

stem = "s22_08_methane_dimer"
mA = Geometry.from_xyz(ROOT / f"data/xyz/s22/{stem}_A.xyz")
mB = Geometry.from_xyz(ROOT / f"data/xyz/s22/{stem}_B.xyz")
i, j, d0 = contact_pair(mA, mB)
print(f"\n{stem}: closest contact atom {i} of A ... atom {j} of B, {d0 * BOHR_TO_ANGSTROM:.3f} Å")
for f in (0.9, 1.0, 1.5, 2.0):
    sh, info = scan_shift(mA, mB, f)
    Bf = mB.translate(sh)
    print(f"f = {f:3.1f}: COM-COM {np.linalg.norm(Bf.center_of_mass() - mA.center_of_mass()) * BOHR_TO_ANGSTROM:.3f} Å, "
          f"nuclear repulsion {nuclear_repulsion(mA, Bf):.4f} E_h")
print("\nPsi4 input for the dimer at f = 1 (first lines):")
print("\n".join(dimer_psi4_string(mA, mB).splitlines()[:8]))
"""),
md(r"""
**Analysis.** The S22 set covers hydrogen-bonded (HB), dispersion-dominated (DD) and mixed (MX) complexes, from $-2.2$ kJ/mol (methane
dimer) to $-86$ kJ/mol (uracil dimer). For the methane dimer the scale factor $f$ multiplies the closest intermolecular
contact (3.16 Å at $f = 1$), not the distance between the centres of mass. That is why the COM–COM distance goes from
3.72 to 6.79 Å, not to 7.44 Å, between $f = 1$ and 2. The dimer block for Psi4 lists both monomers, separated by `--`,
in the fixed frame.
""")]

# =============================================================================
cells += [md(r"""
## 6. The drivers: Psi4 and horton-part in a few lines *(compute mode)*

Notebook 1 ran Psi4 and horton-part step by step. Here is the same pipeline as one function, built from the
drivers. Read it as a recipe: each line is one step of Notebook 1.

| step | call |
|---|---|
| asymptotic correction | `psi4_driver.grac_shift(geom, functional, basis)` → `{"shift", "IP", "eps_HOMO"}` |
| SCF | `psi4_driver.run_scf(geom, functional, basis, grac_shift=...)` → `(energy, wfn)` |
| total moments | `psi4_driver.total_moments(wfn, geom, "COM", lmax)` |
| density to horton-part | `psi4_driver.write_fchk(wfn, path)`, then `horton_driver.load_density(fchk, preset, nrad)` |
| partitioning | `horton_driver.partition(dens, method, lmax)` → `(model, part)` |

The command-line scripts in `scripts/` (`run_monomer.py`, `partition_fchk.py`, `run_sapt_scan.py`) are longer
versions of the same recipe, with checks and logging: use them for production runs.

**What:** define `monomer_moments`, which returns the stored result when there is one and computes it otherwise.
**Why:** a workflow that reuses stored results is fast to rerun, and the same code works with or without Psi4.
"""),
code(r"""
def monomer_moments(xyz, method="mbis", basis=None, functional="pbe0", lmax=4, grid="fine", nrad=150):
    # Distributed multipoles of the molecule in `xyz`: stored if available, else computed (needs Psi4 + horton-part).
    # Returns (distributed model, total model).
    geom = Geometry.from_xyz(xyz)
    basis = basis or BASIS                                               # the notebook default
    tag = f"{geom.name}_{basis_code(basis)}"                              # e.g. h2o_A_s22_2_avtz
    for folder in (STORED, MINE):
        fd, ft = folder / f"{tag}_{method}.json", folder / f"{tag}_total.json"
        if fd.exists() and ft.exists():
            return from_json(fd), from_json(ft)
    if not COMPUTE:
        raise RuntimeError(f"no stored moments for {tag}, and Psi4/horton-part are not available")
    from dmtools import horton_driver as hd
    from dmtools import psi4_driver as pd
    pd.setup(memory="4 GB", output_file=str(MINE / f"{tag}_psi4.out"))
    shift = pd.grac_shift(geom, functional, basis)["shift"]                 # 1. GRAC shift (two extra SCFs)
    energy, wfn = pd.run_scf(geom, functional, basis, grac_shift=shift)    # 2. the SCF
    total = pd.total_moments(wfn, geom, "COM", lmax=lmax)                  # 3. molecular moments
    fchk = pd.write_fchk(wfn, MINE / f"{tag}.fchk")                        # 4. density -> horton-part
    dens = hd.load_density(fchk, preset=grid, nrad=nrad)
    model, _ = hd.partition(dens, method, lmax=lmax)                       # 5. partitioning
    for m in (model, total):
        m.meta.update({"functional": functional, "basis": basis, "grac_shift": shift})
    to_json(model, MINE / f"{tag}_{method}.json"); to_json(total, MINE / f"{tag}_total.json")
    return model, total

dA, tA = monomer_moments(ROOT / "data/xyz/h2o_A_s22_2.xyz")              # stored: returns at once
print(dA.labels, dA.meta.get("method"), dA.meta.get("basis"))
""")]

# =============================================================================
cells += [md(r"""
## 7. Worked workflows

### (a) An angular scan: how directional is the hydrogen bond?

**The question.** In the water dimer, molecule B accepts a hydrogen bond from A. Turn B about the O···O axis (the
H-bond direction) and its hydrogen atoms swing around that axis. How much does the electrostatic energy change, and do
simple models get it right?

**What:** rotate B about the axis through its centre of mass parallel to the O···O vector, in steps of 15°, and
compute the energy with five models: MBIS and L-ISA to rank 4, MBIS charges only, TIP3P charges, and the
single-centre Psi4 moments to rank 4. We do this at $f = 1.3$, where penetration is small (Notebook 3).
**Why:** this is new science from stored data, and it shows the anisotropy that charges-only models miss.
"""),
code(r"""
F_SCAN = 1.3
i = list(sapt_w["R_factor"]).index(F_SCAN)
sh = sapt_w["shift_bohr"][i]
A_dm, B_dm = wA, from_json(STORED / f"h2o_B_s22_2_{CODE}_mbis.json").translate(sh)
A_sc, B_sc = wA_tot, from_json(STORED / f"h2o_B_s22_2_{CODE}_total.json").translate(sh)
A_li, B_li = (from_json(STORED / f"h2o_{x}_s22_2_{CODE}_lisa.json") for x in "AB")
B_li = B_li.translate(sh)
A_q3, B_q3 = (SiteMultipoles.from_point_charges([-0.834, 0.417, 0.417], m.positions) for m in (A_dm, B_dm))
com_B = B_sc.positions[0]                                   # the single-centre site sits at B's COM
axis = B_dm.positions[0] - A_dm.positions[0]                # the O...O direction

angles = np.arange(0, 361, 15)
curves = {"MBIS, L = 4": [], "L-ISA, L = 4": [], "MBIS charges": [], "TIP3P charges": [], "single centre, L = 4": []}
for ang in angles:
    R = axis_angle(axis, np.radians(ang))
    curves["MBIS, L = 4"].append(interaction_energy(A_dm, B_dm.rotate(R, com_B)))
    curves["L-ISA, L = 4"].append(interaction_energy(A_li, B_li.rotate(R, com_B)))
    curves["MBIS charges"].append(interaction_energy(A_dm, B_dm.rotate(R, com_B), lmax=0))
    curves["TIP3P charges"].append(interaction_energy(A_q3, B_q3.rotate(R, com_B), lmax=0))
    curves["single centre, L = 4"].append(interaction_energy(A_sc, B_sc.rotate(R, com_B)))

fig, ax = plt.subplots(figsize=(7.5, 4))
for name, E in curves.items():
    E = np.array(E) * KJ
    ax.plot(angles, E, "o-" if "L = 4" in name else "s--", ms=3, label=name)
    print(f"{name:22s}: {E.min():7.2f} to {E.max():7.2f} kJ/mol  (range {E.max() - E.min():5.2f})")
ax.set(xlabel="rotation of B about the O···O axis / degrees", ylabel="$U$ / kJ mol$^{-1}$",
       title=f"water dimer, f = {F_SCAN}"); ax.set_xticks(range(0, 361, 60)); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
"""),
md(r"""
**Analysis.** Both charge models predict an angular dependence about two and a half times that of the rank-4 distributed models
(a range of 8–9 kJ/mol against 3.3 kJ/mol; MBIS and L-ISA agree with each other to within 0.05 kJ/mol). At this distance the single-centre series converges (Notebook 3,
Section 6), and it agrees with the distributed model to within about 0.6 kJ/mol at every angle: two independent
multipole descriptions agree, and the charges are the odd ones out. The atomic quadrupole of O describes its lone-pair
density, and it makes the acceptor much less sensitive to rotation about the H-bond axis than charges alone suggest.
A charge model fitted to energies at one orientation will be wrong at others.

> **Exercise 7.1 (Your turn).** Repeat the scan rotating B about the axis perpendicular to the plane of molecule A
> (here the $z$ axis). Which models now agree, and which do not? Try also $f = 1.0$ and $f = 2.0$.
"""),
code(r"""
# Your turn (Exercise 7.1)
"""),
hint(r"""
Copy the scan cell and replace `axis = B_dm.positions[0] - A_dm.positions[0]` by `axis = [0, 0, 1]` (molecule A lies in
the $xy$ plane). Large rotations about this axis can bring the molecules into contact: watch for unphysical values
and compare with the distance between the closest atoms.
"""),
hint(r"""
How directional the hydrogen bond looks depends on the axis of rotation and on the model. Charge-only models exaggerate
the in-plane dependence and can get the shape of the curve wrong out of plane. Far away, all models with the right
molecular dipole agree.
""", label="Analysis (open after you have tried the exercise)")]

cells += [md(r"""
### (b) A new dimer from the S22 set

**The question.** What do distributed multipoles predict for a dimer we have not studied, along its S22×5 scan?

**What:** a function `dimer_curve` that takes an S22 stem, gets the monomer moments with `monomer_moments` (computing
them if necessary) and returns the distributed and single-centre energies along the scan. With the stored data it
runs for the water and formamide dimers; with Psi4 and horton-part installed it runs for any S22 dimer (a few
minutes for small molecules with aug-cc-pVTZ). **Why:** this is the shape of a real research workflow: one function
from structures to a curve, reusable for every system.

Note that the stored S22 monomer files for water and formamide are called `h2o_A_s22_2` etc.; the function maps the
two names.
"""),
code(r"""
STORED_NAMES = {"s22_02_water_dimer": "h2o_{}_s22_2", "s22_04_formamide_dimer": "formamide_{}_s22_4"}

def dimer_curve(stem, factors=(0.9, 1.0, 1.2, 1.5, 2.0), method="mbis", lmax=4):
    # Distributed and single-centre multipole energies (kJ/mol) along the S22x5 scan of an S22 dimer.
    xyz = {}
    for m in "AB":
        name = STORED_NAMES.get(stem, "").format(m)
        xyz[m] = ROOT / f"data/xyz/{name}.xyz" if name else ROOT / f"data/xyz/s22/{stem}_{m}.xyz"
    (dmA, scA), (dmB, scB) = monomer_moments(xyz["A"], method), monomer_moments(xyz["B"], method)
    gA, gB = Geometry.from_xyz(xyz["A"]), Geometry.from_xyz(xyz["B"])
    rows = []
    for f in factors:
        sh, _ = scan_shift(gA, gB, f)
        rows.append((f, interaction_energy(dmA, dmB.translate(sh), lmax=lmax) * KJ,
                     interaction_energy(scA, scB.translate(sh), lmax=lmax) * KJ))
    return np.array(rows)

for stem in ["s22_04_formamide_dimer"] + (["s22_08_methane_dimer"] if COMPUTE else []):
    curves_b = {m: dimer_curve(stem, method=m) for m in ("mbis", "lisa")}
    print(stem)
    for k, f in enumerate(curves_b["mbis"][:, 0]):
        print(f"   f = {f:4.2f}:  DM MBIS {curves_b['mbis'][k, 1]:9.2f}   DM L-ISA {curves_b['lisa'][k, 1]:9.2f}   "
              f"SC {curves_b['mbis'][k, 2]:9.2f}  kJ/mol")
"""),
md(r"""
**Analysis.** The formamide numbers at $f = 1$ are those of Notebook 3 ($-78.3$ (MBIS), $-78.5$ (L-ISA) and $-123.7$ kJ/mol): `scan_shift` reproduces the
displacements used in the stored SAPT(DFT) scan, so these energies can be compared with it point by point.

> **Exercise 7.2 (compute mode).** Run `dimer_curve("s22_08_methane_dimer")`. Methane has no charge, dipole or
> quadrupole: what is its first non-zero molecular moment, and how large is the single-centre energy compared with the
> distributed one? Compare with what you learned about neon in Notebook 3. (Without Psi4: what do you *expect*?)
"""),
hint(r"""
For a tetrahedral molecule the first non-vanishing moment is the octupole ($l = 3$), so the leading single-centre term is
octupole–octupole, $\propto R^{-7}$. The C–H bonds are polar, so the *atomic* charges are not zero.
""")]

cells += [md(r"""
### (c) Where would a cation sit?

**The question.** A cation approaching a water molecule feels the energy $qV(\mathbf r)$. Where is the potential most
negative, and does the answer depend on the model?

**What:** compute $V$ on a plane through O perpendicular to the molecular plane and containing the C$_2$ axis (the
plane of the "lone pairs"), outside the van der Waals surface, for the MBIS model to rank 4, for MBIS charges only,
and for the single-centre model. **Why:** maps like this are how electrostatic models are used to predict binding
sites and directionality; they are also a sharp test of a model.
"""),
code(r"""
VDW_ANGSTROM = {"H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52}            # Bondi radii [6]
def outside_vdw(model, points, scale=1.0):
    # True for points outside the scaled van der Waals spheres of all sites.
    rad = np.array([VDW_ANGSTROM[l.rstrip("0123456789")] for l in model.labels]) / BOHR_TO_ANGSTROM
    d = np.linalg.norm(points[:, None, :] - model.positions[None, :, :], axis=2)
    return (d > scale * rad[None, :]).all(axis=1)

O, H1, H2 = wA.positions
e1 = O - 0.5 * (H1 + H2); e1 /= np.linalg.norm(e1)             # in-plane: along the C2 axis, away from the H atoms
e2 = np.cross(H1 - O, H2 - O); e2 /= np.linalg.norm(e2)        # perpendicular to the molecular plane
s = np.linspace(-4.0, 4.0, 161) / BOHR_TO_ANGSTROM + 1e-3      # (offset: never exactly on a site)
S1, S2 = np.meshgrid(s, s)
plane_pts = O + S1.ravel()[:, None] * e1 + S2.ravel()[:, None] * e2
mask = outside_vdw(wA, plane_pts)
wA_lisa = from_json(STORED / f"h2o_A_s22_2_{CODE}_lisa.json")
models_c = {"MBIS, L = 4": wA, "MBIS charges": wA.truncate(0), "single centre, L = 4": wA_tot}
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
for ax, (name, m) in zip(axes, models_c.items()):
    V = np.where(mask, multipole_potential(m, plane_pts), np.nan).reshape(S1.shape)
    cs = ax.contourf(S1 * BOHR_TO_ANGSTROM, S2 * BOHR_TO_ANGSTROM, V, levels=np.linspace(-0.08, 0.08, 17),
                     cmap="RdBu_r", extend="both")
    k = np.nanargmin(V)
    ax.plot(S1.ravel()[k] * BOHR_TO_ANGSTROM, S2.ravel()[k] * BOHR_TO_ANGSTROM, "k*", ms=12)
    ax.plot(0, 0, "ko")
    ax.set(title=name, xlabel="along the C$_2$ axis, from O / Å"); ax.set_aspect("equal")
    print(f"{name:22s}: most negative V = {np.nanmin(V):+.4f} E_h/e at "
          f"({S1.ravel()[k] * BOHR_TO_ANGSTROM:+.2f}, {S2.ravel()[k] * BOHR_TO_ANGSTROM:+.2f}) Å")
axes[0].set_ylabel("out of the molecular plane / Å")
fig.colorbar(cs, ax=axes, shrink=0.8, label="V / hartree $e^{-1}$"); plt.show()
"""),
md(r"""
**Analysis.** In the maps the three models look alike from a distance. The differences are close to the molecule, and are easier
to see on a cut. **What:** $V$ on circles of radius 1.6 Å and 2.2 Å about O in the same plane, against the angle from
the $C_2$ axis (positive angles: above the molecular plane). **Why:** a cation (or the H of a hydrogen-bond donor)
approaching the oxygen samples exactly this.
"""),
code(r"""
theta = np.radians(np.arange(-90, 91, 5))
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
for ax, r in zip(axes, (1.6, 2.2)):
    circle = O + (r / BOHR_TO_ANGSTROM) * (np.cos(theta)[:, None] * e1 + np.sin(theta)[:, None] * e2)
    for name, m in {**models_c, "L-ISA, L = 4": wA_lisa}.items():
        ax.plot(np.degrees(theta), multipole_potential(m, circle), "--" if "L-ISA" in name else "-", label=name)
    ax.set(title=f"r = {r} Å from O", xlabel="angle from the C$_2$ axis, out of the molecular plane / degrees",
           ylabel="V / hartree $e^{-1}$"); ax.set_xticks(range(-90, 91, 30))
axes[0].legend(fontsize=8); plt.tight_layout(); plt.show()
"""),
md(r"""
**Analysis.** The charges-only potential is sharply peaked on the $C_2$ axis and, near the molecule, too negative by about
$0.02\,E_h/e$ (50 kJ/mol for a unit charge). The rank-4 MBIS potential is almost flat over $\pm 50°$ across the
lone-pair region (L-ISA is indistinguishable from MBIS on this scale), with very shallow minima at about $\pm 40°$ at 1.6 Å: the oxygen quadrupole spreads the negative
potential over the lone-pair region. This is the same physics as in workflow (a), where the charge models exaggerated
the dependence on orientation. (At 1.6 Å from O we are inside the outer density, where the true potential also contains
penetration effects that no multipole model has: Notebook 2.)

> **Exercise 7.3 (Your turn).** A dipolar probe (for example the O–H bond of a donor) at $\mathbf r$ with dipole
> $\boldsymbol\mu$ has energy $-\boldsymbol\mu\cdot\mathbf E(\mathbf r)$, with $\mathbf E = -\nabla V$. Compute $\mathbf E$ on
> the same plane by finite differences of `multipole_potential`, and map the energy of the best-oriented probe,
> $-|\boldsymbol\mu||\mathbf E|$, with $|\boldsymbol\mu| = 0.7\,e\,a_0$. Where is it lowest?
"""),
code(r"""
# Your turn (Exercise 7.3)
"""),
hint(r"""
For each Cartesian direction $k$: `E_k = -(V(plane_pts + h e_k) - V(plane_pts - h e_k)) / (2 h)` with `h = 1e-3` bohr and `e_k` a unit
vector. Then `np.linalg.norm` of the three components. Keep the van der Waals mask.
"""),
hint(r"""
A dipolar probe responds to the field, not to the potential. The regions of strong field, near the lone pairs and the H
atoms, are where directional interactions such as hydrogen bonds are strongest.
""", label="Analysis (open after you have tried the exercise)")]

cells += [md(r"""
### (d) Talking to Stone's programs

**The question.** How do our moments compare with those from GDMA [3] and from the BS-ISA method of CamCASP [7],
which horton-part does not provide, and how do we hand our models to ORIENT [8]?

**What:** read the two example files, compare per-site rank magnitudes (which do not depend on the frame or the
geometry's orientation, so files from different programs can be compared directly), and write our MBIS model in the
ORIENT style. **Why:** a toolbox is useful only if it can exchange data with other people's programs.
"""),
code(r"""
gdma = read_punch(ROOT / "data/examples/h2o_gdma_Z4_L5.mom")
bsisa = read_punch(ROOT / "data/examples/h2o_bsisa_L4.mom")
print("site   method    |Q_0|    |Q_1|    |Q_2|    |Q_3|    |Q_4|")
for name, m in (("GDMA", gdma), ("BS-ISA", bsisa), ("MBIS", wA), ("L-ISA", wA_lisa)):
    for a in (0, 1):
        mags = rank_magnitudes(m.Q[a], 4)
        print(f"{m.labels[a]:5s}  {name:7s} " + " ".join(f"{x:8.3f}" for x in mags))
print("\nNote: the GDMA and BS-ISA files are for a different water geometry and basis set (see data/examples/README.md).")
text = write_punch(wA, MINE / "h2o_A_mbis_orient.mom", style="orient", title=f"water A, MBIS, PBE0/{BASIS}")
print("\n".join(text.splitlines()[:12]))
"""),
md(r"""
**Analysis.** GDMA puts much less charge on the atoms and much more into the atomic dipoles and quadrupoles than the stockholder
methods: it assigns density by nearest site in a basis-function sense, not by a smooth weight function. Both are
valid descriptions of the same molecule (Notebook 1, Exercise 9.4); they converge differently.
""")]

# =============================================================================
cells += [md(r"""
## 8. Writing your own function: charges fitted to the potential

Force fields usually use point charges only. A common way to obtain them is to fit them to the electrostatic potential
(ESP) on points around the molecule (CHELPG, RESP and their relatives [9, 10]). Here we fit them to the potential of the
rank-4 MBIS model, which plays the role of the "true" potential.

**The maths.** With charges $q_a$ at the nuclei, the model potential at point $k$ is $\sum_a M_{ka} q_a$ with
$M_{ka} = 1/|\mathbf r_k - \mathbf a|$. Minimise $\sum_k (\sum_a M_{ka} q_a - V_k)^2$ subject to $\sum_a q_a = Q$
(the total charge). With a Lagrange multiplier $\lambda$ this is the linear system
$$\begin{pmatrix} M^{\mathsf T}M & \mathbf 1 \\ \mathbf 1^{\mathsf T} & 0 \end{pmatrix}
  \begin{pmatrix} \mathbf q \\ \lambda \end{pmatrix} =
  \begin{pmatrix} M^{\mathsf T}\mathbf V \\ Q \end{pmatrix}.$$

**What:** first a small helper written for you: fitting points on shells at 1.4–2.0 times the van der Waals radii
(points on a sphere from a Fibonacci spiral). **Why:** the points must be outside the molecule (where the density is
small and the multipole model valid) but not so far that the potential is featureless.
"""),
code(r"""
def fibonacci_sphere(n):
    # n roughly uniform unit vectors.
    k = np.arange(n) + 0.5
    polar, azim = np.arccos(1 - 2 * k / n), np.pi * (1 + 5**0.5) * k
    return np.column_stack([np.cos(azim) * np.sin(polar), np.sin(azim) * np.sin(polar), np.cos(polar)])

def esp_points(model, scales=(1.4, 1.6, 1.8, 2.0), n=200):
    # Points on shells at `scales` x van der Waals radius around each site, outside all the other shells.
    rad = np.array([VDW_ANGSTROM[l.rstrip("0123456789")] for l in model.labels]) / BOHR_TO_ANGSTROM
    out = []
    for sc in scales:
        for a in range(model.nsite):
            p = model.positions[a] + sc * rad[a] * fibonacci_sphere(n)
            out.append(p[outside_vdw(model, p, scale=sc - 1e-9)])
    return np.vstack(out)

fit_pts = esp_points(wA)
V_ref = multipole_potential(wA, fit_pts)
print(f"{len(fit_pts)} fitting points; rms reference potential {np.sqrt(np.mean(V_ref**2)):.4f} E_h/e")
"""),
md(r"""
**Analysis.** The fitting points lie on shells at 1.4–2.0 times the van der Waals radii, where a neighbouring molecule would be:
1038 points, with an rms reference potential of 0.020 $E_h/e$. These are the data to which charges are fitted in
Exercise 8.1. A different choice of points gives different charges (Exercise 8.2).
"""),
md(r"""
> **Exercise 8.1 (Your turn).** Write two functions:
> * `charges_only(model)`: a copy of `model` keeping only the charges (rank 0). (One line, using a method from Section 3.)
> * `fit_charges(model, points, V, total=0.0)`: returns a new `SiteMultipoles` with charges at the sites of `model`,
>   fitted to `V` at `points` by solving the linear system above.
>
> Then compare the rms error of the potential at the fitting points for (i) the MBIS charges and (ii) the fitted
> charges, and compare the fitted charges with the MBIS charges. Which is "right"?
"""),
code(r"""
# Your turn (Exercise 8.1)
def charges_only(model):
    ...

def fit_charges(model, points, V, total=0.0):
    ...

"""),
hint(r"""
`charges_only`: `model.truncate(0)`. For `fit_charges`: `d = np.linalg.norm(points[:, None, :] - model.positions[None, :, :],
axis=2)`, `M = 1 / d`; build `K = np.zeros((n + 1, n + 1))`, fill `K[:n, :n] = M.T @ M`, `K[:n, n] = K[n, :n] = 1`, and solve
`np.linalg.solve(K, np.r_[M.T @ V, total])`. The first `n` entries are the charges. Return
`SiteMultipoles.from_point_charges(q, model.positions, labels=model.labels)`.
"""),
hint(r"""
Charges fitted to the potential reproduce it better at their fitting points than the AIM charges alone, by
construction. But they are a compromise: they absorb the atomic higher moments, and they change with the choice of points
(Exercise 8.2). AIM charges describe atoms; fitted charges describe a potential.
""", label="Analysis (open after you have tried the exercise)"),
md(r"""
> **Exercise 8.2.** ESP-fitted charges depend on the choice of points, and on the reference potential. Repeat the fit
> with the L-ISA model (`wA_lisa`) as the reference: do the fitted charges change?
> ESP-fitted charges also depend on the choice of points. Refit with `scales=(1.2, 1.4)` and with
> `scales=(2.5, 3.0, 3.5)`. How much do the charges change? Why are the charges of buried atoms in larger molecules
> notoriously ill-determined by such fits [10]?
"""),
hint(r"""
The potential far away is dominated by the low molecular moments (here the dipole): many different charge sets give the
same dipole, so far-away points do not pin down individual charges. An atom deep inside a molecule is far from every
fitting point.
""")]

# =============================================================================
cells += [md(r"""
## 9. Testing your code

Every function in `dmtools` is tested against results that are known exactly, in `tests/`. For example,
`tests/test_interaction.py` checks that the multipole energy of two sets of point charges converges to the Coulomb sum,
and `tests/test_moments.py` checks the shift formula against brute-force moments of point charges. Run them all from a
terminal in the repository with `pytest -q tests` (a few seconds).

A test is a function whose name starts with `test_` and which uses `assert` to state something that must be true. Good
tests compare with a result obtained in a *different* way: an exact formula, a simpler calculation, an invariant.

**What:** a test for `charges_only`, written in the same style as the repository's tests, and run here directly.
**Why:** a test written now catches the bug you introduce next month. It is how this tutorial's own errors were found.
"""),
code(r"""
def test_charges_only_matches_rank_zero_energy():
    # The energy of two charges-only models equals the lmax = 0 energy of the full models,
    # and equals the plain Coulomb sum of the charges.
    try:
        cA, cB = charges_only(wA), charges_only(wB)
    except Exception:
        print("write charges_only in Exercise 8.1 first"); return
    if cA is None:
        print("write charges_only in Exercise 8.1 first"); return
    U = interaction_energy(cA, cB)
    assert np.isclose(U, interaction_energy(wA, wB, lmax=0))
    assert np.isclose(U, point_charge_energy(wA.Q[:, 0], wA.positions, wB.Q[:, 0], wB.positions))
    print("test passed")

test_charges_only_matches_rank_zero_energy()
"""),
md(r"""
> **Exercise 9.1 (Your turn).** Write `test_fit_charges_recovers_point_charges()`: take the TIP3P model placed on the
> water A nuclei, compute its potential at `esp_points`, fit charges to it with your `fit_charges`, and assert that you
> recover the TIP3P charges. Why must this work exactly, and what would it mean if it did not?
"""),
code(r"""
# Your turn (Exercise 9.1)
"""),
hint(r"""
If the "true" potential is generated by charges at the fitting sites, the least-squares problem has an exact solution
(zero residual), so a correct `fit_charges` must find it to rounding error. Use `np.allclose(..., atol=1e-8)`.
"""),
hint(r"""
A test with a known answer, here charges that can be recovered exactly, checks the whole fitting function at once. If it
fails, the error is in the code, not in the physics.
""", label="Analysis (open after you have tried the exercise)"),
md(r"""
### Where next?

* Put your functions in a file (for example `my_tools.py` next to the notebooks) and import them.
* Turn a workflow into a script with `argparse`, like those in `scripts/`, to run it for many molecules.
* Add tests for anything you would be embarrassed to get wrong.
* Read `docs/code_guide.md` before changing `dmtools` itself; run `pytest -q tests` after every change.
""")]

# =============================================================================
cells += [md(r"""
## Solutions

Try the exercises first. Each solution is collapsed; click to expand. Numbers are for the stored aug-cc-pVTZ data.
"""),
solution("2.1", r"""
```python
Q = np.zeros((1, h.ncomp(1))); Q[0, h.index(1, 0)] = 1.0
dip = SiteMultipoles(["d"], np.zeros((1, 3)), Q, 1)
for r in (2.0, 5.0, 10.0):
    pts = np.array([[0, 0, r], [r, 0, 0]])
    print(r, multipole_potential(dip, pts), [1 / r**2, 0.0])
```
On the axis $V = 1/r^2$; in the equatorial plane $V = 0$. In Stone's convention $Q_{10} = \mu_z$ and
$I_{10}(\mathbf r) = z/r^3 = \cos\theta/r^2$.
"""),
solution("3.1", r"""
```python
rng = np.random.default_rng(1)
for _ in range(3):
    d = rng.normal(size=3)
    t = wA.total(com_A + d, 2).Q[0]
    print(np.round(t[:4], 6), np.round(t[4:9], 4))
```
$Q_{00}$ and $Q_{1\kappa}$ are the same for every origin; the rank-2 components change. The shift formula gives
$Q_{2}(\text{new}) = Q_2 + (\text{terms in } \mathbf d \otimes \mathbf Q_1) + (\text{terms in } d^2 Q_0)$: with $Q_0 = 0$
but $\mathbf Q_1 \ne 0$, the quadrupole of water depends on the origin. In general the first non-vanishing moment is
origin independent; all higher ones depend on the origin.
"""),
solution("7.1", r"""
Change the axis to `[0, 0, 1]`. Rotating about the normal to A's plane moves B's oxygen lone pairs relative to the
donated H; the charge models and the rank-4 model now differ in the *shape* of the curve as well as its range. Near
$f = 1$ some orientations bring atoms into contact (the energies of all models become large and unreliable there,
and penetration, ignored here, becomes important). At $f = 2$ all the models with the right dipole agree closely:
far away only the molecular moments matter.
"""),
solution("7.2", r"""
In compute mode the single-centre methane energy is tiny at $f = 1$ (octupole–octupole, $R^{-7}$), while the distributed
model, with C–H bond charges of a few tenths of an electron and the corresponding atomic moments, gives a small but
larger energy. Like neon, the electrostatic interaction of methane dimer at contact is dominated by penetration, which
no multipole model contains; the S22 reference interaction energy ($-2.2$ kJ/mol) is mostly dispersion.
"""),
solution("7.3", r"""
```python
hstep = 1e-3
E = np.zeros((len(plane_pts), 3))
for k in range(3):
    ek = np.zeros(3); ek[k] = hstep
    E[:, k] = -(multipole_potential(wA, plane_pts + ek) - multipole_potential(wA, plane_pts - ek)) / (2 * hstep)
U = np.where(mask, -0.7 * np.linalg.norm(E, axis=1), np.nan).reshape(S1.shape)
plt.contourf(S1 * BOHR_TO_ANGSTROM, S2 * BOHR_TO_ANGSTROM, U * KJ, 20); plt.colorbar(label="kJ/mol")
plt.gca().set_aspect("equal"); plt.show()
```
The field is strongest close to the van der Waals surface; the best-oriented probe energy is lowest in the lone-pair
regions and near the H atoms (where a probe pointing the other way is favoured). A probe dipole cannot tell the sign of
the potential, only the strength of the field.
"""),
solution("8.1", r"""
```python
def charges_only(model):
    return model.truncate(0)

def fit_charges(model, points, V, total=0.0):
    M = 1.0 / np.linalg.norm(points[:, None, :] - model.positions[None, :, :], axis=2)
    n = model.nsite
    K = np.zeros((n + 1, n + 1)); K[:n, :n] = M.T @ M; K[:n, n] = K[n, :n] = 1.0
    q = np.linalg.solve(K, np.r_[M.T @ V, total])[:n]
    return SiteMultipoles.from_point_charges(q, model.positions, labels=model.labels)

fit = fit_charges(wA, fit_pts, V_ref)
for name, m in (("MBIS charges", charges_only(wA)), ("fitted", fit)):
    rms = np.sqrt(np.mean((multipole_potential(m, fit_pts) - V_ref)**2))
    print(f"{name:13s} q = {np.round(m.Q[:, 0], 3)}   rms error {rms:.4f} E_h/e")
```
MBIS charges: $q_{\rm O} = -0.874$, rms error 0.0065; fitted: $q_{\rm O} = -0.691$, rms error 0.0038 $E_h/e$ (the rms
reference potential is 0.020). The fitted charges reproduce the potential better *at these points*, because that is
what they were fitted to; the MBIS charges describe the atoms, and need their higher moments to reproduce the potential.
Neither set is "right": charges are not observables, and a charges-only model is a compromise whichever way it is made.
"""),
solution("8.2", r"""
```python
for sc in [(1.2, 1.4), (1.4, 1.6, 1.8, 2.0), (2.5, 3.0, 3.5)]:
    p = esp_points(wA, scales=sc)
    print(sc, np.round(fit_charges(wA, p, multipole_potential(wA, p)).Q[:, 0], 3))
```
The fitted O charge moves from $-0.698$ (close points) to $-0.675\,e$ (far points): small for water, but water has
no buried atoms. Close points emphasise the
atomic higher moments (which charges try to mimic); far points see mostly the molecular dipole, which many charge sets
reproduce equally well. For buried atoms the fit is nearly singular: this is why RESP adds restraints that pull such
charges towards zero [10].
"""),
solution("9.1", r"""
```python
def test_fit_charges_recovers_point_charges():
    q3 = SiteMultipoles.from_point_charges([-0.834, 0.417, 0.417], wA.positions, labels=wA.labels)
    p = esp_points(wA)
    fit = fit_charges(wA, p, multipole_potential(q3, p))
    assert np.allclose(fit.Q[:, 0], q3.Q[:, 0], atol=1e-8)
    print("test passed")

test_fit_charges_recovers_point_charges()
```
The potential of charges at the fitting sites is exactly representable, so the residual can be made zero and the
least-squares solution is unique (the matrix $M^{\mathsf T}M$ is well conditioned for three sites). If the test failed,
the function would be wrong: a sign, an index, or the constraint row.
""")]

# =============================================================================
cells += [md(r"""
## References

<!-- CHECK-REF: every entry below was written from memory; verify journal, volume, page and year. -->

1. A. J. Stone, *The Theory of Intermolecular Forces*, 2nd ed. (Oxford University Press, 2013). <!-- CHECK-REF -->
2. W. L. Jorgensen, J. Chandrasekhar, J. D. Madura, R. W. Impey and M. L. Klein, *J. Chem. Phys.* **79**, 926 (1983) (TIP3P). <!-- CHECK-REF -->
3. A. J. Stone, *J. Chem. Theory Comput.* **1**, 1128 (2005) (GDMA). <!-- CHECK-REF -->
4. P. Jurečka, J. Šponer, J. Černý and P. Hobza, *Phys. Chem. Chem. Phys.* **8**, 1985 (2006) (S22). <!-- CHECK-REF -->
5. L. Gráfová, M. Pitoňák, J. Řezáč and P. Hobza, *J. Chem. Theory Comput.* **6**, 2365 (2010) (S22×5). <!-- CHECK-REF -->
6. A. Bondi, *J. Phys. Chem.* **68**, 441 (1964) (van der Waals radii). <!-- CHECK-REF -->
7. A. J. Misquitta, A. J. Stone and F. Fazeli, *J. Chem. Theory Comput.* **10**, 5405 (2014) (BS-ISA). <!-- CHECK-REF -->
8. A. J. Stone *et al.*, ORIENT: a program for studying interactions between molecules (University of Cambridge). <!-- CHECK-REF -->
9. C. M. Breneman and K. B. Wiberg, *J. Comput. Chem.* **11**, 361 (1990) (CHELPG). <!-- CHECK-REF -->
10. C. I. Bayly, P. Cieplak, W. D. Cornell and P. A. Kollman, *J. Phys. Chem.* **97**, 10269 (1993) (RESP). <!-- CHECK-REF -->
""")]

write(HERE.parent / "04_workflows_with_dmtools.ipynb", cells)
