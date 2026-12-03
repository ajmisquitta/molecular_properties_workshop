"""Build notebooks/5_in_progress/04_workflows_with_dmtools.ipynb.  Run: python notebooks/_build/build_nb04.py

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
from dmtools import harmonics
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

def _have(*modules):
    try:
        for module in modules:
            __import__(module)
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
print("components up to rank 2:", harmonics.labels(2))
print("index of '21s':", harmonics.index(2, 1, "s"), "   number of components up to rank 4:", harmonics.ncomp(4))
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
oh_length, hoh_angle = 0.9572 / BOHR_TO_ANGSTROM, np.radians(104.52)
water_positions = np.array([[0.0, 0.0, 0.0],                                         # O at the origin, molecule in the xz plane
                [ oh_length * np.sin(hoh_angle / 2), 0.0, oh_length * np.cos(hoh_angle / 2)],  # H1
                [-oh_length * np.sin(hoh_angle / 2), 0.0, oh_length * np.cos(hoh_angle / 2)]]) # H2
tip3p = SiteMultipoles.from_point_charges([-0.834, 0.417, 0.417], water_positions, lmax=4, labels=["O", "H1", "H2"],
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
tip3p_com = (masses[:, None] * water_positions).sum(axis=0) / masses.sum()
tip3p_total = tip3p.total(tip3p_com, lmax=2)
print(f"TIP3P dipole: {np.linalg.norm(tip3p_total.Q[0, 1:4]) * EA0_TO_DEBYE:.3f} D")
print(tip3p_total.table())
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
**What to do.** Make the moments array of a single site with all components up to rank 1, set only the $Q_{10}$
component to 1, and wrap it in a `SiteMultipoles` object at the origin. Then compute its potential at a few points on
the $z$ axis (where $\cos\theta = 1$) and on the $x$ axis ($\cos\theta = 0$), and compare with $\cos\theta/r^2$.

**Useful objects.**

* `harmonics.ncomp(1)` is the number of components up to rank 1 (four), and `harmonics.index(1, 0)` the position of
  $Q_{10}$ among them.
* `SiteMultipoles(labels, positions, Q, lmax)` builds a model: a list of site names, an array of positions (bohr, one
  row per site), the moments (one row per site) and the highest rank.
* `multipole_potential(model, points)` gives the potential (hartree/$e$) at an array of points (bohr, one row each).
""", label="Hint: what to do"),
hint(r"""
```python
Q = np.zeros((1, harmonics.ncomp(1)))
Q[0, harmonics.index(1, 0)] = 1.0                          # mu_z = 1 e a0
point_dipole = SiteMultipoles(["dipole"], np.zeros((1, 3)), Q, 1)
for r in (2.0, 5.0, 10.0):
    points = np.array([[0.0, 0.0, r], [r, 0.0, 0.0]])       # on the z axis, on the x axis
    print(r, multipole_potential(point_dipole, points), "formula:", [1 / r**2, 0.0])
```
""", label="Hint: code"),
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
tip3p_reloaded = from_json(MINE / "tip3p.json")
print("round trip exact:", np.array_equal(tip3p_reloaded.Q, tip3p.Q), "  meta:", tip3p_reloaded.meta)

water_gdma = read_punch(ROOT / "data/examples/h2o_gdma_Z4_L5.mom")
print(f"\nGDMA file: sites {water_gdma.labels}, lmax = {water_gdma.lmax}; O charge {water_gdma.moment(0, '00'):+.4f}, "
      f"O Q20 {water_gdma.moment(0, '20'):+.4f} e a0^2")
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
water_A_mbis = from_json(STORED / f"h2o_A_s22_2_{CODE}_mbis.json")
water_A_total = from_json(STORED / f"h2o_A_s22_2_{CODE}_total.json")         # Psi4 moments about the COM
com_water_A = water_A_total.positions[0]
sum_rule_error = np.abs(water_A_mbis.total(com_water_A, 4).Q[0] - water_A_total.Q[0]).max()
print(f"sum rule: max |sum of MBIS sites - Psi4| = {sum_rule_error:.1e}")

def axis_angle(rotation_axis, angle):
    # Rotation matrix for a rotation by `angle` (radians) about `axis` (Rodrigues' formula).
    unit_axis = np.asarray(rotation_axis, dtype=float); unit_axis = unit_axis / np.linalg.norm(unit_axis)
    cross_matrix = np.array([[0, -unit_axis[2], unit_axis[1]], [unit_axis[2], 0, -unit_axis[0]], [-unit_axis[1], unit_axis[0], 0]])
    return np.eye(3) + np.sin(angle) * cross_matrix + (1 - np.cos(angle)) * cross_matrix @ cross_matrix

rotation_z90 = axis_angle([0, 0, 1], np.radians(90))
water_A_mbis_rotated = water_A_mbis.rotate(rotation_z90, center=com_water_A)
print("\nO site, rank 1 and 2 components, before and after a 90 degree rotation about z:")
print("  before:", np.round(water_A_mbis.Q[0, 1:9], 4))
print("  after: ", np.round(water_A_mbis_rotated.Q[0, 1:9], 4))
print("|Q_l| before:", np.round(rank_magnitudes(water_A_mbis.Q[0]), 4))
print("|Q_l| after: ", np.round(rank_magnitudes(water_A_mbis_rotated.Q[0]), 4))
"""),
md(r"""
**Analysis.** The components change, the rank magnitudes do not: the components describe the molecule *in a frame*, the
magnitudes describe the molecule. A dipole that "changed" on rotation has only turned.

> **Exercise 3.1.** The total charge of a model does not depend on the origin, and for a neutral molecule nor
> does the dipole. Check both numerically for `water_A_mbis` with a few random origins. Then show that the quadrupole *does*
> depend on the origin, and explain why from the shift formula.
"""),
code(r"""
# Your turn (Exercise 3.1)
"""),
hint(r"""
**What to do.** Re-expand the MBIS model of water A about a few different origins near the centre of mass, and print the
rank-0, rank-1 and rank-2 components of the total moments for each. Which change? Then look at the shift formula
(Section 3): which lower moments appear in the shifted rank-2 moments?

**Useful objects.**

* `water_A_mbis.total(origin, lmax)` returns a one-site model with the total moments about `origin` (bohr), up to rank
  `lmax`; its `.Q[0]` is the array of moments, in the order $Q_{00}$; $Q_{10}, Q_{11c}, Q_{11s}$; then the five rank-2
  components.
* `com_water_A` is the centre of mass of water A (bohr).
* `np.random.default_rng(1).normal(size=3)` gives a random displacement.
""", label="Hint: what to do"),
hint(r"""
```python
rng = np.random.default_rng(1)
for _ in range(3):
    displacement = rng.normal(size=3)                                   # bohr
    moments = water_A_mbis.total(com_water_A + displacement, 2).Q[0]
    print("charge and dipole:", np.round(moments[:4], 6), "  quadrupole:", np.round(moments[4:9], 4))
```
""", label="Hint: code"),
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
R_vector = np.array([0.3, -0.4, 2.0])
charge, dipole = 1.0, np.array([0.2, 0.5, -0.7])                        # mu in Cartesian order x, y, z
T_block = T_matrix(R_vector, 0, 1)                                        # rows: rank 0 at A; columns: ranks 0, 1 at B
dipole_stone_order = np.array([dipole[2], dipole[0], dipole[1]])                       # Stone's order: 10 = z, 11c = x, 11s = y
U_T = charge * T_block[0, 1:4] @ dipole_stone_order
U_formula = -charge * dipole @ R_vector / np.linalg.norm(R_vector)**3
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
oxygen, hydrogen_1, hydrogen_2 = water_A_mbis.positions
c2_direction = oxygen - 0.5 * (hydrogen_1 + hydrogen_2); c2_direction /= np.linalg.norm(c2_direction)                 # from the H-H midpoint through O, outwards
distance_from_O = np.linspace(1.0, 6.0, 120) / BOHR_TO_ANGSTROM          # distance from O
line_points = oxygen + distance_from_O[:, None] * c2_direction
V_by_rank = multipole_potential(water_A_mbis, line_points, by_rank=True)              # shape (npts, lmax+1)
tip3p_on_water_A = SiteMultipoles.from_point_charges([-0.834, 0.417, 0.417], water_A_mbis.positions)
fig, ax = plt.subplots(figsize=(7.5, 4))
for l in range(water_A_mbis.lmax + 1):
    ax.plot(distance_from_O * BOHR_TO_ANGSTROM, V_by_rank[:, l], label=f"MBIS, rank {l} terms")
ax.plot(distance_from_O * BOHR_TO_ANGSTROM, V_by_rank.sum(axis=1), "k", lw=2, label="MBIS, total")
ax.plot(distance_from_O * BOHR_TO_ANGSTROM, multipole_potential(tip3p_on_water_A, line_points), "k--", label="TIP3P charges")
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
sapt_water = load_sapt(REF / f"sapt_water_dimer_{CODE}.json")
i_equilibrium = list(sapt_water["R_factor"]).index(1.0)
water_B_mbis = from_json(STORED / f"h2o_B_s22_2_{CODE}_mbis.json").translate(sapt_water["shift_bohr"][i_equilibrium])  # B at the S22 geometry
print(f"U(MBIS, L = 4) = {interaction_energy(water_A_mbis, water_B_mbis) * KJ:.2f} kJ/mol;  SAPT(DFT) E1elst = {sapt_water['elst1'][i_equilibrium] * KJ:.2f}")
energy_by_rank = interaction_by_rank(water_A_mbis, water_B_mbis) * KJ
print("by rank (rows l1 of A, columns l2 of B), kJ/mol:\n", np.round(energy_by_rank, 2))
energy_by_site_pair = interaction_by_site_pair(water_A_mbis, water_B_mbis) * KJ
print("by site pair, kJ/mol:  B sites", water_B_mbis.labels)
for site_label, row in zip(water_A_mbis.labels, energy_by_site_pair):
    print(f"   A {site_label:3s}", np.round(row, 2))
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
s22_index = json.loads((ROOT / "data/xyz/s22/index.json").read_text())
for entry in s22_index:
    print(f"{entry['n']:2d}  {entry['name']:42s} {entry['type']:5s}  E_int(S22B) = {entry['E_int_S22B_kJmol']:7.2f} kJ/mol")

stem = "s22_08_methane_dimer"
methane_A = Geometry.from_xyz(ROOT / f"data/xyz/s22/{stem}_A.xyz")
methane_B = Geometry.from_xyz(ROOT / f"data/xyz/s22/{stem}_B.xyz")
atom_A, atom_B, contact_distance = contact_pair(methane_A, methane_B)
print(f"\n{stem}: closest contact atom {atom_A} of A ... atom {atom_B} of B, {contact_distance * BOHR_TO_ANGSTROM:.3f} Å")
for f in (0.9, 1.0, 1.5, 2.0):
    shift, info = scan_shift(methane_A, methane_B, f)
    methane_B_shifted = methane_B.translate(shift)
    print(f"f = {f:3.1f}: COM-COM {np.linalg.norm(methane_B_shifted.center_of_mass() - methane_A.center_of_mass()) * BOHR_TO_ANGSTROM:.3f} Å, "
          f"nuclear repulsion {nuclear_repulsion(methane_A, methane_B_shifted):.4f} E_h")
print("\nPsi4 input for the dimer at f = 1 (first lines):")
print("\n".join(dimer_psi4_string(methane_A, methane_B).splitlines()[:8]))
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
        distributed_file, total_file = folder / f"{tag}_{method}.json", folder / f"{tag}_total.json"
        if distributed_file.exists() and total_file.exists():
            return from_json(distributed_file), from_json(total_file)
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
    for result in (model, total):
        result.meta.update({"functional": functional, "basis": basis, "grac_shift": shift})
    to_json(model, MINE / f"{tag}_{method}.json"); to_json(total, MINE / f"{tag}_total.json")
    return model, total

water_A_distributed, water_A_single_centre = monomer_moments(ROOT / "data/xyz/h2o_A_s22_2.xyz")              # stored: returns at once
print(water_A_distributed.labels, water_A_distributed.meta.get("method"), water_A_distributed.meta.get("basis"))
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
i_scan = list(sapt_water["R_factor"]).index(F_SCAN)
shift = sapt_water["shift_bohr"][i_scan]
A_mbis, B_mbis = water_A_mbis, from_json(STORED / f"h2o_B_s22_2_{CODE}_mbis.json").translate(shift)
A_single_centre, B_single_centre = water_A_total, from_json(STORED / f"h2o_B_s22_2_{CODE}_total.json").translate(shift)
A_lisa, B_lisa = (from_json(STORED / f"h2o_{x}_s22_2_{CODE}_lisa.json") for x in "AB")
B_lisa = B_lisa.translate(shift)
A_tip3p, B_tip3p = (SiteMultipoles.from_point_charges([-0.834, 0.417, 0.417], model.positions) for model in (A_mbis, B_mbis))
com_B = B_single_centre.positions[0]                                   # the single-centre site sits at B's COM
rotation_axis = B_mbis.positions[0] - A_mbis.positions[0]                # the O...O direction

angles = np.arange(0, 361, 15)
curves = {"MBIS, L = 4": [], "L-ISA, L = 4": [], "MBIS charges": [], "TIP3P charges": [], "single centre, L = 4": []}
for angle in angles:
    rotation = axis_angle(rotation_axis, np.radians(angle))
    curves["MBIS, L = 4"].append(interaction_energy(A_mbis, B_mbis.rotate(rotation, com_B)))
    curves["L-ISA, L = 4"].append(interaction_energy(A_lisa, B_lisa.rotate(rotation, com_B)))
    curves["MBIS charges"].append(interaction_energy(A_mbis, B_mbis.rotate(rotation, com_B), lmax=0))
    curves["TIP3P charges"].append(interaction_energy(A_tip3p, B_tip3p.rotate(rotation, com_B), lmax=0))
    curves["single centre, L = 4"].append(interaction_energy(A_single_centre, B_single_centre.rotate(rotation, com_B)))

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
**What to do.** Repeat the rotation scan of this section with a different rotation axis: the normal to the plane of
molecule A instead of the O···O direction. Then repeat at $f = 1.0$ and $f = 2.0$. Compare the shapes and the ranges of
the curves of the different models.

**Useful objects.** In the scan cell, `rotation_axis` is the axis of the rotation and `F_SCAN` the scan point. Molecule A
lies in the $xy$ plane, so its normal is `[0, 0, 1]`. Large rotations about this axis can bring the molecules into
contact: watch for unphysical values.
""", label="Hint: what to do"),
hint(r"""
Copy the scan cell into the cell above and change two lines:

```python
F_SCAN = 1.0                       # then 2.0
rotation_axis = [0, 0, 1]          # instead of the O...O direction
```
""", label="Hint: code"),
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
    for monomer in "AB":
        name = STORED_NAMES.get(stem, "").format(monomer)
        xyz[monomer] = ROOT / f"data/xyz/{name}.xyz" if name else ROOT / f"data/xyz/s22/{stem}_{monomer}.xyz"
    (distributed_A, single_centre_A), (distributed_B, single_centre_B) = monomer_moments(xyz["A"], method), monomer_moments(xyz["B"], method)
    geometry_A, geometry_B = Geometry.from_xyz(xyz["A"]), Geometry.from_xyz(xyz["B"])
    rows = []
    for f in factors:
        shift, _ = scan_shift(geometry_A, geometry_B, f)
        rows.append((f, interaction_energy(distributed_A, distributed_B.translate(shift), lmax=lmax) * KJ,
                     interaction_energy(single_centre_A, single_centre_B.translate(shift), lmax=lmax) * KJ))
    return np.array(rows)

for stem in ["s22_04_formamide_dimer"] + (["s22_08_methane_dimer"] if COMPUTE else []):
    scan_curves = {method: dimer_curve(stem, method=method) for method in ("mbis", "lisa")}
    print(stem)
    for row, f in enumerate(scan_curves["mbis"][:, 0]):
        print(f"   f = {f:4.2f}:  DM MBIS {scan_curves['mbis'][row, 1]:9.2f}   DM L-ISA {scan_curves['lisa'][row, 1]:9.2f}   "
              f"SC {scan_curves['mbis'][row, 2]:9.2f}  kJ/mol")
"""),
md(r"""
**Analysis.** The formamide numbers at $f = 1$ are those of Notebook 3 ($-78.3$ (MBIS), $-78.5$ (L-ISA) and $-123.7$ kJ/mol): `scan_shift` reproduces the
displacements used in the stored SAPT(DFT) scan, so these energies can be compared with it point by point.

> **Exercise 7.2 (compute mode).** Run `dimer_curve("s22_08_methane_dimer")`. Methane has no charge, dipole or
> quadrupole: what is its first non-zero molecular moment, and how large is the single-centre energy compared with the
> distributed one? Compare with what you learned about neon in Notebook 3. (Without Psi4: what do you *expect*?)
"""),
hint(r"""
**What to do.** Without Psi4, reason it out. Which molecular moments of methane vanish by symmetry (a tetrahedron has no
dipole and no quadrupole)? How does the single-centre interaction energy then fall off with distance? Are the atoms of
methane neutral? What does that mean for a distributed model? With Psi4, run the line in the exercise and compare the
two columns.

**Useful objects.** `dimer_curve(stem)` returns one row per scan point: $f$, the distributed energy and the
single-centre energy (kJ/mol).
""", label="Hint: what to do"),
hint(r"""
For a tetrahedral molecule the first non-vanishing moment is the octupole ($l = 3$), so the leading single-centre term is
octupole–octupole, $\propto R^{-7}$, and tiny at contact. The C–H bonds are polar, so the *atomic* charges are not zero,
and the distributed model gives a larger energy. Like neon, what really matters at contact is penetration.
""", label="Analysis (open after you have tried the exercise)")]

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
    radii = np.array([VDW_ANGSTROM[label.rstrip("0123456789")] for label in model.labels]) / BOHR_TO_ANGSTROM
    distances = np.linalg.norm(points[:, None, :] - model.positions[None, :, :], axis=2)
    return (distances > scale * radii[None, :]).all(axis=1)

oxygen, hydrogen_1, hydrogen_2 = water_A_mbis.positions
c2_axis = oxygen - 0.5 * (hydrogen_1 + hydrogen_2); c2_axis /= np.linalg.norm(c2_axis)             # in-plane: along the C2 axis, away from the H atoms
normal_axis = np.cross(hydrogen_1 - oxygen, hydrogen_2 - oxygen); normal_axis /= np.linalg.norm(normal_axis)        # perpendicular to the molecular plane
plane_coords = np.linspace(-4.0, 4.0, 161) / BOHR_TO_ANGSTROM + 1e-3      # (offset: never exactly on a site)
grid_c2, grid_normal = np.meshgrid(plane_coords, plane_coords)
plane_points = oxygen + grid_c2.ravel()[:, None] * c2_axis + grid_normal.ravel()[:, None] * normal_axis
outside_mask = outside_vdw(water_A_mbis, plane_points)
water_A_lisa = from_json(STORED / f"h2o_A_s22_2_{CODE}_lisa.json")
compared_models = {"MBIS, L = 4": water_A_mbis, "MBIS charges": water_A_mbis.truncate(0), "single centre, L = 4": water_A_total}
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
for ax, (name, model) in zip(axes, compared_models.items()):
    V = np.where(outside_mask, multipole_potential(model, plane_points), np.nan).reshape(grid_c2.shape)
    cs = ax.contourf(grid_c2 * BOHR_TO_ANGSTROM, grid_normal * BOHR_TO_ANGSTROM, V, levels=np.linspace(-0.08, 0.08, 17),
                     cmap="RdBu_r", extend="both")
    i_min = np.nanargmin(V)
    ax.plot(grid_c2.ravel()[i_min] * BOHR_TO_ANGSTROM, grid_normal.ravel()[i_min] * BOHR_TO_ANGSTROM, "k*", ms=12)
    ax.plot(0, 0, "ko")
    ax.set(title=name, xlabel="along the C$_2$ axis, from O / Å"); ax.set_aspect("equal")
    print(f"{name:22s}: most negative V = {np.nanmin(V):+.4f} E_h/e at "
          f"({grid_c2.ravel()[i_min] * BOHR_TO_ANGSTROM:+.2f}, {grid_normal.ravel()[i_min] * BOHR_TO_ANGSTROM:+.2f}) Å")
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
    circle = oxygen + (r / BOHR_TO_ANGSTROM) * (np.cos(theta)[:, None] * c2_axis + np.sin(theta)[:, None] * normal_axis)
    for name, model in {**compared_models, "L-ISA, L = 4": water_A_lisa}.items():
        ax.plot(np.degrees(theta), multipole_potential(model, circle), "--" if "L-ISA" in name else "-", label=name)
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
**What to do.** The field is minus the gradient of the potential. For each of the three Cartesian directions, move all
the plane points a small step $h$ forwards and backwards along that direction, evaluate the potential at both, and take
the central difference. This gives the three components of $\mathbf E$ at every point. Then compute
$-|\boldsymbol\mu||\mathbf E|$, hide the points inside the van der Waals spheres, and draw a contour map as in this
section.

**Useful objects.** `plane_points` (bohr) are the points of the map, `outside_mask` is `True` for the points outside the
van der Waals spheres, and `grid_c2`, `grid_normal` are the two plane coordinates as 2D arrays (for `contourf`).
`multipole_potential(water_A_mbis, points)` is the potential. Use a step of about $10^{-3}$ bohr.
""", label="Hint: what to do"),
hint(r"""
```python
step = 1e-3                                              # bohr
field = np.zeros((len(plane_points), 3))                 # E_x, E_y, E_z at each point (atomic units)
for k in range(3):
    displacement = np.zeros(3); displacement[k] = step
    V_forward = multipole_potential(water_A_mbis, plane_points + displacement)
    V_backward = multipole_potential(water_A_mbis, plane_points - displacement)
    field[:, k] = -(V_forward - V_backward) / (2 * step)
probe_energy = -0.7 * np.linalg.norm(field, axis=1)       # hartree, best-oriented probe of 0.7 e a0
probe_energy = np.where(outside_mask, probe_energy, np.nan).reshape(grid_c2.shape)
plt.contourf(grid_c2 * BOHR_TO_ANGSTROM, grid_normal * BOHR_TO_ANGSTROM, probe_energy * KJ, 20)
plt.colorbar(label="kJ/mol"); plt.gca().set_aspect("equal"); plt.show()
```
""", label="Hint: code"),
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
water_gdma = read_punch(ROOT / "data/examples/h2o_gdma_Z4_L5.mom")
water_bsisa = read_punch(ROOT / "data/examples/h2o_bsisa_L4.mom")
print("site   method    |Q_0|    |Q_1|    |Q_2|    |Q_3|    |Q_4|")
for name, model in (("GDMA", water_gdma), ("BS-ISA", water_bsisa), ("MBIS", water_A_mbis), ("L-ISA", water_A_lisa)):
    for site in (0, 1):
        magnitudes = rank_magnitudes(model.Q[site], 4)
        print(f"{model.labels[site]:5s}  {name:7s} " + " ".join(f"{x:8.3f}" for x in magnitudes))
print("\nNote: the GDMA and BS-ISA files are for a different water geometry and basis set (see data/examples/README.md).")
text = write_punch(water_A_mbis, MINE / "h2o_A_mbis_orient.mom", style="orient", title=f"water A, MBIS, PBE0/{BASIS}")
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
    radii = np.array([VDW_ANGSTROM[label.rstrip("0123456789")] for label in model.labels]) / BOHR_TO_ANGSTROM
    out = []
    for scale in scales:
        for site in range(model.nsite):
            sphere_points = model.positions[site] + scale * radii[site] * fibonacci_sphere(n)
            out.append(sphere_points[outside_vdw(model, sphere_points, scale=scale - 1e-9)])
    return np.vstack(out)

fit_points = esp_points(water_A_mbis)
V_reference = multipole_potential(water_A_mbis, fit_points)
print(f"{len(fit_points)} fitting points; rms reference potential {np.sqrt(np.mean(V_reference**2)):.4f} E_h/e")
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
**What to do.**

* `charges_only`: keep only rank 0 of the model; the models have a method that truncates them (Section 3).
* `fit_charges`: build the matrix $M$ with $M_{ia} = 1/|\mathbf r_i - \mathbf R_a|$ (one row per point, one column per
  site); build the $(n+1)\times(n+1)$ matrix of the linear system above, with $M^{\mathsf T}M$ in the top-left block and
  ones in the last row and column; solve it for the charges and $\lambda$; return the charges as a new model.
* Then compute the rms of `multipole_potential(model, fit_points) - V_reference` for both sets of charges.

**Useful objects.** `fit_points` (bohr) and `V_reference` (hartree/$e$) are the points and the potential to fit (from the
cell above). `model.positions` are the sites, `model.nsite` their number, `model.truncate(0)` keeps only the charges.
`np.linalg.solve(K, b)` solves $K x = b$. `SiteMultipoles.from_point_charges(charges, positions, labels=...)` turns a
list of charges into a model.
""", label="Hint: what to do"),
hint(r"""
```python
def charges_only(model):
    return model.truncate(0)

def fit_charges(model, points, V, total=0.0):
    n = model.nsite
    M = 1.0 / np.linalg.norm(points[:, None, :] - model.positions[None, :, :], axis=2)   # (points, sites)
    K = np.zeros((n + 1, n + 1))
    K[:n, :n] = M.T @ M
    K[:n, n] = K[n, :n] = 1.0                                       # the total-charge constraint
    solution = np.linalg.solve(K, np.r_[M.T @ V, total])
    return SiteMultipoles.from_point_charges(solution[:n], model.positions, labels=model.labels)
```
""", label="Hint: code"),
hint(r"""
Charges fitted to the potential reproduce it better at their fitting points than the AIM charges alone, by
construction. But they are a compromise: they absorb the atomic higher moments, and they change with the choice of points
(Exercise 8.2). AIM charges describe atoms; fitted charges describe a potential.
""", label="Analysis (open after you have tried the exercise)"),
md(r"""
> **Exercise 8.2.** ESP-fitted charges depend on the reference potential and on the choice of points. (a) Repeat the
> fit with the L-ISA model (`water_A_lisa`) as the reference: do the fitted charges change? (b) Refit to the MBIS
> potential with the points on the shells `scales=(1.2, 1.4)` and on `scales=(2.5, 3.0, 3.5)`. How much do the charges
> change? Why are the charges of buried atoms in larger molecules notoriously ill-determined by such fits [10]?
"""),
hint(r"""
**What to do.** (a) Compute the L-ISA potential at the same fitting points and fit charges to it with your `fit_charges`.
(b) Make new sets of fitting points with other shells, compute the MBIS potential on each, fit, and compare the charges
with those of Exercise 8.1.

**Useful objects.** `esp_points(model, scales=...)` makes fitting points on the shells `scales` × van der Waals radius.
`fit_charges` from Exercise 8.1; `.Q[:, 0]` of the result are the fitted charges.
""", label="Hint: what to do"),
hint(r"""
```python
# (a)
print(fit_charges(water_A_mbis, fit_points, multipole_potential(water_A_lisa, fit_points)).Q[:, 0])
# (b)
for scales in [(1.2, 1.4), (1.4, 1.6, 1.8, 2.0), (2.5, 3.0, 3.5)]:
    points = esp_points(water_A_mbis, scales=scales)
    fitted = fit_charges(water_A_mbis, points, multipole_potential(water_A_mbis, points))
    print(scales, np.round(fitted.Q[:, 0], 3))
```
""", label="Hint: code"),
hint(r"""
The potential far away is dominated by the low molecular moments (here the dipole): many different charge sets give the
same dipole, so far-away points do not pin down individual charges. An atom deep inside a molecule is far from every
fitting point, and its charge is barely determined by the fit.
""", label="Analysis (open after you have tried the exercise)")]

# =============================================================================
cells += [md(r"""
## 9. Testing your code

Every function in `dmtools` is tested against results that are known exactly, in `tests/`. For example,
`tests/test_interaction.py` checks that the multipole energy of two sets of point charges converges to the Coulomb sum,
and `tests/test_moments.py` checks the shift formula against brute-force moments of point charges. Run them all from a
terminal in the repository with `pytest -charge tests` (a few seconds).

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
        charges_A, charges_B = charges_only(water_A_mbis), charges_only(water_B_mbis)
    except Exception:
        print("write charges_only in Exercise 8.1 first"); return
    if charges_A is None:
        print("write charges_only in Exercise 8.1 first"); return
    U = interaction_energy(charges_A, charges_B)
    assert np.isclose(U, interaction_energy(water_A_mbis, water_B_mbis, lmax=0))
    assert np.isclose(U, point_charge_energy(water_A_mbis.Q[:, 0], water_A_mbis.positions, water_B_mbis.Q[:, 0], water_B_mbis.positions))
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
**What to do.** Write a function whose name starts with `test_`. Inside it: (1) build the TIP3P charges on the nuclei of
water A; (2) compute their potential at the fitting points; (3) fit charges to that potential with `fit_charges`;
(4) `assert` that the fitted charges equal the TIP3P charges to within rounding error. Then call it.

**Useful objects.** `SiteMultipoles.from_point_charges([-0.834, 0.417, 0.417], water_A_mbis.positions)` is the TIP3P model
on water A; `esp_points(water_A_mbis)` the fitting points; `np.allclose(a, b, atol=1e-8)` compares two arrays.
""", label="Hint: what to do"),
hint(r"""
```python
def test_fit_charges_recovers_point_charges():
    tip3p_charges = SiteMultipoles.from_point_charges([-0.834, 0.417, 0.417], water_A_mbis.positions)
    points = esp_points(water_A_mbis)
    fitted = fit_charges(water_A_mbis, points, multipole_potential(tip3p_charges, points))
    assert np.allclose(fitted.Q[:, 0], tip3p_charges.Q[:, 0], atol=1e-8)
    print("test passed")

test_fit_charges_recovers_point_charges()
```
""", label="Hint: code"),
hint(r"""
A test with a known answer, here charges that can be recovered exactly, checks the whole fitting function at once. If it
fails, the error is in the code, not in the physics.
""", label="Analysis (open after you have tried the exercise)"),
md(r"""
### Where next?

* Put your functions in a file (for example `my_tools.py` next to the notebooks) and import them.
* Turn a workflow into a script with `argparse`, like those in `scripts/`, to run it for many molecules.
* Add tests for anything you would be embarrassed to get wrong.
* Read `docs/code_guide.md` before changing `dmtools` itself; run `pytest -charge tests` after every change.
""")]

# =============================================================================
cells += [md(r"""
## Solutions

Try the exercises first. Each solution is collapsed; click to expand. Numbers are for the stored aug-cc-pVTZ data.
"""),
solution("2.1", r"""
```python
Q = np.zeros((1, harmonics.ncomp(1))); Q[0, harmonics.index(1, 0)] = 1.0
point_dipole = SiteMultipoles(["dipole"], np.zeros((1, 3)), Q, 1)
for r in (2.0, 5.0, 10.0):
    points = np.array([[0, 0, r], [r, 0, 0]])
    print(r, multipole_potential(point_dipole, points), [1 / r**2, 0.0])
```
On the axis $V = 1/r^2$; in the equatorial plane $V = 0$. In Stone's convention $Q_{10} = \mu_z$ and
$I_{10}(\mathbf r) = z/r^3 = \cos\theta/r^2$.
"""),
solution("3.1", r"""
```python
rng = np.random.default_rng(1)
for _ in range(3):
    displacement = rng.normal(size=3)
    moments = water_A_mbis.total(com_water_A + displacement, 2).Q[0]
    print(np.round(moments[:4], 6), np.round(moments[4:9], 4))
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
step = 1e-3
field = np.zeros((len(plane_points), 3))
for k in range(3):
    displacement = np.zeros(3); displacement[k] = step
    field[:, k] = -(multipole_potential(water_A_mbis, plane_points + displacement)
                    - multipole_potential(water_A_mbis, plane_points - displacement)) / (2 * step)
probe_energy = np.where(outside_mask, -0.7 * np.linalg.norm(field, axis=1), np.nan).reshape(grid_c2.shape)
plt.contourf(grid_c2 * BOHR_TO_ANGSTROM, grid_normal * BOHR_TO_ANGSTROM, probe_energy * KJ, 20); plt.colorbar(label="kJ/mol")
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
    charges = np.linalg.solve(K, np.r_[M.T @ V, total])[:n]
    return SiteMultipoles.from_point_charges(charges, model.positions, labels=model.labels)

fitted = fit_charges(water_A_mbis, fit_points, V_reference)
for name, model in (("MBIS charges", charges_only(water_A_mbis)), ("fitted", fitted)):
    rms = np.sqrt(np.mean((multipole_potential(model, fit_points) - V_reference)**2))
    print(f"{name:13s} q = {np.round(model.Q[:, 0], 3)}   rms error {rms:.4f} E_h/e")
```
MBIS charges: $q_{\rm O} = -0.874$, rms error 0.0065; fitted: $q_{\rm O} = -0.691$, rms error 0.0038 $E_h/e$ (the rms
reference potential is 0.020). The fitted charges reproduce the potential better *at these points*, because that is
what they were fitted to; the MBIS charges describe the atoms, and need their higher moments to reproduce the potential.
Neither set is "right": charges are not observables, and a charges-only model is a compromise whichever way it is made.
"""),
solution("8.2", r"""
```python
print("L-ISA reference:", np.round(fit_charges(water_A_mbis, fit_points,
                                                multipole_potential(water_A_lisa, fit_points)).Q[:, 0], 3))
for scales in [(1.2, 1.4), (1.4, 1.6, 1.8, 2.0), (2.5, 3.0, 3.5)]:
    points = esp_points(water_A_mbis, scales=scales)
    print(scales, np.round(fit_charges(water_A_mbis, points, multipole_potential(water_A_mbis, points)).Q[:, 0], 3))
```
(a) With the L-ISA potential as the reference the fitted charges are the same to three decimals ($-0.691$, 0.346,
0.345): outside the molecule the two models give almost the same potential (Notebook 2), so the fit cannot tell them
apart. (b) The fitted O charge moves from $-0.698$ (close points) to $-0.675\,e$ (far points): small for water, but water has
no buried atoms. Close points emphasise the
atomic higher moments (which charges try to mimic); far points see mostly the molecular dipole, which many charge sets
reproduce equally well. For buried atoms the fit is nearly singular: this is why RESP adds restraints that pull such
charges towards zero [10].
"""),
solution("9.1", r"""
```python
def test_fit_charges_recovers_point_charges():
    tip3p_charges = SiteMultipoles.from_point_charges([-0.834, 0.417, 0.417], water_A_mbis.positions,
                                                      labels=water_A_mbis.labels)
    points = esp_points(water_A_mbis)
    fitted = fit_charges(water_A_mbis, points, multipole_potential(tip3p_charges, points))
    assert np.allclose(fitted.Q[:, 0], tip3p_charges.Q[:, 0], atol=1e-8)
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

write(HERE.parent / "5_in_progress" / "04_workflows_with_dmtools.ipynb", cells)
