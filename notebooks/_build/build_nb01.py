"""Build notebooks/3_computational/01_multipoles_psi4_hortonpart.ipynb.  Run: python notebooks/_build/build_nb01.py

Conventions for the notebook text: every code cell is preceded by a short "what and why" note; "Your turn"
cells ask students to write or change code; hints sit directly below each exercise; solutions and references
are at the end. References carry an invisible <!-- CHECK-REF --> tag (search for it to verify citations).
"""

from pathlib import Path

from nbtools import code, hint, md, solution, write

HERE = Path(__file__).resolve().parent
cells = []

# =============================================================================
cells += [md(r"""
# Notebook 1: From an XYZ file to total and distributed multipoles

**Distributed multipole models with Psi4 and horton-part.** Notation: A. J. Stone, *The Theory of
Intermolecular Forces*, 2nd ed. [1], throughout. Atomic units unless stated.

**Why multipoles?** The electrostatic interaction between molecules is the longest-ranged and often the largest
part of the intermolecular energy. To model it, for example in a force field, we need a compact description of each
molecule's charge distribution: its multipole moments. This notebook shows how to obtain them from a quantum-chemical
calculation, either about a single centre or distributed over the atoms. Notebooks 2 and 3 then test how good these
models are.

In this notebook you will

1. recall how the multipole moments $Q_{l\kappa}$ of a charge distribution are defined (Stone's notation);
2. take a molecule from an XYZ file, run a DFT calculation with **Psi4**, and obtain its *total*
   (single-centre) multipole moments up to rank 4;
3. pass the wavefunction to **horton-part** and partition the electron density into atoms with
   several *stockholder* methods (MBIS, L-ISA, ISA, GISA), giving *distributed* multipoles;
4. check that the distributed moments add up to the total moments, and compare the methods.

**Time:** about 3 hours. **Compute:** a few minutes for water with aug-cc-pVTZ (about a minute with aug-cc-pVDZ).

**How to use this notebook.** Run the cells in order. Cells marked **Your turn** ask you to write or change code;
each exercise has a collapsed hint below it, and worked solutions are at the end.

**Two ways to run.** With the full `dmtut` environment the notebook runs everything (`RUN_MODE = "compute"`).
Without Psi4/horton-part it uses stored results (`RUN_MODE = "precomputed"`) and skips the few cells
that need a wavefunction. `RUN_MODE = "auto"` picks for you.
"""),
md(r"""
### Set-up

**What:** imports, the choices you can change, and the folders for results. **Why:** everything below reads these
settings, so changing the molecule (`XYZ`), the basis set or the list of methods here changes the whole notebook.

* `XYZ`: the molecule. Any file in `data/xyz/` works, including the 22 S22 dimers' monomers in `data/xyz/s22/`.
* `FUNCTIONAL`, `BASIS`: the level of theory. The default (`"auto"`) is `aug-cc-pvtz`, the basis of the stored data;
  if its stored results are not there yet (precomputed mode), `aug-cc-pvdz`. `aug-cc-pvdz` is faster in compute mode.
* `LMAX`: the highest multipole rank computed (4 = hexadecapole).
* `METHODS`: the horton-part partitioning methods to run (Section 6).

In compute mode your results go to `data/moments/`; the stored results in `data/precomputed/` are never overwritten.
"""),
code(r"""
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path.cwd().resolve()                      # find the repository root
while not (ROOT / "pyproject.toml").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent

from dmtools import harmonics
from dmtools.geometry import Geometry
from dmtools.io_formats import from_json, read_punch, to_json, write_punch
from dmtools.moments import rank_magnitudes, shift
from dmtools.references import basis_code, lookup_grac, store_grac, stored_basis
from dmtools.units import BOHR_TO_ANGSTROM, EA0_TO_DEBYE, HARTREE_TO_EV

# ---- choices you can change ------------------------------------------------
RUN_MODE = "auto"                                # "compute", "precomputed" or "auto"
XYZ = ROOT / "data/xyz/h2o_B_s22_2.xyz"          # water molecule B of the S22 water dimer
FUNCTIONAL = "pbe0"
BASIS = "auto"                                   # "auto", "aug-cc-pvtz" (default data) or "aug-cc-pvdz" (fast)
LMAX = 4                                         # highest rank of the multipoles
METHODS = ["mbis", "lisa", "isa", "gisa"]        # horton-part partitioning methods
# ------------------------------------------------------------------------------

def _have(*modules):
    try:
        for module in modules:
            __import__(module)
        return True
    except ImportError:
        return False

HAVE_PSI4, HAVE_HORTON = _have("psi4"), _have("horton_part")
HAVE_GRID = _have("iodata", "grid", "gbasis")
if RUN_MODE == "auto":
    RUN_MODE = "compute" if (HAVE_PSI4 and HAVE_HORTON) else "precomputed"
COMPUTE = RUN_MODE == "compute"

if BASIS == "auto":                              # aug-cc-pVTZ, unless only aug-cc-pVDZ data are stored
    BASIS = "aug-cc-pvtz" if COMPUTE else stored_basis(ROOT)
CODE = basis_code(BASIS)                         # short tag used in file names, e.g. "avtz"

# Read in the data for this system into the Geometry object:
molecule = Geometry.from_xyz(XYZ)

TAG = f"{molecule.name}_{CODE}"
STORED = ROOT / "data/precomputed"               # stored results (read-only)
MINE = ROOT / "data/moments"                     # your own results
RESULTS = MINE if COMPUTE else STORED
MINE.mkdir(parents=True, exist_ok=True)
if COMPUTE:
    from dmtools import horton_driver as hd
    from dmtools import psi4_driver as pd
    psi4 = pd.setup(memory="4 GB", output_file=str(MINE / f"{TAG}_psi4.out"))
elif not (STORED / f"{TAG}_total.json").exists():
    raise FileNotFoundError(f"no stored results for {TAG}; try BASIS = 'auto'")
print(f"RUN_MODE = {RUN_MODE}  (Psi4: {HAVE_PSI4}, horton-part: {HAVE_HORTON}, grid tools: {HAVE_GRID})")
print(f"molecule {molecule.name}: {FUNCTIONAL}/{BASIS}; results in {RESULTS.relative_to(ROOT)}/{TAG}_*")
"""),
hint(r"""
The set-up cell handles files and folders with Python's standard `pathlib` module. A `Path` object stands for a
location on disk and knows how to work with it, so we never glue file names together as strings. The pieces used in
these notebooks:

| code | what it does | example here |
|---|---|---|
| `Path.cwd()` | the folder the notebook is running in | `notebooks/3_computational/` |
| `.resolve()` | the full, absolute path (no `..`, no symbolic links) | `/Users/you/.../distributed_multipoles_tutorial/notebooks` |
| `.parent` | the folder one level up | used to climb from `notebooks/3_computational/` to the repository root |
| `p / "a/b.xyz"` | join paths with `/` (works the same on macOS, Linux and Windows) | `XYZ = ROOT / "data/xyz/h2o_B_s22_2.xyz"` |
| `.exists()` | is there a file or folder at this path? | finding the root; checking for stored results |
| `.mkdir(parents=True, exist_ok=True)` | create a folder (and its parents); no error if it is already there | `MINE.mkdir(...)` |
| `.read_text()` | open the file, read it as text, close it | `print(XYZ.read_text())` in Section 2 |
| `.name`, `.stem`, `.suffix` | `"h2o_B_s22_2.xyz"`, `"h2o_B_s22_2"`, `".xyz"` | `Geometry.from_xyz` names the molecule `XYZ.stem` |
| `.with_suffix(".mom")` | the same path with another extension | writing the `.mom` file next to the `.json` |
| `.relative_to(ROOT)` | the path written relative to another one | the short paths printed above |
| `str(p)` | the path as plain text, for functions that want a string | `pd.setup(output_file=str(...))` |

**How the repository root is found.** The loop

```python
ROOT = Path.cwd().resolve()
while not (ROOT / "pyproject.toml").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
```

starts in the current folder and climbs one level at a time until it finds `pyproject.toml`, the file that marks the
top of the repository. (`ROOT != ROOT.parent` stops it at the top of the disk, where a folder is its own parent.) So the
notebook works wherever you start Jupyter, and every other path is built from `ROOT`.

Most functions in `dmtools`, and Python's own `open()`, accept a `Path` wherever they accept a file name.
""", label="Python aside: paths and files with pathlib")]

# =============================================================================
cells += [md(r"""
## 1. Multipole moments in Stone's notation

A molecule's **total charge density** is that of its nuclei minus that of its electrons,

$$\rho(\mathbf r) = \sum_a Z_a\,\delta(\mathbf r-\mathbf R_a) - \rho_e(\mathbf r).$$

Its **multipole moments** about an origin $O$ are (Stone, §2.3)

$$Q_{l\kappa} = \int \rho(\mathbf r)\, R_{l\kappa}(\mathbf r - \mathbf O)\, d^3r ,$$

where the $R_{l\kappa}$ are the **regular solid harmonics** with Racah normalisation, in real form:
$R_{l0}(\mathbf r) = r^l P_l(\cos\theta)$, and for $m>0$ a cosine-like ($\kappa = mc$) and a sine-like
($\kappa = ms$) partner. Within each rank $l$ there are $2l+1$ components, stored in the order
$0, 1c, 1s, 2c, 2s, \dots$. Rank 0 is the charge, rank 1 the dipole, rank 2 the quadrupole, rank 3 the
octupole and rank 4 the hexadecapole. Units: $e\,a_0^l$.

Outside the charge distribution the electrostatic potential is (Stone, eq. 2.4.4)

$$V(\mathbf r) = \sum_{l\kappa} Q_{l\kappa}\, I_{l\kappa}(\mathbf r - \mathbf O),\qquad I_{l\kappa}(\mathbf r) = \frac{R_{l\kappa}(\mathbf r)}{r^{2l+1}} .$$

**What:** print the polynomials $R_{l\kappa}$ for $l\le 2$, generated exactly by `dmtools.harmonics`.
**Why:** these polynomials *are* the definition of the moments; every number in this notebook is an integral of the
charge density times one of them. Seeing them makes the link to the Cartesian moments below concrete.
"""),
code(r"""
def polynomial_string(l, order=0, cos_sin=""):
    terms = []
    for (i, j, k), coefficient in sorted(harmonics.solid_harmonic_coeffs(l, order, cos_sin).items(), reverse=True):
        monomial = "".join(axis + (f"^{power}" if power > 1 else "") for axis, power in zip("xyz", (i, j, k)) if power)
        terms.append(f"{coefficient:+.4f} {monomial or '1'}")
    return "  ".join(terms)

for label in harmonics.labels(2):
    print(f"R_{label:<4s} = {polynomial_string(*harmonics.parse_label(label))}")
"""),
md(r"""
**Analysis.** Each $R_{l\kappa}$ is a polynomial of degree $l$ in $x, y, z$. $R_{00} = 1$ gives the charge. The three
$R_{1\kappa}$ are simply $z$, $x$ and $y$, so the rank-1 moments are the dipole components, stored in the order
$(\mu_z, \mu_x, \mu_y)$. The five $R_{2\kappa}$ are quadratic, and none of them contains $r^2 = x^2 + y^2 + z^2$:
$R_{20} = z^2 - \tfrac12(x^2 + y^2)$, for example, has zero Laplacian. That is the polynomial form of "traceless": a
rank-2 moment carries no spherical part $\int\rho\,r^2$. The factors $\sqrt3$ and $\sqrt3/2$ come from Racah's
normalisation. They are why Stone's moments differ from the Cartesian ones by simple factors, as the next cell shows.
"""),
md(r"""
The Cartesian moments you may know are $q$, $\mu_\alpha = \int\rho\, r_\alpha$ and the traceless
quadrupole $\Theta_{\alpha\beta} = \tfrac12\int\rho\,(3r_\alpha r_\beta - r^2\delta_{\alpha\beta})$.
From the table above (Stone, App. B):

$$Q_{10}=\mu_z,\; Q_{11c}=\mu_x,\; Q_{11s}=\mu_y;\qquad
Q_{20}=\Theta_{zz},\; Q_{21c}=\tfrac{2}{\sqrt3}\Theta_{xz},\; Q_{21s}=\tfrac{2}{\sqrt3}\Theta_{yz},\;
Q_{22c}=\tfrac{1}{\sqrt3}(\Theta_{xx}-\Theta_{yy}),\; Q_{22s}=\tfrac{2}{\sqrt3}\Theta_{xy}.$$

> **Exercise 1.1.** Use the polynomial for $R_{21c}$ printed above, and the definition of
> $\Theta_{xz}$, to derive the factor $2/\sqrt3$ in $Q_{21c}=\tfrac{2}{\sqrt3}\Theta_{xz}$.
"""),
hint(r"""
**What to do.** A pencil-and-paper derivation; no code.

Write both quantities as integrals over $\rho$: $Q_{21c} = \int\rho\,R_{21c}$, and evaluate
$\Theta_{xz}$ from its definition. The $r^2\delta_{\alpha\beta}$ term does not contribute to an
off-diagonal element. Then eliminate $\int\rho\,xz$.
""", label="Hint: what to do"),
md(r"""
**Origin dependence.** Moving the origin mixes lower ranks into higher ones
($\mathbf{Q}'_1 = \boldsymbol\mu + q\,\mathbf d$, and so on). Only the *first non-vanishing* moment is
independent of the origin: for a neutral molecule, the dipole. We use the **centre of mass (COM)** as
the origin of the single-centre expansion. This is a convention, not physics.
""")]

# =============================================================================
cells += [md(r"""
## 2. From an XYZ file to a Psi4 molecule

An XYZ file contains element symbols and Cartesian coordinates in ångström. `dmtools` stores them in
bohr. The molecule here is water B, cut from the S22 water dimer [2]: it keeps the coordinates it has
*in the dimer*, which is what we need in Notebook 3.

**What:** print the file, the bond lengths and angle, and the input block that will be given to Psi4.
**Why:** always look at a geometry before computing with it. The Psi4 block shows us how the molecular frame is
fixed: the `no_com` and `no_reorient` commands tell Psi4 not to change the molecular geometry.
"""),
code(r"""
# print the geometry from the path to the XYZ file:
print(XYZ.read_text())

# The geometry is stored in bohr, so convert to angstrom.
# Here molecule is a Geometry object (dmtools.geometry), defined from XYZ in the set-up cell above.
coords = molecule.coords_angstrom

# Now some calculations to determine internal geometry parameters:
r_OH1, r_OH2 = np.linalg.norm(coords[1] - coords[0]), np.linalg.norm(coords[2] - coords[0])
angle_HOH = np.degrees(np.arccos((coords[1] - coords[0]) @ (coords[2] - coords[0]) / (r_OH1 * r_OH2)))
print(f"O-H = {r_OH1:.4f}, {r_OH2:.4f} A;  H-O-H = {angle_HOH:.2f} deg;  COM = {molecule.center_of_mass() * BOHR_TO_ANGSTROM} A")

# Finally, print the Psi4 molecule specification from molecule:
print("\nPsi4 molecule block:\n" + molecule.psi4_string())
"""),
md(r"""
**Analysis.** The two O–H bonds are equal (0.959 Å) and the angle is 104.6°, close to the experimental gas-phase
geometry of water (0.957 Å, 104.5°). The coordinates are not centred on the molecule. The centre of mass is at
$x \approx 1.39$ Å, close to the oxygen (which is 16 times heavier than a hydrogen), because water B keeps its place in
the dimer. The two H atoms differ only in the sign of $z$, so the plane $z = 0$ is a mirror plane of the molecule in this
frame; Section 4 will show which moments that makes vanish. The Psi4 block gives the same coordinates in bohr
(1 Å = 1.8897 bohr).
"""),
md(r"""
The Psi4 block fixes the frame. Without them Psi4 would move the molecule to its centre of mass
(`no_com` prevents this), rotate it to its principal axes (`no_reorient`), and use point-group
symmetry (`symmetry c1` turns it off). Then Psi4, horton-part and the dimer geometries would no longer
share one set of axes.

*Why `symmetry c1`, when `no_reorient` already keeps the axes?* With symmetry switched on, Psi4 looks for the point
group the molecule has *in the given orientation*. A monomer cut from a dimer is rarely aligned with its own symmetry
elements, so the group found is usually a small subgroup. Psi4 may also nudge the coordinates slightly to make that
symmetry exact. The orbitals are then classified by irreducible representation, and the occupation of each
representation is tracked separately, which matters for the cation of the ΔSCF ionization energy used by the
asymptotic correction (Section 3). `symmetry c1` avoids all of this: the geometry is used exactly as given, and the
orbitals and the density written to the fchk file are in one block, as horton-part expects.

> **Exercise 2.1.** Why would a silent reorientation corrupt the *distributed* multipoles of molecule B
> when they are later combined with those of molecule A in Notebook 3, even though the energy of B
> alone is unchanged?
"""),
hint(r"""
**What to do.** A short written answer; no code.

Which quantities in a `SiteMultipoles` object depend on the choice of axes, and which do not? The
interaction energy of A and B depends on their *relative* position and orientation.
""", label="Hint: what to do"),
md(r"""
> **Exercise 2.2 (Your turn).** Load the ammonia monomer A of the S22 ammonia dimer
> (`data/xyz/s22/s22_01_ammonia_dimer_A.xyz`) as a `Geometry`, print its three N–H bond lengths and its centre of
> mass in ångström, and print the Psi4 block for it.
"""),
code(r"""
# Your turn (Exercise 2.2)
"""),
hint(r"""
**What to do.** Read the ammonia XYZ file into a `Geometry` object, exactly as the set-up cell does for water. Then
compute the three N–H distances from the coordinates in ångström, the centre of mass, and the Psi4 block.

**Useful objects.** `Geometry.from_xyz(path)` reads the file; the object has `.coords_angstrom` (one row per atom; N is
atom 0), `.symbols`, `.center_of_mass()` (bohr; multiply by `BOHR_TO_ANGSTROM`) and `.psi4_string()`.
`np.linalg.norm(vector)` is the length of a vector.
""", label="Hint: what to do"),
hint(r"""
```python
ammonia = Geometry.from_xyz(ROOT / "data/xyz/s22/s22_01_ammonia_dimer_A.xyz")
coords = ammonia.coords_angstrom
print(ammonia.symbols, [np.linalg.norm(coords[i] - coords[0]) for i in (1, 2, 3)])
print(ammonia.center_of_mass() * BOHR_TO_ANGSTROM)
print(ammonia.psi4_string())
```
""", label="Hint: code"),
hint(r"""
Like water, the ammonia monomer keeps its dimer coordinates: its centre of mass is not at the origin, and no axis
is special. Its N–H bonds differ by about 0.002 Å because one H takes part in the hydrogen bond in the dimer. The S22
monomers are not idealised, and that does not matter, provided the *same* geometry is used everywhere: in Psi4, in
horton-part and in the SAPT(DFT) reference.
""", label="Analysis (open after you have tried the exercise)")]

# =============================================================================
cells += [md(r"""
## 3. Level of theory: PBE0 [12] with an asymptotic correction (GRAC [3])

Higher multipole moments, and the potential outside the molecule, depend on the *tail* of the density,
which decays as $e^{-2\sqrt{2I}\,r}$, with $I$ the ionisation potential. Standard functionals have the wrong
exchange–correlation potential far from the molecule, so their tails are wrong. An **asymptotic correction** (AC)
repairs this; we use the **GRAC** scheme [3], as SAPT(DFT) does, so that our monomer densities are consistent with
the reference energies of Notebook 3.

### Why an asymptotic correction? A picture for helium

The three figures below show the exchange–correlation potential $v_{\rm xc}(r)$ of the helium atom against the
distance $r$ from the nucleus [17]. The black line is a near-exact potential, obtained from an accurate Brueckner
doubles (BD) density with the multiplicative Kohn–Sham (MKS) method of Allen and Tozer [18]; the blue line is the potential of a typical gradient-corrected functional, HCTH407 [19].

<img src="../figures/he_vxc_1_exact_vs_hcth407.png" width="460">

**Two things are wrong with the approximate potential.** (i) Far from the atom it decays to zero *exponentially*,
like the density, whereas the exact potential decays as $-1/r$: an electron that leaves a neutral atom sees the
hole it left behind. (ii) In the region where the density is (the "bulk", $r \lesssim 2\,a_0$ here) it is too
shallow, by an almost constant amount.

<img src="../figures/he_vxc_2_exact_shifted.png" width="460">

**The bulk error is a shift.** Move the exact potential up by a constant $\Delta$ (green arrows; dashed line) and it
lies on top of the approximate one in the bulk. A constant shift of the potential does not change the orbitals or the
density, only the orbital energies, by $\Delta$. This is why the approximate HOMO energy is too high,
$-\varepsilon_{\rm HOMO} \approx I - \Delta$, instead of the exact Kohn–Sham result $-\varepsilon_{\rm HOMO} = I$; and
it gives us $\Delta$ from quantities we can compute:
$$\Delta = I - |\varepsilon_{\rm HOMO}|,$$
with $I$ from a $\Delta$SCF calculation (energy of the cation minus that of the neutral molecule) and
$\varepsilon_{\rm HOMO}$ from the uncorrected functional. For helium with HCTH407, $\Delta \approx 0.3\,E_h$. Where the
two potentials differ is the outer region, where the approximate one has the wrong shape.

<img src="../figures/he_vxc_3_thfa_corrected.png" width="460">

**The correction.** Keep the approximate potential in the bulk, where its shape is right, and replace it in the outer
region by a potential with the right $-1/r$ shape, shifted by the same $\Delta$ so that the two pieces join smoothly.
The red line is the Tozer–Handy correction (THFA [20]), which uses the Fermi–Amaldi potential (it decays as $-1/r$)
outside; it follows the shifted exact potential almost everywhere. Since it is now close to the exact potential up to a constant, its
density, including the tail, is close to the exact one.

**GRAC**, used here and in Psi4 (`dft_grac_shift`), is the same idea with a different splice: the bulk potential is
shifted *down* by $\Delta$ and joined to an asymptotically correct (LB94-type) potential outside, so that the HOMO
energy itself becomes $-I$. Both need only $\Delta$, one number per molecule.

For a hybrid functional like PBE0 the problem is smaller: its 25% of exact exchange already decays as $-0.25/r$, so
$\Delta$ is smaller than for a pure GGA (about $0.13\,E_h$ for water, below, against about $0.3\,E_h$ for helium
with HCTH407), but still large enough to change the tail of the density, and with it the higher moments
(Further exercise 3).

The shift is cached, so the two extra calculations ($\Delta$SCF and the uncorrected HOMO energy) are done only once
per molecule and basis.

**What:** look up the GRAC shift for this molecule and basis, or compute it with `pd.grac_shift`. **Why:** the
next SCF calculation needs it, and so does SAPT(DFT); computing it once and caching it keeps them consistent.
"""),
code(r"""
grac_file_mine, grac_file_stored = MINE / "grac_shifts.json", ROOT / "data/reference/grac_shifts.json"
grac = lookup_grac(grac_file_mine, molecule.name, FUNCTIONAL, BASIS) or lookup_grac(grac_file_stored, molecule.name, FUNCTIONAL, BASIS)
if grac is None:
    if not COMPUTE:
        raise RuntimeError("no stored GRAC shift for this molecule and basis")
    t0 = time.time()
    grac = pd.grac_shift(molecule, FUNCTIONAL, BASIS)
    store_grac(grac_file_mine, molecule.name, grac)
    print(f"computed in {time.time() - t0:.1f} s")
GRAC = grac["shift"]
print(f"IP (Delta-SCF)  = {grac['IP']:.6f} E_h = {grac['IP'] * HARTREE_TO_EV:.3f} eV")
print(f"eps_HOMO        = {grac['eps_HOMO']:.6f} E_h = {grac['eps_HOMO'] * HARTREE_TO_EV:.3f} eV")
print(f"GRAC shift      = {GRAC:.6f} E_h = {GRAC * HARTREE_TO_EV:.3f} eV")
"""),
md(r"""
**Analysis.** The ΔSCF ionisation energy, 0.4632 $E_h$ = 12.61 eV, is close to the experimental first ionisation
energy of water (12.62 eV). The PBE0 HOMO eigenvalue, $-9.08$ eV, is 3.5 eV too shallow. In exact Kohn–Sham theory
$-\varepsilon_{\rm HOMO} = I$, so this 3.5 eV measures the error of the approximate exchange–correlation potential,
the same error as in the helium figures above. GRAC removes it: the bulk potential is shifted down by $I - |\varepsilon_{\rm HOMO}|$
and joined to a potential with the right $-1/r$ tail. After the correction the HOMO lies at about $-0.462\,E_h$, within
2 m$E_h$ of $-I$, and the density decays at the right rate (Notebook 5, Section 9).
""")]

# =============================================================================
cells += [md(r"""
## 4. Total (single-centre) multipole moments

### How we run Psi4

Psi4 [4] is driven from Python. `dmtools.psi4_driver.run_scf` and `total_moments` are thin wrappers; stripped of
bookkeeping, they do this:

```python
import psi4
psi4.set_memory("4 GB"); psi4.set_num_threads(4)
mol = psi4.geometry(molecule.psi4_string())          # molecule block from Section 2 (bohr, fixed frame)
psi4.set_options({"basis": "aug-cc-pvdz",        # one-electron basis set
                  "scf_type": "df",              # density-fitted SCF: fast and accurate
                  "dft_grac_shift": GRAC,        # asymptotic correction (Section 3)
                  "e_convergence": 1e-10, "d_convergence": 1e-9})
E, wfn = psi4.energy("pbe0", molecule=mol, return_wfn=True)   # the wavefunction object holds the density
psi4.oeprop(wfn, "MULTIPOLE(4)", title="DMTUT")  # moments up to rank 4 -> wfn.variable("DMTUT QUADRUPOLE"), ...
psi4.fchk(wfn, "water.fchk")                     # formatted checkpoint file for horton-part (Section 5)
```

The options you are most likely to change:

| Option | What it controls | Typical values |
|---|---|---|
| method in `psi4.energy` | Hamiltonian / functional | `"pbe0"`, `"b3lyp"`, `"hf"` |
| `basis` | basis set; diffuse (`aug-`) functions matter for moments | `aug-cc-pvdz`, `aug-cc-pvtz`, `d-aug-cc-pvtz` |
| `dft_grac_shift` | GRAC asymptotic correction (E$_h$) | $I - \lvert\varepsilon_{\rm HOMO}\rvert$, about 0.1–0.2 |
| `scf_type` | how two-electron integrals are handled | `df` (default here), `pk` (exact, slower) |
| `reference` | closed/open shell | `rks` (default), `uks` for radicals and cations |
| `e_convergence`, `d_convergence` | SCF convergence of energy and density | `1e-10`, `1e-9` (tight: moments need a converged density) |
| `dft_radial_points`, `dft_spherical_points` | DFT integration grid | `99`, `590` here |
| `MULTIPOLE(n)` in `oeprop` | multipole moments up to rank n (raw Cartesian, about (0,0,0)) | `MULTIPOLE(4)` |

In `dmtools` these are set by `run_scf(molecule, method, basis, grac_shift=..., options={...})`: anything in `options` is
passed straight to `psi4.set_options`. The molecule block always fixes the frame (`no_com`, `no_reorient`,
`symmetry c1`).

**What the next cell does:** run PBE0 + GRAC and get the moments. Psi4 reports *raw* Cartesian moments
$\int\rho\,x^iy^jz^k$ about its origin $(0,0,0)$; `dmtools` converts them exactly to $Q_{l\kappa}$ (each $R_{l\kappa}$ is
a polynomial) and moves them to the COM with the exact shift formula. **Why:** these are the *single-centre* moments,
the reference that the distributed moments must add up to (Section 8).
"""),
code(r"""
if COMPUTE:
    t0 = time.time()
    energy, wfn = pd.run_scf(molecule, FUNCTIONAL, BASIS, grac_shift=GRAC)
    total_moments = pd.total_moments(wfn, molecule, "COM", lmax=LMAX)
    total_moments.meta.update({"functional": FUNCTIONAL, "basis": BASIS, "grac_shift": GRAC, "energy": energy})
    to_json(total_moments, RESULTS / f"{TAG}_total.json")
    print(f"E(PBE0-GRAC) = {energy:.8f} E_h   [{time.time() - t0:.1f} s]")
else:
    total_moments = from_json(RESULTS / f"{TAG}_total.json")
    print(f"loaded {TAG}_total.json; E = {total_moments.meta.get('energy')}")
print(total_moments.table())
dipole_magnitude = np.linalg.norm(total_moments.Q[0, 1:4])
print(f"\n|mu| = {dipole_magnitude:.4f} e a0 = {dipole_magnitude * EA0_TO_DEBYE:.3f} D   (experiment: 1.855 D)")
"""),
md(r"""
**Analysis.** The molecule is neutral ($Q_{00} = 0$). $|\boldsymbol\mu| = 1.859$ D is within 0.2 % of the experimental
value (1.855 D), so PBE0-GRAC with aug-cc-pVTZ describes the charge distribution well. In the dimer frame many
components are exactly zero: $Q_{10}$, $Q_{21c}$, $Q_{21s}$, $Q_{30}$, $Q_{32c}$, $Q_{32s}$, $Q_{41c}$, $Q_{41s}$, $Q_{43c}$,
$Q_{43s}$. These are the components with $l - \kappa$ odd, which change sign under $z \to -z$, and $z = 0$ is a mirror
plane of the molecule in this frame. The magnitudes grow with rank: the octupole and hexadecapole components reach several
$e\,a_0^l$. Part of this growth comes from measuring all moments about one point, the COM, as we shall see.
"""),
md(r"""
**Symmetry.** In this frame (the S22 dimer frame) water's symmetry axis points in no special direction, so most
components are non-zero; only the mirror plane $z = 0$ happens to be aligned with the axes. Rotate the moments into a **standard frame**: the $C_2$ axis along $z$ (pointing
from the H atoms to O) and the molecule in the $xz$ plane. `SiteMultipoles.rotate` applies the real
rotation matrices $D^l$ rank by rank.

**What:** build the rotation matrix whose rows are the new axes, rotate the moments, and print them.
**Why:** in a frame adapted to the molecule's symmetry, many components must vanish. That is both a check on the
calculation and a way to understand which components carry information.
"""),
code(r"""
def standard_frame(geometry):
    O, H1, H2 = geometry.coords
    ez = O - 0.5 * (H1 + H2); ez /= np.linalg.norm(ez)
    ex = (H1 - H2) - ((H1 - H2) @ ez) * ez; ex /= np.linalg.norm(ex)
    return np.array([ex, np.cross(ez, ex), ez])     # rows: new axes

R_STD = standard_frame(molecule)
total_moments_std = total_moments.rotate(R_STD, center=total_moments.positions[0])
print(total_moments_std.table())
print("\nrank magnitudes |Q_l| (frame-independent):", np.round(rank_magnitudes(total_moments.Q)[0], 4),
      "\n                                   std frame:", np.round(rank_magnitudes(total_moments_std.Q)[0], 4))
"""),
md(r"""
**Analysis.** In the standard frame the table is much sparser: only the components with $\kappa = 0$, $2c$ and $4c$
remain (Exercise 4.1 asks why). The dipole is now a single number, $Q_{10} = \mu_z = -0.731\,e\,a_0$. It is negative
because $z$ points from the H atoms towards O, while the dipole points from the negative O end to the positive H end.
The rank magnitudes $|Q_l|$ are identical in the two frames: they are invariant under rotation, which makes them a
quick check that a rotation has been applied correctly. They also keep growing with $l$: 0.73, 2.12, 3.96 and 6.74.
"""),
md(r"""
> **Exercise 4.1.** In the standard frame only $Q_{l0}$ and $Q_{l\kappa}$ with $\kappa = 2c, 4c$ survive.
> Explain this using the $C_{2v}$ symmetry of water: which components change sign under the reflection
> $y\to-y$, and which under the $C_2$ rotation about $z$?
>
> **Exercise 4.2.** The quadrupole tensor $\Theta_{\alpha\beta}$ in the standard frame is printed below
> (converted from the $Q_{2\kappa}$ with `cartesian_rank2_from_spherical`). Check that it is traceless and diagonal,
> and that its elements agree with the $Q_{2\kappa}$ above.
"""),
hint(r"""
**What to do.** 4.1 is a short written argument. For 4.2, run the cell below and compare its output with the table of $Q_{2\kappa}$ printed above.

**4.1.** $R_{lmc} \propto \cos m\phi$ and $R_{lms} \propto \sin m\phi$, times a function of $r$ and
$\theta$. What does the reflection $y \to -y$ do to $\phi$? What does a rotation by $\pi$ about $z$ do to $\phi$?
A component can be non-zero only if it is unchanged by every symmetry operation of the molecule.

**4.2.** Use the relations in Section 1: the off-diagonal elements are proportional to $Q_{21c}$, $Q_{21s}$ and
$Q_{22s}$; the diagonal follows from $Q_{20}$, $Q_{22c}$ and $\Theta_{xx}+\Theta_{yy}+\Theta_{zz}=0$.
""", label="Hint: what to do"),
code(r"""
charge, dipole_vector, quadrupole_tensor = harmonics.cartesian_rank2_from_spherical(total_moments_std.Q[0])
print("q =", round(charge, 8), "\nmu (x, y, z) =", np.round(dipole_vector, 5), "e a0\nTheta =\n", np.round(quadrupole_tensor, 5), "e a0^2")
"""),
md(r"""
**Analysis.** The quadrupole tensor is diagonal in the standard frame and traceless ($1.890 - 1.779 - 0.112 = 0$). It
is large in the molecular plane along $x$ ($+1.89$, the direction of the H atoms) and out of the plane along $y$
($-1.78$, the direction of the O lone pairs), but almost zero along the symmetry axis ($-0.11$). Because $\Theta_{zz}$
is so small, water's quadrupole contributes little to the potential along its axis, an effect you will meet again in
Notebook 2.
"""),
md(r"""
**Origin dependence, numerically.** **What:** move the expansion origin from the COM to the O nucleus with the
exact shift formula, and compare the size of each rank. **Why:** to see Section 1's statement in numbers: the first
non-vanishing moment (here the dipole) is unchanged, the higher ones are not.
"""),
code(r"""
O_position = molecule.coords[0]
moments_about_O = shift(total_moments.Q[0], total_moments.positions[0] - O_position, LMAX)
print("rank   |Q_l| about COM   |Q_l| about O")
for l, (about_com, about_O) in enumerate(zip(rank_magnitudes(total_moments.Q[0]), rank_magnitudes(moments_about_O))):
    print(f"  {l}     {about_com:12.5f}    {about_O:12.5f}")
"""),
md(r"""
**Analysis.** The dipole, the first non-vanishing moment of a neutral molecule, does not change. The quadrupole changes
only slightly (2.1213 → 2.1195): the O nucleus is only 0.07 Å from the COM, and the change is the dipole times that
displacement. The octupole and hexadecapole change by 13 % and 24 %. Every higher moment picks up contributions from all
the lower ones, multiplied by powers of the displacement. Single-centre moments beyond the first non-vanishing one are
therefore meaningful only together with their origin.
"""),
md(r"""
> **Exercise 4.3 (Your turn).** The dipole is stored as $(Q_{10}, Q_{11c}, Q_{11s}) = (\mu_z, \mu_x, \mu_y)$. In the
> *dimer* frame (the original `total_moments`, not `total_moments_std`), build the Cartesian dipole vector $(\mu_x, \mu_y, \mu_z)$, and
> compute the angle between it and the $C_2$ axis of the molecule (the vector from the midpoint of the H atoms to O).
> What angle do you expect, and which way does the dipole point?
"""),
code(r"""
# Your turn (Exercise 4.3)
"""),
hint(r"""
**What to do.** (1) Take the rank-1 moments of `total_moments` (the molecule in its dimer frame) and reorder them into the
Cartesian vector $(\mu_x, \mu_y, \mu_z)$. (2) Build the $C_2$ axis: the vector from the midpoint of the two H atoms to
O, normalised. (3) The angle between the two follows from their dot product. Before you run it, decide which way you
expect the dipole to point: the physicist's dipole points from negative to positive charge.

**Useful objects.** `total_moments.Q[0]` holds the moments in Stone's order, so `Q[0, 1]`, `Q[0, 2]`, `Q[0, 3]` are
$\mu_z$, $\mu_x$, $\mu_y$. `molecule.coords` holds the nuclei (bohr) in the order O, H, H.
""", label="Hint: what to do"),
hint(r"""
```python
dipole_dimer_frame = total_moments.Q[0, [2, 3, 1]]                  # (mu_x, mu_y, mu_z)
O, H1, H2 = molecule.coords
c2_axis = O - 0.5 * (H1 + H2); c2_axis /= np.linalg.norm(c2_axis)   # from the H atoms towards O
cos_angle = dipole_dimer_frame @ c2_axis / np.linalg.norm(dipole_dimer_frame)
print(np.degrees(np.arccos(cos_angle)), "degrees")
```
""", label="Hint: code"),
hint(r"""
Symmetry fixes the direction of water's dipole along the $C_2$ axis, so its only real information is the magnitude and
the sense: from O towards the H atoms. The components $(\mu_x, \mu_y, \mu_z)$ depend on the frame, but the angle to a
molecular axis does not. Quantities defined relative to the molecule are the ones to compare between frames.
""", label="Analysis (open after you have tried the exercise)")]

# =============================================================================
cells += [md(r"""
## 5. Handing the wavefunction to horton-part

horton-part works with the **electron density on an integration grid**. We write the Psi4
wavefunction to a formatted checkpoint (`.fchk`) file. `iodata` reads the basis set and density matrix,
`qc-grid` builds an atom-centred Becke–Lebedev grid [14], and `gbasis` evaluates $\rho_e$ on it [16].

Two checks guard against the classic errors of this hand-over (wrong basis-function ordering or
normalisation): the density must integrate to $N$, and the moments integrated on the grid must equal
Psi4's.

**What:** write the fchk file, build the grid and the density on it (`hd.load_density`), and run the two checks.
**Why:** horton-part never sees Psi4 itself, only this density. If the hand-over is wrong, everything after it is
wrong, so we test it before partitioning.

The grid is built from three choices, which `load_density` exposes:

| Argument | What it controls | Values |
|---|---|---|
| `preset` | angular (Lebedev) points per radial shell, varying with distance from the nucleus | `"coarse"`, `"medium"`, `"fine"` (default), `"veryfine"`, `"ultrafine"`, `"insane"` |
| `nrad` | radial points per atom (exponential radial grid) | 150 (default); 200–300 for high-rank moments |
| `rmax` | outermost radial point (bohr) | 20 (default) |

Higher-rank moments weight the outer density by $r^l$, so they need finer grids than the charges do.
`scripts/convergence_study.py` tests this.
"""),
code(r"""
FCHK = RESULTS / f"{TAG}.fchk"
if COMPUTE:
    pd.write_fchk(wfn, FCHK)
density = None
if HAVE_GRID and FCHK.exists():
    from dmtools import horton_driver as hd
    t0 = time.time()
    density = hd.load_density(FCHK, preset="fine", nrad=150)
    print(f"grid: {density.grid.size} points; integral of rho = {density.nelectrons:.6f} (N = {molecule.nelectrons})"
          f"   [{time.time() - t0:.1f} s]")
    grid_moments_com = hd.grid_moments(density, total_moments.positions[0], LMAX)
    relative_difference = [np.linalg.norm(grid_moments_com.Q[0, l*l:(l+1)**2] - total_moments.Q[0, l*l:(l+1)**2]) / np.linalg.norm(total_moments.Q[0, l*l:(l+1)**2])
           for l in range(1, LMAX + 1)]
    print(f"total charge on the grid: {grid_moments_com.Q[0, 0]:+.1e};  relative difference grid vs Psi4, l = 1..4:",
          " ".join(f"{x:.1e}" for x in relative_difference))
else:
    print("skipped: needs the fchk file and iodata/qc-grid/gbasis (full environment)")
"""),
md(r"""
**Analysis.** The grid of about 23 000 points integrates the density to 9.999997 electrons, an error of $3\times10^{-6}$.
The moments integrated on the grid agree with Psi4's analytic ones to about $3\times10^{-5}$ for the dipole, and less
well as the rank increases ($10^{-3}$ for the hexadecapole). The factor $r^l$ weights the outer region, where the grid
points are sparse. Every atomic moment below is integrated on a grid like this one, so this is the level of numerical
noise to keep in mind. (The stored partitionings were made on their own grids; Notebook 5 studies the grid dependence.)
"""),
md(r"""
**What:** evaluate the electron density on a plane through the molecule and plot $\log_{10}\rho_e$.
**Why:** it shows what is being partitioned: a smooth density with cusps at the nuclei and an exponential tail.
The white contour, $\rho_e = 10^{-3}$ a.u., is a common definition of the molecular "surface".
"""),
code(r"""
if density is not None:
    # electron density in the molecular plane (standard frame: the xz plane)
    x = np.linspace(-4.0, 4.0, 161); z = np.linspace(-4.0, 4.0, 161)
    X, Z = np.meshgrid(x, z)
    plane = np.column_stack([X.ravel(), np.zeros(X.size), Z.ravel()])
    centre = total_moments.positions[0]
    points = centre + plane @ R_STD                 # standard frame -> lab frame
    rho = density.density_at(points).reshape(X.shape)
    atom_positions = (molecule.coords - centre) @ R_STD.T
    fig, ax = plt.subplots(figsize=(5.5, 5))
    cs = ax.contourf(X * BOHR_TO_ANGSTROM, Z * BOHR_TO_ANGSTROM, np.log10(np.maximum(rho, 1e-8)),
                     levels=np.arange(-6, 2.5, 0.5), cmap="viridis")
    ax.contour(X * BOHR_TO_ANGSTROM, Z * BOHR_TO_ANGSTROM, rho, levels=[1e-3], colors="w", linewidths=1.5)
    ax.plot(atom_positions[:, 0] * BOHR_TO_ANGSTROM, atom_positions[:, 2] * BOHR_TO_ANGSTROM, "r+", ms=12)
    fig.colorbar(cs, label=r"$\log_{10}\,\rho_e$ / a.u.")
    ax.set(xlabel="x / Å", ylabel="z / Å", title="electron density in the molecular plane\n" + r"(white contour: $\rho_e = 10^{-3}$ a.u.)")
    ax.set_aspect("equal"); plt.show()
"""),
md(r"""
**Analysis.** The density spans about eight orders of magnitude in this window. It peaks sharply at the nuclei (cusps),
and away from them the contours are almost evenly spaced on this logarithmic scale: the density decays exponentially. The
H nuclei sit in much lower density than the O nucleus. The $10^{-3}$ contour lies about 1.7–1.9 Å from the centre,
roughly the size water has in contact with other molecules. Nothing in the density marks where one atom ends and the
next begins, so any division into atoms needs a rule (Section 6).
""")]

# =============================================================================
cells += [md(r"""
## 6. Stockholder partitioning: atoms in molecules

There is no unique way to cut a molecular density into atoms: any $\rho_a(\mathbf r)$ with
$\sum_a\rho_a = \rho$ is allowed. **Stockholder** methods share out the density at each point in
proportion to *pro-atom* densities $\rho^0_a$:

$$\rho_a(\mathbf r) = w_a(\mathbf r)\,\rho(\mathbf r),\qquad w_a(\mathbf r) = \frac{\rho^0_a(\mathbf r)}{\sum_b\rho^0_b(\mathbf r)} .$$

The methods differ in how the pro-atoms are chosen:

| Method | Pro-atom $\rho^0_a$ | Reference |
|---|---|---|
| Hirshfeld | free, neutral atoms (fixed) | Hirshfeld 1977 [5] |
| ISA | spherical average of the AIM itself (iterated to self-consistency) | Lillestolen & Wheatley 2008 [6] |
| GISA | ISA, with $\rho^0_a$ expanded in Gaussians | Verstraelen et al. 2012 [7] |
| MBIS | a few Slater-type shells, one per atomic shell; parameters are physical | Verstraelen et al. 2016 [8] |
| L-ISA | linear expansion in basis functions, solved as a convex optimisation | Cheng, Cancès, Ehrlacher, Misquitta & Stamm 2025 [9] |
| BS-ISA (not in horton-part) | ISA with pro-atoms in a large auxiliary basis set (CamCASP) | Misquitta, Stone & Fazeli 2014 [10] |

The ISA family can all be derived by minimising a Kullback–Leibler divergence between $\rho_a$ and
$\rho^0_a$ [11] (see `notebooks/2_aim_introduction/A2_stockholder_kl.ipynb`, and `slides/kl_divergence_aim.pdf` in the parent
series). Because the ISA pro-atoms are as spherical as the molecule allows, the atomic high-rank moments
are small, and distributed expansions converge quickly.

The **distributed multipoles** of atom $a$ are taken about its own nucleus:
$Q^a_{l\kappa} = Z_a\delta_{l0} - \int \rho^e_a(\mathbf r) R_{l\kappa}(\mathbf r-\mathbf R_a)\,d^3r$.
""")]

# =============================================================================
cells += [md(r"""
## 7. Running horton-part

### How we run horton-part

horton-part [9] works on the density on a grid (Section 5). Each method is a Python class: `MBISWPart`, `ISAWPart`,
`GaussianISAWPart` (GISA) and `LinearISAWPart` (L-ISA). You create an object from the grid and the density, call
`do_all()`, and read the results from `part.cache`. The arguments you are most likely to change:

| Argument | What it controls | Typical values |
|---|---|---|
| `lmax` | highest rank of the atomic multipoles | 4 |
| `threshold` | convergence of the iterations (change in the pro-atom parameters) | `1e-8` here (default `1e-6`) |
| `maxiter` | maximum number of iterations | 500–1000 |
| `inner_threshold` | convergence of the inner optimisation (ISA, GISA, L-ISA) | `1e-8` |
| `basis_func` (L-ISA) | the basis for the pro-atoms | `data/lisa_bases/set2.json` (the BS-ISA basis; this tutorial's default, see Notebook 5), `"gauss"` (horton-part's own default, small), `"slater"` |
| `solver` (GISA, L-ISA) | how the pro-atom parameters are optimised | L-ISA: `"cvxopt"` (default), `"sc"` (self-consistent); GISA: `"quadprog"` |
| `grid_type` | integrate on atomic sub-grids (1, default) or the whole molecular grid | 1 |

Results: `part.cache["charges"]`, `part.cache["pure_multipoles"]` (Stone's order, nuclear charge included),
`part.cache["cartesian_multipoles"]`, and the convergence history (`"history_charges"`, `"history_entropies"`).
`dmtools.horton_driver.partition(density, method, lmax=..., **kwargs)` makes the same call and passes any extra keyword
argument (for example `basis_func="slater"`) to the class.

**What the next cell does:** call horton-part directly for MBIS, so you see exactly what goes in and what comes out.
**Why:** the wrapper used afterwards hides this; once you have seen it, you can change any option yourself.
"""),
code(r"""
if COMPUTE:
    import contextlib, io
    from horton_part import MBISWPart
    with contextlib.redirect_stdout(io.StringIO()):            # horton-part is chatty
        part = MBISWPart(coordinates=density.coordinates, numbers=density.numbers,
                         pseudo_numbers=density.numbers.astype(float), grid=density.grid,
                         moldens=density.rho, lmax=LMAX, threshold=1e-8, maxiter=1000)
        part.do_all()
    print("charges:", np.round(part.cache["charges"], 5))
    print("pure_multipoles shape:", np.asarray(part.cache["pure_multipoles"]).shape,
          "= (atoms, (lmax+1)^2), Stone's order")
else:
    print("skipped in precomputed mode")
"""),
md(r"""
**What:** run every method in `METHODS` (or load the stored results) and save the moments as JSON and `.mom` files.
**Why:** we want all methods side by side for the comparisons in Sections 8 and 9, and saved for Notebooks 2 and 3.
"""),
code(r"""
models, parts = {}, {}
for method in METHODS:
    path = RESULTS / f"{TAG}_{method}.json"
    if COMPUTE:
        t0 = time.time()
        model, part = hd.partition(density, method, lmax=LMAX)
        model.meta.update({"functional": FUNCTIONAL, "basis": BASIS, "grac_shift": GRAC})
        to_json(model, path)
        write_punch(model, path.with_suffix(".mom"), title=f"{molecule.name} {method.upper()}")
        parts[method] = part
        print(f"{method:5s}: {model.meta['niter']} iterations, {time.time() - t0:.1f} s")
    elif path.exists():
        model = from_json(path)
        print(f"{method:5s}: loaded")
    else:
        print(f"{method:5s}: no stored result"); continue
    models[method] = model
"""),
md(r"""
**What:** plot how the O charge and the information entropy (the Kullback–Leibler divergence being minimised)
converge with iteration. **Why:** a partitioning is only meaningful once it has converged; the plot shows how
many iterations each method needs and whether convergence is smooth.
"""),
code(r"""
if parts:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for method, part in parts.items():
        try:
            history_charges = np.asarray(part.cache["history_charges"]); history_entropies = np.asarray(part.cache["history_entropies"])
        except Exception:
            continue
        axes[0].semilogy(np.abs(history_charges[:, 0] - history_charges[-1, 0]) + 1e-16, label=method)
        axes[1].semilogy(np.abs(history_entropies - history_entropies[-1]) + 1e-16, label=method)
    axes[0].set(xlabel="iteration", ylabel=r"$|q_O - q_O^{\rm final}|$", title="convergence of the O charge")
    axes[1].set(xlabel="iteration", ylabel="|S - S_final|", title="convergence of the KL entropy")
    for axis_ in axes: axis_.legend()
    plt.tight_layout(); plt.show()
"""),
md(r"""
**Analysis.** In compute mode the plots show the O charge and the entropy approaching their final values roughly
geometrically, each method at its own rate. (In precomputed mode no plot is drawn.) The stored runs needed 69 (MBIS),
70 (GISA), 86 (L-ISA) and 101 (ISA) iterations to reach the threshold of $10^{-8}$. ISA converges slowest because its
pro-atoms are unconstrained spherical averages, updated a little at each step. MBIS and GISA have only a few parameters
per atom. The number of iterations is a cost, not a measure of quality.
""")]

# =============================================================================
cells += [md(r"""
## 8. Validation: distributed moments must add up to the total moments

Shift every atom's moments to the COM (exactly, rank by rank) and add them. The result must equal the
molecular moments from Psi4, whatever the partitioning. Any difference is integration-grid error.

**What:** for each method, `model.total(com)` does the shift-and-sum; we print the total charge and the relative
error of each rank. **Why:** this "sum rule" is the best single check that the distributed moments are correct
(right signs, order and normalisation).
"""),
code(r"""
com = total_moments.positions[0]
print("method    sum of q_a     relative error of the summed |Q_l| vs Psi4, l = 1 ... 4")
for method, model in models.items():
    summed = model.total(com, LMAX).Q[0]
    relative_difference = [np.linalg.norm(summed[l*l:(l+1)**2] - total_moments.Q[0, l*l:(l+1)**2]) / np.linalg.norm(total_moments.Q[0, l*l:(l+1)**2])
           for l in range(1, LMAX + 1)]
    print(f"{method:6s}  {summed[0]:+.1e}       " + "   ".join(f"{x:.1e}" for x in relative_difference))
"""),
md(r"""
**Analysis.** Every method reproduces Psi4's molecular moments to between $10^{-6}$ and $6\times10^{-5}$ (relative), and
its atomic charges add up to zero within $3\times10^{-5}\,e$: the partitioning is numerically sound. The test cannot
tell the methods apart, though: they pass equally well, yet their atomic charges differ by 0.035 $e$ on oxygen
(Section 9). What, then, does the sum rule test? The next section answers that with a deliberately bad partitioning.
""")]

# =============================================================================
# FALSE ALLEY (plan 08, episode 2): the sum rule passes for *any* weights.
cells += [md(r"""
### 8.1 A false alley: "the sum rule passed, so the partitioning is right"

All the methods passed the test above. It is tempting to conclude that each of them gives the right atoms. Let us
try a partitioning that does not look at the density at all.

**Becke's fuzzy cells [14].** Every DFT program integrates on a molecular grid built from atomic grids, glued
together with Becke's weights $w_a(\mathbf r)$. They are smooth versions of Voronoi cells: $w_a$ is close to 1 near
nucleus $a$, falls to 0 near the other nuclei, and the boundaries are placed using only the **nuclear positions and
tabulated atomic radii** (Bragg–Slater radii; 0.35 Å for H). The density plays no part. horton-part provides it as
`BeckeWPart`, and `dmtools` as method `"becke"`.

> **Predict (before you run the next cell).** (a) Will the Becke moments pass the sum-rule test?
> (b) Will the Becke charge of oxygen be close to the stockholder values (about $-0.8\,e$)?
> Write your answers in the cell below.
"""),
code(r"""
my_prediction = {"Becke passes the sum rule": None,      # True / False
                 "Becke q_O (e)": None}                    # a number
"""),
md(r"""
**What:** partition with Becke weights (or load the stored result) and repeat the sum-rule test for Becke and MBIS.
**Why:** the test is the same; only the weights differ.
"""),
code(r"""
becke_path = RESULTS / f"{TAG}_becke.json"
if COMPUTE:
    becke_model, parts["becke_obj"] = hd.partition(density, "becke", lmax=LMAX)    # kept apart from METHODS
    to_json(becke_model, becke_path)
elif (STORED / f"{TAG}_becke.json").exists():
    becke_model = from_json(STORED / f"{TAG}_becke.json")
else:
    becke_model = None
    print(f"no stored Becke result for {TAG}; run in compute mode, or set XYZ back to h2o_B_s22_2")

if becke_model is not None:
    print("method   q_O      q_H1     q_H2     relative error of summed |Q_l| vs Psi4, l = 1 ... 4")
    for name, model in [("becke", becke_model), ("mbis", models["mbis"]), ("lisa", models["lisa"])]:
        summed = model.total(com, LMAX).Q[0]
        relative_difference = [np.linalg.norm(summed[l*l:(l+1)**2] - total_moments.Q[0, l*l:(l+1)**2]) / np.linalg.norm(total_moments.Q[0, l*l:(l+1)**2])
               for l in range(1, LMAX + 1)]
        charges_text = "  ".join(f"{x:+.3f}" for x in model.Q[:3, 0])
        print(f"{name:6s}  {charges_text}     " + "   ".join(f"{x:.1e}" for x in relative_difference))
"""),
md(r"""
**The puzzle.** Becke passes the sum rule as well as MBIS and L-ISA do. Yet it says that oxygen carries about
$-0.16\,e$, against $-0.88\,e$ (MBIS) and $-0.84\,e$ (L-ISA): the two kinds of atoms are completely different. Both reproduce *every* molecular
moment. So which atoms are right, and what was the sum rule testing?

**Way out, part 1: why the sum rule cannot fail.** Write the atomic moment as
$Q^a_{l\kappa} = \int w_a(\mathbf r)\,\rho(\mathbf r)\, R_{l\kappa}(\mathbf r - \mathbf a)\,d^3r$ (plus the
nuclear term). Shifting each to a common origin uses only the addition theorem for $R_{l\kappa}$, and then
$\sum_a w_a(\mathbf r) = 1$ at every point collapses the sum back to $\int \rho(\mathbf r) R_{l\kappa}(\mathbf r)\, d^3r$.
*Any* weights that add up to 1 pass, so the sum rule tests the integration and the bookkeeping (signs, order,
normalisation), not the partitioning. It was a necessary check, never a sufficient one.

**Part 2: look at the weights.** The next cell plots the weight of H1 along the O–H bond for Becke, MBIS and L-ISA,
together with the density.
"""),
code(r"""
# Becke weights need only the nuclei; stockholder weights come from the live horton-part object (compute mode)
# or from the stored pro-atom profiles (precomputed mode), so this cell runs in both modes.
O, H1 = molecule.coords[0], molecule.coords[1]
bond_direction = (H1 - O) / np.linalg.norm(H1 - O)
distance_from_O = np.linspace(-1.0, 2.5, 500) / BOHR_TO_ANGSTROM            # bohr from O, along O -> H1
line_points = O + distance_from_O[:, None] * bond_direction
from dmtools.horton_driver import becke_weights_at, stockholder_weights_from_profiles
w_becke = becke_weights_at(molecule.coords, molecule.numbers, line_points)[:, 1]
fig, ax = plt.subplots(figsize=(7.5, 4))
ax.plot(distance_from_O * BOHR_TO_ANGSTROM, w_becke, label="Becke: $w_{\\rm H1}$")
for method, label in (("mbis", "MBIS"), ("lisa", "L-ISA")):
    weights = (hd.aim_weights_at(parts[method], line_points) if method in parts else stockholder_weights_from_profiles(models[method], line_points))[:, 1]
    ax.plot(distance_from_O * BOHR_TO_ANGSTROM, weights, label=f"{label}: $w_{{\\rm H1}}$")
d_OH = np.linalg.norm(H1 - O) * BOHR_TO_ANGSTROM
for x in (0, d_OH):
    ax.axvline(x, color="k", lw=0.8)
ax.set(xlabel="distance from O along the O-H1 bond / Å", ylabel="weight of H1", ylim=(-0.02, 1.02))
if density is not None:                                         # the density needs the wavefunction
    ax2 = ax.twinx(); ax2.semilogy(distance_from_O * BOHR_TO_ANGSTROM, density.density_at(line_points), "k:"); ax2.set_ylabel(r"$\rho_e$ (dotted)")
ax.legend(loc="center left"); plt.tight_layout(); plt.show()
"""),
md(r"""
The Becke boundary sits where the radii put it, whatever the electrons are doing, and it is a steeper step. It is
also closer to O (about 0.61 Å, against 0.73 Å for the stockholder methods), so Becke hands much of the O–H
bond density to the hydrogens: that is why its H atoms are nearly neutral. Beyond the H nucleus, Becke gives H1 the
whole tail along this line, while the stockholder weights fall again as the slowly decaying O pro-atom takes over
(Exercise 9.0). MBIS and L-ISA differ in detail, but they are far closer to each other than either is to Becke.

**Part 3: look at the atoms.** A cell boundary that cuts through the density without regard to its shape leaves
each atom with a lopsided, sharp-edged piece of density. Lopsided pieces have large higher moments.
"""),
code(r"""
from matplotlib.ticker import MaxNLocator
if becke_model is not None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, site in zip(axes, (0, 1)):
        for k, (name, model) in enumerate([("Becke", becke_model), ("MBIS", models["mbis"]), ("L-ISA", models["lisa"])]):
            ax.bar(np.arange(LMAX + 1) + (k - 1) * 0.27, rank_magnitudes(model.Q[site], LMAX), 0.27, label=name)
        ax.set(title=f"site {becke_model.labels[site]}", xlabel="rank $l$", yscale="log")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].set_ylabel(r"$|Q_l|$ / $e\,a_0^l$"); axes[1].legend(); plt.tight_layout(); plt.show()
"""),
md(r"""
**Analysis.** For oxygen the Becke atomic moments are large at every rank above zero: $|Q_2| = 1.27$ and
$|Q_4| = 1.14\,e\,a_0^l$, three to four times the MBIS and L-ISA values (0.38–0.39 and 0.29–0.40). For the hydrogen the
contrast is greater still: the Becke hexadecapole on H1 is 0.53, against 0.008 (MBIS) and 0.024 (L-ISA). The stockholder
atoms are nearly spherical, with small higher moments. The Becke atoms are lopsided pieces of density whose higher
moments do not fall with rank. Part 4 shows what this does to an interaction energy.
"""),
md(r"""
**Part 4: the consequence.** What we want from atomic multipoles is a model whose series in rank converges quickly,
so that a few ranks per atom describe the molecule's field and its interactions (Notebooks 2 and 3). The next cell
uses the stored water dimer (Notebook 3 explains the scan) to compute the electrostatic energy of the three
models as the rank $L$ on each site increases, at the equilibrium separation and at twice that distance.
"""),
code(r"""
from dmtools.interaction import interaction_energy
from dmtools.references import load_sapt
KJ = 2625.4996394799                                         # kJ/mol per hartree
sapt_water = load_sapt(ROOT / f"data/reference/sapt_water_dimer_{CODE}.json")
dimer_models = {method: (from_json(STORED / f"h2o_A_s22_2_{CODE}_{method}.json"), from_json(STORED / f"h2o_B_s22_2_{CODE}_{method}.json"))
         for method in ("becke", "mbis", "lisa")}
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, f in zip(axes, (1.0, 2.0)):
    i_scan = list(sapt_water["R_factor"]).index(f)
    for method, (model_A, model_B) in dimer_models.items():
        energies = [interaction_energy(model_A, model_B.translate(sapt_water["shift_bohr"][i_scan]), lmax=L) * KJ for L in range(LMAX + 1)]
        ax.plot(range(LMAX + 1), energies, "o-", label=method)
        print(f"f = {f}: {method:5s} E(L = 0..{LMAX}) = " + "  ".join(f"{energy:7.2f}" for energy in energies) + " kJ/mol")
    ax.axhline(sapt_water["elst1"][i_scan] * KJ, color="k", ls="--", lw=1,
               label="SAPT(DFT) $E^{(1)}_{\\rm elst}$")
    ax.set(title=f"water dimer, {f} x equilibrium", xlabel="rank $L$ on each site", ylabel="energy / kJ mol$^{-1}$")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True)); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
"""),
md(r"""
At twice the equilibrium distance all three models agree once $L \ge 2$: far away, only the molecular moments matter,
and the sum rule guarantees those. At the equilibrium distance they do not. The Becke charges give almost no
energy (about $-1$ kJ/mol, against $-30$ and $-27$ from the MBIS and L-ISA charges), and the Becke series swings from
$-12.5$ to $-29.5$ to $-26.5$ kJ/mol without settling by $L = 4$; the MBIS and L-ISA series are converged to 0.05 kJ/mol
by $L = 3$, and agree with each other to 0.05 kJ/mol ($-25.7$). (None reaches SAPT: that gap is the penetration energy of
Notebook 3, whose Section 9 compares the convergence of MBIS and L-ISA in more detail.)

**The truth.** A partitioning is judged by how quickly its atomic expansions converge, not by the sum rule, which
every partitioning passes. Stockholder methods make each atom as close as possible to a spherical pro-atom
(Section 6), so the atoms are compact and nearly spherical and their series converge quickly. Becke cells are
excellent for *integration*, which is what they were designed for, and poor as *atoms*.

> **Exercise 8.2 (Your turn).** Stored Becke moments also exist for the formamide dimer
> (`formamide_A_s22_4_<basis code>_becke.json`, `formamide_B_...`). Repeat the energy-versus-rank comparison for formamide at
> the equilibrium geometry (`data/reference/sapt_formamide_dimer_<basis code>.json`). Is the conclusion the same? Which atom
> of formamide has the largest Becke hexadecapole, and why might that be?
"""),
code(r"""
# Your turn (Exercise 8.2)
"""),
hint(r"""
**What to do.** Repeat the energy cell above for formamide at the equilibrium geometry only ($f = 1$): load the Becke,
MBIS and L-ISA moments of both monomers, move B to the SAPT(DFT) geometry, and compute the interaction energy for
$L = 0 \dots 4$. Then, for the Becke model of monomer A, print the size of the hexadecapole ($|Q_4|$) of every atom.

**Useful objects.** `from_json(STORED / f"formamide_A_s22_4_{CODE}_{method}.json")` loads a model (and `_B_` for
monomer B). `load_sapt(path)` reads a scan: `["R_factor"]` lists $f$, `["shift_bohr"]` the shift of B at each point,
`["elst1"]` the reference energy (hartree). `interaction_energy(model_A, model_B.translate(shift), lmax=L)` is the
multipole energy (hartree; multiply by `KJ`). `rank_magnitudes(model.Q[atom], 4)[4]` is $|Q_4|$ of one atom.
""", label="Hint: what to do"),
hint(r"""
```python
sapt_formamide = load_sapt(ROOT / f"data/reference/sapt_formamide_dimer_{CODE}.json")
i_eq = list(sapt_formamide["R_factor"]).index(1.0)
shift_eq = sapt_formamide["shift_bohr"][i_eq]
for method in ("becke", "mbis", "lisa"):
    model_A = from_json(STORED / f"formamide_A_s22_4_{CODE}_{method}.json")
    model_B = from_json(STORED / f"formamide_B_s22_4_{CODE}_{method}.json")
    energies = [interaction_energy(model_A, model_B.translate(shift_eq), lmax=L) * KJ for L in range(LMAX + 1)]
    print(method, np.round(energies, 1), "  SAPT(DFT):", round(sapt_formamide["elst1"][i_eq] * KJ, 1))
    print("   |Q_4| by site:", {label: round(float(rank_magnitudes(model_A.Q[atom], 4)[4]), 2)
                                for atom, label in enumerate(model_A.labels)})
```
""", label="Hint: code"),
hint(r"""
For formamide the lesson of the water example is stronger. All three models share the molecular moments, but at the
equilibrium separation the Becke series has not converged by $L = 4$, and its charges give only a third of the energy.
The large hexadecapoles on C and N, atoms with three neighbours each, show that cutting through bonds by geometry alone
makes lopsided atoms. The size of the atomic hexadecapoles is a quick diagnostic of a poorly chosen partitioning.
""", label="Analysis (open after you have tried the exercise)")]

# =============================================================================
cells += [md(r"""
## 9. Comparing partitioning methods

The atomic charges differ between methods: charges are not observables. The question that matters for
a model is how fast the **atomic** moments decrease with rank, because that controls how quickly a
distributed expansion converges.
"""),
md(r"""
### Where does each atom live? The AIM weight functions

The weight $w_a(\mathbf r)$ is the fraction of the density at $\mathbf r$ that is given to atom $a$. The
weights sum to 1 everywhere. Below: $w_{\rm O}$ and $w_{\rm H}$ in the molecular plane for MBIS and ISA.
The cyan line is the boundary where the weight equals ½, and the dashed white line is the $\rho = 10^{-3}$
surface. (Needs the horton-part objects, so compute mode only.)
"""),
code(r"""
if parts and density is not None:
    shown_methods = [method for method in ("mbis", "isa") if method in parts]
    x = np.linspace(-3.0, 3.0, 151); z = np.linspace(-3.0, 3.0, 151)
    X, Z = np.meshgrid(x, z)
    plane = np.column_stack([X.ravel(), np.zeros(X.size), Z.ravel()])
    centre = total_moments.positions[0]
    points = centre + plane @ R_STD
    rho = density.density_at(points).reshape(X.shape)
    atom_positions = (molecule.coords - centre) @ R_STD.T
    X_angstrom, Z_angstrom = X * BOHR_TO_ANGSTROM, Z * BOHR_TO_ANGSTROM
    fig, axes = plt.subplots(len(shown_methods), 2, figsize=(9.5, 4.4 * len(shown_methods)), squeeze=False)
    for row, method in enumerate(shown_methods):
        weights = hd.aim_weights_at(parts[method], points)
        for col, (atom, label) in enumerate([(0, "O"), (1, "H1")]):
            ax = axes[row, col]
            atom_weights = weights[:, atom].reshape(X.shape)
            cs = ax.contourf(X_angstrom, Z_angstrom, atom_weights, levels=np.linspace(0, 1, 11), cmap="magma")
            ax.contour(X_angstrom, Z_angstrom, atom_weights, levels=[0.5], colors="c", linewidths=2)
            ax.contour(X_angstrom, Z_angstrom, rho, levels=[1e-3], colors="w", linestyles="--", linewidths=1)
            ax.plot(atom_positions[:, 0] * BOHR_TO_ANGSTROM, atom_positions[:, 2] * BOHR_TO_ANGSTROM, "w+", ms=10)
            ax.set(title=f"{method.upper()}: $w_{{\\rm {label}}}(\\mathbf{{r}})$", xlabel="x / Å", ylabel="z / Å")
            ax.set_aspect("equal")
    fig.colorbar(cs, ax=axes, shrink=0.6, label="weight")
    plt.show()
else:
    print("skipped: AIM weights need the horton-part objects (compute mode)")
"""),
code(r"""
if parts and density is not None:
    # a cut along the O-H1 bond, extended beyond both atoms
    O, H1 = molecule.coords[0], molecule.coords[1]
    bond_direction = (H1 - O) / np.linalg.norm(H1 - O)
    distance_from_O = np.linspace(-1.5, 3.0, 400) / BOHR_TO_ANGSTROM        # bohr, measured from O along O->H1
    line_points = O + distance_from_O[:, None] * bond_direction
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for method, part in parts.items():
        ax.plot(distance_from_O * BOHR_TO_ANGSTROM, hd.aim_weights_at(part, line_points)[:, 1], label=f"{method}: $w_{{\\rm H1}}$")
    ax.axvline(0, color="k", lw=0.8); ax.axvline(np.linalg.norm(H1 - O) * BOHR_TO_ANGSTROM, color="k", lw=0.8)
    ax.set(xlabel="distance from O along the O-H1 bond / Å", ylabel="weight of H1", ylim=(-0.02, 1.02))
    ax2 = ax.twinx()
    ax2.semilogy(distance_from_O * BOHR_TO_ANGSTROM, density.density_at(line_points), "k:", label=r"$\rho_e$")
    ax2.set_ylabel(r"$\rho_e$ / a.u. (dotted)")
    ax.legend(loc="center left", fontsize=8); plt.tight_layout(); plt.show()
"""),
md(r"""
> **Exercise 9.0.** Where along the O–H bond does H take over ($w_{\rm H} = \tfrac12$)? Is it the bond
> midpoint? Why is the hydrogen "atom" so small, and why does $w_{\rm H}$ fall again beyond the H nucleus?
> Which method gives H the largest domain, and how does that relate to the H charges in the table below?
"""),
hint(r"""
**What to do.** Read the answers off the weight plot above; no new code is needed.

Measure the crossover point on the cut and compare it with the O–H bond length (0.96 Å). At any point,
the atom whose *pro-atom* density is largest takes the biggest share. How many electrons does the H pro-atom hold
(look at the H charges)? Far from the molecule, which pro-atom density decays more slowly?
""", label="Hint: what to do"),
md(r"""
> **Exercise 9.3 (Your turn).** The weight maps above show MBIS and ISA. Make the same maps for **L-ISA and GISA**,
> and for the oxygen weight only. Which differences do you see, and where are they largest?
"""),
code(r"""
# Your turn (Exercise 9.3)
"""),
hint(r"""
**What to do.** Copy the cell that draws the 2D weight maps into the cell above, and change two things: the methods
shown, and the atoms shown (only oxygen). This needs compute mode: the weights come from the live horton-part objects.

**Useful objects.** In that cell, `shown_methods` lists the methods drawn (one row each), and the loop
`for col, (atom, label) in enumerate([(0, "O"), (1, "H1")])` chooses the atoms (one column each).
`plt.subplots(rows, columns, ...)` sets the layout.
""", label="Hint: what to do"),
hint(r"""
Change these lines of the copied cell:

```python
shown_methods = [method for method in ("lisa", "gisa") if method in parts]
fig, axes = plt.subplots(len(shown_methods), 1, figsize=(5, 4.4 * len(shown_methods)), squeeze=False)
for col, (atom, label) in enumerate([(0, "O")]):
```
""", label="Hint: code"),
hint(r"""
The weight maps agree near the nuclei and differ between the atoms and in the outer tail, where the allowed pro-atom
shapes matter most. These regions hold little charge, so the atomic charges barely notice. Because of the factor $r^l$,
they matter for the higher moments: the method differences in the high-rank moments of Section 9 come from there.
""", label="Analysis (open after you have tried the exercise)"),
md(r"""
### The pro-atoms themselves

Every stockholder method builds its weights from **spherical pro-atom densities** $\rho^0_a(r)$ (Section 6). The methods
differ *only* in how these are allowed to look, so it is worth seeing them.

**What:** plot $\rho^0_{\rm O}(r)$ and $\rho^0_{\rm H}(r)$ for each method against the distance $r$ from the nucleus, on a
logarithmic density axis. For MBIS, its individual Slater shells $N_k S_k^3 e^{-S_k r}/8\pi$ are drawn as dashed lines.
**Why:** on a semi-log plot an exponential is a straight line, so you can read off the decay of each pro-atom and see the
shell structure: a steep inner (1s, "K") shell and a slower outer (valence, "L") shell for O. The tail at large $r$
decides which atom claims the outer density (Exercise 9.0), and the populations
$N_a = 4\pi\int r^2\rho^0_a\,dr$ connect to the atomic charges, $q_a = Z_a - N_a$.

The profiles come from the horton-part objects (compute mode), or from the stored results if they include them.
"""),
code(r"""
def proatom_data(method):
    # pro-atom profiles: from the live horton-part object if we have it, otherwise from the stored moments
    if method in parts:
        return hd.proatom_profiles(parts[method])
    return models[method].meta.get("proatoms") if method in models else None

proatom_profiles = {method: proatom_data(method) for method in METHODS}
proatom_profiles = {method: profile for method, profile in proatom_profiles.items() if profile is not None}
if proatom_profiles:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (atom, label) in zip(axes, [(0, "O"), (1, "H1")]):
        for k, (method, profile) in enumerate(proatom_profiles.items()):
            r = np.array(profile["r_bohr"]) * BOHR_TO_ANGSTROM
            ax.semilogy(r, profile["rho"][atom], color=f"C{k}", label=f"{method}  (N = {profile['populations'][atom]:.3f})")
            if "mbis_shells" in profile:                      # MBIS: the individual Slater shells
                r_bohr = np.array(profile["r_bohr"])
                for population, exponent in profile["mbis_shells"][atom]:
                    ax.semilogy(r, population * exponent**3 * np.exp(-exponent * r_bohr) / (8 * np.pi), color=f"C{k}", ls="--", lw=0.9)
        ax.set(xlabel="distance from the nucleus r / Å", title=f"pro-atom of {label}", xlim=(0, 4), ylim=(1e-6, 1e3))
        ax.legend(fontsize=8)
    axes[0].set_ylabel(r"$\rho^0_a(r)$ / a.u.  (dashed: MBIS shells)")
    plt.tight_layout(); plt.show()
    print("pro-atom populations N_a (and Z_a - q_a from the charges):")
    for method, profile in proatom_profiles.items():
        print(f"  {method:5s}  " + "  ".join(f"{label}: {population:.4f} ({Z - charge:.4f})" for label, population, Z, charge in
                                         zip(models[method].labels, profile["populations"], molecule.numbers, models[method].Q[:, 0])))
else:
    print("skipped: no pro-atom profiles (they need compute mode, or stored results that include them)")
"""),
md(r"""
**Analysis.** Out to about 2 Å the four O pro-atoms are almost indistinguishable on this scale. They differ in the far
tail: there MBIS, whose last shell is a single exponential, falls fastest, and GISA, built from a few Gaussians, falls
slowest. The same holds for H beyond about 1.5 Å. The dashed lines are the two MBIS Slater shells of O, a tight one for
the 1s core and a diffuse one for the valence electrons. Each pro-atom holds exactly $Z_a - q_a$ electrons, to the
printed precision. At convergence the pro-atom is the spherical model of the atom it defines. The tails decide how
the outermost density is shared between atoms, and they matter for the higher moments and for penetration (Notebooks 2
and 5).
"""),
md(r"""
> **Exercise 9.6 (Your turn).** Plot the **radial distribution** $4\pi r^2\rho^0_{\rm O}(r)$ on a *linear* scale for each
> method. How many maxima do you see, and what do they correspond to? Which methods reproduce the shell structure of
> the O atom, and which smooth it out? Check numerically that the area under each curve is the population $N_{\rm O}$.
"""),
code(r"""
# Your turn (Exercise 9.6)
"""),
hint(r"""
**What to do.** For each method, take the O pro-atom density $\rho^0_{\rm O}(r)$ on its radial grid, multiply it by
$4\pi r^2$, and plot the result against $r$ on linear axes. Then integrate the curve over $r$ and compare the area with
the population $N_{\rm O}$ printed above.

**Useful objects.** `proatom_profiles[method]` (from the previous cell) has `"r_bohr"` (the radial grid, bohr) and
`"rho"` (one density per atom; atom 0 is O). `np.trapezoid(y, x)` integrates (`np.trapz` in older numpy).
""", label="Hint: what to do"),
hint(r"""
```python
fig, ax = plt.subplots(figsize=(6.5, 4))
for method, profile in proatom_profiles.items():
    r = np.array(profile["r_bohr"])
    radial_distribution = 4 * np.pi * r**2 * np.array(profile["rho"][0])        # atom 0 = O
    area = np.trapezoid(radial_distribution * r, np.log(r))                    # integrate in ln r (log grid)
    ax.plot(r * BOHR_TO_ANGSTROM, radial_distribution, label=f"{method}: area = {area:.3f}")
ax.set(xlabel="r / Å", ylabel=r"$4\pi r^2\rho^0_{\rm O}(r)$ / bohr$^{-1}$", xlim=(0, 2.5)); ax.legend(); plt.show()
```
""", label="Hint: code"),
hint(r"""
The radial distribution shows the shell structure of the atom, which the logarithmic plot hides. A pro-atom can match
the density well overall and still distort the core or the tail. The multipole moments hardly feel the core, which
is nearly spherical and close to the nucleus, but they are sensitive to the tail. So the methods should be compared
where their tails differ, not where their peaks do.
""", label="Analysis (open after you have tried the exercise)"),
md(r"""
**What:** a table of the atomic charges for each method, and bar charts of the size of the atomic moments rank by
rank, $|Q^a_l| = (\sum_\kappa (Q^a_{l\kappa})^2)^{1/2}$, compared with the single-centre moments.
**Why:** $|Q_l|$ does not depend on the orientation of the axes, so it is a fair way to compare ranks and methods.
"""),
code(r"""
site_labels = next(iter(models.values())).labels
print("method " + "".join(f"{label:>10s}" for label in site_labels))
for method, model in models.items():
    print(f"{method:6s} " + "".join(f"{charge:10.4f}" for charge in model.Q[:, 0]))

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
bar_width = 0.8 / (len(models) + 1)
for ax, site in zip(axes, [0, 1]):
    for k, (method, model) in enumerate(models.items()):
        ax.bar(np.arange(LMAX + 1) + (k - len(models) / 2) * bar_width, rank_magnitudes(model.Q[site]), width=bar_width, label=method)
    ax.bar(np.arange(LMAX + 1) + (len(models) / 2) * bar_width, rank_magnitudes(total_moments.Q[0]), width=bar_width,
           color="0.75", edgecolor="0.4", hatch="//", label="single-centre (COM)")
    ax.set_yscale("log"); ax.set_xticks(range(LMAX + 1))
    ax.set(xlabel="rank l", title=f"|Q_l| on {site_labels[site]}")
axes[0].set_ylabel(r"$|Q_l|$ / $e\,a_0^l$"); axes[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
"""),
md(r"""
**Analysis.** All four methods give $q_{\rm O}$ between $-0.84$ and $-0.88\,e$. ISA and L-ISA (set2) agree to
$2\times10^{-4}\,e$, and MBIS gives the most polar atoms. On every atom the higher moments are small: 0.2–0.4 on O and
0.01–0.03 on H for $l \ge 1$. The single-centre moments (grey) are an order of magnitude larger and grow with $l$
(Exercise 9.1 asks why). The methods differ most in the small, high-rank moments of H: the hexadecapole of H1 is three
times larger with L-ISA (0.024) than with MBIS (0.008). Small moments can still differ by a large factor between
methods, which is why Notebook 5 judges methods by what the moments *do*, not by their values.
"""),
md(r"""
> **Exercise 9.1.** Compare the atomic $|Q_l|$ with the single-centre $|Q_l|$ (grey hatched bars). Why do the
> single-centre moments grow with $l$ while the atomic ones do not? What does this imply for the
> convergence of the two expansions (Notebooks 2 and 3)?
"""),
hint(r"""
**What to do.** A short written argument, using the bar chart above.

Move one atom's charge $q_a$ from its nucleus to the COM, a distance $d_a$ away, with the shift formula. Its
rank-$l$ contributions grow like $q_a d_a^{\,l}$. Compare $d_a$ (about 1–2 bohr here) with the size of an atom's
own density. For convergence, think of the ratio (size of the charge distribution)/(distance to the field point).
""", label="Hint: what to do"),
md(r"""
**Basis-space partitioning, for contrast.** Stone's distributed multipole analysis (GDMA) [15] assigns density
via the basis functions rather than the density itself. The files in `data/examples` contain GDMA and BS-ISA
(basis-space ISA, from CamCASP) moments for water, at a different geometry and level of theory.
"""),
code(r"""
for filename in ["h2o_gdma_Z4_L5.mom", "h2o_bsisa_L4.mom"]:
    model = read_punch(ROOT / "data/examples" / filename, lmax=4)
    masses = np.array([15.9949, 1.00783, 1.00783]); centre_of_mass = masses @ model.positions / masses.sum()
    total_about_com = model.total(centre_of_mass)
    print(f"{filename:22s} charges {np.round(model.Q[:, 0], 4)}   |mu| = {np.linalg.norm(total_about_com.Q[0, 1:4]) * EA0_TO_DEBYE:.3f} D"
          f"   |Q_2| = {rank_magnitudes(total_about_com.Q[0])[2]:.4f}")
"""),
md(r"""
The site charges differ by a factor of two, yet the molecular dipole is identical: different
partitionings, same molecule.

> **Exercise 9.2.** Which of the methods computed above gives charges closest to BS-ISA? Is that what
> you expect from the descriptions in Section 6?
"""),
hint(r"""
**What to do.** Compare the charge table above with the BS-ISA charges printed by the cell above; no new code is needed.

BS-ISA is an ISA method whose pro-atoms are expanded in a (large) basis set. Which of the horton-part methods
is the *unconstrained* ISA, and which restrict the shape of the pro-atoms? Remember that the example files are for
a slightly different geometry and level of theory, so differences of about 0.01 e are not significant.
""", label="Hint: what to do"),
md(r"""
> **Exercise 9.4 (Your turn): where does the dipole come from?** For each method, split the molecular dipole into
> (a) the part from the atomic **charges**, $\boldsymbol\mu_q = \sum_a q_a (\mathbf R_a - \mathbf R_{\rm COM})$, and (b) the sum of the
> atomic **dipoles**, $\sum_a \boldsymbol\mu_a$. Check that (a) + (b) equals the Psi4 dipole, and print $|\boldsymbol\mu_q|$,
> $|\sum_a\boldsymbol\mu_a|$ and $|\boldsymbol\mu|$ in debye. Do the two parts point the same way?
"""),
code(r"""
# Your turn (Exercise 9.4)
"""),
hint(r"""
**What to do.** For each method: (a) multiply each atomic charge by the position of its atom relative to the centre of
mass and add them up; (b) add up the atomic dipole vectors. Check that (a) + (b) is the Psi4 dipole, print the three
lengths in debye, and compare the directions of (a) and (b) with a dot product.

**Useful objects.** `models` maps each method to its model; `model.Q[:, 0]` are the charges, `model.positions` the
nuclei (bohr), and `model.Q[:, [2, 3, 1]]` the atomic dipoles as $(x, y, z)$ (Stone's order is $z, x, y$).
`total_moments.positions[0]` is the centre of mass, `total_moments.Q[0, [2, 3, 1]]` the Psi4 dipole. `EA0_TO_DEBYE`
converts to debye.
""", label="Hint: what to do"),
hint(r"""
```python
com = total_moments.positions[0]
for method, model in models.items():
    charge_dipole = model.Q[:, 0] @ (model.positions - com)          # (a)
    atomic_dipoles = model.Q[:, [2, 3, 1]].sum(axis=0)               # (b)
    print(method, np.linalg.norm(charge_dipole) * EA0_TO_DEBYE, np.linalg.norm(atomic_dipoles) * EA0_TO_DEBYE,
          np.linalg.norm(charge_dipole + atomic_dipoles) * EA0_TO_DEBYE)
print("Psi4:", np.linalg.norm(total_moments.Q[0, [2, 3, 1]]) * EA0_TO_DEBYE)
```
""", label="Hint: code"),
hint(r"""
The atomic charges alone overshoot the dipole by about 30 % (about 2.4 D, against 1.86 D), and the atomic dipoles,
pointing the other way, bring it back. How the dipole is shared between charges and atomic dipoles depends on the
method; the total does not. Two consequences follow. A model of atomic charges alone, taken from any of these methods,
gets the molecular dipole wrong. And comparing atomic charges between methods, without their dipoles, compares only half
of the picture. (Notebook 5, Section 8.4 returns to charge-only models.)
""", label="Analysis (open after you have tried the exercise)"),
md(r"""
> **Exercise 9.5 (Your turn): symmetry as a check of numerical precision.** Rotate the distributed MBIS model into the
> standard frame (`models["mbis"].rotate(R_STD, center=total_moments.positions[0])`) and print, for O and for H1, the largest
> $|Q^a_{l\kappa}|$ among (i) the $s$ components and (ii) the $c$ components with odd $m$. Which of them should vanish by
> symmetry *at each site*? Which are zero to $10^{-10}$, and which only to about $10^{-4}$? Why the difference?
"""),
code(r"""
# Your turn (Exercise 9.5)
"""),
hint(r"""
**What to do.** Rotate the MBIS model into the standard frame. Find which columns of the moments are $s$ components and
which are $c$ components with odd $m$ (from their labels). For O and for H1 print the largest absolute value in each
group. Then decide which should vanish by symmetry at each site: an atom keeps only the symmetry operations that leave
*its own position* unchanged. For the numerical part, think about how the integration grid is oriented in the lab frame
(`molecule.coords`) relative to the molecule's symmetry elements.

**Useful objects.** `models["mbis"].rotate(R_STD, center=total_moments.positions[0])` is the rotated model.
`harmonics.labels(LMAX)` lists the column labels in order (`"00"`, `"10"`, `"11c"`, `"11s"`, ...): the last character
is `c` or `s`, and the characters between the first and the last give $m$.
""", label="Hint: what to do"),
hint(r"""
```python
mbis_std = models["mbis"].rotate(R_STD, center=total_moments.positions[0])
labels = harmonics.labels(LMAX)
s_columns = [i for i, lab in enumerate(labels) if lab.endswith("s")]
odd_c_columns = [i for i, lab in enumerate(labels) if lab.endswith("c") and int(lab[1:-1]) % 2 == 1]
for atom in (0, 1):
    print(mbis_std.labels[atom], "max |s|:", np.abs(mbis_std.Q[atom, s_columns]).max(),
          "  max |odd-m c|:", np.abs(mbis_std.Q[atom, odd_c_columns]).max())
```
""", label="Hint: code"),
hint(r"""
Symmetry gives a free test of numerical accuracy. Quantities computed analytically (Psi4's total moments) have exact
zeros. Quantities integrated on a grid (the atomic moments) have zeros only to about $10^{-4}$ wherever the grid does not
share the symmetry. Any atomic moment smaller than this noise level should not be interpreted.
""", label="Analysis (open after you have tried the exercise)")]

# =============================================================================
cells += [md(r"""
## 10. Summary

You now have, for one molecule, the **single-centre** moments about the COM and **distributed** moments
from several stockholder methods, all in one frame and in Stone's convention. They are stored as JSON
(`dmtools` format) and ORIENT/GDMA `.mom` files in `data/moments/` (or `data/precomputed/`).

* **Notebook 2** asks how well each model reproduces the electrostatic *potential* around the molecule.
* **Notebook 3** asks how well they reproduce the electrostatic *interaction energy* of two molecules,
  compared with SAPT(DFT), and introduces the **penetration energy**.
* **Notebook 4** opens up the support code, so that you can build workflows of your own from these models.

### Further exercises

1. Run the whole notebook for another molecule: set `XYZ` to a file in `data/xyz/s22/` (e.g. the ammonia
   or formamide monomers). For CO$_2$ (write your own XYZ file), what is the first non-vanishing
   moment, and is it origin-independent?
2. Basis-set dependence: repeat with `BASIS = "aug-cc-pvtz"`. Which moments change most?
3. Set `GRAC = 0.0` after Section 3 and rerun Sections 4–9. Which moments change, and why the higher ones most?
4. (Harder) Prove from the shift formula that $\mathbf Q_1$ of a neutral molecule does not depend on the
   origin, then verify numerically that $\mathbf Q_2$ of a molecule with zero charge *and* zero dipole
   does not either.
"""),
hint(r"""
1. CO$_2$ is linear and centrosymmetric (C–O = 1.16 Å). Which moments must vanish by symmetry? Use the result of
   Section 1 on origin dependence.
2. Diffuse functions mostly affect the *tail* of the density. Which moments weight the tail most heavily?
3. Without GRAC the exchange–correlation potential decays too quickly, so the HOMO is too high and the density tail
   too diffuse. The factor $r^l$ in $Q_{l\kappa}$ does the rest.
4. Write $R_{l\kappa}(\mathbf r + \mathbf d)$ for $l = 1, 2$ explicitly and integrate against $\rho$. For the numerical
   check, apply `shift(Q, d, LMAX)` with a few random vectors `d` and compare the rank-2 block.
""", label="Hints for the further exercises")]

# =============================================================================
cells += [md(r"""
## Solutions

Try the exercises first. Each solution is collapsed; click to expand. Numbers quoted are for water B with
PBE0-GRAC/aug-cc-pVTZ with L-ISA in the set2 basis (the default settings); yours will differ slightly with other settings.
"""),
solution("1.1", r"""
$R_{21c} = \sqrt3\,xz$, so $Q_{21c} = \sqrt3\int\rho\,xz$. From the definition,
$\Theta_{xz} = \tfrac12\int\rho\,(3xz - r^2\delta_{xz}) = \tfrac32\int\rho\,xz$, so
$\int\rho\,xz = \tfrac23\Theta_{xz}$ and

$$Q_{21c} = \sqrt3\cdot\tfrac23\,\Theta_{xz} = \frac{2}{\sqrt3}\,\Theta_{xz}.$$

The same argument gives $Q_{21s} = \tfrac{2}{\sqrt3}\Theta_{yz}$ and $Q_{22s} = \tfrac{2}{\sqrt3}\Theta_{xy}$, while
$R_{22c} = \tfrac{\sqrt3}{2}(x^2-y^2)$ gives $Q_{22c} = \tfrac{1}{\sqrt3}(\Theta_{xx}-\Theta_{yy})$.
"""),
solution("2.1", r"""
The charges ($l = 0$) do not depend on the axes, but the site **positions** and every moment component with
$l \ge 1$ do: they are components of vectors and tensors referred to particular axes. The energy of B alone is the
same in any frame, so a reorientation would go unnoticed in a monomer calculation. In Notebook 3, however, A and B are
combined, and their *relative* position and orientation define the dimer. If B's sites and moments had been silently
rotated or shifted into a different frame from A's, we would be computing the interaction of a *different* dimer:
B would be displaced and its dipole (and higher moments) would point the wrong way.

One way in which we handle this is to determine the molecular properties once, in a fixed axis and geometry, as we
have done here. Then we translate/rotate the molecule and properties to the molecular geometry in the dimer (the
complex). This works only if the molecule is considered *rigid*. If it is flexible (as real molecules are), then we
either need to compute properties for the molecule in its altered geometry in the complex, or we need to fit some
model that is able to predict the properties at any geometry.
"""),
solution("2.2", r"""
```python
ammonia = Geometry.from_xyz(ROOT / "data/xyz/s22/s22_01_ammonia_dimer_A.xyz")
coords = ammonia.coords_angstrom
print(ammonia.symbols, [np.linalg.norm(coords[i] - coords[0]) for i in (1, 2, 3)])   # N-H: 1.0125, 1.0125, 1.0142 A
print(ammonia.center_of_mass() * BOHR_TO_ANGSTROM)                                 # [-1.6042, 0.0168, 0.0] A
print(ammonia.psi4_string())
```
The three N–H bonds are not quite equal: in the dimer, one H (the third) takes part in the hydrogen bond. As for water,
the monomer keeps its coordinates in the dimer frame.
"""),
solution("4.1", r"""
In the standard frame the molecule lies in the $xz$ plane with the $C_2$ axis along $z$.

* **Reflection $y \to -y$** (the molecular plane) sends $\phi \to -\phi$: $\cos m\phi$ is unchanged and
  $\sin m\phi$ changes sign. A moment must be unchanged by a symmetry operation, so **all $s$ components vanish**.
* **$C_2$ rotation about $z$** sends $\phi \to \phi + \pi$: $\cos m(\phi+\pi) = (-1)^m\cos m\phi$. Components with
  **odd $m$ vanish**.

What is left is $m$ even and cosine type: $Q_{l0}$, $Q_{l2c}$, $Q_{l4c}$, exactly the non-zero entries of the
standard-frame table (for example $Q_{10}$, $Q_{20}$, $Q_{22c}$, $Q_{30}$, $Q_{32c}$, $Q_{40}$, $Q_{42c}$, $Q_{44c}$).
The second mirror plane ($x \to -x$) gives nothing new.
"""),
solution("4.2", r"""
Off-diagonal: $\Theta_{xz} = \tfrac{\sqrt3}{2}Q_{21c} = 0$, $\Theta_{yz} = \tfrac{\sqrt3}{2}Q_{21s} = 0$,
$\Theta_{xy} = \tfrac{\sqrt3}{2}Q_{22s} = 0$, so the tensor is diagonal. Diagonal: $\Theta_{zz} = Q_{20} = -0.1115$;
$\Theta_{xx} - \Theta_{yy} = \sqrt3\,Q_{22c} = \sqrt3 \times 2.1184 = 3.6691$; tracelessness gives
$\Theta_{xx} + \Theta_{yy} = -\Theta_{zz} = 0.1115$. Hence $\Theta_{xx} = 1.8903$ and $\Theta_{yy} = -1.7788\ e\,a_0^2$, as printed.
The large $\Theta_{xx} - \Theta_{yy}$ reflects the in-plane H atoms (positive charge along $\pm x$) and the
out-of-plane lone pairs of O (negative charge along $\pm y$).
"""),
solution("4.3", r"""
```python
dipole_dimer_frame = total_moments.Q[0, [2, 3, 1]]                   # (mu_x, mu_y, mu_z)
O, H1, H2 = molecule.coords
c2_axis = O - 0.5 * (H1 + H2); c2_axis /= np.linalg.norm(c2_axis)    # C2 axis, from the H atoms towards O
cos_angle = dipole_dimer_frame @ c2_axis / np.linalg.norm(dipole_dimer_frame)
print(np.degrees(np.arccos(cos_angle)), np.linalg.norm(dipole_dimer_frame) * EA0_TO_DEBYE)
```
By symmetry the dipole must lie on the $C_2$ axis, so the angle is $0°$ or $180°$. We find $180°$: $\boldsymbol\mu$
points from O towards the H atoms. The physicist's dipole points from the negative to the positive end of the molecule,
and here that is from O towards the H atoms ($|\boldsymbol\mu| = 1.859$ D).
"""),
solution("8.2", r"""
```python
sapt_formamide = load_sapt(ROOT / f"data/reference/sapt_formamide_dimer_{CODE}.json")
i_eq = list(sapt_formamide["R_factor"]).index(1.0)
for method in ("becke", "mbis", "lisa"):
    model_A = from_json(STORED / f"formamide_A_s22_4_{CODE}_{method}.json")
    model_B = from_json(STORED / f"formamide_B_s22_4_{CODE}_{method}.json")
    energies = [interaction_energy(model_A, model_B.translate(sapt_formamide["shift_bohr"][i_eq]), lmax=L) * KJ
                for L in range(5)]
    print(method, np.round(energies, 1))
    print("   |Q_4| by site:", {label: round(float(rank_magnitudes(model_A.Q[atom], 4)[4]), 2)
                                for atom, label in enumerate(model_A.labels)})
```
Becke gives $-21.7, -41.7, -67.6, -85.1, -81.7$ kJ/mol for $L = 0 \dots 4$; MBIS gives
$-71.0, -67.0, -72.8, -76.9, -78.3$ and L-ISA $-69.7, -66.7, -73.0, -77.8, -78.5$ (SAPT(DFT): $-106.5$). The conclusion is the same, and more striking: the Becke
series is still changing by several kJ/mol per rank at $L = 4$, and its charges give a third of the energy. The
largest Becke hexadecapoles are on C and N ($|Q_4| = 1.83$ and $1.73\,e\,a_0^4$). For N this is 2.5 times the MBIS
value (0.68) and twice the L-ISA value (0.80); C has a large hexadecapole in MBIS too (1.48), and a smaller one in L-ISA
(0.86).
The Becke cells of N and C are each cut by three boundaries placed by the radii alone, and much of the bonding
density lands in lopsided pieces.
"""),
solution("9.0", r"""
* The crossover $w_{\rm H} = \tfrac12$ lies about 0.73 Å from O, well beyond the bond midpoint (0.48 Å). Close to the
  bond, the O pro-atom (about 8.8 electrons) is much larger than the H pro-atom (about 0.6 electrons), so O claims most of the
  density along the bond.
* The H "atom" is small because H has given away about 0.4 e to O; its pro-atom holds only about 0.6 electrons and is compact.
* Beyond the H nucleus, $w_{\rm H}$ falls again: far from the molecule the most slowly decaying pro-atom wins, and that is the
  O pro-atom (its outer shell is more diffuse than the H pro-atom). Stockholder partitioning gives the outermost density tail to O.
* A larger H domain means more electrons for H, so a smaller positive charge: the ordering of the domains along the cut follows
  the ordering of the H charges in the table (smallest $q_{\rm H}$, largest domain).
"""),
solution("9.1", r"""
The single-centre moments are referred to the COM. Shifting an atomic charge $q_a$ from its nucleus to the COM, a distance
$d_a$ away, adds terms of order $q_a d_a^{\,l}$ at every rank. For water, $q_{\rm H} \approx 0.4$ e and $d_{\rm H} \approx 1.6$
bohr, so these grow with $l$. The *atomic* moments, by contrast, measure only the small departure of each nearly spherical atom
from a point charge, so they are small and do not grow.

For convergence: the potential of a charge distribution enclosed in a sphere of radius $a$ is expanded in powers of $a/r$. For the
single-centre model, $a$ is the size of the whole molecule. For each atom it is only the atomic size, and the distances that
matter are atom–atom distances. Distributed expansions therefore converge faster and remain valid closer to the molecule:
Notebooks 2 and 3 show this quantitatively.
"""),
solution("9.2", r"""
BS-ISA gives $q_{\rm O} = -0.838$. Of the horton-part methods, **ISA** ($-0.842$) and **L-ISA** ($-0.842$, with the set2 basis of
BS-ISA) are closest, followed by GISA ($-0.860$) and MBIS ($-0.877$). This is expected: BS-ISA is an ISA in which the pro-atoms are
expanded in a large basis, so it approaches the unconstrained ISA limit, and L-ISA with the same basis does too. MBIS (a few Slater
shells) and GISA (a small Gaussian basis) restrict the pro-atom shapes more.
The example file is for a slightly different geometry and level of theory, so differences of about 0.01 e are not significant.
"""),
solution("9.3", r"""
In the weight-map cell, use `shown_methods = [method for method in ("lisa", "gisa") if method in parts]` (and optionally only `[(0, "O")]`).
The maps look very similar near the nuclei and along the bonds, where all methods must give most of the density to the
nearer atom. The differences are largest in the regions between the atoms and in the outer tail, where the shapes the
methods allow for the pro-atoms matter most. GISA's small Gaussian basis gives somewhat different boundaries from L-ISA
and ISA. Compare with the O–H cut above, where the same differences appear in one dimension.
"""),
solution("9.6", r"""
```python
fig, ax = plt.subplots(figsize=(6.5, 4))
for method, profile in proatom_profiles.items():
    r = np.array(profile["r_bohr"]); rho = np.array(profile["rho"][0])          # atom 0 = O
    radial_distribution = 4 * np.pi * r**2 * rho
    area = np.trapezoid(radial_distribution * r, np.log(r))                    # integrate in ln r
    ax.plot(r * BOHR_TO_ANGSTROM, radial_distribution, label=f"{method}: area = {area:.3f}")
ax.set(xlabel="r / Å", ylabel=r"$4\pi r^2\rho^0_{\rm O}(r)$ / bohr$^{-1}$", xlim=(0, 2.5)); ax.legend(); plt.show()
```
A realistic O pro-atom shows **two maxima**: a sharp one close to the nucleus, near 0.07 Å (the 1s "K" shell, about
2 electrons; a hydrogen-like estimate gives $r_{\max} \approx 1/Z_{\rm eff} \approx 0.13$ bohr), and a broad one a few
tenths of an ångström out (the valence "L" shell, the remaining 6.8 or so electrons). MBIS builds this in, with exactly one
Slater function per shell, and ISA, being unconstrained, can find it from the density. GISA and L-ISA describe the pro-atom
with a fixed set of Gaussians, so check on your plot how well each reproduces the two peaks and the tail. Differences in
the tails are what you saw in the weights. The areas equal the populations $N_{\rm O} = Z_{\rm O} - q_{\rm O}$ (about 8.8
here). Read the exact peak positions off your own plot: they depend a little on the method.
"""),
solution("9.4", r"""
```python
com = total_moments.positions[0]
psi4_dipole = total_moments.Q[0, [2, 3, 1]]
for method, model in models.items():
    charge_dipole = model.Q[:, 0] @ (model.positions - com)          # charge contribution
    atomic_dipoles = model.Q[:, [2, 3, 1]].sum(axis=0)               # sum of atomic dipoles
    print(f"{method:5s} |mu_q| = {np.linalg.norm(charge_dipole) * EA0_TO_DEBYE:.3f} D   "
          f"|sum mu_a| = {np.linalg.norm(atomic_dipoles) * EA0_TO_DEBYE:.3f} D   "
          f"|mu_q + sum mu_a| = {np.linalg.norm(charge_dipole + atomic_dipoles) * EA0_TO_DEBYE:.3f} D   "
          f"cos(angle) = {charge_dipole @ atomic_dipoles / np.linalg.norm(charge_dipole) / np.linalg.norm(atomic_dipoles):+.3f}")
print("Psi4:", np.linalg.norm(psi4_dipole) * EA0_TO_DEBYE)
```
For water B, the charges alone give 2.47 D (MBIS), 2.37 (L-ISA), 2.37 (ISA) and 2.42 D (GISA). The atomic
dipoles give 0.61, 0.51, 0.52 and 0.56 D, pointing the **opposite** way (cos = $-1$). In every case the sum is 1.859 D,
the Psi4 dipole. The point charges overestimate the dipole. Almost all of the opposing atomic dipole is on O
(0.50–0.60 D; the H atomic dipoles are only about 0.08 D, along the bonds): the O atom's electron density is displaced
*towards* the H atoms, into the O–H bonds, which partly undoes the charge transfer from H to O that the charges describe.
Different methods share the dipole differently between the two parts, but the total is fixed. This is why charge-only models need "fitted" charges that
differ from any atoms-in-molecules charges.
"""),
solution("9.5", r"""
```python
mbis_std = models["mbis"].rotate(R_STD, center=total_moments.positions[0])
labels = harmonics.labels(LMAX)
s_columns = [i for i, lab in enumerate(labels) if lab.endswith("s")]
odd_c_columns = [i for i, lab in enumerate(labels) if lab.endswith("c") and int(lab[1:-1]) % 2 == 1]
for atom in (0, 1):
    print(mbis_std.labels[atom], "max |s|:", np.abs(mbis_std.Q[atom, s_columns]).max(),
          " max |odd-m c|:", np.abs(mbis_std.Q[atom, odd_c_columns]).max())
```
**Site symmetry.** O lies on both mirror planes and on the $C_2$ axis, so all of $C_{2v}$ leaves it fixed: on O the
$s$ components (molecular-plane reflection) *and* the odd-$m$ components ($C_2$) must vanish, as for the whole molecule.
H1 lies only in the molecular plane: that reflection leaves it fixed, so its $s$ components must vanish, but its odd-$m$
$c$ components are allowed (the $C_2$ rotation moves H1 onto H2), and indeed they are large.

**Numerically**, the odd-$m$ components on O are zero to about $10^{-10}$, but the $s$ components on O and H1 are only about
$10^{-4}$. The integration grid lives in the *lab* frame. There, the operation that swaps the H atoms is $z \to -z$, and the
Becke–Lebedev grid has that symmetry exactly. The molecular plane, however, is not aligned with the lab axes, so the grid
breaks that reflection slightly, and the grid-integrated atomic moments inherit an error of about $10^{-4}$. Psi4's total
moments are computed analytically, so they have exact zeros. Symmetry is therefore a quick measure of integration-grid error:
try `preset="veryfine"` in Section 5 and watch these numbers shrink.
"""),
solution("for the further exercises", r"""
1. CO$_2$ is neutral and centrosymmetric, so $q = 0$ and $\boldsymbol\mu = 0$: the **quadrupole** is the first non-vanishing
   moment, and it is origin-independent (exercise 4 below). The total octupole also vanishes by inversion symmetry.
2. Typically the dipole changes very little, and the changes grow with rank: the higher moments weight the density tail
   ($\propto r^l$), which is what the extra diffuse functions describe.
3. With `GRAC = 0` the density tail is too diffuse. The dipole changes slightly; the octupole and hexadecapole change much more,
   again because of the factor $r^l$. This is why SAPT(DFT) and these tutorials use the asymptotic correction.
4. $R_{1\kappa}(\mathbf r+\mathbf d) = R_{1\kappa}(\mathbf r) + R_{1\kappa}(\mathbf d)$, so $\mathbf Q'_1 = \mathbf Q_1 + q\,\mathbf d$,
   which equals $\mathbf Q_1$ when $q = 0$. For $l = 2$, $R_{2\kappa}(\mathbf r+\mathbf d)$ contains terms of degree 2, 1 and 0 in
   $\mathbf r$. The degree-1 terms give contributions linear in $\boldsymbol\mu$ and the degree-0 terms contributions proportional
   to $q$. Both vanish if $q = 0$ and $\boldsymbol\mu = 0$, so $\mathbf Q'_2 = \mathbf Q_2$. Numerically: `shift(Q, d, 4)[4:9]` equals
   `Q[4:9]` for any `d` when `Q[0:4]` are zero.
""")]

cells += [md(r"""
## References

<!-- CHECK-REF: every entry below was written from memory; verify journal, volume, page and year. -->

1. A. J. Stone, *The Theory of Intermolecular Forces*, 2nd ed. (Oxford University Press, 2013). <!-- CHECK-REF -->
2. P. Jurečka, J. Šponer, J. Černý and P. Hobza, *Phys. Chem. Chem. Phys.* **8**, 1985 (2006) (S22). <!-- CHECK-REF -->
3. M. Grüning, O. V. Gritsenko, S. J. A. van Gisbergen and E. J. Baerends, *J. Chem. Phys.* **114**, 652 (2001) (GRAC). <!-- CHECK-REF -->
4. D. G. A. Smith *et al.*, *J. Chem. Phys.* **152**, 184108 (2020) (Psi4 1.4). <!-- CHECK-REF -->
5. F. L. Hirshfeld, *Theor. Chim. Acta* **44**, 129 (1977). <!-- CHECK-REF -->
6. T. C. Lillestolen and R. J. Wheatley, *Chem. Commun.* 5909 (2008) (ISA). <!-- CHECK-REF -->
7. T. Verstraelen, P. W. Ayers, V. Van Speybroeck and M. Waroquier, *Chem. Phys. Lett.* **545**, 138 (2012) (GISA). <!-- CHECK-REF -->
8. T. Verstraelen, S. Vandenbrande, F. Heidar-Zadeh, L. Vanduyfhuys, V. Van Speybroeck, M. Waroquier and P. W. Ayers,
   *J. Chem. Theory Comput.* **12**, 3894 (2016) (MBIS). <!-- CHECK-REF -->
9. Y. Cheng, E. Cancès, V. Ehrlacher, A. J. Misquitta and B. Stamm, *J. Chem. Phys.* **162**, 074116 (2025) (L-ISA, horton-part). <!-- CHECK-REF -->
10. A. J. Misquitta, A. J. Stone and F. Fazeli, *J. Chem. Theory Comput.* **10**, 5405 (2014) (BS-ISA). <!-- CHECK-REF -->
11. R. F. Nalewajski and R. G. Parr, *Proc. Natl. Acad. Sci. USA* **97**, 8879 (2000) (information-theoretic AIM). <!-- CHECK-REF -->
12. C. Adamo and V. Barone, *J. Chem. Phys.* **110**, 6158 (1999) (PBE0). <!-- CHECK-REF -->
13. R. A. Kendall, T. H. Dunning and R. J. Harrison, *J. Chem. Phys.* **96**, 6796 (1992) (aug-cc-pVXZ). <!-- CHECK-REF -->
14. A. D. Becke, *J. Chem. Phys.* **88**, 2547 (1988) (molecular integration grids). <!-- CHECK-REF -->
15. A. J. Stone, *Chem. Phys. Lett.* **83**, 233 (1981); A. J. Stone, *J. Chem. Theory Comput.* **1**, 1128 (2005) (DMA/GDMA). <!-- CHECK-REF -->
16. A. Tehrani *et al.*, *J. Chem. Phys.* **160**, 172503 (2024) (qc-grid); T. D. Kim *et al.*, *J. Chem. Phys.* **161**, 042503 (2024) (gbasis);
    T. Verstraelen *et al.*, *J. Comput. Chem.* **42**, 458 (2021) (iodata). <!-- CHECK-REF -->
17. A. J. Misquitta, *A symmetry-adapted perturbation theory based on density functional description of monomers*,
    PhD thesis, University of Delaware (2004): the development of SAPT(DFT); source of the helium figures (near-exact
    potential computed by D. J. Tozer).
18. Multiplicative Kohn–Sham (MKS) potentials: M. J. Allen and D. J. Tozer, *Mol. Phys.* **100**, 433 (2002). <!-- CHECK-REF -->
19. A. D. Boese and N. C. Handy, *J. Chem. Phys.* **114**, 5497 (2001) (HCTH407). <!-- CHECK-REF -->
20. D. J. Tozer and N. C. Handy, *J. Chem. Phys.* **109**, 10180 (1998) (asymptotic correction with the Fermi–Amaldi
    potential); E. Fermi and E. Amaldi, *Mem. R. Accad. Italia* **6**, 119 (1934). <!-- CHECK-REF -->
""")]

write(HERE.parent / "3_computational" / "01_multipoles_psi4_hortonpart.ipynb", cells)
