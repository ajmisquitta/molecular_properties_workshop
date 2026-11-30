"""Build notebooks/01_multipoles_psi4_hortonpart.ipynb.  Run: python notebooks/_build/build_nb01.py"""

from pathlib import Path

from nbtools import code, hint, md, solution, write

HERE = Path(__file__).resolve().parent
cells = []

# =============================================================================
cells += [md(r"""
# Notebook 1: From an XYZ file to total and distributed multipoles

**Distributed multipole models with Psi4 and horton-part.** Notation: A. J. Stone, *The Theory of
Intermolecular Forces*, 2nd ed. (OUP, 2013), throughout. Atomic units unless stated.

In this notebook you will

1. recall how the multipole moments $Q_{l\kappa}$ of a charge distribution are defined (Stone's notation);
2. take a molecule from an XYZ file, run a DFT calculation with **Psi4**, and obtain its *total*
   (single-centre) multipole moments up to rank 4;
3. pass the wavefunction to **horton-part** and partition the electron density into atoms with
   several *stockholder* methods (MBIS, L-ISA, ISA, GISA), giving *distributed* multipoles;
4. check that the distributed moments add up to the total moments, and compare the methods.

**Time:** about 2.5 hours. **Compute:** about a minute per method for water with aug-cc-pVDZ.

**Two ways to run.** With the full `dmtut` environment the notebook runs everything (`RUN_MODE = "compute"`).
Without Psi4/horton-part it uses stored results (`RUN_MODE = "precomputed"`) and skips the few cells
that need a wavefunction. `RUN_MODE = "auto"` picks for you.
"""),
code(r"""
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path.cwd().resolve()                      # find the repository root
while not (ROOT / "pyproject.toml").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent

from dmtools import harmonics as h
from dmtools.geometry import Geometry
from dmtools.io_formats import from_json, read_punch, to_json, write_punch
from dmtools.moments import rank_magnitudes, shift
from dmtools.references import basis_code, lookup_grac, store_grac
from dmtools.units import BOHR_TO_ANGSTROM, EA0_TO_DEBYE, HARTREE_TO_EV

# ---- choices you can change ------------------------------------------------
RUN_MODE = "auto"                                # "compute", "precomputed" or "auto"
XYZ = ROOT / "data/xyz/h2o_B_s22_2.xyz"          # water molecule B of the S22 water dimer
FUNCTIONAL = "pbe0"
BASIS = "aug-cc-pvdz"                            # "aug-cc-pvtz": better, slower
LMAX = 4                                         # highest rank of the multipoles
METHODS = ["mbis", "lisa", "isa", "gisa"]        # horton-part partitioning methods
# ------------------------------------------------------------------------------

def _have(*mods):
    try:
        for m in mods:
            __import__(m)
        return True
    except ImportError:
        return False

HAVE_PSI4, HAVE_HORTON = _have("psi4"), _have("horton_part")
HAVE_GRID = _have("iodata", "grid", "gbasis")
if RUN_MODE == "auto":
    RUN_MODE = "compute" if (HAVE_PSI4 and HAVE_HORTON) else "precomputed"
COMPUTE = RUN_MODE == "compute"

geom = Geometry.from_xyz(XYZ)
TAG = f"{geom.name}_{basis_code(BASIS)}"
STORED = ROOT / "data/precomputed"               # stored results (read-only)
MINE = ROOT / "data/moments"                     # your own results
OUT = MINE if COMPUTE else STORED
MINE.mkdir(parents=True, exist_ok=True)
if COMPUTE:
    from dmtools import horton_driver as hd
    from dmtools import psi4_driver as pd
    psi4 = pd.setup(memory="4 GB", output_file=str(MINE / f"{TAG}_psi4.out"))
elif not (STORED / f"{TAG}_total.json").exists():
    raise FileNotFoundError(f"no stored results for {TAG}; try BASIS = 'aug-cc-pvdz'")
print(f"RUN_MODE = {RUN_MODE}  (Psi4: {HAVE_PSI4}, horton-part: {HAVE_HORTON}, grid tools: {HAVE_GRID})")
print(f"molecule {geom.name}: {FUNCTIONAL}/{BASIS}; results in {OUT.relative_to(ROOT)}/{TAG}_*")
""")]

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

The cell below prints the polynomials $R_{l\kappa}$ for $l\le 2$, generated exactly by `dmtools.harmonics`.
"""),
code(r"""
def poly_str(l, m=0, cs=""):
    terms = []
    for (i, j, k), c in sorted(h.solid_harmonic_coeffs(l, m, cs).items(), reverse=True):
        mono = "".join(v + (f"^{p}" if p > 1 else "") for v, p in zip("xyz", (i, j, k)) if p)
        terms.append(f"{c:+.4f} {mono or '1'}")
    return "  ".join(terms)

for lab in h.labels(2):
    print(f"R_{lab:<4s} = {poly_str(*h.parse_label(lab))}")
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
Write both quantities as integrals over $\rho$: $Q_{21c} = \int\rho\,R_{21c}$, and evaluate
$\Theta_{xz}$ from its definition. The $r^2\delta_{\alpha\beta}$ term does not contribute to an
off-diagonal element. Then eliminate $\int\rho\,xz$.
"""),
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
bohr. The molecule here is water B, cut from the S22 water dimer: it keeps the coordinates it has
*in the dimer*, which is what we need in Notebook 3.
"""),
code(r"""
print(XYZ.read_text())
c = geom.coords_angstrom
r1, r2 = np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[2] - c[0])
ang = np.degrees(np.arccos((c[1] - c[0]) @ (c[2] - c[0]) / (r1 * r2)))
print(f"O-H = {r1:.4f}, {r2:.4f} A;  H-O-H = {ang:.2f} deg;  COM = {geom.center_of_mass() * BOHR_TO_ANGSTROM} A")
print("\nPsi4 molecule block:\n" + geom.psi4_string())
"""),
md(r"""
The Psi4 block fixes the frame. Without them Psi4 would move the molecule to its centre of mass
(`no_com` prevents this), rotate it to its principal axes (`no_reorient`), and use point-group
symmetry (`symmetry c1` turns it off). Then Psi4, horton-part and the dimer geometries would no longer
share one set of axes.

> **Exercise 2.1.** Why would a silent reorientation corrupt the *distributed* multipoles of molecule B
> when they are later combined with those of molecule A in Notebook 3, even though the energy of B
> alone is unchanged?
"""),
hint(r"""
Which quantities in a `SiteMultipoles` object depend on the choice of axes, and which do not? The
interaction energy of A and B depends on their *relative* position and orientation.
""")]

# =============================================================================
cells += [md(r"""
## 3. Level of theory: PBE0 with an asymptotic correction (GRAC)

Higher multipole moments, and the potential outside the molecule, depend on the *tail* of the density,
which decays as $e^{-2\sqrt{2I}\,r}$, with $I$ the ionisation potential. Standard functionals have the wrong
asymptotic exchange–correlation potential, so their tails are too diffuse. The **GRAC** correction shifts the
bulk potential by $\Delta = I - |\varepsilon_{\rm HOMO}|$, which restores the right tail. SAPT(DFT) uses
the same correction, so this keeps our monomer densities consistent with the reference energies in Notebook 3.

$I$ comes from a $\Delta$SCF calculation (cation minus neutral). The shift is cached, so it is
computed only once per molecule and basis.
"""),
code(r"""
grac_mine, grac_stored = MINE / "grac_shifts.json", ROOT / "data/reference/grac_shifts.json"
g = lookup_grac(grac_mine, geom.name, FUNCTIONAL, BASIS) or lookup_grac(grac_stored, geom.name, FUNCTIONAL, BASIS)
if g is None:
    if not COMPUTE:
        raise RuntimeError("no stored GRAC shift for this molecule and basis")
    t0 = time.time()
    g = pd.grac_shift(geom, FUNCTIONAL, BASIS)
    store_grac(grac_mine, geom.name, g)
    print(f"computed in {time.time() - t0:.1f} s")
GRAC = g["shift"]
print(f"IP (Delta-SCF)  = {g['IP']:.6f} E_h = {g['IP'] * HARTREE_TO_EV:.3f} eV")
print(f"eps_HOMO        = {g['eps_HOMO']:.6f} E_h = {g['eps_HOMO'] * HARTREE_TO_EV:.3f} eV")
print(f"GRAC shift      = {GRAC:.6f} E_h = {GRAC * HARTREE_TO_EV:.3f} eV")
""")]

# =============================================================================
cells += [md(r"""
## 4. Total (single-centre) multipole moments

We run PBE0 + GRAC and ask Psi4 (`oeprop`, `MULTIPOLE(4)`) for the moments. Psi4 reports *raw* Cartesian
moments $\int\rho\,x^iy^jz^k$ about its origin $(0,0,0)$. `dmtools` converts them exactly to $Q_{l\kappa}$
(each $R_{l\kappa}$ is a polynomial) and moves them to the COM with the exact shift formula.
"""),
code(r"""
if COMPUTE:
    t0 = time.time()
    E, wfn = pd.run_scf(geom, FUNCTIONAL, BASIS, grac_shift=GRAC)
    tot = pd.total_moments(wfn, geom, "COM", lmax=LMAX)
    tot.meta.update({"functional": FUNCTIONAL, "basis": BASIS, "grac_shift": GRAC, "energy": E})
    to_json(tot, OUT / f"{TAG}_total.json")
    print(f"E(PBE0-GRAC) = {E:.8f} E_h   [{time.time() - t0:.1f} s]")
else:
    tot = from_json(OUT / f"{TAG}_total.json")
    print(f"loaded {TAG}_total.json; E = {tot.meta.get('energy')}")
print(tot.table())
mu = np.linalg.norm(tot.Q[0, 1:4])
print(f"\n|mu| = {mu:.4f} e a0 = {mu * EA0_TO_DEBYE:.3f} D   (experiment: 1.855 D)")
"""),
md(r"""
**Symmetry.** In this frame (the S22 dimer frame) water has no special orientation, so almost every
component is non-zero. Rotate the moments into a **standard frame**: the $C_2$ axis along $z$ (pointing
from the H atoms to O) and the molecule in the $xz$ plane. `SiteMultipoles.rotate` applies the real
rotation matrices $D^l$ rank by rank.
"""),
code(r"""
def standard_frame(g):
    O, H1, H2 = g.coords
    ez = O - 0.5 * (H1 + H2); ez /= np.linalg.norm(ez)
    ex = (H1 - H2) - ((H1 - H2) @ ez) * ez; ex /= np.linalg.norm(ex)
    return np.array([ex, np.cross(ez, ex), ez])     # rows: new axes

R_STD = standard_frame(geom)
tot_std = tot.rotate(R_STD, center=tot.positions[0])
print(tot_std.table())
print("\nrank magnitudes |Q_l| (frame-independent):", np.round(rank_magnitudes(tot.Q)[0], 4),
      "\n                                   std frame:", np.round(rank_magnitudes(tot_std.Q)[0], 4))
"""),
md(r"""
> **Exercise 4.1.** In the standard frame only $Q_{l0}$ and $Q_{l\kappa}$ with $\kappa = 2c, 4c$ survive.
> Explain this using the $C_{2v}$ symmetry of water: which components change sign under the reflection
> $y\to-y$, and which under the $C_2$ rotation about $z$?
>
> **Exercise 4.2.** The quadrupole tensor $\Theta_{\alpha\beta}$ in the standard frame is printed below.
> Check that it is traceless and diagonal, and that its elements agree with the $Q_{2\kappa}$ above.
"""),
hint(r"""
**4.1.** $R_{lmc} \propto \cos m\phi$ and $R_{lms} \propto \sin m\phi$, times a function of $r$ and
$\theta$. What does the reflection $y \to -y$ do to $\phi$? What does a rotation by $\pi$ about $z$ do to $\phi$?
A component can be non-zero only if it is unchanged by every symmetry operation of the molecule.

**4.2.** Use the relations in Section 1: the off-diagonal elements are proportional to $Q_{21c}$, $Q_{21s}$ and
$Q_{22s}$; the diagonal follows from $Q_{20}$, $Q_{22c}$ and $\Theta_{xx}+\Theta_{yy}+\Theta_{zz}=0$.
"""),
code(r"""
q, mu_vec, theta = h.cartesian_rank2_from_spherical(tot_std.Q[0])
print("q =", round(q, 8), "\nmu (x, y, z) =", np.round(mu_vec, 5), "e a0\nTheta =\n", np.round(theta, 5), "e a0^2")
"""),
md(r"""
**Origin dependence, numerically.** Move the expansion origin from the COM to the O nucleus.
"""),
code(r"""
O_pos = geom.coords[0]
Q_O = shift(tot.Q[0], tot.positions[0] - O_pos, LMAX)
print("rank   |Q_l| about COM   |Q_l| about O")
for l, (a, b) in enumerate(zip(rank_magnitudes(tot.Q[0]), rank_magnitudes(Q_O))):
    print(f"  {l}     {a:12.5f}    {b:12.5f}")
""")]

# =============================================================================
cells += [md(r"""
## 5. Handing the wavefunction to horton-part

horton-part works with the **electron density on an integration grid**. We write the Psi4
wavefunction to a formatted checkpoint (`.fchk`) file. `iodata` reads the basis set and density matrix,
`qc-grid` builds an atom-centred Becke–Lebedev grid, and `gbasis` evaluates $\rho_e$ on it.

Two checks guard against the classic errors of this hand-over (wrong basis-function ordering or
normalisation): the density must integrate to $N$, and the moments integrated on the grid must equal
Psi4's.
"""),
code(r"""
FCHK = OUT / f"{TAG}.fchk"
if COMPUTE:
    pd.write_fchk(wfn, FCHK)
dens = None
if HAVE_GRID and FCHK.exists():
    from dmtools import horton_driver as hd
    t0 = time.time()
    dens = hd.load_density(FCHK, preset="fine", nrad=150)
    print(f"grid: {dens.grid.size} points; integral of rho = {dens.nelectrons:.6f} (N = {geom.nelectrons})"
          f"   [{time.time() - t0:.1f} s]")
    gm = hd.grid_moments(dens, tot.positions[0], LMAX)
    rel = [np.linalg.norm(gm.Q[0, l*l:(l+1)**2] - tot.Q[0, l*l:(l+1)**2]) / np.linalg.norm(tot.Q[0, l*l:(l+1)**2])
           for l in range(1, LMAX + 1)]
    print(f"total charge on the grid: {gm.Q[0, 0]:+.1e};  relative difference grid vs Psi4, l = 1..4:",
          " ".join(f"{x:.1e}" for x in rel))
else:
    print("skipped: needs the fchk file and iodata/qc-grid/gbasis (full environment)")
"""),
code(r"""
if dens is not None:
    # electron density in the molecular plane (standard frame: the xz plane)
    x = np.linspace(-4.0, 4.0, 161); z = np.linspace(-4.0, 4.0, 161)
    X, Z = np.meshgrid(x, z)
    plane = np.column_stack([X.ravel(), np.zeros(X.size), Z.ravel()])
    centre = tot.positions[0]
    pts = centre + plane @ R_STD                 # standard frame -> lab frame
    rho = dens.density_at(pts).reshape(X.shape)
    atoms = (geom.coords - centre) @ R_STD.T
    fig, ax = plt.subplots(figsize=(5.5, 5))
    cs = ax.contourf(X * BOHR_TO_ANGSTROM, Z * BOHR_TO_ANGSTROM, np.log10(np.maximum(rho, 1e-8)),
                     levels=np.arange(-6, 2.5, 0.5), cmap="viridis")
    ax.contour(X * BOHR_TO_ANGSTROM, Z * BOHR_TO_ANGSTROM, rho, levels=[1e-3], colors="w", linewidths=1.5)
    ax.plot(atoms[:, 0] * BOHR_TO_ANGSTROM, atoms[:, 2] * BOHR_TO_ANGSTROM, "r+", ms=12)
    fig.colorbar(cs, label=r"$\log_{10}\,\rho_e$ / a.u.")
    ax.set(xlabel="x / Å", ylabel="z / Å", title="electron density in the molecular plane\n" + r"(white contour: $\rho_e = 10^{-3}$ a.u.)")
    ax.set_aspect("equal"); plt.show()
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
| Hirshfeld | free, neutral atoms (fixed) | Hirshfeld 1977 |
| ISA | spherical average of the AIM itself (iterated to self-consistency) | Lillestolen & Wheatley 2008 |
| GISA | ISA, with $\rho^0_a$ expanded in Gaussians | Verstraelen et al. 2012 |
| MBIS | a few Slater-type shells, one per atomic shell; parameters are physical | Verstraelen et al. 2016 |
| L-ISA | linear expansion in basis functions, solved as a convex optimisation | Cheng, Cancès, Ehrlacher, Misquitta & Stamm 2025 |

The ISA family can all be derived by minimising a Kullback–Leibler divergence between $\rho_a$ and
$\rho^0_a$ (see `notebooks/04_stockholder_kl.ipynb` and `slides/kl_divergence_aim.pdf` in the parent
series). Because the ISA pro-atoms are as spherical as the molecule allows, the atomic high-rank moments
are small, and distributed expansions converge quickly.

The **distributed multipoles** of atom $a$ are taken about its own nucleus:
$Q^a_{l\kappa} = Z_a\delta_{l0} - \int \rho^e_a(\mathbf r) R_{l\kappa}(\mathbf r-\mathbf R_a)\,d^3r$.
""")]

# =============================================================================
cells += [md(r"""
## 7. Running horton-part

First the raw horton-part interface for one method, so you can see exactly what goes in and comes out.
Then `dmtools.horton_driver.partition` runs each method in turn (it is the same call, plus bookkeeping).
"""),
code(r"""
if COMPUTE:
    import contextlib, io
    from horton_part import MBISWPart
    with contextlib.redirect_stdout(io.StringIO()):            # horton-part is chatty
        part = MBISWPart(coordinates=dens.coordinates, numbers=dens.numbers,
                         pseudo_numbers=dens.numbers.astype(float), grid=dens.grid,
                         moldens=dens.rho, lmax=LMAX, threshold=1e-8, maxiter=1000)
        part.do_all()
    print("charges:", np.round(part.cache["charges"], 5))
    print("pure_multipoles shape:", np.asarray(part.cache["pure_multipoles"]).shape,
          "= (atoms, (lmax+1)^2), Stone's order")
else:
    print("skipped in precomputed mode")
"""),
code(r"""
models, parts = {}, {}
for method in METHODS:
    path = OUT / f"{TAG}_{method}.json"
    if COMPUTE:
        t0 = time.time()
        model, part = hd.partition(dens, method, lmax=LMAX)
        model.meta.update({"functional": FUNCTIONAL, "basis": BASIS, "grac_shift": GRAC})
        to_json(model, path)
        write_punch(model, path.with_suffix(".mom"), title=f"{geom.name} {method.upper()}")
        parts[method] = part
        print(f"{method:5s}: {model.meta['niter']} iterations, {time.time() - t0:.1f} s")
    elif path.exists():
        model = from_json(path)
        print(f"{method:5s}: loaded")
    else:
        print(f"{method:5s}: no stored result"); continue
    models[method] = model
"""),
code(r"""
if parts:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for method, part in parts.items():
        try:
            hc = np.asarray(part.cache["history_charges"]); he = np.asarray(part.cache["history_entropies"])
        except Exception:
            continue
        axes[0].semilogy(np.abs(hc[:, 0] - hc[-1, 0]) + 1e-16, label=method)
        axes[1].semilogy(np.abs(he - he[-1]) + 1e-16, label=method)
    axes[0].set(xlabel="iteration", ylabel=r"$|q_O - q_O^{\rm final}|$", title="convergence of the O charge")
    axes[1].set(xlabel="iteration", ylabel="|S - S_final|", title="convergence of the KL entropy")
    for a in axes: a.legend()
    plt.tight_layout(); plt.show()
""")]

# =============================================================================
cells += [md(r"""
## 8. Validation: distributed moments must add up to the total moments

Shift every atom's moments to the COM (exactly, rank by rank) and add them. The result must equal the
molecular moments from Psi4, whatever the partitioning. Any difference is integration-grid error.
"""),
code(r"""
com = tot.positions[0]
print("method    sum of q_a     relative error of the summed |Q_l| vs Psi4, l = 1 ... 4")
for method, model in models.items():
    summed = model.total(com, LMAX).Q[0]
    rel = [np.linalg.norm(summed[l*l:(l+1)**2] - tot.Q[0, l*l:(l+1)**2]) / np.linalg.norm(tot.Q[0, l*l:(l+1)**2])
           for l in range(1, LMAX + 1)]
    print(f"{method:6s}  {summed[0]:+.1e}       " + "   ".join(f"{x:.1e}" for x in rel))
""")]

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
if parts and dens is not None:
    show = [m for m in ("mbis", "isa") if m in parts]
    x = np.linspace(-3.0, 3.0, 151); z = np.linspace(-3.0, 3.0, 151)
    X, Z = np.meshgrid(x, z)
    plane = np.column_stack([X.ravel(), np.zeros(X.size), Z.ravel()])
    centre = tot.positions[0]
    pts = centre + plane @ R_STD
    rho = dens.density_at(pts).reshape(X.shape)
    atoms = (geom.coords - centre) @ R_STD.T
    XA, ZA = X * BOHR_TO_ANGSTROM, Z * BOHR_TO_ANGSTROM
    fig, axes = plt.subplots(len(show), 2, figsize=(9.5, 4.4 * len(show)), squeeze=False)
    for row, m in enumerate(show):
        W = hd.aim_weights_at(parts[m], pts)
        for col, (a, lab) in enumerate([(0, "O"), (1, "H1")]):
            ax = axes[row, col]
            Wa = W[:, a].reshape(X.shape)
            cs = ax.contourf(XA, ZA, Wa, levels=np.linspace(0, 1, 11), cmap="magma")
            ax.contour(XA, ZA, Wa, levels=[0.5], colors="c", linewidths=2)
            ax.contour(XA, ZA, rho, levels=[1e-3], colors="w", linestyles="--", linewidths=1)
            ax.plot(atoms[:, 0] * BOHR_TO_ANGSTROM, atoms[:, 2] * BOHR_TO_ANGSTROM, "w+", ms=10)
            ax.set(title=f"{m.upper()}: $w_{{\\rm {lab}}}(\\mathbf{{r}})$", xlabel="x / Å", ylabel="z / Å")
            ax.set_aspect("equal")
    fig.colorbar(cs, ax=axes, shrink=0.6, label="weight")
    plt.show()
else:
    print("skipped: AIM weights need the horton-part objects (compute mode)")
"""),
code(r"""
if parts and dens is not None:
    # a cut along the O-H1 bond, extended beyond both atoms
    O, H1 = geom.coords[0], geom.coords[1]
    u = (H1 - O) / np.linalg.norm(H1 - O)
    t = np.linspace(-1.5, 3.0, 400) / BOHR_TO_ANGSTROM        # bohr, measured from O along O->H1
    line = O + t[:, None] * u
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for m, part in parts.items():
        ax.plot(t * BOHR_TO_ANGSTROM, hd.aim_weights_at(part, line)[:, 1], label=f"{m}: $w_{{\\rm H1}}$")
    ax.axvline(0, color="k", lw=0.8); ax.axvline(np.linalg.norm(H1 - O) * BOHR_TO_ANGSTROM, color="k", lw=0.8)
    ax.set(xlabel="distance from O along the O-H1 bond / Å", ylabel="weight of H1", ylim=(-0.02, 1.02))
    ax2 = ax.twinx()
    ax2.semilogy(t * BOHR_TO_ANGSTROM, dens.density_at(line), "k:", label=r"$\rho_e$")
    ax2.set_ylabel(r"$\rho_e$ / a.u. (dotted)")
    ax.legend(loc="center left", fontsize=8); plt.tight_layout(); plt.show()
"""),
md(r"""
> **Exercise 9.0.** Where along the O–H bond does H take over ($w_{\rm H} = \tfrac12$)? Is it the bond
> midpoint? Why is the hydrogen "atom" so small, and why does $w_{\rm H}$ fall again beyond the H nucleus?
> Which method gives H the largest domain, and how does that relate to the H charges in the table below?
"""),
hint(r"""
Measure the crossover point on the cut and compare it with the O–H bond length (0.96 Å). At any point,
the atom whose *pro-atom* density is largest takes the biggest share. How many electrons does the H pro-atom hold
(look at the H charges)? Far from the molecule, which pro-atom density decays more slowly?
"""),
code(r"""
labels = next(iter(models.values())).labels
print("method " + "".join(f"{s:>10s}" for s in labels))
for method, model in models.items():
    print(f"{method:6s} " + "".join(f"{q:10.4f}" for q in model.Q[:, 0]))

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
w = 0.8 / (len(models) + 1)
for ax, site in zip(axes, [0, 1]):
    for k, (method, model) in enumerate(models.items()):
        ax.bar(np.arange(LMAX + 1) + (k - len(models) / 2) * w, rank_magnitudes(model.Q[site]), width=w, label=method)
    ax.bar(np.arange(LMAX + 1) + (len(models) / 2) * w, rank_magnitudes(tot.Q[0]), width=w,
           color="0.75", edgecolor="0.4", hatch="//", label="single-centre (COM)")
    ax.set_yscale("log"); ax.set_xticks(range(LMAX + 1))
    ax.set(xlabel="rank l", title=f"|Q_l| on {labels[site]}")
axes[0].set_ylabel(r"$|Q_l|$ / $e\,a_0^l$"); axes[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
"""),
md(r"""
> **Exercise 9.1.** Compare the atomic $|Q_l|$ with the single-centre $|Q_l|$ (grey hatched bars). Why do the
> single-centre moments grow with $l$ while the atomic ones do not? What does this imply for the
> convergence of the two expansions (Notebooks 2 and 3)?
"""),
hint(r"""
Move one atom's charge $q_a$ from its nucleus to the COM, a distance $d_a$ away, with the shift formula. Its
rank-$l$ contributions grow like $q_a d_a^{\,l}$. Compare $d_a$ (about 1–2 bohr here) with the size of an atom's
own density. For convergence, think of the ratio (size of the charge distribution)/(distance to the field point).
"""),
md(r"""
**Basis-space partitioning, for contrast.** Stone's distributed multipole analysis (GDMA) assigns density
via the basis functions rather than the density itself. The files in `data/examples` contain GDMA and BS-ISA
(basis-space ISA, from CamCASP) moments for water, at a different geometry and level of theory.
"""),
code(r"""
for f in ["h2o_gdma_Z4_L5.mom", "h2o_bsisa_L4.mom"]:
    m = read_punch(ROOT / "data/examples" / f, lmax=4)
    masses = np.array([15.9949, 1.00783, 1.00783]); c = masses @ m.positions / masses.sum()
    t = m.total(c)
    print(f"{f:22s} charges {np.round(m.Q[:, 0], 4)}   |mu| = {np.linalg.norm(t.Q[0, 1:4]) * EA0_TO_DEBYE:.3f} D"
          f"   |Q_2| = {rank_magnitudes(t.Q[0])[2]:.4f}")
"""),
md(r"""
The site charges differ by a factor of two, yet the molecular dipole is identical: different
partitionings, same molecule.

> **Exercise 9.2.** Which of the methods computed above gives charges closest to BS-ISA? Is that what
> you expect from the descriptions in Section 6?
"""),
hint(r"""
BS-ISA is an ISA method whose pro-atoms are expanded in a (large) basis set. Which of the horton-part methods
is the *unconstrained* ISA, and which restrict the shape of the pro-atoms? Remember that the example files are for
a slightly different geometry and level of theory, so differences of about 0.01 e are not significant.
""")]

# =============================================================================
cells += [md(r"""
## 10. Summary

You now have, for one molecule, the **single-centre** moments about the COM and **distributed** moments
from several stockholder methods, all in one frame and in Stone's convention. They are stored as JSON
(`dmtools` format) and ORIENT/GDMA `.mom` files in `data/moments/` (or `data/precomputed/`).

* **Notebook 2** asks how well each model reproduces the electrostatic *potential* around the molecule.
* **Notebook 3** asks how well they reproduce the electrostatic *interaction energy* of two molecules,
  compared with SAPT(DFT), and introduces the **penetration energy**.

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
PBE0-GRAC/aug-cc-pVDZ (the default settings); yours will differ slightly with other settings.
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
$\Theta_{xy} = \tfrac{\sqrt3}{2}Q_{22s} = 0$, so the tensor is diagonal. Diagonal: $\Theta_{zz} = Q_{20} = -0.1003$;
$\Theta_{xx} - \Theta_{yy} = \sqrt3\,Q_{22c} = \sqrt3 \times 2.0937 = 3.6264$; tracelessness gives
$\Theta_{xx} + \Theta_{yy} = -\Theta_{zz} = 0.1003$. Hence $\Theta_{xx} = 1.8634$ and $\Theta_{yy} = -1.7630\ e\,a_0^2$, as printed.
The large $\Theta_{xx} - \Theta_{yy}$ reflects the in-plane H atoms (positive charge along $\pm x$) and the
out-of-plane lone pairs of O (negative charge along $\pm y$).
"""),
solution("9.0", r"""
* The crossover $w_{\rm H} = \tfrac12$ lies about 0.8 Å from O, well beyond the bond midpoint (0.48 Å). Close to the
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
BS-ISA gives $q_{\rm O} = -0.838$. Of the horton-part methods, **ISA** ($-0.826$) and **L-ISA** ($-0.821$) are closest, followed by
MBIS ($-0.860$) and GISA ($-0.813$). This is expected: BS-ISA is an ISA in which the pro-atoms are expanded in a large basis, so it
approaches the unconstrained ISA limit. MBIS (a few Slater shells) and GISA (a small Gaussian basis) restrict the pro-atom shapes more.
The example file is for a slightly different geometry and level of theory, so differences of about 0.01 e are not significant.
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

write(HERE.parent / "01_multipoles_psi4_hortonpart.ipynb", cells)
