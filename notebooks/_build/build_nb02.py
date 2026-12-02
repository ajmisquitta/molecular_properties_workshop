"""Build notebooks/02_potential_analysis.ipynb.  Run: python notebooks/_build/build_nb02.py

Notebook 2: how good is a multipole model? The electrostatic potential of a molecule, exact and from single-centre and
distributed multipoles. Plan: docs/plans/02_plan_nb02_potential_analysis.md (the lean version of 1 Dec 2026).

Conventions as in the other builders: a what/why note before every code cell, "Your turn" cells with collapsed
hints, solutions and references at the end, references tagged <!-- CHECK-REF -->.
"""

from pathlib import Path

from nbtools import code, hint, md, solution, write

HERE = Path(__file__).resolve().parent
cells = []

# =============================================================================
cells += [md(r"""
# Notebook 2: How good is a multipole model? The electrostatic potential

Notebook 1 gave you two kinds of model for the charge distribution of a molecule: **single-centre** moments about the
centre of mass, and **distributed** moments on the atoms (MBIS and L-ISA). Both have the same molecular moments. Here we
ask how well each reproduces the quantity that matters for interactions: the **electrostatic potential** $V(\mathbf r)$
around the molecule. The exact potential can be computed from the wavefunction, so this is a test against an exact
reference, which the atomic moments themselves never are.

You will see three regimes:

* **far away**, every model converges, and the error of a model truncated at rank $L$ falls off as a power of the
  distance;
* **at intermediate distances**, the single-centre expansion converges slowly or not at all, while the distributed
  one is already good;
* **close to the molecule**, no multipole model is exact, however high the rank. The electron density has no edge,
  and the potential of the part of it that "penetrates" past the point of interest is not described by any multipole
  series. This is **penetration**, and Section 4 shows what it does to interaction energies.

**Plan**

1. The exact potential and its multipole expansion
2. The stored data
3. Maps in the plane of the water molecule
4. Does a good potential give a good energy?
5. Where is the potential wrong? Along a line, and on the molecular surface
6. Formamide: where the single-centre expansion fails
7. Where are the errors? The potential on molecular surfaces in 3D
8. Discussion
9. Summary
10. Advanced: adding an explicit penetration term

Everything runs from stored data (`data/esp/`, made with `scripts/esp_data.py`). Prerequisite: Notebook 1.
"""),
md(r"""
## 1. The exact potential and its multipole expansion

The electrostatic potential of a molecule at a point $\mathbf r$ is that of its nuclei (charges $Z_a$ at
$\mathbf R_a$) and of its electron density $\rho$:
$$V(\mathbf r) = \sum_a \frac{Z_a}{|\mathbf r - \mathbf R_a|} - \int \frac{\rho(\mathbf r')}{|\mathbf r - \mathbf r'|}\,d^3r' .$$
For a Gaussian basis set the integral is known analytically, so $V$ can be computed exactly at any point from the
wavefunction (here with the `gbasis` library from the fchk file; Psi4 can do the same with `GRID_ESP`, and the test
suite checks that the two agree).

**The multipole expansion.** Expanding $1/|\mathbf r - \mathbf r'|$ about an origin $\mathbf O$ (Stone, ref. [1],
Ch. 2) gives
$$V(\mathbf r) \approx V_L(\mathbf r) = \sum_{l=0}^{L} \sum_{\kappa} Q_{l\kappa}\, I_{l\kappa}(\mathbf r - \mathbf O),
\qquad I_{l\kappa}(\mathbf r) = \frac{R_{l\kappa}(\mathbf r)}{r^{2l+1}},$$
with the same real solid harmonics $R_{l\kappa}$ that define the moments $Q_{l\kappa}$. The term of rank $l$ falls off as
$r^{-(l+1)}$. A **distributed** model has one such sum for each site $a$, with moments $Q^a_{l\kappa}$ about
$\mathbf R_a$. `dmtools.potential.multipole_potential` evaluates either.

**When does it converge?** The expansion of $1/|\mathbf r - \mathbf r'|$ converges only for
$|\mathbf r - \mathbf O| > |\mathbf r' - \mathbf O|$, that is, outside every bit of charge it describes.

* For **point charges** this gives a *sphere of divergence*: the series converges outside the smallest sphere about
  $\mathbf O$ that contains all the charges, and diverges inside it.
* A **molecular density** has no edge: it decays exponentially, so some charge always lies beyond any point. The series
  is then only *asymptotic*. Far away, low ranks are excellent. Close in, adding ranks first helps and then hurts, and
  even the best truncation leaves an error. That error comes from the density beyond the point, it decays roughly as
  fast as the density, and it is the **penetration** error of the potential.
* A **distributed** expansion has one small sphere for each atom instead of one large sphere for the molecule, so it
  converges much closer to the molecule [2]. Its penetration error remains, because the atoms' densities have no edges
  either.
"""),
md(r"""
## 2. The stored data

**What:** imports, choices, and the stored data. For each molecule `data/esp/<stem>.npz` holds the exact potential
`V` (hartree/$e$) and the density `rho` on four point sets (all coordinates in bohr):

* `plane_*`: a 0.15 Å grid in the molecular plane, ±6 Å around the centroid of the nuclei;
* `iso_*`: the isodensity surface $\rho = 10^{-3}$ a.u., a common definition of the molecular surface;
* `shell_k_*`: points on overlapping spheres of $k$ times the van der Waals radii, $k$ = 1.4–2.5;
* `line_*`: a line outwards from the heaviest atom.

The models are the single-centre moments about the centre of mass (`*_total.json`) and the distributed MBIS and L-ISA
moments (`*_mbis.json`, `*_lisa.json`) from `data/precomputed/`. **Why:** the exact potential costs about 20 ms a
point for formamide, which is too slow to compute in class; the hint below shows how to compute it yourself.
"""),
code(r"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import SymLogNorm

ROOT = Path.cwd().resolve()                         # the repository root (the folder with pyproject.toml)
while not (ROOT / "pyproject.toml").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent

from dmtools.io_formats import from_json
from dmtools.potential import multipole_potential
from dmtools.references import basis_code, stored_basis
from dmtools.units import BOHR_TO_ANGSTROM, HARTREE_TO_KJMOL as KJ

# ---- choices you can change ------------------------------------------------
BASIS = "auto"                   # "auto": aug-cc-pvtz if stored, else aug-cc-pvdz
LMAX = 4
# The models: display name -> (file tag in data/precomputed/, colour). "SC" is the single-centre model (moments about
# the centre of mass); the others are distributed (atoms-in-molecules) models. Colours are matplotlib colour names.
# To compare more partitionings, add e.g. "ISA": ("isa", "tab:green") and "GISA": ("gisa", "tab:cyan").
MODELS = {"SC": ("total", "black"), "MBIS": ("mbis", "tab:red"), "L-ISA": ("lisa", "tab:purple")}
DISTRIBUTED = ["MBIS", "L-ISA"]  # the distributed models shown in the figures and tables (any keys of MODELS)
# ------------------------------------------------------------------------------

if BASIS == "auto":
    BASIS = stored_basis(ROOT)
CODE = basis_code(BASIS)
WATER, FORMAMIDE, NEON = f"h2o_A_s22_2_{CODE}", f"formamide_A_s22_4_{CODE}", f"ne_{CODE}"

def esp_data(stem):
    return dict(np.load(ROOT / "data/esp" / f"{stem}.npz"))

def load_model(stem, name):
    # single-centre (SC) or distributed moments; the distributed ones are neutralised (Notebook 5, Section 2)
    m = from_json(ROOT / "data/precomputed" / f"{stem}_{MODELS[name][0]}.json")
    return m if name == "SC" else m.neutralised()

def errors(model, points, V):
    # Delta V_L = V_L - V_exact in kJ/mol per e, for L = 0..LMAX; shape (npts, LMAX + 1)
    VL = np.cumsum(multipole_potential(model, points, by_rank=True), axis=1)
    return (VL - V[:, None]) * KJ

def rms(x, axis=0):
    return np.sqrt(np.mean(x**2, axis=axis))

water = esp_data(WATER)
models = {name: load_model(WATER, name) for name in MODELS}
print("basis:", BASIS, "  stored point sets for water:",
      {k: v.shape for k, v in water.items() if k.endswith(("_points", "_verts"))})
"""),
hint(r"""
To compute the exact potential yourself (it needs the full environment, not the analysis-only one):

```python
from dmtools.horton_driver import load_density
dens = load_density(ROOT / "data/precomputed" / f"{WATER}.fchk")
V = dens.esp_at(points_bohr)          # hartree / e
```
`scripts/esp_data.py` does this for all the point sets of this notebook.
""", label="Computing the exact potential"),
md(r"""
**What:** a first check, far from the molecule. At 8 Å from the oxygen of water the exact potential should be almost
exactly that of the dipole, with small corrections from the higher ranks. **Why:** to see that the exact potential and
the moments of Notebook 1 belong together (same frame, same units, same sign convention) before we look at errors.
"""),
code(r"""
P, V = water["line_points"][-1:], water["line_V"][-1:]
sc = models["SC"]
by_rank = multipole_potential(sc, P, by_rank=True)[0] * KJ
print(f"at {water['line_s'][-1] * BOHR_TO_ANGSTROM:.1f} Å beyond O:  V_exact = {V[0] * KJ:8.4f} kJ/mol/e")
for l, x in enumerate(by_rank):
    print(f"   rank {l} term: {x:8.4f}    sum up to rank {l}: {by_rank[:l + 1].sum():8.4f}")
"""),
md(r"""
**Analysis.** The charge term is zero (a neutral molecule), the dipole term carries almost everything, and the sum up to rank 4
agrees with the exact potential to about $10^{-3}$ kJ/mol/$e$. Along this line (the symmetry axis of water) the
octupole term is larger than the quadrupole term: the component of water's quadrupole along its axis is small. We
will meet this again in Section 5.
"""),
md(r"""
## 3. Maps in the plane of the water molecule

**What:** the exact potential in the molecular plane, and the error $\Delta V_L = V_L - V$ of the single-centre model at
$L = 1, 2, 4$ (first row) and of each distributed model at $L = 0, 2, 4$ (one row each). The ranks and models are set
by `SC_MAP_RANKS`, `DM_MAP_RANKS` and `DISTRIBUTED`. The black line is the isodensity contour
$\rho = 10^{-3}$ a.u.; the crosses are the nuclei. The colour scale is logarithmic in both signs (`SymLogNorm`), so
that errors from 0.1 to 100 kJ/mol are all visible. **Why:** to see *where* each model fails before reducing it to a
number.
"""),
code(r"""
def plane_axes(d):
    # in-plane coordinates (angstrom) of the grid and of the nuclei
    u = d["plane_u"] * BOHR_TO_ANGSTROM
    nuc = (d["coordinates"] - d["centre"]) @ np.column_stack([d["e1"], d["e2"]]) * BOHR_TO_ANGSTROM
    return u, nuc

SC_MAP_RANKS = (1, 2, 4)        # ranks of the single-centre maps (first row, after the exact potential)
DM_MAP_RANKS = (0, 2, 4)        # ranks of the maps of each distributed model in DISTRIBUTED (one row per model)

def plane_maps(d, mods, sc_ranks=SC_MAP_RANKS, dm_ranks=DM_MAP_RANKS, distributed=DISTRIBUTED, vmax=100.0):
    # first row: exact V, then Delta V of the single-centre model; then one row of Delta V per distributed model
    u, nuc = plane_axes(d)
    n = len(u)
    rho = d["plane_rho"].reshape(n, n)
    rows = [[("exact", None)] + [("SC", L) for L in sc_ranks]] + [[(m, L) for L in dm_ranks] for m in distributed]
    ncol = max(len(r) for r in rows)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(3.7 * ncol, 3.5 * len(rows)), sharex=True, sharey=True,
                             layout="constrained", squeeze=False)
    norm = SymLogNorm(linthresh=0.1, vmin=-vmax, vmax=vmax)     # logarithmic in both signs
    for row, panels in zip(axes, rows):
        for ax, (name, L) in zip(row, panels):
            if name == "exact":
                Z, title = d["plane_V"].reshape(n, n) * KJ, "exact $V$"
            else:
                Z, title = errors(mods[name], d["plane_points"], d["plane_V"])[:, L].reshape(n, n), \
                           rf"$\Delta V$, {name}, $L = {L}$"
            im = ax.pcolormesh(u, u, Z.T, norm=norm, cmap="RdBu_r", shading="auto")
            ax.contour(u, u, rho.T, levels=[1e-3], colors="k", linewidths=0.8)   # the molecular surface
            ax.plot(nuc[:, 0], nuc[:, 1], "kx", ms=5)                              # the nuclei
            ax.set_title(title, fontsize=10); ax.set_aspect("equal")
        for ax in row[len(panels):]:
            ax.set_visible(False)
    fig.colorbar(im, ax=axes, shrink=0.6, label="kJ/mol per e")
    for ax in axes[-1]:
        ax.set_xlabel("Å")
    plt.show()

plane_maps(water, models)
"""),
md(r"""
**Analysis.** What to look for:

* **The exact potential** is negative near the oxygen lone pairs and positive near the hydrogens: the picture behind
  the hydrogen bond.
* **Single centre:** the error shrinks with $L$ far away, but a region around the molecule remains where it is large
  at every rank. It is largest where the molecule extends furthest from the centre of mass (the hydrogens).
* **Distributed:** at $L = 2$ and 4 the error outside the molecular surface is a few kJ/mol at most, and it falls off
  within an ångström or two. The charges alone ($L = 0$) leave the dipolar pattern of the atomic dipoles.
* **Inside the black contour every model fails,** at every rank. That is penetration: the remaining error lives where
  the density is.
* MBIS and L-ISA are indistinguishable on this scale.

> **Exercise 3.1 (false alley: "a higher rank is always better").** It seems obvious that the single-centre model
> with $L = 4$ is better than that with $L = 1$. For water, find the fraction of the plane points with
> $10^{-4} < \rho < 10^{-3}$ (just outside the molecular surface) and with $\rho > 10^{-3}$ (inside it) where
> $|\Delta V_4| > |\Delta V_1|$. Then do the same for formamide (Section 6). What do you conclude?
"""),
code(r"""
# Your turn (Exercise 3.1)
"""),
hint(r"""
`e = errors(models["SC"], water["plane_points"], water["plane_V"])`, then a boolean mask such as
`(water["plane_rho"] > 1e-4) & (water["plane_rho"] < 1e-3)` and `np.mean(np.abs(e[mask, 4]) > np.abs(e[mask, 1]))`.
"""),
hint(r"""
A higher rank helps only where the series converges. Just outside a compact molecule such as water it almost always
helps. For formamide it makes one point in seven just outside the surface worse, and inside the surface nearly half. The
improvement far away and the deterioration close in come from the same terms. The rank of a single-centre model is
therefore no measure of its quality where neighbouring molecules sit.
""", label="Analysis (open after you have tried the exercise)"),
md(r"""
## 4. Does a good potential give a good energy?

Section 3 showed that the distributed models reproduce the exact potential well everywhere outside the molecular
surface. The electrostatic energy of two molecules is the energy of the charges of one in the potential of the other,
so a natural **expectation** is that the distributed model also gives the right electrostatic interaction energy. We can
test this against the exact first-order electrostatic energy $E^{(1)}_{\rm elst}$ from SAPT(DFT), stored for three dimers
along the S22×5 scans: distances $R = f\,R_{\rm eq}$ with $f$ from 0.8 to 2.5 (Notebook 3 explains the scans).

> **Note.** Notebook 3 studies these interaction energies in much more detail. Some of the data and plots of this
> section appear there as well.

**What:** the three dimers at their equilibrium geometries. **Why:** to see what is being compared. The water dimer
is hydrogen-bonded, the formamide dimer doubly hydrogen-bonded, and the neon dimer is held together by dispersion
alone. Drag to rotate, scroll to zoom.
"""),
code(r"""
from IPython.display import display
from dmtools.geometry import Geometry
from dmtools.interaction import interaction_energy
from dmtools.references import load_sapt
from dmtools.viz import show_structure

XYZ = ROOT / "data/xyz"
DIMERS = {"water": ("h2o_A_s22_2", "h2o_B_s22_2"), "neon": ("ne", "ne"),
          "formamide": ("formamide_A_s22_4", "formamide_B_s22_4")}
SAPT = {name: load_sapt(ROOT / "data/reference" / f"sapt_{name}_dimer_{CODE}.json") for name in DIMERS}

def dimer_geometries(name, f=1.0):
    # the two monomers, with B moved to the scan point closest to f (the S22 equilibrium for f = 1)
    a, b = DIMERS[name]
    s = SAPT[name]
    i = int(np.argmin(np.abs(np.asarray(s["R_factor"]) - f)))
    A, B = Geometry.from_xyz(XYZ / f"{a}.xyz"), Geometry.from_xyz(XYZ / f"{b}.xyz", name=f"{b}_B")
    return A, B.translate(np.asarray(s["shift_bohr"][i]))     # (neon: B is the same atom, moved by the scan)

for name in DIMERS:
    print(name)
    display(show_structure(*dimer_geometries(name), width=360, height=260))
"""),
md(r"""
**What:** $E^{(1)}_{\rm elst}$ against the multipole interaction energy $U_L$ of the distributed models (rank $L$ on
every atom) along the three scans. Top: the energies at $L = 4$. Bottom: the **residual** $E^{(1)}_{\rm elst} - U_L$ on a
logarithmic scale, for $L = 2$, 3 and 4: one colour per model, one line style per rank. The settings at the top of the
cell choose the models (`SHOW`), the ranks (`RANKS`) and the range; `dimer_energies` explains how $U_L$ is computed. **Why:** if the expectation holds, the
residual should be small, and it should shrink as $L$ grows.
"""),
code(r"""
# ---- choices for this section ------------------------------------------------
SHOW = DISTRIBUTED           # distributed models to compare with SAPT(DFT) (keys of MODELS)
RANKS = (2, 3, 4)            # ranks L whose residuals are plotted (each must be <= LMAX)
F_MAX = 2.0                  # plot scan points up to f = R/R_eq = F_MAX
# line style of each rank in the residual plot; the colour of each model comes from MODELS
RANK_STYLE = {0: (0, (1, 2)), 1: (0, (5, 2, 1, 2)), 2: ":", 3: "--", 4: "-"}
# marker of each model (filled for the first model, open for the others, so that overlapping curves stay visible)
MARKERS = {"MBIS": "o", "L-ISA": "s", "ISA": "^", "GISA": "v"}
# ------------------------------------------------------------------------------

def dimer_energies(name, model_name, lmax=LMAX):
    # Multipole electrostatic interaction energy U_L of the two monomers of a dimer, in kJ/mol.
    #
    # Returns an array of shape (number of scan points, lmax + 1): U_L for L = 0 .. lmax at every scan point.
    #
    # How it is computed (Stone, ref. [1], Ch. 3; dmtools.interaction.interaction_energy): for every pair of sites, a on
    # monomer A and b on monomer B,
    #     U = sum_a sum_b sum_{l1, k1} sum_{l2, k2} Q^a_{l1 k1} T^{ab}_{l1 k1, l2 k2}(R_b - R_a) Q^b_{l2 k2},
    # where T is the interaction function of the two sites, built from derivatives of 1/R_ab. The (l1, l2) = (0, 0) term
    # is the charge-charge energy q_a q_b / R_ab, (1, 0) and (0, 1) are charge-dipole, and so on. U_L keeps every term with
    # l1 <= L and l2 <= L ("per-site" truncation: rank L on every atom). The moments of B are those of the isolated
    # monomer, moved rigidly to each scan geometry by the same shift as in the SAPT(DFT) calculation. B is not rotated, so
    # its moments do not change. Nothing here knows about the overlap of the two charge clouds.
    a, b = DIMERS[name]
    A, B = load_model(f"{a}_{CODE}", model_name), load_model(f"{b}_{CODE}", model_name)
    return np.array([[interaction_energy(A, B.translate(shift), lmax=L) for L in range(lmax + 1)]
                     for shift in SAPT[name]["shift_bohr"]]) * KJ

def available(name, model_name):
    # is this model stored for both monomers of the dimer?
    return all((ROOT / "data/precomputed" / f"{m}_{CODE}_{MODELS[model_name][0]}.json").exists() for m in DIMERS[name])

energies = {(name, m): dimer_energies(name, m) for name in DIMERS for m in SHOW if available(name, m)}

fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex="col")
for j, name in enumerate(["water", "neon", "formamide"]):
    s = SAPT[name]
    R = np.asarray(s["R_com_bohr"]) * BOHR_TO_ANGSTROM
    E1 = np.asarray(s["elst1"]) * KJ                        # the reference: SAPT(DFT) E1elst, kJ/mol
    ok = np.asarray(s["R_factor"]) <= F_MAX
    axes[0, j].plot(R[ok], E1[ok], "ko", ms=5, label="SAPT(DFT) $E^{(1)}_{\\rm elst}$")
    for m in SHOW:
        if (name, m) not in energies:
            axes[1, j].plot([], [], " ", label=f"({m}: not stored)")
            continue
        U = energies[name, m]
        axes[0, j].plot(R[ok], U[ok, LMAX], color=MODELS[m][1], label=f"{m}, $L = {LMAX}$")
        for L in RANKS:                                     # residual E1elst - U_L on a log scale
            axes[1, j].semilogy(R[ok], np.abs(E1 - U[:, L])[ok], color=MODELS[m][1], ls=RANK_STYLE[L],
                                marker=MARKERS.get(m, "D"), ms=4, mfc=MODELS[m][1] if m == SHOW[0] else "none",
                                label=f"{m}, $L = {L}$")
    axes[0, j].set(title=f"{name} dimer", ylabel="kJ/mol" if j == 0 else None)
    axes[1, j].set(xlabel="R (centres of mass) / Å",
                   ylabel=r"$|E^{(1)}_{\rm elst} - U_L|$ / kJ mol$^{-1}$" if j == 0 else None)
    axes[0, j].legend(fontsize=8); axes[1, j].legend(fontsize=7, ncol=2)
plt.tight_layout(); plt.show()

print("residual E1elst - U_L (kJ/mol) at the equilibrium geometry (f = 1), and the last one as a % of E1elst")
for name in ["water", "neon", "formamide"]:
    s = SAPT[name]
    i = int(np.argmin(np.abs(np.asarray(s["R_factor"]) - 1.0)))
    E1 = s["elst1"][i] * KJ
    for m in SHOW:
        if (name, m) not in energies:
            continue
        res = [E1 - energies[name, m][i, L] for L in RANKS]
        print(f"   {name:10s} {m:6s} E1elst = {E1:9.3f}   " + "  ".join(f"L={L}: {x:8.3f}" for L, x in zip(RANKS, res))
              + f"   ({100 * res[-1] / E1:.0f} %)")
"""),
md(r"""
**Analysis.** The expectation fails, and the failure has a clear pattern.

* **There is a residual, and it is large at contact.** At equilibrium the distributed models miss 8.2 kJ/mol for water
  (24 % of $E^{(1)}_{\rm elst}$) and 28 kJ/mol for formamide (26 %), always on the same side: the true interaction is
  *more attractive*. For neon the multipole energy is zero (every moment of a neon atom vanishes), so the whole
  $E^{(1)}_{\rm elst}$, $-0.12$ kJ/mol, is residual.
* **The residual decays exponentially.** On the logarithmic scale it falls on nearly straight lines, by roughly a
  factor of e for every 0.5–0.6 bohr (about 0.3 Å), and it has all but vanished at twice the equilibrium distance
  (below 0.2 kJ/mol for formamide). A truncation error would fall as a power of $R$. (The neon line flattens
  beyond 4.3 Å, below $10^{-3}$ kJ/mol: that is the numerical precision of the SAPT(DFT) energies, not physics.)
* **It hardly depends on $L$.** For water the residual at equilibrium is 8.38, 8.19 and 8.16 kJ/mol at $L$ = 2, 3 and
  4 with MBIS (8.20, 8.07 and 8.11 with L-ISA). For formamide, the dramatic case, it is 33.7, 29.6 and 28.1 kJ/mol with
  MBIS and 33.4, 28.7 and 27.9 with L-ISA: the rank-2 model still has some truncation error, but adding ranks
  converges to a residual, not to zero. The two partitionings give the same residual to within 1 kJ/mol, which is why
  their curves lie on top of each other in the plot (the open symbols are L-ISA). (Neon is
  stored only with MBIS; any model gives $U_L = 0$ for it.)

So the distributed model converges, but to the wrong answer. Something is missing from every multipole model,
whatever its rank.

### The way out: a hydrogen atom

For a hydrogen atom everything can be done by hand. The 1s density is $\rho(r) = e^{-2r}/\pi$ (atomic units). By
Gauss's law, the electrons inside radius $r$ act as a point charge at the nucleus, and those outside contribute a
constant potential. Doing the two integrals gives the potential of the atom (nucleus plus electron)
$$V_{\rm H}(r) = \left(1 + \frac1r\right) e^{-2r} .$$
Now expand it in multipoles. The atom is neutral, so $Q_{00} = 0$, and it is spherical, so every higher moment
vanishes too. **The multipole expansion of $V_{\rm H}$ is zero at every rank**, but $V_{\rm H}$ is not zero. All of it
is the potential of the part of the electron cloud that lies *beyond* the point $r$, and it decays as $e^{-2r}$, like the
density itself. A second hydrogen atom whose electron cloud overlaps the first one feels this potential, and the multipole
model knows nothing about it.

**What:** $V_{\rm H}$ from the formula and by numerical integration of the 1s density. **Why:** to check the formula, and
to see the size of a potential that no multipole model contains.
"""),
code(r"""
from scipy.integrate import cumulative_trapezoid

r = np.linspace(0.05, 6.0, 300)                                    # bohr
rp = np.linspace(1e-6, 30.0, 300001); rho_H = np.exp(-2 * rp) / np.pi
inside = cumulative_trapezoid(4 * np.pi * rp**2 * rho_H, rp, initial=0)          # electrons within rp
outside = cumulative_trapezoid((4 * np.pi * rp * rho_H)[::-1], -rp[::-1], initial=0)[::-1]   # int_rp^inf 4 pi r' rho dr'
V_num = 1 / r - np.interp(r, rp, inside) / r - np.interp(r, rp, outside)
V_H = (1 + 1 / r) * np.exp(-2 * r)
print(f"largest difference between the formula and the numerical integral: {np.max(np.abs(V_num - V_H)):.1e} hartree")
fig, ax = plt.subplots(figsize=(5.5, 3.6))
ax.semilogy(r * BOHR_TO_ANGSTROM, V_H * KJ, "k", label=r"$V_{\rm H} = (1 + 1/r)\,e^{-2r}$")
ax.semilogy(r * BOHR_TO_ANGSTROM, np.exp(-2 * r) / np.pi * 1e3, "C0--", label=r"$\rho$ × 1000 (a.u.)")
ax.set(xlabel="distance from the nucleus / Å", ylabel="kJ/mol per e", title="H atom: every multipole is zero")
ax.legend(); plt.tight_layout(); plt.show()
"""),
md(r"""
**Analysis.** The formula and the numerical integral agree to $3\times10^{-9}$ hartree. On the logarithmic scale
$V_{\rm H}$ is close to a straight line, parallel to the density: both decay as $e^{-2r}$, and the factor $1 + 1/r$
only bends the line near the nucleus. The size is not small: about 90 kJ/mol per unit charge at 1 Å from the nucleus and
about 2 kJ/mol at 2 Å, comparable to a hydrogen-bond energy at the distances where molecules touch.

This explains all three observations. Every atom in a molecule carries such a potential on top of its multipoles: it
comes from the charge that lies beyond the point considered, so it decays like the atomic density tails
(**exponentially**), and it is not part of any multipole term (**nearly independent of $L$**). When two molecules overlap,
each one's electrons feel it, and the interaction is more attractive than the multipole model predicts. The residual
is the **penetration energy**. The rest of this notebook looks for it in the potential: Sections 5–7 find it close to
the molecular surface, and Section 10 adds it back. Notebook 3 analyses the penetration energy itself (its sign, its
decay constant and the exact result for two hydrogen atoms).

**A working definition, and why it depends on $L_{\max}$.** In practice penetration is defined relative to a truncated
model:
$$V_{\rm pen}(\mathbf r; L_{\max}) = V(\mathbf r) - V_{\rm mult}(\mathbf r; L_{\max}), \qquad
E_{\rm pen}(L_{\max}) = E^{(1)}_{\rm elst} - U_{L_{\max}} .$$
Defined this way it contains two things: the true penetration, the exponential term of the hydrogen atom, and whatever
is left of the multipole expansion beyond $L_{\max}$, a truncation residual that falls off as a power of the distance.
So it depends on $L_{\max}$. For the hydrogen atom the multipole series is zero at every rank, and $V_{\rm pen} = V_{\rm H}$
for any $L_{\max}$. For molecules the truncation residual is small at contact once the expansion has converged:
for water the residual energy changes by only 0.2 kJ/mol from $L = 2$ to 4. When it has not converged, as for formamide
at $L = 2$, the residual is visibly larger (33.7 against 28.1 kJ/mol at $L = 4$). Far away the exponential part dies
out and only the truncation residual is left. Section 5.1 shows the two parts side by side. How weakly
$E_{\rm pen}(L_{\max})$ depends on $L_{\max}$ is itself a test of a partitioning (Notebook 5, criterion C).

> **Exercise 4.1.** Fit $\ln|E^{(1)}_{\rm elst} - U_4|$ against $R$ (in bohr) for the water and formamide dimers over
> $1 \le f \le 1.5$, and for neon fit $\ln|E^{(1)}_{\rm elst}|$. Compare the decay constants with $2\sqrt{2I}$, the decay
> rate of the density of a molecule with ionisation energy $I$ (water 0.463, formamide 0.371, neon 0.789 hartree).
"""),
code(r"""
# Your turn (Exercise 4.1)
"""),
hint(r"""
`f = np.asarray(SAPT[name]["R_factor"]); R = np.asarray(SAPT[name]["R_com_bohr"]); sel = (f >= 1) & (f <= 1.5)`, then
`-np.polyfit(R[sel], np.log(np.abs(E1 - energies[name, m][:, 4])[sel]), 1)[0]` with `E1 = np.asarray(SAPT[name]["elst1"]) * KJ`,
for each model `m` in `SHOW` (the dictionary `energies` has the key `(name, m)` for every stored combination).
"""),
hint(r"""
The penetration energy decays at a rate set by the density tails, close to $2\sqrt{2I}$ but not equal to it: over the
range of the fit the overlapping densities are not yet in their asymptotic regime, and a sum over many atom pairs with
different distances blurs a single exponential. The decay constant is a property of the molecules, not of the model.
Every distributed model gives the same one.
""", label="Analysis (open after you have tried the exercise)"),
md(r"""
## 5. Where is the potential wrong?

Section 4 found an error in the energy that is exponential and nearly independent of the rank. Its source must be in the
potential close to the molecule, where the charge distributions of two molecules in contact overlap. This section
looks for it: first along a line, where power laws and exponentials can be told apart, then on the molecular surface.

### 5.1 Truncation and penetration: the error on spheres around the molecule

**What:** the error $\Delta V_L = V_L - V$ of each model, as a root-mean-square over 200 points on spheres of radius
$r$ = 1.5–12 Å about the centre of mass, against $r$ on log–log axes, for $L = 0 \dots 4$. Dotted lines have slope
$-(L+2)$. **Why:** by the working definition of Section 4, $-\Delta V_L$ is $V_{\rm pen}(L)$, and it has two parts. The
truncation residual comes from the first neglected rank, $L + 1$, and falls as $r^{-(L+2)}$: a straight line of slope
$-(L+2)$ on these axes. The penetration part falls exponentially (curving down steeply on these axes) and hardly
depends on $L$. Averaging over a sphere removes the sign changes that the error has along any single direction
(along a line, $|\Delta V_L|$ dips to zero wherever two contributions cancel), and with them any accident of direction.
`SPHERE_MOLECULES` and `LINE_MODELS` choose what is shown.
"""),
code(r"""
SPHERE_MOLECULES = {"water": (water, models)}           # add formamide below, once it has been loaded (Section 6)
LINE_MODELS = ["SC"] + DISTRIBUTED                      # one panel per model

def sphere_rms(d, model):
    # rms of Delta V_L over each sphere, kJ/mol/e: shape (number of radii, LMAX + 1); radii in angstrom
    out = []
    for r, V in zip(d["sphere_radii"], d["sphere_V"]):
        pts = d["sphere_centre"] + r * d["sphere_dirs"]
        out.append(rms(errors(model, pts, V)))
    return d["sphere_radii"] * BOHR_TO_ANGSTROM, np.array(out)

def sphere_plots(molecules=SPHERE_MOLECULES, names=LINE_MODELS, r_guide=8.0):
    for mol, (d, mods) in molecules.items():
        fig, axes = plt.subplots(1, len(names), figsize=(5.0 * len(names), 4), sharey=True, squeeze=False)
        for ax, name in zip(axes[0], names):
            r, e = sphere_rms(d, mods[name])
            ig = int(np.argmin(np.abs(r - r_guide)))
            for L in range(LMAX + 1):
                c = plt.cm.viridis(L / LMAX)
                ax.loglog(r, e[:, L], "o-", ms=3, color=c, label=f"L = {L}")
                ax.loglog(r, e[ig, L] * (r / r[ig]) ** (-(L + 2)), ":", color=c, lw=0.8)   # slope -(L+2) guide
            ax.set(title=f"{mol}: {name}", xlabel="sphere radius r / Å", ylim=(1e-5, 1e3))
            ax.set_xticks([1.5, 2, 3, 5, 8, 12], labels=["1.5", "2", "3", "5", "8", "12"]); ax.minorticks_off()
        axes[0, 0].set_ylabel(r"rms $\Delta V_L$ over the sphere / kJ mol$^{-1}$ e$^{-1}$"); axes[0, -1].legend(fontsize=8)
        plt.tight_layout(); plt.show()

sphere_plots()
"""),
md(r"""
**Analysis.**

* **Single centre:** every curve follows its guide of slope $-(L+2)$ from about 3 Å outwards. The error is pure
  truncation, and each extra rank lowers it by a factor that grows with $r$. Inside about 2.5 Å the curves bunch together
  and grow steeply: there the series no longer converges.
* **Distributed (MBIS and L-ISA alike):** far away they too follow power laws, far below the single-centre ones at the
  same $L$. Inside about 2.5 Å the curves for $L \ge 2$ merge into one steep line, the same for both partitionings: that
  is the exponential penetration part, which does not care about $L$. In between, the error of the working definition
  is the sum of the two parts, penetration close in and truncation further out, and the crossover moves inwards as $L$
  grows.
* The smallest spheres cut through the electron density itself (the $10^{-3}$ isodensity surface of water lies
  1.7–1.9 Å from the centre), which is where penetration is largest.
* At $L = 3$ and 4 the distributed curves level off at about $10^{-4}$ kJ/mol/$e$ beyond 8 Å. This is not physics: it
  is the numerical precision of the atomic moments, which are integrated on a grid (Notebook 5, Section 2).

**Neon: nothing but penetration.** A neon atom is neutral and spherical, so all its moments vanish and every multipole
model gives $V = 0$. **What:** the exact potential of neon along a line from the nucleus, on a logarithmic scale.
**Why:** the whole potential is penetration, and its decay can be read off directly.
"""),
code(r"""
neon = esp_data(NEON)
sn = neon["line_s"] * BOHR_TO_ANGSTROM
fig, ax = plt.subplots(figsize=(5.5, 4))
near = sn <= 4.0                                  # beyond ~4.5 Å V is below the numerical precision of the integrals
ax.semilogy(sn[near], neon["line_V"][near] * KJ, "k", label="exact $V$ of Ne")
ax.semilogy(sn[near], neon["line_rho"][near] * 1e3, "C0--", label=r"$\rho$ × 1000 (a.u.)")
ax.set(xlabel="distance from the nucleus / Å", ylabel="kJ/mol per e", title="Ne: all moments are zero")
ax.legend(); plt.tight_layout(); plt.show()
"""),
md(r"""
**Analysis.** The potential is positive (the nucleus is incompletely screened, seen from inside the electron cloud) and decays
exponentially, roughly parallel to the density. No multipole model can describe it. (Beyond about 4.5 Å it falls
below $10^{-6}$ kJ/mol/$e$, where the analytic integrals lose their precision, so the plot stops at 4 Å.)

> **Exercise 5.1.** Fit straight lines to $\ln(\mathrm{rms}\,\Delta V_L)$ against $\ln r$ between 5 and 10 Å, for the
> single-centre model and for one distributed model. Do the slopes agree with $-(L+2)$? Then fit
> $\ln(\mathrm{rms}\,\Delta V_L)$ against $r$ (not $\ln r$) between 1.5 and 2.5 Å for the distributed model at $L = 4$.
> Which description, power law or exponential, fits each range better?

> **Exercise 5.2.** Fit $\ln V$ of neon against $s$ between 2 and 4 Å. The density far from an atom decays as
> $e^{-2\kappa r}$ with $\kappa = \sqrt{2I}$ (atomic units; $I$ the ionization energy, 0.789 hartree from
> `data/reference/grac_shifts.json`). Does the potential decay at the same rate? (Notebook 5, Section 9 has more on
> density tails.)
"""),
code(r"""
# Your turn (Exercises 5.1-5.2)
"""),
hint(r"""
`r, e = sphere_rms(water, models[name])`, `sel = (r >= 5) & (r <= 10)`, and
`np.polyfit(np.log(r[sel]), np.log(e[sel, L]), 1)[0]` is the slope; `np.polyfit(r[sel], np.log(e[sel, L]), 1)` fits an
exponential instead. Compare the scatter of the points about each fit. For neon,
`-np.polyfit(neon["line_s"][sel], np.log(neon["line_V"][sel]), 1)[0]` is the decay constant in bohr$^{-1}$.
"""),
hint(r"""
Power laws identify truncation: the slope tells you which rank was left out. Exponential decay identifies penetration.
The working definition $V - V_{\rm mult}(L)$ mixes the two, and which one dominates depends on the distance; a fit over
a range where both contribute fits neither well. For neon the
potential follows the density, as Gauss's law says it must. Over 2–4 Å both decay more slowly than $2\kappa$: that
region is not yet asymptotic.
""", label="Analysis (open after you have tried the exercise)"),
md(r"""
### 5.2 On the molecular surface: a number for each model

**What:** the rms and maximum of $\Delta V_L$ over the isodensity surface $\rho = 10^{-3}$ a.u. for each model and rank,
and the rms on the van der Waals shells $k = 1.4 \dots 2.5$ at $L = 4$. **Why:** the isodensity surface is roughly where
a neighbouring molecule's atoms sit at contact, so it is the most demanding place where a model is used; the shells
(the point sets used to fit charges to the potential [3]) show how the error falls off with distance from there.
"""),
code(r"""
def surface_table(d, mods):
    print(f"   rms of the exact V on the surface: {rms(d['iso_V']) * KJ:.1f} kJ/mol/e")
    print(f"   {'model':8s}" + "".join(f"{'L = ' + str(L):>14s}" for L in range(LMAX + 1)) + "    (rms / max, kJ/mol/e)")
    for name, m in mods.items():
        e = errors(m, d["iso_verts"], d["iso_V"])
        print(f"   {name:8s}" + "".join(f"{rms(e)[L]:7.1f} /{np.abs(e[:, L]).max():5.0f}" for L in range(LMAX + 1)))

def shell_plot(d, mods, title):
    ks = d["shell_factors"]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for name, m in mods.items():
        for L, ls in ((2, "--"), (4, "-")):
            r = [rms(errors(m, d[f"shell_{k:.1f}_points"], d[f"shell_{k:.1f}_V"]))[L] for k in ks]
            ax.semilogy(ks, r, ls, marker="o", color=MODELS[name][1], label=f"{name}, L = {L}")
    ax.set(xlabel="shell factor k (× vdW radius)", ylabel=r"rms $\Delta V$ / kJ mol$^{-1}$ e$^{-1}$", title=title)
    ax.legend(fontsize=8); plt.tight_layout(); plt.show()

print("water, isodensity surface 1e-3 a.u.:")
surface_table(water, models)
shell_plot(water, models, "water: error on the vdW shells")
"""),
md(r"""
**Analysis.**

* On the molecular surface the distributed models are converged by $L = 2$–3, at about 8 kJ/mol/$e$ rms (8 % of the
  potential). That floor is penetration: it does not move with $L$.
* The single-centre model is still improving at $L = 4$ (9 kJ/mol/$e$). For a molecule as compact as water it is not
  much worse on the surface, but it needs two more ranks: single-centre $L = 4$ is about as good as distributed
  $L = 2$, on the surface and on every shell.
* Further out (the shells) the errors of all the models fall steeply: from $k = 1.4$ to 2.5 the $L = 4$ error of MBIS
  falls by a factor of about 250, because the penetration error decays exponentially.

> **Exercise 5.3.** Which rank of the MBIS model reproduces the surface potential of water as well as the single-centre
> model does at $L = 4$? What does that mean for the number of parameters in each model?
"""),
code(r"""
# Your turn (Exercise 5.3)
"""),
hint(r"""
Counting parameters is a fair way to compare models. For water, a distributed rank-2 model costs about as much as a
single-centre rank-4 model and is slightly better on the surface. The real advantage of the distributed model is that its
remaining error close in is penetration, which does not grow with rank. For formamide the distributed charges alone
already do better than the single-centre model at any rank.
""", label="Analysis (open after you have tried the exercise)"),
md(r"""
## 6. Formamide: where the single-centre expansion fails

**What:** the same maps, sphere plots and surface statistics for formamide, which is larger and less compact. **Why:** the distance
from the centre of mass to the outermost atoms is larger, and so is the region where the single-centre expansion
cannot converge.
"""),
code(r"""
form = esp_data(FORMAMIDE)
fmodels = {name: load_model(FORMAMIDE, name) for name in MODELS}
plane_maps(form, fmodels)
sphere_plots({"formamide": (form, fmodels)})              # the spheres of Section 5.1
print("formamide, isodensity surface 1e-3 a.u.:")
surface_table(form, fmodels)
shell_plot(form, fmodels, "formamide: error on the vdW shells")
"""),
md(r"""
**Analysis.**

* For formamide the single-centre model is poor on the molecular surface at every rank: its rms error stalls at
  about 36 kJ/mol/$e$, and the *maximum* error gets **worse** from $L = 1$ to $L = 3$. This is the asymptotic series
  at work: near the molecule, adding ranks can make things worse (Exercise 3.1).
* The distributed models reach about 9 kJ/mol/$e$ at $L = 3$–4, the same penetration floor as for water.
* On the shells, the single-centre $L = 4$ model at $k = 2.5$ is about as accurate as the distributed $L = 4$ models
  at $k = 1.7$, and its error falls off much more slowly.

* On the spheres, the single-centre curves of formamide bunch together and cross inside about 3 Å, and reach their
  power laws only beyond 4–5 Å. The distributed curves for every $L$ merge into one steep (penetration) line inside
  about 3 Å, and follow power laws beyond. At $L = 3$–4 they level off at about $10^{-3}$ kJ/mol/$e$ beyond 8 Å: the
  numerical floor of the grid-integrated moments, higher than for water because formamide has more atoms and larger
  moments.

So for molecules of any size the distributed expansion is the one to use at the distances where molecules interact,
and what it misses there is penetration, the source of the residual energy of Section 4.

> **Exercise 6.1 (harder).** The single-centre expansion of formamide is about the centre of mass. Move it to the
> carbon atom with `models_sc.total(origin)` (the moments are re-expanded about the new origin; Notebook 1), and
> recompute the surface table. Does any origin rescue the single-centre model? Why not?
"""),
code(r"""
# Your turn (Exercise 6.1)
"""),
hint(r"""
`sc_C = fmodels["SC"].total(form["coordinates"][0], lmax=LMAX)` re-expands the single-centre moments about the
carbon (site 0). Compare `surface_table(form, {"SC (COM)": fmodels["SC"], "SC (C)": sc_C})`; `surface_table` only needs
a dictionary of models.
"""),
hint(r"""
Moving the origin can only move the problem. Any single sphere that encloses all the charge cuts through the region where
the molecular surface lies, so part of the surface is always inside the sphere of divergence. A good origin (the
centroid) helps; a poor one (O) makes the series diverge. Distributing the expansion over the atoms removes the
problem instead of moving it.
""", label="Analysis (open after you have tried the exercise)"),
md(r"""
## 7. Where are the errors? The potential on molecular surfaces in 3D

The statistics of Sections 5 and 6 say *how large* the errors are on the molecular surface. A picture of the
surface itself shows *where* they are. **What:** the exact potential on an isodensity surface, and the errors of the
single-centre and the distributed models at $L = 4$, with the molecule drawn inside the semi-transparent surface. The
models and the rank are set by `SURFACE_MODELS` and `SURFACE_L`.
**Why:** to connect the errors with the structure of the molecule: which atoms, which regions, which sign.

Two viewers are available. **plotly** (the default) draws interactive figures in Jupyter, JupyterLab and VS Code: drag
to rotate, scroll to zoom, hover to read values. **mayavi** (VTK) draws high-quality images; it is optional, and the
design follows the mayavi molecule viewer of B. von Bruening used in the workshop's original notebooks. Set `VIEWER`
to `"plotly"`, `"mayavi"` or `"both"`. `ISO_LEVEL` chooses the surface: $10^{-2}$, $10^{-3}$ (the usual molecular
surface) or $10^{-4}$ a.u. are stored; other levels can be computed in compute mode (hint below).
"""),
code(r"""
from dmtools.viz import geometry_from_arrays, mayavi_surface_image, plotly_surface_figure

VIEWER = "plotly"          # "plotly", "mayavi" or "both"
ISO_LEVEL = 1e-3           # stored: 1e-2, 1e-3, 1e-4 (a.u.)
DV_MAX = 20.0              # colour range of the errors, kJ/mol per e (errors beyond it are saturated)
SURFACE_MODELS = ["SC"] + DISTRIBUTED   # models whose errors are drawn, one panel each, after the exact potential
SURFACE_L = LMAX           # rank of the models on the surface

def iso_surface(d, level=ISO_LEVEL):
    # vertices (bohr), triangles and exact V (hartree/e) of a stored isodensity surface
    tag = f"iso_{level:.0e}"
    if f"{tag}_verts" not in d:
        raise KeyError(f"no stored surface at {level:.0e}; stored: {list(d.get('iso_levels', [1e-3]))}")
    return d[f"{tag}_verts"], d[f"{tag}_faces"], d[f"{tag}_V"]

def show_surfaces(d, mods, title, level=ISO_LEVEL, viewer=VIEWER, dv_max=DV_MAX, names=SURFACE_MODELS, L=SURFACE_L):
    # exact V on the surface, then Delta V = V_model - V_exact for each model in `names`, at rank L
    verts, faces, V = iso_surface(d, level)
    geom = geometry_from_arrays(d["numbers"], d["coordinates"])     # the molecule drawn inside the surface
    panels = [{"values": V * KJ, "title": "exact V", "cmax": 150.0, "unit": "kJ/mol/e"}]
    for name in names:
        dV = (multipole_potential(mods[name], verts, lmax=L) - V) * KJ
        panels.append({"values": dV, "title": f"ΔV {name}, L = {L}", "cmax": dv_max, "unit": "kJ/mol/e"})
    for p in panels[1:]:
        print(f"{title}, rho = {level:g}: {p['title']}: min {p['values'].min():7.1f}, max {p['values'].max():7.1f}, "
              f"rms {rms(p['values']):5.1f} kJ/mol/e")
    if viewer in ("plotly", "both"):
        plotly_surface_figure(verts, faces, panels, geom=geom).show()
    if viewer in ("mayavi", "both"):
        try:
            imgs = [mayavi_surface_image(verts, faces, p["values"], -p["cmax"], p["cmax"], geom=geom, size=(520, 460))
                    for p in panels]
        except ImportError:
            print("mayavi is not installed (optional): `conda install -c conda-forge mayavi` or `pip install mayavi vtk`")
            return
        fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 4))
        for ax, img, p in zip(axes, imgs, panels):
            ax.imshow(img); ax.axis("off"); ax.set_title(p["title"], fontsize=10)
            sm = plt.cm.ScalarMappable(cmap="RdBu_r", norm=plt.Normalize(-p["cmax"], p["cmax"]))
            fig.colorbar(sm, ax=ax, shrink=0.7, label=p["unit"])
        fig.suptitle(f"{title}, rho = {level:g} a.u. (mayavi)"); plt.tight_layout(); plt.show()

show_surfaces(water, models, "water")
"""),
code(r"""
show_surfaces(form, fmodels, "formamide")
"""),
md(r"""
**Analysis** ($\rho = 10^{-3}$ a.u.).

* **The exact potential** is negative over the oxygen atoms (the lone pairs, and the carbonyl O of formamide) and
  positive over the hydrogens, most strongly over the N–H hydrogens of formamide (up to +210 kJ/mol/$e$). This is
  the map that tells a neighbouring molecule where to bind.
* **The single-centre error** has both signs. For water it is up to $-19$ kJ/mol/$e$, largest over the hydrogens, the
  part of the surface farthest from the centre of mass. For formamide it reaches $-100$ and $+158$ kJ/mol/$e$, in
  patches of alternating sign around the molecule. That is the signature of a series that has not converged
  (Section 6).
* **The distributed error has the same sign everywhere**: $-4$ to $-11$ kJ/mol/$e$ for water and $-3$ to $-16$ for
  formamide with MBIS, and almost the same with L-ISA ($-4$ to $-10$ and $-4$ to $-15$). It varies smoothly over the surface and is slightly larger over the hydrogens, whose small atoms let the
  surface come closest to a nucleus. The model is too negative because it misses the positive penetration potential
  of the density beyond the surface (Section 4). This uniform, one-signed error is what makes the penetration energy
  of Section 4 attractive in every dimer.

> **Exercise 7.1.** Set `ISO_LEVEL` to $10^{-2}$ (inside the usual surface) and to $10^{-4}$ (outside it) and rerun the
> two cells. How do the errors of the two models change? Which of the two kinds of error, truncation or penetration,
> grows faster as the surface moves in?

> **Exercise 7.2.** Draw the MBIS error on the $10^{-3}$ surface of formamide for $L = 0$, 1 and 2 (use
> `multipole_potential(model, verts, lmax=L)`). Where on the molecule do the atomic dipoles and quadrupoles make the
> biggest difference?
"""),
code(r"""
# Your turn (Exercises 7.1-7.2)
"""),
hint(r"""
For 7.1 change `ISO_LEVEL` in the first cell of this section (or pass `level=1e-2` to `show_surfaces`). For 7.2 build
the panels yourself, as in `show_surfaces`, with
`{"values": (multipole_potential(fmodels[name], verts, lmax=L) - V) * KJ, "title": f"{name}, L = {L}", "cmax": 60}`
for each `name` in `DISTRIBUTED`, and pass them to `plotly_surface_figure(verts, faces, panels, geom=geometry_from_arrays(form["numbers"], form["coordinates"]))`.

Other levels (compute mode, full environment): `dens = hd.load_density(ROOT / "data/precomputed" / f"{FORMAMIDE}.fchk")`
with `from dmtools import horton_driver as hd`; the function `isodensity_surface` in `scripts/esp_data.py` gives the
vertices and triangles, and `dens.esp_at(verts)` the exact potential (about 20 ms a point).
"""),
hint(r"""
Moving the surface inwards, from $10^{-3}$ to $10^{-2}$ a.u., multiplies the distributed (penetration) error by about
ten, to an rms of 80–90 kJ/mol/$e$. Moving it outwards, to $10^{-4}$, divides it by about ten. The penetration error
follows the density, which changes by a factor of ten between the surfaces. The single-centre error of water changes
in a similar way, but that of formamide explodes inwards, to about $\pm1000$ kJ/mol/$e$ on the $10^{-2}$ surface, where
the series diverges. With the charges alone ($L = 0$) the MBIS error has both signs; by $L = 2$ it is negative almost
everywhere. The atomic dipoles and quadrupoles matter most over the polar groups, and what is left is penetration.
""", label="Analysis (open after you have tried the exercise)"),
md(r"""
## 8. Discussion

* **Why multipole models cannot reproduce $E^{(1)}_{\rm elst}$.** The hydrogen atom (Section 4) is the cleanest case:
  every moment is zero, so every multipole model gives zero potential and zero energy, while the exact potential and
  the exact electrostatic energy of two overlapping atoms are not zero. For molecules the same thing happens on top of
  the multipole part. The surface statistics of Sections 5 and 6 show it: the distributed models stop improving at
  about 8–9 kJ/mol/$e$ on the molecular surface, whatever the rank. Adding ranks cannot remove an error that is not a
  truncation error.
* **Neon** is the molecular analogue of the hydrogen atom: all its moments vanish and its potential is all
  penetration. Its plot stops at 4 Å for a numerical reason. Beyond about 4.5 Å the exact potential is below
  $10^{-6}$ kJ/mol/$e$. It is then a small difference between the nuclear term ($Z/r$) and the electronic integrals,
  each of order $10^{2}$–$10^{3}$ kJ/mol/$e$, and the analytic integrals over the Gaussian basis are not accurate to
  that many digits, so the computed potential becomes noise and changes sign. The density itself has no such
  problem (no cancellation), which is why it can be plotted further out. Physically, the neon potential is positive at
  every distance.
* **Where does the penetration error live?** Inside and near the molecular surface (the maps of Sections 3 and 6). At
  the contact distances of molecules in a crystal or a liquid that is exactly where neighbouring atoms are. That is why
  the penetration energy is a quarter of the electrostatic energy of the water dimer (Notebook 3).
* **What can be done about it?** The multipole model describes the potential outside the atoms; what it misses is
  the potential of the charge that overlaps. The hydrogen formula suggests the fix: if each atom's density is known
  in a simple form, its penetration potential can be added explicitly. The advanced Section 10 does this with the
  pro-atom densities of MBIS and L-ISA.
"""),
md(r"""
## 9. Summary

* The exact potential of a molecule is the reference against which multipole models can be tested, at any point.
* Far away every model converges, with errors falling as $s^{-(L+2)}$.
* Near the molecule the single-centre expansion converges slowly or not at all, and higher ranks can make it worse.
  The distributed expansion converges at much shorter range, with few ranks.
* A potential that is right outside the molecule does not give the right interaction energy: at contact the
  distributed models miss about a quarter of $E^{(1)}_{\rm elst}$ for water and formamide, and all of it for neon.
* Close to and inside the molecular surface no model is exact: the remaining error is **penetration**, which decays
  exponentially with distance and depends only weakly on the rank (through the truncation residual contained in the
  working definition $V - V_{\rm mult}(L_{\max})$). On the molecular surface it has the same sign
  everywhere (Section 7).
* MBIS and L-ISA give the same picture for the potential. Notebook 5 asks how to tell them apart.
* The missing penetration can be added explicitly from the atoms' own densities (Section 10).

**Next:** Notebook 3 (interaction energies and the penetration energy).
"""),
]

# =============================================================================
cells += [md(r"""
## 10. Advanced: adding an explicit penetration term

**The idea.** Write the potential of each atom as its multipole potential *plus* the penetration potential of its
spherical density. For a spherical cloud of $N_a$ electrons with radial density $\rho_a(r)$, Gauss's law gives the
exact potential of nucleus plus cloud as
$$V_a(r) = \frac{q_a}{r} + \underbrace{\frac{N_a - n_a(r)}{r} - \int_r^\infty 4\pi r'\rho_a(r')\,dr'}_{V^{\rm pen}_a(r)\;>\;0},
\qquad n_a(r) = \int_0^r 4\pi r'^2 \rho_a(r')\,dr' ,$$
where $q_a = Z_a - N_a$ and $n_a(r)$ is the number of electrons within $r$. The first term is the charge of the multipole
model; the second is what it misses. For a hydrogen atom $V^{\rm pen} = (1 + 1/r)e^{-2r}$, the formula of Section 4.
If the density is a sum of Slater shells ($N_k$ electrons, exponent $\zeta_k$), as in MBIS, the integrals are analytic:
$V^{\rm pen}_a = \sum_k N_k (1/r + \zeta_k/2)\,e^{-\zeta_k r}$.

**Where the spherical densities come from.** Every stockholder method has one: the pro-atom, which for ISA-type methods
is (close to) the spherical average of the atom in the molecule. The stored models carry the pro-atom densities on a
radial grid (`meta["proatoms"]`), so the same few lines of code serve MBIS (Slater shells) and L-ISA (Gaussians of
the set2 basis), and **no new parameters are needed**. We normalise each pro-atom to the atom's electron count
$Z_a - q_a$.

The model is still tied to the **rank** of the expansion. The penetration term only corrects the spherical part of
each atom, so it can only help once the multipole part has converged. Any parameter fitted to such a model also
absorbs whatever truncation error is left at the chosen rank.

**What:** the rms error on the molecular surface for MBIS and L-ISA at every rank, with and without the penetration
term, and the neon potential compared with its penetration term. **Why:** to see how much of the penetration error is
the spherical part of the atoms, and how the benefit depends on the rank.
"""),
code(r"""
from dmtools.penetration import penetration_potential, spherical_atoms
# spherical_atoms(model): the pro-atoms of a stored stockholder model, normalised to the model's charges, with their
# penetration potentials P_a(r) computed by the Gauss's-law integrals above (see dmtools/penetration.py, 60 lines).
# penetration_potential(atoms, positions, points): the sum of the P_a at the points.

def penetration_table(stem, d):
    P, V = d["iso_verts"], d["iso_V"]
    print(f"{stem}: rms error on the molecular surface, kJ/mol/e")
    print(f"   {'':22s}" + "".join(f"{'L = ' + str(L):>8s}" for L in range(LMAX + 1)))
    for name in DISTRIBUTED:
        m = load_model(stem, name)
        e = errors(m, P, V)
        Vp = penetration_potential(spherical_atoms(m), m.positions, P) * KJ
        print(f"   {name + ' multipoles':22s}" + "".join(f"{x:8.2f}" for x in rms(e)))
        print(f"   {name + ' + penetration':22s}" + "".join(f"{x:8.2f}" for x in rms(e + Vp[:, None])))

penetration_table(WATER, water)
penetration_table(FORMAMIDE, form)

m_ne = load_model(NEON, "MBIS")                 # only MBIS is stored for neon
Vp_ne = penetration_potential(spherical_atoms(m_ne), m_ne.positions, neon["line_points"])
fig, ax = plt.subplots(figsize=(5.5, 3.6))
ax.semilogy(sn[near], neon["line_V"][near] * KJ, "k", label="exact $V$")
ax.semilogy(sn[near], Vp_ne[near] * KJ, "C3--", label="MBIS penetration term")
ax.set(xlabel="distance from the nucleus / Å", ylabel="kJ/mol per e", title="Ne")
ax.legend(); plt.tight_layout(); plt.show()
"""),
md(r"""
**Analysis.**

* **The rank matters first.** At $L = 0$ the penetration term changes little (32 → 30 kJ/mol/$e$ for MBIS on water):
  the error is dominated by truncation. At $L = 1$ it helps somewhat. From $L = 2$ it removes most of the floor. At $L = 4$ the surface error falls from 7.9 to 2.9 (MBIS) and
  2.6 kJ/mol/$e$ (L-ISA) for water, and from 9.2 to 2.6 and 2.0 for formamide.
* **L-ISA does better than MBIS** with the penetration term, although the two are indistinguishable without it. Its
  pro-atoms are closer to the spherical averages of the real atoms; the Slater shells of MBIS are a fitted form.
* For formamide the best combined model is at $L = 3$, not 4: the remaining error is the penetration of the
  non-spherical parts of the atoms, which the higher multipoles describe only outside the atoms.
* Further out the term fades. On the van der Waals shells it matters little beyond $k \approx 2$.
* For neon the MBIS term has the right form and size close in, but falls off too fast: the outermost MBIS exponent,
  3.25 bohr$^{-1}$, is larger than the decay rate of the real density (Notebook 5, Section 9).

**Parameters and rank: an example.** Models of this kind are often given an adjustable parameter, for example a
scaling of the exponents fitted to potentials or energies. **What:** the scale factor $s$ (each pro-atom contracted as
$\rho \to s^3\rho(sr)$) that minimises the surface error, at each rank, for MBIS and L-ISA. **Why:** if the fitted value
depends on $L$, the parameter is partly correcting truncation, and it can only be used at the rank it was fitted for.
"""),
code(r"""
from scipy.optimize import minimize_scalar

for stem, d in ((WATER, water), (FORMAMIDE, form)):
    P, V = d["iso_verts"], d["iso_V"]
    print(f"{stem}: best scale s (rms error at that s, kJ/mol/e)")
    for name in DISTRIBUTED:
        m = load_model(stem, name)
        e = errors(m, P, V)
        row = []
        for L in range(LMAX + 1):
            f = lambda s: rms(e[:, L] + penetration_potential(spherical_atoms(m, s), m.positions, P) * KJ)
            best = minimize_scalar(f, bounds=(0.7, 1.4), method="bounded")
            row.append(f"{best.x:6.3f} ({best.fun:4.1f})")
        print(f"   {name:6s}" + "".join(f"   L={L}: {x}" for L, x in enumerate(row)))
"""),
md(r"""
**Analysis.**

* The fitted scale depends on the rank. For water with MBIS it rises from 0.90 at $L = 0$ to 0.975 at $L \ge 2$, and
  for L-ISA from 0.95 to 1.02. At low rank a too-diffuse penetration term partly makes up for the missing multipoles.
  A parameter fitted at one rank is therefore not transferable to another. This is one reason why published
  penetration models always state the rank of the multipoles they were fitted with.
* From $L = 2$ on, the fitted scales settle within a few per cent of 1, and the gain from fitting is small (2.9 → 2.6
  kJ/mol/$e$ for MBIS on water): the AIM densities are already close to what the model needs. L-ISA's best scale is
  within 2 % of 1 at every rank $\ge 2$, so for L-ISA the parameter-free model is essentially the fitted one.

**From the potential to the energy.** The same spherical atoms give a model of $E^{(1)}_{\rm elst}$: the multipole
energy plus, for every pair of atoms, the exact Coulomb energy of two spherical atoms minus their charge–charge term.
**Notebook 3, Section 10** compares that model with SAPT(DFT) for the water and formamide dimers. **Notebook 6** asks
how such models are built in practice, with analytic (Slater-type) atoms whose exponents are fitted to the AIM
densities, and how confident we can be in the fitted tails. Published penetration models are a good place to read
further:

* the charge-penetration correction of the effective fragment potential (EFP) method, by Freitag, Gordon, Jensen and
  Stevens [4] and by Slipchenko and Gordon [5];
* damping functions for the electrostatic energy and their relation to the penetration energy, by Stone [6];
* the "charge = core + Slater shell" models of Piquemal, Gresh and co-workers (SIBFA) [7] and of Ponder, Ren and
  co-workers (AMOEBA) [8, 9];
* models whose density parameters come directly from AIM densities: the MEDFF force field built on MBIS [10], and the
  Slater-ISA force field of Van Vleet, Misquitta, Stone and Schmidt [11];
* density-based models that avoid multipoles altogether, such as GEM [12].

> **Exercise 10.1.** Add ISA and GISA to the first table (their stored models are `*_isa.json` and `*_gisa.json`; add
> them to `MODELS`). Which does best with the penetration term, and which worst? Find the best scale for GISA at
> $L = 4$. What does it tell you about Gaussian pro-atoms?

> **Exercise 10.2.** The fitted scale factors differ between MBIS and L-ISA and between the molecules. Try the same
> fit on the van der Waals shell $k = 1.4$ instead of the molecular surface. Is the best scale a property of the
> atoms, or of the points chosen for the fit?
"""),
code(r"""
# Your turn (Exercises 10.1-10.2)
"""),
hint(r"""
For 10.1: `MODELS["ISA"] = ("isa", "tab:green"); MODELS["GISA"] = ("gisa", "tab:cyan")`, and loop over the four names in
`penetration_table` (it reads the method from `MODELS`).
"""),
hint(r"""
The pro-atoms carry information that the multipole moments do not. Without the penetration term the four methods agree
to 0.1 kJ/mol/$e$ on the surface; with it, GISA is clearly worse, because its Gaussian pro-atoms are too diffuse where
molecules overlap. A fitted parameter (the scale) depends on where it is fitted as well as on the atoms. Report it
together with its fitting points.
""", label="Analysis (open after you have tried the exercise)"),
]

# =============================================================================
cells += [md(r"""
## Solutions

Numbers are for the stored aug-cc-pVTZ data.
"""),
solution("3.1", r"""
```python
for stem, d, mods in ((WATER, water, models), (FORMAMIDE, form, fmodels)):
    e = errors(mods["SC"], d["plane_points"], d["plane_V"])
    rho = d["plane_rho"]
    for label, mask in (("1e-4 < rho < 1e-3", (rho > 1e-4) & (rho < 1e-3)), ("rho > 1e-3", rho > 1e-3)):
        print(stem, label, np.mean(np.abs(e[mask, 4]) > np.abs(e[mask, 1])))
```
Water: 0.7 % of the points just outside the surface, 18 % inside it. Formamide: 15 % just outside, 44 % inside.
For water, going from $L = 1$ to 4 helps almost everywhere outside the molecular surface; for formamide, one point in
seven just outside the surface gets *worse*, and inside the surface nearly half do. A higher rank is better only where
the series converges, and for the single-centre expansion of a non-compact molecule that excludes the region where
neighbouring molecules sit.
"""),
solution("5.1", r"""
```python
for name in LINE_MODELS:
    r, e = sphere_rms(water, models[name])
    sel = (r >= 5) & (r <= 10)
    print(name, [round(np.polyfit(np.log(r[sel]), np.log(e[sel, L]), 1)[0], 2) for L in range(LMAX + 1)])
r, e = sphere_rms(water, models["L-ISA"])
sel = (r >= 1.5) & (r <= 2.5)
for kind, x in (("power law", np.log(r[sel])), ("exponential", r[sel])):
    c = np.polyfit(x, np.log(e[sel, 4]), 1)
    print(kind, "scatter", np.std(np.log(e[sel, 4]) - np.polyval(c, x)))
```
For the single-centre model of water the slopes between 5 and 10 Å are $-2.03, -3.02, -4.01, -5.01, -6.03$ for
$L = 0 \dots 4$: exactly $-(L+2)$. The distributed models give $-2.0, -3.0, -4.0$ for $L = 0 \dots 2$. At $L = 3$ and 4
the slopes are smaller in magnitude ($-4.6$ to $-4.8$ and $-3.2$ to $-3.8$) because the curves reach the numerical floor
of about $10^{-4}$ kJ/mol/$e$ within the fit range. Fit over 3–6 Å, or note that the floor is not physics.
Between 1.5 and 2.5 Å the distributed $L = 4$ error of water decays with a constant of about 4.1 Å$^{-1}$. For water
an exponential and a power law fit this short range about equally well (scatter 0.03 in $\ln$ for both). For formamide
the exponential is clearly better (0.06 against 0.12). Close in, the working definition is dominated by
penetration; far out, by truncation.
"""),
solution("5.2", r"""
```python
sel = (sn > 2) & (sn < 4)
beta = -np.polyfit(neon["line_s"][sel], np.log(neon["line_V"][sel]), 1)[0]
print(beta, 2 * np.sqrt(2 * 0.789))
```
The potential decays with a constant of about 2.2 bohr$^{-1}$ between 2 and 4 Å, the density with about 2.1, and
$2\kappa = 2.51$ bohr$^{-1}$. The potential follows the density, as it should: outside a spherical atom the potential is
that of the charge beyond the point, which falls off like the density. Both decay *more slowly* than $2\kappa$ in this
range. 2–4 Å (4–8 bohr) is where the Gaussian basis makes the local decay rate of the density oscillate (Notebook 5,
Section 9), and it is not yet the asymptotic region.
"""),
solution("5.3", r"""
MBIS at $L = 2$ (8.1 kJ/mol/$e$ rms) is a little better than single-centre $L = 4$ (9.2). In numbers of parameters
they are about equal for water: $3 \times 9 = 27$ distributed moments against 25 single-centre moments. For water, the
advantage of the distributed model is not economy on the surface, but that it converges closer in and that its error
there is penetration, which does not grow. For formamide the single-centre model never reaches the distributed charges
alone ($L = 0$: 16 kJ/mol/$e$ with 6 parameters, against 36 for single-centre $L = 4$ with 25).
"""),
solution("6.1", r"""
```python
pos = form["coordinates"]                        # nuclei (bohr): C1, O1, N1, H1, H2, H3
surface_table(form, {"SC (COM)": fmodels["SC"],
                     "SC (C)": fmodels["SC"].total(pos[0], lmax=LMAX),
                     "SC (O)": fmodels["SC"].total(pos[1], lmax=LMAX),
                     "SC (cen)": fmodels["SC"].total(pos.mean(axis=0), lmax=LMAX)})
```
About the carbon the rank-4 error is *larger*: 48.9 kJ/mol/$e$ rms, against 36.1 about the centre of mass. About the
oxygen it diverges: 236 at $L = 4$, getting worse with every rank. The best simple choice is the centroid of the nuclei
(`form["coordinates"].mean(0)`), at 24.6, still nearly three times the 9 kJ/mol/$e$ of the distributed models.
No origin rescues it. Any sphere about a single origin that contains the whole molecule cuts through the region
where the surface lies, so part of the surface is always inside the sphere of divergence. Distributing the expansion
over the atoms is the only way to make every sphere small.
"""),
solution("10.1", r"""
```python
MODELS["ISA"] = ("isa", "tab:green"); MODELS["GISA"] = ("gisa", "tab:cyan")
def penetration_table(stem, d, names=("MBIS", "L-ISA", "ISA", "GISA")):
    P, V = d["iso_verts"], d["iso_V"]
    for name in names:
        m = load_model(stem, name)
        e = errors(m, P, V)
        Vp = penetration_potential(spherical_atoms(m), m.positions, P) * KJ
        print(f"{name:6s}", np.round(rms(e), 2), np.round(rms(e + Vp[:, None]), 2))
penetration_table(WATER, water); penetration_table(FORMAMIDE, form)
```
At $L = 4$ with the penetration term: ISA 2.5 and 2.0 kJ/mol/$e$ (water, formamide), the same as L-ISA. MBIS 2.9 and
2.6. GISA is clearly worst, 4.2 and 4.3, although without the term all four are within 0.1 of each other. GISA's
best scale at $L = 4$ is about 1.06 for water (error 2.4): its Gaussian pro-atoms are too diffuse in the region where
molecules overlap, and they must be contracted by 6 % to match. The pro-atoms carry real information about the atoms
that the multipole moments do not, and a criterion based on them (how well does the pro-atom describe the penetration
potential?) would separate the methods where the moments cannot.
"""),
solution("10.2", r"""
```python
for stem, d in ((WATER, water), (FORMAMIDE, form)):
    P, V = d["shell_1.4_points"], d["shell_1.4_V"]
    for name in DISTRIBUTED:
        m = load_model(stem, name); e = errors(m, P, V)
        f = lambda s: rms(e[:, 4] + penetration_potential(spherical_atoms(m, s), m.positions, P) * KJ)
        b = minimize_scalar(f, bounds=(0.7, 1.4), method="bounded")
        print(stem, name, round(b.x, 3), round(b.fun, 2))
```
On the $k = 1.4$ shell the best scales at $L = 4$ are 0.95 (MBIS) and 1.00 (L-ISA) for water, and 0.97 and 1.00 for
formamide. On the molecular surface they were 0.975 and 1.02, and 0.985 and 1.01. So the fitted value depends on where
the potential is sampled, by a few per cent: a fitted parameter is a property of the atoms *and* of the fit. Two
things are robust. MBIS always wants its atoms slightly expanded (its Slater exponents are too large; Notebook 5,
Section 9). L-ISA's atoms are within 2 % of the best fit wherever they are tested.
"""),
solution("4.1", r"""
```python
I = {"water": 0.463, "formamide": 0.371, "neon": 0.789}
for (name, m), U in energies.items():
    s = SAPT[name]
    f, R = np.asarray(s["R_factor"]), np.asarray(s["R_com_bohr"])
    res = np.asarray(s["elst1"]) * KJ - U[:, 4]
    sel = (f >= 1) & (f <= 1.5)
    beta = -np.polyfit(R[sel], np.log(np.abs(res[sel])), 1)[0]
    print(name, m, round(beta, 2), round(2 * np.sqrt(2 * I[name]), 2))
```
Decay constants (bohr$^{-1}$): water 1.81 (MBIS) and 1.81 (L-ISA), formamide 1.65 and 1.66, neon 2.29, against
$2\sqrt{2I}$ = 1.92, 1.72 and 2.51. They are close to, and a little below, the density decay rates. Notebook 3,
Section 7 shows how the neon value depends on the basis set.
"""),
solution("7.1-7.2", r"""
rms errors on the three surfaces ($10^{-2}$, $10^{-3}$, $10^{-4}$ a.u.), kJ/mol/$e$, $L = 4$:

| | single centre | MBIS |
|---|---|---|
| water | 90, 9.2, 1.4 | 82, 7.9, 0.9 |
| formamide | 314, 36, 8.3 | 89, 9.2, 1.1 |

On the $10^{-2}$ surface the formamide single-centre error ranges from $-980$ to $+1690$. MBIS on the $10^{-3}$ surface
of formamide has an rms error of 16.2, 13.0 and 11.1 kJ/mol/$e$ for $L$ = 0, 1 and 2, with errors of both signs at
$L = 0$ ($-43$ to $+13$) and almost only negative ones at $L = 2$ ($-28$ to $0$).
"""),
md(r"""
## References

<!-- CHECK-REF: every entry below was written from memory; verify journal, volume, page and year. -->

1. A. J. Stone, *The Theory of Intermolecular Forces*, 2nd ed. (Oxford University Press, 2013), Chapters 2 and 7. <!-- CHECK-REF -->
2. A. J. Stone and M. Alderton, *Mol. Phys.* **56**, 1047 (1985) (distributed multipole analysis; convergence of
   single-centre and distributed expansions). <!-- CHECK-REF -->
3. C. M. Breneman and K. B. Wiberg, *J. Comput. Chem.* **11**, 361 (1990) (CHELPG; van der Waals shells for the
   potential). <!-- CHECK-REF -->
4. M. A. Freitag, M. S. Gordon, J. H. Jensen and W. J. Stevens, *J. Chem. Phys.* **112**, 7300 (2000) (EFP: charge
   penetration). <!-- CHECK-REF -->
5. L. V. Slipchenko and M. S. Gordon, *J. Comput. Chem.* **28**, 276 (2007) (electrostatic energy in the EFP method;
   damping and charge penetration). <!-- CHECK-REF -->
6. A. J. Stone, *J. Phys. Chem. A* **115**, 7017 (2011) (electrostatic damping functions and the penetration energy). <!-- CHECK-REF -->
7. J.-P. Piquemal, N. Gresh and C. Giessner-Prettre, *J. Phys. Chem. A* **107**, 10353 (2003) (penetration corrections to
   distributed multipoles, SIBFA). <!-- CHECK-REF -->
8. Q. Wang, J. A. Rackers, C. He, R. Qi, C. Narth, L. Lagardère, N. Gresh, J. W. Ponder, J.-P. Piquemal and P. Ren,
   *J. Chem. Theory Comput.* **11**, 2609 (2015) (a general model for charge penetration in force fields). <!-- CHECK-REF -->
9. J. A. Rackers *et al.*, *J. Chem. Theory Comput.* **13**, 2609 (2017) (charge penetration in AMOEBA). <!-- CHECK-REF -->
10. S. Vandenbrande, M. Waroquier, V. Van Speybroeck and T. Verstraelen, *J. Chem. Theory Comput.* **13**, 161 (2017)
    (MEDFF: a force field built on MBIS densities). <!-- CHECK-REF -->
11. M. J. Van Vleet, A. J. Misquitta, A. J. Stone and J. R. Schmidt,
    "Beyond Born–Mayer: improved models for short-range repulsion in *ab initio* force fields",
    *J. Chem. Theory Comput.* **12**, 3851 (2016) (the Slater-ISA force field: Slater-type atoms with exponents from
    the tails of the ISA densities). <!-- CHECK-REF -->
12. G. A. Cisneros, J.-P. Piquemal and T. A. Darden, *J. Chem. Phys.* **125**, 184101 (2006) (GEM: density-fitted
    electrostatics). <!-- CHECK-REF -->
""")]

write(HERE.parent / "02_potential_analysis.ipynb", cells)
