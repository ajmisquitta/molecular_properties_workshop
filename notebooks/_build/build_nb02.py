"""Build notebooks/3_computational/02_potential_analysis.ipynb.  Run: python notebooks/_build/build_nb02.py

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
5. Where is the potential wrong? The error against the distance from the molecule, and on the molecular surface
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
`V` (hartree/$e$) and the density `rho` on several point sets (all coordinates in bohr):

* `plane_*`: a 0.15 Å grid in the molecular plane, ±6 Å around the centroid of the nuclei;
* `iso_*`: isodensity surfaces; $\rho = 10^{-3}$ a.u. is a common definition of the molecular surface;
* `shell_<k>_*`: points on van der Waals shells, from $k$ = 1.2 to 8 (Section 5.1 explains them);
* `line_*`: a line outwards from the heaviest atom.

We read each file into a Python dictionary with a descriptive name: **`water_esp`** for water (here), and later
**`formamide_esp`** and **`neon_esp`**. A key gives one array, for example `water_esp["iso_V"]` is the exact potential at
the points `water_esp["iso_verts"]` of the molecular surface. The models are stored in dictionaries too:
**`water_models`** maps a model name (`"SC"`, `"MBIS"`, `"L-ISA"`) to its moments. `"SC"` is the single-centre model
(moments about the centre of mass, `*_total.json`); the others are distributed (`*_mbis.json`, `*_lisa.json`), all from
`data/precomputed/`. The helper functions of this notebook take such a pair as arguments, called `esp` and `models`,
so that the same function works for every molecule. **Why stored data:** the exact potential costs about 20 ms a
point for formamide, which is too slow to compute in class; the hint below shows how to compute it yourself.

**Units.** A potential is an energy per unit charge. We give it in **kJ/mol per elementary charge**, written
kJ/mol/$e$: the energy, in kJ/mol, of a probe charge $+e$ (a proton, say) at that point. It is *not* an energy per
electron: an electron, with charge $-e$, has the energy $-V$ there. In atomic units, 1 hartree/$e$ = 2625.5 kJ/mol/$e$
= 27.21 V, so 1 kJ/mol/$e$ is about 0.01 V. We use kJ/mol/$e$ so that errors in the potential can be read directly as
energies: an atom with charge $q$ (in units of $e$) where the potential is wrong by $\Delta V$ has an energy error
$q\,\Delta V$ in kJ/mol.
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
    # the stored exact potential of one molecule: a dictionary {key: numpy array}, e.g. "iso_verts", "iso_V";
    # coordinates in bohr, V in hartree/e, rho in e/bohr^3
    return dict(np.load(ROOT / "data/esp" / f"{stem}.npz"))

def load_model(stem, name):
    # single-centre (SC) or distributed moments; the distributed ones are neutralised (Notebook 5, Section 2)
    m = from_json(ROOT / "data/precomputed" / f"{stem}_{MODELS[name][0]}.json")
    return m if name == "SC" else m.neutralised()

def errors(model, points, V):
    # Delta V_L = V_L - V_exact in kJ/mol/e at the points (bohr), for L = 0..LMAX: shape (number of points, LMAX + 1).
    # V is the exact potential at the points (hartree/e); V_L is the model potential summed up to rank L.
    VL = np.cumsum(multipole_potential(model, points, by_rank=True), axis=1)
    return (VL - V[:, None]) * KJ

def rms(x, axis=0):
    return np.sqrt(np.mean(x**2, axis=axis))

water_esp = esp_data(WATER)                                            # exact potential of water on the point sets
water_models = {name: load_model(WATER, name) for name in MODELS}      # model name -> moments
print("basis:", BASIS)
print("point sets for water (number of points):",
      {key: len(value) for key, value in water_esp.items() if key.endswith(("_points", "_verts"))})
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
point, V_exact = water_esp["line_points"][-1:], water_esp["line_V"][-1:]      # the last point of the line (bohr)
by_rank = multipole_potential(water_models["SC"], point, by_rank=True)[0] * KJ   # rank-by-rank terms, kJ/mol/e
print(f"at {water_esp['line_s'][-1] * BOHR_TO_ANGSTROM:.1f} Å beyond O:  V_exact = {V_exact[0] * KJ:8.4f} kJ/mol/e")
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
def plane_axes(esp):
    # in-plane coordinates (angstrom) of the grid and of the nuclei
    plane_coords = esp["plane_u"] * BOHR_TO_ANGSTROM
    nuclei = (esp["coordinates"] - esp["centre"]) @ np.column_stack([esp["e1"], esp["e2"]]) * BOHR_TO_ANGSTROM
    return plane_coords, nuclei

SC_MAP_RANKS = (1, 2, 4)        # ranks of the single-centre maps (first row, after the exact potential)
DM_MAP_RANKS = (0, 2, 4)        # ranks of the maps of each distributed model in DISTRIBUTED (one row per model)

def plane_maps(esp, models, sc_ranks=SC_MAP_RANKS, dm_ranks=DM_MAP_RANKS, distributed=DISTRIBUTED, vmax=100.0):
    # esp: the stored data of one molecule (e.g. water_esp); models: its models (e.g. water_models).
    # first row: exact V, then Delta V of the single-centre model; then one row of Delta V per distributed model
    plane_coords, nuclei = plane_axes(esp)
    n_grid = len(plane_coords)
    rho = esp["plane_rho"].reshape(n_grid, n_grid)
    rows = [[("exact", None)] + [("SC", L) for L in sc_ranks]] + [[(m, L) for L in dm_ranks] for m in distributed]
    ncol = max(len(r) for r in rows)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(3.7 * ncol, 3.5 * len(rows)), sharex=True, sharey=True,
                             layout="constrained", squeeze=False)
    norm = SymLogNorm(linthresh=0.1, vmin=-vmax, vmax=vmax)     # logarithmic in both signs
    for row, panels in zip(axes, rows):
        for ax, (name, L) in zip(row, panels):
            if name == "exact":
                values, title = esp["plane_V"].reshape(n_grid, n_grid) * KJ, "exact $V$"
            else:
                values, title = errors(models[name], esp["plane_points"], esp["plane_V"])[:, L].reshape(n_grid, n_grid), \
                           rf"$\Delta V$, {name}, $L = {L}$"
            im = ax.pcolormesh(plane_coords, plane_coords, values.T, norm=norm, cmap="RdBu_r", shading="auto")
            ax.contour(plane_coords, plane_coords, rho.T, levels=[1e-3], colors="k", linewidths=0.8)   # the molecular surface
            ax.plot(nuclei[:, 0], nuclei[:, 1], "kx", ms=5)                              # the nuclei
            ax.set_title(title, fontsize=10); ax.set_aspect("equal")
        for ax in row[len(panels):]:
            ax.set_visible(False)
    fig.colorbar(im, ax=axes, shrink=0.6, label="kJ/mol/e")
    for ax in axes[-1]:
        ax.set_xlabel("Å")
    plt.show()

plane_maps(water_esp, water_models)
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
"""),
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
**What:** the multipole interaction energy $U_L$ of the distributed models (rank $L$ on every atom) at every point of
the three scans. **How:** `dimer_energies` (below, with comments) evaluates the multipole interaction of the two
monomers; the result is stored in the dictionary `multipole_energies`, with one entry for each dimer and model. The
choice of models is `ENERGY_MODELS`. Nothing is plotted yet: the next cell does that, so that you can change the plots
without recomputing the energies.
"""),
code(r"""
ENERGY_MODELS = DISTRIBUTED      # distributed models to compare with SAPT(DFT) (keys of MODELS)

def dimer_energies(dimer, model_name, lmax=LMAX):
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
    monomer_a, monomer_b = DIMERS[dimer]
    model_a = load_model(f"{monomer_a}_{CODE}", model_name)
    model_b = load_model(f"{monomer_b}_{CODE}", model_name)
    return np.array([[interaction_energy(model_a, model_b.translate(shift), lmax=L) for L in range(lmax + 1)]
                     for shift in SAPT[dimer]["shift_bohr"]]) * KJ

def available(dimer, model_name):
    # is this model stored for both monomers of the dimer?
    return all((ROOT / "data/precomputed" / f"{m}_{CODE}_{MODELS[model_name][0]}.json").exists() for m in DIMERS[dimer])

# multipole_energies[(dimer, model_name)]: array (number of scan points, LMAX + 1) of U_L in kJ/mol
multipole_energies = {(dimer, model_name): dimer_energies(dimer, model_name)
                      for dimer in DIMERS for model_name in ENERGY_MODELS if available(dimer, model_name)}
print("computed:", list(multipole_energies))
"""),
md(r"""
**What:** $E^{(1)}_{\rm elst}$ from SAPT(DFT) against $U_L$ along the three scans. Top: the energies at $L = 4$.
Bottom: the **residual** $E^{(1)}_{\rm elst} - U_L$ on a logarithmic scale: one colour per model, one line style per
rank. **The ranks are chosen separately for each panel** in `RESIDUAL_RANKS`: where the lines lie on top of each other
(neon, where $U_L = 0$ at every rank), show fewer. **Why:** if the expectation holds, the residual should be small, and it
should shrink as $L$ grows.
"""),
code(r"""
# ---- choices for these plots --------------------------------------------------
PLOT_MODELS = ENERGY_MODELS      # models to plot (each must be in ENERGY_MODELS)
RESIDUAL_RANKS = {"water": (2, 3, 4), "neon": (4,), "formamide": (2, 3, 4)}   # ranks L plotted in each residual panel
TOP_RANK = LMAX                  # rank of U_L in the top panels
F_MAX = 2.0                      # plot scan points up to f = R/R_eq = F_MAX
# line style of each rank in the residual plot; the colour of each model comes from MODELS
RANK_STYLE = {0: (0, (1, 2)), 1: (0, (5, 2, 1, 2)), 2: ":", 3: "--", 4: "-"}
# marker of each model (filled for the first model, open for the others, so that overlapping curves stay visible)
MARKERS = {"MBIS": "o", "L-ISA": "s", "ISA": "^", "GISA": "v"}
# ------------------------------------------------------------------------------

fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex="col")
for j, dimer in enumerate(["water", "neon", "formamide"]):
    scan = SAPT[dimer]
    R = np.asarray(scan["R_com_bohr"]) * BOHR_TO_ANGSTROM     # distance of the centres of mass, angstrom
    E1 = np.asarray(scan["elst1"]) * KJ                       # the reference: SAPT(DFT) E1elst, kJ/mol
    shown = np.asarray(scan["R_factor"]) <= F_MAX
    axes[0, j].plot(R[shown], E1[shown], "ko", ms=5, label="SAPT(DFT) $E^{(1)}_{\\rm elst}$")
    for model_name in PLOT_MODELS:
        if (dimer, model_name) not in multipole_energies:
            axes[1, j].plot([], [], " ", label=f"({model_name}: not stored)")
            continue
        U = multipole_energies[dimer, model_name]
        colour = MODELS[model_name][1]
        axes[0, j].plot(R[shown], U[shown, TOP_RANK], color=colour, label=f"{model_name}, $L = {TOP_RANK}$")
        for L in RESIDUAL_RANKS[dimer]:                        # residual E1elst - U_L on a log scale
            axes[1, j].semilogy(R[shown], np.abs(E1 - U[:, L])[shown], color=colour, ls=RANK_STYLE[L],
                                marker=MARKERS.get(model_name, "D"), ms=4,
                                mfc=colour if model_name == PLOT_MODELS[0] else "none",
                                label=f"{model_name}, $L = {L}$")
    axes[0, j].set(title=f"{dimer} dimer", ylabel="kJ/mol" if j == 0 else None)
    axes[1, j].set(xlabel="R (centres of mass) / Å",
                   ylabel=r"$|E^{(1)}_{\rm elst} - U_L|$ / kJ mol$^{-1}$" if j == 0 else None)
    axes[0, j].legend(fontsize=8); axes[1, j].legend(fontsize=7, ncol=2)
plt.tight_layout(); plt.show()

TABLE_RANKS = (2, 3, 4)
print("residual E1elst - U_L (kJ/mol) at the equilibrium geometry (f = 1), and the last one as a % of E1elst")
for dimer in ["water", "neon", "formamide"]:
    scan = SAPT[dimer]
    i = int(np.argmin(np.abs(np.asarray(scan["R_factor"]) - 1.0)))      # index of the scan point f = 1
    E1 = scan["elst1"][i] * KJ
    for model_name in PLOT_MODELS:
        if (dimer, model_name) not in multipole_energies:
            continue
        residual = [E1 - multipole_energies[dimer, model_name][i, L] for L in TABLE_RANKS]
        print(f"   {dimer:10s} {model_name:6s} E1elst = {E1:9.3f}   "
              + "  ".join(f"L={L}: {x:8.3f}" for L, x in zip(TABLE_RANKS, residual))
              + f"   ({100 * residual[-1] / E1:.0f} %)")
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

# ---- the numerical integration (Gauss's law for a spherical charge cloud; atomic units) --------------------------
# The potential of the nucleus (Z = 1) and of a spherical cloud of electrons with density rho(r') at distance r is
#     V(r) = 1/r - n(r)/r - int_r^inf 4 pi r' rho(r') dr'
# * n(r) = int_0^r 4 pi r'^2 rho(r') dr' is the number of electrons inside the sphere of radius r. By Gauss's law
#   they act as a point charge -n(r) at the nucleus: the term -n(r)/r.
# * A thin spherical shell of electrons, radius r' > r, charge -4 pi r'^2 rho(r') dr', gives the same potential,
#   -4 pi r'^2 rho dr' / r' = -4 pi r' rho dr', everywhere inside it. Adding up all the shells outside r gives the
#   last term.
# We do both radial integrals with the trapezoidal rule on a fine grid r_grid (0 to 30 bohr, 300 000 steps of
# 1e-4 bohr; beyond 30 bohr the density, e^-60, is negligible). cumulative_trapezoid(f, x, initial=0) is the running
# integral: its element i is the integral of f from x[0] to x[i]. So
#     electrons_inside[i]  = n(r_grid[i])
#     electrons_outside[i] = (integral to 30 bohr) - (running integral to r_grid[i]) = int_{r_grid[i]}^30 4 pi r' rho dr'
# np.interp then reads both at the points r where we want V.
r = np.linspace(0.05, 6.0, 300)                    # points where V is wanted, bohr
r_grid = np.linspace(1e-6, 30.0, 300001)           # integration grid, bohr
rho_H = np.exp(-2 * r_grid) / np.pi                # density of the hydrogen 1s orbital on the grid, e/bohr^3

charge_per_radius = 4 * np.pi * r_grid**2 * rho_H                        # electrons per bohr in the shell at r'
electrons_inside = cumulative_trapezoid(charge_per_radius, r_grid, initial=0)
outer_integrand = 4 * np.pi * r_grid * rho_H
running = cumulative_trapezoid(outer_integrand, r_grid, initial=0)
electrons_outside = running[-1] - running                                # int_{r'}^30 4 pi r'' rho(r'') dr''

V_num = 1 / r - np.interp(r, r_grid, electrons_inside) / r - np.interp(r, r_grid, electrons_outside)
V_H = (1 + 1 / r) * np.exp(-2 * r)                 # the formula

print(f"largest difference between the formula and the numerical integral: {np.max(np.abs(V_num - V_H)):.1e} hartree")
fig, ax = plt.subplots(figsize=(5.5, 3.6))
ax.semilogy(r * BOHR_TO_ANGSTROM, V_H * KJ, "k", label=r"$V_{\rm H} = (1 + 1/r)\,e^{-2r}$")
ax.semilogy(r * BOHR_TO_ANGSTROM, np.exp(-2 * r) / np.pi * 1e3, "C0--", label=r"$\rho$ × 1000 (a.u.)")
ax.set(xlabel="distance from the nucleus / Å", ylabel="kJ/mol/e", title="H atom: every multipole is zero")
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

> **Exercise 4.1.** How fast does the residual of Section 4 decay? For the water and formamide dimers, fit a
> straight line to $\ln|E^{(1)}_{\rm elst} - U_4|$ against $R$ (in bohr) over $1 \le f \le 1.5$; minus its slope is the
> decay constant. For neon do the same with $\ln|E^{(1)}_{\rm elst}|$ (here $U_4 = 0$). Compare the decay constants with
> $2\sqrt{2I}$, the decay rate of the density of a molecule with ionisation energy $I$ (water 0.463, formamide 0.371,
> neon 0.789 hartree).
"""),
code(r"""
# Your turn (Exercise 4.1)
"""),
hint(r"""
**What to do.** For each dimer and model: (1) take the scan points with $1 \le f \le 1.5$; (2) compute the residual
$E^{(1)}_{\rm elst} - U_4$ at those points, in kJ/mol; (3) fit a straight line to the logarithm of its absolute value
against $R$ in bohr; (4) minus the slope is the decay constant, in bohr$^{-1}$.

**Useful objects** (all from the cells above):

* `SAPT[dimer]`, for `dimer` in `"water"`, `"neon"`, `"formamide"`: the scan data. `SAPT[dimer]["R_factor"]` is
  $f = R/R_{\rm eq}$, `SAPT[dimer]["R_com_bohr"]` the distance $R$ of the centres of mass (bohr), and
  `SAPT[dimer]["elst1"]` the reference $E^{(1)}_{\rm elst}$ (hartree; multiply by `KJ` for kJ/mol).
* `multipole_energies[(dimer, model_name)]`: $U_L$ in kJ/mol, one row per scan point and one column per rank $L$, so
  `[:, 4]` is $U_4$ at every scan point. Loop over its keys to get every stored dimer and model.
* `np.polyfit(x, y, 1)` fits a straight line and returns `[slope, intercept]`.
""", label="Hint: what to do"),
hint(r"""
```python
for (dimer, model_name), U in multipole_energies.items():
    f = np.asarray(SAPT[dimer]["R_factor"])
    R = np.asarray(SAPT[dimer]["R_com_bohr"])
    residual = np.asarray(SAPT[dimer]["elst1"]) * KJ - U[:, 4]      # kJ/mol; for neon U = 0
    in_range = (f >= 1) & (f <= 1.5)
    slope = np.polyfit(R[in_range], np.log(np.abs(residual[in_range])), 1)[0]
    print(dimer, model_name, "decay constant", -slope, "bohr^-1")
```
Then add $2\sqrt{2I}$ for each molecule.
""", label="Hint: code"),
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
looks for it: first by following the error outwards from the molecule, where power laws and exponentials can be told
apart, then on the molecular surface itself.

### 5.1 Truncation and penetration: the error against the distance from the molecule

**The question.** By the working definition of Section 4, the error of a model truncated at rank $L$,
$\Delta V_L = V_L - V = -V_{\rm pen}(L)$, has two parts, and they depend on the distance from the molecule in different
ways:

* the **truncation residual**, from the ranks left out, falls off as a **power** of the distance, $d^{-(L+2)}$ (the
  first neglected rank, $L + 1$, has a potential that falls as $d^{-(L+2)}$);
* the **penetration** part falls off **exponentially**, like the density, and hardly depends on $L$.

On log–log axes a power law is a straight line, of slope $-(L+2)$, and an exponential is a curve that bends down ever
more steeply. So we want a plot of the error against the distance from the molecule.

**The problem.** "The distance from the molecule" needs a definition that works for a molecule of any shape, and the
error at a single point is a poor measure: along any one direction it changes sign, and $|\Delta V_L|$ dips to zero
wherever two contributions cancel. So we average, over a surface whose points are all *equally far from the molecule*.

**Van der Waals shells.** Give every atom $a$ its van der Waals radius $r^{\rm vdW}_a$ (H 1.20 Å, C 1.70, N 1.55, O 1.52;
Bondi's values) and blow all the atoms up by the same factor $k$. The outer surface of the overlapping spheres of radius
$k\,r^{\rm vdW}_a$ is the **shell $k$**. Equivalently, a point $\mathbf r$ lies on shell $k$ if
$$k(\mathbf r) = \min_a \frac{|\mathbf r - \mathbf R_a|}{r^{\rm vdW}_a} = k ,$$
that is, if its distance to the nearest atom, *in units of that atom's radius*, is $k$. Shell $k = 1$ is the van der
Waals surface; $k \approx 1.4$–2 is where the atoms of a neighbouring molecule sit, and is where charges are fitted to
the potential in the CHELPG and Merz–Kollman schemes [3]; for large $k$ the shell becomes a sphere. Each shell follows
the shape of the molecule, so the same construction works for a long or flat molecule, and nothing depends on a choice
of origin. The stored shells are $k$ = 1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3, 4, 5, 6 and 8, with up to 800 points each.

**What:** the shells of water drawn in the plane of the molecule. **Why:** to see what the points of the next plots are.
"""),
code(r"""
# Bondi van der Waals radii (angstrom) by atomic number: the radii used by scripts/esp_data.py to build the shells
VDW_RADIUS = {1: 1.20, 6: 1.70, 7: 1.55, 8: 1.52, 10: 1.54}

def shell_factor(esp, points):
    # k(r) = min over atoms a of |r - R_a| / r_vdW(a): the van der Waals shell on which each point lies (points in bohr)
    radii = np.array([VDW_RADIUS[int(z)] for z in esp["numbers"]]) / BOHR_TO_ANGSTROM          # bohr
    dist = np.linalg.norm(points[:, None, :] - esp["coordinates"][None, :, :], axis=2)         # (points, atoms)
    return (dist / radii).min(axis=1)

def nearest_nucleus_distance(esp, points):
    # distance (angstrom) from each point (bohr) to the nearest nucleus
    dist = np.linalg.norm(points[:, None, :] - esp["coordinates"][None, :, :], axis=2)
    return dist.min(axis=1) * BOHR_TO_ANGSTROM

def draw_shells(esp, title, half_widths=(5.0, 14.0)):
    # the shells k(r) = k in the molecular plane (one panel per half-width, angstrom), the 1e-3 isodensity contour,
    # the nuclei, and the stored shell points that lie within 0.3 angstrom of the plane
    factors = esp["shell_factors"]
    colours = plt.cm.plasma(np.linspace(0, 0.85, len(factors)))
    _, nuclei = plane_axes(esp)
    fig, axes = plt.subplots(1, len(half_widths), figsize=(5.2 * len(half_widths), 4.8), layout="constrained")
    for ax, half_width in zip(axes, half_widths):
        plane_coords = np.linspace(-half_width, half_width, 401)
        grid = (esp["centre"] + (plane_coords[:, None, None] * esp["e1"] + plane_coords[None, :, None] * esp["e2"]) / BOHR_TO_ANGSTROM)
        k_map = shell_factor(esp, grid.reshape(-1, 3)).reshape(len(plane_coords), len(plane_coords))
        contours = ax.contour(plane_coords, plane_coords, k_map.T, levels=factors, colors=colours, linewidths=1.0)
        ax.clabel(contours, fmt="k=%g", fontsize=7)
        for k, colour in zip(factors, colours):                 # stored points close to the plane
            points = esp[f"shell_{k:.1f}_points"]
            relative = points - esp["centre"]
            close = np.abs(relative @ esp["e3"]) < 0.3 / BOHR_TO_ANGSTROM
            ax.plot(relative[close] @ esp["e1"] * BOHR_TO_ANGSTROM, relative[close] @ esp["e2"] * BOHR_TO_ANGSTROM, ".",
                    color=colour, ms=2)
        plane_coords_iso = esp["plane_u"] * BOHR_TO_ANGSTROM
        n_grid = len(plane_coords_iso)
        ax.contour(plane_coords_iso, plane_coords_iso, esp["plane_rho"].reshape(n_grid, n_grid).T, levels=[1e-3], colors="k", linestyles="--", linewidths=1)
        ax.plot(nuclei[:, 0], nuclei[:, 1], "ko", ms=4)
        ax.set(xlim=(-half_width, half_width), ylim=(-half_width, half_width), aspect="equal", xlabel="Å", title=f"{title}: shells within ±{half_width:g} Å")
    axes[0].plot([], [], "k--", label=r"$\rho = 10^{-3}$ a.u.")
    axes[0].legend(fontsize=8, loc="lower left")
    plt.show()

draw_shells(water_esp, "water")
"""),
md(r"""
**Analysis.** Close to the molecule each shell is a set of overlapping circles, with dents between the atoms; the
dashed line, the isodensity surface $\rho = 10^{-3}$ a.u., lies close to the shell $k = 1.2$ (its points have
$k$ between 1.0 and 1.3). Further out the
dents fill in and the shells become circles (spheres in 3D). The dots are the stored points that happen to lie near
the plane.

To plot the error against a distance we need one number per shell. We use the **mean distance of the shell's points
from the nearest nucleus**, in Å: about $1.3\,k$ Å for water. (Plotting against $k$ itself would give the same picture
with a different axis.)

**What:** the rms of $\Delta V_L$ over each shell against that mean distance, on log–log axes, for $L = 0 \dots 4$, one
panel per model. Dotted lines have slope $-(L+2)$; each is drawn through the point of its curve nearest to
`GUIDE_AT` Å. The settings:

* `SHELL_PLOT_MOLECULES` is a dictionary: molecule name → (its stored data, its models). It holds water now;
  Section 6 adds formamide. You can add any molecule with stored data.
* `SHELL_PLOT_MODELS` is the list of models, one panel each.
"""),
code(r"""
# ---- choices for the shell plots -----------------------------------------------
SHELL_PLOT_MOLECULES = {"water": (water_esp, water_models)}   # name -> (stored data, models)
SHELL_PLOT_MODELS = ["SC"] + DISTRIBUTED                       # one panel per model
GUIDE_AT = 5.0                                                 # Å: where the slope -(L+2) guide lines touch the curves
# ------------------------------------------------------------------------------

def shell_errors(esp, model):
    # for every stored shell: the mean distance of its points from the nearest nucleus (angstrom), and the rms of
    # Delta V_L over its points (kJ/mol/e), shape (number of shells, LMAX + 1)
    distance, rms_error = [], []
    for k in esp["shell_factors"]:
        points, V = esp[f"shell_{k:.1f}_points"], esp[f"shell_{k:.1f}_V"]
        distance.append(nearest_nucleus_distance(esp, points).mean())
        rms_error.append(rms(errors(model, points, V)))
    return np.array(distance), np.array(rms_error)

def shell_plots(molecules=SHELL_PLOT_MOLECULES, model_names=SHELL_PLOT_MODELS, guide_at=GUIDE_AT):
    for molecule, (esp, models) in molecules.items():
        fig, axes = plt.subplots(1, len(model_names), figsize=(5.0 * len(model_names), 4.2), sharey=True,
                                 squeeze=False)
        for ax, name in zip(axes[0], model_names):
            distance, rms_error = shell_errors(esp, models[name])
            i = int(np.argmin(np.abs(distance - guide_at)))          # the shell where the guides touch the curves
            for L in range(LMAX + 1):
                c = plt.cm.viridis(L / LMAX)
                ax.loglog(distance, rms_error[:, L], "o-", ms=3, color=c, label=f"L = {L}")
                ax.loglog(distance, rms_error[i, L] * (distance / distance[i]) ** (-(L + 2)), ":", color=c, lw=0.8)
            ax.set(title=f"{molecule}: {name}", xlabel="mean distance from the nearest nucleus / Å", ylim=(1e-5, 1e3))
            ax.set_xticks([1.5, 2, 3, 5, 8, 12], labels=["1.5", "2", "3", "5", "8", "12"]); ax.minorticks_off()
            top = ax.secondary_xaxis("top")                    # the shell factor k of each point, along the top
            top.set_xticks(distance[::2], labels=[f"{k:g}" for k in esp["shell_factors"][::2]]); top.minorticks_off()
            top.set_xlabel("shell factor k", fontsize=8)
        axes[0, 0].set_ylabel(r"rms $\Delta V_L$ over the shell / kJ mol$^{-1}$ $e^{-1}$")
        axes[0, -1].legend(fontsize=8)
        plt.tight_layout(); plt.show()

shell_plots()
"""),
md(r"""
**Analysis.** Read the panels from right to left (far to near).

* **Single centre:** every curve runs parallel to its guide of slope $-(L+2)$ from about 3 Å outwards: the error is
  pure truncation, and each extra rank lowers it by a factor that grows with distance. (The fitted slopes are a few per
  cent smaller than $L + 2$ because the distance is measured from the nearest nucleus, not from the centre of mass;
  the two become the same far away.) Close in, the curves bunch together: at 1.6 Å the $L = 4$ error is still
  9 kJ/mol/$e$, and adding ranks helps less and less.
* **Distributed (MBIS and L-ISA alike):** there are three regimes.
  * *Close in* (below about 2.5 Å, shells $k \le 1.8$) the curves for $L = 2$, 3 and 4 lie on top of each other and
    fall steeply, by about a factor $e$ every 0.25 Å. That is **penetration**: exponential, and independent of $L$.
  * *In the middle* (3–6 Å) the curves separate and follow their power laws: **truncation**. Each rank gains a
    factor of 2–5, and the distributed error is 5–15 times smaller than the single-centre one at the same rank.
  * *Far out*, the $L = 3$ and $L = 4$ curves stop falling as $d^{-5}$ and $d^{-6}$, merge, and continue along a much
    shallower line (slope about $-2$), at $10^{-4}$ kJ/mol/$e$ for water and $10^{-3}$ for formamide. The next
    paragraph explains this.

**What happens at $L = 4$ far away?** A slope of $-2$ is the signature of a **dipole**. Far from the molecule only its
total moments matter, and the distributed model, with all its ranks, should reproduce the total dipole exactly. It
nearly does: the atomic moments are integrals over a numerical grid (Notebook 5, Section 2), and the total dipole of
the MBIS atoms differs from the exact one (which Psi4 computes analytically for the single-centre model) by
$3\times10^{-5}$ a.u. for water and $3.5\times10^{-4}$ a.u. for formamide. The potential of that small dipole error
falls only as $d^{-2}$, so beyond about 8 Å (water) or 6 Å (formamide) it is larger than the truncation error of the
higher ranks, and the $L = 3$ and 4 curves sit on it. It is tens of thousands of times smaller than the potential there, and of no
consequence for interactions. It is still a useful lesson: a model can be no more accurate far away than its
*lowest* moments, and adding ranks cannot fix an error in them. Exercise 5.1 lets you check the numbers.

**Neon: nothing but penetration.** A neon atom is neutral and spherical, so all its moments vanish and every multipole
model gives $V = 0$. **What:** the exact potential of neon along a line from the nucleus, on a logarithmic scale.
**Why:** the whole potential is penetration, and its decay can be read off directly.
"""),
code(r"""
neon_esp = esp_data(NEON)
neon_distance = neon_esp["line_s"] * BOHR_TO_ANGSTROM   # distance of the line points from the nucleus, angstrom
within_4A = neon_distance <= 4.0                        # beyond ~4.5 Å V is below the precision of the integrals
fig, ax = plt.subplots(figsize=(5.5, 4))
ax.semilogy(neon_distance[within_4A], neon_esp["line_V"][within_4A] * KJ, "k", label="exact $V$ of Ne")
ax.semilogy(neon_distance[within_4A], neon_esp["line_rho"][within_4A] * 1e3, "C0--", label=r"$\rho$ × 1000 (a.u.)")
ax.set(xlabel="distance from the nucleus / Å", ylabel="kJ/mol/e", title="Ne: all moments are zero")
ax.legend(); plt.tight_layout(); plt.show()
"""),
md(r"""
**Analysis.** The potential is positive (the nucleus is incompletely screened, seen from inside the electron cloud) and
decays exponentially, roughly parallel to the density. No multipole model can describe it. (Beyond about 4.5 Å it falls
below $10^{-6}$ kJ/mol/$e$, where the analytic integrals lose their precision, so the plot stops at 4 Å.)

> **Exercise 5.1 (extra).** Make the reading of the shell plots quantitative. This one is optional: skip it if you are
> short of time, and read its solution instead.
>
> (a) For the single-centre model and for one distributed model of water, find the slope of $\ln(\mathrm{rms}\,\Delta V_L)$
> against $\ln d$ for each $L$, over the shells between 3 and 6.5 Å. Do the slopes agree with $-(L+2)$?
>
> (b) Repeat (a) beyond 6.5 Å. Which slopes change, and to what?
>
> (c) Check the explanation of the far-field floor. Compute the difference between the total dipole of the
> distributed model and that of the single-centre model, $\delta\mu$, and the rms potential of a dipole $\delta\mu$
> over a sphere of radius $r$, which is $\delta\mu/(\sqrt3\,r^2)$ (atomic units). Compare it with the $L = 4$ error on
> the outermost shell.

> **Exercise 5.2.** Fit $\ln V$ of neon against the distance between 2 and 4 Å. The density far from an atom decays as
> $e^{-2\kappa r}$ with $\kappa = \sqrt{2I}$ (atomic units; $I$ the ionization energy, 0.789 hartree from
> `data/reference/grac_shifts.json`). Does the potential decay at the same rate? (Notebook 5, Section 9 has more on
> density tails.)
"""),
code(r"""
# Your turn (Exercises 5.1-5.2)
"""),
hint(r"""
**5.1 (a) and (b).** `distance, rms_error = shell_errors(water_esp, water_models[name])` gives, for each shell, the mean
distance (Å) and the rms error for every rank (one column per $L$). Select the shells in a range with a boolean mask such
as `(distance >= 3) & (distance <= 6.5)`, and fit a straight line to `np.log(rms_error[mask, L])` against
`np.log(distance[mask])` with `np.polyfit(x, y, 1)`: the first number it returns is the slope.

**5.1 (c).** A model's total moments about a point come from `model.total(origin, lmax=1)`; its attribute `Q` is an
array with one row per site (here one) and the moments in the order $Q_{00}, Q_{10}, Q_{11c}, Q_{11s}, \dots$, so
`Q[0, 1:4]` is the dipole (atomic units). Take the origin of the single-centre model, `water_models["SC"].positions[0]`
(the centre of mass), so that both dipoles are about the same point. For the radius use the mean distance of the
outermost shell from the centre of mass, `np.linalg.norm(points - origin, axis=1).mean()` with
`points = water_esp["shell_8.0_points"]`. Convert hartree/$e$ to kJ/mol/$e$ with `KJ`.

**5.2.** `neon_esp["line_s"]` is the distance from the nucleus in bohr, `neon_esp["line_V"]` the potential in
hartree/$e$, and `neon_distance` the distance in Å. Select $2 < d < 4$ Å, fit `np.log(V)` against the distance in bohr;
minus the slope is the decay constant in bohr$^{-1}$, to compare with $2\sqrt{2I}$.
""", label="Hint: what to do"),
hint(r"""
```python
# 5.1 (a), (b)
for name in ["SC", "MBIS"]:
    distance, rms_error = shell_errors(water_esp, water_models[name])
    for lo, hi in ((3, 6.5), (6.5, 13)):
        mask = (distance >= lo) & (distance <= hi)
        slopes = [np.polyfit(np.log(distance[mask]), np.log(rms_error[mask, L]), 1)[0] for L in range(LMAX + 1)]
        print(name, f"{lo}-{hi} Å", np.round(slopes, 2))

# 5.1 (c)
origin = water_models["SC"].positions[0]
dmu = water_models["MBIS"].total(origin, lmax=1).Q[0, 1:4] - water_models["SC"].Q[0, 1:4]
points = water_esp["shell_8.0_points"]
r = np.linalg.norm(points - origin, axis=1).mean()                       # bohr
print("|dmu| =", np.linalg.norm(dmu), " predicted rms:", np.linalg.norm(dmu) / (np.sqrt(3) * r**2) * KJ,
      " L = 4 error:", shell_errors(water_esp, water_models["MBIS"])[1][-1, 4])

# 5.2
in_range = (neon_distance > 2) & (neon_distance < 4)
print(-np.polyfit(neon_esp["line_s"][in_range], np.log(neon_esp["line_V"][in_range]), 1)[0], 2 * np.sqrt(2 * 0.789))
```
""", label="Hint: code"),
hint(r"""
Power laws identify truncation, and the slope tells you which rank was left out: $-(L+2)$ for a model truncated at $L$.
Beyond 6.5 Å the single-centre slopes stay at $-(L+2)$, but the distributed $L = 3$ and $L = 4$ slopes drop to about
$-2$ to $-4$: these curves have reached the potential of the small error in the total dipole, which falls as $d^{-2}$.
Part (c) confirms it: the predicted rms potential of the dipole error and the $L = 4$ error on the outermost shell agree to
within a few per cent. The lesson is general: far away a model is only as good as its lowest non-zero moments, and the
higher ranks cannot make up for an error in them.

For neon the potential follows the density, as Gauss's law says it must. Over 2–4 Å both decay more slowly than
$2\kappa$: that region is not yet asymptotic.
""", label="Analysis (open after you have tried the exercise)"),
md(r"""
### 5.2 On the molecular surface: a number for each model

**What:** the rms and the maximum of $\Delta V_L$ over the isodensity surface $\rho = 10^{-3}$ a.u. for each model and
rank (from the stored keys `iso_verts`, the points, and `iso_V`, the exact potential there). **Why:** the isodensity
surface is roughly where a neighbouring molecule's atoms sit at contact (it lies close to the shell $k = 1.2$),
so it is the most demanding place where a model is used.
"""),
code(r"""
def surface_table(esp, models):
    # rms and maximum |Delta V_L| over the 1e-3 isodensity surface, for every model in the dictionary `models`
    print(f"   rms of the exact V on the surface: {rms(esp['iso_V']) * KJ:.1f} kJ/mol/e")
    print(f"   {'model':8s}" + "".join(f"{'L = ' + str(L):>14s}" for L in range(LMAX + 1)) + "    (rms / max, kJ/mol/e)")
    for name, model in models.items():
        e = errors(model, esp["iso_verts"], esp["iso_V"])
        print(f"   {name:8s}" + "".join(f"{rms(e)[L]:7.1f} /{np.abs(e[:, L]).max():5.0f}" for L in range(LMAX + 1)))

print("water, isodensity surface 1e-3 a.u.:")
surface_table(water_esp, water_models)
"""),
md(r"""
**Analysis.**

* On the molecular surface the distributed models are converged by $L = 2$–$3$, at about 8 kJ/mol/$e$ rms (8 % of the
  potential). That floor is penetration: it does not move with $L$.
* The single-centre model is still improving at $L = 4$ (9 kJ/mol/$e$). For a molecule as compact as water it is not
  much worse on the surface, but it needs two more ranks: single-centre $L = 4$ is about as good as distributed
  $L = 2$.
* The shell plots of Section 5.1 show how fast this changes with distance: from the shell $k = 1.4$ to $k = 2.5$
  (1.9 to 3.4 Å) the $L = 4$ error of the distributed models falls by a factor of about 250, because the penetration
  error decays exponentially.

> **Exercise 5.3.** Which rank of the MBIS model reproduces the surface potential of water as well as the single-centre
> model does at $L = 4$? What does that mean for the number of parameters in each model?
"""),
code(r"""
# Your turn (Exercise 5.3)
"""),
hint(r"""
**What to do.** Read the table above: find the smallest $L$ at which the rms error of MBIS is at or below that of SC at
$L = 4$. Then count the parameters: a model with moments up to rank $L$ has $(L+1)^2$ numbers per site; the
single-centre model has one site, the distributed model one per atom (`water_models["MBIS"].nsite`).
""", label="Hint: what to do"),
hint(r"""
Counting parameters is a fair way to compare models. For water, a distributed rank-2 model costs about as much as a
single-centre rank-4 model and is slightly better on the surface. The real advantage of the distributed model is that its
remaining error close in is penetration, which does not grow with rank. For formamide the distributed charges alone
already do better than the single-centre model at any rank.
""", label="Analysis (open after you have tried the exercise)"),
md(r"""
## 6. Formamide: where the single-centre expansion fails

**What:** the same maps, shell plots and surface statistics for formamide, which is larger and less compact. Its data
and models are read into `formamide_esp` and `formamide_models`, in the same form as those of water. **Why:** the distance
from the centre of mass to the outermost atoms is larger, and so is the region where the single-centre expansion
cannot converge.
"""),
code(r"""
formamide_esp = esp_data(FORMAMIDE)
formamide_models = {name: load_model(FORMAMIDE, name) for name in MODELS}
plane_maps(formamide_esp, formamide_models)
SHELL_PLOT_MOLECULES["formamide"] = (formamide_esp, formamide_models)     # for the shell plots of Section 5.1
shell_plots({"formamide": (formamide_esp, formamide_models)})
print("formamide, isodensity surface 1e-3 a.u.:")
surface_table(formamide_esp, formamide_models)
"""),
md(r"""
**Analysis.**

* For formamide the single-centre model is poor on the molecular surface at every rank: its rms error stalls at
  about 36 kJ/mol/$e$, and the *maximum* error gets **worse** from $L = 1$ to $L = 3$. This is the asymptotic series
  at work: near the molecule, adding ranks can make things worse.
* The distributed models reach about 9 kJ/mol/$e$ at $L = 3$–4, the same penetration floor as for water.
* On the shells, the single-centre curves bunch together inside about 3 Å and follow their power laws only beyond
  4–5 Å. The single-centre $L = 4$ error on the shell $k = 2.5$ (3.6 Å) is as large as the distributed $L = 4$ error on
  the shell $k = 1.7$ (2.4 Å), and it falls off much more slowly. The distributed curves for $L \ge 2$ merge into one
  steep (penetration) line inside about 2.5 Å, as for water.
* Far out, the distributed $L = 3$ and 4 curves level off on the dipole-error line at about $10^{-3}$ kJ/mol/$e$, ten
  times higher than for water because the total dipole of the grid-integrated atomic moments is ten times less accurate
  (Section 5.1).

So for molecules of any size the distributed expansion is the one to use at the distances where molecules interact,
and what it misses there is penetration, the source of the residual energy of Section 4.

> **Exercise 6.1 (harder).** The single-centre expansion of formamide is about the centre of mass. Move it to the
> carbon atom and recompute the surface table. Try the oxygen atom and the centroid of the nuclei too. Does any origin
> rescue the single-centre model? Why not?
"""),
code(r"""
# Your turn (Exercise 6.1)
"""),
hint(r"""
**What to do.** Re-expand the single-centre moments about a new origin (Notebook 1 showed how the moments change when the
origin moves), then compute the rms error on the molecular surface as before.

**Useful objects.** `formamide_models["SC"].total(origin, lmax=LMAX)` returns the single-centre model re-expanded about
the point `origin` (bohr). `formamide_esp["coordinates"]` holds the nuclei, in the order C, O, N, H, H, H, so
`formamide_esp["coordinates"][0]` is the carbon and `formamide_esp["coordinates"].mean(axis=0)` the centroid.
`surface_table(esp, models)` accepts any dictionary of models, so you can give it several origins at once.
""", label="Hint: what to do"),
hint(r"""
```python
nuclei = formamide_esp["coordinates"]
surface_table(formamide_esp, {"SC (COM)": formamide_models["SC"],
                              "SC (C)": formamide_models["SC"].total(nuclei[0], lmax=LMAX)})
```
""", label="Hint: code"),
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
DV_MAX = 20.0              # colour range of the errors, kJ/mol/e (errors beyond it are saturated)
SURFACE_MODELS = ["SC"] + DISTRIBUTED   # models whose errors are drawn, one panel each, after the exact potential
SURFACE_L = LMAX           # rank of the models on the surface

def iso_surface(esp, level=ISO_LEVEL):
    # vertices (bohr), triangles and exact V (hartree/e) of a stored isodensity surface
    tag = f"iso_{level:.0e}"
    if f"{tag}_verts" not in esp:
        raise KeyError(f"no stored surface at {level:.0e}; stored: {list(esp.get('iso_levels', [1e-3]))}")
    return esp[f"{tag}_verts"], esp[f"{tag}_faces"], esp[f"{tag}_V"]

def show_surfaces(esp, models, title, level=ISO_LEVEL, viewer=VIEWER, dv_max=DV_MAX, names=SURFACE_MODELS, L=SURFACE_L):
    # exact V on the surface, then Delta V = V_model - V_exact for each model in `names`, at rank L
    verts, faces, V = iso_surface(esp, level)
    geom = geometry_from_arrays(esp["numbers"], esp["coordinates"])     # the molecule drawn inside the surface
    panels = [{"values": V * KJ, "title": "exact V", "cmax": 150.0, "unit": "kJ/mol/e"}]
    for name in names:
        dV = (multipole_potential(models[name], verts, lmax=L) - V) * KJ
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

show_surfaces(water_esp, water_models, "water")
"""),
code(r"""
show_surfaces(formamide_esp, formamide_models, "formamide")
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
**What to do.** For 7.1, draw the surfaces again at another density level and compare the printed rms errors and the
colours. For 7.2, compute the MBIS error at a few low ranks on the formamide surface and draw one panel per rank.

**Useful objects.** `show_surfaces(esp, models, title, level=...)` draws the surfaces at any stored level (or change
`ISO_LEVEL` in the first cell of this section). `iso_surface(formamide_esp, 1e-3)` returns the vertices (bohr), the
triangles and the exact potential of a stored surface. `multipole_potential(model, points, lmax=L)` is the potential of
a model truncated at rank $L$ (hartree/$e$). `plotly_surface_figure(verts, faces, panels, geom=...)` draws a list of
panels, each a dictionary with the values on the vertices, a title and a colour limit `cmax`.

Other levels (compute mode, full environment): `dens = hd.load_density(ROOT / "data/precomputed" / f"{FORMAMIDE}.fchk")`
with `from dmtools import horton_driver as hd`; the function `isodensity_surface` in `scripts/esp_data.py` gives the
vertices and triangles, and `dens.esp_at(verts)` the exact potential (about 20 ms a point).
""", label="Hint: what to do"),
hint(r"""
```python
# 7.1
show_surfaces(water_esp, water_models, "water", level=1e-2)
show_surfaces(water_esp, water_models, "water", level=1e-4)

# 7.2
verts, faces, V = iso_surface(formamide_esp, 1e-3)
model = formamide_models["MBIS"]
panels = [{"values": (multipole_potential(model, verts, lmax=L) - V) * KJ, "title": f"MBIS, L = {L}", "cmax": 30,
           "unit": "kJ/mol/e"} for L in (0, 1, 2)]
geom = geometry_from_arrays(formamide_esp["numbers"], formamide_esp["coordinates"])
plotly_surface_figure(verts, faces, panels, geom=geom).show()
```
""", label="Hint: code"),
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
* Far away every model converges, with errors falling as $d^{-(L+2)}$.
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

def penetration_table(stem, esp, names=DISTRIBUTED):
    # rms error on the 1e-3 surface of each model, with and without the penetration term, for every rank
    points, V = esp["iso_verts"], esp["iso_V"]
    print(f"{stem}: rms error on the molecular surface, kJ/mol/e")
    print(f"   {'':22s}" + "".join(f"{'L = ' + str(L):>8s}" for L in range(LMAX + 1)))
    for name in names:
        model = load_model(stem, name)
        e = errors(model, points, V)
        V_pen = penetration_potential(spherical_atoms(model), model.positions, points) * KJ    # kJ/mol/e
        print(f"   {name + ' multipoles':22s}" + "".join(f"{x:8.2f}" for x in rms(e)))
        print(f"   {name + ' + penetration':22s}" + "".join(f"{x:8.2f}" for x in rms(e + V_pen[:, None])))

penetration_table(WATER, water_esp)
penetration_table(FORMAMIDE, formamide_esp)

neon_mbis = load_model(NEON, "MBIS")             # only MBIS is stored for neon
neon_V_pen = penetration_potential(spherical_atoms(neon_mbis), neon_mbis.positions, neon_esp["line_points"])
fig, ax = plt.subplots(figsize=(5.5, 3.6))
ax.semilogy(neon_distance[within_4A], neon_esp["line_V"][within_4A] * KJ, "k", label="exact $V$")
ax.semilogy(neon_distance[within_4A], neon_V_pen[within_4A] * KJ, "C3--", label="MBIS penetration term")
ax.set(xlabel="distance from the nucleus / Å", ylabel="kJ/mol/e", title="Ne")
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

for stem, esp in ((WATER, water_esp), (FORMAMIDE, formamide_esp)):
    points, V = esp["iso_verts"], esp["iso_V"]
    print(f"{stem}: best scale s (rms error at that s, kJ/mol/e)")
    for name in DISTRIBUTED:
        model = load_model(stem, name)
        e = errors(model, points, V)
        row = []
        for L in range(LMAX + 1):
            # rms error on the surface with the pro-atoms scaled by s, as a function of s
            surface_rms = lambda s: rms(e[:, L] + penetration_potential(spherical_atoms(model, s), model.positions,
                                                                        points) * KJ)
            best = minimize_scalar(surface_rms, bounds=(0.7, 1.4), method="bounded")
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
**What to do.** For 10.1, add the two partitionings to the dictionary `MODELS` (name → file tag and colour), then make
the table of the first cell of this section for all four. For 10.2, repeat the scale fit of the previous cell, but with
the points and the exact potential of the shell $k = 1.4$ in place of those of the molecular surface.

**Useful objects.** `penetration_table(stem, esp, names=...)` takes the list of models to tabulate.
`water_esp["shell_1.4_points"]` and `water_esp["shell_1.4_V"]` are the points and the exact potential on the shell
$k = 1.4$. `minimize_scalar(function, bounds=(0.7, 1.4), method="bounded")` finds the best scale; `.x` is the scale and
`.fun` the rms error there.
""", label="Hint: what to do"),
hint(r"""
```python
# 10.1
MODELS["ISA"] = ("isa", "tab:green"); MODELS["GISA"] = ("gisa", "tab:cyan")
penetration_table(WATER, water_esp, names=["MBIS", "L-ISA", "ISA", "GISA"])

# 10.2: as in the previous cell, with
points, V = water_esp["shell_1.4_points"], water_esp["shell_1.4_V"]
```
""", label="Hint: code"),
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
solution("4.1", r"""
```python
I = {"water": 0.463, "formamide": 0.371, "neon": 0.789}       # ionisation energies, hartree
for (dimer, model_name), U in multipole_energies.items():
    scan = SAPT[dimer]
    f, R = np.asarray(scan["R_factor"]), np.asarray(scan["R_com_bohr"])
    residual = np.asarray(scan["elst1"]) * KJ - U[:, 4]
    in_range = (f >= 1) & (f <= 1.5)
    decay = -np.polyfit(R[in_range], np.log(np.abs(residual[in_range])), 1)[0]
    print(dimer, model_name, round(decay, 2), round(2 * np.sqrt(2 * I[dimer]), 2))
```
Decay constants (bohr$^{-1}$): water 1.81 (MBIS) and 1.81 (L-ISA), formamide 1.65 and 1.66, neon 2.29, against
$2\sqrt{2I}$ = 1.92, 1.72 and 2.51. They are close to, and a little below, the density decay rates. Notebook 3,
Section 7 shows how the neon value depends on the basis set.
"""),
solution("5.1", r"""
```python
for name in ["SC", "MBIS", "L-ISA"]:
    distance, rms_error = shell_errors(water_esp, water_models[name])
    for lo, hi in ((3, 6.5), (6.5, 13)):
        mask = (distance >= lo) & (distance <= hi)
        print(name, f"{lo}-{hi} Å",
              np.round([np.polyfit(np.log(distance[mask]), np.log(rms_error[mask, L]), 1)[0] for L in range(LMAX + 1)], 2))

origin = water_models["SC"].positions[0]                                  # the centre of mass, bohr
r = np.linalg.norm(water_esp["shell_8.0_points"] - origin, axis=1).mean()  # radius of the outermost shell, bohr
for name in DISTRIBUTED:
    dmu = water_models[name].total(origin, lmax=1).Q[0, 1:4] - water_models["SC"].Q[0, 1:4]
    print(name, "|dmu| =", np.linalg.norm(dmu), " predicted:", np.linalg.norm(dmu) / (np.sqrt(3) * r**2) * KJ,
          " L = 4 error:", shell_errors(water_esp, water_models[name])[1][-1, 4])
```
**(a)** Between 3 and 6.5 Å the slopes for $L = 0 \dots 4$ are $-1.9, -2.8, -3.7, -4.6, -5.6$ (single centre),
$-1.9, -2.8, -3.8, -4.7, -5.7$ (MBIS) and $-1.9, -2.8, -3.7, -4.9, -6.5$ (L-ISA): close to $-(L+2)$, a few per cent
smaller because the distance is measured from the nearest nucleus rather than from the centre of the expansion.

**(b)** Beyond 6.5 Å the single-centre slopes move closer still to $-(L+2)$ ($-1.9 \dots -5.8$), and so do the
distributed ones for $L \le 2$. At $L = 3$ and $L = 4$ the distributed slopes collapse: $-3.6$ and $-2.1$ (MBIS),
$-4.0$ and $-2.3$ (L-ISA). The $L = 4$ curve has joined a line of slope $-2$.

**(c)** For water $|\delta\mu| = 3.3\times10^{-5}$ a.u. (MBIS) and $1.5\times10^{-5}$ (L-ISA). On the outermost shell
($r \approx 23$ bohr from the centre of mass) the predicted rms potential of this dipole is $9.4\times10^{-5}$ and
$4.3\times10^{-5}$ kJ/mol/$e$; the $L = 4$ errors are $9.4\times10^{-5}$ and $4.4\times10^{-5}$. The far-field floor is
the potential of the error in the total dipole, nothing else. For formamide $|\delta\mu| = 3.5\times10^{-4}$ (MBIS) and
$2.1\times10^{-4}$ (L-ISA), and the floor is ten times higher. The single-centre model has no such floor: its moments
come from the analytic integrals of Psi4, not from a numerical grid.
"""),
solution("5.2", r"""
```python
in_range = (neon_distance > 2) & (neon_distance < 4)
decay = -np.polyfit(neon_esp["line_s"][in_range], np.log(neon_esp["line_V"][in_range]), 1)[0]
print(decay, 2 * np.sqrt(2 * 0.789))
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
nuclei = formamide_esp["coordinates"]            # nuclei (bohr): C, O, N, H, H, H
sc = formamide_models["SC"]
surface_table(formamide_esp, {"SC (COM)": sc,
                              "SC (C)": sc.total(nuclei[0], lmax=LMAX),
                              "SC (O)": sc.total(nuclei[1], lmax=LMAX),
                              "SC (cen)": sc.total(nuclei.mean(axis=0), lmax=LMAX)})
```
About the carbon the rank-4 error is *larger*: 48.9 kJ/mol/$e$ rms, against 36.1 about the centre of mass. About the
oxygen it diverges: 236 at $L = 4$, getting worse with every rank. The best simple choice is the centroid of the nuclei
(`formamide_esp["coordinates"].mean(axis=0)`), at 24.6, still nearly three times the 9 kJ/mol/$e$ of the distributed models.
No origin rescues it. Any sphere about a single origin that contains the whole molecule cuts through the region
where the surface lies, so part of the surface is always inside the sphere of divergence. Distributing the expansion
over the atoms is the only way to make every sphere small.
"""),
solution("10.1", r"""
```python
MODELS["ISA"] = ("isa", "tab:green"); MODELS["GISA"] = ("gisa", "tab:cyan")
for stem, esp in ((WATER, water_esp), (FORMAMIDE, formamide_esp)):
    penetration_table(stem, esp, names=["MBIS", "L-ISA", "ISA", "GISA"])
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
for stem, esp in ((WATER, water_esp), (FORMAMIDE, formamide_esp)):
    points, V = esp["shell_1.4_points"], esp["shell_1.4_V"]
    for name in DISTRIBUTED:
        model = load_model(stem, name)
        e = errors(model, points, V)
        surface_rms = lambda s: rms(e[:, 4] + penetration_potential(spherical_atoms(model, s), model.positions,
                                                                    points) * KJ)
        best = minimize_scalar(surface_rms, bounds=(0.7, 1.4), method="bounded")
        print(stem, name, round(best.x, 3), round(best.fun, 2))
```
On the $k = 1.4$ shell the best scales at $L = 4$ are 0.95 (MBIS) and 1.00 (L-ISA) for water, and 0.97 and 1.00 for
formamide. On the molecular surface they were 0.975 and 1.02, and 0.985 and 1.01. So the fitted value depends on where
the potential is sampled, by a few per cent: a fitted parameter is a property of the atoms *and* of the fit. Two
things are robust. MBIS always wants its atoms slightly expanded (its Slater exponents are too large; Notebook 5,
Section 9). L-ISA's atoms are within 2 % of the best fit wherever they are tested.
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

write(HERE.parent / "3_computational" / "02_potential_analysis.ipynb", cells)
