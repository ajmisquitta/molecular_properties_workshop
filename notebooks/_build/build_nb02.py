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
  series. This is **penetration**, and Notebook 3 shows what it does to interaction energies.

**Plan**

1. The exact potential and its multipole expansion
2. The stored data
3. Maps in the plane of the water molecule
4. Along a line: power laws and penetration
5. On the molecular surface: a number for each model
6. Formamide: where the single-centre expansion fails
7. Summary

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
MODELS = {"SC": ("total", "k"), "MBIS": ("mbis", "C3"), "L-ISA": ("lisa", "C4")}   # name: (file tag, colour)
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
The charge term is zero (a neutral molecule), the dipole term carries almost everything, and the sum up to rank 4
agrees with the exact potential to about $10^{-3}$ kJ/mol/$e$. Along this line (the symmetry axis of water) the
octupole term is larger than the quadrupole term: the component of water's quadrupole along its axis is small. We
will meet this again in Section 4.

## 3. Maps in the plane of the water molecule

**What:** the exact potential in the molecular plane, and the error $\Delta V_L = V_L - V$ of the single-centre model at
$L = 1, 2, 4$ and of the MBIS and L-ISA models at $L = 0, 2, 4$. The black line is the isodensity contour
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

def plane_maps(d, mods, panels, vmax=100.0):
    u, nuc = plane_axes(d)
    n = len(u)
    rho = d["plane_rho"].reshape(n, n)
    errs = {name: errors(m, d["plane_points"], d["plane_V"]) for name, m in mods.items()}
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.0), sharex=True, sharey=True, layout="constrained")
    norm = SymLogNorm(linthresh=0.1, vmin=-vmax, vmax=vmax)
    for ax, (name, L) in zip(axes.flat, panels):
        if name == "exact":
            Z, title = d["plane_V"].reshape(n, n) * KJ, "exact $V$"
        else:
            Z, title = errs[name][:, L].reshape(n, n), rf"$\Delta V$, {name}, $L = {L}$"
        im = ax.pcolormesh(u, u, Z.T, norm=norm, cmap="RdBu_r", shading="auto")
        ax.contour(u, u, rho.T, levels=[1e-3], colors="k", linewidths=0.8)
        ax.plot(nuc[:, 0], nuc[:, 1], "kx", ms=5)
        ax.set_title(title, fontsize=10); ax.set_aspect("equal")
    fig.colorbar(im, ax=axes, shrink=0.7, label="kJ/mol per e")
    for ax in axes[-1]:
        ax.set_xlabel("Å")
    plt.show()

plane_maps(water, models, [("exact", None), ("SC", 1), ("SC", 2), ("SC", 4),
                           ("MBIS", 0), ("MBIS", 2), ("MBIS", 4), ("L-ISA", 4)])
"""),
md(r"""
What to look for:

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
md(r"""
## 4. Along a line: power laws and penetration

**What:** $|\Delta V_L|$ against the distance from the oxygen along the line outwards through it, on log–log axes, for
the single-centre and the MBIS model. **Why:** far away, the error of a model truncated at rank $L$ is dominated by the
first neglected term, of rank $L + 1$, so it should fall off as $s^{-(L+2)}$: a straight line of slope $-(L+2)$.
Close in, the error is penetration, which falls off exponentially and does not depend on $L$.
"""),
code(r"""
s = water["line_s"] * BOHR_TO_ANGSTROM
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, name in zip(axes, ["SC", "MBIS"]):
    e = errors(models[name], water["line_points"], water["line_V"])
    for L in range(LMAX + 1):
        ax.loglog(s, np.abs(e[:, L]), color=plt.cm.viridis(L / LMAX), label=f"L = {L}")
    i5 = np.argmin(np.abs(s - 5.0))
    for L in range(LMAX + 1):                       # guide lines of slope -(L+2), drawn through the point at 5 Å
        ax.loglog(s[s > 3], np.abs(e[i5, L]) * (s[s > 3] / s[i5])**(-(L + 2)), ":", color=plt.cm.viridis(L / LMAX), lw=0.8)
    ax.set(title=f"water, outwards through O: {name}", xlabel="distance from O / Å", ylim=(1e-5, 1e3))
    ax.set_xticks([0.3, 0.5, 1, 2, 3, 5, 8], labels=["0.3", "0.5", "1", "2", "3", "5", "8"])
    ax.minorticks_off()
axes[0].set_ylabel(r"$|\Delta V_L|$ / kJ mol$^{-1}$ e$^{-1}$"); axes[1].legend()
plt.tight_layout(); plt.show()
"""),
md(r"""
* Beyond about 3 Å the single-centre errors follow the dotted lines of slope $-(L+2)$, with one exception: for $L = 1$
  the error falls like $s^{-4}$, not $s^{-3}$, because the quadrupole term along this axis is very small (Section 2),
  so the first neglected term that matters is the octupole. Near 7 Å the two terms cancel, hence the dip.
* For MBIS, the curves for $L \ge 1$ merge inside about 2 Å: there the error is penetration, which does not depend
  on $L$. For the single-centre model they do not merge: close in, the series behaves erratically, and a higher rank
  may be better or worse.
* The MBIS curves reach a given accuracy at shorter distances, and they are less regular: several sites contribute,
  with different distances and signs. (The sharp dips are changes of sign.)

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
The potential is positive (the nucleus is incompletely screened, seen from inside the electron cloud) and decays
exponentially, roughly parallel to the density. No multipole model can describe it. (Beyond about 4.5 Å it falls
below $10^{-6}$ kJ/mol/$e$, where the analytic integrals lose their precision, so the plot stops at 4 Å.)

> **Exercise 4.1.** Fit straight lines to $\ln|\Delta V_L|$ against $\ln s$ for the single-centre model between 4 and
> 8 Å. Do the slopes agree with $-(L+2)$? Which one does not, and why?

> **Exercise 4.2.** Fit $\ln V$ of neon against $s$ between 2 and 4 Å. The density far from an atom decays as
> $e^{-2\kappa r}$ with $\kappa = \sqrt{2I}$ (atomic units; $I$ the ionization energy, 0.789 hartree from
> `data/reference/grac_shifts.json`). Does the potential decay at the same rate? (Notebook 5, Section 9 has more on
> density tails.)
"""),
code(r"""
# Your turn (Exercises 4.1-4.2)
"""),
hint(r"""
`np.polyfit(np.log(s[sel]), np.log(np.abs(e[sel, L])), 1)[0]` is the slope. For neon,
`-np.polyfit(neon["line_s"][sel], np.log(neon["line_V"][sel]), 1)[0]` is the decay constant in bohr$^{-1}$.
"""),
md(r"""
## 5. On the molecular surface: a number for each model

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
* On the molecular surface the distributed models are converged by $L = 2$–3, at about 8 kJ/mol/$e$ rms (8 % of the
  potential). That floor is penetration: it does not move with $L$.
* The single-centre model is still improving at $L = 4$ (9 kJ/mol/$e$). For a molecule as compact as water it is not
  much worse on the surface, but it needs two more ranks: single-centre $L = 4$ is about as good as distributed
  $L = 2$, on the surface and on every shell.
* Further out (the shells) the errors of all the models fall steeply: from $k = 1.4$ to 2.5 the $L = 4$ error of MBIS
  falls by a factor of about 250, because the penetration error decays exponentially.

> **Exercise 5.1.** Which rank of the MBIS model reproduces the surface potential of water as well as the single-centre
> model does at $L = 4$? What does that mean for the number of parameters in each model?
"""),
code(r"""
# Your turn (Exercise 5.1)
"""),
md(r"""
## 6. Formamide: where the single-centre expansion fails

**What:** the same maps and surface statistics for formamide, which is larger and less compact. **Why:** the distance
from the centre of mass to the outermost atoms is larger, and so is the region where the single-centre expansion
cannot converge.
"""),
code(r"""
form = esp_data(FORMAMIDE)
fmodels = {name: load_model(FORMAMIDE, name) for name in MODELS}
plane_maps(form, fmodels, [("exact", None), ("SC", 1), ("SC", 2), ("SC", 4),
                           ("MBIS", 0), ("MBIS", 2), ("MBIS", 4), ("L-ISA", 4)])
print("formamide, isodensity surface 1e-3 a.u.:")
surface_table(form, fmodels)
shell_plot(form, fmodels, "formamide: error on the vdW shells")
"""),
md(r"""
* For formamide the single-centre model is poor on the molecular surface at every rank: its rms error stalls at
  about 36 kJ/mol/$e$, and the *maximum* error gets **worse** from $L = 1$ to $L = 3$. This is the asymptotic series
  at work: near the molecule, adding ranks can make things worse (Exercise 3.1).
* The distributed models reach about 9 kJ/mol/$e$ at $L = 3$–4, the same penetration floor as for water.
* On the shells, the single-centre $L = 4$ model at $k = 2.5$ is about as accurate as the distributed $L = 4$ models
  at $k = 1.7$, and its error falls off much more slowly.

So for molecules of any size the distributed expansion is the one to use at the distances where molecules interact.
Notebook 3 asks the same question for interaction energies, where the penetration seen here becomes the
**penetration energy**.

> **Exercise 6.1 (harder).** The single-centre expansion of formamide is about the centre of mass. Move it to the
> carbon atom with `models_sc.total(origin)` (the moments are re-expanded about the new origin; Notebook 1), and
> recompute the surface table. Does any origin rescue the single-centre model? Why not?
"""),
code(r"""
# Your turn (Exercise 6.1)
"""),
hint(r"""
`sc_C = fmodels["SC"].total(fmodels["MBIS"].positions[0], lmax=LMAX)` re-expands the single-centre moments about the
carbon (site 0). Compare `surface_table(form, {"SC (COM)": fmodels["SC"], "SC (C)": sc_C})`; `surface_table` only needs
a dictionary of models.
"""),
md(r"""
## 7. Summary

* The exact potential of a molecule is the reference against which multipole models can be tested, at any point.
* Far away every model converges, with errors falling as $s^{-(L+2)}$.
* Near the molecule the single-centre expansion converges slowly or not at all, and higher ranks can make it worse.
  The distributed expansion converges at much shorter range, with few ranks.
* Close to and inside the molecular surface no model is exact: the remaining error is **penetration**, which decays
  exponentially with distance and does not depend on the rank.
* MBIS and L-ISA give the same picture for the potential. Notebook 5 asks how to tell them apart.

**Next:** Notebook 3 (interaction energies and the penetration energy).
"""),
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
solution("4.1", r"""
```python
e = errors(models["SC"], water["line_points"], water["line_V"])
sel = (s > 4) & (s < 8)
print([round(np.polyfit(np.log(s[sel]), np.log(np.abs(e[sel, L])), 1)[0], 2) for L in range(LMAX + 1)])
```
The slopes are about $-1.96, -6.4, -3.8, -4.9, -6.3$ for $L = 0 \dots 4$, against $-2, -3, -4, -5, -6$. All agree
except $L = 1$. Its error is dominated by the octupole term (the axial quadrupole is small), which on its own would give
$-4$; but near 7 Å the quadrupole and octupole contributions cancel, the error changes sign, and the fit through that dip
is meaningless. Check by fitting over 3–6 Å instead.
"""),
solution("4.2", r"""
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
solution("5.1", r"""
MBIS at $L = 2$ (8.1 kJ/mol/$e$ rms) is a little better than single-centre $L = 4$ (9.2). In numbers of parameters
they are about equal for water: $3 \times 9 = 27$ distributed moments against 25 single-centre moments. For water, the
advantage of the distributed model is not economy on the surface, but that it converges closer in and that its error
there is penetration, which does not grow. For formamide the single-centre model never reaches the distributed charges
alone ($L = 0$: 16 kJ/mol/$e$ with 6 parameters, against 36 for single-centre $L = 4$ with 25).
"""),
solution("6.1", r"""
```python
pos = fmodels["MBIS"].positions                  # C1, O1, N1, H1, H2, H3
surface_table(form, {"SC (COM)": fmodels["SC"],
                     "SC (C)": fmodels["SC"].total(pos[0], lmax=LMAX),
                     "SC (O)": fmodels["SC"].total(pos[1], lmax=LMAX),
                     "SC (cen)": fmodels["SC"].total(pos.mean(axis=0), lmax=LMAX)})
```
About the carbon the rank-4 error is *larger*: 48.9 kJ/mol/$e$ rms, against 36.1 about the centre of mass. About the
oxygen it diverges: 236 at $L = 4$, getting worse with every rank. The best simple choice is the centroid of the nuclei
(`fmodels["MBIS"].positions.mean(0)`), at 24.6, still nearly three times the 9 kJ/mol/$e$ of the distributed models.
No origin rescues it. Any sphere about a single origin that contains the whole molecule cuts through the region
where the surface lies, so part of the surface is always inside the sphere of divergence. Distributing the expansion
over the atoms is the only way to make every sphere small.
"""),
md(r"""
## References

<!-- CHECK-REF: every entry below was written from memory; verify journal, volume, page and year. -->

1. A. J. Stone, *The Theory of Intermolecular Forces*, 2nd ed. (Oxford University Press, 2013), Chapters 2 and 7. <!-- CHECK-REF -->
2. A. J. Stone and M. Alderton, *Mol. Phys.* **56**, 1047 (1985) (distributed multipole analysis; convergence of
   single-centre and distributed expansions). <!-- CHECK-REF -->
3. C. M. Breneman and K. B. Wiberg, *J. Comput. Chem.* **11**, 361 (1990) (CHELPG; van der Waals shells for the
   potential). <!-- CHECK-REF -->
""")]

write(HERE.parent / "02_potential_analysis.ipynb", cells)
