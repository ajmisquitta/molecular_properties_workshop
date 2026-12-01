"""ARCHIVED version 1 of the Notebook 2 builder (1 Dec 2026). Build notebooks/archive/02_potential_analysis_v1.ipynb.  Run: python notebooks/_build/build_nb02.py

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
7. Discussion
8. Summary
9. Advanced: adding an explicit penetration term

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
### An exact example: the hydrogen atom

For a hydrogen atom everything can be done by hand. The 1s density is $\rho(r) = e^{-2r}/\pi$ (atomic units). By
Gauss's law, the electrons inside radius $r$ act as a point charge at the nucleus, and those outside contribute a
constant potential. Doing the two integrals gives the potential of the atom (nucleus plus electron)
$$V_{\rm H}(r) = \left(1 + \frac1r\right) e^{-2r} .$$
Now expand it in multipoles. The atom is neutral, so $Q_{00} = 0$, and it is spherical, so every higher moment
vanishes too. **The multipole expansion of $V_{\rm H}$ is zero at every rank**, but $V_{\rm H}$ is not zero. All of it
is penetration: it is the potential of the part of the electron cloud that lies beyond the point $r$, and it decays as
$e^{-2r}$, like the density itself.

The same argument holds for any atom in a molecule. Its spherical part produces the potential of its net charge,
$q_a/r$, plus a positive, exponentially decaying term from the charge beyond $r$. Its non-spherical parts add the
higher multipoles and their own penetration terms. Consequences:

* the multipole expansion of the potential can be exact only *outside* the charge distribution, and a molecular density
  has no outside;
* the electrostatic energy of two molecules, $E^{(1)}_{\rm elst} = \sum_b Z_b V_A(\mathbf R_b) - \int \rho_B V_A\,d^3r$,
  therefore differs from any multipole model wherever the densities overlap, and they always overlap a little. The
  difference, the **penetration energy**, decays exponentially with the separation. For two hydrogen atoms the
  multipole energy is zero at every distance, while $E^{(1)}_{\rm elst}$ is not (Notebook 3, Section 7, works it out).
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
**Analysis.** The charge term is zero (a neutral molecule), the dipole term carries almost everything, and the sum up to rank 4
agrees with the exact potential to about $10^{-3}$ kJ/mol/$e$. Along this line (the symmetry axis of water) the
octupole term is larger than the quadrupole term: the component of water's quadrupole along its axis is small. We
will meet this again in Section 4.

**What:** the potential of a hydrogen atom from the formula of Section 1 and by numerical integration of the 1s
density. **Why:** a second check, and a look at the size of a potential that no multipole model contains.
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
**Analysis.** The formula and the numerical integral agree to $3\times10^{-9}$ hartree. On the logarithmic scale $V_{\rm H}$ is close to a
straight line, parallel to the density: both decay as $e^{-2r}$, and the factor $1 + 1/r$ only bends the line near the
nucleus. The size is not small: about 90 kJ/mol per unit charge at 1 Å from the nucleus and about 2 kJ/mol at 2 Å,
which is comparable to a hydrogen-bond energy at the distances where molecules touch. Every multipole model sets all of it
to zero.
"""),
md(r"""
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
**Analysis.**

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
**Analysis.** The potential is positive (the nucleus is incompletely screened, seen from inside the electron cloud) and decays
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
hint(r"""
Power laws identify truncation. The slope tells you which term was left out, and an unexpected slope tells you that
a moment is small (here water's quadrupole along its axis). Exponential decay identifies penetration. For neon the
potential follows the density, as Gauss's law says it must. Over 2–4 Å both decay more slowly than $2\kappa$: that
region is not yet asymptotic.
""", label="Analysis (open after you have tried the exercise)"),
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
**Analysis.**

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
hint(r"""
Counting parameters is a fair way to compare models. For water, a distributed rank-2 model costs about as much as a
single-centre rank-4 model and is slightly better on the surface. The real advantage of the distributed model is that its
remaining error close in is penetration, which does not grow with rank. For formamide the distributed charges alone
already do better than the single-centre model at any rank.
""", label="Analysis (open after you have tried the exercise)"),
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
**Analysis.**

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
hint(r"""
Moving the origin can only move the problem. Any single sphere that encloses all the charge cuts through the region where
the molecular surface lies, so part of the surface is always inside the sphere of divergence. A good origin (the
centroid) helps; a poor one (O) makes the series diverge. Distributing the expansion over the atoms removes the
problem instead of moving it.
""", label="Analysis (open after you have tried the exercise)"),
md(r"""
## 7. Discussion

* **Why multipole models cannot reproduce $E^{(1)}_{\rm elst}$.** The hydrogen atom (Section 1) is the cleanest case:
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
  in a simple form, its penetration potential can be added explicitly. The advanced Section 9 does this with the
  pro-atom densities of MBIS and L-ISA.
"""),
md(r"""
## 8. Summary

* The exact potential of a molecule is the reference against which multipole models can be tested, at any point.
* Far away every model converges, with errors falling as $s^{-(L+2)}$.
* Near the molecule the single-centre expansion converges slowly or not at all, and higher ranks can make it worse.
  The distributed expansion converges at much shorter range, with few ranks.
* Close to and inside the molecular surface no model is exact: the remaining error is **penetration**, which decays
  exponentially with distance and does not depend on the rank.
* MBIS and L-ISA give the same picture for the potential. Notebook 5 asks how to tell them apart.
* The missing penetration can be added explicitly from the atoms' own densities (Section 9).

**Next:** Notebook 3 (interaction energies and the penetration energy).
"""),
]

# =============================================================================
cells += [md(r"""
## 9. Advanced: adding an explicit penetration term

**The idea.** Write the potential of each atom as its multipole potential *plus* the penetration potential of its
spherical density. For a spherical cloud of $N_a$ electrons with radial density $\rho_a(r)$, Gauss's law gives the
exact potential of nucleus plus cloud as
$$V_a(r) = \frac{q_a}{r} + \underbrace{\frac{N_a - n_a(r)}{r} - \int_r^\infty 4\pi r'\rho_a(r')\,dr'}_{V^{\rm pen}_a(r)\;>\;0},
\qquad n_a(r) = \int_0^r 4\pi r'^2 \rho_a(r')\,dr' ,$$
where $q_a = Z_a - N_a$ and $n_a(r)$ is the number of electrons within $r$. The first term is the charge of the multipole
model; the second is what it misses. For a hydrogen atom $V^{\rm pen} = (1 + 1/r)e^{-2r}$, the formula of Section 1.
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
    for name in ("MBIS", "L-ISA"):
        m = load_model(stem, name)
        e = errors(m, P, V)
        Vp = penetration_potential(spherical_atoms(m), m.positions, P) * KJ
        print(f"   {name + ' multipoles':22s}" + "".join(f"{x:8.2f}" for x in rms(e)))
        print(f"   {name + ' + penetration':22s}" + "".join(f"{x:8.2f}" for x in rms(e + Vp[:, None])))

penetration_table(WATER, water)
penetration_table(FORMAMIDE, form)

m_ne = load_model(NEON, "MBIS")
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
    for name in ("MBIS", "L-ISA"):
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

> **Exercise 9.1.** Add ISA and GISA to the first table (their stored models are `*_isa.json` and `*_gisa.json`; add
> them to `MODELS`). Which does best with the penetration term, and which worst? Find the best scale for GISA at
> $L = 4$. What does it tell you about Gaussian pro-atoms?

> **Exercise 9.2.** The fitted scale factors differ between MBIS and L-ISA and between the molecules. Try the same
> fit on the van der Waals shell $k = 1.4$ instead of the molecular surface. Is the best scale a property of the
> atoms, or of the points chosen for the fit?
"""),
code(r"""
# Your turn (Exercises 9.1-9.2)
"""),
hint(r"""
For 9.1: `MODELS["ISA"] = ("isa", "C2"); MODELS["GISA"] = ("gisa", "C0")`, and loop over the four names in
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
solution("9.1", r"""
```python
MODELS["ISA"] = ("isa", "C2"); MODELS["GISA"] = ("gisa", "C0")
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
solution("9.2", r"""
```python
for stem, d in ((WATER, water), (FORMAMIDE, form)):
    P, V = d["shell_1.4_points"], d["shell_1.4_V"]
    for name in ("MBIS", "L-ISA"):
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

write(HERE.parent / "archive" / "02_potential_analysis_v1.ipynb", cells)   # archived builder of version 1 (run from notebooks/_build)
