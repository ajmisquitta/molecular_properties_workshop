"""ARCHIVED version 1 (2 Dec 2026). Builds notebooks/archive/07b_workflow_analysis_and_models_v1.ipynb.

Original docstring: Build notebooks/07b_workflow_analysis_and_models.ipynb.  Run: python notebooks/_build/build_nb07b.py

Notebook 7b: the workflow, part 2 -- testing the multipoles on isodensity surfaces, a penetration model from the AIM
density tails, and E(1)elst from SAPT(DFT) (steps 7-10). Reads the work folder written by Notebook 7a.
The code lives in dmtools/workflow.py and dmtools/penetration.py. No exercises.
"""

from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_build"))
from nbtools import code, md, write

HERE = Path(__file__).resolve().parent
cells = []

cells += [md(r"""
# Notebook 7b: A workflow, part 2. Testing the multipoles and building a penetration model

Notebook 7a took one or more molecules from an XYZ file to their total and distributed multipoles (steps 1–6). This
notebook reads its results from the work folder `data/workflow/<system>/` and carries on:

| step | what | why |
|---|---|---|
| 7 | the exact electrostatic potential on isodensity surfaces | a reference against which any model can be tested |
| 8 | the errors of the multipole models on these surfaces | where, and by how much, each model is wrong |
| 9 | a penetration model from the atomic density tails | the part of the potential no multipole model has |
| 10 | $E^{(1)}_{\rm elst}$ from SAPT(DFT), compared with the models | the test that matters for interaction energies |

The ideas behind each step are developed in Notebooks 2 (the potential), 3 (the energy and penetration) and 6
(penetration models from fitted density tails). Here they are put to work, in order, on one system. Run Notebook 7a
first, with the same `SYSTEM`.

**Without Psi4** step 7 runs as usual (the exact potential is computed from the fchk file with `gbasis`), and step 10
uses a stored SAPT(DFT) result if one exists for the same dimer and basis set (the S22 water and formamide dimers).
"""),
md(r"""
## 0. Settings

**What:** the choices of this notebook. **Why:** as in Notebook 7a, change them here and rerun; nothing below needs
to change.

* `SYSTEM`: the work folder written by Notebook 7a.
* `DM_METHODS`: the distributed models to analyse (each must have been computed in Notebook 7a), with a colour for each
  in `STYLE`.
* `SURFACE_LEVELS`: the isodensity surfaces $\rho = $ level (a.u.). $10^{-3}$ is the usual molecular surface;
  $10^{-2}$ lies inside it and $10^{-4}$ outside. `SURFACE_SPACING` (Å) sets how fine the surface is, and
  `MAX_SURFACE_POINTS` how many of its points get an exact potential (a few ms each).
* `RANK`: the rank $L$ of the models drawn in the 3D figures; `DV_MAX`: the colour range of the errors.
* `TAIL_WINDOW`: the densities (a.u.) between which the atomic density tails are fitted (step 9).
* `DIMER_FACTORS`: the dimer geometries of step 10, as multiples $f$ of the closest intermolecular contact of the
  input geometry ($f = 1$; the S22×5 convention).
* `RUN_SAPT`: `"auto"` runs Psi4's SAPT(DFT) if Psi4 is installed and no stored result exists, `True` always runs it,
  `False` only uses stored results.
"""),
code(r"""
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from scipy.spatial import cKDTree

ROOT = Path.cwd().resolve()                          # the repository root (the folder with pyproject.toml)
while not (ROOT / "pyproject.toml").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent

from dmtools import workflow as wf
from dmtools.penetration import penetration_potential, spherical_atoms, tail_fitted_atoms
from dmtools.units import BOHR_TO_ANGSTROM, HARTREE_TO_KJMOL as KJ
from dmtools.viz import plotly_surface_figure

# ---- choices you can change ------------------------------------------------
SYSTEM = "water_dimer"
DM_METHODS = ("mbis", "lisa")                         # distributed models (computed in Notebook 7a)
STYLE = {"total": ("black", "single centre"), "mbis": ("tab:red", "MBIS"), "lisa": ("tab:purple", "L-ISA"),
         "isa": ("tab:green", "ISA"), "gisa": ("tab:cyan", "GISA")}     # colour and label of each model

SURFACE_LEVELS = (1e-3,)          # isodensity levels (a.u.); e.g. (1e-2, 1e-3, 1e-4)
SURFACE_SPACING = 0.25            # angstrom: spacing of the cube grid of the surface
MAX_SURFACE_POINTS = 3000         # at most this many surface points get an exact potential
RANK = 4                          # rank L of the models in the 3D figures
DV_MAX = 20.0                     # colour range of the errors, kJ/mol/e

TAIL_WINDOW = (1e-3, 1e-5)        # density range (a.u.) of the tail fits: (upper, lower)

DIMER_FACTORS = (0.9, 1.0, 1.2, 1.5, 2.0)     # f = 1 is the input geometry
RUN_SAPT = "auto"                 # "auto", True or False
# ------------------------------------------------------------------------------

monomers, manifest = wf.load_manifest(SYSTEM)        # label -> Monomer, and the record written by Notebook 7a
BASIS = manifest["psi4"]["basis"]
print(f"system {SYSTEM}: monomers {', '.join(f'{k} = {m.name}' for k, m in monomers.items())}; basis {BASIS}")
"""),
md(r"""
**The models.** **What:** load, for each monomer, the single-centre model (`"total"`) and the distributed models. The
distributed models are **neutralised**: the tiny excess charge from the integration grid (about $10^{-4}\,e$) is
removed by spreading it over the atoms (Notebook 5, Section 2). **Why:** an excess charge has a potential that falls
off as $1/r$, more slowly than anything else, and would dominate the errors far from the molecule.
"""),
code(r"""
def load_monomer_models(monomer):
    # {"total": single-centre model, method: neutralised distributed model} for one monomer
    stored = wf.load_models(monomer, DM_METHODS)
    missing = [m for m in DM_METHODS if m not in stored]
    if missing:
        raise FileNotFoundError(f"{monomer.name}: no results for {missing}; run Notebook 7a with these methods")
    return {name: (model if name == "total" else model.neutralised()) for name, model in stored.items()}

models = {label: load_monomer_models(monomer) for label, monomer in monomers.items()}   # label -> name -> model
LMAX = min(model.lmax for per_monomer in models.values() for model in per_monomer.values())
print("models:", {label: list(per_monomer) for label, per_monomer in models.items()}, "  highest common rank:", LMAX)
"""),
md(r"""
## 7. The exact potential on isodensity surfaces

**What:** for each monomer and level, the surface $\rho(\mathbf r) = $ level is found by marching cubes on a cube grid
(the density comes from the fchk file), and the exact electrostatic potential of the molecule is computed at its
points:
$$V(\mathbf r) = \sum_a \frac{Z_a}{|\mathbf r - \mathbf R_a|} - \int \frac{\rho(\mathbf r')}{|\mathbf r - \mathbf r'|}\,d^3r' ,$$
with the integral done analytically over the Gaussian basis set: no grid, no multipole expansion. **Why:** this is
the reference for steps 8 and 9. The isodensity surface is a natural place for the test: it follows the shape of the
molecule, and $\rho = 10^{-3}$ a.u. is roughly where the atoms of a neighbouring molecule sit at contact
(Notebook 2, Section 5).

The surfaces are written to `surface_<level>.npz` in each monomer's folder and read back on later runs.
"""),
code(r"""
surfaces = {}                                          # label -> {level: surface data}
for label, monomer in monomers.items():
    stored = wf.load_surfaces(monomer)
    missing = [level for level in SURFACE_LEVELS if level not in stored]
    if missing:
        start = time.time()
        stored.update(wf.reference_potential_on_surfaces(monomer, missing, spacing=SURFACE_SPACING,
                                                         max_points=MAX_SURFACE_POINTS))
        print(f"monomer {label}: computed {len(missing)} surface(s) in {time.time() - start:.0f} s")
    surfaces[label] = {level: stored[level] for level in SURFACE_LEVELS}
    for level, s in surfaces[label].items():
        print(f"monomer {label}, rho = {level:g}: {len(s['verts'])} vertices, exact V at {len(s['V'])} of them; "
              f"V from {s['V'].min() * KJ:.0f} to {s['V'].max() * KJ:.0f} kJ/mol/e")
"""),
md(r"""
## 8. The errors of the multipole models on the surfaces

**What:** the error $\Delta V_L = V_L - V$ of each model at the surface points, where $V_L$ is the potential of the
model with all ranks up to $L$ on every site. The table gives its root-mean-square (rms) and its largest absolute
value for every rank, in kJ/mol/$e$: the energy, in kJ/mol, of a probe charge $+e$ placed on the surface (Notebook
2, Section 2). **Why:** a single number for each model and rank, at the distance where molecules touch.

**What to look for.** The single-centre error falls slowly with rank, and for a molecule that is not compact it may
stop falling. The distributed errors fall quickly, then level off at a few kJ/mol/$e$: that floor is the
**penetration** error, which no rank removes (Notebooks 2 and 3). For the water dimer on the $10^{-3}$ surface it is
about 8 kJ/mol/$e$.
"""),
code(r"""
def rms(x, axis=0):
    return np.sqrt(np.mean(np.square(x), axis=axis))

rows = []
for label in monomers:
    for level, s in surfaces[label].items():
        for name, model in models[label].items():
            errors = wf.potential_errors(model, s["points"], s["V"])          # (points, LMAX + 1), kJ/mol/e
            rows.append({"monomer": label, "rho": f"{level:g}", "model": STYLE.get(name, (None, name))[1],
                         **{f"L = {L}": f"{rms(errors)[L]:6.2f} / {np.abs(errors[:, L]).max():5.1f}"
                            for L in range(LMAX + 1)}})
print("rms / max of Delta V_L on the isodensity surfaces, kJ/mol/e")
display(pd.DataFrame(rows).set_index(["monomer", "rho", "model"]))
"""),
md(r"""
**Where are the errors?** **What:** for the first monomer and the first level, the exact potential on the surface, then
the error of each model at rank `RANK`, drawn on the surface with the molecule inside (drag to rotate, scroll to zoom,
hover to read values). Points of the surface without an exact potential (if `MAX_SURFACE_POINTS` is smaller than the
number of vertices) take the value of the nearest point that has one. **Why:** the numbers of the table, placed on
the molecule. The single-centre error changes sign around the molecule; the distributed error has the same sign
everywhere, the signature of penetration.
"""),
code(r"""
def on_all_vertices(surface, values):
    # values known at surface["index"] -> values at every vertex (nearest known point), for drawing
    tree = cKDTree(surface["verts"][surface["index"]])
    return np.asarray(values)[tree.query(surface["verts"])[1]]

def surface_figure(label, level, extra=None, title_suffix=""):
    # exact V, then Delta V of every model at rank RANK (plus optional extra panels), on one surface
    s, monomer = surfaces[label][level], monomers[label]
    panels = [{"values": on_all_vertices(s, s["V"] * KJ), "title": "exact V", "cmax": 150.0, "unit": "kJ/mol/e"}]
    for name, model in models[label].items():
        dV = wf.potential_errors(model, s["points"], s["V"])[:, min(RANK, model.lmax)]
        panels.append({"values": on_all_vertices(s, dV), "title": f"ΔV {STYLE.get(name, (0, name))[1]}, L = {RANK}",
                       "cmax": DV_MAX, "unit": "kJ/mol/e"})
    panels += extra or []
    print(f"monomer {label} ({monomer.name}), rho = {level:g}{title_suffix}")
    plotly_surface_figure(s["verts"], s["faces"], panels, geom=monomer.geometry, height=380).show()

first_label, first_level = next(iter(monomers)), SURFACE_LEVELS[0]
surface_figure(first_label, first_level)
"""),
md(r"""
## 9. A penetration model from the atomic density tails

**The idea** (Notebook 2, Section 10; Notebook 3, Section 10). Every stockholder partitioning gives each atom a
spherical **pro-atom** density $\rho^0_a(r)$, stored with the model. For a spherical cloud of $N_a$ electrons around
a nucleus of charge $Z_a$, Gauss's law gives the potential exactly:
$$V_a(r) = \frac{q_a}{r} + P_a(r), \qquad
P_a(r) = \frac{N_a - n_a(r)}{r} - \int_r^\infty 4\pi r'\rho^0_a(r')\,dr' \;>\; 0 ,$$
where $q_a = Z_a - N_a$ is the atomic charge and $n_a(r)$ the number of electrons within $r$. The first term is the
charge of the multipole model; $P_a$, the **penetration potential**, is what the multipole model misses: the potential
of the electrons *beyond* the point $r$, which do not screen the nucleus there. It decays like the density.

**The model from the tails.** What decides the penetration at the distances where molecules interact is the outer
part of each atom: its density **tail**. Here each tail is described by one exponential,
$\rho^0_a(r) \approx A_a e^{-\zeta_a r}$, fitted to the pro-atom where its density lies inside `TAIL_WINDOW`. The
pro-atom is kept as it is inside the window, and replaced by the exponential beyond its start. One number per atom,
$\zeta_a$, then describes the penetration of that atom. This is model T of Notebook 6, a variant of the Slater-ISA
approach of Van Vleet *et al.* [1]. The same calculation with the full numerical pro-atoms, no fit at all, is shown
alongside as a check.

**What:** the fitted exponents of every atom, with the radial range of the fit, and a plot of the pro-atom densities
of the first monomer with their fitted tails. **Why:** to see what the model is made of, and how well one exponential
describes each tail.
"""),
code(r"""
tail_atoms, tail_fits = {}, {}                       # (label, method) -> spherical atoms, fits
rows = []
for label in monomers:
    for method in DM_METHODS:
        model = models[label][method]
        atoms, fits = tail_fitted_atoms(model, TAIL_WINDOW)
        tail_atoms[label, method], tail_fits[label, method] = atoms, fits
        for site, fit in zip(model.labels, fits):
            rows.append({"monomer": label, "method": method, "site": site, "zeta / bohr^-1": round(fit["zeta"], 3),
                         "fit from r / Å": round(fit["r_range"][0] * BOHR_TO_ANGSTROM, 2),
                         "to r / Å": round(fit["r_range"][1] * BOHR_TO_ANGSTROM, 2), "points": fit["npoints"]})
display(pd.DataFrame(rows).set_index(["monomer", "method", "site"]))

model0 = models[first_label][DM_METHODS[0]]
fig, axes = plt.subplots(1, model0.nsite, figsize=(4.2 * model0.nsite, 3.6), sharey=True, squeeze=False)
for method in DM_METHODS:
    model = models[first_label][method]
    proatoms = model.meta["proatoms"]
    r = np.array(proatoms["r_bohr"])
    for atom, ax in enumerate(axes[0]):
        rho = np.array(proatoms["rho"][atom])
        fit = tail_fits[first_label, method][atom]
        colour = STYLE[method][0]
        ax.semilogy(r * BOHR_TO_ANGSTROM, rho, color=colour, label=f"{STYLE[method][1]} pro-atom")
        ax.semilogy(r * BOHR_TO_ANGSTROM, fit["A"] * np.exp(-fit["zeta"] * r), "--", color=colour, lw=1,
                    label=f"tail fit, ζ = {fit['zeta']:.2f}")
        ax.set(title=f"{monomers[first_label].name}: {model.labels[atom]}", xlabel="r / Å", ylim=(1e-8, 1e3), xlim=(0, 5))
for ax in axes[0]:
    ax.axhspan(TAIL_WINDOW[1], TAIL_WINDOW[0], color="0.9", zorder=0)          # the fit window
    ax.legend(fontsize=7)
axes[0, 0].set_ylabel(r"$\rho^0_a(r)$ / a.u.")
plt.tight_layout(); plt.show()
"""),
md(r"""
**What to look for.** Inside the shaded window the dashed line follows the pro-atom closely; that is all the model
asks of it. MBIS pro-atoms are sums of exponentials, so their tails are fitted exactly, and $\zeta_a$ is MBIS's
outermost exponent. L-ISA pro-atoms are built from Gaussians, and their tails bend, so the fitted exponent depends on
the window (Notebook 6 measures by how much).

**The penetration model on the surface.** **What:** the errors of the distributed models on the surfaces, with the
penetration potential of the tail-fitted atoms, $\sum_a P_a(|\mathbf r - \mathbf R_a|)$, added to the multipole
potential. **Why:** if the floor of step 8 is penetration, this should remove most of it, but only once the multipole
part has converged.
"""),
code(r"""
rows = []
penetration_on_surface = {}                          # (label, level, method) -> P(points), kJ/mol/e
for label in monomers:
    for level, s in surfaces[label].items():
        for method in DM_METHODS:
            model = models[label][method]
            errors = wf.potential_errors(model, s["points"], s["V"])
            pen = penetration_potential(tail_atoms[label, method], model.positions, s["points"]) * KJ
            penetration_on_surface[label, level, method] = pen
            for name, values in ((f"{STYLE[method][1]}", errors), (f"{STYLE[method][1]} + penetration", errors + pen[:, None])):
                rows.append({"monomer": label, "rho": f"{level:g}", "model": name,
                             **{f"L = {L}": round(rms(values)[L], 2) for L in range(LMAX + 1)}})
print("rms of Delta V_L on the isodensity surfaces, kJ/mol/e, without and with the penetration term")
display(pd.DataFrame(rows).set_index(["monomer", "rho", "model"]))

s = surfaces[first_label][first_level]
extra = [{"values": on_all_vertices(s, wf.potential_errors(models[first_label][m], s["points"], s["V"])[:, RANK]
                                     + penetration_on_surface[first_label, first_level, m]),
          "title": f"ΔV {STYLE[m][1]} + pen., L = {RANK}", "cmax": DV_MAX, "unit": "kJ/mol/e"} for m in DM_METHODS]
surface_figure(first_label, first_level, extra, "  (last panels: with the penetration term)")
"""),
md(r"""
**What to look for.** At $L = 0$ the penetration term changes little: the error is still mostly truncation. From
$L = 2$ on it removes most of the floor (for water, from about 8 to about 3 kJ/mol/$e$). What is left is the
penetration of the non-spherical parts of the atoms, which a spherical model cannot describe, and the imperfection of
one exponential per tail.

## 10. The electrostatic interaction energy: SAPT(DFT), multipoles, and multipoles + penetration

**What:** for the dimer A + B at the geometries `DIMER_FACTORS` (B moved rigidly along the closest intermolecular
contact, which is scaled by $f$), three energies:

* $E^{(1)}_{\rm elst}$ from SAPT(DFT), the exact first-order electrostatic energy of the two monomer densities: the
  reference. It is computed with Psi4, from an input written to `data/workflow/<SYSTEM>/sapt/` (which you may edit like
  the inputs of Notebook 7a), or taken from a stored SAPT(DFT) scan of the same dimer if one exists.
* $U_L$, the multipole energy of the single-centre and the distributed models, with rank $L$ on every site
  (Notebook 3).
* $U_L + E_{\rm pen}$, the distributed multipole energy plus the penetration energy of the spherical atoms. For every
  pair of atoms $a \in A$, $b \in B$ this is the exact Coulomb energy of the two spherical atoms minus their
  charge–charge term $q_a q_b / R_{ab}$ (`dmtools.penetration.pair_penetration_energy`); for the tail-fitted atoms of
  step 9, and, as a check, for the numerical pro-atoms.

**Why:** this is the test that matters. A model of the electrostatic interaction should reproduce
$E^{(1)}_{\rm elst}$ at the distances where molecules are found. Multipoles alone miss the penetration energy, which is
attractive and decays exponentially (Notebook 3, Section 7).

SAPT(DFT) needs the GRAC shifts of both monomers; they are read from step 4 of Notebook 7a.
"""),
code(r"""
if len(monomers) != 2:
    raise SystemExit("step 10 needs exactly two monomers (A and B); this system has " + ", ".join(monomers))
label_A, label_B = list(monomers)
A, B = monomers[label_A], monomers[label_B]
shifts = wf.dimer_shifts(A.geometry, B.geometry, DIMER_FACTORS)      # factor -> translation of B (bohr)

# the reference, E1elst: stored if available (unless RUN_SAPT is True), otherwise computed with Psi4
reference = {} if RUN_SAPT is True else wf.stored_sapt_energy(A.geometry, B.geometry, shifts, BASIS)
missing = {f: s for f, s in shifts.items() if f not in reference}
if missing and RUN_SAPT is not False and wf.psi4_executable() is not None:
    grac = {label: json.loads(m.path("psi4_results").read_text())["grac"]["shift"] for label, m in monomers.items()}
    settings = wf.SaptSettings(functional=manifest["psi4"]["functional"], basis=BASIS)
    print(f"running SAPT(DFT) for {len(missing)} geometries ...", flush=True)
    reference.update(wf.run_sapt(wf.WORK_ROOT / SYSTEM / "sapt", A.geometry, B.geometry, missing,
                                 grac[label_A], grac[label_B], settings))
elif missing:
    print(f"no E1elst for f = {sorted(missing)} (no stored result, and Psi4 is not run here)")
source = "stored SAPT(DFT) scan" if RUN_SAPT is not True and not missing else "SAPT(DFT)"
print("E1elst source:", source if reference else "none")

# the models: U_L for every model, and U_L + E_pen for the distributed ones
energies = {}                                         # name -> {factor: energy (kJ/mol)}
for name in models[label_A]:
    model_A, model_B = models[label_A][name], models[label_B][name]
    U = wf.multipole_energies(model_A, model_B, shifts, LMAX)
    energies[f"{STYLE[name][1]}, multipoles"] = {f: u[LMAX] for f, u in U.items()}
    if name in DM_METHODS:
        pen_tail = wf.penetration_energies(tail_atoms[label_A, name], model_A, tail_atoms[label_B, name], model_B,
                                           shifts)
        pen_numerical = wf.penetration_energies(spherical_atoms(model_A), model_A, spherical_atoms(model_B), model_B,
                                                shifts)
        energies[f"{STYLE[name][1]} + pen. (tail fit)"] = {f: U[f][LMAX] + pen_tail[f] for f in shifts}
        energies[f"{STYLE[name][1]} + pen. (numerical)"] = {f: U[f][LMAX] + pen_numerical[f] for f in shifts}

table = pd.DataFrame({"E1elst (SAPT(DFT))": reference, **energies}).T
table.columns = [f"f = {f:g}" for f in table.columns]
print(f"electrostatic energies (kJ/mol), multipoles at L = {LMAX}")
display(table.round(2))
"""),
md(r"""
**What:** the energies against the distance between the centres of mass (top), and the error of each model,
model $-$ $E^{(1)}_{\rm elst}$ (bottom). Solid lines: multipoles alone; dashed: with the tail-fitted penetration term;
dotted: with the numerical pro-atoms. **Why:** to see where each model works.
"""),
code(r"""
R = {f: np.linalg.norm(B.geometry.translate(s).center_of_mass() - A.geometry.center_of_mass()) * BOHR_TO_ANGSTROM
     for f, s in shifts.items()}
factors = sorted(shifts)
x = [R[f] for f in factors]

fig, (ax_energy, ax_error) = plt.subplots(2, 1, figsize=(7.5, 7), sharex=True)
if reference:
    known = [f for f in factors if f in reference]
    ax_energy.plot([R[f] for f in known], [reference[f] for f in known], "ko", ms=6, label="E1elst, SAPT(DFT)")
for name, values in energies.items():
    model_name = name.split(",")[0].split(" + ")[0]
    colour = next((c for c, lab in STYLE.values() if lab == model_name), "grey")
    line = "-" if "multipoles" in name else ("--" if "tail" in name else ":")
    ax_energy.plot(x, [values[f] for f in factors], line, color=colour, marker="." , label=name)
    if reference:
        ax_error.plot([R[f] for f in known], [values[f] - reference[f] for f in known], line, color=colour, marker=".",
                      label=name)
ax_error.axhline(0, color="0.5", lw=0.7)
ax_energy.set(ylabel="energy / kJ mol$^{-1}$", title=f"{A.name} + {B.name}")
ax_error.set(xlabel="distance between the centres of mass / Å", ylabel="model − E1elst / kJ mol$^{-1}$")
ax_energy.legend(fontsize=8); plt.tight_layout(); plt.show()
"""),
md(r"""
**What to look for.** Far apart every model agrees with SAPT(DFT): there the multipole expansion is exact. At
contact the distributed multipoles alone are not attractive enough, by about a quarter of $E^{(1)}_{\rm elst}$ for
the water dimer (8 kJ/mol at $f = 1$): that is the penetration energy. Adding the penetration term of the spherical
atoms recovers most of it, with no parameter fitted to any energy; everything comes from the partitioned density. For
the water dimer at $f = 1$ the MBIS model with penetration is within 0.3 kJ/mol of SAPT(DFT), and L-ISA overshoots by
about 1.5 kJ/mol. For MBIS the tail-fitted and the numerical atoms give the same energies, because MBIS tails are
exponentials; for L-ISA they differ by a few tenths of a kJ/mol at most. The single-centre model is not helped by any
of this: its error at contact is a failure of convergence, not penetration (Notebook 3, Section 6).

## Summary

| step | result | where it is |
|---|---|---|
| 7 | the exact potential on isodensity surfaces | `surface_<level>.npz` in each monomer folder |
| 8 | the errors of the multipole models there | the tables and figures above |
| 9 | tail exponents and a penetration model | `dmtools.penetration.tail_fitted_atoms` |
| 10 | $E^{(1)}_{\rm elst}$ and the model energies | `data/workflow/<SYSTEM>/sapt/` (if run) and the table above |

With Notebook 7a this is the whole path from a structure to a tested electrostatic model. Each step is one or two
calls of `dmtools.workflow`, so the path can be scripted: for a series of molecules, for a scan of geometries, or as
the electrostatic part of a force-field workflow, where the next steps would be the other SAPT components (exchange,
induction, dispersion) and models for each.

## References

<!-- CHECK-REF: written from memory; verify. -->

1. M. J. Van Vleet, A. J. Misquitta, A. J. Stone and J. R. Schmidt, "Beyond Born–Mayer: improved models for
   short-range repulsion in *ab initio* force fields", *J. Chem. Theory Comput.* **12**, 3851 (2016). <!-- CHECK-REF -->
"""),
]

write(HERE / "07b_workflow_analysis_and_models_v1.ipynb", cells)   # archived version 1 (dmtools at commit 783fe46)
