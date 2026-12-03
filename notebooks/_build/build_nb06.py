"""Build notebooks/5_in_progress/06_advanced_penetration_models_and_tail_fits.ipynb.  Run: python notebooks/_build/build_nb06.py

Notebook 6 (advanced): penetration models with analytic atoms. Fitting the tails of the AIM densities, how confident
we can be in the fitted exponents, and what that uncertainty does to the penetration energy. Follows Notebook 2,
Section 9 and Notebook 3, Section 10 (log 017-018).

Conventions as in the other builders: a what/why note before every code cell, "Your turn" cells with collapsed
hints, solutions and references at the end, references tagged <!-- CHECK-REF -->.
"""

from pathlib import Path

from nbtools import code, hint, md, solution, write

HERE = Path(__file__).resolve().parent
cells = []

# =============================================================================
cells += [md(r"""
# Notebook 6 (advanced): Penetration models with fitted atoms. How confident are we in the tails?

Notebook 3 (Section 10) recovered most of the penetration energy without any parameters. It added, for every pair of
atoms, the exact Coulomb energy of their spherical pro-atom densities, taken numerically from the partitioning. Force
fields usually cannot carry numerical densities. They describe each atom by an **analytic** density, most often a
Slater function $e^{-\zeta r}$ (EFP [1, 2], SIBFA [3], AMOEBA [4, 5], MEDFF [6], ISA-based force fields [7]), so that
the penetration energy has a closed form. The exponents are fitted to energies, or, as here, to the atoms' own densities.

The AIM densities are not pure exponentials: their local decay rate wanders with $r$ (Notebook 5, Section 9). A fitted
exponent therefore depends on *where* and *how* the fit is made, and a single number such as "$\zeta_{\rm O} = 2.2$
bohr$^{-1}$" hides that. This notebook asks:

1. How much does a fitted exponent depend on the fit window and on the weights?
2. What is an honest measure of confidence in it?
3. How does that uncertainty carry over to the penetration energy, and does it depend on the form of the model?

We use the L-ISA (set2) atoms of the water and formamide monomers at aug-cc-pVTZ. Their pro-atoms are close to the
spherical averages of the AIM densities. Everything runs from stored data.

**Plan**

1. Set-up
2. The local decay rate: why there is no single exponent
3. Fitting the tails, and what the statistical error does not tell you
4. Two analytic models, and the penetration energy with each
5. Discussion
"""),
md(r"""
## 1. Set-up

**What:** imports, the L-ISA models of the four monomers and the SAPT(DFT) scans of the two dimers. **Why:** the
pro-atom densities are stored with the models (`meta["proatoms"]`: a radial grid in bohr and one density per atom),
and the reference penetration energy is $E^{(1)}_{\rm elst} - U_4$ (Notebook 3).
"""),
code(r"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path.cwd().resolve()
while not (ROOT / "pyproject.toml").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent

from dmtools.interaction import interaction_energy
from dmtools.io_formats import from_json
from dmtools.penetration import SphericalAtom, penetration_energy, penetration_profile, spherical_atoms
from dmtools.references import basis_code, load_sapt, stored_basis
from dmtools.units import BOHR_TO_ANGSTROM, HARTREE_TO_KJMOL as KJ

BASIS = stored_basis(ROOT)
CODE = basis_code(BASIS)
METHOD = "lisa"                                   # try "isa" or "mbis" (Exercise 4.2)
DIMERS = {"water": ("h2o_A_s22_2", "h2o_B_s22_2"), "formamide": ("formamide_A_s22_4", "formamide_B_s22_4")}
WINDOWS = [(1e-2, 1e-4), (1e-3, 1e-5), (1e-4, 1e-6)]  # fit windows: the density between these values (a.u.)
NCORE = {1: 0, 6: 2, 7: 2, 8: 2}                  # core electrons kept at the nucleus in the Slater model

def load_model(stem):
    return from_json(ROOT / "data/precomputed" / f"{stem}_{CODE}_{METHOD}.json").neutralised()

monomer_models = {stem: load_model(stem) for pair in DIMERS.values() for stem in pair}
sapt_scans = {name: load_sapt(ROOT / "data/reference" / f"sapt_{name}_dimer_{CODE}.json") for name in DIMERS}
print("basis:", BASIS, "  method:", METHOD, "  monomers:", list(monomer_models))
"""),
md(r"""
## 2. The local decay rate: why there is no single exponent

**What:** $\ln\rho_a(r)$ and the local decay rate $k(r) = -d\ln\rho_a/dr$ for every atom of water and formamide, with
the three fit windows marked. **Why:** for a Slater function $k$ is a constant. Wherever $k$ varies, a single exponent
can only be a compromise, and the compromise depends on the window.
"""),
code(r"""
def proatom_density(model, atom):
    pr = model.meta["proatoms"]
    return np.array(pr["r_bohr"]), np.array(pr["rho"][atom])

fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
for j, stem in enumerate(["h2o_A_s22_2", "formamide_A_s22_4"]):
    model = monomer_models[stem]
    for atom, label in enumerate(model.labels):
        r, rho = proatom_density(model, atom)
        ok = rho > 1e-9
        axes[0, j].semilogy(r[ok], rho[ok], label=label)
        axes[1, j].plot(r[ok], -np.gradient(np.log(rho), r)[ok], label=label)
    for lo, hi in WINDOWS:
        axes[0, j].axhspan(hi, lo, color="0.85", alpha=0.35, lw=0)
    axes[0, j].set(title=f"{stem}: {METHOD} pro-atoms", ylim=(1e-8, 1e2))
    axes[1, j].set(xlabel="r / bohr", ylim=(0, 6))
axes[0, 0].set_ylabel(r"$\rho_a$ / a.u."); axes[1, 0].set_ylabel(r"$-d\ln\rho_a/dr$ / bohr$^{-1}$")
axes[0, 0].legend(fontsize=8); axes[0, 1].legend(fontsize=8, ncol=2); plt.tight_layout(); plt.show()
"""),
md(r"""
**Analysis.** The shaded bands are the three windows, $10^{-2}$–$10^{-4}$, $10^{-3}$–$10^{-5}$ and $10^{-4}$–$10^{-6}$ a.u.; the region
where molecules in contact overlap lies roughly in the first two. Over these bands the local decay rate of most atoms
is far from constant: that of the formamide carbon falls from about 2.6 to 1.6 bohr$^{-1}$, and those of the
hydrogens drop sharply in the far tail.

## 3. Fitting the tails, and what the statistical error does not tell you

**What:** a least-squares fit of $\ln\rho_a = \ln A - \zeta r$ for every atom in each window, unweighted and weighted by
the number of electrons $4\pi r^2\rho$. The table gives $\zeta$ with its statistical standard error from the fit,
and the spread over windows and weights. **Why:** a fit always returns a number and an error bar. The question is
whether the error bar measures what we need.
"""),
code(r"""
def fit_tail(r, rho, window, weighted=False):
    # zeta, its statistical standard error, and the radial range of the fit
    lo, hi = window
    sel = (rho <= lo) & (rho >= hi)
    w = np.sqrt(4 * np.pi * r[sel]**2 * rho[sel]) if weighted else None
    c, cov = np.polyfit(r[sel], np.log(rho[sel]), 1, w=w, cov=True)
    return -c[0], np.sqrt(cov[0, 0]), r[sel].min(), r[sel].max()

fitted_exponents = {}
for stem in ["h2o_A_s22_2", "formamide_A_s22_4"]:
    model = monomer_models[stem]
    print(f"{stem}: zeta / bohr^-1 (statistical error) for the windows; spread over all six fits")
    for atom, label in enumerate(model.labels):
        r, rho = proatom_density(model, atom)
        fits = [fit_tail(r, rho, w, wt) for wt in (False, True) for w in WINDOWS]
        z = np.array([f[0] for f in fits])
        fitted_exponents[stem, label] = z
        print(f"   {label:3s}" + "".join(f"  {f[0]:5.2f} ({f[1]:.3f})" for f in fits[:3])
              + f"   weighted: " + " ".join(f"{f[0]:5.2f}" for f in fits[3:])
              + f"   spread {z.max() - z.min():4.2f}")
"""),
md(r"""
**Analysis.**

* **The statistical errors are tiny, 0.002–0.08 bohr$^{-1}$, and misleading.** They assume the residuals are random
  noise about a true exponential. Here the residuals are *systematic*: the density is simply not an exponential. A
  narrow error bar on a model of the wrong form says nothing about how well the form fits.
* **The spread over windows and weights is the honest measure.** It is small for the oxygen of water (2.22–2.31) and
  the nitrogen of formamide (1.93–2.03), and large for the carbon of formamide (1.64–2.56) and the hydrogens (up to
  0.8). Notebook 5 found the same: the overlap region is not asymptotic.
* Changing the weights does less than changing the window: *where* the fit is made matters more than how.

So a fitted exponent should be reported with its window, and its uncertainty taken from how much it moves when the
window moves. That is the confidence we carry forward.

> **Exercise 3.1.** Add the asymptotic prefactor of Notebook 5, Section 9: fit $\ln\rho = \ln A + 2\beta\ln r - \zeta r$
> (three parameters, `np.linalg.lstsq`). Does the spread of $\zeta$ over windows shrink? Is $\beta$ close to
> $1/\sqrt{2I} - 1$?
"""),
code(r"""
# Your turn (Exercise 3.1)
"""),
hint(r"""
**What to do.** Take one atom (start with the oxygen of water). For each of the three windows: select the radial points
whose density lies in the window, fit $\ln\rho$ to the three-parameter form by linear least squares (it is linear in
$\ln A$, $2\beta$ and $\zeta$), and print $\zeta$ and $2\beta$. Compare the spread of $\zeta$ over the windows with the
spread of the two-parameter fits in the table above, and $2\beta$ with $2(1/\sqrt{2I} - 1)$ ($I$ = 0.463 hartree for
water).

**Useful objects.**

* `proatom_density(monomer_models[stem], atom)` returns the radial grid `r` (bohr) and the pro-atom density `rho` of atom number `atom` of the
  monomer `stem` (e.g. `"h2o_A_s22_2"`; atom 0 is O). `monomer_models[stem].labels` lists the atoms.
* `WINDOWS` is the list of windows, each a pair (upper, lower) of density values.
* `np.linalg.lstsq(X, y, rcond=None)[0]` solves the least-squares problem $X c \approx y$; build `X` with one column per
  parameter: ones, $\ln r$ and $-r$.
""", label="Hint: what to do"),
hint(r"""
```python
r, rho = proatom_density(monomer_models["h2o_A_s22_2"], 0)                 # the O atom of water
for upper, lower in WINDOWS:
    in_window = (rho <= upper) & (rho >= lower)
    X = np.column_stack([np.ones(in_window.sum()), np.log(r[in_window]), -r[in_window]])
    lnA, two_beta, zeta = np.linalg.lstsq(X, np.log(rho[in_window]), rcond=None)[0]
    print(f"window {upper:.0e}: zeta = {zeta:.3f}, 2 beta = {two_beta:.3f}")
```
""", label="Hint: code"),
hint(r"""
Adding parameters to a model of the wrong form does not increase confidence. Over a narrow window $\ln r$ and $r$ are
nearly collinear, so the prefactor and the exponent trade off against each other. The asymptotic form belongs to the far
tail, where the density is too small to matter for penetration.
""", label="Analysis (open after you have tried the exercise)"),
md(r"""
## 4. Two analytic models, and the penetration energy with each

How much the uncertainty in $\zeta$ matters depends on what the exponent is used for. We compare two ways of building
an analytic atom from a fitted tail.

* **Model S (one Slater cloud).** The usual force-field form: core electrons at the nucleus, and the $N_a^{\rm val}$
  valence electrons in one normalised Slater cloud $N_a^{\rm val}\zeta^3 e^{-\zeta r}/8\pi$, with $\zeta$ from the
  tail fit. The exponent now controls both the tail and the shape of the whole valence cloud.
* **Model T (fitted tail only).** The numerical pro-atom is kept where it is reliable, and only the tail beyond the
  start of the fit window is replaced by the fitted $A e^{-\zeta r}$, joined continuously. The exponent controls only
  the tail.
  This is a variant of the approach of the Slater-ISA force field [7], in which each atom's short-range density is a
  Slater function whose exponent is fitted to the tail of its ISA (BS-ISA) density over a chosen range.

**What:** the penetration energy of both dimers along the scans with each model and each window (unweighted fits),
compared with the parameter-free numerical model of Notebook 3 and with the reference $E^{(1)}_{\rm elst} - U_4$.
**Why:** to see how the confidence in the exponent becomes a confidence in the energy, and how that depends on the
model.
"""),
code(r"""
def slater_atoms(model, window):
    # model S: core at the nucleus, valence electrons in one Slater cloud with the fitted exponent
    out = []
    Z = np.array(model.meta["site_Z"], dtype=float)
    for atom in range(model.nsite):
        r, rho = proatom_density(model, atom)
        zeta = fit_tail(r, rho, window)[0]
        nval = Z[atom] - model.Q[atom, 0] - NCORE[int(Z[atom])]
        rr, P, rn = penetration_profile(r, nval * zeta**3 * np.exp(-zeta * r) / (8 * np.pi), nval)
        out.append(SphericalAtom(Z[atom] - NCORE[int(Z[atom])], model.Q[atom, 0], rr, rn, P))
    return out

def tail_atoms(model, window, dzeta=0.0):
    # model T: the numerical pro-atom with its tail beyond the start of the window replaced by A exp(-zeta r)
    out = []
    Z = np.array(model.meta["site_Z"], dtype=float)
    for atom in range(model.nsite):
        r, rho = proatom_density(model, atom)
        zeta = fit_tail(r, rho, window)[0] + dzeta
        i = int(np.argmax(rho <= window[0]))
        new = rho.copy()
        new[i:] = rho[i] * np.exp(-zeta * (r[i:] - r[i]))
        rr, P, rn = penetration_profile(r, new, Z[atom] - model.Q[atom, 0])
        out.append(SphericalAtom(Z[atom], model.Q[atom, 0], rr, rn, P))
    return out

def penetration_scan(dimer, make_atoms):
    # penetration energy (kJ/mol) of the spherical atoms along the scan of a dimer;
    # make_atoms(model) builds the spherical atoms of one monomer (e.g. slater_atoms or tail_atoms)
    monomer_a, monomer_b = DIMERS[dimer]
    model_a, model_b = monomer_models[monomer_a], monomer_models[monomer_b]
    atoms_a, atoms_b = make_atoms(model_a), make_atoms(model_b)
    return np.array([penetration_energy(atoms_a, model_a.positions, atoms_b, model_b.translate(shift).positions)
                     for shift in sapt_scans[dimer]["shift_bohr"]]) * KJ

def reference_penetration(dimer):
    # the reference: E1elst (SAPT(DFT)) - U_4 (multipoles, rank 4) along the scan, kJ/mol
    monomer_a, monomer_b = DIMERS[dimer]
    model_a, model_b = monomer_models[monomer_a], monomer_models[monomer_b]
    U4 = np.array([interaction_energy(model_a, model_b.translate(shift), lmax=4)
                   for shift in sapt_scans[dimer]["shift_bohr"]])
    return (np.asarray(sapt_scans[dimer]["elst1"]) - U4) * KJ

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
# penetration_energies[dimer][label]: E_pen along the scan (kJ/mol) for the reference, the numerical pro-atoms, and
# models S and T in each window (labels "S 1e-02", "T 1e-02", ...)
penetration_energies = {}
for ax, dimer in zip(axes, DIMERS):
    scan = sapt_scans[dimer]
    R = np.asarray(scan["R_com_bohr"]) * BOHR_TO_ANGSTROM
    shown = np.asarray(scan["R_factor"]) <= 1.75
    energies = penetration_energies[dimer] = {"reference": reference_penetration(dimer),
                                              "numerical": penetration_scan(dimer, spherical_atoms)}
    for window in WINDOWS:
        energies[f"S {window[0]:.0e}"] = penetration_scan(dimer, lambda model, w=window: slater_atoms(model, w))
        energies[f"T {window[0]:.0e}"] = penetration_scan(dimer, lambda model, w=window: tail_atoms(model, w))
    ax.semilogy(R[shown], -energies["reference"][shown], "ko", ms=4, label=r"$-(E^{(1)}_{\rm elst} - U_4)$, SAPT(DFT)")
    ax.semilogy(R[shown], -energies["numerical"][shown], "k-", label="numerical pro-atoms")
    model_S = np.array([energies[f"S {w[0]:.0e}"] for w in WINDOWS])        # one row per window
    model_T = np.array([energies[f"T {w[0]:.0e}"] for w in WINDOWS])
    ax.fill_between(R[shown], -model_S.max(axis=0)[shown], -model_S.min(axis=0)[shown], color="C3", alpha=0.3,
                    label="model S, three windows")
    ax.fill_between(R[shown], -model_T.max(axis=0)[shown], -model_T.min(axis=0)[shown], color="C0", alpha=0.5,
                    label="model T, three windows")
    ax.set(title=f"{dimer} dimer ({METHOD})", xlabel="R (centres of mass) / Å", ylabel=r"$-E_{\rm pen}$ / kJ mol$^{-1}$")
axes[0].legend(fontsize=8); plt.tight_layout(); plt.show()

print("E_pen / kJ/mol at f = 0.9, 1.0, 1.2, 1.5")
for dimer in DIMERS:
    scan_points = [int(np.argmin(np.abs(np.asarray(sapt_scans[dimer]["R_factor"]) - f))) for f in (0.9, 1.0, 1.2, 1.5)]
    for label, E in penetration_energies[dimer].items():
        print(f"   {dimer:9s} {label:12s}" + "".join(f"{E[i]:9.2f}" for i in scan_points))
"""),
md(r"""
**Analysis.**

* **Model S fails, and its uncertainty is huge.** With tail-fitted exponents, one Slater cloud per atom overestimates the
  penetration energy at equilibrium by a factor of 1.5–3.5: water $-14.7$ to $-32.7$ kJ/mol depending on the window,
  against $-9.5$ for the numerical pro-atoms and $-8.1$ for the reference. One exponential holding all the valence
  electrons cannot also match the tail. A tail exponent (about 2.2 bohr$^{-1}$ for O) is smaller than the effective
  exponent of the valence shell, so too many electrons end up far from the nucleus, and the further out the window, the
  worse it gets.
* **Model T is insensitive to the window at contact.** Its penetration energy at equilibrium changes by less than 5 %
  between windows (water $-9.6$ to $-10.0$, formamide $-24.5$ to $-25.7$ kJ/mol) and stays close to the numerical
  model. At long range the band widens ($f = 1.5$: water $-0.25$ to $-0.38$), because there the tail is all that
  overlaps.
* Neither model reaches the reference exactly. The numerical model itself misses the penetration of the non-spherical
  parts of the atoms (Notebook 3, Section 10). The tail fit cannot do better than the spherical atoms it starts from.

**What:** model T with the middle window, and the exponent of every atom moved by $\pm 0.1$ bohr$^{-1}$, a typical
window spread from Section 3. **Why:** to put a number on how an uncertainty in $\zeta$ becomes an uncertainty in the
energy, and how that changes with distance.
"""),
code(r"""
for dimer in DIMERS:
    scan_points = [int(np.argmin(np.abs(np.asarray(sapt_scans[dimer]["R_factor"]) - f)))
                   for f in (0.9, 1.0, 1.2, 1.5, 1.75)]
    central = penetration_scan(dimer, lambda model: tail_atoms(model, WINDOWS[1]))
    smaller_zeta = penetration_scan(dimer, lambda model: tail_atoms(model, WINDOWS[1], -0.1))
    larger_zeta = penetration_scan(dimer, lambda model: tail_atoms(model, WINDOWS[1], +0.1))
    print(f"{dimer}: relative change of E_pen for zeta -0.1 / +0.1 at f = 0.9, 1.0, 1.2, 1.5, 1.75")
    print("   " + "  ".join(f"{100 * (smaller_zeta[i] / central[i] - 1):+5.0f}% / "
                          f"{100 * (larger_zeta[i] / central[i] - 1):+4.0f}%" for i in scan_points))
"""),
md(r"""
**Analysis.** A change of 0.1 bohr$^{-1}$ in every tail exponent changes the penetration energy by about 6–7 % at equilibrium,
12 % at $f = 1.2$, 20 % at $f = 1.5$ and 30 % at $f = 1.75$. The relative uncertainty grows with the separation,
roughly as $R\,\Delta\zeta$, because the overlap of two tails decays as $e^{-\zeta R}$. The window spreads of Section 3
(0.1 for O and N, up to 0.9 for C and H) are therefore significant. A confidence on the exponent becomes a confidence on
the energy that is acceptable at contact and poor at long range, where, fortunately, the penetration energy itself is
small.

> **Exercise 4.1.** Fit the exponents of model S not to the tail but to the penetration energy itself: one common scale
> factor for all valence exponents, chosen to reproduce $E^{(1)}_{\rm elst} - U_4$ of the water dimer at $f = 1$. Use
> it for formamide. Is the fitted model S transferable? This is how many force fields are parametrised.

> **Exercise 4.2.** Set `METHOD = "mbis"` and rerun. MBIS pro-atoms are already sums of Slater functions. Which of the
> fitted exponents are close to MBIS's own outer exponents, and does model T behave differently for MBIS than for
> L-ISA?
"""),
code(r"""
# Your turn (Exercises 4.1-4.2)
"""),
hint(r"""
**What to do.**

* **4.1.** Make a version of model S in which every fitted exponent is multiplied by one common factor $s$. Compute its
  penetration energy for the water dimer at $f = 1$, and find the $s$ that makes it equal to the reference
  $E^{(1)}_{\rm elst} - U_4$ there (minimise the squared difference). Then use the same $s$ for the formamide dimer, and
  compare with formamide's reference along the scan.
* **4.2.** Change `METHOD` in the first cell to `"mbis"` and rerun the notebook. Compare the fitted exponents in the table
  of Section 3 with the exponents of the MBIS pro-atoms themselves, and the band of model T with the numerical model.

**Useful objects.**

* `slater_atoms(model, window)` builds the atoms of model S; copy it and multiply `zeta` by a new argument `scale`.
* `penetration_scan(dimer, make)` returns the penetration energy (kJ/mol) along the scan of `"water"` or `"formamide"`, where
  `make(model)` builds the spherical atoms of one monomer. `reference_penetration(dimer)` is $E^{(1)}_{\rm elst} - U_4$ (kJ/mol).
* `sapt_scans[dimer]["R_factor"]` gives $f$ at each scan point; `np.argmin(np.abs(f - 1.0))` is the index of $f = 1$.
* `scipy.optimize.minimize_scalar(function, bounds=(0.8, 1.4), method="bounded")` finds the best $s$ (`.x`).
* For MBIS, `monomer_models[stem].meta["proatoms"]["mbis_shells"][atom]` lists the shells of atom `atom` as
  [population, exponent] pairs; the last one is the outermost.
""", label="Hint: what to do"),
hint(r"""
```python
from scipy.optimize import minimize_scalar

def slater_atoms_scaled(model, window, scale):
    # model S with every fitted exponent multiplied by scale
    out = []
    Z = np.array(model.meta["site_Z"], dtype=float)
    for atom in range(model.nsite):
        r, rho = proatom_density(model, atom)
        zeta = scale * fit_tail(r, rho, window)[0]
        nval = Z[atom] - model.Q[atom, 0] - NCORE[int(Z[atom])]
        rr, P, rn = penetration_profile(r, nval * zeta**3 * np.exp(-zeta * r) / (8 * np.pi), nval)
        out.append(SphericalAtom(Z[atom] - NCORE[int(Z[atom])], model.Q[atom, 0], rr, rn, P))
    return out

i = int(np.argmin(np.abs(np.asarray(sapt_scans["water"]["R_factor"]) - 1.0)))
target = reference_penetration("water")[i]
squared_error = lambda scale: (penetration_scan("water", lambda model: slater_atoms_scaled(model, WINDOWS[1], scale))[i]
                               - target) ** 2
best_scale = minimize_scalar(squared_error, bounds=(0.8, 1.4), method="bounded").x
print("best scale:", best_scale)
print(penetration_scan("formamide", lambda model: slater_atoms_scaled(model, WINDOWS[1], best_scale)))
print(reference_penetration("formamide"))
```
(Each call of `penetration_scan` takes a few seconds, so the minimisation takes a minute or two.)
""", label="Hint: code"),
hint(r"""
Fitting to energies gives accuracy at the fit points, not transferability. Fitting to densities gives transferability by
construction, but inherits the error of the model's form. MBIS shows a third trap: a perfectly precise fit of a biased
form.
""", label="Analysis (open after you have tried the exercise)"),
md(r"""
## 5. Discussion

* **A fitted exponent is a property of the fit as well as of the atom.** Report it with its window, and judge it by how
  much it moves when the window moves, not by the statistical error of the fit.
* **The confidence in the energy depends on the model, not only on the fit.** When the exponent controls only the tail
  (model T), the uncertainty in it matters little at contact and more at long range, where the tail is all there is.
  When it also controls the shape of the whole atom (model S), the form of the model is the larger error, and fitting
  the tail more carefully cannot repair it.
* **Fitted to tails, or fitted to energies?** Force fields usually fit their penetration parameters to energies
  (Exercise 4.1). This works at the geometries and for the molecules of the fit, but the parameters then absorb the
  error of the model's form and of the truncation rank (Notebook 2, Section 10), and their transferability has to be
  tested. Parameters taken from AIM densities are transferable by construction. They are only as good as the model
  form that uses them, and as the AIM tails themselves (basis set, functional: Notebook 5, Section 9).
* **The simplest useful model** (Notebook 5, Section 8) needs a form that is analytic, accurate at contact, and
  insensitive to the parameters we are least sure of. Model T, a variant of the Slater-ISA approach [7], is one such
  form: it keeps what the partitioning describes well and parametrises only the tail. Here it works well, and the
  window spread gives it an honest error bar.
"""),
]

# =============================================================================
cells += [md(r"""
## Solutions

Numbers are for the stored aug-cc-pVTZ data and L-ISA (set2).
"""),
solution("3.1", r"""
```python
r, rho = proatom_density(monomer_models["h2o_A_s22_2"], 0)                  # O of water
for lo, hi in WINDOWS:
    sel = (rho <= lo) & (rho >= hi)
    X = np.column_stack([np.ones(sel.sum()), np.log(r[sel]), -r[sel]])
    c = np.linalg.lstsq(X, np.log(rho[sel]), rcond=None)[0]
    print(lo, "zeta =", round(c[2], 3), " 2 beta =", round(c[1], 3))
```
The three-parameter fit makes things *worse*. Over the three windows $\zeta$ for O in water becomes 1.83, 2.62 and 2.31
(spread 0.79, against 0.09 without the prefactor), and $2\beta$ comes out as $-1.4$, $+1.6$ and $0.0$, against the
asymptotic $+0.08$. Over a window a few bohr wide, $\ln r$ and $r$ are nearly collinear, so the fit cannot separate
the prefactor from the exponent: the extra parameter absorbs the systematic deviations and makes $\zeta$ unstable. For
the hydrogens and the formamide carbon $\zeta$ even becomes negative in some windows. The asymptotic form applies only
far out (Notebook 5, Section 9), where the density is too small to matter here. Adding parameters to a model of the
wrong form does not increase confidence.
"""),
solution("4.1", r"""
A common scale of 1.105 on the middle-window exponents makes model S reproduce the water reference at $f = 1$
($-8.11$ kJ/mol). For water it is then reasonable elsewhere: $-17.1$, $-1.7$ and $-0.15$ at $f$ = 0.9, 1.2 and 1.5,
against $-15.7$, $-2.1$ and $-0.29$. Transferred to formamide it gives $-19.4$ kJ/mol at $f = 1$ against $-27.9$, and
$-0.54$ against $-1.57$ at $f = 1.5$, about 30 % too small at equilibrium and worse further out. The fitted scale
absorbs the error of the model's form for one system, and that error is different for another. Fitting to energies
gives an accurate model at the fit points, but not necessarily a transferable one.
"""),
solution("4.2", r"""
For MBIS the tail fits return exactly MBIS's outermost exponents, with zero statistical error and zero spread:
2.43 (O), 2.82 and 2.80 (H) for water; 2.09 (C), 2.49 (O), 2.15 (N), 2.96, 2.97, 2.52 (H) for formamide. The MBIS
pro-atoms are pure exponentials in the tail by construction, so model T equals the numerical model, and model S (core
at the nucleus, one valence shell) is within 10 % of it. This is perfect *precision* without *accuracy*.
The exponents are fixed by MBIS's fit to the whole atom, they are larger than the decay rates of the real density
(Notebook 5, Section 9), and the MBIS penetration energy of formamide falls off too fast: $-0.68$ against $-1.57$ kJ/mol
at $f = 1.5$, while L-ISA gives $-1.13$. A narrow confidence interval is reassuring only if the model can represent the
quantity being fitted.
"""),
md(r"""
## References

<!-- CHECK-REF: every entry below was written from memory; verify journal, volume, page and year. -->

1. M. A. Freitag, M. S. Gordon, J. H. Jensen and W. J. Stevens, *J. Chem. Phys.* **112**, 7300 (2000) (EFP: charge
   penetration). <!-- CHECK-REF -->
2. L. V. Slipchenko and M. S. Gordon, *J. Comput. Chem.* **28**, 276 (2007) (electrostatics and damping in EFP). <!-- CHECK-REF -->
3. J.-P. Piquemal, N. Gresh and C. Giessner-Prettre, *J. Phys. Chem. A* **107**, 10353 (2003) (SIBFA). <!-- CHECK-REF -->
4. Q. Wang, J. A. Rackers, C. He, R. Qi, C. Narth, L. Lagardère, N. Gresh, J. W. Ponder, J.-P. Piquemal and P. Ren,
   *J. Chem. Theory Comput.* **11**, 2609 (2015) (a general model for charge penetration). <!-- CHECK-REF -->
5. J. A. Rackers *et al.*, *J. Chem. Theory Comput.* **13**, 2609 (2017) (charge penetration in AMOEBA). <!-- CHECK-REF -->
6. S. Vandenbrande, M. Waroquier, V. Van Speybroeck and T. Verstraelen, *J. Chem. Theory Comput.* **13**, 161 (2017)
   (MEDFF, built on MBIS densities). <!-- CHECK-REF -->
7. M. J. Van Vleet, A. J. Misquitta, A. J. Stone and J. R. Schmidt,
   "Beyond Born–Mayer: improved models for short-range repulsion in *ab initio* force fields",
   *J. Chem. Theory Comput.* **12**, 3851 (2016) (the Slater-ISA force field: Slater-type atoms with exponents from
   the tails of the ISA densities). <!-- CHECK-REF -->
8. A. J. Stone, *J. Phys. Chem. A* **115**, 7017 (2011) (electrostatic damping functions and the penetration energy). <!-- CHECK-REF -->
""")]

write(HERE.parent / "5_in_progress" / "06_advanced_penetration_models_and_tail_fits.ipynb", cells)
