"""Build notebooks/03_electrostatic_energies_penetration.ipynb.  Run: python notebooks/_build/build_nb03.py"""

from pathlib import Path

from nbtools import code, md, write

HERE = Path(__file__).resolve().parent
cells = []

# =============================================================================
cells += [md(r"""
# Notebook 3: Electrostatic interaction energies and the penetration energy

**Distributed multipole models with Psi4 and horton-part.** Notation: Stone, *The Theory of Intermolecular
Forces*, 2nd ed. Atomic units inside the code; energies shown in kJ/mol (kcal/mol in tables).

In Notebook 1 you computed single-centre and distributed multipoles for monomers. Here you will

1. use them to compute the **electrostatic interaction energy** of two molecules, for any rank;
2. compare with the exact first-order electrostatic energy $E^{(1)}_{\rm elst}$ from **SAPT(DFT)**, along
   radial scans of three dimers: the water dimer, the formamide dimer and the neon dimer;
3. discover where and why the multipole expansion fails, and define the **penetration energy**.

No quantum-chemistry calculation is needed: the SAPT(DFT) reference energies and the monomer moments are
stored in `data/`. (Optional notebook A shows how to compute your own references.)

**Time:** about 2.5 hours.
"""),
code(r"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path.cwd().resolve()
while not (ROOT / "pyproject.toml").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent

from dmtools.geometry import Geometry
from dmtools.interaction import (interaction_by_rank, interaction_by_site_pair, interaction_energy,
                                 point_charge_energy)
from dmtools.io_formats import from_json
from dmtools.moments import SiteMultipoles, point_charge_moments
from dmtools.references import basis_code, load_grac_cache, load_sapt
from dmtools.units import BOHR_TO_ANGSTROM, HARTREE_TO_KCALMOL, HARTREE_TO_KJMOL as KJ

# ---- choices you can change ------------------------------------------------
REFERENCE_SOURCE = "stored"      # "stored": data/reference;  "mine": data/reference/mine (optional notebook A)
MOMENTS_SOURCE = "stored"        # "stored": data/precomputed; "mine": data/moments (Notebook 1)
BASIS = "aug-cc-pvdz"
LMAX = 4
METHODS = ["mbis", "lisa", "isa", "gisa"]
# ------------------------------------------------------------------------------

CODE = basis_code(BASIS)
REF_DIR = ROOT / ("data/reference" if REFERENCE_SOURCE == "stored" else "data/reference/mine")
MOM_DIR = ROOT / ("data/precomputed" if MOMENTS_SOURCE == "stored" else "data/moments")
SYSTEMS = {
    "water":     {"sapt": "sapt_water_dimer",     "A": "h2o_A_s22_2",       "B": "h2o_B_s22_2",       "label": "(H$_2$O)$_2$ (S22-2)"},
    "formamide": {"sapt": "sapt_formamide_dimer", "A": "formamide_A_s22_4", "B": "formamide_B_s22_4", "label": "(HCONH$_2$)$_2$ (S22-4)"},
    "neon":      {"sapt": "sapt_neon_dimer",      "A": "ne",                "B": "ne",                "label": "Ne$_2$"},
}
print(f"references: {REF_DIR.relative_to(ROOT)}   moments: {MOM_DIR.relative_to(ROOT)}   basis: {BASIS}")
"""),
code(r"""
def load_system(name):
    # Load the SAPT(DFT) scan and the monomer models for one dimer, and check they belong together.
    s = dict(SYSTEMS[name])
    s["sapt"] = load_sapt(REF_DIR / f"{s['sapt']}_{CODE}.json")
    meta = s["sapt"]["meta"]
    s["models"] = {}
    for kind in ["total"] + METHODS:
        fa, fb = MOM_DIR / f"{s['A']}_{CODE}_{kind}.json", MOM_DIR / f"{s['B']}_{CODE}_{kind}.json"
        if fa.exists() and fb.exists():
            s["models"][kind] = (from_json(fa), from_json(fb))
    # provenance checks: same monomer geometries, basis and GRAC shifts as the SAPT reference
    assert Path(meta["monomer_xyz"]["A"]).stem == s["A"] and Path(meta["monomer_xyz"]["B"]).stem == s["B"]
    assert meta["basis"].lower() == BASIS.lower()
    tA, tB = s["models"]["total"]
    for t, key in ((tA, "A"), (tB, "B")):
        if abs(t.meta["grac_shift"] - meta["grac_shift"][key]) > 1e-6:
            print(f"WARNING ({name}): GRAC shift of monomer {key} differs from the SAPT reference")
    s["R"] = s["sapt"]["R_com_bohr"]                  # COM-COM distance (bohr)
    s["f"] = s["sapt"]["R_factor"]                    # R / R_eq (S22x5 definition)
    s["E1"] = s["sapt"]["elst1"]                      # SAPT(DFT) E(1)elst (hartree)
    return s

def scan_energy(s, kind, lmax=LMAX, truncation="per_site", L=None):
    # Multipole electrostatic energy (hartree) at every scan point: B is translated exactly as in the SAPT run.
    A, B = s["models"][kind]
    return np.array([interaction_energy(A, B.translate(sh), lmax=lmax, truncation=truncation, L=L)
                     for sh in s["sapt"]["shift_bohr"]])

data = {name: load_system(name) for name in SYSTEMS}
for name, s in data.items():
    m = s["sapt"]["meta"]
    print(f"{name:9s}: {len(s['f'])} points, R_com {s['R'].min() * BOHR_TO_ANGSTROM:.2f}-{s['R'].max() * BOHR_TO_ANGSTROM:.2f} A; "
          f"SAPT(DFT) {m['functional']}/{m['basis']}, Psi4 {m['psi4_version']}; models: {', '.join(s['models'])}")
""")]

# =============================================================================
cells += [md(r"""
## 1. Theory

**The exact first-order electrostatic energy.** Two molecules with *unperturbed* total charge densities
$\rho_A$ and $\rho_B$ (nuclei and electrons) interact through

$$E^{(1)}_{\rm elst} = \iint \frac{\rho_A(\mathbf r_1)\,\rho_B(\mathbf r_2)}{|\mathbf r_1-\mathbf r_2|}\, d^3r_1\,d^3r_2
= \int \rho_A(\mathbf r)\, V_B(\mathbf r)\, d^3r .$$

This is the first-order term of symmetry-adapted perturbation theory (SAPT): in SAPT(DFT) it is computed
exactly from Kohn–Sham monomer densities (the GRAC-corrected PBE0 densities of Notebook 1).

**The multipole expansion** (Stone, ch. 3). If the two charge distributions do not overlap, the same energy
is a sum over the multipoles of $A$ and $B$:

$$U_{\rm elst} = \sum_{l_1\kappa_1}\sum_{l_2\kappa_2} Q^A_{l_1\kappa_1}\, T^{AB}_{l_1\kappa_1,l_2\kappa_2}(\mathbf R)\, Q^B_{l_2\kappa_2},
\qquad \mathbf R = \mathbf R_B - \mathbf R_A,$$

$$T^{AB}_{l_1\kappa_1,l_2\kappa_2}(\mathbf R) = \frac{(-1)^{l_1}}{(2l_1-1)!!\,(2l_2-1)!!}\;
R_{l_1\kappa_1}(\nabla)\,R_{l_2\kappa_2}(\nabla)\,\frac1R ,$$

where $R_{l\kappa}(\nabla)$ is the solid harmonic with $x,y,z$ replaced by $\partial_X,\partial_Y,\partial_Z$
(this follows from Hobson's theorem). Every term with ranks $(l_1, l_2)$ falls off as $R^{-(l_1+l_2+1)}$. Familiar special cases:

$$U_{qq} = \frac{q_Aq_B}{R},\qquad U_{q\mu} = -\frac{q_A\,\boldsymbol\mu_B\cdot\mathbf R}{R^3},\qquad
U_{\mu\mu} = \frac{\boldsymbol\mu_A\cdot\boldsymbol\mu_B - 3(\boldsymbol\mu_A\cdot\hat{\mathbf R})(\boldsymbol\mu_B\cdot\hat{\mathbf R})}{R^3}.$$

For **distributed** multipoles the same formula is applied to every pair of sites $a\in A$, $b\in B$, with
$\mathbf R = \mathbf R_b - \mathbf R_a$, and summed.

**Truncation.** We keep all terms with $l_1 \le L$ and $l_2 \le L$ ("per site", the default, $L = 4$). An
alternative keeps all terms with $l_1 + l_2 \le L$, that is, all terms up to $R^{-(L+1)}$. `dmtools` offers both.

**Penetration.** The expansion is valid only if the charge distributions do not overlap. Real molecules
have exponential density tails, so they *always* overlap a little. We define the **penetration energy** as
what the multipole model misses:

$$E_{\rm pen}(R) = E^{(1)}_{\rm elst}(R) - U_{\rm elst}^{\rm mult}(R).$$
""")]

# =============================================================================
cells += [md(r"""
## 2. First, test the machinery on point charges

For point charges the exact energy is a simple Coulomb sum, so we can watch the multipole expansion
converge. Two neutral "molecules" of four charges each, 8 bohr apart:
"""),
code(r"""
rng = np.random.default_rng(1)
qA = rng.normal(size=4); qA -= qA.mean(); pA = rng.normal(size=(4, 3)) * 0.7
qB = rng.normal(size=4); qB -= qB.mean(); pB = rng.normal(size=(4, 3)) * 0.7 + [0.0, 0.0, 8.0]
exact = point_charge_energy(qA, pA, qB, pB)
print(f"exact Coulomb energy: {exact:.10f} E_h")
print(" L   U_mult (single centre)   error")
for L in range(0, 9):
    A = SiteMultipoles(["A"], [[0, 0, 0]], point_charge_moments(qA, pA, [0, 0, 0], L)[None, :], L)
    B = SiteMultipoles(["B"], [[0, 0, 8.0]], point_charge_moments(qB, pB, [0, 0, 8.0], L)[None, :], L)
    U = interaction_energy(A, B)
    print(f"{L:2d}   {U:+.10f}         {U - exact:+.2e}")
"""),
md(r"""
The error falls by roughly the same factor with each rank: the expansion converges geometrically, with ratio
of order $(r_A + r_B)/R$, where $r_A$ and $r_B$ are the radii of spheres enclosing each charge distribution.

> **Exercise 2.1.** Move molecule B closer (try $z = 3$). What happens to the convergence? Why?
""")]

# =============================================================================
cells += [md(r"""
## 3. The reference: SAPT(DFT) electrostatic energies

The stored scans translate monomer B rigidly away from A, along the shortest intermolecular contact (the
hydrogen bond for water and formamide), the convention of the S22×5 database. $f = R/R_{\rm eq}$ scales that
contact distance; $f = 1$ is the S22 equilibrium geometry. We plot against the centre-of-mass distance $R$.
"""),
code(r"""
fig, ax = plt.subplots(figsize=(7, 4))
for name, s in data.items():
    ax.plot(s["R"] * BOHR_TO_ANGSTROM, s["E1"] * KJ, "o-", ms=4, label=s["label"])
ax.axhline(0, color="k", lw=0.6)
ax.set(xlabel="centre-of-mass distance R / Å", ylabel=r"$E^{(1)}_{\rm elst}$ / kJ mol$^{-1}$",
       title="SAPT(DFT) first-order electrostatic energy", ylim=(-130, 5))
ax.legend(); plt.show()
for name, s in data.items():
    i = int(np.argmin(np.abs(s["f"] - 1.0)))
    print(f"{name:9s}  R_eq(COM) = {s['R'][i] * BOHR_TO_ANGSTROM:.3f} A   E1elst(R_eq) = {s['E1'][i] * KJ:9.3f} kJ/mol"
          f" = {s['E1'][i] * HARTREE_TO_KCALMOL:8.3f} kcal/mol")
"""),
md(r"""
Note the neon dimer: its electrostatic energy is small but **not zero**, and it is attractive. Keep that
in mind: every multipole moment of a neon atom is zero.
""")]

# =============================================================================
cells += [md(r"""
## 4. Long range: everything agrees

Far apart, the multipole expansion must reproduce $E^{(1)}_{\rm elst}$. For two polar molecules the leading
term is dipole–dipole, $\propto R^{-3}$.
"""),
code(r"""
s = data["water"]
U_sc = scan_energy(s, "total")
U_dm = scan_energy(s, "mbis")
fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.loglog(s["R"] * BOHR_TO_ANGSTROM, -s["E1"] * KJ, "ko", label="SAPT(DFT) $E^{(1)}_{\\rm elst}$")
ax.loglog(s["R"] * BOHR_TO_ANGSTROM, -U_sc * KJ, "s--", mfc="none", label="single-centre, L = 4")
ax.loglog(s["R"] * BOHR_TO_ANGSTROM, -U_dm * KJ, "^-", mfc="none", label="distributed (MBIS), L = 4")
Rg = np.array([4.0, 6.0])
ax.loglog(Rg, 8.0 * (Rg / 4.0) ** -3, "k:", label="slope -3")
ax.set(xlabel="R / Å", ylabel=r"$-E$ / kJ mol$^{-1}$", title="water dimer"); ax.legend(fontsize=8); plt.show()

i = int(np.argmin(np.abs(s["f"] - 2.0)))
A, B = s["models"]["mbis"]
Er = interaction_by_rank(A, B.translate(s["sapt"]["shift_bohr"][i])) * KJ
print(f"distributed (MBIS) energy at f = 2.0 by total rank l1 + l2 (kJ/mol):")
for n in range(2 * LMAX + 1):
    print(f"  l1 + l2 = {n}:  {sum(Er[l1, n - l1] for l1 in range(LMAX + 1) if 0 <= n - l1 <= LMAX):+9.4f}")
print(f"  sum: {Er.sum():+.4f}    SAPT: {s['E1'][i] * KJ:+.4f}")
"""),
md(r"""
> **Exercise 4.1.** For the distributed model the largest contribution at long range is $l_1+l_2 = 0$, the
> interaction of the *atomic charges*. For the single-centre model, both molecules are neutral, so it is
> $l_1 + l_2 = 2$ (dipole–dipole). Both add up to the same total. Explain how.
""")]

# =============================================================================
cells += [md(r"""
## 5. The main comparison

Now the whole scan, for each dimer: SAPT(DFT) against single-centre (SC) models of increasing rank and
distributed (DM) models.
"""),
code(r"""
fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
for col, name in enumerate(["water", "formamide"]):
    s = data[name]
    x = s["f"]
    ax, axe = axes[0, col], axes[1, col]
    ax.plot(x, s["E1"] * KJ, "k-", lw=2.5, label="SAPT(DFT)")
    for L, ls in zip([2, 4], [":", "--"]):
        U = scan_energy(s, "total", lmax=L)
        ax.plot(x, U * KJ, "C0" + ls, label=f"SC, L={L}")
        axe.plot(x, (U - s["E1"]) * KJ, "C0" + ls, label=f"SC, L={L}")
    for L, ls in zip([0, 2, 4], [":", "-.", "-"]):
        U = scan_energy(s, "mbis", lmax=L)
        ax.plot(x, U * KJ, "C3" + ls, label=f"DM (MBIS), L={L}")
        axe.plot(x, (U - s["E1"]) * KJ, "C3" + ls, label=f"DM (MBIS), L={L}")
    ax.set(title=s["label"], ylabel=r"$E$ / kJ mol$^{-1}$", ylim=(1.3 * s["E1"].min() * KJ, 5))
    axe.axhline(0, color="k", lw=0.6)
    axe.set(xlabel=r"$f = R/R_{\rm eq}$", ylabel=r"$U_{\rm mult} - E^{(1)}_{\rm elst}$ / kJ mol$^{-1}$")
    axe.set_ylim(-0.5 * abs(s["E1"].min()) * KJ, 0.5 * abs(s["E1"].min()) * KJ)
axes[0, 0].legend(fontsize=8); plt.tight_layout(); plt.show()
"""),
code(r"""
print("Energies at the S22 equilibrium geometry (f = 1), kJ/mol")
head = f"{'model':22s}" + "".join(f"{n:>13s}" for n in ("water", "formamide"))
print(head)
rows = [("SAPT(DFT) E1elst", None, None)] + [(f"SC, L={L}", "total", L) for L in (1, 2, 4)] + \
       [(f"DM {m.upper()}, L={L}", m, L) for m in METHODS for L in (0, 4)]
for label, kind, L in rows:
    line = f"{label:22s}"
    for name in ("water", "formamide"):
        s = data[name]
        i = int(np.argmin(np.abs(s["f"] - 1.0)))
        if kind is None:
            e = s["E1"][i]
        elif kind in s["models"]:
            A, B = s["models"][kind]
            e = interaction_energy(A, B.translate(s["sapt"]["shift_bohr"][i]), lmax=L)
        else:
            e = np.nan
        line += f"{e * KJ:13.3f}"
    print(line)
"""),
md(r"""
> **Exercise 5.1.** At $f = 1$, which is better: the single-centre model with $L = 4$, or the distributed
> model with only atomic charges ($L = 0$)? Is the answer the same for water and formamide? Why does the
> single-centre model do so much worse for formamide?
>
> **Exercise 5.2.** How much do the four partitioning methods differ at $L = 4$? And at $L = 0$? What does that
> tell you about where the method dependence of the atomic moments ends up?
""")]

# =============================================================================
cells += [md(r"""
### Convergence with rank at fixed separation

At a fixed geometry, add ranks one at a time. A convergent series settles down; a divergent (asymptotic)
one first improves and then gets worse.
"""),
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=False)
for ax, name in zip(axes, ["water", "formamide"]):
    s = data[name]
    for fval, c in zip([0.9, 1.0, 1.2, 1.5], ["C3", "C1", "C2", "C0"]):
        i = int(np.argmin(np.abs(s["f"] - fval)))
        sh = s["sapt"]["shift_bohr"][i]
        sc = [interaction_energy(s["models"]["total"][0], s["models"]["total"][1].translate(sh), lmax=L) for L in range(LMAX + 1)]
        dm = [interaction_energy(s["models"]["mbis"][0], s["models"]["mbis"][1].translate(sh), lmax=L) for L in range(LMAX + 1)]
        ax.plot(range(LMAX + 1), (np.array(sc) - s["E1"][i]) / abs(s["E1"][i]), c + "s--", mfc="none", label=f"SC, f={fval}")
        ax.plot(range(LMAX + 1), (np.array(dm) - s["E1"][i]) / abs(s["E1"][i]), c + "o-", label=f"DM, f={fval}")
    ax.axhline(0, color="k", lw=0.6)
    ax.set(xlabel="rank L", ylabel=r"$(U_L - E^{(1)}_{\rm elst})/|E^{(1)}_{\rm elst}|$", title=s["label"], ylim=(-1.0, 1.0))
axes[1].legend(fontsize=7, ncol=2); plt.tight_layout(); plt.show()
"""),
md(r"""
The distributed model converges quickly with rank, but **not to zero error** at short range: it converges to
the wrong answer. The remaining difference is not a truncation error that more ranks could fix. It is the
penetration energy.

**Which atom pairs matter?** For the water dimer at equilibrium, the distributed energy split into site pairs:
"""),
code(r"""
s = data["water"]
i = int(np.argmin(np.abs(s["f"] - 1.0)))
A, B = s["models"]["mbis"]
P = interaction_by_site_pair(A, B.translate(s["sapt"]["shift_bohr"][i])) * KJ
print("MBIS, L = 4, kJ/mol      " + "".join(f"{'B:' + b:>10s}" for b in B.labels))
for a, row in zip(A.labels, P):
    print(f"{'A:' + a:24s} " + "".join(f"{v:10.3f}" for v in row))
print(f"sum = {P.sum():.3f} kJ/mol")
""")]

# =============================================================================
cells += [md(r"""
## 6. The penetration energy

$E_{\rm pen} = E^{(1)}_{\rm elst} - U^{\rm DM}_{L=4}$. Plot it on a logarithmic scale against $R$.
"""),
code(r"""
grac = load_grac_cache(ROOT / "data/reference/grac_shifts.json")
def ionisation_potential(molecule):
    for k, v in grac.items():
        if v["molecule"] == molecule and v["basis"].lower() == BASIS.lower():
            return v["IP"]
    return np.nan

fig, ax = plt.subplots(figsize=(7.5, 4.5))
fits = {}
for name, s, kind in [("water", data["water"], "mbis"), ("formamide", data["formamide"], "mbis"), ("neon", data["neon"], "mbis")]:
    Epen = s["E1"] - scan_energy(s, kind)
    R = s["R"]
    ok = (s["f"] >= 1.0) & (s["f"] <= 1.75) & (np.abs(Epen) > 1e-7)
    slope, icpt = np.polyfit(R[ok], np.log(np.abs(Epen[ok])), 1)
    fits[name] = -slope
    line = ax.semilogy(R * BOHR_TO_ANGSTROM, np.abs(Epen) * KJ, "o", label=f"{s['label']}")[0]
    ax.semilogy(R[ok] * BOHR_TO_ANGSTROM, np.exp(icpt + slope * R[ok]) * KJ, "-", color=line.get_color(), lw=1)
ax.set(xlabel="R / Å", ylabel=r"$|E_{\rm pen}|$ / kJ mol$^{-1}$", title=r"penetration energy $E^{(1)}_{\rm elst} - U^{\rm DM}_{L=4}$")
ax.legend(); plt.show()

for name in fits:
    s = data[name]
    I = ionisation_potential(s["A"])
    i = int(np.argmin(np.abs(s["f"] - 1.0)))
    Epen = (s["E1"] - scan_energy(s, "mbis"))[i]
    print(f"{name:9s}: E_pen(R_eq) = {Epen * KJ:8.3f} kJ/mol ({100 * Epen / s['E1'][i]:5.1f}% of E1elst);"
          f"  fitted decay beta = {fits[name]:.2f} bohr^-1;  density decay 2*sqrt(2I) = {2 * np.sqrt(2 * I):.2f} bohr^-1")
"""),
md(r"""
What the numbers say:

* **Sign.** $E_{\rm pen}$ is *negative*: the true electrostatic interaction is **more attractive** than the
  multipole model predicts.
* **Range.** It decays exponentially, roughly like the overlap of the two electron densities, which decay as
  $e^{-2\sqrt{2I}\,r}$. No power series in $1/R$ can represent an exponential, which is why no finite (or
  infinite) multipole expansion captures it. The fitted decay constants $\beta$ are somewhat *smaller* than
  $2\sqrt{2I}$: an overlap of two exponential tails carries a polynomial prefactor ($\sim(1 + aR + \dots)e^{-aR}$),
  which flattens the apparent slope, and a Gaussian basis set does not reproduce the true asymptotic tail.
* **Noise floor.** Beyond about 5 Å the points level off. For water and neon this is numerical noise (around
  $10^{-4}$ kJ/mol). For formamide the floor is higher: the neglected ranks $l > 4$, and the small difference
  between SAPT's dimer-basis monomer densities and our monomer-basis ones, both start to matter there.
* **Size.** At equilibrium it is a sizeable fraction of $E^{(1)}_{\rm elst}$ for the hydrogen-bonded dimers.
* **Neon.** Every multipole of a neon atom vanishes, so $U_{\rm mult} = 0$ at every rank and *all* of
  $E^{(1)}_{\rm elst}$ is penetration.

**Physical picture (Gauss's law).** Outside a spherical charge distribution, the field is that of a point
charge at its centre. A neon atom is neutral, so from outside its potential is zero. A nucleus of the other
atom that *enters* the electron cloud is no longer outside all of the electrons. It sees part of its
partner's nuclear charge unscreened, and is attracted. The same happens, bond by bond, in water and formamide.

> **Exercise 6.1.** Compare $E_{\rm pen}$ for the four partitioning methods at $f = 0.9$ and $f = 1.2$.
> Is the penetration energy a property of the molecules, or of the model? (Hint: at long range all methods
> agree; at short range they cannot all be "right".)
>
> **Exercise 6.2.** Show that for two spherical, neutral atoms, each with an electron density that is a single
> exponential, $E^{(1)}_{\rm elst}$ is negative at all separations.
>
> **Exercise 6.3.** Repeat the fit of $\beta$ with `BASIS = "aug-cc-pvtz"` (when the stored aug-cc-pVTZ data are
> available). Does $\beta$ move towards $2\sqrt{2I}$? Why might the basis set matter most for neon?
""")]

# =============================================================================
cells += [md(r"""
## 7. Summary
"""),
code(r"""
s = data["water"]
fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
x = s["f"]
U4 = scan_energy(s, "mbis"); Usc = scan_energy(s, "total")
ax = axes[0, 0]
ax.plot(x, s["E1"] * KJ, "k-", lw=2.5, label="SAPT(DFT)"); ax.plot(x, Usc * KJ, "C0--", label="SC, L=4")
ax.plot(x, U4 * KJ, "C3-", label="DM (MBIS), L=4"); ax.set(title="(a) energies", ylabel="kJ/mol"); ax.legend()
ax = axes[0, 1]
ax.plot(x, (Usc - s["E1"]) * KJ, "C0--", label="SC, L=4"); ax.plot(x, (U4 - s["E1"]) * KJ, "C3-", label="DM, L=4")
ax.axhline(0, color="k", lw=0.6); ax.set(title=r"(b) $U - E^{(1)}_{\rm elst}$", ylabel="kJ/mol"); ax.legend()
ax = axes[1, 0]
i = int(np.argmin(np.abs(x - 1.0))); sh = s["sapt"]["shift_bohr"][i]
for kind, c in (("total", "C0"), ("mbis", "C3")):
    A, B = s["models"][kind]
    ax.plot(range(LMAX + 1), [interaction_energy(A, B.translate(sh), lmax=L) * KJ for L in range(LMAX + 1)], c + "o-",
            label="SC" if kind == "total" else "DM (MBIS)")
ax.axhline(s["E1"][i] * KJ, color="k", lw=2, label="SAPT(DFT)")
ax.set(title="(c) rank convergence at f = 1", xlabel="L", ylabel="kJ/mol"); ax.legend()
ax = axes[1, 1]
ax.semilogy(s["R"] * BOHR_TO_ANGSTROM, np.abs(s["E1"] - U4) * KJ, "C3o")
ax.set(title=r"(d) $|E_{\rm pen}|$ (MBIS)", xlabel="R / Å", ylabel="kJ/mol")
for a in axes[0]: a.set_xlabel(r"$f = R/R_{\rm eq}$")
plt.suptitle("Water dimer: what multipole models get right and wrong"); plt.tight_layout(); plt.show()
"""),
md(r"""
* **Right:** the long-range electrostatics, including its anisotropy, at very low cost. Distributed multipoles
  converge quickly with rank and remain accurate at much shorter range than single-centre multipoles.
* **Wrong:** the **penetration energy**, an attractive, exponentially decaying contribution that arises because
  real charge distributions overlap. It is invisible to any multipole expansion and is a sizeable fraction of
  the electrostatic energy at equilibrium separations.

Models used in simulations therefore add a *damped* or *charge-penetration* term to the multipole electrostatics
(for example, Slater-type charge densities built from MBIS shell parameters). Induction (from distributed
polarisabilities) and dispersion are the subjects of later tutorials.

### Further exercises

1. Use the other truncation scheme, `truncation="total"` with `L=5`, which keeps every term up to $R^{-6}$.
   How do the conclusions change?
2. Compare the four partitioning methods along the whole formamide scan. Where do they differ most?
3. The S22 directory `data/xyz/s22/` contains 22 dimers. Choose one (e.g. the methane dimer, S22-8), compute
   its monomer moments in Notebook 1 and its SAPT(DFT) scan (see `data/xyz/s22/README.md`), and repeat this
   analysis. Is the methane dimer more like neon or more like water?
4. (Harder) Build a simple penetration model: give each atom a Slater-type electron density with the
   exponent of its outermost MBIS shell and the population that reproduces its charge, compute the overlap
   correction to the charge–charge energy, and compare with $E_{\rm pen}$ for water.
""")]

write(HERE.parent / "03_electrostatic_energies_penetration.ipynb", cells)
