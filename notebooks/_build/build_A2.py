"""Build notebooks/2_aim_introduction/A2_stockholder_kl.ipynb.  Run: python notebooks/_build/build_A2.py

Conventions: every code cell is preceded by a short "what and why" note and followed by an **Analysis** cell;
exercises ("Your turn") have three collapsed blocks (Hint: what to do, Hint: code, Analysis); worked solutions
are at the end, in exercise order. References carry an invisible <!-- CHECK-REF --> tag.
"""

from pathlib import Path

from nbtools import code, hint, md, solution, write

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "2_aim_introduction" / "A2_stockholder_kl.ipynb"
ANALYSIS = "Analysis (open after you have tried the exercise)"
cells = []

# =============================================================================
cells += [md(r"""
# A2: The KL divergence and stockholder partitioning

**Course:** Multipoles and Distributed Multipoles · **Author:** A. J. Misquitta, QMUL CEPQT

---

## Overview

Distributed multipoles need atoms, and a molecule's electron density does not come divided into atoms. This notebook
shows how the Kullback–Leibler (KL) divergence of notebook A1 leads to the **stockholder** (Hirshfeld) way of dividing
it, and how the stockholder idea grew into the **iterated stockholder atoms** (ISA) used for distributed multipoles in
the computational notebooks. Everything is done in 1D, where every density and weight can be plotted.

| Section | Topic |
|---:|:---|
| 1 | The atoms-in-molecules partitioning problem; a 1D "molecule" |
| 2 | Minimising the KL divergence gives the stockholder partition |
| 3 | The Hirshfeld partition at work |
| 4 | Other ways to divide the density, and what stays the same |
| 5 | From Hirshfeld to Hirshfeld-I and ISA |
| 6 | Why the KL divergence? |
| 7 | Summary and explorer |

**How to use this notebook.** Run the cells in order. After each result there is a short **Analysis**. Cells marked
**Your turn** ask you to write code; below each one are a hint in words, a hint in code, and an analysis to open after
you have tried. Worked solutions are at the end.

### Key papers

| Reference | Contribution |
|:---|:---|
| F. L. Hirshfeld, *Theor. Chim. Acta* **44**, 129 (1977) <!-- CHECK-REF --> | the stockholder partitioning |
| R. F. Nalewajski & R. G. Parr, *PNAS* **97**, 8879 (2000) <!-- CHECK-REF --> | stockholder atoms from information theory |
| P. W. Ayers, *Theor. Chem. Acc.* **115**, 370 (2006) <!-- CHECK-REF --> | information theory, the shape function and the Hirshfeld atom |
| P. Bultinck *et al.*, *J. Chem. Phys.* **126**, 144111 (2007) <!-- CHECK-REF --> | Hirshfeld-I (iterated charges) |
| T. C. Lillestolen & R. J. Wheatley, *Chem. Commun.* 5909 (2008) <!-- CHECK-REF --> | iterated stockholder atoms (ISA) |
| A. J. Misquitta, A. J. Stone & F. Fazeli, *J. Chem. Theory Comput.* **10**, 5405 (2014) <!-- CHECK-REF --> | basis-space ISA (BS-ISA) |
"""),
md(r"""
### Set-up

**What:** imports, the grid `x_grid` (4000 points on $[-6, 6]$), a colour per atom, and two helpers:
`gaussian_density(x, centre, width, electrons)` (a Gaussian holding `electrons` electrons) and `kl_divergence(p, q, x)`
from notebook A1. **Why:** our model atoms are Gaussians, and the KL divergence is the quantity the stockholder
partition minimises.
"""),
code(r"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.integrate import trapezoid

x_grid = np.linspace(-6, 6, 4000)
DENSITY_FLOOR = 1e-300          # smallest density allowed inside a logarithm or a division

COLOUR_A, COLOUR_B, COLOUR_MOLECULE, COLOUR_GREY = '#1f77b4', '#d62728', '#2ca02c', '#7f7f7f'
plt.rcParams.update({'font.size': 12, 'figure.dpi': 100})


def gaussian_density(x, centre, width, electrons=1.0):
    '''Gaussian density centred at `centre` with standard deviation `width`, integrating to `electrons`.'''
    return electrons * np.exp(-0.5 * ((x - centre) / width)**2) / (width * np.sqrt(2 * np.pi))


def kl_divergence(p, q, x):
    '''KL divergence  integral p ln(p/q)  and its integrand (p and q need not be normalised).'''
    p, q = np.maximum(p, DENSITY_FLOOR), np.maximum(q, DENSITY_FLOOR)
    local = p * np.log(p / q)
    return trapezoid(local, x), local


def electrons_in(density, x=x_grid):
    '''Number of electrons in a density on the grid.'''
    return trapezoid(density, x)
"""),
]

# =============================================================================
cells += [md(r"""
## 1. The atoms-in-molecules partitioning problem

Any atoms-in-molecules (AIM) scheme writes the molecular density as a sum of atomic densities,

$$\rho_\text{mol}(x) = \sum_a \rho_a(x).$$

This decomposition is **not unique**: infinitely many sets $\{\rho_a\}$ add up to the same $\rho_\text{mol}$. A good
partition should be

1. **non-negative**, $\rho_a(x) \ge 0$ everywhere;
2. **complete**, $\sum_a \rho_a = \rho_\text{mol}$ at every point;
3. **smooth**, with no artificial sharp boundaries;
4. **founded on a principle**, not on an arbitrary choice.

We will see that minimising a KL divergence gives all four.

### A 1D two-atom "molecule"

| | atom A | atom B |
|:---|:---|:---|
| centre | $-1.5$ | $+1.5$ |
| pro-atom width | 1.0 | 0.8 |
| pro-atom electrons (= nuclear charge $Z$) | 2 | 3 |

The **pro-atoms** $\rho_a^0$ are the free, neutral atoms (here Gaussians). Their sum is the **pro-molecule**
$\rho_\text{pro} = \sum_a \rho_a^0$. A real molecule differs from its pro-molecule because bonding moves electrons. We
model that by moving 0.4 electrons from everywhere into a **bond charge**, a Gaussian of width 0.6 centred at
$x = 0.5$ (towards B, the atom with the larger nuclear charge):

$$\rho_\text{mol} = \Bigl(1 - \frac{0.4}{5}\Bigr)\rho_\text{pro} + 0.4\,G(x;\ 0.5,\ 0.6).$$

The molecule still has 5 electrons, but they are no longer arranged as in the free atoms.
"""),
code(r"""
centre_A, width_A, nuclear_charge_A = -1.5, 1.0, 2.0
centre_B, width_B, nuclear_charge_B = +1.5, 0.8, 3.0
total_electrons = nuclear_charge_A + nuclear_charge_B

proatom_A = gaussian_density(x_grid, centre_A, width_A, nuclear_charge_A)    # free neutral atom A
proatom_B = gaussian_density(x_grid, centre_B, width_B, nuclear_charge_B)    # free neutral atom B
promolecule = proatom_A + proatom_B

bond_electrons, bond_centre, bond_width = 0.4, 0.5, 0.6
density_molecule = (1 - bond_electrons / total_electrons) * promolecule \
                   + gaussian_density(x_grid, bond_centre, bond_width, bond_electrons)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, scale in zip(axes, ['linear', 'log']):
    ax.plot(x_grid, proatom_A, color=COLOUR_A, label=r'$\rho_A^0$')
    ax.plot(x_grid, proatom_B, color=COLOUR_B, label=r'$\rho_B^0$')
    ax.plot(x_grid, promolecule, color=COLOUR_GREY, ls=':', label=r'$\rho_{\rm pro}$')
    ax.plot(x_grid, density_molecule, color=COLOUR_MOLECULE, lw=2.5, ls='--', label=r'$\rho_{\rm mol}$')
    ax.set_yscale(scale);  ax.set_xlabel('$x$');  ax.set_ylabel('density');  ax.legend(fontsize=9)
axes[1].set_ylim(1e-8, 2);  axes[0].set_title('1D two-atom molecule');  axes[1].set_title('log scale: tails')
plt.tight_layout();  plt.show()

print(f"electrons: pro-atom A {electrons_in(proatom_A):.4f}, pro-atom B {electrons_in(proatom_B):.4f}, "
      f"molecule {electrons_in(density_molecule):.4f}")
"""),
md(r"""
**Analysis.** The pro-atoms hold exactly 2 and 3 electrons and the molecule 5. The molecule has a bump between the
atoms (the bond charge) and slightly less density everywhere else, most visibly in the tails on the log scale (8 %
less). Which atom does the bond charge belong to? There is no measurement that can tell us: we need a rule.
"""),
]

# =============================================================================
cells += [md(r"""
## 2. Minimising the KL divergence gives the stockholder partition

### 2.1 The variational problem

Given pro-atoms $\{\rho_a^0\}$, look for the atoms $\{\rho_a\}$ that stay *as close as possible* to their pro-atoms,
in the KL sense, while adding up to the molecule:

$$\min_{\{\rho_a\}}\ \mathcal I = \sum_a \int \rho_a \ln\frac{\rho_a}{\rho_a^0}\,{\rm d}x
\qquad\text{subject to}\qquad \sum_a \rho_a(x) = \rho_\text{mol}(x)\ \ \text{at every } x.$$

### 2.2 The solution, with Lagrange multipliers

A pointwise constraint needs a multiplier $\lambda(x)$ at every point:

$$\mathcal L = \sum_a \int \rho_a \ln\frac{\rho_a}{\rho_a^0}\,{\rm d}x
             - \int \lambda(x)\Bigl(\sum_a \rho_a - \rho_\text{mol}\Bigr){\rm d}x .$$

Setting $\delta\mathcal L/\delta\rho_a(x) = 0$:

$$\ln\frac{\rho_a(x)}{\rho_a^0(x)} + 1 - \lambda(x) = 0
\quad\Rightarrow\quad \rho_a(x) = \rho_a^0(x)\, e^{\lambda(x) - 1}.$$

The factor $e^{\lambda(x)-1}$ is the same for every atom. The constraint fixes it,
$e^{\lambda - 1} = \rho_\text{mol}/\sum_b \rho_b^0$, and so

$$\boxed{\rho_a(x) = w_a(x)\,\rho_\text{mol}(x), \qquad w_a(x) = \frac{\rho_a^0(x)}{\rho_\text{pro}(x)}}$$

This is the **Hirshfeld (stockholder) partition**: at every point, each atom receives a share of the molecular
density in proportion to its "stake", the pro-atom density there. The stationary point is a minimum because
$\rho\ln\rho$ is convex.
"""),
md(r"""
### 2.3 Numerical check

**What:** compute the Hirshfeld weights, then *perturb* them, $w_A \to w_A + \varepsilon\, g(x)$ with $w_B = 1 - w_A$,
for three different shapes $g$, and evaluate $\mathcal I(\varepsilon)$. Each perturbation keeps the constraint
(the two atoms still add up to the molecule). To keep both weights between 0 and 1, $g$ is multiplied by $w_A w_B$.

**Why:** if the derivation is right, $\varepsilon = 0$ (the Hirshfeld partition) must be the minimum for **every**
shape.
"""),
code(r"""
weight_A = proatom_A / np.maximum(promolecule, DENSITY_FLOOR)     # Hirshfeld weight of atom A
weight_B = 1.0 - weight_A


def information_cost(weight_A_trial):
    '''Sum over atoms of KL(rho_a || rho_a^0) for the partition rho_A = w_A rho_mol, rho_B = (1 - w_A) rho_mol.'''
    atom_A = weight_A_trial * density_molecule
    atom_B = (1.0 - weight_A_trial) * density_molecule
    return kl_divergence(atom_A, proatom_A, x_grid)[0] + kl_divergence(atom_B, proatom_B, x_grid)[0]


perturbation_shapes = {                   # each multiplied by w_A w_B so that 0 <= w_A + eps g <= 1 for |eps| <= 1
    'sin(x)':           np.sin(x_grid),
    'bump at bond':     np.exp(-(x_grid - bond_centre)**2),
    'linear (x/6)':     x_grid / 6,
}
epsilons = np.linspace(-1, 1, 81)

fig, ax = plt.subplots(figsize=(7, 4))
for name, shape in perturbation_shapes.items():
    costs = [information_cost(weight_A + epsilon * shape * weight_A * weight_B) for epsilon in epsilons]
    ax.plot(epsilons, costs, label=name)
    print(f"{name:14s}: minimum at epsilon = {epsilons[np.argmin(costs)]:+.3f}")
ax.axvline(0, color='k', ls=':');  ax.set_xlabel(r'perturbation size $\varepsilon$')
ax.set_ylabel(r'$\mathcal{I} = \sum_a D_{\rm KL}(\rho_a\|\rho_a^0)$');  ax.legend()
ax.set_title('Every perturbation of the Hirshfeld weights raises the cost')
plt.tight_layout();  plt.show()

cost_hirshfeld = information_cost(weight_A)
kl_molecule_promolecule = kl_divergence(density_molecule, promolecule, x_grid)[0]
print(f"\ncost at the Hirshfeld partition       = {cost_hirshfeld:.6f}")
print(f"KL(rho_mol || rho_pro) of the molecule = {kl_molecule_promolecule:.6f}")
"""),
md(r"""
**Analysis.** For all three perturbation shapes the minimum of $\mathcal I(\varepsilon)$ is at $\varepsilon = 0$: no
smooth change of the weights lowers the cost, as the derivation says. The minimum value, 0.0315, is **equal** (to all
printed digits) to $D_{\rm KL}(\rho_\text{mol}\|\rho_\text{pro})$, the KL divergence between the whole molecule and the
pro-molecule. This is not a coincidence (Section 6.1 proves it): the cost of the best partition measures only how far
the molecule is from its pro-molecule.
"""),
md(r"""
> **Exercise 2.1 (Your turn).** The identity above says the cost of the Hirshfeld partition depends only on how well
> the pro-molecule matches the molecule. Scan the width of pro-atom A from 0.6 to 1.6 (keeping its 2 electrons and
> pro-atom B fixed); for each width, compute the Hirshfeld partition, its cost $\mathcal I$, and
> $D_{\rm KL}(\rho_\text{mol}\|\rho_\text{pro})$. (a) Are the two always equal? (b) Which width gives the smallest cost,
> and why is it not exactly 1.0?
"""),
code(r"""
# Your turn (Exercise 2.1)
"""),
hint(r"""
**What to do.** For each trial width make a new pro-atom A with `gaussian_density`, a new pro-molecule, and new
weights $w_A = \rho_A^0/\rho_\text{pro}$. The atoms are $w_A\rho_\text{mol}$ and $(1-w_A)\rho_\text{mol}$. Compute the
cost as the sum of the two KL divergences **from the trial pro-atoms**, and $D_{\rm KL}(\rho_\text{mol}\|\rho_\text{pro})$
with the trial pro-molecule. `information_cost` uses the fixed pro-atoms, so write the sum out here.

**Useful objects.** `gaussian_density`, `kl_divergence`, `density_molecule`, `proatom_B`, `centre_A`,
`nuclear_charge_A`, `x_grid`, `DENSITY_FLOOR`.
""", label="Hint: what to do"),
hint(r"""
```python
trial_widths = np.linspace(0.6, 1.6, 101)
costs, kl_values = [], []
for width in trial_widths:
    trial_A = gaussian_density(x_grid, centre_A, width, nuclear_charge_A)
    trial_promolecule = trial_A + proatom_B
    trial_weight_A = trial_A / np.maximum(trial_promolecule, DENSITY_FLOOR)
    costs.append(kl_divergence(trial_weight_A * density_molecule, trial_A, x_grid)[0]
                 + kl_divergence((1 - trial_weight_A) * density_molecule, proatom_B, x_grid)[0])
    kl_values.append(kl_divergence(density_molecule, trial_promolecule, x_grid)[0])
print(np.max(np.abs(np.array(costs) - np.array(kl_values))), trial_widths[np.argmin(costs)])
```
""", label="Hint: code"),
hint(r"""
(a) Yes: the cost of the Hirshfeld partition and $D_{\rm KL}(\rho_\text{mol}\|\rho_\text{pro})$ agree to
$10^{-16}$ for every trial width. (b) The smallest cost is at width 1.05, not at the free-atom width 1.0. Bonding
moved density into the region between the atoms, and a slightly wider pro-atom A matches the molecule better there.
Choosing the pro-atoms to minimise this cost is exactly what ISA does (Section 5.2).
""", label=ANALYSIS),
]

# =============================================================================
cells += [md(r"""
## 3. The Hirshfeld partition at work

The **electron population** of atom $a$ and its **charge** are

$$N_a = \int w_a(x)\,\rho_\text{mol}(x)\,{\rm d}x, \qquad q_a = Z_a - N_a .$$

| Property | Why it holds |
|:---|:---|
| $\rho_a \ge 0$ | $w_a \ge 0$ and $\rho_\text{mol} \ge 0$ |
| $\sum_a \rho_a = \rho_\text{mol}$ | $\sum_a w_a = 1$ by construction |
| smooth | $w_a$ is as smooth as the pro-atoms |
| each atom dominates near its own nucleus | $w_a \to 1$ where $\rho_a^0$ dominates |

**What the code does:** plots the weights, the atoms, and each atom's **deformation density** $\rho_a - \rho_a^0$
(what bonding did to it), and prints populations and charges.
"""),
code(r"""
atom_A_hirshfeld = weight_A * density_molecule
atom_B_hirshfeld = weight_B * density_molecule

fig = plt.figure(figsize=(14, 4))
grid = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)
ax = fig.add_subplot(grid[0])
ax.plot(x_grid, weight_A, color=COLOUR_A, label=r'$w_A$');  ax.plot(x_grid, weight_B, color=COLOUR_B, label=r'$w_B$')
ax.axhline(0.5, color='k', ls='--', lw=0.8, alpha=0.5)
ax.set_title('Hirshfeld weights');  ax.set_xlabel('$x$');  ax.legend()
ax = fig.add_subplot(grid[1])
ax.fill_between(x_grid, atom_A_hirshfeld, alpha=0.2, color=COLOUR_A);  ax.fill_between(x_grid, atom_B_hirshfeld, alpha=0.2, color=COLOUR_B)
ax.plot(x_grid, atom_A_hirshfeld, color=COLOUR_A, label=r'$\rho_A$');  ax.plot(x_grid, atom_B_hirshfeld, color=COLOUR_B, label=r'$\rho_B$')
ax.plot(x_grid, density_molecule, color=COLOUR_MOLECULE, ls='--', alpha=0.7, label=r'$\rho_{\rm mol}$')
ax.set_title('Hirshfeld atoms');  ax.set_xlabel('$x$');  ax.legend()
ax = fig.add_subplot(grid[2])
ax.plot(x_grid, atom_A_hirshfeld - proatom_A, color=COLOUR_A, label=r'$\rho_A - \rho_A^0$')
ax.plot(x_grid, atom_B_hirshfeld - proatom_B, color=COLOUR_B, label=r'$\rho_B - \rho_B^0$')
ax.axhline(0, color='k', lw=0.8);  ax.axvline(bond_centre, color='k', ls=':', lw=0.8)
ax.set_title('Deformation densities');  ax.set_xlabel('$x$');  ax.legend()
plt.show()

electrons_A_hirshfeld, electrons_B_hirshfeld = electrons_in(atom_A_hirshfeld), electrons_in(atom_B_hirshfeld)
print(f"crossing point of the weights (w_A = 1/2): x = {x_grid[np.argmin(np.abs(weight_A - 0.5))]:+.3f}")
print(f"Hirshfeld populations: N_A = {electrons_A_hirshfeld:.4f}, N_B = {electrons_B_hirshfeld:.4f}")
print(f"Hirshfeld charges:     q_A = {nuclear_charge_A - electrons_A_hirshfeld:+.4f}, q_B = {nuclear_charge_B - electrons_B_hirshfeld:+.4f}")
"""),
md(r"""
**Analysis.** The weights cross at $x \approx 0$ and change smoothly over about one unit of length. The bond
charge, centred at $x = 0.5$ where $w_B \approx 0.75$, goes mostly to B (0.30 of the 0.4 electrons), while each atom
loses 8 % of its own density to the bond. The net result is a small charge transfer, $q_A = +0.057$,
$q_B = -0.057$. The deformation densities show what bonding did to each atom: both gain density in the bond region
and lose it elsewhere, so each atom is **polarised** towards the bond as well as charged.
"""),
]

# =============================================================================
cells += [md(r"""
## 4. Other ways to divide the density, and what stays the same

| Method | Rule | Boundary |
|:---|:---|:---|
| **Voronoi** | each point belongs to the nearest nucleus | sharp |
| **Becke** | smoothed Voronoi cells | smooth, but chosen for integration, not for chemistry |
| **Bader (QTAIM)** | zero-flux surfaces of $\nabla\rho$ | sharp (topological) |
| **Hirshfeld** | stockholder weights from free pro-atoms | smooth, from the KL principle |
| **ISA** | stockholder weights from self-consistent spherical pro-atoms | smooth, self-consistent |

**What the code does:** divides our molecule with a Voronoi boundary (at the midpoint), a Becke-like smooth step
(`tanh`), and Hirshfeld weights, and computes for each the populations $N_a$, charges $q_a$ and **atomic dipoles**
$\mu_a = -\int (x - x_a)\,\rho_a\,{\rm d}x$ (the minus sign because electrons are negative).

**Why:** charges are not observables, so different methods give different charges. But every partition must reproduce
the molecular dipole, $\mu_\text{mol} = \sum_a Z_a x_a - \int x\,\rho_\text{mol}\,{\rm d}x = \sum_a (q_a x_a + \mu_a)$.
The last column checks this sum rule.
"""),
code(r"""
midpoint = 0.5 * (centre_A + centre_B)
becke_sharpness = 4.0
weights_by_method = {
    'Voronoi':    (x_grid < midpoint).astype(float),
    'Becke-like': 0.5 * (1 - np.tanh(becke_sharpness * (x_grid - midpoint))),
    'Hirshfeld':  weight_A,
}
molecular_dipole = nuclear_charge_A * centre_A + nuclear_charge_B * centre_B - trapezoid(x_grid * density_molecule, x_grid)
print(f"molecular dipole: {molecular_dipole:+.4f}\n")


def charges_and_dipoles(weight_of_A):
    '''Populations, charges and atomic dipoles (about each nucleus) of the two atoms for a given weight of A.'''
    results = {}
    for label, weight, centre, nuclear_charge in [('A', weight_of_A, centre_A, nuclear_charge_A),
                                                  ('B', 1 - weight_of_A, centre_B, nuclear_charge_B)]:
        atom = weight * density_molecule
        population = electrons_in(atom)
        results[label] = dict(population=population, charge=nuclear_charge - population,
                              dipole=-trapezoid((x_grid - centre) * atom, x_grid), centre=centre)
    return results


print(f"{'method':11s} {'q_A':>7} {'q_B':>7} {'mu_A':>7} {'mu_B':>7}   {'sum q x':>8} {'sum mu':>7} {'total':>7}")
for method, weight in weights_by_method.items():
    atoms = charges_and_dipoles(weight)
    charge_part = sum(atom['charge'] * atom['centre'] for atom in atoms.values())
    dipole_part = sum(atom['dipole'] for atom in atoms.values())
    print(f"{method:11s} {atoms['A']['charge']:+7.3f} {atoms['B']['charge']:+7.3f} {atoms['A']['dipole']:+7.3f} "
          f"{atoms['B']['dipole']:+7.3f}   {charge_part:+8.3f} {dipole_part:+7.3f} {charge_part + dipole_part:+7.4f}")

fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
for ax, (method, weight) in zip(axes, weights_by_method.items()):
    ax.fill_between(x_grid, weight * density_molecule, alpha=0.25, color=COLOUR_A)
    ax.fill_between(x_grid, (1 - weight) * density_molecule, alpha=0.25, color=COLOUR_B)
    ax.plot(x_grid, weight * density_molecule, color=COLOUR_A, label=r'$\rho_A$')
    ax.plot(x_grid, (1 - weight) * density_molecule, color=COLOUR_B, label=r'$\rho_B$')
    ax.set_title(method);  ax.set_xlim(-5, 5);  ax.set_xlabel('$x$');  ax.legend(fontsize=8)
plt.tight_layout();  plt.show()
"""),
md(r"""
**Analysis.** The three methods give charges on A from $+0.057$ (Hirshfeld) to $+0.118$ (Voronoi), and
atomic dipoles that differ even in sign: for Voronoi $\mu_A = +0.044$, for Hirshfeld $-0.146$. Yet the last column is
$-0.0800$ for every method, the molecular dipole. Charges and atomic dipoles **trade off**: a sharp boundary assigns
more of the bond charge to B as charge, while Hirshfeld assigns less charge and more atomic dipole. Charges alone are
therefore not "the" electrostatics of a molecule; a distributed model needs the atomic dipoles (and higher moments)
too, and the stockholder method is preferred because it gives atoms whose moments are small and converge quickly
(notebooks I2 and 3_computational/01).
"""),
md(r"""
> **Exercise 4.1 (Your turn).** Make the Becke-like boundary sharper and softer: `becke_sharpness` = 0.5, 1, 4, 20.
> For each, print $q_A$, $\mu_A + \mu_B$ and the total dipole. What happens to the charges and to the atomic dipoles as
> the boundary softens, and what never changes?
"""),
code(r"""
# Your turn (Exercise 4.1)
"""),
hint(r"""
**What to do.** For each sharpness build the weight $\tfrac12[1 - \tanh(k(x - x_\text{mid}))]$ and pass it to
`charges_and_dipoles`. From the returned dictionary take `['A']['charge']`, the two `['dipole']` values, and form
$\sum_a (q_a x_a + \mu_a)$.

**Useful objects.** `charges_and_dipoles(weight_of_A)` returns `{'A': {...}, 'B': {...}}` with keys `population`,
`charge`, `dipole`, `centre`; `midpoint`; `molecular_dipole`.
""", label="Hint: what to do"),
hint(r"""
```python
for sharpness in [0.5, 1, 4, 20]:
    weight = 0.5 * (1 - np.tanh(sharpness * (x_grid - midpoint)))
    atoms = charges_and_dipoles(weight)
    total = sum(atom['charge'] * atom['centre'] + atom['dipole'] for atom in atoms.values())
    print(sharpness, round(atoms['A']['charge'], 3), round(atoms['A']['dipole'] + atoms['B']['dipole'], 3), round(total, 4))
```
""", label="Hint: code"),
hint(r"""
As the boundary softens the charge on A falls from $+0.118$ ($k = 20$, almost Voronoi) to $-0.164$
($k = 0.5$), and the sum of atomic dipoles changes from $+0.27$ to $-0.57$ to compensate. The total, $-0.0800$, never
changes. A very soft boundary hands A a large share of B's density at large $x$, so A becomes "negative" and strongly
polarised: a legitimate partition, but one with large atomic moments, which makes a poor distributed model.
""", label=ANALYSIS),
]

# =============================================================================
cells += [md(r"""
## 5. From Hirshfeld to Hirshfeld-I and ISA

The stockholder rule needs pro-atoms. Hirshfeld (1977) took the free **neutral** atoms. The refinements since then
keep the stockholder rule and change how the pro-atoms are chosen:

```
Hirshfeld (1977)     fixed, neutral, spherical free atoms
      ↓  problem: in a polar molecule the atoms are not neutral
Hirshfeld-I (2007)   free ions, with populations made self-consistent
      ↓  problem: the shapes still come from free atoms/ions
ISA (2008)           spherical pro-atoms whose shapes are made self-consistent
      ↓  practical, stable versions
BS-ISA (2014), MBIS (2016), L-ISA (2022): pro-atoms expanded in a few basis functions
```

To make the differences visible we use an **ionic** molecule: A is unchanged (width 1.0, 2 electrons) but B is an
**anion** with 4 electrons and a wider density (width 1.0). With $Z_B = 3$ the "true" charges are $q_A = 0$,
$q_B = -1$. (These are true only because we built the molecule from these two pieces; for a real molecule there is no
such answer.)
"""),
code(r"""
generating_atom_A = gaussian_density(x_grid, centre_A, 1.0, 2.0)        # the pieces the ionic molecule is built from
generating_atom_B = gaussian_density(x_grid, centre_B, 1.0, 4.0)        # anion: 4 electrons, wider than neutral B
density_ionic = generating_atom_A + generating_atom_B


def hirshfeld_populations(density, proatom_1, proatom_2):
    '''Hirshfeld atoms and populations of a two-atom density for the given pro-atoms.'''
    weight_1 = proatom_1 / np.maximum(proatom_1 + proatom_2, DENSITY_FLOOR)
    atom_1, atom_2 = weight_1 * density, (1 - weight_1) * density
    return atom_1, atom_2, electrons_in(atom_1), electrons_in(atom_2)


neutral_A, neutral_B = gaussian_density(x_grid, centre_A, width_A, 2.0), gaussian_density(x_grid, centre_B, width_B, 3.0)
ionic_atom_A_neutral_ref, ionic_atom_B_neutral_ref, population_A_neutral_ref, population_B_neutral_ref = \
    hirshfeld_populations(density_ionic, neutral_A, neutral_B)
_, _, population_A_ion_ref, population_B_ion_ref = hirshfeld_populations(density_ionic, generating_atom_A, generating_atom_B)

print("populations          N_A      N_B")
print(f"generating pieces  {2.0:7.3f}  {4.0:7.3f}")
print(f"Hirshfeld, neutral {population_A_neutral_ref:7.3f}  {population_B_neutral_ref:7.3f}")
print(f"Hirshfeld, anion   {population_A_ion_ref:7.3f}  {population_B_ion_ref:7.3f}")

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(x_grid, ionic_atom_A_neutral_ref, color=COLOUR_A, label=r'$\rho_A$ (neutral pro-atoms)')
ax.plot(x_grid, ionic_atom_B_neutral_ref, color=COLOUR_B, label=r'$\rho_B$ (neutral pro-atoms)')
ax.plot(x_grid, generating_atom_A, 'k:', label='generating pieces')
ax.plot(x_grid, generating_atom_B, 'k:')
ax.set_xlim(-5, 5);  ax.set_xlabel('$x$');  ax.set_ylabel('density');  ax.legend(fontsize=9)
ax.set_title('Hirshfeld with neutral pro-atoms on an ionic molecule')
plt.tight_layout();  plt.show()
"""),
md(r"""
**Analysis.** With neutral pro-atoms the populations are 2.19 and 3.81: B's extra electron is shared, and
the charge on B is $-0.81$ instead of $-1$. The neutral pro-atom of B is too narrow, so in the region where the anion's
broad tail overlaps A, the weight favours A. Using the anion as the pro-atom recovers 2 and 4 exactly, because then
the pro-molecule equals the molecule. Systematically too small charges for polar molecules are the known weakness of
Hirshfeld's original scheme.
"""),
md(r"""
### 5.1 Hirshfeld-I: self-consistent populations

**Idea** (Bultinck *et al.* 2007 <!-- CHECK-REF -->): the pro-atom of atom $a$ should have the same population as the
atom it produces.

1. Start from neutral pro-atoms.
2. Compute Hirshfeld populations $N_a^{(n)}$.
3. Replace each pro-atom by the free-ion density with $N_a^{(n)}$ electrons (interpolated between integer ions).
4. Repeat until the populations stop changing.

In real calculations step 3 uses a library of computed free-ion densities. Our 1D "library" is a rule for how a
Gaussian atom swells as it gains electrons: $\sigma_a(N) = \sigma_a^0\,(N/N_a^0)^{p}$ with $p = 1/3$.

**What the code does:** runs the iteration on the ionic molecule and plots the populations per iteration.
"""),
code(r"""
def width_for_population(population, neutral_population, neutral_width, exponent=1/3):
    '''Width of a free-ion pro-atom with `population` electrons: the 1D stand-in for an ion library.'''
    return neutral_width * (population / neutral_population)**exponent


def hirshfeld_iterative(density, max_iterations=50, tolerance=1e-7, exponent=1/3, verbose=True):
    '''Hirshfeld-I for our two-atom molecule. Returns the final populations and their history.'''
    population_A, population_B = 2.0, 3.0                       # start from the neutral pro-atoms
    history = []
    for iteration in range(1, max_iterations + 1):
        proatom_1 = gaussian_density(x_grid, centre_A, width_for_population(population_A, 2.0, width_A, exponent), population_A)
        proatom_2 = gaussian_density(x_grid, centre_B, width_for_population(population_B, 3.0, width_B, exponent), population_B)
        _, _, new_A, new_B = hirshfeld_populations(density, proatom_1, proatom_2)
        history.append((new_A, new_B))
        if verbose and (iteration <= 3 or iteration % 5 == 0):
            print(f"  iteration {iteration:2d}: N_A = {new_A:.6f}, N_B = {new_B:.6f}")
        converged = abs(new_A - population_A) < tolerance
        population_A, population_B = new_A, new_B
        if converged:
            if verbose:
                print(f"  converged after {iteration} iterations: N_A = {new_A:.6f}, N_B = {new_B:.6f}")
            break
    return population_A, population_B, history


population_A_hi, population_B_hi, history_hi = hirshfeld_iterative(density_ionic)
plt.figure(figsize=(6, 3.5))
plt.plot([h[1] for h in history_hi], 's-', color=COLOUR_B, label=r'$N_B$')
plt.axhline(4.0, color=COLOUR_B, ls='--', lw=1, label='generating value')
plt.xlabel('iteration');  plt.ylabel('population of B');  plt.legend();  plt.title('Hirshfeld-I')
plt.tight_layout();  plt.show()
print(f"anion width predicted by the 'library' for N = {population_B_hi:.3f}: "
      f"{width_for_population(population_B_hi, 3.0, width_B):.3f}  (generating piece: 1.0)")
"""),
md(r"""
**Analysis.** The populations converge in about 13 iterations, to $N_B = 3.897$: better than 3.81, but not 4. The
reason is the "library": with $p = 1/3$ a 3.9-electron B has width 0.87, whereas the anion that built the molecule has
width 1.0. Hirshfeld-I makes the *populations* consistent, but the *shapes* still come from the library of free ions,
and the answer can be no better than that library.
"""),
md(r"""
> **Exercise 5.1 (Your turn).** The Hirshfeld-I answer depends on the ion library. Find the exponent $p$ for which the
> library's 4-electron B has width exactly 1.0, run `hirshfeld_iterative(density_ionic, exponent=p)`, and compare
> the populations with the $p = 1/3$ run. What does this tell you about Hirshfeld-I charges for real molecules?
"""),
code(r"""
# Your turn (Exercise 5.1)
"""),
hint(r"""
**What to do.** Solve $0.8\,(4/3)^p = 1.0$ for $p$ (take logarithms), then call `hirshfeld_iterative` with that
exponent.

**Useful objects.** `np.log`, `hirshfeld_iterative(density, exponent=...)` (returns `population_A, population_B,
history`), `density_ionic`, `width_B`.
""", label="Hint: what to do"),
hint(r"""
```python
exponent = np.log(1.0 / width_B) / np.log(4.0 / 3.0)
print("exponent p =", exponent)
population_A_new, population_B_new, _ = hirshfeld_iterative(density_ionic, exponent=exponent, verbose=False)
print(population_A_new, population_B_new)
```
""", label="Hint: code"),
hint(r"""
With $p = 0.776$ the library's 4-electron B has exactly the anion's width, and Hirshfeld-I converges
to $N_A = 2.000$, $N_B = 4.000$. The same molecule gave 3.897 with $p = 1/3$. Hirshfeld-I charges are only as good as the
free-ion densities used to build the pro-atoms, and real free anions (often unbound) are a poor guide to an atom in a
molecule. This is the motivation for ISA, which takes the shapes from the molecule itself.
""", label=ANALYSIS),
md(r"""
### 5.2 Iterated stockholder atoms (ISA)

**Idea** (Lillestolen & Wheatley 2008 <!-- CHECK-REF -->): do not take the pro-atoms from free atoms at all. Let
each pro-atom be the **spherical average of its own stockholder atom**, and iterate:

1. Start from any spherical pro-atoms $\rho_a^{0,(0)}$.
2. Stockholder atoms: $\rho_a^{(n)} = \dfrac{\rho_a^{0,(n)}}{\sum_b \rho_b^{0,(n)}}\,\rho_\text{mol}$.
3. New pro-atoms: the spherical averages $\rho_a^{0,(n+1)}(r) = \langle \rho_a^{(n)} \rangle_\text{sphere}(r)$.
4. Repeat until the pro-atoms stop changing.

At convergence each pro-atom is the spherical part of its own atom: the atoms are "as spherical as possible". The
iteration also lowers $D_{\rm KL}(\rho_\text{mol}\|\rho_\text{pro})$ at every step (we check this below): ISA is the
stockholder partition with the spherical pro-atoms that best match the molecule.

**In 1D** the "spherical average" about a centre $x_a$ is the average of the density at $x_a + u$ and $x_a - u$
(`symmetrise_about`). **BS-ISA** (Misquitta, Stone & Fazeli 2014 <!-- CHECK-REF -->) expands the pro-atoms in a
small basis of s-type Gaussian functions, which makes the iteration fast and robust; MBIS and L-ISA use other small
bases. The 1D version below works on the grid directly.
"""),
code(r"""
def symmetrise_about(density, x, centre):
    '''
    1D "spherical average": (rho(centre + u) + rho(centre - u)) / 2 with u = |x - centre|.
    Where one of the two mirror points lies off the grid, the value at the other point is used alone.
    '''
    distance = np.abs(x - centre)
    right_point, left_point = centre + distance, centre - distance
    right_value = np.interp(right_point, x, density)
    left_value = np.interp(left_point, x, density)
    both_on_grid = (right_point <= x[-1]) & (left_point >= x[0])
    return np.where(both_on_grid, 0.5 * (right_value + left_value), np.where(right_point <= x[-1], right_value, left_value))


def isa_1d(density, start_A, start_B, max_iterations=500, tolerance=1e-7, verbose=True):
    '''1D ISA for two atoms at centre_A and centre_B. Returns the atoms, the pro-atoms and the history.'''
    proatom_1, proatom_2 = start_A.copy(), start_B.copy()
    history = []                         # (N_A, N_B, KL(rho_mol || rho_pro)) at each iteration
    for iteration in range(1, max_iterations + 1):
        weight_1 = proatom_1 / np.maximum(proatom_1 + proatom_2, DENSITY_FLOOR)
        atom_1, atom_2 = weight_1 * density, (1 - weight_1) * density
        history.append((electrons_in(atom_1), electrons_in(atom_2),
                        kl_divergence(density, proatom_1 + proatom_2, x_grid)[0]))
        new_proatom_1 = symmetrise_about(atom_1, x_grid, centre_A)
        new_proatom_2 = symmetrise_about(atom_2, x_grid, centre_B)
        change = max(np.max(np.abs(new_proatom_1 - proatom_1)), np.max(np.abs(new_proatom_2 - proatom_2)))
        proatom_1, proatom_2 = new_proatom_1, new_proatom_2
        if verbose and (iteration <= 3 or iteration % 20 == 0 or change < tolerance):
            print(f"  iteration {iteration:3d}: N_A = {history[-1][0]:.5f}, N_B = {history[-1][1]:.5f}, "
                  f"KL(mol||pro) = {history[-1][2]:.2e}, max change {change:.1e}")
        if change < tolerance:
            break
    return atom_1, atom_2, proatom_1, proatom_2, history


print("ISA on the ionic molecule, starting from the neutral pro-atoms:")
isa_atom_A, isa_atom_B, isa_proatom_A, isa_proatom_B, history_isa = isa_1d(density_ionic, neutral_A, neutral_B)
kl_history = np.array([h[2] for h in history_isa])
print(f"KL(mol||pro) never increases: {bool(np.all(np.diff(kl_history) <= 1e-12))}")
"""),
md(r"""
**What:** the three schemes side by side on the ionic molecule, the ISA populations and $D_{\rm KL}(\rho_\text{mol}\|\rho_\text{pro})$
per iteration, and the converged ISA pro-atoms on a log scale. **Why:** to see what each refinement buys.
"""),
code(r"""
fig = plt.figure(figsize=(15, 8))
grid = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)
for column, (name, population_A, population_B) in enumerate([
        ('Hirshfeld (neutral)', population_A_neutral_ref, population_B_neutral_ref),
        ('Hirshfeld-I (p = 1/3)', population_A_hi, population_B_hi),
        ('ISA', electrons_in(isa_atom_A), electrons_in(isa_atom_B))]):
    ax = fig.add_subplot(grid[0, column])
    if name.startswith('Hirshfeld (n'):
        atom_1, atom_2 = ionic_atom_A_neutral_ref, ionic_atom_B_neutral_ref
    elif name.startswith('Hirshfeld-I'):
        proatom_1 = gaussian_density(x_grid, centre_A, width_for_population(population_A, 2, width_A), population_A)
        proatom_2 = gaussian_density(x_grid, centre_B, width_for_population(population_B, 3, width_B), population_B)
        atom_1, atom_2, _, _ = hirshfeld_populations(density_ionic, proatom_1, proatom_2)
    else:
        atom_1, atom_2 = isa_atom_A, isa_atom_B
    ax.fill_between(x_grid, atom_1, alpha=0.2, color=COLOUR_A);  ax.fill_between(x_grid, atom_2, alpha=0.2, color=COLOUR_B)
    ax.plot(x_grid, generating_atom_A, 'k:', lw=1.2);  ax.plot(x_grid, generating_atom_B, 'k:', lw=1.2)
    ax.set_title(f'{name}\nN_A = {population_A:.3f}, N_B = {population_B:.3f}', fontsize=10)
    ax.set_xlim(-5, 5);  ax.set_xlabel('$x$')

ax = fig.add_subplot(grid[1, 0])
ax.plot([h[1] for h in history_isa], color=COLOUR_B);  ax.axhline(4.0, color=COLOUR_B, ls='--', lw=1)
ax.set_xlabel('iteration');  ax.set_ylabel('$N_B$');  ax.set_title('ISA populations')
ax = fig.add_subplot(grid[1, 1])
ax.semilogy(kl_history, color='k');  ax.set_xlabel('iteration')
ax.set_ylabel(r'$D_{\rm KL}(\rho_{\rm mol}\|\rho_{\rm pro})$');  ax.set_title('ISA lowers the KL divergence')
ax = fig.add_subplot(grid[1, 2])
ax.semilogy(x_grid, np.maximum(isa_proatom_A, 1e-12), color=COLOUR_A, label='ISA pro-atom A')
ax.semilogy(x_grid, np.maximum(isa_proatom_B, 1e-12), color=COLOUR_B, label='ISA pro-atom B')
ax.semilogy(x_grid, np.maximum(neutral_B, 1e-12), color=COLOUR_B, ls=':', label='neutral pro-atom B')
ax.set_ylim(1e-9, 2);  ax.set_xlabel('$x$');  ax.legend(fontsize=8);  ax.set_title('Converged pro-atoms')
plt.show()
"""),
md(r"""
**Analysis.** ISA recovers the generating pieces, $N_A = 2.000$, $N_B = 4.000$, from neutral starting pro-atoms,
with no ion library. $D_{\rm KL}(\rho_\text{mol}\|\rho_\text{pro})$ falls from 1.26 to $5\times10^{-9}$ and never
increases (the last digits of the populations still creep, as ISA converges slowly). The converged pro-atom of B is wider than the neutral one, visibly so in the tail on the log scale: the
molecule has chosen its own atomic shapes. In this model the generating pieces are themselves symmetric about the
nuclei, which is why ISA can find them exactly. In a real molecule the atoms are not spherical, and ISA finds the
spherical pro-atoms that best describe them; the non-spherical part goes into the atomic multipoles.
"""),
]

# =============================================================================
cells += [md(r"""
## 6. Why the KL divergence?

Why minimise $\sum_a D_{\rm KL}(\rho_a\|\rho_a^0)$ and not, say, the squared ($L^2$) distance
$\sum_a \int(\rho_a - \rho_a^0)^2\,{\rm d}x$? The $L^2$ problem with the same constraint also has a simple solution:
every atom receives an **equal share of the difference** between molecule and pro-molecule,

$$\rho_a^{L^2}(x) = \rho_a^0(x) + \frac{\rho_\text{mol}(x) - \rho_\text{pro}(x)}{n_\text{atoms}} .$$

Compare with the stockholder rule, where atom $a$ receives the fraction $w_a$ of the molecular density. The $L^2$
rule ignores who "owns" a point: far out on A's side, where B's pro-atom is essentially zero, B still receives half
of any change. If the molecule has *less* density there than the pro-molecule, B's density becomes **negative**.

**What the code does:** builds the $L^2$ partition of our bonded molecule, finds where atom B is negative, and
compares it with the stockholder atom B.
"""),
code(r"""
difference_from_promolecule = density_molecule - promolecule
atom_A_l2 = proatom_A + 0.5 * difference_from_promolecule
atom_B_l2 = proatom_B + 0.5 * difference_from_promolecule

negative_B = atom_B_l2 < 0
print(f"L2 partition:          N_A = {electrons_in(atom_A_l2):.4f}, N_B = {electrons_in(atom_B_l2):.4f}")
print(f"stockholder partition: N_A = {electrons_A_hirshfeld:.4f}, N_B = {electrons_B_hirshfeld:.4f}")
print(f"L2 atom B is negative for x < {x_grid[negative_B].max():+.2f}; "
      f"its most negative value is {atom_B_l2.min():.2e} (at x = {x_grid[np.argmin(atom_B_l2)]:+.2f})")
print(f"electrons of B with the wrong sign: {trapezoid(np.where(negative_B, atom_B_l2, 0), x_grid):.4f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax, scale in zip(axes, ['linear', 'symlog']):
    ax.plot(x_grid, atom_B_l2, color=COLOUR_B, label=r'$\rho_B$, $L^2$ partition')
    ax.plot(x_grid, atom_B_hirshfeld, color=COLOUR_B, ls='--', label=r'$\rho_B$, stockholder')
    ax.plot(x_grid, proatom_B, color=COLOUR_GREY, ls=':', label=r'$\rho_B^0$')
    ax.axhline(0, color='k', lw=0.8);  ax.set_xlabel('$x$');  ax.legend(fontsize=9)
axes[1].set_yscale('symlog', linthresh=1e-4);  axes[1].set_title('symmetric log scale (shows the sign)')
axes[0].set_title('atom B in two partitions')
plt.tight_layout();  plt.show()
"""),
md(r"""
**Analysis.** Both partitions are complete, but the $L^2$ atom B is **negative** over the whole region $x < -0.9$,
down to $-0.031$ near A's nucleus, carrying $-0.05$ electrons with the wrong sign. The bonded molecule has 8 % less
density than the pro-molecule around A, and the $L^2$ rule hands half of that deficit to B, an atom with essentially
no density there. The stockholder atom B (dashed) follows its pro-atom and is never negative. The $L^2$ partition also
keeps the populations exactly at 2 and 3 whatever the molecule does, so it cannot describe charge transfer. Sharing
"in proportion to stake" is what the logarithm in the KL divergence buys.
"""),
md(r"""
### 6.1 The cost of the stockholder partition and the role of the pro-atoms

Section 2.3 showed numerically, and it is easy to prove, that at the stockholder partition

$$\sum_a D_{\rm KL}(\rho_a\|\rho_a^0) = D_{\rm KL}(\rho_\text{mol}\|\rho_\text{pro}).$$

*Proof:* $\rho_a/\rho_a^0 = \rho_\text{mol}/\rho_\text{pro}$ for every atom, so
$\sum_a\int\rho_a\ln(\rho_a/\rho_a^0) = \int(\sum_a\rho_a)\ln(\rho_\text{mol}/\rho_\text{pro}) = \int\rho_\text{mol}\ln(\rho_\text{mol}/\rho_\text{pro})$.

So there are two minimisations:

1. **For fixed pro-atoms**, the stockholder rule is the best partition (Section 2).
2. **Over the pro-atoms**, the best choice makes the pro-molecule as close as possible to the molecule in the forward
   KL sense. With spherical pro-atoms, this is what ISA converges to (Section 5.2); MBIS and L-ISA do the same within
   a restricted family of pro-atom shapes.

Because the forward KL is mass-covering (notebook A1), minimising it forces the pro-molecule to cover the whole
molecular density, tails included. Information-theoretic arguments (Nalewajski & Parr 2000; Ayers 2006
<!-- CHECK-REF -->) single out the KL divergence among the possible measures.
"""),
md(r"""
> **Exercise 6.1 (Your turn).** Run ISA on the **bonded** molecule `density_molecule` (Section 1), starting from the
> neutral pro-atoms. (a) Compare the ISA charges with the Hirshfeld charges of Section 3. (b) Who gets the bond charge?
> (c) How much does ISA lower $D_{\rm KL}(\rho_\text{mol}\|\rho_\text{pro})$ relative to the neutral pro-atoms?
"""),
code(r"""
# Your turn (Exercise 6.1)
"""),
hint(r"""
**What to do.** Call `isa_1d(density_molecule, proatom_A, proatom_B, verbose=False)`. The populations of the
converged atoms give the charges ($q = Z - N$). The last entry of the returned history holds
$D_{\rm KL}(\rho_\text{mol}\|\rho_\text{pro})$ at convergence and the first entry holds it for the neutral pro-atoms.
For (b), plot $\rho_a - \rho_a^0$ for both schemes, or compare the populations.

**Useful objects.** `isa_1d` (returns `atom_A, atom_B, proatom_A, proatom_B, history`), `electrons_in`,
`nuclear_charge_A`, `nuclear_charge_B`, `electrons_A_hirshfeld`, `electrons_B_hirshfeld`.
""", label="Hint: what to do"),
hint(r"""
```python
atom_A_isa, atom_B_isa, _, _, history_bonded = isa_1d(density_molecule, proatom_A, proatom_B, verbose=False)
print("ISA charges:      ", nuclear_charge_A - electrons_in(atom_A_isa), nuclear_charge_B - electrons_in(atom_B_isa))
print("Hirshfeld charges:", nuclear_charge_A - electrons_A_hirshfeld, nuclear_charge_B - electrons_B_hirshfeld)
print("KL(mol||pro): neutral", history_bonded[0][2], " ISA", history_bonded[-1][2])
```
""", label="Hint: code"),
hint(r"""
(a) The ISA charges, $\pm 0.0572$, are almost the Hirshfeld charges, $\pm 0.0566$: for this
nearly non-polar molecule the neutral pro-atoms are already good. (b) In both schemes about three quarters of the bond
charge goes to B, because the bond lies on B's side of the crossing of the weights. (c) ISA lowers
$D_{\rm KL}(\rho_\text{mol}\|\rho_\text{pro})$ from 0.031 to 0.022, about 30 %, but not to zero: symmetric
(spherical) pro-atoms cannot reproduce a bond charge between the atoms. Unlike the ionic example, here there is no
"right answer" to recover; ISA simply gives the stockholder atoms with the best spherical pro-atoms.
""", label=ANALYSIS),
]

# =============================================================================
cells += [md(r"""
## 7. Summary

### The KL–stockholder connection

| Statement | Form |
|:---|:---|
| The stockholder partition minimises the information cost | $\{\rho_a\} = \arg\min \sum_a D_{\rm KL}(\rho_a\|\rho_a^0)$, $\sum_a\rho_a = \rho_\text{mol}$ |
| The solution | $\rho_a = w_a\rho_\text{mol}$, $w_a = \rho_a^0/\rho_\text{pro}$ |
| Its cost | $D_{\rm KL}(\rho_\text{mol}\|\rho_\text{pro})$: how well the pro-molecule matches the molecule |
| Positivity and ownership | $\rho_a \ge 0$; each point is shared in proportion to the pro-atoms (the $L^2$ rule fails both) |

### Evolution of the method

| Method | Year | Pro-atoms | Remaining issue |
|:---|:---:|:---|:---|
| Hirshfeld | 1977 | free neutral atoms | charges too small for polar molecules |
| Hirshfeld-I | 2007 | free ions, self-consistent populations | depends on the ion library |
| ISA | 2008 | self-consistent spherical shapes | slow, sensitive tails on a grid |
| BS-ISA, MBIS, L-ISA | 2014–2022 | self-consistent, in a small basis | choice of basis |

### Take-home messages

1. **The stockholder partition is not arbitrary**: it is the partition closest, in the KL sense, to the pro-atoms.
2. **Hirshfeld weights are local ratios**, $w_a = \rho_a^0/\rho_\text{pro}$: each atom gets a share proportional to its
   stake, so atoms are non-negative and changes far from an atom do not leak into it.
3. **Charges depend on the method; the molecular multipoles do not**: different partitions trade charge for atomic
   dipole (Section 4).
4. **The choice of pro-atoms matters**: neutral pro-atoms underestimate charges; Hirshfeld-I depends on its ion
   library; ISA lets the molecule choose its own spherical pro-atoms by minimising $D_{\rm KL}(\rho_\text{mol}\|\rho_\text{pro})$.
"""),
md(r"""
### Interactive explorer

**What:** sliders for the separation of the two atoms and for the widths and populations of the two pro-atoms. The
molecule is the bonded molecule of Section 1 (rebuilt for the chosen separation); the plots show the pro-atoms, the
stockholder weights and the atoms, with their charges and $D_{\rm KL}(\rho_\text{mol}\|\rho_\text{pro})$.

**Suggested explorations.** Change the width of pro-atom B and watch the charges move; find the widths that make
$D_{\rm KL}$ smallest; bring the atoms close together and see the weights sharpen or soften.
"""),
code(r"""
try:
    import ipywidgets as widgets

    def explore(separation=3.0, proatom_width_A=1.0, proatom_width_B=0.8, proatom_electrons_A=2.0, proatom_electrons_B=3.0):
        left, right = -separation / 2, +separation / 2
        promolecule_fixed = gaussian_density(x_grid, left, width_A, nuclear_charge_A) + gaussian_density(x_grid, right, width_B, nuclear_charge_B)
        molecule = (1 - bond_electrons / total_electrons) * promolecule_fixed \
                   + gaussian_density(x_grid, left + (bond_centre - centre_A) * separation / 3, bond_width, bond_electrons)
        trial_A = gaussian_density(x_grid, left, proatom_width_A, proatom_electrons_A)
        trial_B = gaussian_density(x_grid, right, proatom_width_B, proatom_electrons_B)
        trial_weight_A = trial_A / np.maximum(trial_A + trial_B, DENSITY_FLOOR)
        atom_1, atom_2 = trial_weight_A * molecule, (1 - trial_weight_A) * molecule
        divergence = kl_divergence(molecule, trial_A + trial_B, x_grid)[0]

        fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
        axes[0].plot(x_grid, trial_A, color=COLOUR_A, label=r'$\rho_A^0$');  axes[0].plot(x_grid, trial_B, color=COLOUR_B, label=r'$\rho_B^0$')
        axes[0].plot(x_grid, molecule, color=COLOUR_MOLECULE, ls='--', label=r'$\rho_{\rm mol}$')
        axes[0].set_title(rf'pro-atoms; $D_{{KL}}$(mol||pro) = {divergence:.4f}');  axes[0].legend(fontsize=8)
        axes[1].plot(x_grid, trial_weight_A, color=COLOUR_A, label='$w_A$');  axes[1].plot(x_grid, 1 - trial_weight_A, color=COLOUR_B, label='$w_B$')
        axes[1].axhline(0.5, color='k', ls='--', lw=0.8);  axes[1].set_title('stockholder weights');  axes[1].legend(fontsize=8)
        axes[2].plot(x_grid, atom_1, color=COLOUR_A, label=r'$\rho_A$');  axes[2].plot(x_grid, atom_2, color=COLOUR_B, label=r'$\rho_B$')
        axes[2].set_title(f'atoms: q_A = {nuclear_charge_A - electrons_in(atom_1):+.3f}, q_B = {nuclear_charge_B - electrons_in(atom_2):+.3f}')
        axes[2].legend(fontsize=8)
        for ax in axes:
            ax.set_xlim(-6, 6);  ax.set_xlabel('$x$')
        plt.tight_layout();  plt.show()

    widgets.interact(explore,
        separation=widgets.FloatSlider(value=3.0, min=1.0, max=6.0, step=0.1, description='separation'),
        proatom_width_A=widgets.FloatSlider(value=1.0, min=0.3, max=2.0, step=0.05, description='width A'),
        proatom_width_B=widgets.FloatSlider(value=0.8, min=0.3, max=2.0, step=0.05, description='width B'),
        proatom_electrons_A=widgets.FloatSlider(value=2.0, min=0.5, max=6.0, step=0.1, description='N_A (pro)'),
        proatom_electrons_B=widgets.FloatSlider(value=3.0, min=0.5, max=6.0, step=0.1, description='N_B (pro)'));
except ImportError:
    print('ipywidgets is not installed (pip install ipywidgets); the cells above still work.')
"""),
]

# =============================================================================
cells += [md(r"""
---
## Solutions
"""),
solution("2.1", r"""
```python
trial_widths = np.linspace(0.6, 1.6, 101)
costs, kl_values = [], []
for width in trial_widths:
    trial_A = gaussian_density(x_grid, centre_A, width, nuclear_charge_A)
    trial_promolecule = trial_A + proatom_B
    trial_weight_A = trial_A / np.maximum(trial_promolecule, DENSITY_FLOOR)
    costs.append(kl_divergence(trial_weight_A * density_molecule, trial_A, x_grid)[0]
                 + kl_divergence((1 - trial_weight_A) * density_molecule, proatom_B, x_grid)[0])
    kl_values.append(kl_divergence(density_molecule, trial_promolecule, x_grid)[0])
costs, kl_values = np.array(costs), np.array(kl_values)
print(f"largest |cost - KL(mol||pro)| = {np.max(np.abs(costs - kl_values)):.1e}")
print(f"best width of pro-atom A = {trial_widths[np.argmin(costs)]:.2f}")
plt.plot(trial_widths, costs); plt.xlabel('width of pro-atom A'); plt.ylabel('cost'); plt.show()
```
The cost equals $D_{\rm KL}(\rho_\text{mol}\|\rho_\text{pro})$ to machine precision; the best width is 1.05.
"""),
solution("4.1", r"""
```python
print(f"{'sharpness':>9} {'q_A':>7} {'mu_A + mu_B':>12} {'total dipole':>13}")
for sharpness in [0.5, 1, 4, 20]:
    weight = 0.5 * (1 - np.tanh(sharpness * (x_grid - midpoint)))
    atoms = charges_and_dipoles(weight)
    total = sum(atom['charge'] * atom['centre'] + atom['dipole'] for atom in atoms.values())
    print(f"{sharpness:9.1f} {atoms['A']['charge']:+7.3f} {atoms['A']['dipole'] + atoms['B']['dipole']:+12.3f} {total:+13.4f}")
print(f"molecular dipole: {molecular_dipole:+.4f}")
```
The charges and atomic dipoles change with the sharpness; the molecular dipole, $-0.080$, does not.
"""),
solution("5.1", r"""
```python
exponent = np.log(1.0 / width_B) / np.log(4.0 / 3.0)
population_A_new, population_B_new, history_new = hirshfeld_iterative(density_ionic, exponent=exponent, verbose=False)
print(f"p = {exponent:.4f}:  N_A = {population_A_new:.4f}, N_B = {population_B_new:.4f}  ({len(history_new)} iterations)")
print(f"p = 1/3   :  N_A = {population_A_hi:.4f}, N_B = {population_B_hi:.4f}")
```
$p = 0.776$ gives $N_A = 2.000$, $N_B = 4.000$; $p = 1/3$ gives 2.103 and 3.897.
"""),
solution("6.1", r"""
```python
atom_A_isa, atom_B_isa, proatom_A_isa, proatom_B_isa, history_bonded = isa_1d(density_molecule, proatom_A, proatom_B, verbose=False)
print(f"ISA       : q_A = {nuclear_charge_A - electrons_in(atom_A_isa):+.4f}, q_B = {nuclear_charge_B - electrons_in(atom_B_isa):+.4f}")
print(f"Hirshfeld : q_A = {nuclear_charge_A - electrons_A_hirshfeld:+.4f}, q_B = {nuclear_charge_B - electrons_B_hirshfeld:+.4f}")
print(f"KL(mol||pro): neutral pro-atoms {history_bonded[0][2]:.5f}, ISA {history_bonded[-1][2]:.2e}  ({len(history_bonded)} iterations)")

plt.plot(x_grid, atom_A_isa - proatom_A, color=COLOUR_A, label='ISA A - neutral A')
plt.plot(x_grid, atom_B_isa - proatom_B, color=COLOUR_B, label='ISA B - neutral B')
plt.plot(x_grid, atom_A_hirshfeld - proatom_A, color=COLOUR_A, ls=':', label='Hirshfeld A - neutral A')
plt.plot(x_grid, atom_B_hirshfeld - proatom_B, color=COLOUR_B, ls=':', label='Hirshfeld B - neutral B')
plt.axvline(bond_centre, color='k', ls=':'); plt.legend(fontsize=8); plt.xlabel('$x$'); plt.show()
```
ISA $q_B = -0.057$, Hirshfeld $-0.057$; $D_{\rm KL}(\rho_\text{mol}\|\rho_\text{pro})$ falls from 0.031 to 0.022.
"""),
]

write(OUT, cells)
