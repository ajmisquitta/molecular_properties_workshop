"""Build notebooks/1_introduction/I2_interaction_energies.ipynb.  Run: python notebooks/_build/build_I2.py

Conventions: every code cell is preceded by a short "what and why" note and followed by an **Analysis** cell;
exercises ("Your turn") have three collapsed blocks (Hint: what to do, Hint: code, Analysis); worked solutions
are at the end, in exercise order.
"""

from pathlib import Path

from nbtools import code, hint, md, solution, write

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "1_introduction" / "I2_interaction_energies.ipynb"
ANALYSIS = "Analysis (open after you have tried the exercise)"
cells = []

# =============================================================================
cells += [md(r"""
# Introduction 2: Electrostatic interaction energies from multipoles
## From point-charge sums to the multipole interaction formula

**Course:** Multipoles and Distributed Multipoles · **Author:** A. J. Misquitta, QMUL CEPQT

---

### Learning objectives

By the end of this notebook you will be able to

1. **derive** the electrostatic interaction energy of two charge distributions in terms of their multipole
   moments (for charges on a line);
2. **read off** the low-rank terms (charge–charge, charge–dipole, dipole–dipole, quadrupole–quadrupole, …) and
   their distance dependence;
3. **compare** the exact pairwise energy with the multipole series truncated at increasing rank;
4. **build and test** a distributed (DMA-like) model, with one expansion site per sub-unit;
5. **explain**, with the *convergence ratio*, why distributed models need far fewer ranks, and why the advantage
   grows with the size of the molecule.

**How to use this notebook.** Run the cells in order. After each result there is a short **Analysis** that says
what to notice. Cells marked **Your turn** ask you to write or change code; below each one are a hint in words, a
hint in code, and an analysis to open after you have tried it. Worked solutions are at the end.

*Builds directly on Introduction 1. Atomic units throughout: $e = m_e = \hbar = 4\pi\epsilon_0 = 1$; lengths in
bohr ($a_0$), energies in hartree ($E_h$); 1 m$E_h$ = 2.6255 kJ/mol.*
"""),
md(r"""
## Background

Introduction 1 showed that outside its *sphere of divergence* (SoD) the electrostatic **potential** of a
localised charge distribution can be written as a multipole series,

$$V(\mathbf r) = \sum_{l=0}^{\infty} \frac{Q_l}{r^{l+1}}\, P_l(\cos\theta) \qquad (r > R_\text{SoD}).$$

**Now we ask:** what is the electrostatic **energy** between two such distributions? Exactly, it is a double sum
over all pairs of charges,

$$U = \sum_{i \in A} \sum_{j \in B} \frac{q_i^A \, q_j^B}{|\mathbf r_i^A - \mathbf r_j^B|}.$$

For real molecules the "charges" are the nuclei and a continuous electron density, so this sum is a six-dimensional
integral that we do not want to evaluate at every geometry. The multipole expansion turns it into a short sum over
products of moments $Q_{l_A}^A Q_{l_B}^B$ — valid when the molecules are far enough apart.

> **This notebook works in the *linear geometry*:** molecule A is centred at the origin, molecule B at $R\hat z$,
> and all charges lie on the $z$ axis. The general case needs spherical harmonics and rotation matrices
> (Stone, *The Theory of Intermolecular Forces*, ch. 3), but every idea we meet here carries over unchanged.
"""),
md(r"""
### Set-up

**What:** imports and plotting defaults. **Why:** `comb` gives binomial coefficients, which appear in the
interaction formula; `ipywidgets` is used only by the explorer in Section 7.
"""),
code(r"""
import numpy as np
import matplotlib.pyplot as plt
from math import comb        # binomial coefficient C(n, k) = n! / (k! (n-k)!)
import ipywidgets as widgets

%matplotlib inline
plt.rcParams.update({'font.size': 12, 'axes.labelsize': 13, 'axes.titlesize': 13, 'figure.dpi': 100})

MILLIHARTREE = 1e3        # multiply an energy in hartree by this to get mE_h
"""),
]

# =============================================================================
cells += [md(r"""
## Section 1: The multipole interaction energy in the linear geometry

### Key result

For molecule A centred at the origin and molecule B centred at $z = R > 0$, with all charges on the $z$ axis,

$$\boxed{U = \sum_{l_A=0}^{\infty} \sum_{l_B=0}^{\infty}
  (-1)^{l_B} \binom{l_A + l_B}{l_A}
  \frac{Q_{l_A}^A \, Q_{l_B}^B}{R^{l_A + l_B + 1}}}
\qquad\text{with}\qquad Q_l = \sum_i q_i\, z_i^{\,l},$$

where each molecule's $z_i$ are measured from **its own centre**, and $\binom{n}{k} = n!/(k!(n-k)!)$.
Each term falls off as $R^{-(l_A + l_B + 1)}$: the higher the ranks, the shorter the range.

| $l_A$ | $l_B$ | Name | Term | Falls off as |
|---:|---:|:---|:---|:---|
| 0 | 0 | charge–charge | $+Q_0^A Q_0^B / R$ | $R^{-1}$ |
| 0 | 1 | charge–dipole | $-Q_0^A Q_1^B / R^2$ | $R^{-2}$ |
| 1 | 0 | dipole–charge | $+Q_1^A Q_0^B / R^2$ | $R^{-2}$ |
| 1 | 1 | dipole–dipole | $-2\,Q_1^A Q_1^B / R^3$ | $R^{-3}$ |
| 2 | 0 | quadrupole–charge | $+Q_2^A Q_0^B / R^3$ | $R^{-3}$ |
| 0 | 2 | charge–quadrupole | $+Q_0^A Q_2^B / R^3$ | $R^{-3}$ |
| 2 | 1 | quadrupole–dipole | $-3\,Q_2^A Q_1^B / R^4$ | $R^{-4}$ |
| 1 | 2 | dipole–quadrupole | $+3\,Q_1^A Q_2^B / R^4$ | $R^{-4}$ |
| 2 | 2 | quadrupole–quadrupole | $+6\,Q_2^A Q_2^B / R^5$ | $R^{-5}$ |

The collapsed cell below derives the result.
"""),
md(r"""
<details>
<summary><b>Derivation (click to expand)</b></summary>

**Step 1. Energy of A in the potential of B.** $U = \sum_{i \in A} q_i^A \, V_B(z_i^A)$, where $V_B$ is the potential
of molecule B evaluated at each charge of A.

**Step 2. Multipole series for $V_B$.** B is centred at $z = R$. A point $z$ of A lies at distance $R - z$ from B's
centre, in the $-z$ direction as seen from B. The polar angle is therefore $\theta = \pi$, and
$P_{l}(\cos\pi) = P_l(-1) = (-1)^{l}$:

$$V_B(z) = \sum_{l_B} \frac{(-1)^{l_B}\, Q_{l_B}^B}{(R - z)^{l_B+1}}.$$

**Step 3. Expand in powers of $z/R$.** The binomial series $(1 - x)^{-n} = \sum_{k\ge0} \binom{n+k-1}{k} x^k$ with
$x = z/R$ and $n = l_B + 1$ gives

$$\frac{1}{(R - z)^{l_B+1}} = \frac{1}{R^{l_B+1}} \sum_{l_A=0}^{\infty} \binom{l_A + l_B}{l_A} \left(\frac{z}{R}\right)^{l_A}.$$

The series converges only for $|z| < R$. Combined with the condition that $V_B$'s own series converges, the
whole expansion is valid when the two spheres of divergence do not overlap:
$R > R_\text{SoD}^A + R_\text{SoD}^B$.

**Step 4. Sum over the charges of A.** The only part that depends on $i$ is $q_i^A (z_i^A)^{l_A}$, whose sum is the
moment $Q_{l_A}^A$:

$$U = \sum_{l_A, l_B} (-1)^{l_B} \binom{l_A+l_B}{l_A} \frac{Q_{l_A}^A\,Q_{l_B}^B}{R^{l_A+l_B+1}}.$$

**On-axis moments and Legendre moments.** For a charge on the $z$ axis, $z_i^{\,l} = r_i^l P_l(\cos\theta_i)$,
because $\cos\theta_i = \pm1$ and $P_l(\pm1) = (\pm1)^l$. So $Q_l = \sum_i q_i z_i^l$ is exactly the Legendre moment of
Introduction 1.

**Where the sign $(-1)^{l_B}$ comes from.** A sits on the $-z$ side of B, so A "sees" the odd moments of B with
reversed sign. Example: a positive charge at the origin and a dipole at $z = R$ pointing along $+z$ (positive end
further away). The negative end is nearer, so the energy is negative: $-Q_0^A Q_1^B / R^2$.

</details>
"""),
md(r"""
### The three functions used throughout

**What:** three short functions.

* `axial_moments(charges, positions, L_max)` returns $Q_0 \dots Q_{L_\text{max}}$ about the origin of `positions`.
* `multipole_energy(moments_A, moments_B, separation, L_max)` evaluates the boxed formula, keeping every term
  with $l_A \le L_\text{max}$ and $l_B \le L_\text{max}$.
* `exact_energy(charges_A, positions_A, charges_B, positions_B)` is the direct pairwise sum (the reference).

**Why:** with these three we can compare "truth" with the multipole model for any arrangement of charges on a line.
The last lines test them on the simplest case: a charge and a small dipole.
"""),
code(r"""
def axial_moments(charges, positions, L_max):
    '''
    Multipole moments of point charges on the z axis:  Q_l = sum_i q_i * z_i**l,  l = 0 ... L_max.

    `positions` must be measured from the chosen expansion centre (for molecule B: z - R).
    Returns a numpy array of length L_max + 1.
    '''
    moments = np.zeros(L_max + 1)
    for charge, z in zip(charges, positions):
        for l in range(L_max + 1):
            moments[l] += charge * z**l
    return moments


def multipole_energy(moments_A, moments_B, separation, L_max):
    '''
    Interaction energy (hartree) of two axial multipole expansions, A at z = 0 and B at z = separation:

        U = sum_{lA, lB <= L_max}  (-1)**lB * C(lA + lB, lA) * Q_lA^A * Q_lB^B / R**(lA + lB + 1)
    '''
    energy = 0.0
    for l_A in range(L_max + 1):
        for l_B in range(L_max + 1):
            coefficient = (-1)**l_B * comb(l_A + l_B, l_A)
            energy += coefficient * moments_A[l_A] * moments_B[l_B] / separation**(l_A + l_B + 1)
    return energy


def exact_energy(charges_A, positions_A, charges_B, positions_B):
    '''Exact electrostatic energy (hartree): sum over all pairs q_i q_j / |z_j - z_i| (global positions).'''
    energy = 0.0
    for charge_i, z_i in zip(charges_A, positions_A):
        for charge_j, z_j in zip(charges_B, positions_B):
            energy += charge_i * charge_j / abs(z_j - z_i)
    return energy


# A quick test: unit charge at the origin, and a dipole (+1 at R+0.1, -1 at R-0.1) at R = 10.
moments_test_dipole = axial_moments([+1, -1], [+0.1, -0.1], L_max=3)        # about the dipole's own centre
moments_test_charge = axial_moments([1], [0.0], L_max=3)
print("dipole moments Q_0..Q_3:", moments_test_dipole)
print("exact energy     :", exact_energy([1], [0.0], [+1, -1], [10.1, 9.9]))
print("multipole, L = 1 :", multipole_energy(moments_test_charge, moments_test_dipole, 10.0, L_max=1))
print("multipole, L = 3 :", multipole_energy(moments_test_charge, moments_test_dipole, 10.0, L_max=3))
"""),
md(r"""
**Analysis.** The test dipole has $Q_1 = 0.2$ and $Q_3 = 0.002$; its even moments vanish. The exact energy,
$-2.0002\times10^{-3}\,E_h$, is negative: the negative end of the dipole faces the positive charge, as the sign
$(-1)^{l_B}$ predicts. The dipole term alone, $-Q_0Q_1/R^2 = -0.002$, is already within 0.01 %; adding the octupole
term $-Q_0Q_3/R^4$ leaves a difference of only $2\times10^{-10}$. The series converges this quickly because the
dipole is tiny compared with the distance (convergence ratio $0.1/10 = 0.01$).
"""),
md(r"""
### How fast does each term fall off?

**What:** plot $|(-1)^{l_B}\binom{l_A+l_B}{l_A}| / R^{l_A+l_B+1}$, the size of each term for unit moments.
**Why:** this shows which terms matter at long range (the lowest non-zero ranks) and why many ranks are needed at
short range, where all terms are of similar size.
"""),
code(r"""
separations_plot = np.logspace(np.log10(1.5), np.log10(20), 300)     # R from 1.5 to 20 bohr

term_list = [   # (l_A, l_B, name, colour, line style)
    (0, 0, 'charge–charge',       'tab:red',    '-'),
    (0, 1, 'charge–dipole',       'tab:orange', '--'),
    (1, 1, 'dipole–dipole',       'tab:olive',  '-.'),
    (2, 0, 'quadrupole–charge',   'tab:green',  ':'),
    (1, 2, 'dipole–quadrupole',   'tab:blue',   '-'),
    (2, 2, 'quad–quad',           'tab:purple', '--'),
    (3, 3, 'octupole–octupole',   'tab:gray',   '-.'),
]

fig, ax = plt.subplots(figsize=(9, 5.5))
for l_A, l_B, name, colour, style in term_list:
    coefficient = (-1)**l_B * comb(l_A + l_B, l_A)
    ax.loglog(separations_plot, abs(coefficient) / separations_plot**(l_A + l_B + 1), style, color=colour, lw=2,
              label=rf'$l_A={l_A}, l_B={l_B}$ ({name}) $\propto R^{{-{l_A + l_B + 1}}}$')
ax.axvline(4.0, color='k', ls=':', lw=1.5, alpha=0.6)
ax.text(4.1, 1e-5, 'typical contact', fontsize=9)
ax.set_xlabel('Separation $R$ (bohr)')
ax.set_ylabel(r'$|U_{l_A l_B}|$ for unit moments (a.u.)')
ax.set_title('Distance dependence of each multipole–multipole term')
ax.legend(fontsize=9, loc='lower left');  ax.grid(True, which='both', alpha=0.3)
plt.tight_layout();  plt.show()
"""),
md(r"""
**Analysis.** On a log–log plot each term is a straight line of slope $-(l_A + l_B + 1)$. At $R = 20$ bohr the
charge–charge term is about $4\times10^{6}$ times larger than the octupole–octupole term, even though the latter
carries a coefficient $\binom{6}{3} = 20$. Near contact ($R \approx 4$) the lines are much closer together, and the
binomial coefficients, which grow with rank, partly cancel the extra powers of $1/R$: there, truncating the series
early is risky. For neutral molecules without a dipole ($Q_0 = Q_1 = 0$) the first surviving term is
quadrupole–quadrupole, $\propto R^{-5}$.
"""),
md(r"""
> **Exercise 1.1 (Your turn).** Check two lines of the table. (a) Print the coefficient
> $(-1)^{l_B}\binom{l_A+l_B}{l_A}$ for $l_A, l_B = 0 \dots 3$ as a $4\times4$ array and compare with the table.
> (b) Put a small dipole at the origin (charges $\mp1$ at $z = \mp0.05$, positive end towards $+z$) and an identical
> dipole at $z = R = 8$. Compute the exact energy and the dipole–dipole term. Is the pair attractive or repulsive,
> and why?
"""),
code(r"""
# Your turn (Exercise 1.1)
"""),
hint(r"""
**What to do.** (a) Loop over `l_A` and `l_B` from 0 to 3 and store the coefficient in a 4×4 array (rows: $l_A$,
columns: $l_B$). (b) Make the charges and positions of the two dipoles (A about 0, B about 8). B's moments must be
computed with positions measured from *its own* centre, which here are the same offsets as for A. Compare
`exact_energy` with `multipole_energy(..., L_max=1)`.

**Useful objects.** `comb(n, k)`; `axial_moments(charges, positions, L_max)`; `multipole_energy`; `exact_energy`.
""", label="Hint: what to do"),
hint(r"""
```python
coefficients = np.array([[(-1)**l_B * comb(l_A + l_B, l_A) for l_B in range(4)] for l_A in range(4)])
print(coefficients)

dipole_charges, dipole_offsets = [-1, +1], [-0.05, +0.05]       # positive end towards +z
moments_dipole = axial_moments(dipole_charges, dipole_offsets, L_max=3)
separation = 8.0
U_exact = exact_energy(dipole_charges, dipole_offsets, dipole_charges, [separation + z for z in dipole_offsets])
U_dipole_dipole = multipole_energy(moments_dipole, moments_dipole, separation, L_max=1)
print(U_exact, U_dipole_dipole)
```
""", label="Hint: code"),
hint(r"""
(a) The first row is $+1, -1, +1, -1$ (the sign alternates with $l_B$) and the diagonal is $1, -2, 6, -20$: the
table's dipole–dipole coefficient is $-2$ and its quadrupole–quadrupole coefficient $+6$. Apart from the sign, the
array is Pascal's triangle read along anti-diagonals.

(b) Two dipoles pointing the same way along the line ("head to tail") attract: $U = -2\mu^2/R^3 =
-2(0.1)^2/512 = -3.9\times10^{-5}\,E_h$, and the exact sum agrees to better than 0.1 %. The positive end of A faces the
negative end of B. Turning one dipole round changes the sign of its $Q_1$, and the energy becomes positive.
""", label=ANALYSIS),
]

# =============================================================================
cells += [md(r"""
## Section 2: The pseudo-molecules

We use two identical, neutral "molecules", each made of **four point charges on the $z$ axis** arranged as two
opposed local dipoles (the sketch below makes this concrete).

* Each molecule has two **sub-units** centred at $\pm b$ from the molecular centre; $b$ sets the size of the molecule.
* Each sub-unit is a pair of equal and opposite charges $\pm q$ at $\pm\delta$ from the sub-unit centre.

$$\text{sub-unit 1 (at } -b\text{)}:\ +q \text{ at } -b-\delta,\ -q \text{ at } -b+\delta \qquad
\text{sub-unit 2 (at } +b\text{)}:\ -q \text{ at } +b-\delta,\ +q \text{ at } +b+\delta$$

**Global moments** (verified below): $Q_0 = 0$, $Q_1 = 0$, $Q_2 = 8qb\delta \ne 0$. The leading moment is a
quadrupole, so the leading interaction falls off as $R^{-5}$.

### Two models of the same molecule

| Model | Expansion sites | Sphere of divergence of each site |
|:---|:---|:---|
| **Single-centre** | one, at the molecular centre | $b + \delta$ |
| **Distributed (DMA-like)** | two, at the sub-unit centres $\pm b$ | $\delta$ |

**Why these molecules?** They are the simplest model of a real molecule: zero charge and dipole but a quadrupole,
like N$_2$ or CO$_2$, built from small polar pieces, like the bonds of a real molecule. The ratio $b/\delta$ lets us
make the molecule "large" compared with its pieces, which is the regime in which distributed models shine.
"""),
md(r"""
**What:** the molecular parameters and a function that returns the charges and positions of a pseudo-molecule
centred anywhere on the axis. **Why:** we will need many copies (molecule B at many separations, molecules of
different sizes), so we build them from one function rather than typing positions by hand.
"""),
code(r"""
half_length_b          = 1.5    # distance of each sub-unit from the molecular centre (bohr)
local_half_width_delta = 0.3    # distance of each charge from its sub-unit centre (bohr)
charge_q               = 1.0    # charge magnitude (e)


def pseudo_molecule(centre, half_length_b, local_half_width_delta, charge_q=1.0):
    '''Charges and global z positions of the four-charge pseudo-molecule centred at `centre`.'''
    b, delta = half_length_b, local_half_width_delta
    positions = [centre - b - delta, centre - b + delta, centre + b - delta, centre + b + delta]
    charges   = [+charge_q,          -charge_q,          -charge_q,          +charge_q]
    return charges, positions


charges_A, positions_A = pseudo_molecule(0.0, half_length_b, local_half_width_delta, charge_q)
L_MAX = 10
moments_A = axial_moments(charges_A, positions_A, L_MAX)    # single-centre moments about A's centre (z = 0)

print("Molecule A:")
for charge, z in zip(charges_A, positions_A):
    print(f"   q = {charge:+.1f} e  at  z = {z:+.2f} bohr")
print("\nSingle-centre moments Q_l of A:")
for l in range(6):
    print(f"   Q_{l} = {moments_A[l]:9.4f}")
print(f"\n8 q b delta = {8 * charge_q * half_length_b * local_half_width_delta:.4f}   (expected Q_2)")

sod_radius_single_centre = half_length_b + local_half_width_delta   # farthest charge from the molecular centre
sod_radius_site          = local_half_width_delta                   # farthest charge from a sub-unit centre
print(f"\nSphere of divergence: single centre {sod_radius_single_centre:.2f} bohr, each DMA site {sod_radius_site:.2f} bohr")
"""),
md(r"""
**Analysis.** All odd moments vanish: the molecule is unchanged by $z \to -z$, so $\sum_i q_i z_i^l = 0$ for odd $l$.
$Q_2 = 3.6 = 8qb\delta$ as expected, and $Q_4 = 16.85$ is *larger* than $Q_2$: for this "long" molecule the moments
grow with rank, roughly as $(b+\delta)^l$. They are useful only because they are divided by $R^{l+1}$, so the series
converges only when $R$ is well beyond $b+\delta$. The DMA site spheres are six times smaller than the single-centre
sphere.
"""),
md(r"""
**What:** a sketch of the two molecules at $R = 7$ bohr, with the DMA sites and both kinds of sphere of divergence
(drawn as bars on the axis). **Why:** the rest of the notebook is about which of these spheres must not overlap.
"""),
code(r"""
separation_sketch = 7.0
charges_B_sketch, positions_B_sketch = pseudo_molecule(separation_sketch, half_length_b, local_half_width_delta, charge_q)

fig, ax = plt.subplots(figsize=(13, 4.5))
for charges, positions in [(charges_A, positions_A), (charges_B_sketch, positions_B_sketch)]:
    for charge, z in zip(charges, positions):
        ax.scatter(z, 0, s=300, c='crimson' if charge > 0 else 'steelblue', edgecolors='k', zorder=5)
        ax.annotate(f'{charge:+.0f}', (z, 0.08), ha='center', va='bottom', fontsize=10)

site_positions = [-half_length_b, +half_length_b, separation_sketch - half_length_b, separation_sketch + half_length_b]
ax.scatter(site_positions, [0] * 4, s=80, marker='+', c='darkgreen', linewidth=2.5, zorder=6, label='DMA sites')
for site in site_positions:      # DMA sphere of divergence of each site: radius delta
    ax.annotate('', (site + local_half_width_delta, -0.12), (site - local_half_width_delta, -0.12),
                arrowprops=dict(arrowstyle='<->', color='green', lw=2))
for centre in [0, separation_sketch]:   # single-centre sphere of divergence: radius b + delta
    ax.annotate('', (centre + sod_radius_single_centre, -0.32), (centre - sod_radius_single_centre, -0.32),
                arrowprops=dict(arrowstyle='<->', color='purple', lw=2))
ax.text(-half_length_b, -0.22, r'$2\delta$', ha='center', color='green')
ax.text(0, -0.42, r'$2(b+\delta)$', ha='center', color='purple')
ax.annotate('', (separation_sketch, 0.28), (0, 0.28), arrowprops=dict(arrowstyle='<->', lw=2))
ax.text(separation_sketch / 2, 0.33, f'$R = {separation_sketch}$ bohr', ha='center')
ax.text(0, 0.45, 'molecule A', ha='center', bbox=dict(fc='lightyellow'))
ax.text(separation_sketch, 0.45, 'molecule B', ha='center', bbox=dict(fc='lightyellow'))
ax.axhline(0, c='k', lw=0.6, alpha=0.4);  ax.set_ylim(-0.55, 0.55);  ax.set_yticks([])
ax.set_xlabel('$z$ (bohr)');  ax.legend(loc='upper right', fontsize=9)
ax.set_title(rf'Two pseudo-molecules ($b = {half_length_b}$, $\delta = {local_half_width_delta}$)')
plt.tight_layout();  plt.show()

print(f"Single-centre series valid for R > 2(b + delta) = {2 * sod_radius_single_centre:.2f} bohr")
print(f"DMA, closest site pair (separation R - 2b) valid for R - 2b > 2 delta, i.e. R > {2*half_length_b + 2*local_half_width_delta:.2f} bohr")
"""),
md(r"""
**Analysis.** Both conditions give the same minimum separation, $R = 3.6$ bohr, which is also where the outer charge
of A ($+q$ at $z = 1.8$) meets the inner charge of B. So distributing the expansion does **not** let us go closer.
What it changes is how *fast* the series converges at a given $R$: at $R = 7$ the purple bars nearly touch, while
the green bars are far apart. Section 5 makes this quantitative.
"""),
md(r"""
> **Exercise 2.1 (Your turn).** The global moments can be rebuilt from the site moments. Moving a moment set from a
> site at $z_s$ to the origin uses the binomial theorem, $(z_s + z')^l = \sum_k \binom{l}{k} z_s^{\,l-k} z'^{\,k}$:
>
> $$Q_l(\text{origin}) = \sum_{\text{sites } s} \sum_{k=0}^{l} \binom{l}{k}\, z_s^{\,l-k}\, Q_k(s).$$
>
> Compute the moments of the two sub-units about their own centres, shift them to the origin, add, and compare with
> `moments_A`. Which site moment produces the global quadrupole?
"""),
code(r"""
# Your turn (Exercise 2.1)
"""),
hint(r"""
**What to do.** Sub-unit 1 has charges $+q, -q$ at $-\delta, +\delta$ about its centre $z_s = -b$; sub-unit 2 has
$-q, +q$ at $-\delta, +\delta$ about $z_s = +b$. Get each set of site moments with `axial_moments`, then apply the
shift formula for every $l$ and add the two sites.

**Useful objects.** `axial_moments`, `comb(l, k)`, `moments_A` (the answer to compare with), `L_MAX`.
""", label="Hint: what to do"),
hint(r"""
```python
def shift_moments(site_moments, site_position):
    L_max = len(site_moments) - 1
    return np.array([sum(comb(l, k) * site_position**(l - k) * site_moments[k] for k in range(l + 1))
                     for l in range(L_max + 1)])

b, delta, q = half_length_b, local_half_width_delta, charge_q
moments_site_1 = axial_moments([+q, -q], [-delta, +delta], L_MAX)
moments_site_2 = axial_moments([-q, +q], [-delta, +delta], L_MAX)
rebuilt = shift_moments(moments_site_1, -b) + shift_moments(moments_site_2, +b)
print(np.allclose(rebuilt, moments_A), rebuilt[:5])
```
""", label="Hint: code"),
hint(r"""
The rebuilt moments agree with `moments_A` to rounding error at every rank: a distributed model always carries the
same total moments. Each site has a dipole ($\mp 2q\delta$) and an octupole, but no charge or quadrupole. The global
quadrupole comes entirely from the $k = 1$ term, $\binom{2}{1} z_s Q_1(s) = 2(\mp b)(\mp 2q\delta) = 4qb\delta$ per
site: two opposed dipoles displaced from each other make a quadrupole. This is how real molecules get large
quadrupoles from polar bonds.
""", label=ANALYSIS),
]

# =============================================================================
cells += [md(r"""
## Section 3: The exact interaction energy

**What:** sum all $4\times4 = 16$ charge pairs for separations from 4 to 20 bohr, and compare with the
leading (quadrupole–quadrupole) term alone. **Why:** the exact sum is the reference against which every model is
judged. We start the grid at 4 bohr because at $R = 3.6$ two like charges coincide and the energy is infinite.
"""),
code(r"""
separations = np.linspace(4.0, 20.0, 401)        # centre-to-centre separation R (bohr), steps of 0.04
energy_exact = np.array([
    exact_energy(charges_A, positions_A, *pseudo_molecule(R, half_length_b, local_half_width_delta, charge_q))
    for R in separations])
# (the * unpacks the (charges, positions) pair returned by pseudo_molecule into the last two arguments)

leading_term = 6 * moments_A[2]**2 / separations**5         # quadrupole-quadrupole, +6 Q2^2 / R^5

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ax = axes[0]
ax.plot(separations, energy_exact * MILLIHARTREE, 'k-', lw=2.5, label='exact')
ax.plot(separations, leading_term * MILLIHARTREE, 'b--', lw=1.8, label=r'$6Q_2^2/R^5$ only')
ax.set_ylim(0, 200);  ax.set_xlabel('Separation $R$ (bohr)');  ax.set_ylabel(r'$U$ (m$E_h$)')
ax.set_title('Exact interaction energy');  ax.legend();  ax.grid(True, alpha=0.3)
ax = axes[1]
ax.loglog(separations, energy_exact, 'k-', lw=2.5, label='exact')
ax.loglog(separations, leading_term, 'b--', lw=1.8, label=r'$6Q_2^2/R^5$ (slope $-5$)')
ax.set_xlabel('$R$ (bohr)');  ax.set_ylabel('$U$ (hartree)')
ax.set_title('Log–log: approach to the $R^{-5}$ law');  ax.legend();  ax.grid(True, which='both', alpha=0.3)
plt.tight_layout();  plt.show()

for R in (4.0, 5.0, 7.0, 10.0, 15.0, 20.0):
    U = np.interp(R, separations, energy_exact)
    print(f"R = {R:5.1f}:  U_exact = {U*MILLIHARTREE:10.4f} mE_h   ratio to 6Q2^2/R^5 = {U / (6*moments_A[2]**2/R**5):6.3f}")
"""),
md(r"""
**Analysis.** The two identical, parallel quadrupoles repel at every separation. At long range the exact
energy approaches the leading term, but slowly: the ratio is 1.28 at 10 bohr and still 1.06 at 20 bohr, because the
molecules are long and the higher terms ($R^{-7}, R^{-9}, \dots$) carry large moments. At short range the leading term
is useless: at $R = 5$ the exact energy is 3.6 times larger, and at $R = 4$ about 15 times. This is the regime where
we must decide how many ranks to keep, and where distributed models help.
"""),
]

# =============================================================================
cells += [md(r"""
## Section 4: The single-centre model

Each molecule is represented by **one site** at its centre, carrying $Q_0, Q_1, \dots, Q_L$. B is a translated copy
of A, so its moments about its own centre equal `moments_A`.

**What to watch:** at large $R$ the series converges with a few ranks; close to $R = 2(b+\delta) = 3.6$ bohr many
ranks are needed; inside, the series diverges.

**What the code does:** for each rank $L$ in `ranks_single_centre` and each separation it calls `multipole_energy`
(terms with $l_A, l_B \le L$), then plots the energies and their relative error
$|U_\text{model} - U_\text{exact}|/|U_\text{exact}|$ on a log scale.
"""),
code(r"""
ranks_single_centre = [2, 4, 6, 8]
moments_B = moments_A.copy()          # B is a translated copy of A, so its moments about its own centre are the same

energy_single_centre = {L: np.array([multipole_energy(moments_A, moments_B, R, L) for R in separations])
                        for L in ranks_single_centre}

colours_single_centre = ['tab:blue', 'tab:green', 'tab:orange', 'tab:red']
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
ax = axes[0]
ax.plot(separations, energy_exact * MILLIHARTREE, 'k-', lw=3, label='exact', zorder=5)
for L, colour in zip(ranks_single_centre, colours_single_centre):
    ax.plot(separations, energy_single_centre[L] * MILLIHARTREE, '--', color=colour, lw=1.8, label=f'single centre, $L={L}$')
ax.set_ylim(0, 200);  ax.set_xlim(4, 18)
ax.set_xlabel('Separation $R$ (bohr)');  ax.set_ylabel(r'$U$ (m$E_h$)');  ax.legend(fontsize=9);  ax.grid(True, alpha=0.3)
ax.set_title('Single-centre multipole energy')
ax = axes[1]
for L, colour in zip(ranks_single_centre, colours_single_centre):
    relative_error = np.abs(energy_single_centre[L] - energy_exact) / np.abs(energy_exact)
    ax.semilogy(separations, relative_error, '--', color=colour, lw=2, label=f'$L={L}$')
ax.set_xlim(4, 18);  ax.set_ylim(1e-7, 2)
ax.set_xlabel('Separation $R$ (bohr)');  ax.set_ylabel('relative error');  ax.legend(fontsize=9);  ax.grid(True, alpha=0.3)
ax.set_title('Relative error, single centre')
plt.tight_layout();  plt.show()

separation_test = 2 * sod_radius_single_centre + 1.0          # 1 bohr beyond the divergence limit
energy_exact_test = exact_energy(charges_A, positions_A,
                                 *pseudo_molecule(separation_test, half_length_b, local_half_width_delta, charge_q))
print(f"At R = {separation_test:.2f} bohr: exact U = {energy_exact_test*MILLIHARTREE:.3f} mE_h")
for L in ranks_single_centre:
    U = multipole_energy(moments_A, moments_B, separation_test, L)
    print(f"   L = {L}:  U = {U*MILLIHARTREE:8.3f} mE_h   error = {100*abs(U - energy_exact_test)/energy_exact_test:5.1f} %")
"""),
md(r"""
**Analysis.** At $R = 4.6$ bohr, one bohr outside the divergence limit, the series converges, but slowly:
the error is 80 % with $L = 2$ (the quadrupole–quadrupole term alone), 47 % with $L = 4$ and still 11 % with $L = 8$.
Every step $L \to L+2$ removes about half of the remaining error there. Further out the curves fall steeply, yet even
at $R = 10$ bohr the $L = 4$ model is 2 % in error. The single-centre model works, but only well outside the molecule,
because its moments grow with rank as $(b+\delta)^l$.
"""),
md(r"""
> **Exercise 4.1 (Your turn).** `multipole_energy` keeps every term with $l_A \le L$ **and** $l_B \le L$ (a square
> of terms). Another common choice keeps the terms with $l_A + l_B \le n$ (a triangle), so that every term falling
> off faster than $R^{-(n+1)}$ is dropped consistently. Write `multipole_energy_by_power(moments_A, moments_B, R, n_max)`
> and compare the two schemes at $R = 6$ bohr: which is more accurate for a given number of terms?
"""),
code(r"""
# Your turn (Exercise 4.1)
"""),
hint(r"""
**What to do.** Copy `multipole_energy`, but loop over `l_A` from 0 to `n_max` and `l_B` from 0 to `n_max - l_A`.
Then, at $R = 6$, print the relative error and the number of terms for the square scheme ($L = 2, 4, 6, 8$:
$(L+1)^2$ terms) and for the triangle scheme ($n = 4, 6, 8, 10$: $(n+1)(n+2)/2$ terms).

**Useful objects.** `moments_A`, `moments_B` (both go up to rank `L_MAX` = 10), `exact_energy`, `pseudo_molecule`.
""", label="Hint: what to do"),
hint(r"""
```python
def multipole_energy_by_power(moments_A, moments_B, separation, n_max):
    energy = 0.0
    for l_A in range(n_max + 1):
        for l_B in range(n_max - l_A + 1):
            energy += (-1)**l_B * comb(l_A + l_B, l_A) * moments_A[l_A] * moments_B[l_B] / separation**(l_A + l_B + 1)
    return energy

R = 6.0
U_ref = exact_energy(charges_A, positions_A, *pseudo_molecule(R, half_length_b, local_half_width_delta, charge_q))
for L in (2, 4, 6, 8):
    print("square  ", L, (L + 1)**2, abs(multipole_energy(moments_A, moments_B, R, L) / U_ref - 1))
for n in (4, 6, 8, 10):
    print("triangle", n, (n + 1) * (n + 2) // 2, abs(multipole_energy_by_power(moments_A, moments_B, R, n) / U_ref - 1))
```
""", label="Hint: code"),
hint(r"""
At $R = 6$ the square scheme is the more accurate for a given number of terms: 25 terms
($L = 4$) give 16 %, while the triangle needs 45 terms ($n = 8$) to reach 11 %, and with 28 terms ($n = 6$) it is at
25 %. The triangle with $n = 2L$ contains every term of the square plus more, so it is better for a given *highest
moment squared*, but many of its extra terms (such as $(l_A, l_B) = (8, 0)$) vanish here because $Q_0 = 0$.

The triangle is still the *consistent* choice: it keeps every term up to a given power of $1/R$, so its error
falls off at long range as a definite power of $R$. Neither scheme cures slow convergence; for that we need a
smaller convergence ratio, which is what Section 5 provides.
""", label=ANALYSIS),
]

# =============================================================================
cells += [md(r"""
## Section 5: The distributed (DMA-like) model

Now **each sub-unit** is expanded about its own centre (a "site"), with local moments and a small local sphere of
divergence $\delta$. The energy is a **sum over all pairs of sites**:

$$U_\text{DMA} = \sum_{s \in A} \sum_{t \in B} U_\text{mult}\bigl(Q^{(s)}, Q^{(t)}, R_{st}\bigr),
\qquad R_{st} = z_t - z_s.$$

| Pair | Separation $R_{st}$ |
|:---|:---|
| A1 (at $-b$) – B1 (at $R-b$) | $R$ |
| A1 – B2 (at $R+b$) | $R + 2b$ |
| A2 (at $+b$) – B1 | $R - 2b$ ← **closest pair** |
| A2 – B2 | $R$ |

Each pair's series converges if the two site spheres do not overlap, $R_{st} > 2\delta$. The closest pair sets the
limit, $R > 2b + 2\delta$: the same as before. But the *convergence ratio* of that pair (the sum of the two site radii
divided by their separation) is much smaller than for the single centre:

$$\rho_\text{single} = \frac{2(b+\delta)}{R}, \qquad \rho_\text{DMA} = \frac{2\delta}{R - 2b}.$$

The terms of each series shrink roughly as $\rho^{\,l_A + l_B}$, so a smaller $\rho$ means fewer ranks.
"""),
md(r"""
**What:** a general function for the energy of two **site models**. A site model is a list of sites, each with a
position, its local moments and its sphere-of-divergence radius. The single-centre model is the special case with one
site, so the same function handles both. It returns `nan` when any pair of site spheres overlaps (the series would
diverge). **Why:** one tested function for both models avoids copy-and-paste errors and makes the comparison fair.
"""),
code(r"""
def site_model_energy(sites_A, sites_B, L_max):
    '''
    Electrostatic energy (hartree) of two site models on the z axis.

    sites_A, sites_B : lists of (position, moments, sod_radius); positions are global z coordinates,
                       and every site of B must lie at larger z than every site of A.
    Returns nan if any pair of site spheres overlaps (the multipole series would diverge).
    '''
    energy = 0.0
    for position_s, moments_s, radius_s in sites_A:
        for position_t, moments_t, radius_t in sites_B:
            pair_separation = position_t - position_s
            if pair_separation <= radius_s + radius_t:
                return np.nan
            energy += multipole_energy(moments_s, moments_t, pair_separation, L_max)
    return energy


def single_centre_sites(centre, half_length_b, local_half_width_delta, charge_q, L_max=L_MAX):
    '''One site at the molecular centre carrying the global moments.'''
    charges, offsets = pseudo_molecule(0.0, half_length_b, local_half_width_delta, charge_q)   # positions about the centre
    return [(centre, axial_moments(charges, offsets, L_max), half_length_b + local_half_width_delta)]


def dma_sites(centre, half_length_b, local_half_width_delta, charge_q, L_max=L_MAX):
    '''Two sites, one per sub-unit, each carrying the moments of its own pair of charges.'''
    offsets = [-local_half_width_delta, +local_half_width_delta]
    moments_site_1 = axial_moments([+charge_q, -charge_q], offsets, L_max)   # sub-unit at centre - b
    moments_site_2 = axial_moments([-charge_q, +charge_q], offsets, L_max)   # sub-unit at centre + b
    return [(centre - half_length_b, moments_site_1, local_half_width_delta),
            (centre + half_length_b, moments_site_2, local_half_width_delta)]


sites_A_dma = dma_sites(0.0, half_length_b, local_half_width_delta, charge_q)
print("Local moments of the two DMA sites of A (l = 0 ... 4):")
for l in range(5):
    print(f"   l = {l}:  site 1 {sites_A_dma[0][1][l]:+9.5f}   site 2 {sites_A_dma[1][1][l]:+9.5f}")
print(f"\nExpected: odd l: -/+ 2 q delta^l (site 1 / site 2); even l: 0.   2 q delta = {2*charge_q*local_half_width_delta:.3f}")
"""),
md(r"""
**Analysis.** Each site is a local dipole ($\mp 0.6$) plus a small octupole ($\mp 0.054$); its charge and quadrupole
vanish. The site moments are **small** and decrease with rank as $\delta^l$, whereas the single-centre moments grow as
$(b+\delta)^l$. Small, rapidly decreasing moments are the signature of a good distributed model.
"""),
md(r"""
**What:** the energy of the distributed model at ranks $L = 1, 2, 3$ and its relative error, beside the
single-centre results. **Why:** this is the central comparison of the notebook.
"""),
code(r"""
ranks_dma = [1, 2, 3]
energy_dma = {L: np.array([site_model_energy(sites_A_dma, dma_sites(R, half_length_b, local_half_width_delta, charge_q), L)
                           for R in separations])
              for L in ranks_dma}

colours_dma = ['tomato', 'darkorange', 'green']
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
ax = axes[0]
ax.plot(separations, energy_exact * MILLIHARTREE, 'k-', lw=3.5, label='exact', zorder=10)
ax.plot(separations, energy_single_centre[4] * MILLIHARTREE, 'b--', lw=2, label='single centre, $L=4$')
for L, colour in zip(ranks_dma, colours_dma):
    ax.plot(separations, energy_dma[L] * MILLIHARTREE, '-.', color=colour, lw=2, label=f'DMA, $L={L}$')
ax.set_ylim(0, 200);  ax.set_xlim(4, 18)
ax.set_xlabel('Separation $R$ (bohr)');  ax.set_ylabel(r'$U$ (m$E_h$)');  ax.legend(fontsize=9);  ax.grid(True, alpha=0.3)
ax.set_title('Exact, single-centre and DMA energies')
ax = axes[1]
for L, colour in zip(ranks_single_centre, colours_single_centre):
    ax.semilogy(separations, np.abs(energy_single_centre[L] - energy_exact) / energy_exact, '--', color=colour,
                lw=1.6, alpha=0.8, label=f'single centre $L={L}$')
for L, colour in zip(ranks_dma, colours_dma):
    ax.semilogy(separations, np.abs(energy_dma[L] - energy_exact) / energy_exact, ':' if L == 2 else '-', color=colour,
                lw=3 if L == 2 else 2, label=f'DMA $L={L}$' + (' (same as $L=1$)' if L == 2 else ''))
ax.set_xlim(4, 18);  ax.set_ylim(1e-9, 5)
ax.set_xlabel('Separation $R$ (bohr)');  ax.set_ylabel('relative error');  ax.legend(fontsize=8, ncol=2);  ax.grid(True, alpha=0.3)
ax.set_title('Relative error: single centre (dashed) and DMA (solid)')
plt.tight_layout();  plt.show()

for R in (4.6, 6.0, 10.0):
    i = np.argmin(abs(separations - R))
    print(f"R = {separations[i]:5.2f}: errors   single centre L=8: {abs(energy_single_centre[8][i]/energy_exact[i]-1):.1e}"
          f"   DMA L=1: {abs(energy_dma[1][i]/energy_exact[i]-1):.1e}   L=2: {abs(energy_dma[2][i]/energy_exact[i]-1):.1e}"
          f"   L=3: {abs(energy_dma[3][i]/energy_exact[i]-1):.1e}")
"""),
md(r"""
**Analysis.** The distributed model needs **odd** ranks: its sites carry only dipoles and octupoles, so
$L = 2$ adds nothing to $L = 1$. With dipoles only ($L = 1$, four dipole–dipole terms) the model is crude: 15 % at
4.6 bohr and still 1 % at 10 bohr. The long-range part of the error comes from the missing site octupoles: without
them the model has the wrong global hexadecapole ($Q_4$; see Exercise 2.1 for how site moments make global ones).

Adding the octupoles ($L = 3$) changes the picture. The DMA model is then more accurate than the single-centre model
with $L = 8$ out to about 12 bohr: 1 % against 11 % at 4.6 bohr, $8\times10^{-4}$ against $8\times10^{-3}$ at 6
bohr, with only two non-zero moments per site. Beyond 12 bohr the single-centre $L = 8$ model wins: there all series
converge, and the remaining DMA error comes from the site moments of rank 5 and above that $L = 3$ leaves out. Near contact the energy is dominated by the two facing
sub-units, A2 and B1, and the DMA model describes that pair with its own rapidly converging series instead of forcing
it through the long-range expansion of the whole molecule.
"""),
md(r"""
**What:** the error at one fixed separation, $R = 5.1$ bohr, as the rank $L$ increases, for both models, with the
convergence ratios. **Why:** at fixed $R$ the error should fall geometrically with rank, at a rate set by $\rho$.
"""),
code(r"""
separation_fixed = 2 * sod_radius_single_centre + 1.5      # 1.5 bohr beyond the divergence limit
energy_exact_fixed = exact_energy(charges_A, positions_A,
                                  *pseudo_molecule(separation_fixed, half_length_b, local_half_width_delta, charge_q))
rank_range = list(range(1, 11))
sites_A_single = single_centre_sites(0.0, half_length_b, local_half_width_delta, charge_q)
sites_B_single = single_centre_sites(separation_fixed, half_length_b, local_half_width_delta, charge_q)
sites_B_dma    = dma_sites(separation_fixed, half_length_b, local_half_width_delta, charge_q)
error_single_by_rank = [abs(site_model_energy(sites_A_single, sites_B_single, L) / energy_exact_fixed - 1) for L in rank_range]
error_dma_by_rank    = [abs(site_model_energy(sites_A_dma, sites_B_dma, L) / energy_exact_fixed - 1) for L in rank_range]

ratio_single = 2 * sod_radius_single_centre / separation_fixed
ratio_dma    = 2 * sod_radius_site / (separation_fixed - 2 * half_length_b)

fig, ax = plt.subplots(figsize=(8, 5))
ax.semilogy(rank_range, error_single_by_rank, 'bs-', ms=7, label='single centre')
ax.semilogy(rank_range, error_dma_by_rank, 'go-', ms=7, label='DMA')
ax.set_xlabel('maximum rank $L$');  ax.set_ylabel('relative error');  ax.set_xticks(rank_range)
ax.set_title(f'Convergence with rank at $R = {separation_fixed:.1f}$ bohr')
ax.text(0.97, 0.95, rf'$\rho_\mathrm{{single}} = 2(b+\delta)/R = {ratio_single:.2f}$' + '\n'
        + rf'$\rho_\mathrm{{DMA}} = 2\delta/(R-2b) = {ratio_dma:.2f}$',
        transform=ax.transAxes, ha='right', va='top', bbox=dict(fc='lightyellow'))
ax.legend(loc='lower left');  ax.grid(True, alpha=0.3);  plt.tight_layout();  plt.show()

print("  L   single centre      DMA")
for L, error_single, error_dma in zip(rank_range, error_single_by_rank, error_dma_by_rank):
    print(f"{L:3d}   {error_single:12.2e}   {error_dma:10.2e}")
"""),
md(r"""
**Analysis.** Both errors fall in steps of two ranks, because only every other rank adds non-zero moments.
From $L = 2$ to $L = 10$ the single-centre error falls from 0.70 to 0.013, a factor of 2.2–3 per step. The DMA error
falls from 0.09 ($L = 1$) to $8\times10^{-8}$ ($L = 9$), a factor of about 30 per step.

The convergence ratios predict this ordering. Two more units of $l_A + l_B$ shrink the terms by about
$\rho^2$: $0.71^2 \approx 0.5$ for the single centre, which matches the observed factor of 2–3, and
$0.29^2 \approx 0.08$ for DMA. The DMA error falls even faster than that, because the site moments themselves fall as
$\delta^l$ and only the facing pair has the largest ratio. Treat $\rho$ as a guide to the trend, not as an exact rate:
the smaller it is, the fewer ranks you need.
"""),
md(r"""
> **Exercise 5.1 (Your turn).** Use the convergence ratio to *predict*. (a) At $R = 8$ bohr, compute
> $\rho_\text{single}$ and $\rho_\text{DMA}$. (b) Find, for each model, the smallest $L$ for which the relative error
> is below $10^{-4}$. (c) Does the ratio of the two $L$ values roughly match $\ln\rho_\text{DMA}/\ln\rho_\text{single}$?
"""),
code(r"""
# Your turn (Exercise 5.1)
"""),
hint(r"""
**What to do.** Build the single-centre and DMA sites of A (at 0) and B (at $R = 8$), compute the exact energy, then
loop over $L = 1 \dots 10$ and stop at the first $L$ whose relative error is below $10^{-4}$. For (c): if the error
behaves as $\rho^{L}$, reaching a fixed accuracy needs $L \propto 1/|\ln\rho|$, so compare the ratio of the two $L$
values with the ratio of the logarithms.

**Useful objects.** `single_centre_sites`, `dma_sites`, `site_model_energy`, `exact_energy`, `pseudo_molecule`,
`sod_radius_single_centre`, `sod_radius_site`.
""", label="Hint: what to do"),
hint(r"""
```python
R = 8.0
U_ref = exact_energy(charges_A, positions_A, *pseudo_molecule(R, half_length_b, local_half_width_delta, charge_q))
rho_single = 2 * sod_radius_single_centre / R
rho_dma = 2 * sod_radius_site / (R - 2 * half_length_b)
for name, make_sites in [("single", single_centre_sites), ("DMA", dma_sites)]:
    sites_A = make_sites(0.0, half_length_b, local_half_width_delta, charge_q)
    sites_B = make_sites(R, half_length_b, local_half_width_delta, charge_q)
    errors = [abs(site_model_energy(sites_A, sites_B, L) / U_ref - 1) for L in range(1, 11)]
    print(name, next((L for L, e in zip(range(1, 11), errors) if e < 1e-4), None))
print(rho_single, rho_dma, np.log(rho_dma) / np.log(rho_single))
```
""", label="Hint: code"),
hint(r"""
At $R = 8$: $\rho_\text{single} = 0.45$ and $\rho_\text{DMA} = 0.12$. The DMA model reaches
$10^{-4}$ at $L = 5$; the single-centre model needs $L = 10$. The ratio of the ranks, 2, is of the same size as
$\ln\rho_\text{DMA}/\ln\rho_\text{single} = 2.7$. The rule of thumb works to within a rank or two: the number of ranks
needed scales as $1/|\ln\rho|$, so making the site radii smaller is worth far more than adding ranks.
""", label=ANALYSIS),
md(r"""
<details>
<summary><b>Why distributed models converge faster: summary (click to expand)</b></summary>

| Quantity | Single centre | DMA (closest site pair) |
|:---|:---|:---|
| Leading moment | global quadrupole $Q_2 = 8qb\delta$ | local dipole $Q_1 = \pm 2q\delta$ |
| Leading interaction | $6Q_2^2/R^5$ | $2(2q\delta)^2/(R-2b)^3$ for the facing pair |
| Convergence ratio | $2(b+\delta)/R$ | $2\delta/(R-2b)$ |
| Divergence limit | $R > 2(b+\delta)$ | $R > 2b + 2\delta$ (the same) |

* The advantage of the distributed model is **accuracy at a given rank**, not a shorter range of validity.
* The far field is the same in both models (Exercise 2.1: the site moments add up to the global moments).
* The near field is described pair by pair, each pair with its own small convergence ratio.

</details>
"""),
]

# =============================================================================
cells += [md(r"""
## Section 6: The size of the molecule

Keep $R$ and $L$ fixed and make the molecule longer by increasing $b$ (the sub-units, $\delta$, do not change).

| Property | Effect of increasing $b$ |
|:---|:---|
| Single-centre sphere $b + \delta$ | grows |
| DMA site sphere $\delta$ | **unchanged** |
| $\rho_\text{single} = 2(b+\delta)/R$ | grows steadily towards 1 |
| $\rho_\text{DMA} = 2\delta/(R-2b)$ | grows too (the facing sub-units approach), but from a much smaller value |

**What the code does:** for $R = 8$ bohr and $L = 4$ it builds both models for 80 values of $b$ and records the
relative error of each. **Why:** real molecules are large compared with their atoms; this is the regime that matters.
"""),
code(r"""
separation_size = 8.0
rank_size = 4
half_lengths = np.linspace(0.3, 3.9, 80)

error_single_by_size, error_dma_by_size = [], []
for b in half_lengths:
    energy_reference = exact_energy(*pseudo_molecule(0.0, b, local_half_width_delta, charge_q),
                                    *pseudo_molecule(separation_size, b, local_half_width_delta, charge_q))
    energy_single = site_model_energy(single_centre_sites(0.0, b, local_half_width_delta, charge_q),
                                      single_centre_sites(separation_size, b, local_half_width_delta, charge_q), rank_size)
    energy_distributed = site_model_energy(dma_sites(0.0, b, local_half_width_delta, charge_q),
                                           dma_sites(separation_size, b, local_half_width_delta, charge_q), rank_size)
    error_single_by_size.append(abs(energy_single / energy_reference - 1))
    error_dma_by_size.append(abs(energy_distributed / energy_reference - 1))

b_limit = separation_size / 2 - local_half_width_delta          # both series diverge beyond this b
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
ax = axes[0]
ax.semilogy(half_lengths, error_single_by_size, 'b-o', ms=4, label='single centre')
ax.semilogy(half_lengths, error_dma_by_size, 'g-s', ms=4, label='DMA')
ax.axvline(b_limit, c='purple', ls='--', label=rf'$b = R/2 - \delta = {b_limit:.1f}$')
ax.set_xlabel('half-length $b$ (bohr)');  ax.set_ylabel('relative error')
ax.set_title(rf'Error vs size ($R = {separation_size}$, $\delta = {local_half_width_delta}$, $L = {rank_size}$)')
ax.legend();  ax.grid(True, alpha=0.3)
ax = axes[1]
ax.plot(half_lengths, 2 * (half_lengths + local_half_width_delta) / separation_size, 'b-', lw=2.5,
        label=r'$\rho_\mathrm{single} = 2(b+\delta)/R$')
ax.plot(half_lengths, 2 * local_half_width_delta / (separation_size - 2 * half_lengths), 'g--', lw=2.5,
        label=r'$\rho_\mathrm{DMA} = 2\delta/(R-2b)$')
ax.axhline(1, c='k', ls=':', label=r'divergence ($\rho = 1$)')
ax.set_ylim(0, 1.2);  ax.set_xlabel('half-length $b$ (bohr)');  ax.set_ylabel('convergence ratio')
ax.set_title('Convergence ratios vs size');  ax.legend();  ax.grid(True, alpha=0.3)
plt.tight_layout();  plt.show()

for b in (0.5, 1.5, 2.5, 3.0, 3.5):
    i = np.argmin(abs(half_lengths - b))
    print(f"b = {half_lengths[i]:.2f}:  single centre {error_single_by_size[i]:.1e}   DMA {error_dma_by_size[i]:.1e}")
"""),
md(r"""
**Analysis.** For a compact molecule ($b = 0.5$) both models are good at $L = 4$ ($10^{-3}$ and
$6\times10^{-5}$). As $b$ grows the single-centre error climbs steeply: 5 % at $b = 1.5$, 35 % at $b = 2.5$, 94 %
at $b = 3.5$. The DMA error stays below $10^{-3}$ up to $b = 2.5$ and is still only 7 % at $b = 3.5$, just before the
facing charges meet. Both models fail at the same point, $b = R/2 - \delta = 3.7$. The right panel shows why: the
single-centre ratio rises linearly towards 1, while the DMA ratio stays small until the facing sub-units almost
touch.

**Physical message.** A single-centre model is limited by the size of the **whole molecule**; a distributed model
by the size of its **pieces**. Real molecules treated atom by atom have pieces of atomic size whatever the size of the
molecule — this is why distributed multipole analysis (Stone, 1981) is the standard for molecular electrostatics.
"""),
md(r"""
> **Exercise 6.1 (Your turn, extra).** Make a *polar* pseudo-molecule by turning sub-unit 1 round, so that both
> sub-units have their positive charge on the $+z$ side. (a) What are its $Q_0, Q_1, Q_2$? (b) Plot the exact
> energy of two such molecules (both pointing along $+z$) for $R = 4 \dots 20$ bohr on a log–log scale. What is the
> slope at long range, and is the interaction attractive or repulsive? (c) Compare single-centre $L = 4$ and DMA
> $L = 1$ at $R = 6$ bohr.
"""),
code(r"""
# Your turn (Exercise 6.1)
"""),
hint(r"""
**What to do.** Write the charges and positions directly: $-q$ at $-b-\delta$, $+q$ at $-b+\delta$, $-q$ at
$+b-\delta$, $+q$ at $+b+\delta$ (add $R$ to every position for molecule B). Get the single-centre moments with
`axial_moments`. For the DMA model, both sites now carry the moments of the pair $(-q, +q)$ at $(-\delta, +\delta)$:
build the site lists by hand in the format `(position, moments, sod_radius)` and use `site_model_energy`.

**Useful objects.** `axial_moments`, `exact_energy`, `site_model_energy`, `multipole_energy`, `separations`.
""", label="Hint: what to do"),
hint(r"""
```python
b, delta, q = half_length_b, local_half_width_delta, charge_q
def polar_molecule(centre):
    return [-q, +q, -q, +q], [centre - b - delta, centre - b + delta, centre + b - delta, centre + b + delta]

moments_polar = axial_moments(*polar_molecule(0.0), L_MAX)
print(moments_polar[:3])
energies_polar = np.array([exact_energy(*polar_molecule(0.0), *polar_molecule(R)) for R in separations])
plt.loglog(separations, np.abs(energies_polar)); plt.show()

site_moments = axial_moments([-q, +q], [-delta, +delta], L_MAX)
def polar_dma_sites(centre):
    return [(centre - b, site_moments, delta), (centre + b, site_moments, delta)]
R = 6.0
U_ref = exact_energy(*polar_molecule(0.0), *polar_molecule(R))
print(U_ref, multipole_energy(moments_polar, moments_polar, R, 4), site_model_energy(polar_dma_sites(0), polar_dma_sites(R), 1))
```
""", label="Hint: code"),
hint(r"""
(a) $Q_0 = 0$, $Q_1 = 4q\delta = 1.2$, $Q_2 = 0$: the two local dipoles now add. (b) The energy is
negative (attractive: the dipoles are head to tail) and the log–log slope beyond 12 bohr is $-3.25$, approaching the
dipole–dipole law $-2Q_1^2/R^3$ (slope $-3$); the octupole terms ($R^{-5}$) still matter at 12–20 bohr. (c) At
$R = 6$ the DMA model with dipoles only is in error by 3 %, the single-centre model with $L = 4$ by 20 %. Polar or not,
the advantage of distributing comes from the small site spheres.
""", label=ANALYSIS),
]

# =============================================================================
cells += [md(r"""
## Section 7: Interactive explorer

**What:** sliders for the half-length $b$ and the rank $L$ (used by both models); the plots show the three energies
and the two relative errors. **Why:** to build intuition for how size and rank trade off.

**Suggested explorations.**
1. $b = 0.5$ (compact molecule), $L = 4$: both models are accurate beyond about 6 bohr.
2. $b = 2.5$ (long molecule), $L = 4$: the single-centre model is poor below $R \approx 12$; the DMA model is not.
3. Keep $b = 2.5$ and step $L$ from 1 to 9. Why does the DMA curve change only at odd $L$? How large must $L$ be for
   the single-centre model to match DMA at $L = 3$?
"""),
code(r"""
def show_comparison(half_length=1.5, rank=4):
    '''Exact, single-centre and DMA energies (and errors) for a molecule of half-length `half_length`.'''
    delta, q = local_half_width_delta, charge_q
    separation_grid = np.linspace(2 * half_length + 2 * delta + 0.3, 20.0, 300)
    energies = {'exact': [], 'single': [], 'dma': []}
    for R in separation_grid:
        energies['exact'].append(exact_energy(*pseudo_molecule(0.0, half_length, delta, q),
                                              *pseudo_molecule(R, half_length, delta, q)))
        energies['single'].append(site_model_energy(single_centre_sites(0.0, half_length, delta, q),
                                                    single_centre_sites(R, half_length, delta, q), rank))
        energies['dma'].append(site_model_energy(dma_sites(0.0, half_length, delta, q),
                                                 dma_sites(R, half_length, delta, q), rank))
    energies = {key: np.array(value) for key, value in energies.items()}

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(separation_grid, energies['exact'] * MILLIHARTREE, 'k-', lw=3, label='exact')
    axes[0].plot(separation_grid, energies['single'] * MILLIHARTREE, 'b--', lw=2, label=f'single centre, $L={rank}$')
    axes[0].plot(separation_grid, energies['dma'] * MILLIHARTREE, 'g-.', lw=2, label=f'DMA, $L={rank}$')
    axes[0].set_ylim(0, 4 * np.median(energies['exact']) * MILLIHARTREE)
    axes[0].set_xlabel('$R$ (bohr)');  axes[0].set_ylabel(r'$U$ (m$E_h$)');  axes[0].legend();  axes[0].grid(True, alpha=0.3)
    axes[0].set_title(rf'$b = {half_length}$, $\delta = {delta}$, $L = {rank}$')
    for key, style, label in [('single', 'b--', 'single centre'), ('dma', 'g-.', 'DMA')]:
        axes[1].semilogy(separation_grid, np.abs(energies[key] / energies['exact'] - 1), style, lw=2, label=label)
    axes[1].set_ylim(1e-9, 2);  axes[1].set_xlabel('$R$ (bohr)');  axes[1].set_ylabel('relative error')
    axes[1].legend();  axes[1].grid(True, alpha=0.3)
    plt.tight_layout();  plt.show()


widgets.interact(show_comparison,
                 half_length=widgets.FloatSlider(min=0.3, max=3.5, step=0.2, value=1.5, description='b (bohr)',
                                                 continuous_update=False),
                 rank=widgets.IntSlider(min=1, max=9, step=1, value=4, description='L', continuous_update=False));
"""),
md(r"""
**Analysis.** With the default settings ($b = 1.5$, $L = 4$) the DMA error is below $10^{-3}$ beyond 5.8
bohr, while the single-centre error is still 2 % at 10 bohr and 0.1 % at 20 bohr. For $b = 2.5$ and $L = 4$ the
single-centre error is 58 % at 7 bohr; the DMA error is 0.4 %. Even $L = 8$ does not let the single-centre model
catch up with DMA at $L = 3$ for this long molecule.
"""),
]

# =============================================================================
cells += [md(r"""
## Summary

| What we did | Key result |
|:---|:---|
| Derived the energy in the linear geometry | $U = \sum_{l_A, l_B} (-1)^{l_B} \binom{l_A+l_B}{l_A} Q_{l_A}^A Q_{l_B}^B / R^{l_A+l_B+1}$ |
| Tabulated the low-rank terms | each falls off as $R^{-(l_A+l_B+1)}$ |
| Built pseudo-molecules | $Q_0 = Q_1 = 0$, $Q_2 = 8qb\delta$; the site moments rebuild the global moments |
| Compared exact, single-centre and DMA | near contact, DMA with site dipoles and octupoles ($L = 3$) beats the single centre with $L = 8$ |
| Convergence ratio | $\rho_\text{single} = 2(b+\delta)/R$ vs $\rho_\text{DMA} = 2\delta/(R-2b)$; ranks needed $\propto 1/|\ln\rho|$ |
| Size effect | the single-centre model degrades with the size of the molecule, DMA with the size of its pieces |

### Key take-aways

1. **Multipole interaction energies** fall off as $R^{-(l_A+l_B+1)}$: higher ranks are shorter-ranged.
2. **For neutral, non-polar molecules** the leading term is quadrupole–quadrupole, $\propto R^{-5}$, but near contact
   it can be wrong by a large factor.
3. **Distributing the expansion** does not extend the range of validity; it makes the series converge much faster
   inside that range.
4. **The convergence ratio** (sum of the site radii over their separation) controls how many ranks are needed.

### Next steps

| Notebook | Topic |
|:---|:---|
| `2_aim_introduction/A1`, `A2` | How to divide a continuous electron density into atoms |
| `3_computational/01` | Distributed multipoles of real molecules from Psi4 and horton-part |
| `3_computational/02` | Testing them against the exact potential and SAPT(DFT) energies |
"""),
md(r"""
---
## Solutions

Numbers are for the default molecule ($b = 1.5$, $\delta = 0.3$, $q = 1$).
"""),
solution("1.1", r"""
```python
coefficients = np.array([[(-1)**l_B * comb(l_A + l_B, l_A) for l_B in range(4)] for l_A in range(4)])
print(coefficients)

dipole_charges, dipole_offsets = [-1, +1], [-0.05, +0.05]       # positive end towards +z
moments_dipole = axial_moments(dipole_charges, dipole_offsets, L_max=3)
separation = 8.0
U_exact = exact_energy(dipole_charges, dipole_offsets, dipole_charges, [separation + z for z in dipole_offsets])
U_dipole_dipole = multipole_energy(moments_dipole, moments_dipole, separation, L_max=1)
print(f"exact {U_exact:.5e}   dipole-dipole {U_dipole_dipole:.5e}   -2 mu^2 / R^3 = {-2 * 0.1**2 / separation**3:.5e}")
```
The coefficient array is `[[1,-1,1,-1],[1,-2,3,-4],[1,-3,6,-10],[1,-4,10,-20]]`, matching the table. The two
dipoles attract because they point the same way along the line.
"""),
solution("2.1", r"""
```python
def shift_moments(site_moments, site_position):
    '''Axial moments about the origin of a moment set located at z = site_position.'''
    L_max = len(site_moments) - 1
    return np.array([sum(comb(l, k) * site_position**(l - k) * site_moments[k] for k in range(l + 1))
                     for l in range(L_max + 1)])

b, delta, q = half_length_b, local_half_width_delta, charge_q
moments_site_1 = axial_moments([+q, -q], [-delta, +delta], L_MAX)
moments_site_2 = axial_moments([-q, +q], [-delta, +delta], L_MAX)
rebuilt = shift_moments(moments_site_1, -b) + shift_moments(moments_site_2, +b)
print("agree:", np.allclose(rebuilt, moments_A))
print("Q_2 from the site dipoles alone:", 2 * (-b) * moments_site_1[1] + 2 * (+b) * moments_site_2[1])
```
All ranks agree; the global $Q_2 = 3.6$ comes from the two displaced site dipoles, $2 \times 2b\cdot2q\delta$.
"""),
solution("4.1", r"""
```python
def multipole_energy_by_power(moments_A, moments_B, separation, n_max):
    '''Keep only terms with l_A + l_B <= n_max (i.e. falling off no faster than R^-(n_max+1)).'''
    energy = 0.0
    for l_A in range(n_max + 1):
        for l_B in range(n_max - l_A + 1):
            energy += (-1)**l_B * comb(l_A + l_B, l_A) * moments_A[l_A] * moments_B[l_B] / separation**(l_A + l_B + 1)
    return energy

R = 6.0
U_ref = exact_energy(charges_A, positions_A, *pseudo_molecule(R, half_length_b, local_half_width_delta, charge_q))
print("square:   L  terms  error")
for L in (2, 4, 6, 8):
    print(f"         {L}  {(L+1)**2:4d}  {abs(multipole_energy(moments_A, moments_B, R, L) / U_ref - 1):.2e}")
print("triangle: n  terms  error")
for n in (4, 6, 8, 10):
    print(f"        {n:2d}  {(n+1)*(n+2)//2:4d}  {abs(multipole_energy_by_power(moments_A, moments_B, R, n) / U_ref - 1):.2e}")
```
For the same number of terms the square scheme is the more accurate here; the triangle is the
consistent choice (all terms up to a given power of $1/R$).
"""),
solution("5.1", r"""
```python
R = 8.0
U_ref = exact_energy(charges_A, positions_A, *pseudo_molecule(R, half_length_b, local_half_width_delta, charge_q))
rho_single = 2 * sod_radius_single_centre / R
rho_dma = 2 * sod_radius_site / (R - 2 * half_length_b)
for name, make_sites in [("single centre", single_centre_sites), ("DMA", dma_sites)]:
    sites_A = make_sites(0.0, half_length_b, local_half_width_delta, charge_q)
    sites_B = make_sites(R, half_length_b, local_half_width_delta, charge_q)
    errors = {L: abs(site_model_energy(sites_A, sites_B, L) / U_ref - 1) for L in range(1, 11)}
    L_needed = min((L for L, error in errors.items() if error < 1e-4), default=None)
    print(f"{name:14s} first L with error < 1e-4: {L_needed}")
print(f"rho_single = {rho_single:.3f}, rho_DMA = {rho_dma:.3f}, ln(rho_DMA)/ln(rho_single) = {np.log(rho_dma) / np.log(rho_single):.2f}")
```
DMA reaches $10^{-4}$ at $L = 5$, the single centre at $L = 10$; $\ln\rho_\text{DMA}/\ln\rho_\text{single} = 2.7$.
"""),
solution("6.1", r"""
```python
b, delta, q = half_length_b, local_half_width_delta, charge_q

def polar_molecule(centre):
    '''Both sub-units with the positive charge on the +z side: the local dipoles add.'''
    return [-q, +q, -q, +q], [centre - b - delta, centre - b + delta, centre + b - delta, centre + b + delta]

moments_polar = axial_moments(*polar_molecule(0.0), L_MAX)
print("Q_0, Q_1, Q_2 =", np.round(moments_polar[:3], 6))

energies_polar = np.array([exact_energy(*polar_molecule(0.0), *polar_molecule(R)) for R in separations])
far = separations > 12
slope = np.polyfit(np.log(separations[far]), np.log(np.abs(energies_polar[far])), 1)[0]
print("sign of U:", np.sign(energies_polar[-1]), "  slope beyond 12 bohr:", round(slope, 2))
plt.loglog(separations, np.abs(energies_polar), 'k-', label='|U| exact')
plt.loglog(separations, 2 * moments_polar[1]**2 / separations**3, 'b--', label=r'$2Q_1^2/R^3$')
plt.xlabel('$R$ (bohr)'); plt.ylabel('|U| (hartree)'); plt.legend(); plt.show()

site_moments = axial_moments([-q, +q], [-delta, +delta], L_MAX)
def polar_dma_sites(centre):
    return [(centre - b, site_moments, delta), (centre + b, site_moments, delta)]
R = 6.0
U_ref = exact_energy(*polar_molecule(0.0), *polar_molecule(R))
print("single centre L=4 error:", abs(multipole_energy(moments_polar, moments_polar, R, 4) / U_ref - 1))
print("DMA L=1 error          :", abs(site_model_energy(polar_dma_sites(0.0), polar_dma_sites(R), 1) / U_ref - 1))
```
$Q_1 = 1.2$; the energy is attractive with slope $\approx -3.25$ between 12 and 20 bohr. At 6 bohr the
errors are 20 % (single centre, $L = 4$) and 3 % (DMA, dipoles only).
"""),
]

write(OUT, cells)
