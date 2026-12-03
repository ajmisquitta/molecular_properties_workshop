"""Build notebooks/1_introduction/I1_multipole_expansion_point_charges.ipynb.  Run: python notebooks/_build/build_I1.py

Conventions: every code cell is preceded by a short "what and why" note and followed by an **Analysis** cell;
exercises ("Your turn") have three collapsed blocks (Hint: what to do, Hint: code, Analysis); worked solutions
are at the end, in exercise order.
"""

from pathlib import Path

from nbtools import code, hint, md, solution, write

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "1_introduction" / "I1_multipole_expansion_point_charges.ipynb"
ANALYSIS = "Analysis (open after you have tried the exercise)"
cells = []

# =============================================================================
cells += [md(r"""
# Introduction 1: The multipole expansion
## Convergence and the sphere of divergence

**Course:** Multipoles and Distributed Multipoles · **Author:** A. J. Misquitta, QMUL CEPQT

---

### Learning objectives

By the end of this notebook you will be able to

1. **compute** the exact electrostatic potential of a set of point charges;
2. **derive and evaluate** the multipole expansion, and say what each rank contributes;
3. **see** where a truncated multipole expansion works and where it fails;
4. **explain** the sphere of divergence: where it comes from and how it depends on the expansion origin;
5. **predict** how fast the expansion converges outside the sphere;
6. **show** why distributing the expansion over several sites helps.

**How to use this notebook.** Run the cells in order. After each result there is a short **Analysis** that says
what to notice. Cells marked **Your turn** ask you to write or change code; below each one are a hint in words, a
hint in code, and an analysis to open after you have tried it. Worked solutions are at the end.

*Atomic units throughout: $e = m_e = \hbar = 4\pi\epsilon_0 = 1$; lengths in bohr ($a_0$), potentials in
hartree per unit charge.*
"""),
md(r"""
## Background: why the multipole expansion?

The electrostatic potential at a point $\mathbf r$ due to a set of charges $q_i$ at $\mathbf r_i$ is

$$V(\mathbf r) = \sum_i \frac{q_i}{|\mathbf r - \mathbf r_i|}.$$

**The problem:** evaluating this needs every charge at every position. For a molecule that means every nucleus and
the whole electron density, at every point where we want the potential.

**The idea:** far from the charges, expand $V$ in powers of $1/r$, where $r = |\mathbf r|$ is the distance from an
**expansion origin** inside the distribution. For charges on the $z$ axis (or any distribution with axial symmetry)
this is the **multipole expansion**

$$\boxed{V(\mathbf r) = \sum_{l=0}^{\infty} \frac{Q_l}{r^{l+1}}\,P_l(\cos\theta)}$$

where $\theta$ is the polar angle from the $z$ axis, $P_l$ is a Legendre polynomial and $Q_l$ is the
**multipole moment of rank $l$**.

| Rank $l$ | Name | $V$ falls off as |
|---:|:---|:---|
| 0 | monopole (total charge) | $1/r$ |
| 1 | dipole | $1/r^2$ |
| 2 | quadrupole | $1/r^3$ |
| 3 | octupole | $1/r^4$ |

**This expansion is valid only outside a sphere centred at the origin**, the *sphere of divergence*. This notebook
makes that concrete.
"""),
md(r"""
### Set-up

**What:** imports and plotting defaults. **Why:** `eval_legendre(l, x)` from SciPy evaluates $P_l(x)$; `ipywidgets`
is used by the explorer in Section 6.
"""),
code(r"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.special import eval_legendre       # P_l(x)
import ipywidgets as widgets

%matplotlib inline
plt.rcParams.update({'font.size': 12, 'axes.labelsize': 13, 'axes.titlesize': 13, 'figure.dpi': 90})
CIRCLE_ANGLES = np.linspace(0, 2 * np.pi, 400)     # for drawing circles
"""),
md(r"""
### The three core functions

**What:**

* `exact_potential(X, Z, charges, positions)`: the Coulomb sum on a grid of points $(x, z)$ in the $xz$ plane.
  `positions` is a list of $(x, z)$ pairs.
* `axial_moments(charges, positions, L_max)`: the moments $Q_l = \sum_i q_i\, r_i^l\, P_l(\cos\theta_i)$ about the
  origin, for $l = 0 \dots L_\text{max}$.
* `axial_multipole_potential(X, Z, moments, L)`: the boxed series truncated at rank $L$.

**Why:** with these we can compare the exact potential with its truncated expansion at every point of a plane.
The two "axial" functions are correct for charges **on the $z$ axis**, which is all we need until Section 9.
"""),
code(r"""
def exact_potential(X, Z, charges, positions):
    '''Exact Coulomb potential  V = sum_i q_i / |r - r_i|  at the points (X, Z) of the xz plane (atomic units).'''
    potential = np.zeros_like(X, dtype=float)
    for charge, (x_i, z_i) in zip(charges, positions):
        potential += charge / np.sqrt((X - x_i)**2 + (Z - z_i)**2)
    return potential


def axial_moments(charges, positions, L_max):
    '''
    Axial multipole moments about the origin:  Q_l = sum_i q_i r_i^l P_l(cos theta_i),  l = 0 ... L_max.
    Q_0 is the total charge, Q_1 the dipole along z, Q_2 the axial quadrupole, ...
    '''
    moments = np.zeros(L_max + 1)
    for charge, (x_i, z_i) in zip(charges, positions):
        r_i = np.hypot(x_i, z_i)
        if r_i < 1e-14:                       # a charge at the origin contributes only to Q_0
            moments[0] += charge
            continue
        for l in range(L_max + 1):
            moments[l] += charge * r_i**l * eval_legendre(l, z_i / r_i)
    return moments


def axial_multipole_potential(X, Z, moments, L):
    '''
    Truncated axial multipole series  V_L = sum_{l=0}^{L} Q_l P_l(cos theta) / r^(l+1)  at the points (X, Z).
    Valid only outside the sphere of divergence.
    '''
    r = np.hypot(X, Z)
    cos_theta = np.where(r > 1e-14, Z / np.maximum(r, 1e-14), 0.0)
    potential = np.zeros_like(X, dtype=float)
    for l in range(L + 1):
        potential += moments[l] * eval_legendre(l, cos_theta) / np.maximum(r, 1e-14)**(l + 1)
    return potential
"""),
]

# =============================================================================
cells += [md(r"""
## Section 1: The two-charge system

The simplest system with a non-trivial expansion: **two equal and opposite charges** on the $z$ axis,

$$+q \text{ at } (x, z) = (0, +a), \qquad -q \text{ at } (0, -a),$$

where $a$ is the **half-separation**. We plot distances in units of $a$: then the charges sit at $z/a = \pm1$ and,
as we will see, the sphere of divergence is at $r/a = 1$ *whatever the value of $a$*.

**What the code does:** defines the charges and draws them with the circle $r = a$.
"""),
code(r"""
charge_q = 1.0              # charge magnitude (e)
half_separation_a = 1.0     # half the distance between the charges (bohr)

charges   = [+charge_q, -charge_q]
positions = [(0.0, +half_separation_a), (0.0, -half_separation_a)]     # (x, z) of each charge

fig, ax = plt.subplots(figsize=(4.5, 5))
ax.scatter([0], [+1], s=250, c='crimson', zorder=5, label=r'$+q$ at $z/a=+1$')
ax.scatter([0], [-1], s=250, c='steelblue', zorder=5, label=r'$-q$ at $z/a=-1$')
ax.plot(np.cos(CIRCLE_ANGLES), np.sin(CIRCLE_ANGLES), 'g--', lw=2.2, label='sphere of divergence ($r/a=1$)')
ax.axhline(0, c='k', lw=0.5, alpha=0.4);  ax.axvline(0, c='k', lw=0.5, alpha=0.4)
ax.set_xlabel(r'$x/a$');  ax.set_ylabel(r'$z/a$');  ax.set_title('Two charges; expansion origin at the centre')
ax.set_aspect('equal');  ax.set_xlim(-2.5, 2.5);  ax.set_ylim(-2.5, 2.5);  ax.legend(fontsize=9)
plt.tight_layout();  plt.show()
"""),
md(r"""
**Analysis.** The two charges lie on the circle $r = a$, the smallest circle (sphere, in 3D) about the origin that
contains them. Keep this circle in mind: everything inside it is out of reach of the multipole expansion about this
origin.
"""),
]

# =============================================================================
cells += [md(r"""
## Section 2: The exact potential

$$V_\text{exact}(x, z) = \frac{q}{\sqrt{x^2 + (z-a)^2}} - \frac{q}{\sqrt{x^2 + (z+a)^2}}$$

**What the code does:** evaluates it on a $300\times300$ grid in $(x/a, z/a)$, blanks small discs around the charges
(where $V \to \pm\infty$), and draws a colour map with contour lines. The arrays `X_scaled`, `Z_scaled` hold the
dimensionless coordinates; `X`, `Z` the coordinates in bohr.
"""),
code(r"""
grid_points = 300
plot_extent = 4.5                                  # plot from -4.5a to +4.5a
axis_scaled = np.linspace(-plot_extent, plot_extent, grid_points)
X_scaled, Z_scaled = np.meshgrid(axis_scaled, axis_scaled)
X, Z = X_scaled * half_separation_a, Z_scaled * half_separation_a


def near_a_charge(X, Z, positions, radius):
    '''True at grid points closer than `radius` to any charge (used to blank out the singularities).'''
    near = np.zeros_like(X, dtype=bool)
    for x_i, z_i in positions:
        near |= np.hypot(X - x_i, Z - z_i) < radius
    return near


V_exact = exact_potential(X, Z, charges, positions)
V_exact[near_a_charge(X, Z, positions, 0.18 * half_separation_a)] = np.nan

colour_limit = 2.5 / half_separation_a
fig, ax = plt.subplots(figsize=(6, 6))
image = ax.pcolormesh(X_scaled, Z_scaled, np.clip(V_exact, -colour_limit, colour_limit), cmap='RdBu_r',
                      vmin=-colour_limit, vmax=colour_limit, shading='auto')
ax.contour(X_scaled, Z_scaled, V_exact, levels=np.linspace(-2, 2, 30) / half_separation_a, colors='k',
           linewidths=0.5, alpha=0.5)
plt.colorbar(image, ax=ax, label='$V$ (a.u.)')
ax.scatter([0], [+1], s=200, c='crimson', zorder=5);  ax.scatter([0], [-1], s=200, c='steelblue', zorder=5)
ax.plot(np.cos(CIRCLE_ANGLES), np.sin(CIRCLE_ANGLES), 'g--', lw=2.2, label='$r/a = 1$')
ax.set_xlabel(r'$x/a$');  ax.set_ylabel(r'$z/a$');  ax.set_title(r'Exact potential $V_\mathrm{exact}$')
ax.set_aspect('equal');  ax.legend(fontsize=10)
plt.tight_layout();  plt.show()
"""),
md(r"""
**Analysis.** The potential is positive (red) in the upper half and negative (blue) in the lower half, and exactly
zero on the plane $z = 0$, where every point is equidistant from the two charges. Far away the contours approach the
two-lobed shape of a dipole field, $V \approx 2qa\cos\theta/r^2$. Near the charges they are circles centred on each
charge: there the potential "knows" that it is made of two separate charges, which a single dipole cannot describe.
"""),
]

# =============================================================================
cells += [md(r"""
## Section 3: The multipole expansion

### Key result

For charges on the $z$ axis, the potential at $(r, \theta)$ is

$$V(r, \theta) = \sum_{l=0}^{\infty} \frac{Q_l}{r^{l+1}} P_l(\cos\theta), \qquad
Q_l = \sum_i q_i\, r_i^l\, P_l(\cos\theta_i),$$

where $(r_i, \theta_i)$ are the polar coordinates of charge $i$ about the expansion origin. The derivation is in
the collapsed cell below.
"""),
md(r"""
<details>
<summary><b>Derivation (click to expand)</b></summary>

**Step 1. Legendre polynomials.** $P_l(x)$, $x \in [-1, 1]$, are polynomials of degree $l$:
$P_0 = 1$, $P_1 = x$, $P_2 = \tfrac12(3x^2 - 1)$, $P_3 = \tfrac12(5x^3 - 3x)$. Useful values: $P_l(1) = 1$,
$P_l(-1) = (-1)^l$, and every odd $P_l$ vanishes at $x = 0$. They are orthogonal,
$\int_{-1}^{1} P_l P_{l'}\,{\rm d}x = \frac{2}{2l+1}\delta_{ll'}$.

**Step 2. The generating function.** For $|t| < 1$,

$$\frac{1}{\sqrt{1 - 2tu + t^2}} = \sum_{l=0}^{\infty} t^l P_l(u).$$

Let a source be at $\mathbf r'$ and the observation point at $\mathbf r$, with angle $\omega$ between them. Then
$|\mathbf r - \mathbf r'| = r\sqrt{1 - 2tu + t^2}$ with $t = r'/r$ and $u = \cos\omega$, so for $r > r'$

$$\frac{1}{|\mathbf r - \mathbf r'|} = \sum_{l=0}^{\infty} \frac{r'^{\,l}}{r^{l+1}}\, P_l(\cos\omega).$$

The series converges only for $r' < r$. (For $r < r'$ the roles of $r$ and $r'$ swap.)

**Step 3. Charges on the $z$ axis.** A charge at $z_i > 0$ points along $+\hat z$, so $\omega = \theta$; a charge
at $z_i < 0$ points along $-\hat z$, so $\omega = \pi - \theta$ and $P_l(\cos\omega) = (-1)^l P_l(\cos\theta)$. Both
cases are covered by $P_l(\cos\omega_i) = P_l(\cos\theta_i)\,P_l(\cos\theta)$, since $P_l(\cos\theta_i) = 1$ for
$\theta_i = 0$ and $(-1)^l$ for $\theta_i = \pi$. Summing over the charges,

$$V(\mathbf r) = \sum_i \frac{q_i}{|\mathbf r - \mathbf r_i|}
= \sum_{l=0}^{\infty} \underbrace{\Bigl[\sum_i q_i\, r_i^l\, P_l(\cos\theta_i)\Bigr]}_{Q_l}\ \frac{P_l(\cos\theta)}{r^{l+1}}.$$

This factorisation needs every charge on the axis (or, more generally, an axially symmetric distribution). For
charges **off** the axis the angle $\omega_i$ depends on the azimuth as well, and one needs the spherical-harmonic
addition theorem: each rank then has $2l+1$ components (Stone's $Q_{l\kappa}$). Section 9 meets this case.

**Step 4. Our two charges.** $+q$ at $z = +a$: $r_1 = a$, $P_l(\cos\theta_1) = 1$. $-q$ at $z = -a$: $r_2 = a$,
$P_l(\cos\theta_2) = (-1)^l$. Hence

$$Q_l = qa^l\bigl[1 - (-1)^l\bigr] = \begin{cases} 2qa^l & l \text{ odd} \\ 0 & l \text{ even.} \end{cases}$$

Only odd ranks survive, because the distribution changes sign under $z \to -z$. The leading term is the dipole,
$Q_1 = 2qa$:

$$V(r, \theta) = \frac{2qa}{r^2}P_1(\cos\theta) + \frac{2qa^3}{r^4}P_3(\cos\theta) + \frac{2qa^5}{r^6}P_5(\cos\theta) + \cdots
\qquad (r > a).$$

Each term is smaller than the one before by about $(a/r)^2$.

**Step 5. Divergence for $r < a$.** The generating-function series needs $t = r_i/r < 1$. Inside $r = a$ the ratio
exceeds 1 and the terms grow without bound: $r = a$ is the radius of convergence, the **sphere of divergence**.

</details>
"""),
md(r"""
**What:** plots of $P_0 \dots P_3$ against $x = \cos\theta$ and against $\theta$. **Why:** the angular shape of
each term in the expansion is the shape of its Legendre polynomial.
"""),
code(r"""
cos_theta_values = np.linspace(-1, 1, 500)
theta_degrees = np.degrees(np.arccos(cos_theta_values))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for l in range(4):
    axes[0].plot(cos_theta_values, eval_legendre(l, cos_theta_values), lw=2, label=f'$P_{l}$')
    axes[1].plot(theta_degrees, eval_legendre(l, cos_theta_values), lw=2, label=f'$P_{l}$')
axes[0].set_xlabel(r'$x = \cos\theta$');  axes[1].set_xlabel(r'$\theta$ (degrees)')
axes[1].axvline(90, c='grey', ls=':', lw=1)
for ax in axes:
    ax.axhline(0, c='k', lw=0.6, alpha=0.5);  ax.set_ylabel(r'$P_l$');  ax.legend();  ax.grid(True, alpha=0.3)
plt.suptitle('Legendre polynomials');  plt.tight_layout();  plt.show()
"""),
md(r"""
**Analysis.** $P_l$ has $l$ zeros in $0 < \theta < 180°$, so higher ranks describe finer angular detail. All $P_l$
equal 1 on the $+z$ axis ($\theta = 0$); the odd ones change sign between the two poles and vanish at the equator,
which is why an odd-only expansion (our dipole) gives exactly zero potential on the plane $z = 0$.
"""),
md(r"""
**What:** compute $Q_0 \dots Q_{11}$ with `axial_moments` and compare with the analytic result. **Why:** a check
that the code does what the formula says.
"""),
code(r"""
L_MAX = 11
moments_two_charges = axial_moments(charges, positions, L_MAX)

print(f"Moments of +q at z = +a and -q at z = -a  (q = {charge_q}, a = {half_separation_a} bohr)\n")
print(f"{'l':>3}  {'Q_l (computed)':>15}  {'analytic':>10}")
for l in range(L_MAX + 1):
    analytic = 2 * charge_q * half_separation_a**l if l % 2 == 1 else 0.0
    print(f"{l:>3}  {moments_two_charges[l]:15.6f}  {analytic:10.4f}")
"""),
md(r"""
**Analysis.** The computed moments match $2qa^l$ for odd $l$ and vanish for even $l$. With $a = 1$ every odd moment
equals 2: the moments do **not** decrease with rank. The series converges only because each $Q_l$ is divided by
$r^{l+1}$, so convergence depends on how far out we are compared with $a$. For a larger molecule ($a > 1$) the moments
would *grow* with rank.
"""),
md(r"""
> **Exercise 3.1 (Your turn).** A *linear quadrupole*: $+q$ at $z = +a$, $-2q$ at the origin, $+q$ at $z = -a$.
> (a) Predict which moments are non-zero and their values, then check with `axial_moments`. (b) On the polar axis
> ($x = 0$, $z = 1.5a \dots 5a$) compare the exact potential with the expansion truncated at $L = 2$ and $L = 4$.
"""),
code(r"""
# Your turn (Exercise 3.1)
"""),
hint(r"""
**What to do.** Make lists `quadrupole_charges = [+q, -2q, +q]` and `quadrupole_positions = [(0, a), (0, 0),
(0, -a)]`. For (a) use Step 4 of the derivation: the charge at the origin contributes only to $Q_0$; the other two
add $qa^l[1 + (-1)^l]$. For (b) make a 1D array of $z$ values with $x = 0$ (shape `(1, n)` arrays work with the
functions), and print the relative error at a few $z$ for $L = 2$ and $L = 4$.

**Useful objects.** `axial_moments`, `exact_potential`, `axial_multipole_potential`, `charge_q`, `half_separation_a`.
""", label="Hint: what to do"),
hint(r"""
```python
q, a = charge_q, half_separation_a
quadrupole_charges = [+q, -2 * q, +q]
quadrupole_positions = [(0.0, a), (0.0, 0.0), (0.0, -a)]
quadrupole_moments = axial_moments(quadrupole_charges, quadrupole_positions, 6)
print(quadrupole_moments)

z_axis = np.linspace(1.5 * a, 5 * a, 8).reshape(1, -1)
x_axis = np.zeros_like(z_axis)
V_ref = exact_potential(x_axis, z_axis, quadrupole_charges, quadrupole_positions)
for L in (2, 4):
    V_L = axial_multipole_potential(x_axis, z_axis, quadrupole_moments, L)
    print(L, np.round(np.abs(V_L / V_ref - 1)[0], 6))
```
""", label="Hint: code"),
hint(r"""
(a) The charge at the origin contributes only to $Q_0$, and the outer pair gives $qa^l[1 + (-1)^l]$: $Q_0 = 0$
(neutral), all odd moments vanish (the distribution is symmetric under $z \to -z$), and $Q_l = 2qa^l$ for even
$l \ge 2$. The leading moment is the quadrupole, $Q_2 = 2qa^2$. (b) On the axis the relative error of the $L = 2$
series is 0.44 at $z = 1.5a$ and 0.04 at $5a$, close to $(a/z)^2$; with $L = 4$ it is about $(a/z)^4$ (0.20 and
0.0016). Each extra even rank gains another factor $(a/z)^2$, the same law as for the dipole pair.
""", label=ANALYSIS),
]

# =============================================================================
cells += [md(r"""
## Section 4: Exact vs truncated expansion

**What the code does:** for $L = 1, 3, 7$ it draws (row 1) the truncated multipole potential beside the exact one,
on the same colour scale, and (row 2) the signed difference $V_L - V_\text{exact}$. Grid points near the charges are
blanked.

**What to look for:** where is the expansion good, where is it bad, and how does that change with $L$?
"""),
code(r"""
ranks_to_show = [1, 3, 7]
grid_points_compare = 220
axis_compare = np.linspace(-plot_extent, plot_extent, grid_points_compare)
X_compare_scaled, Z_compare_scaled = np.meshgrid(axis_compare, axis_compare)
X_compare, Z_compare = X_compare_scaled * half_separation_a, Z_compare_scaled * half_separation_a
blank_compare = near_a_charge(X_compare, Z_compare, positions, 0.18 * half_separation_a)

V_exact_compare = exact_potential(X_compare, Z_compare, charges, positions)
V_exact_compare[blank_compare] = np.nan
difference_limit = 0.6 / half_separation_a

fig, axes = plt.subplots(2, 1 + len(ranks_to_show), figsize=(4.3 * (1 + len(ranks_to_show)), 10), gridspec_kw={'hspace': 0.35})
style_potential = dict(cmap='RdBu_r', vmin=-colour_limit, vmax=colour_limit, shading='auto')
style_difference = dict(cmap='RdBu_r', vmin=-difference_limit, vmax=difference_limit, shading='auto')
axes[0, 0].pcolormesh(X_compare_scaled, Z_compare_scaled, np.clip(V_exact_compare, -colour_limit, colour_limit), **style_potential)
axes[0, 0].set_title('exact');  axes[1, 0].axis('off')
for column, L in enumerate(ranks_to_show, start=1):
    V_truncated = axial_multipole_potential(X_compare, Z_compare, moments_two_charges, L)
    V_truncated[blank_compare] = np.nan
    image_potential = axes[0, column].pcolormesh(X_compare_scaled, Z_compare_scaled,
                                                 np.clip(V_truncated, -colour_limit, colour_limit), **style_potential)
    axes[0, column].set_title(rf'multipole, $l \leq {L}$')
    image_difference = axes[1, column].pcolormesh(X_compare_scaled, Z_compare_scaled, V_truncated - V_exact_compare,
                                                  **style_difference)
    axes[1, column].set_title(rf'$V_L - V_\mathrm{{exact}}$, $l \leq {L}$')
for ax in axes.flat:
    if ax.has_data():
        ax.plot(np.cos(CIRCLE_ANGLES), np.sin(CIRCLE_ANGLES), 'g--', lw=1.8)
        ax.scatter([0], [1], c='crimson', s=60, zorder=5);  ax.scatter([0], [-1], c='steelblue', s=60, zorder=5)
        ax.set_aspect('equal');  ax.set_xlabel(r'$x/a$');  ax.set_ylabel(r'$z/a$')
fig.colorbar(image_potential, ax=axes[0, :].tolist(), fraction=0.015, pad=0.02, label='$V$ (a.u.)')
fig.colorbar(image_difference, ax=axes[1, :].tolist(), fraction=0.015, pad=0.02, label=r'$V_L - V_\mathrm{exact}$ (a.u.)')
plt.show()

for L in ranks_to_show:   # the size of the error on two circles, one inside and one outside r = a
    V_truncated = axial_multipole_potential(X_compare, Z_compare, moments_two_charges, L)
    distance = np.hypot(X_compare_scaled, Z_compare_scaled)
    on_circle_15 = np.abs(distance - 1.5) < 0.03
    on_circle_07 = (np.abs(distance - 0.7) < 0.03) & ~blank_compare
    print(f"L = {L}: largest |V_L - V_exact| on r = 1.5a: {np.nanmax(np.abs(V_truncated - V_exact_compare)[on_circle_15]):.3f},"
          f"  on r = 0.7a: {np.nanmax(np.abs(V_truncated - V_exact_compare)[on_circle_07]):.1f}")
"""),
md(r"""
**Analysis.** Outside the green circle the truncated series reproduces the exact potential, and the
difference maps fade quickly with distance. Raising $L$ shrinks the error outside: on the circle $r = 1.5a$ the
largest error falls from 0.71 ($L = 1$) to 0.32 ($L = 3$) and 0.06 ($L = 7$). **Inside** the circle the opposite
happens: the series produces a growing pattern of positive and negative petals, and on $r = 0.7a$ the largest error
grows from 2.6 to 11 to 76 as $L$ increases. Adding terms makes things better outside the sphere of divergence and
worse inside it, which is the signature of a series that diverges there. On the plane $z = 0$ the error is zero for
every $L$: both the exact potential and every odd term vanish there.
"""),
]

# =============================================================================
cells += [md(r"""
## Section 5: The sphere of divergence

### 5a. Where it comes from

The expansion of each term, $1/|\mathbf r - \mathbf r_i| = \sum_l (r_i^l/r^{l+1}) P_l(\cos\omega_i)$, is a power
series in the ratio $r_i/r$. It converges when $r_i/r < 1$. The potential of all the charges converges only when this
holds for **every** charge:

$$r > R_\text{SoD} \equiv \max_i r_i .$$

The sphere of radius $R_\text{SoD}$ about the expansion origin, the smallest sphere about that origin that contains
all the charges, is the **sphere of divergence**. Outside it the series converges geometrically; inside it the terms
eventually grow. For our two charges, $R_\text{SoD} = a$.

**What the code does:** draws one source charge and an observation point outside (left) and inside (right) the
sphere, with the ratio $r_i/r$.
"""),
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
source = (0.0, 1.0)                                  # a charge at (0, a)
for ax, observation_radius, colour, verdict in [(axes[0], 2.5, 'navy', 'converges'), (axes[1], 0.6, 'darkorange', 'diverges')]:
    angle = np.radians(55)
    observation = (observation_radius * np.sin(angle), observation_radius * np.cos(angle))
    ax.scatter([0], [0], s=100, c='black', zorder=5, label='expansion origin')
    ax.scatter(*source, s=200, c='crimson', zorder=5, label='source charge $q_i$ ($r_i = a$)')
    ax.scatter(*observation, s=150, c=colour, marker='*', zorder=5, label=f'observation point ($r = {observation_radius}a$)')
    ax.annotate('', observation, (0, 0), arrowprops=dict(arrowstyle='->', color=colour, lw=2))
    ax.annotate('', source, (0, 0), arrowprops=dict(arrowstyle='->', color='crimson', lw=2))
    ax.plot(np.cos(CIRCLE_ANGLES), np.sin(CIRCLE_ANGLES), 'g--', lw=2.2, label='sphere of divergence')
    ratio = 1.0 / observation_radius
    ax.text(-3.2, -3.0, f"$r_i/r = {ratio:.2f}$: series {verdict}", fontsize=11,
            bbox=dict(boxstyle='round', fc='lightgreen' if ratio < 1 else 'lightyellow'))
    ax.set_aspect('equal');  ax.set_xlim(-3.5, 3.5);  ax.set_ylim(-3.5, 3.5)
    ax.set_xlabel('$x/a$');  ax.set_ylabel('$z/a$');  ax.legend(fontsize=9, loc='upper right')
axes[0].set_title('outside: $r > r_i$ for every charge');  axes[1].set_title('inside: $r < r_i$')
plt.tight_layout();  plt.show()
"""),
md(r"""
**Analysis.** Outside, each successive term carries one more factor $r_i/r = 0.4$, so the terms shrink geometrically.
Inside, the factor is $1.67$ and each term is larger than the last. Note that the condition involves the distance of
the *charges* from the *origin*, not the distance of the observation point from the charges: a point can be far from
every charge and still lie inside the sphere of divergence if the origin is badly placed (Section 5b).
"""),
md(r"""
### 5b. The sphere depends on the expansion origin

$R_\text{SoD}$ is the largest distance from the **origin** to any charge, so moving the origin changes it:

| Origin | $r_1$ | $r_2$ | $R_\text{SoD}$ |
|:---|:---|:---|:---|
| centre, $(0, 0)$ | $a$ | $a$ | $a$ |
| $(0, +a/2)$ | $a/2$ | $3a/2$ | $3a/2$ (worse) |
| $(0, +a)$, on a charge | $0$ | $2a$ | $2a$ (worse still) |

For two charges the midpoint is the best origin. The moments themselves also depend on the origin (Section 8), even
though the potential they describe does not.

### 5c. How fast does the series converge outside the sphere?

For our two charges the first omitted term after truncating at an odd rank $L$ is the $l = L+2$ term,
$2qa^{L+2} P_{L+2}(\cos\theta)/r^{L+3}$. Dividing by the leading (dipole) term, $2qa\cos\theta/r^2$, gives the
**relative error**

$$\epsilon_L(r, \theta) \approx \left(\frac{a}{r}\right)^{L+1} \frac{|P_{L+2}(\cos\theta)|}{|\cos\theta|}.$$

* Far out ($r \gg a$): even $L = 1$ is good.
* Close to the sphere ($r \to a$): $\epsilon_L \to$ (a factor of order 1) for every $L$, so many ranks are needed.
* On the sphere and inside it the series does not converge at all.

**What the code does:** a map of the relative error for $L = 7$ and a cut along the polar axis ($x = 0$, $z > a$),
where $V_\text{exact} = 2qa/(z^2 - a^2)$. Near the equator $V_\text{exact} \to 0$, so the map divides by
$|V_\text{exact}| + 0.02\,V_\text{typical}$ to avoid dividing by zero.
"""),
code(r"""
rank_for_error_map = 7
error_extent = 5.0
axis_error = np.linspace(-error_extent, error_extent, 300)
X_error_scaled, Z_error_scaled = np.meshgrid(axis_error, axis_error)
X_error, Z_error = X_error_scaled * half_separation_a, Z_error_scaled * half_separation_a
distance_scaled = np.hypot(X_error_scaled, Z_error_scaled)          # r / a

V_exact_error = exact_potential(X_error, Z_error, charges, positions)
V_truncated_error = axial_multipole_potential(X_error, Z_error, moments_two_charges, rank_for_error_map)
V_typical = np.nanpercentile(np.abs(V_exact_error[distance_scaled > 1.1]), 90)
relative_error_map = np.abs(V_truncated_error - V_exact_error) / (np.abs(V_exact_error) + 0.02 * V_typical)
relative_error_map[distance_scaled < 1.02] = np.nan                    # inside the sphere: not defined

z_on_axis = np.linspace(1.05, error_extent, 500) * half_separation_a
V_exact_on_axis = charge_q / (z_on_axis - half_separation_a) - charge_q / (z_on_axis + half_separation_a)
V_truncated_on_axis = axial_multipole_potential(np.zeros((1, z_on_axis.size)), z_on_axis.reshape(1, -1),
                                                moments_two_charges, rank_for_error_map)[0]
relative_error_on_axis = np.abs(V_truncated_on_axis / V_exact_on_axis - 1)

fig, (ax_map, ax_axis) = plt.subplots(1, 2, figsize=(14, 6))
image = ax_map.pcolormesh(X_error_scaled, Z_error_scaled, np.log10(np.clip(relative_error_map, 1e-7, 10)),
                          cmap='hot_r', vmin=-5, vmax=0, shading='auto')
plt.colorbar(image, ax=ax_map, label=r'$\log_{10}$(relative error)')
ax_map.plot(np.cos(CIRCLE_ANGLES), np.sin(CIRCLE_ANGLES), 'g-', lw=2.5, label='$r/a = 1$')
ax_map.scatter([0], [1], c='crimson', s=140, zorder=5);  ax_map.scatter([0], [-1], c='steelblue', s=140, zorder=5)
ax_map.set_aspect('equal');  ax_map.set_xlabel(r'$x/a$');  ax_map.set_ylabel(r'$z/a$');  ax_map.legend(fontsize=9)
ax_map.set_title(rf'relative error, $l \leq {rank_for_error_map}$')
ax_axis.semilogy(z_on_axis / half_separation_a, relative_error_on_axis, lw=2.5, label='computed')
ax_axis.semilogy(z_on_axis / half_separation_a, (half_separation_a / z_on_axis)**(rank_for_error_map + 1), 'k--',
                 label=rf'$(a/z)^{{L+1}}$')
ax_axis.axvline(1.0, c='green', ls='--', lw=2, label='$z/a = 1$')
ax_axis.set_xlabel(r'$z/a$ (polar axis)');  ax_axis.set_ylabel('relative error');  ax_axis.legend();  ax_axis.grid(True, alpha=0.3)
ax_axis.set_title('error along the polar axis')
plt.tight_layout();  plt.show()

for z_value in (1.5, 3.0, 5.0):
    print(f"z/a = {z_value}: relative error = {np.interp(z_value, z_on_axis / half_separation_a, relative_error_on_axis):.3e}"
          f"   (a/z)^(L+1) = {(1 / z_value)**(rank_for_error_map + 1):.3e}")
"""),
md(r"""
**Analysis.** Along the polar axis the computed error and the prediction $(a/z)^{L+1}$ coincide: $3.9\times10^{-2}$
at $z = 1.5a$, $1.5\times10^{-4}$ at $3a$, $2.6\times10^{-6}$ at $5a$. (On the axis the prediction is exact up to the
small higher terms, because $P_l(1) = 1$.) In the map the error has a **petal** pattern: bright radial lines where the
first omitted term, $P_{L+2}(\cos\theta) = P_9$, vanishes, and darker petals between them. It is largest near the
equator, where the dipole term ($\propto\cos\theta$) that we divide by is small. The error contours bunch up against the
circle $r = a$: the sphere of divergence is a hard wall for the expansion.
"""),
]

# =============================================================================
cells += [md(r"""
## Section 6: Interactive explorer

**What:** sliders for the half-separation $a$ and the highest rank $L_\text{max}$; the panels show the relative-error
map and the polar-axis cut, both in units of $a$.

**Things to try.**
1. $L_\text{max} = 1$ (dipole only): large errors out to $r \approx 3a$.
2. Increase $L_\text{max}$ in steps of two and watch the error contours move in towards $r = a$.
3. Change $a$: in units of $a$ the picture does not change. The problem has no other length scale.
4. No value of $L_\text{max}$ fixes anything inside the circle.
"""),
code(r"""
def interactive_error_map(half_separation=1.0, rank=3):
    charges_here = [+1.0, -1.0]
    positions_here = [(0.0, +half_separation), (0.0, -half_separation)]
    extent = 5.0
    axis = np.linspace(-extent, extent, 220)
    X_s, Z_s = np.meshgrid(axis, axis)
    V_ref = exact_potential(X_s * half_separation, Z_s * half_separation, charges_here, positions_here)
    moments_here = axial_moments(charges_here, positions_here, rank)
    V_L = axial_multipole_potential(X_s * half_separation, Z_s * half_separation, moments_here, rank)
    distance = np.hypot(X_s, Z_s)
    typical = np.nanpercentile(np.abs(V_ref[distance > 1.1]), 90)
    error = np.abs(V_L - V_ref) / (np.abs(V_ref) + 0.02 * typical)
    error[distance < 1.02] = np.nan
    z_axis = np.linspace(1.05, extent, 500) * half_separation
    V_axis = 1 / (z_axis - half_separation) - 1 / (z_axis + half_separation)
    V_L_axis = axial_multipole_potential(np.zeros((1, z_axis.size)), z_axis.reshape(1, -1), moments_here, rank)[0]

    fig, (ax_map, ax_axis) = plt.subplots(1, 2, figsize=(13, 5.5))
    image = ax_map.pcolormesh(X_s, Z_s, np.log10(np.clip(error, 1e-7, 10)), cmap='hot_r', vmin=-5, vmax=0, shading='auto')
    plt.colorbar(image, ax=ax_map, label=r'$\log_{10}$(relative error)')
    ax_map.plot(np.cos(CIRCLE_ANGLES), np.sin(CIRCLE_ANGLES), 'g-', lw=2.5)
    ax_map.scatter([0], [1], c='crimson', s=120, zorder=5);  ax_map.scatter([0], [-1], c='steelblue', s=120, zorder=5)
    ax_map.set_aspect('equal');  ax_map.set_xlabel(r'$x/a$');  ax_map.set_ylabel(r'$z/a$')
    ax_map.set_title(rf'$a = {half_separation:.2f}$ bohr, $L \leq {rank}$')
    ax_axis.semilogy(z_axis / half_separation, np.abs(V_L_axis / V_axis - 1), lw=2.5)
    ax_axis.axvline(1.0, c='green', ls='--', lw=2);  ax_axis.set_ylim(1e-8, 2)
    ax_axis.set_xlabel(r'$z/a$ (polar axis)');  ax_axis.set_ylabel('relative error');  ax_axis.grid(True, alpha=0.3)
    plt.tight_layout();  plt.show()


widgets.interact(interactive_error_map,
                 half_separation=widgets.FloatSlider(min=0.5, max=3.0, step=0.25, value=1.0, description='a (bohr)',
                                                     continuous_update=False),
                 rank=widgets.IntSlider(min=1, max=11, step=2, value=3, description='L max', continuous_update=False));
"""),
md(r"""
**Analysis.** With the default $L_\text{max} = 3$, the error is below $10^{-2}$ only beyond about $r = 3a$ on the
axis. Changing $a$ leaves both panels unchanged in units of $a$: the size of the charge distribution is the only
length in the problem, which is why the sphere of divergence, and the convergence, scale with it.
"""),
]

# =============================================================================
cells += [md(r"""
## Section 7: Convergence with rank

At a fixed point outside the sphere the error should fall geometrically with $L$, by about $(a/r)^2$ per step of
two ranks (only odd ranks contribute here). The angular factor $|P_{L+2}(\cos\theta)/\cos\theta|$ makes the rate
depend somewhat on direction.

**What the code does:** for three directions ($\theta = 0°, 45°, 60°$) and five distances, it plots the relative
error against $L$, with the prediction $(a/r)^{L+1}$ as grey dotted lines for $r/a = 1.3$ and 5. The equator
($\theta = 90°$) is left out because $V_\text{exact} = 0$ there, which makes a relative error meaningless.
"""),
code(r"""
odd_ranks = list(range(1, 14, 2))
moments_for_ranks = axial_moments(charges, positions, max(odd_ranks))
distances_over_a = [1.3, 1.5, 2.0, 3.0, 5.0]

fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), sharey=True)
errors_by_direction = {}
for ax, theta_degrees in zip(axes, [0, 45, 60]):
    theta = np.radians(theta_degrees)
    for distance in distances_over_a:
        point_x = np.array([[distance * half_separation_a * np.sin(theta)]])
        point_z = np.array([[distance * half_separation_a * np.cos(theta)]])
        V_reference = exact_potential(point_x, point_z, charges, positions)[0, 0]
        errors = [abs(axial_multipole_potential(point_x, point_z, moments_for_ranks, L)[0, 0] / V_reference - 1) for L in odd_ranks]
        errors_by_direction[(theta_degrees, distance)] = errors
        ax.semilogy(odd_ranks, errors, 'o-', ms=6, label=f'$r/a = {distance}$')
    for distance in [1.3, 5.0]:
        ax.semilogy(odd_ranks, (1 / distance)**(np.array(odd_ranks) + 1), ':', c='grey', lw=1.2)
    ax.set_title(rf'$\theta = {theta_degrees}°$');  ax.set_xlabel('maximum rank $L$');  ax.set_xticks(odd_ranks)
    ax.grid(True, alpha=0.3)
axes[0].set_ylabel('relative error');  axes[0].legend(title='distance', fontsize=9)
plt.suptitle('Convergence with rank in three directions');  plt.tight_layout();  plt.show()

print("error ratio between L = 11 and L = 9, against (a/r)^2:")
for theta_degrees in [0, 45, 60]:
    print(f"  theta = {theta_degrees:2d}:", "  ".join(
        f"r/a={d}: {errors_by_direction[(theta_degrees, d)][5] / errors_by_direction[(theta_degrees, d)][4]:.3f} ({1/d**2:.3f})"
        for d in distances_over_a))
"""),
md(r"""
**Analysis.** On the polar axis the error ratio between $L = 11$ and $L = 9$ equals $(a/r)^2$ to three digits at every
distance, as predicted. At $45°$ and $60°$ the curves are still straight lines on average, but with wiggles, and their
ratios differ from $(a/r)^2$ (for example 0.33 instead of 0.25 at $r = 2a$, $45°$): the angular factor
$|P_{L+2}(\cos\theta)/\cos\theta|$ changes with $L$. The rule of thumb survives: the error falls geometrically, at a
rate set by $a/r$, and convergence is slow close to the sphere ($r/a = 1.3$: a factor of only 0.6 per step).
"""),
md(r"""
> **Exercise 7.1 (Your turn).** Use the convergence law to plan a calculation. You need the potential of the two
> charges to a relative accuracy of $10^{-6}$ on the polar axis. (a) Predict, from $\epsilon_L \approx (a/r)^{L+1}$,
> the smallest odd $L$ that achieves this at $r = 2a$ and at $r = 4a$. (b) Check your predictions with the code.
"""),
code(r"""
# Your turn (Exercise 7.1)
"""),
hint(r"""
**What to do.** (a) Solve $(a/r)^{L+1} \le 10^{-6}$ for $L$: $L + 1 \ge 6\ln 10/\ln(r/a)$; round up to the next odd
$L$. (b) Evaluate the exact potential and the truncated series at the two points on the polar axis ($x = 0$,
$z = 2a$ and $z = 4a$) for $L = 1, 3, \dots, 21$ and find the first $L$ with relative error below $10^{-6}$.

**Useful objects.** `axial_moments(charges, positions, 21)`, `axial_multipole_potential`, `exact_potential`,
`half_separation_a`. Points must be passed as arrays, e.g. `np.array([[0.0]])` and `np.array([[2.0]])`.
""", label="Hint: what to do"),
hint(r"""
```python
moments_high = axial_moments(charges, positions, 21)
for distance in (2.0, 4.0):
    predicted = 6 * np.log(10) / np.log(distance) - 1
    point_x, point_z = np.array([[0.0]]), np.array([[distance * half_separation_a]])
    V_reference = exact_potential(point_x, point_z, charges, positions)[0, 0]
    errors = {L: abs(axial_multipole_potential(point_x, point_z, moments_high, L)[0, 0] / V_reference - 1)
              for L in range(1, 22, 2)}
    print(distance, predicted, min(L for L, e in errors.items() if e < 1e-6))
```
""", label="Hint: code"),
hint(r"""
(a) $L + 1 \ge 6\ln10/\ln(r/a)$: at $r = 2a$, $L + 1 \ge 19.9$, so $L = 19$; at $r = 4a$,
$L + 1 \ge 10.0$, so $L = 9$. (b) The code confirms both: $L = 19$ and $L = 9$. Doubling the distance halves the number
of ranks needed. Close to the sphere of divergence a high accuracy is very expensive; this is the practical reason to
distribute the expansion (Section 9).
""", label=ANALYSIS),
]

# =============================================================================
cells += [md(r"""
## Section 8: The moments depend on the origin

The moments $Q_l$ depend on where we put the expansion origin; the potential they describe does not, **if all ranks
are kept**. At finite rank $L$ different origins give different approximations.

**What the code does:** moves the origin to $z = s$ (so the charges are at $z = a - s$ and $-a - s$ relative to it)
for $s = 0, 0.3, 0.7, 1.0$ (in units of $a$), prints $Q_0 \dots Q_5$, and evaluates the $L = 5$ series at a test
point $(x, z) = (2.5a, 1.0a)$. Note that the observation point must also be measured from the new origin:
$z \to z - s$.
"""),
code(r"""
origin_shifts = [0.0, 0.3, 0.7, 1.0]
rank_shift = 5
moments_by_shift = {}
for shift in origin_shifts:
    positions_from_new_origin = [(x, z - shift * half_separation_a) for x, z in positions]
    moments_by_shift[shift] = axial_moments(charges, positions_from_new_origin, rank_shift)

print("Moments Q_l about an origin at z = s a")
print(f"{'l':>3}" + "".join(f"{'s = ' + str(shift):>12}" for shift in origin_shifts))
for l in range(rank_shift + 1):
    print(f"{l:>3}" + "".join(f"{moments_by_shift[shift][l]:12.4f}" for shift in origin_shifts))

test_x, test_z = np.array([[2.5 * half_separation_a]]), np.array([[1.0 * half_separation_a]])
V_test = exact_potential(test_x, test_z, charges, positions)[0, 0]
print(f"\nAt (x, z) = (2.5a, 1.0a):  V_exact = {V_test:.6f}")
print(f"{'s':>5} {'R_SoD/a':>8} {'r/a':>6} {'V (L=5)':>10} {'rel. error':>11}")
for shift in origin_shifts:
    V_shifted = axial_multipole_potential(test_x, test_z - shift * half_separation_a, moments_by_shift[shift], rank_shift)[0, 0]
    sphere_radius = 1 + shift                                   # farthest charge is the one at -a
    distance = np.hypot(2.5, 1.0 - shift)
    print(f"{shift:5.1f} {sphere_radius:8.1f} {distance:6.2f} {V_shifted:10.6f} {abs(V_shifted / V_test - 1):11.2e}")
"""),
md(r"""
**Analysis.** The dipole $Q_1 = 2qa$ is the same for every origin: the first non-zero moment of a distribution
never depends on the origin (here the charge is zero). All higher moments change, and even ranks appear that were
zero by symmetry about the centre. The potential at the test point is reproduced to $8\times10^{-4}$ with the centred
origin, but only to 1 %, 3 % and 24 % as the origin moves towards the positive charge. Moving the origin makes the
sphere of divergence larger ($R_\text{SoD} = a + s$) while the test point gets no farther away, so the convergence
ratio $R_\text{SoD}/r$ grows from 0.37 to 0.8.
"""),
md(r"""
> **Exercise 8.1 (Your turn).** Shifting the origin can also *help*. Take the asymmetric pair $+2q$ at $z = +a$ and
> $-q$ at $z = -a$. (a) Which origin on the $z$ axis gives the smallest sphere of divergence? (b) Compare the error of
> the $L = 3$ series at $(x, z) = (0, 2.5a)$ for origins at $z = 0$ and $z = +0.5a$. Is the smaller sphere always the
> better choice at a given point?
"""),
code(r"""
# Your turn (Exercise 8.1)
"""),
hint(r"""
**What to do.** (a) $R_\text{SoD}$ is the largest distance from the origin to a charge. (b) For each origin $s$
(0 and $a$), compute the moments from the positions measured from the origin, $(x, z - s)$, evaluate the series at the
point measured from the same origin, $(0, 3a - s)$, and compare with the exact potential at $(0, 3a)$. (c) Compare
the distance of $(0, -1.5a)$ from each origin with that origin's $R_\text{SoD}$.

**Useful objects.** `axial_moments`, `axial_multipole_potential`, `exact_potential`, `half_separation_a`, `charge_q`.
""", label="Hint: what to do"),
hint(r"""
```python
a, q = half_separation_a, charge_q
pair_charges, pair_positions = [-q, +q], [(0.0, 0.0), (0.0, 2 * a)]
for point_z in (3.0 * a, -1.5 * a):
    V_reference = exact_potential(np.array([[0.0]]), np.array([[point_z]]), pair_charges, pair_positions)[0, 0]
    for shift in (0.0, 1.0):
        moments = axial_moments(pair_charges, [(x, z - shift * a) for x, z in pair_positions], 3)
        V_L = axial_multipole_potential(np.array([[0.0]]), np.array([[point_z - shift * a]]), moments, 3)[0, 0]
        print(point_z, shift, abs(V_L / V_reference - 1))
```
""", label="Hint: code"),
hint(r"""
(a) With the origin on the $-q$ charge, $R_\text{SoD} = 2a$; at the midpoint, $z = a$, it is $a$.
(b) At $(0, 3a)$ the error of the $L = 3$ series is 30 % about the charge and 6 % about the midpoint: the convergence
ratio is $2a/3a = 0.67$ against $a/2a = 0.5$. (c) The point $(0, -1.5a)$ is *inside* the sphere of divergence of the
origin at $z = 0$ ($1.5a < 2a$), and the series fails there (error 240 %); about the midpoint it is outside
($2.5a > a$) and the error is 2.6 %. A badly placed origin can put points that are far from every charge inside the
sphere of divergence.
""", label=ANALYSIS),
]

# =============================================================================
cells += [md(r"""
## Section 9: Distributed multipoles: smaller spheres of divergence

The sphere of divergence is set by the charge **farthest** from the origin. For an extended molecule it is large, and
the expansion is useful only far away.

**The idea of distributed multipole analysis (DMA; Stone, 1981):** divide the charges into groups, give each group
its own expansion **site** $\mathbf c_k$, and add the expansions:

$$V_\text{DMA}(\mathbf r) = \sum_k V^{(k)}(\mathbf r - \mathbf c_k), \qquad
R_\text{SoD}^{(k)} = \max_{i \in k} |\mathbf r_i - \mathbf c_k| .$$

Each site's series converges outside its own, small, sphere. The total moments are unchanged (the site moments add up
to them, once shifted to a common origin), but the region where the model is valid now hugs the molecule.

### The six-charge "molecule"

Two neutral groups of three charges:

* group A near $z = +1.5$: $+2$ on the axis at $(0, 1.5)$, and $-1$ at $(\pm0.4, 1.3)$;
* group B, the mirror image with opposite signs: $-2$ at $(0, -1.5)$, $+1$ at $(\pm0.4, -1.3)$.

Each group has a local dipole along $+z$, so the molecule has a dipole; it has no charge and (by the symmetry
$z \to -z$, $q \to -q$) no even moments.

**Note:** four of the charges are **off** the $z$ axis, so the axial formula of Section 3 does not apply (see
Exercise 9.1). We need the **full** multipole expansion, which keeps the dependence on the angle $\omega_i$ between
$\mathbf r$ and each $\mathbf r_i$:

$$V_L(\mathbf r) = \sum_i q_i \sum_{l=0}^{L} \frac{r_i^l}{r^{l+1}}\, P_l(\cos\omega_i), \qquad \cos\omega_i = \hat{\mathbf r}\cdot\hat{\mathbf r}_i .$$

This is exactly the multipole series truncated at rank $L$ with all $2l+1$ components of each rank (Stone's
$Q_{l\kappa}$), written without computing the moments explicitly. For charges on the axis it reduces to the axial
formula.
"""),
code(r"""
def full_multipole_potential(X, Z, charges, positions, L, origin=(0.0, 0.0)):
    '''
    Multipole expansion of point charges about `origin`, truncated at rank L, with all components of each rank:
        V_L = sum_i q_i sum_{l<=L} r_i^l / r^(l+1) P_l(cos omega_i),   cos omega_i = (r . r_i) / (r r_i).
    Charges and observation points lie in the xz plane; distances are measured from `origin`.
    '''
    X_rel, Z_rel = X - origin[0], Z - origin[1]
    r = np.maximum(np.hypot(X_rel, Z_rel), 1e-14)
    potential = np.zeros_like(X, dtype=float)
    for charge, (x_i, z_i) in zip(charges, positions):
        x_rel, z_rel = x_i - origin[0], z_i - origin[1]
        r_i = np.hypot(x_rel, z_rel)
        if r_i < 1e-14:                          # a charge at the origin is a pure monopole
            potential += charge / r
            continue
        cos_omega = (X_rel * x_rel + Z_rel * z_rel) / (r * r_i)
        for l in range(L + 1):
            potential += charge * r_i**l * eval_legendre(l, cos_omega) / r**(l + 1)
    return potential


charges_group_A   = [+2.0, -1.0, -1.0]
positions_group_A = [(0.0, 1.5), (+0.4, 1.3), (-0.4, 1.3)]
charges_group_B   = [-2.0, +1.0, +1.0]
positions_group_B = [(0.0, -1.5), (+0.4, -1.3), (-0.4, -1.3)]
charges_six   = charges_group_A + charges_group_B
positions_six = positions_group_A + positions_group_B

site_A, site_B = (0.0, +1.5), (0.0, -1.5)          # DMA sites, on the +2 and -2 charges
sod_radius_single_centre = max(np.hypot(x, z) for x, z in positions_six)
sod_radius_A = max(np.hypot(x - site_A[0], z - site_A[1]) for x, z in positions_group_A)
sod_radius_B = max(np.hypot(x - site_B[0], z - site_B[1]) for x, z in positions_group_B)

# Check: for the two axial charges of Sections 1-8 the full expansion equals the axial one.
check_x, check_z = np.array([[0.7, 2.0, -1.3]]), np.array([[1.9, -0.4, 2.2]])
print("full vs axial expansion for the two-charge system (L = 5):",
      np.allclose(full_multipole_potential(check_x, check_z, charges, positions, 5),
                  axial_multipole_potential(check_x, check_z, moments_two_charges, 5)))
print(f"\nsphere of divergence: single centre {sod_radius_single_centre:.3f} bohr;"
      f" site A {sod_radius_A:.3f} bohr; site B {sod_radius_B:.3f} bohr  (ratio {sod_radius_single_centre / sod_radius_A:.2f})")
"""),
md(r"""
**Analysis.** For the two on-axis charges the full expansion agrees with the axial one, as it must. For the six-charge
molecule the single-centre sphere has radius 1.5 bohr (it passes through the $\pm2$ charges), while each DMA site
sphere has radius 0.447 bohr: 3.4 times smaller. The DMA spheres enclose only their own groups.
"""),
md(r"""
**What:** the exact potential, the single-centre expansion and the DMA expansion on a grid (row 1), and their relative
errors (row 2), for a chosen rank `rank_six` (default 3). Points inside a sphere of divergence are left blank in the
error maps. **Why:** to see where each model can be trusted.
"""),
code(r"""
rank_six = 3                          # change me: 1, 3, 5, 7
extent_six = 5.5                      # plot from -5.5 to +5.5 in units of 1.5 bohr (the group distance)
unit_six = 1.5
axis_six = np.linspace(-extent_six, extent_six, 240)
X_six_scaled, Z_six_scaled = np.meshgrid(axis_six, axis_six)
X_six, Z_six = X_six_scaled * unit_six, Z_six_scaled * unit_six
blank_six = near_a_charge(X_six, Z_six, positions_six, 0.14 * unit_six)

V_exact_six = exact_potential(X_six, Z_six, charges_six, positions_six)
V_single_six = full_multipole_potential(X_six, Z_six, charges_six, positions_six, rank_six)
V_dma_six = (full_multipole_potential(X_six, Z_six, charges_group_A, positions_group_A, rank_six, origin=site_A)
             + full_multipole_potential(X_six, Z_six, charges_group_B, positions_group_B, rank_six, origin=site_B))
for V in (V_exact_six, V_single_six, V_dma_six):
    V[blank_six] = np.nan

distance_from_origin = np.hypot(X_six, Z_six)
inside_single = distance_from_origin < 1.02 * sod_radius_single_centre
inside_dma = (np.hypot(X_six - site_A[0], Z_six - site_A[1]) < 1.02 * sod_radius_A) | \
             (np.hypot(X_six - site_B[0], Z_six - site_B[1]) < 1.02 * sod_radius_B)
V_typical_six = np.nanpercentile(np.abs(V_exact_six[~inside_single & ~blank_six]), 90)


def log_relative_error(V_model, inside):
    error = np.abs(V_model - V_exact_six) / (np.abs(V_exact_six) + 0.03 * V_typical_six)
    error[inside] = np.nan
    return np.log10(np.clip(error, 1e-7, 10))


log_error_single, log_error_dma = log_relative_error(V_single_six, inside_single), log_relative_error(V_dma_six, inside_dma)


def draw_spheres(ax):
    ax.plot(sod_radius_single_centre / unit_six * np.cos(CIRCLE_ANGLES), sod_radius_single_centre / unit_six * np.sin(CIRCLE_ANGLES), 'k--', lw=1.5)
    for site, radius, colour in [(site_A, sod_radius_A, 'g'), (site_B, sod_radius_B, 'm')]:
        ax.plot((site[0] + radius * np.cos(CIRCLE_ANGLES)) / unit_six, (site[1] + radius * np.sin(CIRCLE_ANGLES)) / unit_six, colour, lw=1.5)
    for charge, (x_i, z_i) in zip(charges_six, positions_six):
        ax.scatter(x_i / unit_six, z_i / unit_six, s=35 * abs(charge), c='crimson' if charge > 0 else 'steelblue', zorder=5)
    ax.set_aspect('equal');  ax.set_xlabel('$x$ / 1.5 bohr');  ax.set_ylabel('$z$ / 1.5 bohr')


potential_limit = 0.1
fig, axes = plt.subplots(2, 3, figsize=(17, 10.5), gridspec_kw={'hspace': 0.3})
for ax, V, title in zip(axes[0], [V_exact_six, V_single_six, V_dma_six],
                        ['exact', rf'single centre, $l \leq {rank_six}$', rf'DMA, $l \leq {rank_six}$']):
    image_potential = ax.pcolormesh(X_six_scaled, Z_six_scaled, np.clip(V, -potential_limit, potential_limit), cmap='RdBu_r',
                                    vmin=-potential_limit, vmax=potential_limit, shading='auto')
    draw_spheres(ax);  ax.set_title(title)
axes[1, 0].axis('off')
axes[1, 0].text(0.0, 0.5, "dashed black: single-centre sphere\ngreen, magenta: DMA site spheres\n\n"
                "error maps are blank inside\nthe relevant spheres", fontsize=12, transform=axes[1, 0].transAxes)
for ax, log_error, title in zip(axes[1, 1:], [log_error_single, log_error_dma],
                                [rf'single-centre error, $l \leq {rank_six}$', rf'DMA error, $l \leq {rank_six}$']):
    image_error = ax.pcolormesh(X_six_scaled, Z_six_scaled, log_error, cmap='hot_r', vmin=-5, vmax=0, shading='auto')
    draw_spheres(ax);  ax.set_title(title)
fig.colorbar(image_potential, ax=axes[0].tolist(), fraction=0.012, pad=0.02, label='$V$ (a.u.)')
fig.colorbar(image_error, ax=axes[1, 1:].tolist(), fraction=0.015, pad=0.02, label=r'$\log_{10}$(relative error)')
plt.show()

for radius in (2.0, 3.0, 5.0):                     # median error on circles about the origin (in bohr)
    on_circle = np.abs(distance_from_origin - radius) < 0.05
    print(f"r = {radius} bohr: median relative error  single centre {np.nanmedian(10**log_error_single[on_circle]):.1e},"
          f"  DMA {np.nanmedian(10**log_error_dma[on_circle]):.1e}")
"""),
md(r"""
**Analysis.** With $L = 3$ the single-centre expansion is poor everywhere close to the molecule: the median error is
2 on a circle of 2 bohr, 0.44 at 3 bohr and still 3 % at 5 bohr. The DMA expansion with the same rank is 1–3 % at 2–3
bohr and $5\times10^{-4}$ at 5 bohr, about 70 times better. The DMA error map is pale almost everywhere outside the two
small site spheres; the single-centre map is dark out to the edge of the plot, crossed by bright radial lines where
the first omitted term changes sign. Change `rank_six` to 1, 5 or 7 to see how both maps respond.
"""),
md(r"""
**What:** the relative error on a circle of radius $2.5 \times 1.5 = 3.75$ bohr around the origin, as a function of
the polar angle, for $L = 1, 3, 5, 7$ and both models. **Why:** a quantitative version of the maps, and a check that
the error falls steadily with rank for both models outside their spheres.
"""),
code(r"""
ring_radius = 2.5 * unit_six
ring_angles = np.linspace(0, np.pi, 361)
ring_x, ring_z = (ring_radius * np.sin(ring_angles)).reshape(1, -1), (ring_radius * np.cos(ring_angles)).reshape(1, -1)
V_exact_ring = exact_potential(ring_x, ring_z, charges_six, positions_six)[0]
V_typical_ring = np.max(np.abs(V_exact_ring))

fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
print(f"{'L':>3} {'single centre (median)':>24} {'DMA (median)':>14}")
for L, colour in zip([1, 3, 5, 7], ['tab:blue', 'tab:green', 'tab:orange', 'tab:red']):
    V_single_ring = full_multipole_potential(ring_x, ring_z, charges_six, positions_six, L)[0]
    V_dma_ring = (full_multipole_potential(ring_x, ring_z, charges_group_A, positions_group_A, L, origin=site_A)
                  + full_multipole_potential(ring_x, ring_z, charges_group_B, positions_group_B, L, origin=site_B))[0]
    error_single = np.abs(V_single_ring - V_exact_ring) / (np.abs(V_exact_ring) + 0.03 * V_typical_ring)
    error_dma = np.abs(V_dma_ring - V_exact_ring) / (np.abs(V_exact_ring) + 0.03 * V_typical_ring)
    axes[0].semilogy(np.degrees(ring_angles), error_single, color=colour, label=f'$L = {L}$')
    axes[1].semilogy(np.degrees(ring_angles), error_dma, color=colour, label=f'$L = {L}$')
    print(f"{L:3d} {np.median(error_single):24.1e} {np.median(error_dma):14.1e}")
for ax, title in zip(axes, ['single centre', 'DMA']):
    ax.set_title(f'{title}, $r$ = {ring_radius:.2f} bohr');  ax.set_xlabel(r'polar angle $\theta$ (degrees)')
    ax.axvline(90, c='grey', ls=':');  ax.grid(True, alpha=0.3);  ax.legend()
axes[0].set_ylabel('relative error')
plt.tight_layout();  plt.show()
"""),
md(r"""
**Analysis.** On this circle (3.75 bohr, 2.5 times the single-centre sphere radius) both models converge, but at very
different rates. The median single-centre error falls from 0.42 ($L = 1$) to $3\times10^{-3}$ ($L = 7$), a factor of
about 5 per step of two ranks. The DMA error falls from 0.21 to $1.7\times10^{-6}$, a factor of 20 to 100 per step. The
ratio of the sphere radius to the distance controls the rate: $1.5/3.75 = 0.4$ for the single centre, against roughly
$0.45/2.3 \approx 0.2$ for the DMA sites as seen from the nearest part of the circle. At $\theta = 90°$ both errors
vanish: by symmetry the potential is zero on the plane $z = 0$ in every model.
"""),
md(r"""
> **Exercise 9.1 (Your turn): a false alley.** Suppose we ignore the warning and use the *axial* formula for the
> six-charge molecule: compute `axial_moments(charges_six, positions_six, L)` and evaluate
> `axial_multipole_potential` on the same ring as above for $L = 1, 3, 5, 7$. (a) Does the error fall with $L$?
> (b) Where on the ring is it small? (c) Explain what the axial formula has done to the four off-axis charges.
"""),
code(r"""
# Your turn (Exercise 9.1)
"""),
hint(r"""
**What to do.** For each $L$ compute the axial moments of all six charges about the origin, evaluate the axial series
at `ring_x, ring_z`, and print the median relative error (use the same denominator as above:
`np.abs(V_exact_ring) + 0.03 * V_typical_ring`). Plot the error against the angle for one $L$.
For (c), recall Step 3 of the derivation: which angle does the axial formula use for each charge, and which charge
distribution has the *same* axial moments as a point charge at $(0.4, 1.3)$?

**Useful objects.** `axial_moments`, `axial_multipole_potential`, `ring_x`, `ring_z`, `ring_angles`,
`V_exact_ring`, `V_typical_ring`, `charges_six`, `positions_six`.
""", label="Hint: what to do"),
hint(r"""
```python
for L in (1, 3, 5, 7):
    axial = axial_multipole_potential(ring_x, ring_z, axial_moments(charges_six, positions_six, L), L)[0]
    error = np.abs(axial - V_exact_ring) / (np.abs(V_exact_ring) + 0.03 * V_typical_ring)
    print(L, np.median(error))
plt.semilogy(np.degrees(ring_angles), error); plt.xlabel('theta (degrees)'); plt.show()
```
""", label="Hint: code"),
hint(r"""
(a) The axial formula improves from $L = 1$ to $L = 3$ (0.42 to 0.11) and then **stops**: the median
error is about 0.2 for $L = 5$ and 7, while the full expansion keeps falling (0.019, 0.003). (b) The error is small
only near the $z$ axis ($\theta \approx 0°, 180°$), where the angle $\omega_i$ between the observation point and each
charge happens to equal what the axial formula assumes. (c) The axial moments $Q_l = \sum_i q_i r_i^l P_l(\cos\theta_i)$
depend only on each charge's distance and polar angle, not on its azimuth. They are therefore the moments of a
different, axially symmetric distribution: each off-axis $-1$ charge has been smeared into a **ring** of charge around
the $z$ axis. The series converges, but to the potential of the rings, not of the point charges. Converging is not
the same as converging to the right answer: always check that the formula matches the symmetry of the charges.
""", label=ANALYSIS),
]

# =============================================================================
cells += [md(r"""
## Summary

| What we did | Key result |
|:---|:---|
| Defined the multipole expansion | $V = \sum_l Q_l P_l(\cos\theta)/r^{l+1}$ (axial charges); rank $l$ falls off as $1/r^{l+1}$ |
| Moments of $\pm q$ at $\pm a$ | $Q_l = 2qa^l$ (odd $l$), 0 (even $l$): the moments do not shrink with rank |
| Exact vs truncated | accurate outside the sphere of divergence, meaningless inside |
| Sphere of divergence | $R_\text{SoD} = \max_i r_i$ about the chosen origin |
| Convergence rate | relative error $\approx (a/r)^{L+1}$ for the dipole pair: fast far out, slow near the sphere |
| Origin dependence | moments change with origin; at finite rank so does the accuracy at a given point |
| Distributed expansion | small site spheres: accurate much closer to the molecule at the same rank |
| Off-axis charges | need the full expansion (all $2l+1$ components per rank); the axial formula fails |

### Next steps

| Notebook | Topic |
|:---|:---|
| `1_introduction/I2` | Interaction **energies** from multipoles; single-centre vs distributed |
| `2_aim_introduction/A1`, `A2` | How to divide a continuous electron density into atoms |
| `3_computational/01` | Distributed multipoles of real molecules (Psi4 + horton-part) |
"""),
md(r"""
---
## Solutions
"""),
solution("3.1", r"""
```python
q, a = charge_q, half_separation_a
quadrupole_charges = [+q, -2 * q, +q]
quadrupole_positions = [(0.0, a), (0.0, 0.0), (0.0, -a)]
quadrupole_moments = axial_moments(quadrupole_charges, quadrupole_positions, 6)
print("Q_0 ... Q_6:", np.round(quadrupole_moments, 6))      # expected: 0, 0, 2qa^2, 0, 2qa^4, 0, 2qa^6

z_axis = np.linspace(1.5 * a, 5 * a, 8).reshape(1, -1)
x_axis = np.zeros_like(z_axis)
V_ref = exact_potential(x_axis, z_axis, quadrupole_charges, quadrupole_positions)
print("z/a:", np.round(z_axis[0] / a, 2))
for L in (2, 4):
    V_L = axial_multipole_potential(x_axis, z_axis, quadrupole_moments, L)
    print(f"L = {L} relative error:", np.array2string(np.abs(V_L / V_ref - 1)[0], precision=2))
```
$Q_2 = Q_4 = Q_6 = 2qa^l$, all others zero; the relative errors on the axis are close to $(a/z)^{L}$ for $L = 2, 4$.
"""),
solution("7.1", r"""
```python
moments_high = axial_moments(charges, positions, 21)
for distance in (2.0, 4.0):
    predicted = 6 * np.log(10) / np.log(distance) - 1
    point_x, point_z = np.array([[0.0]]), np.array([[distance * half_separation_a]])
    V_reference = exact_potential(point_x, point_z, charges, positions)[0, 0]
    errors = {L: abs(axial_multipole_potential(point_x, point_z, moments_high, L)[0, 0] / V_reference - 1)
              for L in range(1, 22, 2)}
    found = min(L for L, error in errors.items() if error < 1e-6)
    print(f"r = {distance}a: need L + 1 >= {predicted + 1:.1f}, i.e. L >= {predicted:.1f};  first odd L that works: {found}")
```
$L = 19$ at $r = 2a$ and $L = 9$ at $r = 4a$, as predicted.
"""),
solution("8.1", r"""
```python
a, q = half_separation_a, charge_q
pair_charges, pair_positions = [-q, +q], [(0.0, 0.0), (0.0, 2 * a)]
for shift in (0.0, 1.0):
    print(f"origin at z = {shift}a: R_SoD = {max(abs(z - shift * a) for _, z in pair_positions):.1f}a")
for point_z in (3.0 * a, -1.5 * a):
    V_reference = exact_potential(np.array([[0.0]]), np.array([[point_z]]), pair_charges, pair_positions)[0, 0]
    for shift in (0.0, 1.0):
        moments = axial_moments(pair_charges, [(x, z - shift * a) for x, z in pair_positions], 3)
        V_L = axial_multipole_potential(np.array([[0.0]]), np.array([[point_z - shift * a]]), moments, 3)[0, 0]
        print(f"point z = {point_z / a:+.1f}a, origin {shift}a: relative error {abs(V_L / V_reference - 1):.2e}")
```
$R_\text{SoD}$ is $2a$ about the charge and $a$ about the midpoint; at $(0, 3a)$ the errors are 30 % and 6 %; at
$(0, -1.5a)$ only the midpoint origin converges (2.6 % against 240 %).
"""),
solution("9.1", r"""
```python
print(f"{'L':>3} {'axial formula':>14} {'full expansion':>15}")
for L in (1, 3, 5, 7):
    axial = axial_multipole_potential(ring_x, ring_z, axial_moments(charges_six, positions_six, L), L)[0]
    full = full_multipole_potential(ring_x, ring_z, charges_six, positions_six, L)[0]
    denominator = np.abs(V_exact_ring) + 0.03 * V_typical_ring
    print(f"{L:3d} {np.median(np.abs(axial - V_exact_ring) / denominator):14.1e} {np.median(np.abs(full - V_exact_ring) / denominator):15.1e}")
plt.semilogy(np.degrees(ring_angles), np.abs(axial - V_exact_ring) / denominator, label='axial formula, L = 7')
plt.semilogy(np.degrees(ring_angles), np.abs(full - V_exact_ring) / denominator, label='full expansion, L = 7')
plt.xlabel(r'$\theta$ (degrees)'); plt.ylabel('relative error'); plt.legend(); plt.show()
```
The axial formula stalls at a median error of about 0.2 because it describes rings, not point charges; the full
expansion converges.
"""),
]

write(OUT, cells)
