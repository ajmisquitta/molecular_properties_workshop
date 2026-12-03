"""Build notebooks/2_aim_introduction/A1_divergences_1D.ipynb.  Run: python notebooks/_build/build_A1.py

Conventions: every code cell is preceded by a short "what and why" note and followed by an **Analysis** cell;
exercises ("Your turn") have three collapsed blocks (Hint: what to do, Hint: code, Analysis); worked solutions
are at the end, in exercise order.
"""

from pathlib import Path

from nbtools import code, hint, md, solution, write

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "2_aim_introduction" / "A1_divergences_1D.ipynb"
ANALYSIS = "Analysis (open after you have tried the exercise)"
cells = []

# =============================================================================
cells += [md(r"""
# A1: Divergences and distances between 1D densities

**Course:** Multipoles and Distributed Multipoles · **Author:** A. J. Misquitta, QMUL CEPQT

---

Atoms-in-molecules (AIM) methods divide a molecular electron density into atoms by asking how *different* an atomic
density is from a reference (a "pro-atom"). The answer depends on how we measure the difference. This notebook gives
hands-on experience with the common measures of dissimilarity between two densities $P$ and $Q$. Working in 1D lets us
plot both the densities and the **local (pointwise) contribution** to each measure, which shows at once which part of
the density each measure "cares about".

### Measures covered

| Symbol | Name | Formula | Symmetric? | Range |
|:---|:---|:---|:---|:---|
| $D_{\rm KL}(P\|Q)$ | Kullback–Leibler (KL) divergence | $\int P\ln(P/Q)\,{\rm d}x$ | no | $[0,\infty)$ |
| $D_{\rm KL}(Q\|P)$ | reverse KL | $\int Q\ln(Q/P)\,{\rm d}x$ | no | $[0,\infty)$ |
| JSD$(P,Q)$ | Jensen–Shannon divergence | $\tfrac12 D_{\rm KL}(P\|M)+\tfrac12 D_{\rm KL}(Q\|M)$, $M = \tfrac12(P+Q)$ | yes | $[0,\ln 2]$ |
| $\|P-Q\|_1$ | $L^1$ distance | $\int|P-Q|\,{\rm d}x$ | yes | $[0,2]$ |
| $\|P-Q\|_2$ | $L^2$ distance | $(\int(P-Q)^2\,{\rm d}x)^{1/2}$ | yes | $[0,\infty)$ |
| $H(P,Q)$ | Hellinger distance | $(\tfrac12\int(\sqrt P-\sqrt Q)^2\,{\rm d}x)^{1/2}$ | yes | $[0,1]$ |

(The ranges assume normalised densities, $\int P = \int Q = 1$.)

### Central question

> *Which measures are sensitive to the **core** (where the density is high) and which to the **tail** (where it is
> low)?*

The answer matters for AIM methods: the tail of an atomic density governs the long-range electrostatic
(penetration) and dispersion interactions, even though it holds very few electrons.

**How to use this notebook.** Run the cells in order. After each result there is a short **Analysis**. Cells marked
**Your turn** ask you to write code; below each one are a hint in words, a hint in code, and an analysis to open after
you have tried. Worked solutions are at the end.
"""),
md(r"""
### Set-up

**What:** imports, plotting defaults, a colour for each measure, and the grid. **Why:** every density is sampled on
the same grid `x_grid` (4000 points on $[-8, 8]$), and every integral is a trapezoidal sum over it.
"""),
code(r"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.integrate import trapezoid

plt.rcParams.update({'font.size': 12, 'axes.labelsize': 13, 'axes.titlesize': 14, 'legend.fontsize': 11,
                     'lines.linewidth': 2.0, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 90})

COLOURS = {'P': '#1a6faf', 'Q': '#d94f3c', 'KL(P||Q)': '#2ca02c', 'KL(Q||P)': '#9467bd', 'JSD': '#8c564b',
           'L1': '#e377c2', 'L2': '#ff7f0e', 'Hellinger': '#17becf'}

x_grid = np.linspace(-8, 8, 4000)
print(f"Grid: {len(x_grid)} points on [{x_grid[0]}, {x_grid[-1]}], spacing {x_grid[1] - x_grid[0]:.4f}")
"""),
]

# =============================================================================
cells += [md(r"""
---
## 1. Model densities

**What:** three families of normalised densities ($\int \rho\,{\rm d}x = 1$):

* `gaussian(x, mean, width)`: $\mathcal N(\mu, \sigma^2)$; tails fall off as $e^{-x^2/2\sigma^2}$ (faster than exponential).
* `laplace(x, mean, scale)`: $e^{-|x-\mu|/b}/2b$; tails fall off **exponentially**, like a real atomic density,
  $\rho(r) \sim e^{-2\sqrt{2I}\,r}$ (with $I$ the ionisation energy).
* `core_tail_mixture`: a sharp core plus a weak, broad tail.

**Why:** Gaussians are the usual "toy" density; the Laplace density has the exponential tail of a real atom. Comparing
them tells us how each measure treats tails of different shapes.
"""),
code(r"""
def gaussian(x, mean=0.0, width=1.0):
    '''Normal density N(mean, width**2).'''
    return np.exp(-0.5 * ((x - mean) / width)**2) / (width * np.sqrt(2 * np.pi))


def laplace(x, mean=0.0, scale=1.0):
    '''Laplace density exp(-|x - mean| / scale) / (2 scale). Variance 2 scale**2; exponential tails.'''
    return np.exp(-np.abs(x - mean) / scale) / (2.0 * scale)


def core_tail_mixture(x, core_width=0.4, tail_width=2.5, core_weight=0.85):
    '''core_weight * N(0, core_width**2) + (1 - core_weight) * N(0, tail_width**2): sharp core plus broad tail.'''
    return core_weight * gaussian(x, 0, core_width) + (1 - core_weight) * gaussian(x, 0, tail_width)


def normalise(density, x):
    '''Rescale a density on the grid x so that it integrates to 1.'''
    return density / trapezoid(density, x)


for name, density in [('Gaussian', gaussian(x_grid)), ('Laplace', laplace(x_grid)), ('mixture', core_tail_mixture(x_grid))]:
    print(f"  integral of {name:9s} = {trapezoid(density, x_grid):.6f}")
"""),
md(r"""
**Analysis.** The Gaussian integrates to 1 to six figures. The Laplace density and the mixture lose about
$3\times10^{-4}$ and $2\times10^{-4}$: their slower tails extend beyond $|x| = 8$, where the grid ends. This is the 1D
version of a practical problem in AIM codes: the integration grid must extend far enough to hold the density tail.
"""),
]

# =============================================================================
cells += [md(r"""
---
## 2. The measures

Each function returns **two** things:

1. `total`: the value of the measure (a number);
2. `local`: the **integrand** at each grid point, so that `total` is (a simple function of) `trapezoid(local, x)`.

Plotting `local` shows *where* each measure gets its value.

**KL divergence**, $D_{\rm KL}(P\|Q) = \int P\ln(P/Q)\,{\rm d}x \ge 0$, is zero only when $P = Q$ and is not symmetric.
Its integrand $P\ln(P/Q)$ can be **negative** wherever $Q > P$; only the total is guaranteed to be non-negative.

**Floor value.** $\ln(P/Q)$ is undefined where a density is exactly zero. The code replaces values below
`DENSITY_FLOOR` $= 10^{-300}$ by the floor; this matters only in Section 6.
"""),
code(r"""
DENSITY_FLOOR = 1e-300    # smallest density allowed inside a logarithm


def kl_divergence(p, q, x):
    '''D_KL(P || Q) = integral P ln(P/Q).  local = P ln(P/Q).'''
    p, q = np.maximum(p, DENSITY_FLOOR), np.maximum(q, DENSITY_FLOOR)
    local = p * np.log(p / q)
    return trapezoid(local, x), local


def l1_distance(p, q, x):
    '''||P - Q||_1 = integral |P - Q|.  local = |P - Q|.'''
    local = np.abs(p - q)
    return trapezoid(local, x), local


def l2_distance(p, q, x):
    '''||P - Q||_2 = sqrt(integral (P - Q)^2).  local = (P - Q)^2.'''
    local = (p - q)**2
    return np.sqrt(trapezoid(local, x)), local


def hellinger_distance(p, q, x):
    '''H(P, Q) = sqrt(1/2 integral (sqrt P - sqrt Q)^2), in [0, 1].  local = (sqrt P - sqrt Q)^2 / 2.'''
    local = 0.5 * (np.sqrt(np.maximum(p, 0)) - np.sqrt(np.maximum(q, 0)))**2
    return np.sqrt(trapezoid(local, x)), local


def js_divergence(p, q, x):
    '''Jensen-Shannon divergence, symmetric, in [0, ln 2]: the mean KL divergence of P and Q from M = (P + Q)/2.'''
    mixture = 0.5 * (p + q)
    kl_p_m, local_p_m = kl_divergence(p, mixture, x)
    kl_q_m, local_q_m = kl_divergence(q, mixture, x)
    return 0.5 * (kl_p_m + kl_q_m), 0.5 * (local_p_m + local_q_m)


def all_measures(p, q, x):
    '''Dictionary {name: (total, local)} of every measure.'''
    return {'KL(P||Q)': kl_divergence(p, q, x), 'KL(Q||P)': kl_divergence(q, p, x), 'JSD': js_divergence(p, q, x),
            'L1': l1_distance(p, q, x), 'L2': l2_distance(p, q, x), 'Hellinger': hellinger_distance(p, q, x)}


def tail_fraction(local, x, tail_start):
    '''Fraction of the integral of `local` that comes from |x| > tail_start (can be negative for KL).'''
    in_tail = np.abs(x) > tail_start
    return trapezoid(np.where(in_tail, local, 0.0), x) / trapezoid(local, x)


# Sanity checks: every measure is zero for identical densities; KL is not symmetric.
standard_normal = gaussian(x_grid)
print({name: round(value[0], 12) for name, value in all_measures(standard_normal, standard_normal, x_grid).items()})
narrow = gaussian(x_grid, 0, 0.5)
print(f"KL(N(0,1) || N(0,0.25)) = {kl_divergence(standard_normal, narrow, x_grid)[0]:.4f},  "
      f"KL(N(0,0.25) || N(0,1)) = {kl_divergence(narrow, standard_normal, x_grid)[0]:.4f}")
"""),
md(r"""
**Analysis.** All six measures vanish for identical densities, as they must. Swapping the arguments of the KL
divergence changes its value by a factor of 2.5 (0.807 against 0.318). The analytic values for two Gaussians,
$\ln(\sigma_Q/\sigma_P) + \sigma_P^2/2\sigma_Q^2 - \tfrac12$, are 0.8069 and 0.3181, so the grid is fine enough.
"""),
md(r"""
### A four-panel "dashboard"

**What:** `dashboard(p, q, x, ...)` draws (a) the two densities, (b) the local contributions of four measures, (c) a
zoom on the tail region $x > $ `tail_start`, with the percentage of each measure coming from $|x| > $ `tail_start`,
and (d) the values of all six measures. It also returns the dictionary of measures. **Why:** we will use the same
picture for every pair of densities, so they can be compared at a glance.
"""),
code(r"""
DASHBOARD_MEASURES = [('KL(P||Q)', '-', 'P ln(P/Q)'), ('L1', '-', '|P-Q|'), ('L2', '--', '(P-Q)^2'),
                      ('Hellinger', ':', '(sqrt P - sqrt Q)^2 / 2')]


def dashboard(p, q, x, label_p='P', label_q='Q', title='', tail_start=2.0):
    measures = all_measures(p, q, x)
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle(title, fontsize=15, fontweight='bold', y=1.01)
    grid = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.30)
    ax_densities, ax_local = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    ax_tail, ax_values = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])

    ax_densities.plot(x, p, color=COLOURS['P'], label=f'P ({label_p})')
    ax_densities.plot(x, q, color=COLOURS['Q'], ls='--', label=f'Q ({label_q})')
    ax_densities.fill_between(x, p, q, where=(p > q), alpha=0.15, color=COLOURS['P'], label='P > Q')
    ax_densities.fill_between(x, p, q, where=(p < q), alpha=0.15, color=COLOURS['Q'], label='Q > P')
    for ax in (ax_densities, ax_local):
        ax.axvline(tail_start, color='grey', lw=1, ls=':');  ax.axvline(-tail_start, color='grey', lw=1, ls=':')
    ax_densities.set_xlabel('x');  ax_densities.set_ylabel('density');  ax_densities.set_title('(a) Densities')
    ax_densities.legend(fontsize=9)

    for name, style, formula in DASHBOARD_MEASURES:
        ax_local.plot(x, measures[name][1], color=COLOURS[name], ls=style, label=f'{name}: {formula}')
    ax_local.axhline(0, color='k', lw=0.8)
    ax_local.set_xlabel('x');  ax_local.set_ylabel('integrand');  ax_local.set_title('(b) Local contributions')
    ax_local.legend(fontsize=9)

    in_right_tail = x > tail_start
    for name, style, _ in DASHBOARD_MEASURES:
        ax_tail.plot(x[in_right_tail], measures[name][1][in_right_tail], color=COLOURS[name], ls=style, label=name)
    ax_tail.axhline(0, color='k', lw=0.8)
    ax_tail.set_xlabel('x');  ax_tail.set_ylabel('integrand');  ax_tail.set_title(f'(c) Tail region (x > {tail_start})')
    ax_tail.legend(fontsize=9, loc='center right')
    summary = [f'{name}: {100 * tail_fraction(measures[name][1], x, tail_start):+.1f}% from |x| > {tail_start}'
               for name, _, _ in DASHBOARD_MEASURES]
    ax_tail.text(0.98, 0.98, '\n'.join(summary), transform=ax_tail.transAxes, fontsize=9, va='top', ha='right',
                 bbox=dict(boxstyle='round,pad=0.4', fc='lightyellow', alpha=0.9))

    names, values = list(measures), [value[0] for value in measures.values()]
    bars = ax_values.bar(range(len(names)), values, color=[COLOURS[name] for name in names], alpha=0.8)
    ax_values.set_xticks(range(len(names)));  ax_values.set_xticklabels(names, rotation=20, ha='right')
    ax_values.set_ylabel('value');  ax_values.set_title('(d) Values of the measures')
    for bar, value in zip(bars, values):
        ax_values.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002, f'{value:.3f}', ha='center',
                       va='bottom', fontsize=9)
    plt.show()
    return measures
"""),
]

# =============================================================================
cells += [md(r"""
---
## 3. Example 1: two Gaussians of different width

$$P = \mathcal N(0, 1), \qquad Q = \mathcal N(0, \sigma_Q^2), \qquad \sigma_Q = 0.55 \ (Q \text{ narrower than } P).$$

**What to expect.**

* **Core** ($x \approx 0$): $Q > P$ (the narrower density is taller), so $\ln(P/Q) < 0$ and the KL integrand is
  **negative** there.
* **Tail** ($|x| \gtrsim 1$): $P \gg Q$, so $\ln(P/Q)$ is large and positive, and so is the KL integrand.
* $L^2$: $(P-Q)^2$ is largest where $|P - Q|$ is largest, which is in the core.
"""),
code(r"""
width_Q = 0.55
density_P = gaussian(x_grid, 0, 1.0)
density_Q = gaussian(x_grid, 0, width_Q)
measures_example_1 = dashboard(density_P, density_Q, x_grid, label_p='N(0,1)', label_q=f'N(0,{width_Q}^2)',
                               title=f'Two Gaussians: width_P = 1, width_Q = {width_Q}', tail_start=1.5)
for name, (total, local) in measures_example_1.items():
    print(f"{name:10s} value {total:7.4f}   from |x| > 1.5: {100 * tail_fraction(local, x_grid, 1.5):+7.1f} %")
"""),
md(r"""
**Analysis.** $Q$ is narrower, so it is taller in the core and has almost no density beyond $|x| \approx 1.5$.
The printed fractions confirm the expectations. **94 %** of $D_{\rm KL}(P\|Q)$ comes from $|x| > 1.5$, where $P$ has
only 13 % of its weight: the core contributes *negatively*, and the tails, where $\ln(P/Q)$ is large, carry the total.
**$L^2$** is the opposite: only 9 % from the tails. $L^1$ (23 %) is in between. Hellinger (55 %) and JSD (51 %) also
weight the tails strongly. The reverse KL gets a slightly *negative* tail contribution: weighted by the narrow $Q$, it
hardly sees the region where $Q$ fails.
"""),
md(r"""
### Pointwise dissection

**What:** print each integrand at a few values of $x$, and the ratio of the integrand at $x = 2$ to that at $x = 0$.
**Why:** to make "core-sensitive" and "tail-sensitive" quantitative. A ratio above 1 means the measure weights
$x = 2$ more than $x = 0$.
"""),
code(r"""
check_points = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
print(f"{'x':>5}  {'P(x)':>8}  {'Q(x)':>8}  {'KL local':>10}  {'L1 local':>10}  {'L2 local':>10}  {'Hel local':>10}")
for x_value in check_points:
    i = np.argmin(np.abs(x_grid - x_value))
    print(f"{x_value:5.1f}  {density_P[i]:8.4f}  {density_Q[i]:8.4f}  {measures_example_1['KL(P||Q)'][1][i]:+10.4f}  "
          f"{measures_example_1['L1'][1][i]:10.4f}  {measures_example_1['L2'][1][i]:10.4f}  {measures_example_1['Hellinger'][1][i]:10.4f}")

print("\n|integrand(x=2)| / |integrand(x=0)|   (> 1: weights x = 2 more than the core)")
i_core, i_tail = np.argmin(np.abs(x_grid)), np.argmin(np.abs(x_grid - 2.0))
for name in ['KL(P||Q)', 'L1', 'L2', 'Hellinger']:
    local = measures_example_1[name][1]
    print(f"  {name:10s}: {abs(local[i_tail]) / abs(local[i_core]):.3f}")
"""),
md(r"""
**Analysis.** At $x = 0$ the KL integrand is negative ($-0.24$) because $Q > P$ there. Its largest
values come at $x \approx 1.5$–2, where $P$ is already small but $Q$ is seven to fifty times smaller. Relative to the
core, the KL and Hellinger integrands at $x = 2$ are about as large as at $x = 0$ (ratios 0.91 and 0.84), the $L^1$
integrand is six times smaller, and the $L^2$ integrand forty times smaller. The square root in Hellinger and the
logarithm in KL make small densities count; the square in $L^2$ makes them vanish.
"""),
md(r"""
> **Exercise 3.1 (Your turn).** The Jensen–Shannon divergence is bounded by $\ln 2$. (a) Compute JSD for
> $P = \mathcal N(0,1)$ and $Q = \mathcal N(d, 1)$ for $d = 0, 1, 2, 4, 8$ and compare with $\ln 2 = 0.693$.
> (b) Do the same for $L^1$ (bounded by 2) and $D_{\rm KL}(P\|Q)$, whose analytic value here is $d^2/2$. What
> happens to each measure once the two densities no longer overlap?
"""),
code(r"""
# Your turn (Exercise 3.1)
"""),
hint(r"""
**What to do.** Loop over the shifts $d$; for each, make `gaussian(x_grid, d, 1.0)` and call `js_divergence`,
`l1_distance` and `kl_divergence` with `density_P` (which is $\mathcal N(0,1)$). Print the three values next to
$\ln 2$, 2 and $d^2/2$.

**Useful objects.** `gaussian`, `js_divergence`, `l1_distance`, `kl_divergence`, `x_grid`, `density_P`.
""", label="Hint: what to do"),
hint(r"""
```python
for shift in [0, 1, 2, 3, 5]:
    shifted = gaussian(x_grid, shift, 1.0)
    jsd = js_divergence(density_P, shifted, x_grid)[0]
    l1 = l1_distance(density_P, shifted, x_grid)[0]
    kl = kl_divergence(density_P, shifted, x_grid)[0]
    print(shift, round(jsd, 4), round(l1, 4), round(kl, 4), shift**2 / 2)
```
""", label="Hint: code"),
hint(r"""
JSD grows with the shift and approaches $\ln 2 = 0.693$ (0.53 at $d = 3$, 0.68 at $d = 5$),
the value for two densities that do not overlap at all. $L^1$ approaches its bound, 2, in the same way. The KL
divergence follows the analytic $d^2/2$ exactly and grows without limit: once $Q$ is negligible where $P$ lives, it
"explodes". Bounded measures saturate and stop discriminating; KL keeps telling you *how badly* $Q$ fails to cover
$P$.
""", label=ANALYSIS),
]

# =============================================================================
cells += [md(r"""
---
## 4. The asymmetry of the KL divergence

$D_{\rm KL}(P\|Q)$ and $D_{\rm KL}(Q\|P)$ can differ a lot.

* **Forward KL**, $\int P\ln(P/Q)$, is weighted by $P$. It is large wherever $P$ has weight that $Q$ does not cover.
  If $Q$ has thinner tails than $P$, it is large.
* **Reverse KL**, $\int Q\ln(Q/P)$, is weighted by $Q$. It ignores regions where $Q$ is small, so it hardly cares
  whether $Q$ covers the tails of $P$.

> **Mnemonic** (from fitting a model $Q$ to data $P$): minimising the forward KL is *mass-covering* ($Q$ must spread
> over all of $P$); minimising the reverse KL is *mode-seeking* ($Q$ may concentrate on the main peak of $P$).

**AIM connection.** Stockholder methods minimise a **forward** KL divergence, $D_{\rm KL}(\rho_{\rm mol}\|\rho_{\rm pro})$
(notebook A2). The pro-molecule must therefore cover the whole molecular density, tail included.

**What the code does:** for $\sigma_Q = 0.5$ (narrower) and $\sigma_Q = 2$ (wider) it plots both integrands, then
tabulates both KL divergences and the $L^1$ and $L^2$ distances for a range of $\sigma_Q$.
"""),
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for width_Q, ax in zip([0.5, 2.0], axes):
    density_P = gaussian(x_grid, 0, 1.0)
    density_Q = gaussian(x_grid, 0, width_Q)
    kl_forward, local_forward = kl_divergence(density_P, density_Q, x_grid)
    kl_reverse, local_reverse = kl_divergence(density_Q, density_P, x_grid)
    l1_value, local_l1 = l1_distance(density_P, density_Q, x_grid)
    ax.plot(x_grid, density_P, color=COLOURS['P'], label='P = N(0,1)')
    ax.plot(x_grid, density_Q, color=COLOURS['Q'], ls='--', label=f'Q = N(0,{width_Q}^2)')
    ax_integrand = ax.twinx()                         # second y axis for the integrands
    ax_integrand.plot(x_grid, local_forward, color=COLOURS['KL(P||Q)'], label=f'P ln(P/Q),  KL(P||Q) = {kl_forward:.3f}')
    ax_integrand.plot(x_grid, local_reverse, color=COLOURS['KL(Q||P)'], ls='--', label=f'Q ln(Q/P),  KL(Q||P) = {kl_reverse:.3f}')
    ax_integrand.plot(x_grid, local_l1, color=COLOURS['L1'], ls=':', label=f'|P-Q|,  L1 = {l1_value:.3f}')
    ax_integrand.axhline(0, color='k', lw=0.5);  ax_integrand.set_ylabel('integrand (right axis)')
    ax.set_title(f'width_Q = {width_Q}');  ax.set_xlabel('x');  ax.set_ylabel('density');  ax.set_xlim(-6, 6)
    handles_1, labels_1 = ax.get_legend_handles_labels()
    handles_2, labels_2 = ax_integrand.get_legend_handles_labels()
    ax.legend(handles_1 + handles_2, labels_1 + labels_2, fontsize=8, loc='upper left')
fig.suptitle('Asymmetry of KL: forward vs reverse', fontsize=14, fontweight='bold')
plt.tight_layout();  plt.show()

density_P = gaussian(x_grid, 0, 1.0)
print(f"{'width_Q':>8}  {'KL(P||Q)':>9}  {'KL(Q||P)':>9}  {'fwd/rev':>8}  {'L1':>7}  {'L2':>7}")
for width_Q in [0.3, 0.5, 0.7, 1.0, 1.4, 2.0, 3.0]:
    density_Q = gaussian(x_grid, 0, width_Q)
    kl_forward = kl_divergence(density_P, density_Q, x_grid)[0]
    kl_reverse = kl_divergence(density_Q, density_P, x_grid)[0]
    ratio = kl_forward / kl_reverse if kl_reverse > 0 else float('nan')
    print(f"{width_Q:8.2f}  {kl_forward:9.4f}  {kl_reverse:9.4f}  {ratio:8.2f}  "
          f"{l1_distance(density_P, density_Q, x_grid)[0]:7.4f}  {l2_distance(density_P, density_Q, x_grid)[0]:7.4f}")
"""),
md(r"""
**Analysis.** For $\sigma_Q < 1$ (narrower $Q$) the forward KL is the larger, by a factor of 5 at
$\sigma_Q = 0.3$: $P$ has tails that $Q$ does not cover. For $\sigma_Q > 1$ it is the other way round: now $Q$ has
uncovered tails and the reverse KL is up to four times larger. $L^1$ and $L^2$ are symmetric and treat the two cases
alike ($L^1$ = 0.645 for both $\sigma_Q = 0.5$ and $2$). Only the KL divergence distinguishes "the model is too narrow"
from "the model is too wide", and the forward KL punishes "too narrow" hardest. A pro-atom that is too compact is
exactly the failure a stockholder method must avoid.
"""),
md(r"""
> **Exercise 4.1 (Your turn).** *Mass-covering vs mode-seeking.* Take $P$ = Laplace with unit variance
> (`laplace(x_grid, 0, 1/np.sqrt(2))`). Find the Gaussian width $\sigma_Q$ that minimises (a) the forward KL,
> $D_{\rm KL}(P\|Q)$, and (b) the reverse KL, $D_{\rm KL}(Q\|P)$. Which fitted Gaussian is wider, and which would you
> rather use as a pro-atom for a density whose tail matters?
"""),
code(r"""
# Your turn (Exercise 4.1)
"""),
hint(r"""
**What to do.** Make a fine list of trial widths (e.g. `np.linspace(0.3, 2.0, 341)`). For each width compute both KL
divergences between $P$ and `gaussian(x_grid, 0, width)`, then pick the width with the smallest value of each. For
the forward KL there is an exact answer to check against: the best Gaussian has the same variance as $P$.

**Useful objects.** `laplace`, `gaussian`, `kl_divergence`, `x_grid`, `np.argmin`.
""", label="Hint: what to do"),
hint(r"""
```python
target = laplace(x_grid, 0, 1 / np.sqrt(2))
trial_widths = np.linspace(0.3, 2.0, 341)
forward = [kl_divergence(target, gaussian(x_grid, 0, w), x_grid)[0] for w in trial_widths]
reverse = [kl_divergence(gaussian(x_grid, 0, w), target, x_grid)[0] for w in trial_widths]
print("forward KL best width:", trial_widths[np.argmin(forward)])
print("reverse KL best width:", trial_widths[np.argmin(reverse)])
```
""", label="Hint: code"),
hint(r"""
The forward KL is minimised at $\sigma_Q = 1.00$: the fitted Gaussian has the same variance as
$P$ (the exact result for any $P$: minimising the forward KL over Gaussians matches the mean and variance). The
reverse KL is minimised at $\sigma_Q = 0.885$: a narrower Gaussian that sits on the sharp peak of the Laplace density
and gives up on its tails. For a pro-atom whose tail matters (penetration, dispersion), the forward, mass-covering fit
is the one to use, which is the choice stockholder methods make.
""", label=ANALYSIS),
]

# =============================================================================
cells += [md(r"""
---
## 5. Tail sensitivity: Laplace vs Gaussian

A Laplace and a Gaussian density can be given the **same variance** $\sigma^2$:

$$P = \text{Laplace}(0,\ b = \sigma/\sqrt2), \qquad Q = \mathcal N(0, \sigma^2).$$

They differ in shape near the peak (the Laplace density has a cusp and is taller) and in the tails:

* Gaussian tails: $e^{-x^2/2\sigma^2}$, faster than exponential;
* Laplace tails: $e^{-|x|/b}$, exponential and therefore much heavier far out.

**Question:** how much of each measure comes from the tails? The heavier tail of $P$ makes $\ln(P/Q)$ grow like
$x^2/2\sigma^2$ far out, but the KL integrand is also multiplied by $P$, which is tiny there. Which effect wins?
"""),
code(r"""
variance_matched_scale = 1.0 / np.sqrt(2)          # Laplace scale b giving variance 2 b^2 = 1
density_P = laplace(x_grid, 0, variance_matched_scale)
density_Q = gaussian(x_grid, 0, 1.0)
print(f"variance: P (Laplace) = {trapezoid(x_grid**2 * density_P, x_grid):.4f},  Q (Gaussian) = {trapezoid(x_grid**2 * density_Q, x_grid):.4f}")
print(f"peak:     P(0) = {density_P.max():.4f},  Q(0) = {density_Q.max():.4f}")
measures_laplace = dashboard(density_P, density_Q, x_grid, label_p='Laplace(0, 1/sqrt 2)', label_q='N(0,1)',
                             title='Laplace vs Gaussian: same variance, different tails', tail_start=2.0)
"""),
md(r"""
**What:** the same comparison on a **log scale**, with the percentage of each measure coming from $|x| > 2$ and from
$|x| > 3$. **Why:** on a linear scale the tails are invisible; on a log scale the different decay laws are obvious.
"""),
code(r"""
fig, (ax_densities, ax_local) = plt.subplots(1, 2, figsize=(13, 5))
positive_x = x_grid > 0
ax_densities.semilogy(x_grid[positive_x], density_P[positive_x], color=COLOURS['P'], label='Laplace (P)')
ax_densities.semilogy(x_grid[positive_x], density_Q[positive_x], color=COLOURS['Q'], ls='--', label='Gaussian (Q)')
ax_densities.set_xlabel('x');  ax_densities.set_ylabel('density (log scale)');  ax_densities.set_xlim(0, 6)
ax_densities.set_title('Densities, x > 0');  ax_densities.legend()

for name, style in [('KL(P||Q)', '-'), ('L1', '-'), ('L2', '--'), ('Hellinger', ':')]:
    local = measures_laplace[name][1]
    shown = positive_x & (np.abs(local) > 1e-20)
    ax_local.semilogy(x_grid[shown], np.abs(local[shown]), color=COLOURS[name], ls=style, label=f'|{name} integrand|')
ax_local.set_xlabel('x');  ax_local.set_ylabel('|integrand| (log scale)');  ax_local.set_xlim(0, 6)
ax_local.set_title('Local contributions, x > 0');  ax_local.legend(fontsize=9)
plt.tight_layout();  plt.show()

print("Percentage of each measure from the tails:")
for name in ['KL(P||Q)', 'KL(Q||P)', 'L1', 'L2', 'Hellinger']:
    local = measures_laplace[name][1]
    print(f"  {name:10s}: |x| > 2: {100 * tail_fraction(local, x_grid, 2.0):+6.1f} %    |x| > 3: {100 * tail_fraction(local, x_grid, 3.0):+6.1f} %")
"""),
md(r"""
**Analysis.** The two densities have the same variance but very different peaks (0.71 against 0.40). On the
log scale the Laplace density is a straight line and the Gaussian a parabola: beyond $x \approx 2.3$ the Laplace
density is the larger, by a factor of 18 at $x = 4$.

Which measures see this? **54 %** of $D_{\rm KL}(P\|Q)$ comes from $|x| > 2$ and 48 % from $|x| > 3$, where $P$
holds only 6 % and 1.4 % of its weight: $\ln(P/Q)$ grows like $x^2/2$ and wins over the exponential decay of $P$. The
Hellinger distance takes 22 % from $|x| > 2$, $L^1$ 7 %, $L^2$ 0.3 %. The reverse KL gets a small *negative* tail
contribution, because $Q$, which weights it, is tiny there. So: the forward KL is strongly tail-sensitive when the
reference ($Q$) has the lighter tail, $L^2$ is blind to tails, and the others lie in between.
"""),
md(r"""
> **Exercise 5.1 (Your turn).** *Atoms with different ionisation energies.* A real atomic density decays as
> $e^{-2\sqrt{2I}\,r}$. Model two "atoms" by Laplace densities with scales $b_P = 0.5$ and $b_Q = 0.6$
> (decay rates 2.0 and 1.67). (a) Compute all six measures and the fraction of each coming from $|x| > 3$.
> (b) Repeat with $b_Q = 0.5$ but $Q$ shifted by $0.2$ (same decay, displaced). Which measures can tell
> "different decay" from "displaced", and through which part of the density?
"""),
code(r"""
# Your turn (Exercise 5.1)
"""),
hint(r"""
**What to do.** Build the three densities with `laplace(x_grid, mean, scale)`. For each pair call `all_measures` and,
for each measure, `tail_fraction(local, x_grid, 3.0)`. Print the totals and the tail fractions side by side.

**Useful objects.** `laplace`, `all_measures` (returns `{name: (total, local)}`), `tail_fraction`.
""", label="Hint: what to do"),
hint(r"""
```python
density_P = laplace(x_grid, 0.0, 0.5)
for label, density_Q in [("different decay", laplace(x_grid, 0.0, 0.6)), ("displaced", laplace(x_grid, 0.2, 0.5))]:
    print(label)
    for name, (total, local) in all_measures(density_P, density_Q, x_grid).items():
        print(f"   {name:10s} {total:.4f}   from |x| > 3: {100 * tail_fraction(local, x_grid, 3.0):+.1f} %")
```
""", label="Hint: code"),
hint(r"""
**Different decay.** All measures are small (the densities are similar), but the tail
fractions differ: 39 % of $D_{\rm KL}(Q\|P)$ comes from $|x| > 3$, where $Q$ (the slower-decaying density) has under 1 %
of its weight, while $D_{\rm KL}(P\|Q)$ gets a *negative* tail contribution ($-16$ %): there $P < Q$. Hellinger and JSD take
13 % from the tails, $L^1$ 3 %, $L^2$ 0.1 %. **Displaced.** The tails contribute essentially nothing to any measure:
with equal decay rates the ratio $P/Q$ is constant far out, so the difference is all in the core.

A change in **decay rate** (for an atom, a change in ionisation energy) is visible only through the tail, and only to
measures that respond to ratios or square roots. The KL divergence in the direction "true density ‖ model" punishes a
model whose tail is too short; this is the direction used in stockholder partitioning.
""", label=ANALYSIS),
]

# =============================================================================
cells += [md(r"""
---
## 6. Detecting a small, broad tail

Take $Q = \mathcal N(0,1)$ as the reference and let $P$ be a sharp core plus a small, broad tail,

$$P = (1-w)\,\mathcal N(0, 0.6^2) + w\,\mathcal N(0, 3^2),$$

with tail weight $w$ between 0 and 20 %.

**Question:** which measure notices the tail first as $w$ grows? This mirrors AIM: a small amount of density far
from the nuclei determines long-range interactions while holding very few electrons.
"""),
code(r"""
reference_Q = gaussian(x_grid, 0, 1.0)


def core_plus_tail(tail_weight):
    '''(1 - w) N(0, 0.6^2) + w N(0, 3^2), renormalised on the grid.'''
    return normalise((1 - tail_weight) * gaussian(x_grid, 0, 0.6) + tail_weight * gaussian(x_grid, 0, 3.0), x_grid)


fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle('Detecting a tail: tail weight w from 0 % to 20 %', fontsize=13, fontweight='bold')
for ax, tail_weight in zip(axes.flat, [0.0, 0.02, 0.05, 0.10, 0.15, 0.20]):
    density_P = core_plus_tail(tail_weight)
    measures = all_measures(density_P, reference_Q, x_grid)
    ax.fill_between(x_grid, density_P, 0, alpha=0.25, color=COLOURS['P'])
    ax.plot(x_grid, density_P, color=COLOURS['P'], lw=1.8, label='P (core + tail)')
    ax.plot(x_grid, reference_Q, color=COLOURS['Q'], lw=1.5, ls='--', label='Q = N(0,1)')
    in_tail = np.abs(x_grid) > 2.0
    ax.fill_between(x_grid[in_tail], density_P[in_tail], reference_Q[in_tail], alpha=0.4, color='gold')
    ax.set_xlim(-6, 6);  ax.set_ylim(-0.02, 0.85);  ax.set_title(f'w = {100 * tail_weight:.0f}%')
    ax.text(0.98, 0.98, '\n'.join(f'{name:9s}={measures[name][0]:.3f}' for name in ['KL(P||Q)', 'KL(Q||P)', 'L1', 'L2', 'Hellinger']),
            transform=ax.transAxes, fontsize=8, va='top', ha='right', family='monospace',
            bbox=dict(fc='white', ec='grey', alpha=0.85))
    if tail_weight == 0.0:
        ax.legend(fontsize=8)
plt.tight_layout();  plt.show()
"""),
md(r"""
**What:** each measure as a function of the tail weight, and the same curves divided by their value at $w = 0$.
**Why:** the absolute values have different units and ranges, so we compare how much each measure *changes*.
"""),
code(r"""
tail_weights = np.linspace(0, 0.30, 61)
measure_names = ['KL(P||Q)', 'KL(Q||P)', 'L1', 'L2', 'Hellinger']
values_by_weight = {name: [] for name in measure_names}
for tail_weight in tail_weights:
    measures = all_measures(core_plus_tail(tail_weight), reference_Q, x_grid)
    for name in measure_names:
        values_by_weight[name].append(measures[name][0])
values_by_weight = {name: np.array(values) for name, values in values_by_weight.items()}

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for name in measure_names:
    axes[0].plot(100 * tail_weights, values_by_weight[name], color=COLOURS[name], label=name)
    axes[1].plot(100 * tail_weights, values_by_weight[name] / values_by_weight[name][0], color=COLOURS[name], label=name)
axes[0].set_xlabel('tail weight w (%)');  axes[0].set_ylabel('value');  axes[0].set_title('Value vs tail weight')
axes[1].set_xlabel('tail weight w (%)');  axes[1].set_ylabel('value / value at w = 0')
axes[1].set_title('Relative change');  axes[1].axhline(1, color='k', lw=0.5, ls=':')
for ax in axes:
    ax.legend(fontsize=10)
plt.tight_layout();  plt.show()

i_minimum = {name: int(np.argmin(values_by_weight[name])) for name in measure_names}
print(f"{'measure':10s} {'w = 0':>8} {'w = 5%':>8} {'w = 20%':>8}   minimum at w")
for name in measure_names:
    values = values_by_weight[name]
    print(f"{name:10s} {values[0]:8.4f} {values[10]:8.4f} {values[40]:8.4f}   {100 * tail_weights[i_minimum[name]]:.1f} %")
"""),
md(r"""
**Analysis.** The reference $Q = \mathcal N(0,1)$ lies between the sharp core ($\sigma = 0.6$) and the broad
tail ($\sigma = 3$), so adding tail weight makes $P$ *more* like $Q$ near $|x| \approx 1$ and *less* like it far out.
The measures disagree about which matters. $L^1$, $L^2$ and the reverse KL **decrease** steadily with $w$ (the core
of $P$ widens towards $Q$), and Hellinger is almost flat beyond $w \approx 5$ %. Only the forward KL, $D_{\rm KL}(P\|Q)$,
**increases**: from 0.19 to 0.22 at $w = 5$ % and to 0.44 at $w = 20$ %, because $P$ now has weight at $|x| > 3$ where
$Q$ is tiny. If what you care about is "does the model cover the tail?", the forward KL is the measure that answers.
"""),
]

# =============================================================================
cells += [md(r"""
---
## 7. Zero support: when the KL divergence becomes infinite

> $$D_{\rm KL}(P\|Q) = +\infty \quad \text{if } Q(x) = 0 \text{ anywhere that } P(x) > 0.$$

As $Q \to 0^+$ with $P > 0$ fixed, $\ln(P/Q) \to +\infty$. The $L^1$ and $L^2$ distances stay finite: in the region
where $Q = 0$ they just add up $P$ (or $P^2$).

**AIM implication.** If a pro-atom has *no* density in a region where the molecule has some, the forward KL divergence
signals the failure with an infinite penalty. Minimising it therefore forces the pro-molecule to cover all of the
molecular density.

**What the code does:** truncates $Q = \mathcal N(0,1)$ at $|x| = x_\text{cut}$ (and renormalises), and compares it
with the untruncated $P = \mathcal N(0,1)$. Because of `DENSITY_FLOOR` the code returns a large finite number instead
of infinity: $\ln(P/10^{-300}) \approx 690$ wherever $Q = 0$.
"""),
code(r"""
density_P = gaussian(x_grid, 0, 1.0)
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
print(f"{'x_cut':>6} {'P beyond cut':>13} {'KL(P||Q)':>10} {'JSD':>7} {'L1':>7} {'L2':>7}")
for ax, cut in zip(axes, [1.5, 2.5, 3.5]):
    density_Q = normalise(gaussian(x_grid, 0, 1.0) * (np.abs(x_grid) <= cut), x_grid)
    measures = all_measures(density_P, density_Q, x_grid)
    beyond_cut = np.abs(x_grid) > cut
    weight_beyond = trapezoid(np.where(beyond_cut, density_P, 0.0), x_grid)
    print(f"{cut:6.1f} {100 * weight_beyond:12.2f}% {measures['KL(P||Q)'][0]:10.2f} {measures['JSD'][0]:7.4f} "
          f"{measures['L1'][0]:7.4f} {measures['L2'][0]:7.4f}")
    ax.plot(x_grid, density_P, color=COLOURS['P'], label='P = N(0,1)')
    ax.plot(x_grid, density_Q, color=COLOURS['Q'], ls='--', label=f'Q, truncated at |x| = {cut}')
    ax.fill_between(x_grid, density_P, 0, where=beyond_cut, alpha=0.4, color='crimson', label='P where Q = 0')
    ax.set_xlabel('x');  ax.set_ylabel('density');  ax.set_title(f'x_cut = {cut}');  ax.legend(fontsize=8)
fig.suptitle('KL divergence when Q has no density where P has some', fontsize=13, fontweight='bold')
plt.tight_layout();  plt.show()
"""),
md(r"""
**Analysis.** Truncating $Q$ at $|x| = 1.5$ leaves 13 % of $P$ uncovered and gives $D_{\rm KL}(P\|Q) = 92$; at
$x_\text{cut} = 3.5$, with only 0.05 % of $P$ uncovered, it is still 0.32. The values scale with the uncovered weight
times $\ln(P/10^{-300}) \approx 690$; with a true zero they would be infinite. JSD, $L^1$ and $L^2$ remain small and
roughly proportional to the uncovered weight. For partitioning this is a strength: a pro-molecule that misses part of
the molecular density is not merely "a bit worse" under KL, it is ruled out.
"""),
]

# =============================================================================
cells += [md(r"""
---
## 8. Summary

| Measure | Symmetric | Bounded | What it weights | Key property |
|:---|:---|:---|:---|:---|
| $D_{\rm KL}(P\|Q)$ | no | no | regions where $P$ has weight and $Q$ is small | $=\infty$ if $Q = 0$ where $P > 0$; mass-covering |
| $D_{\rm KL}(Q\|P)$ | no | no | regions where $Q$ has weight and $P$ is small | mode-seeking |
| JSD | yes | $[0,\ln 2]$ | overlap of $P$ and $Q$ | always finite; $\sqrt{\rm JSD}$ is a metric |
| $L^1$ | yes | $[0,2]$ | absolute differences | equals $2\times$ the total-variation distance |
| $L^2$ | yes | no | large differences (squares them) | core-dominated; blind to small tails |
| Hellinger | yes | $[0,1]$ | differences of $\sqrt\rho$ | the square root amplifies small densities |

### Take-home messages

1. **$L^2$ is core-dominated**: squaring $(P-Q)$ makes small tail differences negligible.
2. **The KL divergence is a logarithmic measure**: its integrand $P\ln(P/Q)$ responds to the *ratio* of the
   densities, not their difference, so a region where $Q$ is exponentially smaller than $P$ contributes even if both
   are small. Whether the tail dominates the total depends on how fast $P$ itself decays there.
3. **Forward KL is mass-covering**: a $Q$ that minimises $D_{\rm KL}(P\|Q)$ must have density wherever $P$ has density.
4. **Why stockholder methods use KL**: minimising $D_{\rm KL}(\rho_{\rm mol}\|\rho_{\rm pro})$ over spherical pro-atoms
   (notebook A2) forces the pro-molecule to cover the whole molecular density, including the tails that govern
   penetration and dispersion.
5. **Hellinger and $L^1$** are useful symmetric, bounded alternatives, more tail-aware than $L^2$.
"""),
md(r"""
---
## 9. Interactive explorer

**What:** sliders for the widths of $P$ and $Q$ and for a broad tail on $P$; the dashboard updates. Requires
`ipywidgets`.

**Suggested experiments.**
* Increase $\sigma_Q$ from 0.5 to 2.0: watch KL(P‖Q) and $L^2$ behave differently.
* Give $P$ a tail ($w > 0$): which measure reacts first?
* Narrow $Q$ below 0.3: the forward KL grows rapidly (the "almost zero support" effect of Section 7).
"""),
code(r"""
try:
    import ipywidgets as widgets
    from IPython.display import display

    output_area = widgets.Output()
    slider_width_P = widgets.FloatSlider(value=1.0, min=0.3, max=2.5, step=0.05, description='width P',
                                         style={'description_width': '120px'})
    slider_width_Q = widgets.FloatSlider(value=0.6, min=0.2, max=2.5, step=0.05, description='width Q',
                                         style={'description_width': '120px'})
    slider_tail_weight = widgets.FloatSlider(value=0.0, min=0.0, max=0.3, step=0.01, description='tail weight (P)',
                                             style={'description_width': '120px'})
    slider_tail_width = widgets.FloatSlider(value=3.0, min=1.5, max=5.0, step=0.1, description='tail width (P)',
                                            style={'description_width': '120px'})

    def update(change=None):
        with output_area:
            output_area.clear_output(wait=True)
            width_P, width_Q = slider_width_P.value, slider_width_Q.value
            tail_weight, tail_width = slider_tail_weight.value, slider_tail_width.value
            density_P = normalise((1 - tail_weight) * gaussian(x_grid, 0, width_P)
                                  + tail_weight * gaussian(x_grid, 0, tail_width), x_grid)
            density_Q = gaussian(x_grid, 0, width_Q)
            dashboard(density_P, density_Q, x_grid, label_p=f'width {width_P}, tail {tail_weight:.2f}',
                      label_q=f'N(0,{width_Q}^2)', title='Interactive: adjust the sliders')

    for slider in [slider_width_P, slider_width_Q, slider_tail_weight, slider_tail_width]:
        slider.observe(update, names='value')
    update()
    display(widgets.VBox([widgets.HBox([slider_width_P, slider_width_Q]),
                          widgets.HBox([slider_tail_weight, slider_tail_width]), output_area]))
except ImportError:
    print("ipywidgets is not installed (pip install ipywidgets); the cells above still work.")
"""),
]

# =============================================================================
cells += [md(r"""
---
## Solutions
"""),
solution("3.1", r"""
```python
density_P = gaussian(x_grid, 0, 1.0)
print(f"{'shift':>5} {'JSD':>7} {'L1':>7} {'KL(P||Q)':>9} {'d^2/2':>7}")
for shift in [0, 1, 2, 3, 5]:
    shifted = gaussian(x_grid, shift, 1.0)
    print(f"{shift:5d} {js_divergence(density_P, shifted, x_grid)[0]:7.4f} {l1_distance(density_P, shifted, x_grid)[0]:7.4f} "
          f"{kl_divergence(density_P, shifted, x_grid)[0]:9.4f} {shift**2 / 2:7.1f}")
print("ln 2 =", np.log(2))
```
JSD and $L^1$ approach $\ln 2$ and 2 as the overlap disappears; the KL divergence equals $d^2/2$
and grows without bound. (The shifts are kept at $d \le 5$ so that $Q$ stays on the grid.)
"""),
solution("4.1", r"""
```python
target = laplace(x_grid, 0, 1 / np.sqrt(2))                   # unit variance, exponential tails
trial_widths = np.linspace(0.3, 2.0, 341)
forward = np.array([kl_divergence(target, gaussian(x_grid, 0, w), x_grid)[0] for w in trial_widths])
reverse = np.array([kl_divergence(gaussian(x_grid, 0, w), target, x_grid)[0] for w in trial_widths])
best_forward, best_reverse = trial_widths[np.argmin(forward)], trial_widths[np.argmin(reverse)]
print(f"forward KL: best width {best_forward:.3f} (KL = {forward.min():.4f});  reverse KL: best width {best_reverse:.3f} (KL = {reverse.min():.4f})")

plt.plot(x_grid, target, 'k', label='P (Laplace)')
plt.plot(x_grid, gaussian(x_grid, 0, best_forward), label=f'forward-KL fit, width {best_forward:.2f}')
plt.plot(x_grid, gaussian(x_grid, 0, best_reverse), '--', label=f'reverse-KL fit, width {best_reverse:.2f}')
plt.xlim(-4, 4); plt.legend(); plt.show()
```
Forward KL: width 1.00, the variance-matching Gaussian. Reverse KL: width 0.885, narrower, fitting the
peak and ignoring the tails.
"""),
solution("5.1", r"""
```python
density_P = laplace(x_grid, 0.0, 0.5)
pairs = {"different decay (b_Q = 0.6)": laplace(x_grid, 0.0, 0.6),
         "displaced (shift 0.2)":       laplace(x_grid, 0.2, 0.5)}
for label, density_Q in pairs.items():
    print(label)
    for name, (total, local) in all_measures(density_P, density_Q, x_grid).items():
        print(f"   {name:10s} {total:.4f}   from |x| > 3: {100 * tail_fraction(local, x_grid, 3.0):+6.2f} %")
```
Different decay rates show up in the tails of the ratio-based measures (KL in the direction of the
slower-decaying density, Hellinger, JSD); a displacement shows up only in the core.
"""),
]

write(OUT, cells)
