# Plan — Support code (`dmtools`) and conventions (Stone, 2nd ed.)

## 1. Conventions: Stone, *The Theory of Intermolecular Forces*, 2nd ed.

Students get these as `docs/conventions.md`. Every function docstring cites the relevant Stone equation or appendix.

| Quantity | Definition | Notes |
|---|---|---|
| Charge density | ρ(r) = Σ_a Z_a δ(r − R_a) − ρ_e(r) | electrons negative |
| Regular solid harmonics | R_lκ(r) = r^l C_lκ(θ, φ), real, Racah-normalised | R_l0 = r^l P_l(cos θ); no Condon–Shortley phase in the real forms |
| Labels | κ = 0, 1c, 1s, 2c, 2s, …, lc, ls | storage order per l: [0, 1c, 1s, 2c, 2s, …]; this is also horton-part/qc-grid's "pure" order (verified by test) |
| Low ranks | R₁₀ = z, R₁₁c = x, R₁₁s = y; R₂₀ = ½(3z² − r²), R₂₁c = √3 xz, R₂₁s = √3 yz, R₂₂c = ½√3 (x² − y²), R₂₂s = √3 xy | l = 3, 4 from Stone App. B; generated symbolically and tested |
| Irregular solid harmonics | I_lκ(r) = R_lκ(r) / r^{2l+1} | |
| Moments | Q_lκ = ∫ ρ(r) R_lκ(r − O) d³r | units e a₀^l |
| Cartesian | q; μ_α; Θ_αβ = ½∫ρ(3r_αr_β − r²δ_αβ); Ω, Φ likewise (Stone §2.1) | |
| Rank 2 link | Q₂₀ = Θ_zz, Q₂₁c = (2/√3)Θ_xz, Q₂₁s = (2/√3)Θ_yz, Q₂₂c = (1/√3)(Θ_xx − Θ_yy), Q₂₂s = (2/√3)Θ_xy | **differs from the current theory .tex** |
| Potential | V(r) = Σ_lκ Q_lκ I_lκ(r − O) | Stone's form; no extra (2l+1) or (−1)^m factors |
| Interaction | U = Σ_{tu} Q^A_t T^{AB}_{tu} Q^B_u, R = R_B − R_A | e.g. U(q_A, μ_B) = −q_A μ_B·R/R³ |
| Energies | hartree internally; kJ/mol primary, kcal/mol secondary | |

## 2. The generating formula for T (to be implemented; also put in the notebook)

Two facts in Racah normalisation:

- Hobson's theorem: I_lκ(r) = (−1)^l /(2l−1)!! · R_lκ(∇) (1/r).
- For a harmonic function f, the rank-l part of the Taylor expansion of f(b + r′) gives the moment coupling Σ_κ Q_lκ R_lκ(∇) f(b) / (2l−1)!!.

Together they give

  T^{AB}_{l₁κ₁, l₂κ₂}(R) = (−1)^{l₁} / [(2l₁−1)!! (2l₂−1)!!] · R_{l₁κ₁}(∇) R_{l₂κ₂}(∇) (1/R),  R = R_B − R_A,

with (−1)!! = 1. Hand checks:

| Term | Result | Check |
|---|---|---|
| T_{00,00} | 1/R | ✓ |
| T_{00,10} | −Z/R³, so U = −q_A μ_Bz Z/R³ | dipole B in the field of charge A ✓ |
| T_{10,00} | +Z/R³ | ✓ |
| T_{00,20} | R₂₀(∇)(1/R)/3 = (3Z² − R²)/(2R⁵) | charge A in the field of the quadrupole of B; equals Θ_zz P₂/R³ ✓ |

**Status:** spot-checked numerically on 30 Nov 2026 with sympy for two random neutral 4-point-charge clusters. The per-site sum to l₁, l₂ ≤ 3 reproduced the exact Coulomb energy to 0.07%, with the expected sign and convergence. A full check to L = 6 is part of `tests/`.

**Implementation:**

- Expand R_{l₁κ₁}(x) R_{l₂κ₂}(x) as a polynomial with monomials x^i y^j z^k (coefficients from `harmonics`).
- Apply each monomial as ∂_x^i ∂_y^j ∂_z^k (1/R), using a Cartesian derivative-tensor routine up to order 2L_max. Either generate it once with sympy and cache it, or use the standard recurrence for derivatives of 1/R.
- Cost is negligible for tutorial systems. The approach is general in L_max and avoids hand-coding Clebsch–Gordan signs.
- Cross-check against Stone's S-function form and his interaction-function tables for l ≤ 2, and against ORIENT for one geometry if available.

## 3. Package layout and key API

```python
# harmonics.py
labels(lmax) -> list[str]                     # ['00','10','11c','11s','20',...]
solid_harmonic_coeffs(l, kappa) -> dict[(i,j,k), float]   # polynomial of R_lκ
regular(l, kappa, xyz) / irregular(l, kappa, xyz)          # vectorised
cartesian_to_spherical(raw_moments: dict[(i,j,k)], lmax) -> np.ndarray  # Q = Σ c M  (Psi4 path)

# moments.py
@dataclass
class SiteMultipoles:            # one molecule
    labels: list[str]            # site names, e.g. ['O','H1','H2'] or ['COM']
    positions: np.ndarray        # (nsite, 3) bohr
    Q: np.ndarray                # (nsite, (lmax+1)**2) Stone order
    lmax: int
    meta: dict                   # molecule, method, basis, functional, grac, origin, software versions
    def total(self, origin) -> "SiteMultipoles"     # shift all sites to one origin and sum
    def translate(self, d) / rotate(self, Rmat)      # rigid-body moves (rotation via real Wigner D)
    def truncate(self, lmax)
shift(Q, d, lmax)                # addition theorem for R_lκ(r + d), exact up to lmax

# potential.py
multipole_potential(sm: SiteMultipoles, points, lmax=None) -> V
esp_psi4(wfn, points) ; esp_gbasis(fchk, points)

# interaction.py
T_matrix(R, l1max, l2max) -> ((l1max+1)^2, (l2max+1)^2)
interaction_energy(A: SiteMultipoles, B: SiteMultipoles, lmax=4, truncation="per_site") -> float
interaction_by_rank(A, B, lmax) -> dict[(l1,l2), float]
interaction_by_site_pair(A, B, lmax) -> np.ndarray

# psi4_driver.py
molecule_from_xyz(path, charge=0, mult=1) ; grac_shift(mol, functional, basis)
run_scf(mol, functional, basis, grac) -> wfn ; total_moments(wfn, origin="COM", lmax=4) -> SiteMultipoles
write_fchk(wfn, path)        # GDMA deferred: not in conda-forge Psi4

# horton_driver.py
load_density(fchk, grid="fine") -> (mol, grid, rho)
partition(fchk, method in {"mbis","lisa","isa","gisa"}, lmax=4, **kw) -> (SiteMultipoles, part)

# io_formats.py
to_json/from_json (schema below) ; write_punch(sm, path) (GDMA/ORIENT style) ; read_punch
```

**JSON schema:** `{"schema":"dmtools-multipoles/1", "units":{"length":"bohr","moments":"e a0^l"}, "convention":"Stone2013-real-Racah", "lmax":4, "sites":[{"label":"O","Z":8,"position":[…],"Q":{"00":…, "10":…, "11c":…, …}}], "meta":{…}}`.
Store `Q` as a labelled dict so the files are self-describing and human-readable.

## 4. Tests (`tests/`, pytest; also run by `install/check_install.py`)

1. Harmonics: the symbolic R_lκ match Stone's tables for l ≤ 4, and Σ_κ R_lκ(r)R_lκ(r′) = r^l r′^l P_l(cos γ) (addition theorem, which fixes the normalisation).
2. Moments of point-charge clusters (analytic) and Cartesian↔spherical round-trips for l ≤ 2.
3. Shifting: moments of a random point-charge cluster about O′ computed directly vs via `shift`.
4. Rotation: direct vs `rotate`; invariance of Σ_κ Q_lκ².
5. Potential: `multipole_potential` vs exact point-charge V far from a cluster; error ∝ r^{−(L+2)}.
6. Interaction: vs brute-force Coulomb for two separated clusters, all L ≤ 6; symmetry A↔B; invariance under global rotation/translation.
7. **horton-part convention test:** for a tiny molecule, compare `pure_multipoles` with our own integration of −ρ_a R_lκ on the same grid. This pins down sign, ordering and the s-component phase. (qc-grid documents Racah normalisation and the order m = 0, 1, −1, …; the sign of the s components is verified rather than assumed.)
8. **Psi4 convention test:** OEProp multipoles vs grid-integrated moments of the fchk density.

## 5. Generality

`lmax` is a parameter everywhere. Tests run to L = 6. horton-part computes atomic moments to any `lmax`, but grid errors grow with l, so the notebooks use 4.
