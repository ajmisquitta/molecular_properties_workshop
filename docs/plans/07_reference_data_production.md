# Plan — Production of the stored reference data (the "back-up" data)

**Purpose:** every notebook must run end-to-end without any student computation. NB3 in particular defaults to stored SAPT(DFT) E⁽¹⁾_elst energies. This file specifies exactly what we compute, at what level, how it is stored, and how it is checked.
**Who runs it:** the instructor or TA, once, on a workstation or HPC node, via `scripts/make_precomputed.sh`. Rerun whenever geometries, level of theory or Psi4 version change.

## 1. Level of theory (one set of settings for everything)

| Setting | Production | Fast mode |
|---|---|---|
| Functional | PBE0 + GRAC (shift = IP − \|ε_HOMO\|, ΔSCF IP) | same |
| Basis | aug-cc-pVTZ | aug-cc-pVDZ |
| DF bases | matching JK and RI sets (record exact names) | same |
| Frame | `symmetry c1`, `no_com`, `no_reorient` | same |
| SAPT(DFT) | full Psi4 SAPT(DFT), all components stored (not just E⁽¹⁾_elst; they are useful for later tutorials on induction and dispersion) | same |
| Grids | horton-part `fine` preset; DFT grid recorded | same |

Both bases are stored. A student who runs the fast mode themselves (optional notebook A) can then compare like with like.

## 2. Systems and geometries

**Decided 30 Nov 2026:** stored SAPT(DFT) references are produced *only* for the core systems below.
All 22 S22 dimers are provided as XYZ files (`data/xyz/s22/`, with an index and step-by-step instructions)
so students can generate reference data themselves for further experimentation.

| Dimer | Source | Monomers |
|---|---|---|
| (H₂O)₂ | S22 #2, taken from Psi4's bundled S22 database or BEGDB (not re-typed) | cut from the dimer, kept in the dimer frame |
| (formamide)₂ | S22 #4 | as above |
| Ne₂ | R_eq = 3.09 Å (check against literature); atoms on the z axis | single atom |

**Radial scans:** rigid translation of B along the COM_A → COM_B unit vector. Use R/R_eq = 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.20, 1.30, 1.40, 1.50, 1.75, 2.00, 2.25, 2.50 (15 points, denser at short range). Ne₂ uses the same factors.

**Optional angular scan (water):** rotate B about the axis through COM_B perpendicular to the H-bond plane by −60…+60° in 15° steps, at R_eq.

## 3. What is stored

`data/reference/`

```
grac_shifts.json                         # per monomer, per basis: IP, ε_HOMO, shift, Psi4 version
sapt_<dimer>_<basis>.json                # SAPT(DFT) scans, all components
elst_grid_<dimer>_<basis>.json           # our own E(1)elst = ∫ρ_A V_B from monomer-centred densities
ccsdt_moments_<mol>.json                 # CCSD(T) reference moments (from mom_pol_benchmark_bruno)
```

`data/precomputed/`

```
<mol>_<basis>.fchk                       # monomer wavefunctions
<mol>_<basis>_total.json                 # Psi4 OEProp total moments at the COM (dmtools schema)
<mol>_<basis>_<method>.json              # distributed moments: mbis, lisa, isa, gisa (lmax = 4); gdma deferred
esp_<mol>_<basis>_<pointset>.npz         # exact ESP on planes, shells, isodensity surfaces, rays (for NB2)
timings.json                             # wall times per step, so students can plan
```

**SAPT JSON schema (`dmtools-sapt/1`):**

```json
{"schema": "dmtools-sapt/1",
 "system": "water_dimer_S22_2", "basis": "aug-cc-pVTZ", "functional": "PBE0",
 "grac_shift": {"A": 0.0, "B": 0.0},
 "psi4_version": "x.y", "options": {...}, "geometry_source": "psi4 S22.py",
 "monomer_xyz": {"A": "data/xyz/h2o_A.xyz", "B": "data/xyz/h2o_B.xyz"},
 "scan": {"type": "radial_com", "R_eq_bohr": 0.0, "direction": [0, 0, 1]},
 "points": [{"R_factor": 1.0, "R_bohr": 0.0,
             "components_hartree": {"elst1": 0.0, "exch1": 0.0, "ind2": 0.0, "exch-ind2": 0.0,
                                    "disp2": 0.0, "exch-disp2": 0.0, "total": 0.0},
             "psi4_variables": {...}, "wall_time_s": 0.0}]}
```

Energies are stored in hartree only. Unit conversion happens in `dmtools.units`, so there is no risk of mixed units.

## 4. Quality checks (run automatically by `make_precomputed.sh`)

1. **Geometry:** monomer internal coordinates are identical at every scan point (rigid body), and the COM–COM distance equals R_factor × R_eq.
2. **Long-range consistency:** at R = 2.5 R_eq, |E⁽¹⁾_elst − U_DM(L = 4)| < 1% of E⁽¹⁾_elst, and SC and DM agree. Failure means a frame or convention bug, not physics.
3. **Grid-route vs SAPT:** E⁽¹⁾_elst from ∫ρ_A V_B (monomer-centred basis) agrees with SAPT(DFT) (dimer-centred basis) to within the expected small basis effect. Record the differences.
4. **Literature sanity check:** water-dimer SAPT(DFT)/aVTZ E⁽¹⁾_elst at the S22 geometry is compared with published SAPT decompositions of S22. This catches the kind of geometry error found in the old NB-04 scan.
5. **Ne₂:** U_mult = 0 to grid precision for all methods; E⁽¹⁾_elst < 0 and decaying exponentially.
6. **Moments:** Σ_sites (shifted to the COM) equals the Psi4 totals for every method (NB1 §8).
7. **Provenance:** every file records Psi4, horton-part, qc-grid, gbasis and dmtools versions and the git commit of the tutorial.

## 5. Cost estimate (to be measured on the first run)

| Item | Points | Rough cost per point |
|---|---|---|
| SAPT(DFT)/aVTZ (H₂O)₂ | 15 | minutes |
| SAPT(DFT)/aVTZ (formamide)₂ | 15 | tens of minutes |
| SAPT(DFT)/aVTZ Ne₂ | 15 | ~1 min |
| aVDZ versions | 45 | much less |
| Monomers: SCF + GRAC + OEProp + 5 partitionings | 3 molecules × 2 bases | minutes each |
| ESP grids | ~10⁵ points per molecule | minutes |

These are guesses. Record the real numbers in `timings.json` and quote them in the README. A run over a few hours on one 16-core node, or overnight on a workstation, should be enough.

## 6. NB3 switches that use this data

```python
REFERENCE_SOURCE = "stored"     # default; or "mine" (from optional notebook A)
REFERENCE_BASIS  = "aug-cc-pVTZ"
```
