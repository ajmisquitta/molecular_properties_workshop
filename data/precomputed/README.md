# Stored monomer results

Produced by `scripts/make_precomputed.sh` (calling `scripts/run_monomer.py`) on 30 Nov 2026, Psi4 1.11 and
horton-part 1.2.0 (macOS, osx-arm64). Read by the notebooks when `RUN_MODE = "precomputed"` (Notebook 1) and
`MOMENTS_SOURCE = "stored"` (Notebook 3).

**Level of theory:** PBE0 with the GRAC shift (from `data/reference/grac_shifts.json`), aug-cc-pVDZ, density-fitted
SCF, fixed frame. **Partitioning:** horton-part, grid preset `fine`, 150 radial points, `lmax = 4`, threshold 1e-8,
L-ISA with the default `gauss` basis. These settings are provisional: an aug-cc-pVTZ set will replace them once the
grid and L-ISA basis convergence study is done.

| Molecule | Files |
|---|---|
| water A, B of the S22 water dimer | `h2o_{A,B}_s22_2_avdz_*` |
| formamide A, B of the S22 formamide dimer | `formamide_{A,B}_s22_4_avdz_*` |
| neon atom | `ne_avdz_*` (MBIS only: one atom is its own AIM) |

Per molecule: `.fchk` (wavefunction), `_total.json/.mom` (single-centre moments about the centre of mass),
`_<method>.json/.mom` (distributed moments, method = mbis, lisa, isa, gisa) and `_run.json` (energy, timings and
checks). Formats: `docs/code_guide.md`, section 6.
