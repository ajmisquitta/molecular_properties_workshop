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

**Added 1 Dec 2026.** `*_becke.json/.mom` (water and formamide monomers): Becke fuzzy-cell moments, a teaching
counter-example (NB1 §8.1), from `scripts/partition_fchk.py`. Pro-atom profiles (`meta["proatoms"]`) added to the
L-ISA, ISA and GISA JSON files of the water and formamide monomers by re-running the same partitionings on the
stored fchk files; the moments were reproduced to better than 1e-8 and are unchanged.

**Defaults from 1 Dec 2026.** The tutorial's default level for stored data is aug-cc-pVTZ with L-ISA in the set2
basis (`data/lisa_bases/set2.json`, now the default of `run_monomer.py`, `make_precomputed.sh` and
`horton_driver.partition`). The aug-cc-pVDZ files here are the fallback until the aVTZ files exist; their `*_lisa.json`
used horton-part's `gauss` basis (`meta["lisa_basis"] = "gauss"`). The notebooks pick aVTZ automatically when it is
present (`dmtools.references.stored_basis`).
