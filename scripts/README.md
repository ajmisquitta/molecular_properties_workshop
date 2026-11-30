# Scripts

Command-line pipelines built from `dmtools`. Run them from the repository root, in the `dmtut` environment.
Each script documents itself: `python scripts/<name>.py --help`. See `docs/code_guide.md` for how they fit together.

| Script | Purpose | Needs |
|---|---|---|
| `run_monomer.py` | XYZ -> GRAC shift -> PBE0-GRAC -> total moments -> fchk -> horton-part distributed moments, with checks | Psi4, horton-part |
| `run_sapt_scan.py` | restartable SAPT(DFT) radial scans of a dimer (S22x5 convention by default); `--dry-run` prints geometries | Psi4 |
| `make_precomputed.sh` | produces all stored data (core monomers and scans) for one basis; restartable, logs to `logs/` | Psi4, horton-part |
| `convergence_study.py` | atomic moments vs integration grid and L-ISA basis | horton-part |
| `extract_s22.py` | all 22 S22 dimers from Psi4's database into `data/xyz/s22/`, verified | Psi4 (for the database file) |
