# Scripts

Command-line pipelines built from `dmtools`. Run them from the repository root, in the `dmtut` environment.
Each script documents itself: `python scripts/<name>.py --help`. See `docs/code_guide.md` for how they fit together.

| Script | Purpose | Needs |
|---|---|---|
| `run_monomer.py` | XYZ -> GRAC shift -> PBE0-GRAC -> total moments -> fchk -> horton-part distributed moments, with checks | Psi4, horton-part |
| `run_sapt_scan.py` | restartable SAPT(DFT) radial scans of a dimer (S22x5 convention by default); `--dry-run` prints geometries | Psi4 |
| `make_precomputed.sh` | produces all stored data (core monomers and scans) for one basis; restartable, logs to `logs/` | Psi4, horton-part |
| `convergence_study.py` | atomic moments vs integration grid and L-ISA basis | horton-part |
| `partition_fchk.py` | partition a stored fchk with more methods (e.g. Becke) without rerunning Psi4 | horton-part |
| `camcasp_basis_to_json.py` | convert a CamCASP ISA auxiliary basis (e.g. set2) to an L-ISA basis JSON (`data/lisa_bases/`) | nothing |
| `collect_comments.py` | list open `AJM:` review comments in the session log and the notebooks (see `docs/log/README.md`) | nothing |
| `esp_data.py` | data for Notebook 2: the exact ESP and density on a plane, the isodensity surface, vdW shells and a line | qc-gbasis, scikit-image |
| `density_tails.py` | data for Notebook 5, Section 9: the density along a line from the heaviest atom | qc-gbasis |
| `robustness_data.py` | data for Notebook 5: moments for grids x variants (method, L-ISA basis) and the exact ESP on probe lines | horton-part |
| `extract_s22.py` | all 22 S22 dimers from Psi4's database into `data/xyz/s22/`, verified | Psi4 (for the database file) |

## L-ISA pro-atom basis files (`--lisa-basis`, `lisa:<file>.json`)

horton-part reads an L-ISA basis from JSON. Each pro-atom is a sum of normalised functions
$N(\alpha, n)\, e^{-\alpha r^n}$ (n = 1 Slater-like, n = 2 Gaussian) with fixed exponents; L-ISA optimises the
populations. The format (one entry per atomic number; `initials` are starting populations that add up to roughly Z):

```json
{"format": "aim-lisa-basis-v1",
 "elements": {
   "1": {"orders": [1, 1, 1], "exponents": [4.0, 2.0, 1.0], "initials": [0.2, 0.5, 0.3]},
   "8": {"orders": [1, 1, 1, 1], "exponents": [15.0, 6.0, 3.0, 1.5], "initials": [2.0, 2.0, 2.0, 2.0]}
 }}
```

The older form `{"1": [[orders], [exponents], [initials]], ...}` (as in horton-part's own `gauss.json`/`slater.json`)
is also accepted. Exponents are in bohr^-n. Give every element of your molecules. The variant label in
`robustness_data.py` is the file stem (`lisa-set2` for `set2.json`). Ready-made files: `data/lisa_bases/`.
