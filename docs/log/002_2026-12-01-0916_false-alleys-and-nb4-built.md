# 002 · False alleys 2, 5, 6, 8 implemented; Notebook 4 built

**Request.** Implement the first set of episodes; build NB4.

**Done.**
* **NB1 §8.1 (episode 2).** Becke fuzzy cells (`method="becke"`, horton-part `BeckeWPart`) pass the sum rule as well as
  MBIS, yet give q_O ≈ −0.16 e. Way out: the sum rule holds for any weights (Σ w_a = 1); Becke's boundary sits closer
  to O (0.61 Å vs 0.73 Å), its atoms have large high moments, and the water-dimer energy does not converge with rank.
* **NB3 end of §5 (episode 5).** Re-expanded single-centre series for formamide at f = 1: −123.7 (L = 4), −105.6 (L = 5,
  within 1 kJ/mol of SAPT), −49.1, −165.2, …, +191, −388 (L = 12). Resolved in §6 (sphere of divergence).
* **NB3 start of §7 (episodes 6 and 8).** Neon: E1elst = −0.12 kJ/mol with zero moments; Gauss's-law explanation.
  H–H: E1elst = e^{−2R}(1/R + 5/8 − 3R/4 − R²/6) changes sign at 1.38 bohr; nuclear term ~1/R wins at short range.
  Exercise 7.2: check the formula numerically (B-centred coordinates cancel the 1/d singularity).
* **Correction made on the way:** NB3's Gauss's-law paragraph had the sign wrong; now: A's nucleus in B's potential is
  repelled, A's electrons are attracted.
* **NB4** (`04_workflows_with_dmtools.ipynb`): design, models from scratch, I/O, transformations, physics, scans,
  drivers, worked workflows (angular scan, S22 pipeline, cation map, GDMA/ORIENT), ESP charge fitting, testing.
* Library: `SiteMultipoles.total(lmax > model.lmax)`; Becke weights in numpy; stockholder weights from stored profiles;
  `scripts/partition_fchk.py`.

**Commits:** 3c54688, 84765fb.

**Open:** NB4 workflow 7(b) (methane dimer) untested in compute mode.
