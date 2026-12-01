# 006 · Defaults aVTZ + L-ISA/set2; pro-atom population fix

**Request.** Use aug-cc-pVTZ with set2 as the default; list the calculations Alston needs to run.

**Done.**
* `horton_driver.DEFAULT_LISA_BASIS` = set2 (partition, run_monomer.py, make_precomputed.sh); the basis is recorded in
  `meta["lisa_basis"]`. `references.stored_basis` lets the notebooks use aVTZ when stored, aVDZ otherwise.
* Fix (from Alston's failing test `test_proatom_profiles[mbis]`): pro-atom populations were integrated with the
  trapezoidal rule in r, off by ~2e-3 e for the O 1s shell; now integrated in ln r (`radial_population`), accurate to
  ~1e-6. Stored populations recomputed.

**Commits:** 9a63168, 706ba9a.
