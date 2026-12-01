# Stored reference data

Produced by `scripts/make_precomputed.sh` (calling `scripts/run_sapt_scan.py`) on 30 Nov 2026, Psi4 1.11.

* `grac_shifts.json`: GRAC shifts (IP - |eps_HOMO|, Delta-SCF, PBE0/aug-cc-pVDZ) for the monomers.
* `sapt_<dimer>_avdz.json`: SAPT(DFT) radial scans, PBE0-GRAC/aug-cc-pVDZ, 15 points (f = R/R_eq = 0.80 ... 2.50),
  all components in hartree; `elst1` is E(1)elst. Scans follow the S22x5 convention (monomer B translated along the
  closest-contact vector) for the water (S22-2) and formamide (S22-4) dimers; Ne2 is scanned along z about 3.09 A.
  Load with `dmtools.references.load_sapt`.

Provisional: an aug-cc-pVTZ set will be added. Students' own scans go in `mine/` (not committed).
