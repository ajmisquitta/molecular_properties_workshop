# Data for Notebook 5 (robustness of distributed multipoles, and model choice)

Made by `scripts/robustness_data.py` from the stored aug-cc-pVDZ fchk files in `data/precomputed/` (horton-part 1.2.0;
no Psi4 needed). One folder per monomer:

* `<grid>__<variant>.json`: distributed multipoles (dmtools JSON, Stone's convention, rank 4; not neutralised).
  * grids: `medium-100`, `fine-150`, `veryfine-200`, `ultrafine-250` (qc-grid angular preset - radial points);
  * variants on all grids: `mbis`, `lisa-gauss`, `lisa-slater` (L-ISA with horton-part's built-in bases),
    `lisa-set2` (L-ISA with the BS-ISA set2 basis, `data/lisa_bases/set2.json`; failed on `ultrafine-250`);
    on `fine-150` also `isa`, `gisa`, `becke`.
  * L-ISA/slater failed on `ultrafine-250` for formamide (horton-part: "`y` must contain only finite values").
* `esp_lines.json`: the exact electrostatic potential (analytic, `DensityOnGrid.esp_at`) on probe lines: the normal to
  the molecular plane through the centroid of the nuclei, and outwards through each atom, 1.5–10 Å.

Commands used:

    python scripts/robustness_data.py data/precomputed/{h2o_A_s22_2,h2o_B_s22_2,formamide_A_s22_4,formamide_B_s22_4}_avdz.fchk \
        --grids medium:100 fine:150 veryfine:200 ultrafine:250 --variants mbis lisa:gauss lisa:slater
    python scripts/robustness_data.py <same files> --grids fine:150 --variants isa gisa becke --no-esp

    python scripts/robustness_data.py <same files> --grids medium:100 fine:150 veryfine:200 ultrafine:250 \
        --variants lisa:data/lisa_bases/set2.json --no-esp
For the aug-cc-pVTZ comparison, run the first command on the `*_avtz.fchk` files; they get their own folders.

**aug-cc-pVTZ (added 1 Dec 2026).** `*_avtz/` folders: `fine-150` only, variants mbis, lisa-gauss, lisa-slater,
lisa-set2, isa, gisa, becke, and `esp_lines.json`; made from the stored aVTZ fchk files with

    python scripts/robustness_data.py data/precomputed/{h2o_A_s22_2,h2o_B_s22_2,formamide_A_s22_4,formamide_B_s22_4}_avtz.fchk \
        --grids fine:150 --variants mbis lisa:gauss lisa:slater lisa:data/lisa_bases/set2.json isa gisa becke

Notebook 5 uses the aVTZ folders as its main data and the aVDZ folders for the grid study (Section 2) and the
basis-set comparison (Section 4).
