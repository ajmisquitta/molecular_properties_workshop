# Example multipole files

Water ("H2O_vib" geometry, O at the origin, C2 axis along z, molecule in the xz plane), supplied by
A. J. Misquitta. Positions in bohr, moments in Stone's convention (GDMA/ORIENT punch format).

* `h2o_gdma_Z4_L5.mom`: Stone's distributed multipole analysis (GDMA), d-aug-cc-pVTZ, rank 5.
* `h2o_bsisa_L4.mom`: basis-space ISA (BS-ISA, CamCASP), rank 4. (horton-part does not implement BS-ISA.)

Read them with `dmtools.io_formats.read_punch`. The two partitionings give very different site
charges (q_O = -0.41 vs -0.84) but the same molecular dipole (1.866 D) and nearly the same quadrupole.
