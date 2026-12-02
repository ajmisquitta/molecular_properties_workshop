# 030 — Structured hints and self-explanatory names in every notebook

## User requests
- "The structure of the hints is now good. Can you introduce this into the other notebooks too?"
- (mid-turn) "And also make all object names self-explanatory."

## Hint structure (NB1, NB3, NB4, NB5, NB6; NB2 done in log 029)
Every exercise now has, in this order:

1. **Hint: what to do**: the task in plain language, plus "Useful objects" (what each object is, its units, and how to index it).
2. **Hint: code**: a working snippet (computational exercises only).
3. **Analysis (open after you have tried the exercise)**: unchanged where it existed. It was added where it was missing: NB4 7.2 and 8.2, NB5 4.1 and 8.1–8.4, NB3 9.2.

Conceptual exercises (pencil and paper, or read off a table) have a "what to do" hint only.

Other changes:
- NB4 Ex 8.2 text was tidied (it had a duplicated sentence) and split into (a) and (b).
- Solution 8.2 now gives the result of (a): fitting to L-ISA gives the same charges as fitting to MBIS, to three decimals.

## Renamed objects
The renames were done with a token-based tool, so strings and comments were left alone and keyword arguments were never renamed. Prose code spans and the solutions were updated to match.

| notebook | old → new (main ones) |
|---|---|
| NB1 | `h`→`harmonics`, `geom`→`molecule`, `OUT`→`RESULTS`, `tot`→`total_moments`, `tot_std`→`total_moments_std`, `dens`→`density`, `g`→`grac`, `mu`→`dipole_magnitude`, `q, mu_vec, theta`→`charge, dipole_vector, quadrupole_tensor`, `poly_str`→`polynomial_string`, `prof`→`proatom_profiles`, `becke`→`becke_model`, `sapt`→`sapt_water`, `dimer`→`dimer_models`, `u, t, line`→`bond_direction, distance_from_O, line_points`, `m`→`method` |
| NB2 | (log 029) plus `plane_axes`/`draw_shells` locals (`u`→`plane_coords`, `nuc`→`nuclei`, …) |
| NB3 | `data`→`dimers`, `s`→`system`, `at`→`scan_index`, `DM`→`DM_METHOD`, `MOM_DIR`→`MOMENTS_DIR`, `A, B`→`model_A, model_B`, `sh`→`shift`, `qA, pA, Z_B`→`charges_A, positions_A, separation`, `LSC`/`LBIG`→`SC_RANK_MAX`, `dA, cA`→`dm_A, com_A`, `Er`/`E`→`energy_by_rank`, `P`→`energy_by_site_pair`, `CMP`→`COMPARED_METHODS`, `CMP_STYLE`→`COMPARED_STYLE`, `VDW`→`VDW_RADIUS`, `A_by`→`formamide_A_models`, `STY`→`MODEL_STYLE`, `res`→`energies_by_model`, `grac`→`grac_cache` |
| NB4 | `h`→`harmonics`, `wA`→`water_A_mbis`, `wA_tot`→`water_A_total`, `wB`→`water_B_mbis`, `wA_lisa`→`water_A_lisa`, `com_A`→`com_water_A`, `t`→`tip3p_total`, `pos`→`water_positions`, `sapt_w`→`sapt_water`, `A_dm, A_sc, A_li, A_q3`→`A_mbis, A_single_centre, A_lisa, A_tip3p`, `axis`→`rotation_axis`, `e1, e2`→`c2_axis, normal_axis`, `S1, S2`→`grid_c2, grid_normal`, `plane_pts`→`plane_points`, `mask`→`outside_mask`, `fit_pts`→`fit_points`, `V_ref`→`V_reference`, `dA, tA`→`water_A_distributed, water_A_single_centre`, `mA, mB`→`methane_A, methane_B` |
| NB5 | `RB`→`ROBUSTNESS_DIR`, `STYLE`→`VARIANT_STYLE`, `model()`→`load_variant()`, `style()`→`variant_style()`, `v`/`vs`→`variant`/`variants`, `probe()`→`probe_line()`, `dE`→`energy_error`, `Ep`→`E_pen`, `mu_xyz`→`dipoles_xyz`, `tails`→`density_tails`, `grac`→`grac_data`, `PRO`→`PRECOMPUTED`, `PRO_STYLE`→`PROATOM_STYLE` |
| NB6 | `load()`→`load_model()`, `models`→`monomer_models`, `sapt`→`sapt_scans`, `profile()`→`proatom_density()`, `zetas`→`fitted_exponents`, `pen_scan()`→`penetration_scan()`, `reference()`→`reference_penetration()`, `pen`→`penetration_energies`, `a`→`atom`, `m`→`model` |

Kept as they are: physics symbols that match the equations (`r`, `rho`, `R`, `f`, `L`, `U`, `V`, `zeta`, `E1`) and the settings constants (`LMAX`, `BASIS`, `CODE`, `METHODS`, …).

**Note for the `_ajm` notebooks:** code copied from an `_ajm` notebook into a rebuilt notebook needs these new names.

## Checks
- All six notebooks rebuilt and executed: 0 errors.
- For each notebook, every code block in the hints and solutions was appended to a copy and executed. There were no errors, apart from NB1 9.3, which is a three-line fragment to paste into a cell and is labelled as such. Outputs were spot-checked against the numbers in the solutions:
  - NB3: 5.3 −29.575 kJ/mol; 7.2 error 5e-6 hartree.
  - NB4: fitted charges −0.691.
  - NB6: scale 1.105.
- Tests: 128 passed, 1 skipped.

## Open
- The NB5 8.3(b) code hint (a lone-pair fit with Nelder–Mead) runs, but the fit wanders (θ ≈ 130°, d ≈ 1.4 Å). The exercise asks whether the fit is close to TIP5P, so this is an honest answer. It may still be worth bounding the parameters.
