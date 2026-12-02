# Data for Notebook 2 (the electrostatic potential)

Made by `scripts/esp_data.py` from the stored aug-cc-pVTZ fchk files in `data/precomputed/` (PBE0-GRAC; qc-gbasis
analytic integrals, no grid and no multipole expansion; no Psi4 needed). One compressed NumPy file per molecule:
`h2o_A_s22_2_avtz.npz`, `formamide_A_s22_4_avtz.npz`, `ne_avtz.npz`. All coordinates in bohr, V in hartree/e,
rho in e/bohr^3.

| key | content |
|---|---|
| `numbers`, `coordinates`, `centre`, `e1`, `e2`, `e3` | atoms; centroid of the nuclei and molecular frame (e3 normal to the plane) |
| `plane_u`, `plane_points`, `plane_V`, `plane_rho` | square grid in the molecular plane, ±6 Å, 0.15 Å spacing (81 × 81) |
| `iso_<level>_verts`, `iso_<level>_faces`, `iso_<level>_V`, `iso_levels` | isodensity surfaces rho = 1e-2, 1e-3, 1e-4 (keys e.g. `iso_1e-03_verts`; marching cubes, 0.2 Å cube grid) |
| `iso_verts`, `iso_faces`, `iso_V`, `iso_level` | the 1e-3 surface again, under the plain keys |
| `shell_factors`, `shell_<k>_points`, `shell_<k>_V` | van der Waals shells (Notebook 2, Section 5.1): outer surface of spheres of k × Bondi vdW radius, k = 1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3, 4, 5, 6, 8; ~3 points/Å², at most 800 points per shell (water and formamide; Ne: k = 1.4–2.5) |
| `line_atom`, `line_direction`, `line_s`, `line_points`, `line_V`, `line_rho` | line outwards from the heaviest atom, 0.3–8 Å |

For Ne the potential beyond about 4.5 Å is below the precision of the integrals (~1e-6 kJ/mol/e) and changes sign.

Command used (about 5 minutes, most of it formamide):

    python scripts/esp_data.py data/precomputed/{ne,h2o_A_s22_2,formamide_A_s22_4}_avtz.fchk

Shells k = 1.2–8 (replacing the original 1.4–2.5 for water and formamide; about 2 minutes) added with

    python scripts/esp_data.py data/precomputed/{h2o_A_s22_2,formamide_A_s22_4}_avtz.fchk --shells-only

Sphere data (used by an earlier version of Notebook 2, Section 5.1; kept, not used now): `sphere_centre` (centre of mass, bohr), `sphere_radii` (1.5–12 Å, in bohr),
`sphere_dirs` (200 unit vectors), `sphere_V` (exact V, shape (nradii, 200)); water and formamide. Added with

    python scripts/esp_data.py data/precomputed/{h2o_A_s22_2,formamide_A_s22_4}_avtz.fchk --spheres-only
