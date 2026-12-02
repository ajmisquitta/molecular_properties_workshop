# 028 — NB2: why spheres? the 5.2 shells, and what `d` is

## User questions
1. Why sample on spheres about the molecule? That is fine for H2O but not for large, anisotropic molecules.
2. In 5.2, how is the graph obtained? What are the shell factors?
3. Where is `d` defined, and what is it?

## Answers
- **Spheres (5.1).** Chosen to replace the line plot: averaging over a sphere removes the sign-change spikes, and gives one distance variable where the single-centre error falls as r^-(L+2).
  - Agreed: they are unsuitable for large or anisotropic molecules.
  - Small spheres cut through the molecule.
  - Distance from the COM is not distance from the molecule.
  - The curves depend on the choice of origin.
- **Shell factors (5.2).** Shell k is the outer surface of the union of spheres of radius k × Bondi vdW radius around each atom. It is built by `vdw_shell` in `scripts/esp_data.py` with about 3 points/Å² and stored as `shell_{k:.1f}_points` / `shell_{k:.1f}_V` in `data/esp/<stem>.npz`. The stored factors are k = 1.4–2.5, the usual CHELPG/Merz–Kollman fitting shells.
  - The table instead uses the ρ = 1e-3 isodensity surface (`iso_verts`, `iso_V`).
- **`d`.** It is only a parameter name in the helpers (`plane_maps`, `sphere_rms`, `surface_table`, `shell_plot`, `iso_surface`). They are called with `water` or `form`, which are the dicts returned by `esp_data(stem)` = `dict(np.load("data/esp/<stem>.npz"))`. It is not defined or explained in the text, so this needs fixing.

## Prototype (not yet in the notebook)
- vdW shells for k = 1.2–8, 400 points per shell, exact ESP, plotted against the mean distance of the shell from the nearest nucleus.
- Water and formamide, with SC, MBIS and L-ISA.
- Results:
  - Clean, monotone curves that follow the molecular shape, with no choice of origin.
  - SC follows the r^-(L+2) power laws.
  - The distributed models fall much faster at short range.
  - Distributed L = 3, 4 flatten near 1e-4 to 1e-3 kJ/mol/e beyond about 5 Å (a residual still to be investigated; possibly neutralisation or partitioning noise).
- Image: `nb2_vdw_shells_prototype.png` (sent in chat).

## Proposal (awaiting approval)
1. Replace the 5.1 spheres with vdW-scaled shells extended to large k. Merge 5.1 and 5.2 into one section, "error vs distance from the molecular surface", keeping the isodensity table.
2. Store shells k = 1.2–8 in the npz; regenerate with `scripts/esp_data.py`.
3. Rename `d` to `esp` (and `mods` to `models`). Add a short cell explaining what an `esp` dict contains: its keys and units.
4. Keep the COM spheres as an optional exercise showing the dependence on origin.
