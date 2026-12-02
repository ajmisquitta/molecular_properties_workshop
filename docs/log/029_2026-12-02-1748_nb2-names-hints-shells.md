# 029 — NB2: names, hints, ranks per panel, vdW shells, units

## User requests
1. Skip Ex 3.1 (its solution used formamide before formamide is loaded).
2. Use intuitive names: `water_esp`, `formamide_esp`, `water_models`, and so on.
3. Sec 4: make the residual-plot ranks selectable in the plotting cell, so that fewer ranks can be shown where lines overlap.
4. Sec 4: comment the numerical integration of the H atom (marked AJM in the user's version).
5. Ex 4.1: what is `sn`? Use descriptive names.
6. Give more useful exercise hints: plain language, useful objects, then code.
7. Make Sec 5.1 less opaque: add a simple figure and explain `SPHERE_MODELS`.
8. Ex 5.1: give more help and analysis, explain what happens at L = 4, and mark it "extra".
9. Why are the units kJ/mol/e?

## Done (notebooks/_build/build_nb02.py, rebuilt and executed)
- **Ex 3.1** removed, together with its hints, its solution, and the reference to it in Sec 6.
- **Names.**
  - `water`/`form`/`neon` became `water_esp`/`formamide_esp`/`neon_esp`; `models`/`fmodels` became `water_models`/`formamide_models`.
  - In the helper functions, `d` became `esp` and `mods` became `models`.
  - `sn`/`near` became `neon_distance`/`within_4A`; `m_ne` became `neon_mbis`.
  - `energies` became `multipole_energies[(dimer, model_name)]`.
  - Sec 2 explains what these dictionaries are, with an example key.
- **Units.** Sec 2 now has a units paragraph. kJ/mol/e is the energy of a +e probe charge, not an energy per electron (an electron has −V). It also gives 1 kJ/mol/e ≈ 0.01 V, and why this unit: qΔV reads directly as an energy error. "kJ/mol per e" labels are unified to kJ/mol/e.
- **Sec 4.**
  - The energies (`ENERGY_MODELS`, `dimer_energies`, `multipole_energies`) are computed in their own cell.
  - The plotting cell has its own settings: `PLOT_MODELS`, `RESIDUAL_RANKS` per panel (default neon (4,)), `TOP_RANK`, `F_MAX`, styles, and `TABLE_RANKS`.
- **H atom.** The cell has a full comment block (Gauss's law, the two integrals, what `cumulative_trapezoid` does). The outer integral is now "total minus running integral", which reads more clearly than the reversed-array trick (difference still 3.2e-9 hartree).
- **Hints.** Every exercise (4.1, 5.1–5.3, 6.1, 7.1–7.2, 10.1–10.2) now has the pattern: "Hint: what to do" (plain language plus useful objects) → "Hint: code" → "Analysis (open after…)". Solutions are in exercise order (4.1 moved before 5.1).
- **Sec 5.1 rewritten with vdW shells** (the proposal of log 028).
  - The text gives the question (the two parts of V_pen(L) against distance), the problem (defining a distance for any shape; sign changes), and the definition k(r) = min_a |r − R_a| / r_vdW,a.
  - `draw_shells` draws the shells in the molecular plane, with the stored points, the 1e-3 contour and the nuclei.
  - `shell_errors`/`shell_plots` plot the rms ΔV_L against the mean distance from the nearest nucleus, with k on the top axis.
  - Settings `SHELL_PLOT_MOLECULES` (name → (data, models)), `SHELL_PLOT_MODELS` and `GUIDE_AT` are explained in the text.
  - Sec 5.2 is now the isodensity table only. Sec 6 uses `shell_plots`.
- **The far-field floor (what happens at L = 4)** is explained: it is the potential of the error in the total dipole of the grid-integrated distributed moments.
  - |δμ| for water is 3.3e-5 a.u. (MBIS) and 1.5e-5 (L-ISA); for formamide 3.5e-4 and 2.1e-4.
  - The predicted rms δμ/(√3 r²) on the k = 8 shell is 9.35e-5 against 9.39e-5 observed (MBIS, water).
  - The slope far out is about −2. The SC model has no floor: its moments come from Psi4's analytic OEProp.
  - Ex 5.1 (extra) has parts (a) slopes 3–6.5 Å, (b) beyond 6.5 Å, and (c) checking the dipole explanation.
- **Data.** `scripts/esp_data.py` has shells k = 1.2–8 (at most 800 points each), a `shell_data()` helper and `--shells-only`. The water and formamide npz were regenerated. Ne is unchanged. `data/esp/README.md` is updated.
- **Checks.**
  - The isodensity 1e-3 surface lies at k ≈ 1.0–1.3 (median 1.18), and the text says so.
  - The notebook executes without errors.
  - All hint and solution code blocks were executed in a test copy without errors.
  - `tests/test_esp_data.py` passes.

## Open
- The user's choice between plotly and mayavi; the NB3 overlap; the other items from log 028.
