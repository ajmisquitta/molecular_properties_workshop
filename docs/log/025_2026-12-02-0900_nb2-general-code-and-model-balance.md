# 025 — NB2: clearer, general code for experimenting; less MBIS-centred (and NB3's single-model cells)

**Request (AJM).**
- In NB2 §4, what are C0 and C2?
- Comment on how the intermolecular electrostatic energy is computed in `dimer_energies`.
- Use variables for which models and ranks are shown; the code should be general, clear and documented, so that
  students experiment.
- Show more of the L-ISA data in the penetration plot; the notebooks are MBIS-heavy, and research work has no such
  bias.

**C0, C2, …** are matplotlib's default colour cycle (C0 blue, C1 orange, C2 green, C3 red, C4 purple). In NB2 they
are replaced by named colours, set in one place.

## NB2

- **Set-up (§2):**
  - `MODELS = {"SC": ("total", "black"), "MBIS": ("mbis", "tab:red"), "L-ISA": ("lisa", "tab:purple")}`, with a
    comment on adding ISA or GISA;
  - `DISTRIBUTED = ["MBIS", "L-ISA"]`, the distributed models used in every figure and table.
- **§3 maps:** `plane_maps` builds one row for the exact V plus the single-centre model, and one row per model in
  `DISTRIBUTED` (`SC_MAP_RANKS`, `DM_MAP_RANKS`). L-ISA now has its own row at L = 0, 2, 4.
- **§4:**
  - A settings block: `SHOW`, `RANKS`, `F_MAX`, `RANK_STYLE` (line style per rank) and `MARKERS` (filled for the
    first model, open for the others, so that L-ISA stays visible where it lies on MBIS).
  - `dimer_energies` has a full comment: the site–site sum Q^a T^{ab} Q^b, what T is, what the (l1, l2) terms are,
    per-site truncation, and the rigid shift of B (not rotated).
  - The table prints the residuals of every model. The analysis quotes both: water L-ISA 8.20 / 8.07 / 8.11;
    formamide L-ISA 33.4 / 28.7 / 27.9. Ex 4.1 and its solution loop over all models.
- **§5.1 line:** one panel per model (`LINE_MODELS = ["SC"] + DISTRIBUTED`); the text now speaks of "the distributed
  models".
- **§7 3D:** `SURFACE_MODELS = ["SC"] + DISTRIBUTED` and `SURFACE_L`, one panel per model. The analysis quotes L-ISA too
  (−4…−10 water, −4…−15 formamide).
- **§10 and exercise hints** loop over `DISTRIBUTED`. The formamide origin exercise uses the nuclear coordinates rather
  than the MBIS model's positions.
- Neon is stored only with MBIS. This is said where it matters, and the figure legend shows "(L-ISA: not stored)".
- All solutions were rerun.

## NB3 (single-model cells)

- New `DM = "mbis"` in the set-up ("the distributed model used in the cells that show only one; try "lisa""). Every
  hard-coded `s["models"]["mbis"]` now uses `DM`, and the main comparison figure overlays the other models of
  `DM_METHODS`.
- The neon cell stays on MBIS, the only stored model for neon.
- The notebook runs with `DM = "mbis"` and with `DM = "lisa"`. The analysis text quotes the MBIS numbers (the
  default).

## Not yet done (for later)

- NB1 and NB4 still have a few MBIS-first choices: NB1 Ex 9.5 rotates the MBIS model, and NB4's `dimer_curve`
  default is `method="mbis"`. They are minor. A general pass for model balance, with `DM`-type variables, could
  follow when the NB3 restructure is decided.
- Data generation stores Ne only with MBIS; adding L-ISA for Ne would make the neon panels symmetric.

**Checked:** NB2 and NB3 run end to end; 128 tests pass.
