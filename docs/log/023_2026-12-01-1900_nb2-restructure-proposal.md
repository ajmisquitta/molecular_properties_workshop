# 023 — NB2 restructure: proposal and questions (nothing implemented yet)

**AJM's proposal.**
- Save the current NB2 in a subdirectory and keep §§1–3.
- At the end of §3 students know that the distributed model describes the potential well, so they expect it to recover
  E(1)elst. Show that it does not, and that there is a residual.
- Analyse the residual: it is exponential and only weakly dependent on L_max. Use H2O···H2O and Ne···Ne, with the
  formamide dimer as the more dramatic case.
- Then either the current §5 or Bruno's 3D view (second_notebook in repos/distributed_properties_workshop: ESP on an
  isodensity surface), or both.

**Bruno's second_notebook (read, not run).** It has three cells:
1. an isodensity surface (ρ = 10⁻³, 0.25 spacing) from the fchk, using `qcp_dens`;
2. the exact ESP on the surface, and the ESP of the molecular and the distributed moment files (ranks ≤ 4);
3. a mayavi plot of the ESP and its difference, using his `qcp_MolView`.

It needs mayavi and three separate conda environments (run_psi4, run_horton, qcp_dens).

**Claude's view (sent in chat; see there for the questions).**
1. The narrative is better: expectation (§3), then surprise (energies), then analysis (residual exponential, weak in
   L), then the explanation (H atom, Gauss's law). Suggest moving the H-atom subsection out of §1 to after the
   surprise, as "the way out", so it is not given away before the puzzle.
2. **Overlap with NB3.** NB3 §§5–7 currently make exactly this discovery: SAPT comparison, the false alley, the
   neon puzzle, H–H, the penetration energy. If NB2 now makes the discovery, NB3 should not repeat it. Options:
   (a) NB2 makes the discovery and NB3 refers back and goes deeper (single-centre divergence, the quantitative
   penetration analysis, rank decomposition, §9–10); (b) NB2 gives only a short preview.
3. **3D view.** All the data already exist in `data/esp/*.npz` (isodensity vertices, faces, exact V). The same picture
   can be drawn with plotly `Mesh3d`, which is already in environment.yml: interactive in Jupyter and VS Code, no
   mayavi, no extra environments, and it runs in the analysis-only mode. Credit Bruno's design. Optionally keep his
   mayavi viewer as an alternative for those who have it.
4. **Both §5 and 3D:** yes, if the 3D section is short (one figure per molecule: exact ESP, ΔV for SC and DM at L = 4,
   a shared colour scale, and an Analysis cell). §5 gives the numbers, the 3D view the "where".

**Proposed new NB2 outline.**
1. Theory (as now, without the H-atom subsection).
2. Stored data.
3. Maps.
4. **New:** "Does a good potential give a good energy?"
   - E(1)elst (SAPT(DFT)) vs U_L for water, Ne and formamide;
   - the residual on a log scale for L = 2, 3, 4: exponential, nearly L-independent;
   - then the H atom as the way out.
5. Line and surface statistics (current §§4–5).
6. **New:** "Where are the errors? The potential on the molecular surface in 3D" (plotly; SC vs DM; water and
   formamide).
7. Formamide SC failure (current §6, possibly merged into 6).
8. Discussion, Summary, Advanced penetration term (as now).

The current version will be saved as `notebooks/archive/02_potential_analysis_v1.ipynb` with its builder.
