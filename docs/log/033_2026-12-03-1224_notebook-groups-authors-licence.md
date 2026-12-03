# 033: Notebooks in groups; the earlier notebooks included; authors and licence

## Request
1. Include the notebooks in `properties/notebooks/` (made earlier) in this repository, with the notebooks grouped as:
   1. introductory notebooks on the basics of the multipole expansion: 01 and 02 from there;
   2. an introduction to AIM methods: 03 and possibly 04 from there;
   3. computational studies of AIMs: the present 01 and 02;
   4. the workflow: 07a and 07b;
   5. in progress: the remainder.
2. A list of authors, including Claude and Bruno.
3. A licence: suggest one.
4. More guidance in the README: students wanting the basics use the introductory notebooks, those going into the
   computational side use the computational ones, and established users building a scalable workflow use the
   workflow ones.

## Done
- **New notebook layout**, made with `git mv` so the history is kept:

  ```
  notebooks/
    1_introduction/      I1_multipole_expansion_point_charges.ipynb  (from 01_multipole_expansion_point_charges)
                         I2_interaction_energies.ipynb               (from 02_interaction_energies)
    2_aim_introduction/  A1_divergences_1D.ipynb                     (from 03_divergences_1D)
                         A2_stockholder_kl.ipynb                     (from 04_stockholder_kl)
    3_computational/     01_multipoles_psi4_hortonpart, 02_potential_analysis
    4_workflow/          07a_workflow_data_generation, 07b_workflow_analysis_and_models
    5_in_progress/       03, 04, 05, 06;
                         I1a_multipole_expansion_point_charges_variant (from 01a);
                         sapt_dft_energy_scans/ (the notebook from 04_sapt_dft_energy_scans/, with
                         create_notebook.py, data/, scripts/, install/, sample_output/; not the run outputs
                         sapt_scan_output.dat, timer.dat, grac_shift_output.dat)
    _build/, archive/, figures/   (unchanged places)
  ```

- **The external notebooks** were copied with their outputs, not re-run. The originals in `properties/notebooks/`
  are untouched. The only edits are in the titles and text: "Notebook 1/2" became "Introduction 1/2" in I1 and I2,
  and the I1a title reads "Introduction 1 (variant, in progress)".
- **Choices to check:**
  - For I1 I took 01, not 01a. 01 is complete: it has the DMA section and the "dark lobes" discussion, and its stored
    outputs have no errors. 01a is a shorter variant whose stored outputs contain a NameError; it went to
    `5_in_progress/`.
  - "Possibly 04" was read as `04_stockholder_kl` (A2), which is an AIM topic. The SAPT(DFT) scans notebook is in
    `5_in_progress/`.
- **The tutorial notebooks 01–07 keep their numbers**, so cross-references ("Notebook 5, Section 2") stay valid; the
  README says so.
  - The builders now write into the new folders.
  - In NB1, the figure links are now `../figures/...`, the pathlib table refers to `notebooks/3_computational/`, and
    the reference to the stockholder notebook points to `2_aim_introduction/A2_stockholder_kl.ipynb`. NB1 was rebuilt
    and executed (0 errors).
  - NB7b executed from its new folder.
- **AUTHORS.md**:
  - A. J. Misquitta (QMUL, CEPQT): design, direction, science, review.
  - B. von Brüning: the original workshop notebooks, the Psi4 → horton-part pipeline and the 3D viewer design.
  - Claude (Anthropic): drafted most of the code, notebooks and documentation under AJM's direction, reviewed by AJM.
  - It also has acknowledgements and a suggested citation.
- **Licence (suggested, and put in place; easy to change):**
  - The code is under **MIT** (`LICENSE`): dmtools, scripts, tests, install, the builders and the code cells.
  - The teaching material is under **CC BY 4.0** (`LICENSE-CONTENT.md`): the notebook text and figures, and docs.
  - `pyproject.toml` has `license = {text = "MIT"}` and the three authors.
  - Rationale: MIT is the simplest permissive licence and is widely used for research code. CC BY is the norm for
    open educational material: anyone may reuse or adapt it with credit.
  - The dependencies are installed separately and not distributed with the repository: Psi4 (LGPL-3), horton-part
    (GPL-3) and the qc-* libraries. So the repository's own code can be MIT, and the README notes this.
  - Alternatives: BSD-3-Clause, which is nearly the same as MIT with a no-endorsement clause; or GPL-3, to match
    horton-part, if derivatives should stay open.
  - Worth checking with QMUL whether the university should be named as the copyright holder.
- **README**:
  - New sections: "Where to start", with a table of three paths (basics → 1 then 2; computational → 3, then 5;
    workflow → 4, with `workflow.py`, `records.py` and the code guide), and one subsection per group describing each
    notebook.
  - Updated: the status line, "Using the notebooks", the repository-layout row, and "Authors and licence" (which
    replaces "Credits").
- **docs/code_guide.md**: the repository map shows the notebook folders.

## Not changed / to check
- The user's `_ajm` notebooks are still in `notebooks/`; they are untracked and were not moved. That includes new
  `07a/07b_*_ajm_v1/v2`. The same applies to `notebooks/psi.*.clean` and `notebooks/timer.dat`, which look like
  Psi4 scratch from running 07a from `notebooks/`.
- The intro and AIM notebooks are not generated from builders; they are edited directly.
- The CHECK-REF references and the citation suggestion need confirming.
