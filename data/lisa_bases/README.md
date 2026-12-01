# L-ISA pro-atom basis library

Basis sets for the pro-atoms of L-ISA (horton-part `basis_func`), in horton-part's JSON format
(`aim-lisa-basis-v1`, see `scripts/README.md`). Use any of them with

    python scripts/run_monomer.py data/xyz/h2o_A_s22_2.xyz --methods lisa --lisa-basis data/lisa_bases/set2.json
    python scripts/robustness_data.py <fchk> --variants lisa:data/lisa_bases/set2.json
    horton_driver.partition(dens, "lisa", basis_func="data/lisa_bases/set2.json")

| file | functions | elements | origin |
|---|---|---|---|
| `gauss.json` | Gaussians (n = 2): 4 for H, 6 for Li–F, 9 for Si–Cl, 12 for Br | H, Li, B, C, N, O, F, Si, S, Cl, Br | horton-part 1.2.0 built-in default (copy) |
| `slater.json` | Slater functions (n = 1), fixed exponents: 8 for H, 13 for C, 14 for N, O, F, 21 for S, Cl | H, C, N, O, F, S, Cl | horton-part 1.2.0 built-in (copy) |
| `set2.json` | even-tempered s Gaussians (ratio 2): H 32 … 0.125 (9); C, N, O 256 … 0.125 (12); heavier atoms more | H, Li, B, C, N, O, F, Ne, Si, P, S, Cl, Ar, K, Ca, Cu, Zn, Br, Ru, I | CamCASP `basis/auxiliary/ISA/set2` (BS-ISA), converted |

`camcasp_isa_set2/` holds the original CamCASP files (one per element; authors in each file's header: A. J. Misquitta,
A. J. Stone, M. Van Vleet). `set2.json` was made with

    python scripts/camcasp_basis_to_json.py data/lisa_bases/camcasp_isa_set2 data/lisa_bases/set2.json --name set2

The Cu, Zn, Ru and I sets are the s parts of aug-cc-pVTZ-PP auxiliary bases (see their headers): they have no tight
functions and are meant for densities computed with pseudopotentials (ECPs), not all-electron densities.
The files `X`, `Y` and `Y-a` (CamCASP bases for dummy sites) are not converted. The Ne file's header says "set1"; it is
the file distributed in the set2 folder. Initial populations are Z/nfunc for every function (L-ISA is convex, so they
affect only the number of iterations).

Results (Notebook 5, aug-cc-pVDZ): with set2, L-ISA reproduces ISA closely (charges to 0.003 e; |Q_4| of H 0.02, of the
formamide C 0.84 against ISA 0.68), whereas `gauss` gives large H hexadecapoles and `slater` a large C hexadecapole.
L-ISA with set2 (like `slater`) failed on the `ultrafine-250` grid; use `fine-150` or `veryfine-200`.
