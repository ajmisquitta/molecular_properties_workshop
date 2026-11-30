# S22 dimers

Geometries: Jurecka, Sponer, Cerny & Hobza, *PCCP* **8**, 1985 (2006). Reference interaction
energies (S22B): Marshall, Burns & Sherrill, *JCP* **135**, 194102 (2011). Extracted from Psi4's
`databases/S22.py` by `scripts/extract_s22.py` and checked against the database's nuclear
repulsion energies. For each system: `<stem>_dimer.xyz`, and `<stem>_A.xyz`, `<stem>_B.xyz`
(monomers in the dimer frame, ready for `run_monomer.py` and `run_sapt_scan.py`).

Types: HB = hydrogen-bonded, MX = mixed, DD = dispersion-dominated. Cost grows steeply with
size: systems with more than ~12 atoms per monomer need hours for aug-cc-pVTZ SAPT(DFT);
start with aug-cc-pVDZ.

| # | System | Type | Atoms A+B | Electrons | E_int S22B (kJ/mol) | Closest contact (Å) | COM–COM (Å) | File stem |
|---:|---|:---:|:---:|---:|---:|---|---:|---|
| 1 | Ammonia Dimer | HB | 4+4 | 20 | -13.11 | H4(A)...H3(B) 2.149 | 3.209 | `s22_01_ammonia_dimer` |
| 2 | Water Dimer | HB | 3+3 | 20 | -20.87 | H3(A)...O1(B) 1.952 | 2.909 | `s22_02_water_dimer` |
| 3 | Formic Acid Dimer | HB | 5+5 | 48 | -78.46 | O3(A)...H5(B) 1.670 | 2.993 | `s22_03_formic_acid_dimer` |
| 4 | Formamide Dimer | HB | 6+6 | 48 | -67.20 | O2(A)...H5(B) 1.841 | 3.228 | `s22_04_formamide_dimer` |
| 5 | Uracil Dimer HB | HB | 12+12 | 116 | -86.36 | O1(A)...H10(B) 1.775 | 6.075 | `s22_05_uracil_dimer_hb` |
| 6 | 2-Pyridone-2-Aminopyridine Complex | HB | 12+13 | 100 | -70.85 | H12(A)...N1(B) 1.859 | 5.136 | `s22_06_2_pyridone_2_aminopyridine_complex` |
| 7 | Adenine-Thymine Complex WC | HB | 15+15 | 136 | -69.70 | N1(A)...H11(B) 1.819 | 5.974 | `s22_07_adenine_thymine_complex_wc` |
| 8 | Methane Dimer | DD | 5+5 | 20 | -2.21 | H2(A)...H3(B) 3.161 | 3.718 | `s22_08_methane_dimer` |
| 9 | Ethene Dimer | DD | 6+6 | 32 | -6.16 | H3(A)...H3(B) 2.559 | 3.718 | `s22_09_ethene_dimer` |
| 10 | Benzene-Methane Complex | DD | 12+5 | 52 | -6.06 | C5(A)...H4(B) 2.976 | 3.716 | `s22_10_benzene_methane_complex` |
| 11 | Benzene Dimer PD | DD | 12+12 | 84 | -11.10 | C2(A)...C3(B) 3.375 | 3.765 | `s22_11_benzene_dimer_pd` |
| 12 | Pyrazine Dimer | DD | 10+10 | 84 | -17.80 | N3(A)...H8(B) 3.272 | 3.479 | `s22_12_pyrazine_dimer` |
| 13 | Uracil Dimer Stack | MX | 12+12 | 116 | -41.02 | H9(A)...O11(B) 2.714 | 3.166 | `s22_13_uracil_dimer_stack` |
| 14 | Indole-Benzene Complex Stack | DD | 12+16 | 104 | -18.93 | H12(A)...C8(B) 3.204 | 3.498 | `s22_14_indole_benzene_complex_stack` |
| 15 | Adenine-Thymine Complex Stack | MX | 15+15 | 136 | -49.08 | H8(A)...H6(B) 2.682 | 3.172 | `s22_15_adenine_thymine_complex_stack` |
| 16 | Ethene-Ethine Complex | MX | 6+4 | 30 | -6.26 | C1(A)...H3(B) 2.832 | 4.422 | `s22_16_ethene_ethine_complex` |
| 17 | Benzene-Water Complex | MX | 12+3 | 52 | -13.70 | C3(A)...H3(B) 2.598 | 3.380 | `s22_17_benzene_water_complex` |
| 18 | Benzene-Ammonia Complex | MX | 12+4 | 52 | -9.67 | C2(A)...H4(B) 2.765 | 3.560 | `s22_18_benzene_ammonia_complex` |
| 19 | Benzene-HCN Complex | MX | 12+3 | 56 | -19.00 | C5(A)...H3(B) 2.672 | 3.950 | `s22_19_benzene_hcn_complex` |
| 20 | Benzene Dimer T-Shape | DD | 12+12 | 84 | -11.37 | H7(A)...C1(B) 2.804 | 4.909 | `s22_20_benzene_dimer_t_shape` |
| 21 | Indole-Benzene Complex T-Shape | MX | 12+16 | 104 | -23.54 | C4(A)...H1(B) 2.587 | 4.884 | `s22_21_indole_benzene_complex_t_shape` |
| 22 | Phenol Dimer | MX | 13+13 | 100 | -29.69 | H3(A)...O1(B) 1.937 | 4.920 | `s22_22_phenol_dimer` |

## Suggested systems for experimentation

Small and quick (aug-cc-pVDZ in minutes, aug-cc-pVTZ within an evening):

* **1, ammonia dimer** (HB): compare with water; a weaker, less linear H-bond.
* **3, formic acid dimer** (HB): two strong H-bonds; large electrostatics and penetration.
* **8, methane dimer** (DD): the leading multipole term is octupole-octupole (R^-7), so the
  multipole electrostatic energy is tiny and penetration dominates E(1)elst, much like Ne2.
* **16, ethene-ethyne** (MX): quadrupole-quadrupole electrostatics.
* **17, benzene-water** (MX): the benzene quadrupole interacting with the water dipole;
  a good test of single-centre versus distributed models for a large, flat molecule.

## No stored SAPT(DFT) data for these systems: how to generate it

Stored reference energies are provided only for the core tutorial systems (water dimer,
formamide dimer, Ne2). For any S22 system, run the same pipeline yourself, in the `dmtut`
environment, from the repository root. Replace `<stem>` with the file stem from the table.

```bash
# 1. monomer moments (Psi4 PBE0-GRAC + horton-part); also computes and stores the GRAC shifts
python scripts/run_monomer.py data/xyz/s22/<stem>_A.xyz --basis aug-cc-pvdz --methods mbis lisa
python scripts/run_monomer.py data/xyz/s22/<stem>_B.xyz --basis aug-cc-pvdz --methods mbis lisa

# 2. SAPT(DFT) radial scan (restartable; S22x5 'contact' convention)
python scripts/run_sapt_scan.py --A data/xyz/s22/<stem>_A.xyz --B data/xyz/s22/<stem>_B.xyz \
       --basis aug-cc-pvdz --out data/reference/mine/sapt_<stem>_avdz.json
```

Then set `REFERENCE_SOURCE = "mine"` in NB3 and point it at your files. Practical advice:

* Start with **aug-cc-pVDZ** and a few scan points (`--factors 0.9 1.0 1.2 1.5 2.0`, the S22x5
  points) to gauge the cost before an overnight aug-cc-pVTZ run.
* Long runs are best started from a terminal (with `nohup ... &`), not from a notebook.
  The scan script writes each point as it finishes, so an interrupted run can be restarted
  with the same command.
* For monomers with more than ~12 atoms, aug-cc-pVTZ SAPT(DFT) needs a workstation (tens of GB
  of memory and hours); check `--memory` and `--threads`.
