# 007 · NB1: pathlib aside; why an asymptotic correction (He figures); thesis references

**Requests.** A hidden cell explaining pathlib as used in the notebooks; use Alston's He v_xc figures to explain the
asymptotic correction; references for the figures and the thesis; cite the thesis in NB3.

**Done.**
* Collapsed "Python aside: paths and files with pathlib" after the NB1 set-up cell.
* NB1 §3 "Why an asymptotic correction? A picture for helium", three figures (`notebooks/figures/he_vxc_*.png`):
  (1) the GGA (HCTH407) potential decays exponentially instead of −1/r and is too shallow in the bulk;
  (2) the bulk error is a constant shift Δ, so −ε_HOMO ≈ I − Δ and Δ = I − |ε_HOMO| (He, HCTH407: Δ ≈ 0.3 E_h);
  (3) THFA keeps the bulk potential and splices on a −1/r Fermi–Amaldi tail shifted by Δ.
  GRAC: same idea, bulk shifted *down* by Δ and joined to an LB94-type tail, so ε_HOMO ≈ −I. PBE0's 25% exact exchange
  decays as −0.25/r, hence the smaller Δ for water (0.13 E_h).
* References: [17] A. J. Misquitta, *A symmetry-adapted perturbation theory based on density functional description of
  monomers*, PhD thesis, University of Delaware (2004); [18] MKS potentials, M. J. Allen and D. J. Tozer, Mol. Phys.
  100, 433 (2002) (from memory, CHECK-REF); [19] HCTH407; [20] THFA and Fermi–Amaldi. Thesis also cited in NB3 (ref 17).

**Commits:** dd743db, 4d24133, f26cc54, 65e1d1a, c55d7c3.

**Open:** confirm the Allen–Tozer MKS reference.
