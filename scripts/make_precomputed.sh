#!/usr/bin/env bash
# Produce the stored reference data for the tutorial (instructors; see
# docs/plans/07_reference_data_production.md).  Run from the repository root in
# the dmtut environment.  Restartable: completed SAPT points are skipped; monomers
# whose *_run.json exists are skipped unless FORCE=1.
#
#   BASIS=aug-cc-pvtz THREADS=8 MEMORY="16 GB" bash scripts/make_precomputed.sh
# Output is also appended to logs/precompute_<basis code>.log (no need for tee).
#   BASIS=aug-cc-pvdz bash scripts/make_precomputed.sh          # fast mode
#   STAGE=monomers bash scripts/make_precomputed.sh             # only one stage (monomers | sapt)
#
# Long: run with nohup, e.g.
#   nohup env BASIS=aug-cc-pvtz bash scripts/make_precomputed.sh > /dev/null 2>&1 &
set -euo pipefail

BASIS=${BASIS:-aug-cc-pvtz}
THREADS=${THREADS:-4}
MEMORY=${MEMORY:-"8 GB"}
STAGE=${STAGE:-all}
FORCE=${FORCE:-0}
GRID=${GRID:-fine}                # qc-grid angular preset for horton-part (see scripts/convergence_study.py)
NRAD=${NRAD:-150}                 # radial points per atom
LISA_BASIS=${LISA_BASIS:-data/lisa_bases/set2.json}   # default set2 (BS-ISA); or gauss | slater | another JSON file
# (L-ISA with set2 fails on the ultrafine-250 grid in horton-part 1.2.0; fine/150 and veryfine/200 work)
NE2_REQ=${NE2_REQ:-3.09}          # angstrom; Ne2 equilibrium distance used as the scan reference
CODE=$(python -c "from dmtools.references import basis_code; print(basis_code('$BASIS'))")
PRE=data/precomputed
REF=data/reference
mkdir -p "$PRE" "$REF" logs
exec > >(tee -a "logs/precompute_${CODE}.log") 2>&1

echo "== make_precomputed: basis $BASIS ($CODE), threads $THREADS, memory $MEMORY, stage $STAGE"
echo "   horton-part grid $GRID / $NRAD radial; L-ISA basis $LISA_BASIS"
date

if [[ "$STAGE" == all || "$STAGE" == monomers ]]; then
  for xyz in data/xyz/h2o_A_s22_2.xyz data/xyz/h2o_B_s22_2.xyz \
             data/xyz/formamide_A_s22_4.xyz data/xyz/formamide_B_s22_4.xyz data/xyz/ne.xyz; do
    stem=$(basename "$xyz" .xyz)
    if [[ -f "$PRE/${stem}_${CODE}_run.json" && "$FORCE" != 1 ]]; then
      echo "-- $stem: done (skipped)"; continue
    fi
    methods="mbis lisa isa gisa becke"
    # A single atom is its own AIM: every partitioning gives the total moments, so MBIS suffices
    # (and L-ISA appeared to fail for Ne in horton-part 1.2.0; traceback to be confirmed).
    [[ "$stem" == ne ]] && methods="mbis"
    python scripts/run_monomer.py "$xyz" --basis "$BASIS" --methods $methods \
           --outdir "$PRE" --threads "$THREADS" --memory "$MEMORY" \
           --grid "$GRID" --nrad "$NRAD" --lisa-basis "$LISA_BASIS"
  done
fi

if [[ "$STAGE" == all || "$STAGE" == sapt ]]; then
  python scripts/run_sapt_scan.py --A data/xyz/h2o_A_s22_2.xyz --B data/xyz/h2o_B_s22_2.xyz \
         --name water_dimer_S22_2 --basis "$BASIS" --threads "$THREADS" --memory "$MEMORY" \
         --out "$REF/sapt_water_dimer_${CODE}.json"
  python scripts/run_sapt_scan.py --A data/xyz/formamide_A_s22_4.xyz --B data/xyz/formamide_B_s22_4.xyz \
         --name formamide_dimer_S22_4 --basis "$BASIS" --threads "$THREADS" --memory "$MEMORY" \
         --out "$REF/sapt_formamide_dimer_${CODE}.json"
  python scripts/run_sapt_scan.py --A data/xyz/ne.xyz --B data/xyz/ne.xyz --name neon_dimer \
         --mode vector --direction 0 0 1 --ref-distance "$NE2_REQ" \
         --basis "$BASIS" --threads "$THREADS" --memory "$MEMORY" \
         --out "$REF/sapt_neon_dimer_${CODE}.json"
fi
date
echo "== done"
