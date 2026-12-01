#!/usr/bin/env bash
# Installation test for the distributed-multipoles tutorial.
#
# Run from anywhere inside the repository:
#
#   bash install/test_install.sh             # use the existing conda environment "dmtut" (create it if missing)
#   bash install/test_install.sh --recreate  # delete and recreate the environment first
#   ENV_NAME=myenv bash install/test_install.sh
#
# What it does
#   1. finds conda (or mamba);
#   2. creates the environment from environment.yml if it does not exist (5-15 minutes, needs internet);
#   3. installs the tutorial's support package (dmtools) into it, in editable mode;
#   4. runs install/check_install.py: package versions, the full test suite (about 110 tests),
#      a small Psi4 calculation, a horton-part MBIS partitioning, and end-to-end checks of the
#      multipole conventions (about 1-2 minutes).
# Everything is also written to install_test_report.txt in the repository root: send that file
# if the test fails.
set -uo pipefail

ENV_NAME=${ENV_NAME:-dmtut}
RECREATE=0
for arg in "$@"; do
  case "$arg" in
    --recreate) RECREATE=1 ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg (use --help)"; exit 2 ;;
  esac
done

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
REPORT="$REPO/install_test_report.txt"
exec > >(tee "$REPORT") 2>&1

line() { printf '%s\n' "======================================================================"; }
fail() { line; echo "INSTALLATION TEST FAILED: $1"; echo "Report written to $REPORT"; line; exit 1; }

line
echo "Installation test: distributed-multipoles tutorial"
echo "date:       $(date)"
echo "repository: $REPO ($(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo 'not a git checkout'))"
echo "system:     $(uname -sm)"
line

# 1. conda
CONDA=""
for c in conda mamba micromamba; do
  if command -v "$c" >/dev/null 2>&1; then CONDA="$c"; break; fi
done
[[ -z "$CONDA" ]] && fail "conda not found. Install Miniforge (https://conda-forge.org/download/) and open a new terminal."
echo "[1/4] using $CONDA: $($CONDA --version 2>&1 | head -1)"

# 2. environment
env_exists() { "$CONDA" env list 2>/dev/null | awk '{print $1}' | grep -qx "$ENV_NAME"; }
if [[ $RECREATE == 1 ]] && env_exists; then
  echo "[2/4] removing existing environment '$ENV_NAME'"
  "$CONDA" remove -y -n "$ENV_NAME" --all || fail "could not remove environment '$ENV_NAME'"
fi
if env_exists; then
  echo "[2/4] environment '$ENV_NAME' exists (use --recreate to rebuild it)"
else
  echo "[2/4] creating environment '$ENV_NAME' from environment.yml (this can take 5-15 minutes) ..."
  YES=(); [[ "$CONDA" == micromamba ]] && YES=(-y)        # micromamba asks for confirmation; conda/mamba do not
  "$CONDA" env create "${YES[@]}" -n "$ENV_NAME" -f "$REPO/environment.yml" \
      || fail "could not create the environment (see the conda messages above)"
fi
RUN=("$CONDA" run --no-capture-output -n "$ENV_NAME")

# 3. support package
echo "[3/4] installing the support package (dmtools) into '$ENV_NAME'"
"${RUN[@]}" python -m pip install --no-deps --quiet -e "$REPO" \
    || fail "pip could not install dmtools into '$ENV_NAME'"

# 4. checks
echo "[4/4] running install/check_install.py"
cd "$REPO" || fail "cannot enter $REPO"
if "${RUN[@]}" python install/check_install.py; then
  line; echo "INSTALLATION TEST PASSED (environment '$ENV_NAME')"
  echo "To use it:  conda activate $ENV_NAME;  jupyter lab notebooks/"
  echo "Report written to $REPORT"; line
  exit 0
else
  fail "one or more checks failed (see the summary above)"
fi
