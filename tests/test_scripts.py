"""Smoke tests of the command-line scripts that do not need Psi4 (help and --dry-run)."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


def run(*args):
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, cwd=ROOT)


@pytest.mark.parametrize("script", ["run_monomer.py", "run_sapt_scan.py", "extract_s22.py", "convergence_study.py"])
def test_help(script):
    r = run(f"scripts/{script}", "--help")
    assert r.returncode == 0, r.stderr


def test_sapt_dry_run_contact_and_vector(tmp_path):
    r = run("scripts/run_sapt_scan.py", "--A", "data/xyz/h2o_A_s22_2.xyz", "--B", "data/xyz/h2o_B_s22_2.xyz",
            "--out", str(tmp_path / "x.json"), "--dry-run", "--factors", "0.9", "1.0", "2.0")
    assert r.returncode == 0, r.stderr
    assert "1.9516" in r.stdout and "3.9032" in r.stdout        # S22x5 contact distances (A)
    r = run("scripts/run_sapt_scan.py", "--A", "data/xyz/ne.xyz", "--B", "data/xyz/ne.xyz", "--mode", "vector",
            "--direction", "0", "0", "1", "--ref-distance", "3.09", "--factors", "1.0",
            "--out", str(tmp_path / "y.json"), "--dry-run")
    assert r.returncode == 0, r.stderr and "3.0900" in r.stdout
    assert not (tmp_path / "x.json").exists()


def test_references_helpers(tmp_path):
    from dmtools.references import (basis_code, load_sapt, lookup_grac, store_grac,
                                    write_json_atomic)
    assert basis_code("aug-cc-pVTZ") == "avtz"
    f = tmp_path / "grac.json"
    store_grac(f, "h2o", {"functional": "PBE0", "basis": "aug-cc-pVTZ", "shift": 0.13})
    assert lookup_grac(f, "h2o", "pbe0", "AUG-CC-PVTZ")["shift"] == 0.13
    assert lookup_grac(f, "nh3", "pbe0", "aug-cc-pvtz") is None
    doc = {"schema": "dmtools-sapt/1", "points": [
        {"R_factor": 2.0, "R_com_bohr": 8.0, "components_hartree": {"elst1": -0.001}},
        {"R_factor": 1.0, "R_com_bohr": 4.0, "R_ref_bohr": 3.7, "shift_bohr": [0.0, 0.0, 0.5],
         "components_hartree": {"elst1": -0.01, "total": -0.008}}]}
    write_json_atomic(tmp_path / "s.json", doc)
    d = load_sapt(tmp_path / "s.json")
    assert list(d["R_factor"]) == [1.0, 2.0] and d["elst1"][0] == -0.01
    assert d["total"][0] == -0.008 and d["total"][1] != d["total"][1]      # NaN where missing
    assert d["shift_bohr"].shape == (2, 3) and d["shift_bohr"][0, 2] == 0.5
