#!/usr/bin/env python
"""Check the tutorial environment and report which notebook modes will work.

Run from the repository root, in the activated environment:

    python install/check_install.py            # full check
    python install/check_install.py --quick    # skip the dmtools test suite

Sections
  1. Python packages and versions
  2. dmtools (support package) and its test suite
  3. Psi4: small SCF, OEProp multipoles, GRAC option, GRID_ESP units, fchk, GDMA
  4. horton-part: fchk -> grid -> density -> MBIS, and a Psi4 vs horton-part
     dipole comparison (an end-to-end check of conventions)
Exit status 0 if everything needed for RUN_MODE="compute" works.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS: dict[str, str] = {}
NOTES: list[str] = []

GREEN, RED, YELLOW, RESET = "\033[32m", "\033[31m", "\033[33m", "\033[0m"
if not sys.stdout.isatty():
    GREEN = RED = YELLOW = RESET = ""

WATER = """
0 1
O    0.000000    0.000000    0.117300
H    0.000000    0.757200   -0.469200
H    0.000000   -0.757200   -0.469200
units angstrom
symmetry c1
no_com
no_reorient
"""


def report(section: str, ok: bool | None, msg: str = ""):
    tag = {True: f"{GREEN}OK  {RESET}", False: f"{RED}FAIL{RESET}", None: f"{YELLOW}SKIP{RESET}"}[ok]
    RESULTS[section] = {True: "ok", False: "fail", None: "skip"}[ok]
    print(f"  [{tag}] {section}" + (f": {msg}" if msg else ""))


def header(title: str):
    print(f"\n== {title} " + "=" * max(0, 66 - len(title)))


# ---------------------------------------------------------------------------
def check_packages():
    header("1. Packages")
    print(f"  python {sys.version.split()[0]}  ({sys.executable})")
    mods = [("numpy", "numpy"), ("scipy", "scipy"), ("sympy", "sympy"), ("matplotlib", "matplotlib"),
            ("plotly", "plotly"), ("skimage", "scikit-image"), ("ipywidgets", "ipywidgets"),
            ("psi4", "psi4"), ("iodata", "qc-iodata"), ("grid", "qc-grid"), ("gbasis", "qc-gbasis"),
            ("horton_part", "horton-part"), ("cvxopt", "cvxopt"), ("dmtools", "dmtools"),
            # used only by the SAPT notebook
            ("ipympl", "ipympl"), ("pythreejs", "pythreejs"), ("fortecubeview", "fortecubeview")]
    for mod, name in mods:
        try:
            m = importlib.import_module(mod)
            ver = getattr(m, "__version__", None)
            if ver is None:
                try:
                    ver = importlib.metadata.version(name)
                except Exception:  # noqa: BLE001
                    ver = "?"
            print(f"    {name:<14s} {ver}")
        except Exception as exc:  # noqa: BLE001
            print(f"    {name:<14s} {RED}not importable{RESET} ({type(exc).__name__}: {exc})")


# ---------------------------------------------------------------------------
def check_dmtools(quick: bool):
    header("2. dmtools")
    try:
        import dmtools  # noqa: F401
        report("dmtools import", True, str(Path(dmtools.__file__).parent))
    except Exception as exc:  # noqa: BLE001
        report("dmtools import", False, f"{exc}  ->  run `pip install -e .` in the repository root")
        return
    if quick:
        report("dmtools tests", None, "--quick")
        return
    t0 = time.time()
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")],
                          capture_output=True, text=True, cwd=ROOT)
    last = (proc.stdout.strip().splitlines() or ["(no output)"])[-1]
    report("dmtools tests", proc.returncode == 0, f"{last}  [{time.time() - t0:.1f} s]")
    if proc.returncode != 0:
        print(proc.stdout[-3000:])


# ---------------------------------------------------------------------------
def check_psi4(workdir: Path):
    header("3. Psi4")
    try:
        import numpy as np
        import psi4
    except Exception as exc:  # noqa: BLE001
        report("psi4 import", False, str(exc))
        return None
    report("psi4 import", True, f"version {psi4.__version__}")
    os.chdir(workdir)
    psi4.core.set_output_file(str(workdir / "psi4_check.out"), False)
    psi4.set_memory("1 GB")
    psi4.set_num_threads(2)
    info = {}
    try:
        mol = psi4.geometry(WATER)
        psi4.set_options({"basis": "sto-3g", "scf_type": "pk", "e_convergence": 1e-10, "d_convergence": 1e-8})
        t0 = time.time()
        E, wfn = psi4.energy("scf", molecule=mol, return_wfn=True)
        report("SCF (HF/STO-3G water)", abs(E + 74.96) < 0.05, f"E = {E:.8f} E_h  [{time.time() - t0:.1f} s]")
        info["wfn"] = wfn
    except Exception as exc:  # noqa: BLE001
        report("SCF (HF/STO-3G water)", False, str(exc))
        traceback.print_exc()
        return None

    # multipoles
    try:
        psi4.oeprop(wfn, "MULTIPOLE(4)", title="CHK")
        names = sorted(k for k in wfn.variables() if k.startswith("CHK"))
        dip = np.asarray(wfn.variable("CHK DIPOLE")).ravel()
        info["dipole"] = dip
        report("OEProp MULTIPOLE(4)", True, f"dipole (x,y,z) = {np.round(dip, 6)} e a0")
        print(f"    variables: {names}")
        NOTES.append(f"Psi4 multipole variables: {names}")
    except Exception as exc:  # noqa: BLE001
        report("OEProp MULTIPOLE(4)", False, str(exc))

    # GRAC option and a DFT run
    try:
        psi4.set_options({"dft_grac_shift": 0.1})
        t0 = time.time()
        Ed = psi4.energy("pbe0", molecule=mol)
        report("PBE0 with dft_grac_shift", True, f"E = {Ed:.8f} E_h  [{time.time() - t0:.1f} s]")
    except Exception as exc:  # noqa: BLE001
        report("PBE0 with dft_grac_shift", False, str(exc))
    finally:
        psi4.core.clean_options()
        psi4.set_options({"basis": "sto-3g", "scf_type": "pk"})

    # GRID_ESP: which length unit does grid.dat use?
    try:
        far = np.array([0.0, 0.0, 30.0])
        (workdir / "grid.dat").write_text(f"{far[0]} {far[1]} {far[2]}\n")
        psi4.oeprop(wfn, "GRID_ESP")
        V = float((workdir / "grid_esp.dat").read_text().split()[0])
        dip = info.get("dipole")
        r_bohr, r_ang = far, far * 1.0 / 0.529177210903
        v_if_bohr = dip @ r_bohr / np.linalg.norm(r_bohr) ** 3
        v_if_ang = dip @ r_ang / np.linalg.norm(r_ang) ** 3
        unit = "bohr" if abs(V - v_if_bohr) < abs(V - v_if_ang) else "angstrom"
        mol_units = str(wfn.molecule().units())
        consistent = unit.lower().startswith(mol_units.lower()[:3])
        report("GRID_ESP", consistent, f"V = {V:.4e}; dipole estimate {v_if_bohr:.4e} (bohr) / {v_if_ang:.4e} (Angstrom) "
               f"-> grid.dat read in {unit}; molecule input units: {mol_units}")
        NOTES.append(f"GRID_ESP reads grid.dat in the molecule's input units ({mol_units} here); "
                     "dmtools.psi4_driver.esp_on_points handles this automatically")
    except Exception as exc:  # noqa: BLE001
        report("GRID_ESP", False, str(exc))

    # fchk
    try:
        fchk = workdir / "water_check.fchk"
        psi4.fchk(wfn, str(fchk))
        report("fchk export", fchk.exists() and fchk.stat().st_size > 0, str(fchk.name))
        info["fchk"] = fchk
    except Exception as exc:  # noqa: BLE001
        report("fchk export", False, str(exc))

    # GDMA (optional)
    try:
        has = bool(psi4.addons("gdma"))
        report("GDMA add-on (optional)", True if has else None, "available" if has else "not built into this Psi4; NB1's GDMA comparison will use stored data")
        NOTES.append(f"psi4 gdma add-on: {has}")
    except Exception as exc:  # noqa: BLE001
        report("GDMA add-on (optional)", None, f"could not query ({exc})")
    return info


# ---------------------------------------------------------------------------
def check_horton(info):
    header("4. horton-part")
    if not info or "fchk" not in info:
        report("horton-part pipeline", None, "needs the fchk file from the Psi4 section")
        return
    try:
        import numpy as np
        from gbasis.evals.eval import evaluate_basis
        from gbasis.wrappers import from_iodata
        from grid import BeckeWeights, ExpRTransform, MolGrid, UniformInteger
        from horton_part import MBISWPart
        from iodata import load_one
    except Exception as exc:  # noqa: BLE001
        report("imports (iodata, grid, gbasis, horton_part)", False, str(exc))
        return
    report("imports (iodata, grid, gbasis, horton_part)", True)
    try:
        mol = load_one(str(info["fchk"]))
        rtf = ExpRTransform(5e-4, 2e1, 120 - 1)
        rgrid = rtf.transform_1d_grid(UniformInteger(120))
        grid = MolGrid.from_preset(mol.atnums, mol.atcoords, "fine", rgrid, BeckeWeights(), rotate=False, store=True)
        rdm = mol.one_rdms.get("post_scf", mol.one_rdms.get("scf"))
        basis = from_iodata(mol)
        if isinstance(basis, tuple):
            basis = basis[0]
        bvals = evaluate_basis(basis, grid.points)
        rho = np.einsum("ab,bp,ap->p", rdm, bvals, bvals, optimize=True)
        nel = grid.integrate(rho)
        report("density on grid", abs(nel - 10.0) < 1e-4, f"N = {nel:.6f} (expect 10), {grid.size} points")
        # dipole from the grid density vs Psi4
        mu_grid = mol.atnums @ mol.atcoords - np.array([grid.integrate(rho * grid.points[:, k]) for k in range(3)])
        dip = info.get("dipole")
        if dip is not None:
            d = np.max(np.abs(mu_grid - dip))
            report("grid dipole vs Psi4", d < 1e-4, f"max |diff| = {d:.2e} e a0  (fchk round trip)")
        t0 = time.time()
        part = MBISWPart(coordinates=mol.atcoords, numbers=mol.atnums, pseudo_numbers=mol.atnums,
                         grid=grid, moldens=rho, lmax=2, maxiter=500, threshold=1e-6)
        part.do_all()
        q = np.asarray(part.cache["charges"])
        report("MBIS partitioning", abs(q.sum()) < 1e-3, f"charges {np.round(q, 4)}, sum {q.sum():.1e}  [{time.time() - t0:.1f} s]")
        # end-to-end convention check: MBIS site moments summed to the origin vs Psi4 dipole
        from dmtools.moments import SiteMultipoles
        sm = SiteMultipoles(["O", "H1", "H2"], mol.atcoords, np.asarray(part.cache["pure_multipoles"])[:, :9], 2)
        tot = sm.total([0.0, 0.0, 0.0]).Q[0]
        mu_mbis = np.array([tot[2], tot[3], tot[1]])          # Stone order z, x, y -> x, y, z
        if dip is not None:
            d = np.max(np.abs(mu_mbis - dip))
            report("MBIS dipole (summed) vs Psi4", d < 1e-3, f"max |diff| = {d:.2e} e a0  (sign/order/normalisation of horton-part moments)")
    except Exception as exc:  # noqa: BLE001
        report("horton-part pipeline", False, f"{type(exc).__name__}: {exc}")
        traceback.print_exc()


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="skip the dmtools test suite")
    ap.add_argument("--keep", action="store_true", help="keep the scratch directory (Psi4 output, fchk)")
    args = ap.parse_args()
    cwd = os.getcwd()
    work = Path(tempfile.mkdtemp(prefix="dmtut_check_"))
    try:
        check_packages()
        check_dmtools(args.quick)
        info = check_psi4(work)
        check_horton(info)
    finally:
        os.chdir(cwd)
    header("Summary")
    fails = [k for k, v in RESULTS.items() if v == "fail"]
    psi4_ok = all(RESULTS.get(k) == "ok" for k in ("psi4 import", "SCF (HF/STO-3G water)", "fchk export"))
    horton_ok = RESULTS.get("MBIS partitioning") == "ok"
    dm_ok = RESULTS.get("dmtools import") == "ok"
    for n in NOTES:
        print(f"  note: {n}")
    if dm_ok and psi4_ok and horton_ok and not fails:
        print(f"  {GREEN}Everything works: you can use RUN_MODE = \"compute\" in all notebooks.{RESET}")
    elif dm_ok:
        print(f"  {YELLOW}Use RUN_MODE = \"precomputed\" (stored data). Failed checks: {fails or 'none'}{RESET}")
    else:
        print(f"  {RED}dmtools is not installed: run `pip install -e .` in the repository root.{RESET}")
    if args.keep:
        print(f"  scratch files kept in {work}")
    else:
        import shutil
        shutil.rmtree(work, ignore_errors=True)
    print("  Please send the full output above to your instructor if anything failed.")
    return 0 if (dm_ok and psi4_ok and horton_ok and not fails) else 1


if __name__ == "__main__":
    sys.exit(main())
