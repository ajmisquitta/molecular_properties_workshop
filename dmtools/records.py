"""The data record of one molecule: everything important about a calculation, in one JSON file (Notebook 7a).

A record collects, for one molecule, what the workflow of Notebooks 7a/7b computed and how:

* ``molecule``      name, label, charge, multiplicity, number of electrons, formula
* ``structure``     element symbols, site labels, coordinates (angstrom and bohr), centre of mass
* ``wavefunction``  program, functional, basis set, energy, the GRAC asymptotic correction, number of basis
                    functions, HOMO and LUMO energies, and the fchk file
* ``code_versions`` Python, numpy, scipy, dmtools, Psi4, horton-part and the qc-* libraries
* ``aim``           for each partitioning: the settings, iterations, the Kullback-Leibler divergence at convergence,
                    and per atom the charge, the population, the decay rate of the density tail and the local
                    ionisation energy derived from it
* ``multipoles``    the single-centre moments with their centre, and the distributed moments of each method, in
                    Stone's convention (real spherical moments Q_lk, atomic units e a0^l, positions in bohr)

The file is plain JSON, readable by any program; :func:`read_record` checks it and :func:`record_geometry` and
:func:`record_models` turn it back into ``Geometry`` and ``SiteMultipoles`` objects. Paths inside a record are
relative to the molecule's folder, so a container directory can be moved without breaking them.

**The local ionisation energy.** Far from an atom its density decays as exp(-2 sqrt(2 I) r), with I the ionisation
energy (atomic units). Fitting exp(-zeta r) to the tail of an AIM pro-atom therefore defines an atomic, *local*
ionisation energy, I_a = zeta_a**2 / 8. The fit is made over a window of densities (default 1e-3 to 1e-5 a.u.) that
is not yet asymptotic, so I_a describes the atom's tail where molecules overlap; it depends on the window
(Notebook 6) and is recorded with it.
"""

from __future__ import annotations

import datetime as _dt
import json
import platform
import subprocess
from collections import Counter
from importlib import metadata
from pathlib import Path

import numpy as np

from . import harmonics as h
from .geometry import Geometry
from .moments import SiteMultipoles
from .units import EA0_TO_DEBYE, HARTREE_TO_EV

SCHEMA = "dmtools-molecule-record/1"
ROOT = Path(__file__).resolve().parents[1]

__all__ = ["SCHEMA", "code_versions", "wavefunction_info", "aim_info", "build_record", "write_record",
           "read_record", "record_geometry", "record_models", "record_summary"]


# =============================================================================
# The pieces of a record
# =============================================================================

def code_versions(psi4_version: str | None = None) -> dict:
    """Versions of the programs and libraries used (None for those that are not installed).

    psi4_version : the version that produced the wavefunction (from Psi4's own output), if known; Psi4 itself is
                   usually run as a separate program, so it need not be importable here.
    """
    out = {"python": platform.python_version(), "platform": platform.platform(terse=True)}
    for package in ("numpy", "scipy", "dmtools", "horton-part", "qc-iodata", "qc-grid", "qc-gbasis"):
        try:
            out[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            out[package] = None
    out["psi4"] = psi4_version
    try:                                     # the git commit of the tutorial repository, if it is a git checkout
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                timeout=5)
        out["dmtools_git_commit"] = commit.stdout.strip() or None
    except Exception:  # noqa: BLE001
        out["dmtools_git_commit"] = None
    return out


def wavefunction_info(fchk, psi4_results: dict | None = None, fchk_relative: str | None = None) -> dict:
    """Information about the wavefunction, from the fchk file and Psi4's results (psi4_results.json).

    fchk_relative : how the fchk file is named in the record (a path relative to the molecule folder)
    """
    psi4_results = psi4_results or {}
    info = {"program": "Psi4", "functional": psi4_results.get("functional"), "basis": psi4_results.get("basis"),
            "energy_hartree": psi4_results.get("energy"), "grac": psi4_results.get("grac") or None,
            "fchk": fchk_relative or str(fchk), "source": psi4_results.get("source", "computed by the workflow")}
    try:
        from iodata import load_one  # noqa: PLC0415

        data = load_one(str(fchk))
        occupations, energies = np.asarray(data.mo.occsa), np.asarray(data.mo.energiesa)
        occupied = np.where(occupations > 0.5)[0]
        homo = float(energies[occupied[-1]]) if len(occupied) else None
        lumo = float(energies[occupied[-1] + 1]) if len(occupied) and occupied[-1] + 1 < len(energies) else None
        info.update({"n_basis_functions": int(data.mo.nbasis), "orbitals": data.mo.kind,
                     "homo_hartree": homo, "lumo_hartree": lumo,
                     "energy_hartree": info["energy_hartree"] if info["energy_hartree"] is not None else data.energy,
                     "basis": info["basis"] or getattr(data, "obasis_name", None)})
    except Exception as exc:  # noqa: BLE001  (iodata missing or an unusual file: keep what Psi4 told us)
        info["fchk_error"] = f"{type(exc).__name__}: {exc}"
    return info


def aim_info(model: SiteMultipoles, tail_window=(1e-3, 1e-5)) -> dict:
    """AIM information of one distributed model: settings, convergence, and per-atom properties.

    Per atom: the charge q_a, the population N_a = Z_a - q_a, and, if the pro-atom densities are stored, the decay
    rate zeta_a of the density tail (fitted over `tail_window`) and the local ionisation energy I_a = zeta_a**2 / 8.
    """
    from .penetration import fit_tail_exponent  # noqa: PLC0415

    meta = model.meta
    given = dict(meta.get("workflow_input") or {})          # the horton-part input of the workflow, if any
    settings = {"grid": given.get("grid") or meta.get("grid"), "lmax": given.get("lmax", meta.get("lmax")),
                "threshold": given.get("threshold", meta.get("threshold")), "maxiter": given.get("maxiter")}
    if meta.get("method") == "lisa":
        settings["lisa"] = given.get("lisa") or {"basis_func": meta.get("lisa_basis")}
    niter, maxiter = meta.get("niter"), meta.get("maxiter")
    sites = []
    proatoms = meta.get("proatoms")
    Z = meta.get("site_Z") or [None] * model.nsite
    for a, label in enumerate(model.labels):
        site = {"label": label, "Z": Z[a], "charge": float(model.Q[a, 0]),
                "population": None if Z[a] is None else float(Z[a] - model.Q[a, 0])}
        if proatoms:
            try:
                fit = fit_tail_exponent(proatoms["r_bohr"], proatoms["rho"][a], tail_window)
                zeta = fit["zeta"]
                site.update({"tail_exponent_per_bohr": zeta, "tail_fit_range_bohr": list(fit["r_range"]),
                             "local_IP_hartree": zeta**2 / 8, "local_IP_eV": zeta**2 / 8 * HARTREE_TO_EV})
            except ValueError:
                site["tail_exponent_per_bohr"] = None
        sites.append(site)
    return {"method": meta.get("method"), "description": meta.get("method_description"),
            "settings": settings, "iterations": niter,
            "converged": None if niter is None or maxiter is None else bool(niter < maxiter),
            "kl_divergence": meta.get("kl_divergence"), "time_s": meta.get("time_s"),
            "tail_window": list(tail_window), "sites": sites}


def _multipole_block(model: SiteMultipoles) -> dict:
    """Positions (bohr) and moments of every site of a model."""
    return {"lmax": model.lmax,
            "sites": [{"label": label, "position_bohr": [float(x) for x in pos], "Q": [float(q) for q in Q]}
                      for label, pos, Q in zip(model.labels, model.positions, model.Q)]}


# =============================================================================
# Building, writing and reading a record
# =============================================================================

def build_record(name: str, label: str, geometry: Geometry, wavefunction: dict, total: SiteMultipoles,
                 models: dict[str, SiteMultipoles], psi4_version: str | None = None, tail_window=(1e-3, 1e-5),
                 model_files: dict | None = None, notes: str = "") -> dict:
    """Assemble the record of one molecule (a plain dict, ready for JSON).

    total  : the single-centre model (one site, at its expansion centre)
    models : {method: distributed model} (not neutralised: the record keeps the raw partitioning)
    model_files : {method: path of the full model file, relative to the molecule folder}
    """
    lmax = max([total.lmax] + [m.lmax for m in models.values()])
    counts = Counter(geometry.symbols)
    formula = "".join(f"{s}{counts[s] if counts[s] > 1 else ''}" for s in sorted(counts, key=lambda s: (s != "C", s)))
    origin = total.positions[0]
    record = {
        "schema": SCHEMA,
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "notes": notes,
        "molecule": {"name": name, "label": label, "formula": formula, "charge": geometry.charge,
                     "multiplicity": geometry.multiplicity, "n_electrons": int(geometry.nelectrons)},
        "structure": {"symbols": list(geometry.symbols), "site_labels": geometry.site_labels(),
                      "coordinates_angstrom": np.round(geometry.coords_angstrom, 10).tolist(),
                      "coordinates_bohr": np.round(geometry.coords, 10).tolist(),
                      "centre_of_mass_bohr": geometry.center_of_mass().tolist()},
        "wavefunction": wavefunction,
        "code_versions": code_versions(psi4_version),
        "aim": {method: aim_info(model, tail_window) for method, model in models.items()},
        "multipoles": {
            "convention": "Stone: real spherical multipole moments Q_lk in atomic units (e a0^l); positions in bohr",
            "components": h.labels(lmax),
            "single_centre": {"origin_bohr": origin.tolist(),
                              "origin_label": total.meta.get("origin_label", "centre of mass"),
                              "source": total.meta.get("source"), **_multipole_block(total)},
            "distributed": {method: {**_multipole_block(model), "settings": "see aim.<method>.settings",
                                     "model_file": (model_files or {}).get(method)}
                            for method, model in models.items()},
        },
    }
    return record


def write_record(record: dict, path) -> Path:
    """Write a record as JSON (written to a temporary file first, so a crash never leaves half a record)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(record, indent=1))
    tmp.replace(path)
    return path


def read_record(path) -> dict:
    """Read a record and check that it is one (schema) and that it holds the main sections."""
    record = json.loads(Path(path).read_text())
    if record.get("schema") != SCHEMA:
        raise ValueError(f"{path}: not a {SCHEMA} file (schema {record.get('schema')!r})")
    missing = [k for k in ("molecule", "structure", "wavefunction", "multipoles") if k not in record]
    if missing:
        raise ValueError(f"{path}: missing sections {missing}")
    return record


def record_geometry(record: dict) -> Geometry:
    """The molecule of a record as a Geometry (bohr)."""
    m, s = record["molecule"], record["structure"]
    return Geometry(s["symbols"], np.asarray(s["coordinates_bohr"]), m["charge"], m["multiplicity"], m["name"])


def record_models(record: dict) -> dict[str, SiteMultipoles]:
    """The multipole models of a record: {"total": single-centre model, method: distributed model, ...}."""
    def model(block, meta):
        labels = [site["label"] for site in block["sites"]]
        positions = np.array([site["position_bohr"] for site in block["sites"]])
        Q = np.array([site["Q"] for site in block["sites"]])
        return SiteMultipoles(labels, positions, Q, block["lmax"], meta)

    mp = record["multipoles"]
    out = {"total": model(mp["single_centre"], {"source": mp["single_centre"].get("source"),
                                                "origin_label": mp["single_centre"].get("origin_label")})}
    for method, block in mp["distributed"].items():
        aim = record.get("aim", {}).get(method, {})
        site_Z = [site.get("Z") for site in aim.get("sites", [])] or None
        out[method] = model(block, {"method": method, "site_Z": site_Z, "record_aim": aim})
    return out


def record_summary(record: dict) -> str:
    """A short human-readable summary of a record."""
    m, w, mp = record["molecule"], record["wavefunction"], record["multipoles"]
    dipole = np.linalg.norm(mp["single_centre"]["sites"][0]["Q"][1:4])
    lines = [f"{m['name']} ({m['formula']}, monomer {m['label']}): charge {m['charge']}, multiplicity "
             f"{m['multiplicity']}, {m['n_electrons']} electrons",
             f"  wavefunction: {w.get('functional')}/{w.get('basis')}, E = {w.get('energy_hartree')} hartree, "
             f"{w.get('n_basis_functions')} basis functions, GRAC shift "
             f"{(w.get('grac') or {}).get('shift')}",
             f"  single-centre moments about {mp['single_centre']['origin_label']}: |mu| = {dipole:.4f} e a0 "
             f"({dipole * EA0_TO_DEBYE:.3f} D)"]
    for method, aim in record.get("aim", {}).items():
        ips = ", ".join(f"{s['label']} {s['local_IP_eV']:.1f}" for s in aim["sites"] if s.get("local_IP_eV"))
        kl = aim.get("kl_divergence")
        lines.append(f"  {method}: {aim.get('iterations')} iterations, KL divergence "
                     f"{'n/a' if kl is None else f'{kl:.3e}'}; local IPs / eV: {ips}")
    return "\n".join(lines)
