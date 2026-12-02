"""A small, explicit workflow from an XYZ file to multipole and penetration models (Notebooks 7a and 7b).

The steps, and the files each one reads and writes. Everything lives in one **container directory** chosen by the user
(default ``data/workflow``), with one folder per system and, inside it, one per molecule::

    <container>/<system>/
        workflow.json                 the settings of the system (save_manifest / load_manifest)
        <label>/                      one folder per molecule ("A", "B", ...)
            input/                    everything that goes in: <name>.xyz, psi4_input.dat, horton_input.yaml
            output/                   everything that comes out: psi4_output.dat, <name>.fchk, psi4_results.json,
                                      total.json, <method>.json, <method>.mom, surface_<level>.npz
            <name>_record.json        the data record of the molecule (dmtools.records)
        sapt/                         SAPT(DFT) inputs and outputs (step 10)

The step table (file names relative to the molecule folder):

====  ==============================================  =========================================================
step  what                                            files
====  ==============================================  =========================================================
1     read the structure                              the XYZ file (angstrom)
2     write the Psi4 input                            ``psi4_input.dat`` (edit it if you like)
3     write the horton-part input                     ``horton_input.yaml`` (edit it if you like)
4     run Psi4                                        ``psi4_output.dat``, ``<name>.fchk``, ``psi4_results.json``
5     run horton-part                                 ``<method>.json`` and ``<method>.mom`` per method
6     total and distributed multipoles                ``total.json`` (from ``psi4_results.json``)
7     exact potential on isodensity surfaces          ``surface_<level>.npz``
8     errors of the multipole models there            (computed on the fly)
9     penetration model from the AIM density tails    (computed on the fly)
10    SAPT(DFT) E(1)elst of the dimer, and comparison ``../sapt/sapt_f<factor>.dat``, ``.out``, ``.json``
====  ==============================================  =========================================================

Every step reads its inputs from files written by an earlier step, so any step can be rerun on its own, its input
files can be inspected and edited, and the same functions can be called from a script for an automated workflow.

Psi4 is run as a program (``psi4 input output``), exactly as one would by hand, from an input file that this module
writes and the user may change. horton-part is run through ``dmtools.horton_driver`` from a small YAML input file
whose keys follow horton-part's own ``part-gen`` / ``part-dens`` configuration files where they overlap.

Without Psi4 (e.g. in an analysis-only environment) the stored results of ``data/precomputed`` can stand in for step
4, for the molecules that have them (:func:`use_stored_psi4_results`), and the stored SAPT(DFT) scans of
``data/reference`` for step 10 (:func:`stored_sapt_energy`).

Units: bohr and hartree inside; angstrom and kJ/mol only for display.
"""

from __future__ import annotations

import datetime as _dt
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .geometry import Geometry, dimer_psi4_string, scan_shift
from .io_formats import from_json, to_json, write_punch
from .moments import SiteMultipoles
from .references import basis_code, load_sapt, lookup_grac
from .units import BOHR_TO_ANGSTROM, HARTREE_TO_KJMOL

ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = ROOT / "data" / "workflow"            # all workflow output goes here (not committed to git)
STORED = ROOT / "data" / "precomputed"            # stored monomer results (read-only)
REFERENCE = ROOT / "data" / "reference"           # stored SAPT(DFT) scans and GRAC shifts (read-only)

__all__ = ["Monomer", "Psi4Settings", "HortonSettings", "SaptSettings", "setup_monomers", "save_manifest",
           "load_manifest", "psi4_input_text",
           "write_input", "psi4_executable", "run_psi4", "use_stored_psi4_results", "total_moments",
           "horton_input_text", "read_horton_input", "run_horton_part", "load_models", "multipole_magnitudes",
           "reference_potential_on_surfaces", "load_surfaces", "potential_errors", "dimer_shifts",
           "multipole_energies", "penetration_energies", "sapt_input_text", "run_sapt", "stored_sapt_energy",
           "directory_tree", "write_molecule_record"]


# =============================================================================
# Step 1: the monomers and their work folders
# =============================================================================

@dataclass
class Monomer:
    """One molecule of the system, with its geometry and the paths of all its workflow files."""

    label: str                       # "A", "B", ...
    geometry: Geometry               # coordinates in bohr, in the frame of the dimer
    folder: Path                     # <container>/<system>/<label>/

    @property
    def name(self) -> str:
        """The molecule's name (the XYZ file stem, e.g. h2o_A_s22_2)."""
        return self.geometry.name

    @property
    def input_dir(self) -> Path:
        """<molecule folder>/input: the files that go into the calculations."""
        return self.folder / "input"

    @property
    def output_dir(self) -> Path:
        """<molecule folder>/output: the files the calculations produce."""
        return self.folder / "output"

    def path(self, kind: str) -> Path:
        """Path of one of the workflow files.

        inputs : 'xyz', 'psi4_input', 'horton_input'
        outputs: 'psi4_output', 'fchk', 'psi4_results', 'total', or a partitioning method ('mbis', 'lisa', ...)
        record : 'record' (the data record, <name>_record.json, in the molecule folder itself)
        """
        inputs = {"xyz": f"{self.name}.xyz", "psi4_input": "psi4_input.dat", "horton_input": "horton_input.yaml"}
        outputs = {"psi4_output": "psi4_output.dat", "fchk": f"{self.name}.fchk", "psi4_results": "psi4_results.json",
                   "total": "total.json"}
        if kind in inputs:
            return self.input_dir / inputs[kind]
        if kind == "record":
            return self.folder / f"{self.name}_record.json"
        return self.output_dir / outputs.get(kind, f"{kind}.json")


def setup_monomers(system: str, xyz_files: dict, charges: dict | None = None,
                   multiplicities: dict | None = None, work_root: Path = WORK_ROOT) -> dict[str, Monomer]:
    """Read the XYZ files (step 1) and create the folders of each monomer: <work_root>/<system>/<label>/{input,output}.

    A copy of each XYZ file is kept in input/, so that the container directory holds everything it needs.

    system : a name for the whole calculation, e.g. "water_dimer" (the folder <work_root>/<system>/)
    work_root : the container directory (any folder; created if it does not exist)
    xyz_files : {label: path of the XYZ file}, e.g. {"A": ".../h2o_A_s22_2.xyz", "B": ".../h2o_B_s22_2.xyz"}.
                For a dimer, both files must be in the same frame (the dimer geometry).
    charges, multiplicities : {label: value}; default 0 and 1
    """
    charges, multiplicities = charges or {}, multiplicities or {}
    monomers = {}
    for label, xyz in xyz_files.items():
        xyz = Path(xyz).expanduser().resolve()
        geometry = Geometry.from_xyz(xyz, charges.get(label, 0), multiplicities.get(label, 1))
        monomer = Monomer(label, geometry, Path(work_root).expanduser().resolve() / system / label)
        monomer.input_dir.mkdir(parents=True, exist_ok=True)
        monomer.output_dir.mkdir(parents=True, exist_ok=True)
        copy = monomer.path("xyz")
        if copy.resolve() != xyz:
            shutil.copyfile(xyz, copy)                     # the container keeps its own copy of the structure
        monomer.geometry.meta["source"] = str(copy)
        monomers[label] = monomer
    return monomers


def save_manifest(system: str, monomers: dict[str, Monomer], psi4_settings=None, horton_settings=None,
                  work_root: Path = WORK_ROOT) -> Path:
    """Record what was run in data/workflow/<system>/workflow.json, so that Notebook 7b (or a script) can find it."""
    from dataclasses import asdict  # noqa: PLC0415

    doc = {"system": system, "created": _dt.datetime.now().isoformat(timespec="seconds"),
           "monomers": {label: {"xyz": str(m.path("xyz").relative_to(m.folder.parent)), "charge": m.geometry.charge,
                                "multiplicity": m.geometry.multiplicity, "name": m.name}
                        for label, m in monomers.items()},
           "psi4": asdict(psi4_settings) if psi4_settings is not None else None,
           "horton": asdict(horton_settings) if horton_settings is not None else None}
    path = Path(work_root) / system / "workflow.json"
    path.write_text(json.dumps(doc, indent=1, default=list))
    return path


def load_manifest(system: str, work_root: Path = WORK_ROOT) -> tuple[dict[str, Monomer], dict]:
    """The monomers of a system set up by Notebook 7a, and the whole record of workflow.json.

    The XYZ paths in workflow.json are relative to the system folder, so a container can be moved or copied.
    """
    system_dir = Path(work_root).expanduser().resolve() / system
    path = system_dir / "workflow.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run Notebook 7a (or setup_monomers + save_manifest) first")
    doc = json.loads(path.read_text())
    entries = doc["monomers"]
    monomers = setup_monomers(system, {k: system_dir / v["xyz"] for k, v in entries.items()},
                              {k: v["charge"] for k, v in entries.items()},
                              {k: v["multiplicity"] for k, v in entries.items()}, work_root)
    return monomers, doc


def write_input(path: Path, text: str, overwrite: bool = False) -> bool:
    """Write an input file, but never silently replace one the user may have edited.

    Returns True if the file was written. If it exists and differs from `text`, it is kept (and False returned)
    unless overwrite=True.
    """
    path = Path(path)
    if path.exists() and path.read_text() != text and not overwrite:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return True


# =============================================================================
# Step 2: the Psi4 input
# =============================================================================

@dataclass
class Psi4Settings:
    """Choices that go into the Psi4 input of each monomer (step 2).

    grac_shift : "compute" (two extra calculations, neutral and cation, give IP - |eps_HOMO|), "stored" (from
                 data/reference/grac_shifts.json, if the molecule and basis are there; otherwise computed), a number
                 in hartree, or None for no asymptotic correction.
    """

    functional: str = "pbe0"
    basis: str = "aug-cc-pvtz"
    memory: str = "4 GB"
    threads: int = 4
    grac_shift: object = "stored"
    options: dict = field(default_factory=lambda: {"scf_type": "df", "e_convergence": 1e-10, "d_convergence": 1e-9,
                                                    "dft_radial_points": 99, "dft_spherical_points": 590})


def _identifier(name: str) -> str:
    """A valid Python/Psi4 identifier made from a molecule name."""
    ident = re.sub(r"\W", "_", name)
    return ident if ident[:1].isalpha() else "mol_" + ident


def _grac_value(monomer: Monomer, settings: Psi4Settings):
    """The GRAC shift to write into the input: a number, or None (meaning: compute it in the input)."""
    if settings.grac_shift == "compute" or settings.grac_shift is None:
        return None
    if settings.grac_shift == "stored":
        stored = lookup_grac(REFERENCE / "grac_shifts.json", monomer.name, settings.functional, settings.basis)
        return None if stored is None else float(stored["shift"])
    return float(settings.grac_shift)


def psi4_input_text(monomer: Monomer, settings: Psi4Settings) -> str:
    """The text of a Psi4 input file for one monomer (step 2).

    The input (1) fixes the molecular frame, (2) finds the GRAC shift unless one is given, (3) runs the corrected DFT
    calculation, (4) writes the formatted checkpoint file for horton-part and (5) writes the energy, the GRAC data and
    Psi4's Cartesian multipole moments (OEProp, about the origin) to psi4_results.json.
    """
    g = monomer.geometry
    mol = _identifier(monomer.name)
    open_shell = g.multiplicity != 1
    grac = _grac_value(monomer, settings)
    use_grac = settings.grac_shift is not None and settings.functional.lower() not in ("hf", "scf")
    opts = {"basis": settings.basis, "reference": "uks" if open_shell else "rks", **settings.options}
    set_block = "\n".join(f"  {k:<22s} {v}" for k, v in opts.items())
    geometry_block = g.psi4_string().rstrip("\n")
    today = _dt.date.today().isoformat()
    if not use_grac:
        grac_lines = "grac_shift = None                    # no asymptotic correction\ngrac = {}\n"
    elif grac is not None:
        grac_lines = (f"grac_shift = {grac:.10f}        # hartree (stored value; set to None to compute it)\n"
                      "grac = {\"shift\": grac_shift, \"source\": \"given in the input\"}\n")
    else:
        grac_lines = f'''grac_shift = None                    # None: compute it below; or a number in hartree
grac = {{}}
if grac_shift is None:
    # shift = IP - |eps_HOMO|, both from the uncorrected functional (Notebook 1, Section 3)
    e_neutral, wfn_neutral = energy(functional, molecule={mol}, return_wfn=True)
    eps_homo = float(wfn_neutral.epsilon_a().np[wfn_neutral.nalpha() - 1])
    cation = {mol}.clone()
    cation.set_molecular_charge({g.charge + 1})
    cation.set_multiplicity({2 if g.multiplicity == 1 else g.multiplicity - 1})
    set_options({{"reference": "uks"}})
    e_cation = energy(functional, molecule=cation)
    set_options({{"reference": "{opts['reference']}"}})
    ionisation_energy = e_cation - e_neutral
    grac_shift = ionisation_energy + eps_homo
    grac = {{"IP": ionisation_energy, "eps_HOMO": eps_homo, "E_neutral": e_neutral, "E_cation": e_cation,
            "shift": grac_shift, "source": "computed in this input"}}
'''
    return f'''# Psi4 input for {monomer.name} (monomer {monomer.label}), written by dmtools.workflow on {today}.
#
# You may edit this file before it is run: the workflow runs whatever is in it. Keep
#   * the molecule block in bohr with symmetry c1, no_com and no_reorient: Psi4, horton-part and dmtools
#     must share one Cartesian frame;
#   * the last section, which writes {monomer.path("fchk").name} and psi4_results.json for the next steps.
# It is run in the output folder of the molecule, so that everything it writes lands there. By hand:
#   cd {monomer.label}/output;  psi4 -n {settings.threads} ../input/psi4_input.dat psi4_output.dat

memory {settings.memory}

molecule {mol} {{
{geometry_block}
}}

set {{
{set_block}
}}

functional = "{settings.functional}"

# ---- 1. The GRAC asymptotic correction --------------------------------------------------------------
{grac_lines}
# ---- 2. The density: DFT with the asymptotic correction ------------------------------------------------
if grac_shift is not None:
    set_options({{"dft_grac_shift": grac_shift}})
e_total, wfn = energy(functional, molecule={mol}, return_wfn=True)

# ---- 3. Files for the next steps ------------------------------------------------------------------------
fchk(wfn, "{monomer.path("fchk").name}")                  # the density, read by horton-part
oeprop(wfn, "MULTIPOLE(4)", title="WORKFLOW")             # Cartesian moments about (0, 0, 0), nuclei included

import json
import numpy as np
import psi4
cartesian = {{}}
for rank, tensor_name in ((1, "DIPOLE"), (2, "QUADRUPOLE"), (3, "OCTUPOLE"), (4, "HEXADECAPOLE")):
    cartesian[str(rank)] = np.asarray(wfn.variable("WORKFLOW " + tensor_name)).reshape(-1).tolist()
nuclear_charge = sum({mol}.Z(i) for i in range({mol}.natom()))
results = {{"molecule": "{monomer.name}", "functional": functional, "basis": "{settings.basis}",
           "energy": e_total, "grac": grac,
           "net_charge": nuclear_charge - (wfn.nalpha() + wfn.nbeta()),
           "cartesian_moments_about_origin": cartesian,
           "psi4_version": psi4.__version__}}
with open("psi4_results.json", "w") as handle:
    json.dump(results, handle, indent=1)
'''


# =============================================================================
# Step 4: running Psi4 (or using stored results)
# =============================================================================

def psi4_executable() -> str | None:
    """Path of the psi4 program: next to the running Python (a conda environment), or on the PATH; None if absent."""
    beside = Path(sys.executable).with_name("psi4")
    if beside.exists():
        return str(beside)
    return shutil.which("psi4")


def run_psi4(input_file: Path, output_file: Path | None = None, threads: int = 4, timeout: float | None = None):
    """Run `psi4 -n threads input output` in the folder of the output file (the files Psi4 writes, such as the fchk
    file, land there). Raises RuntimeError with the end of the output file if Psi4 fails. Returns the elapsed time
    in seconds."""
    exe = psi4_executable()
    if exe is None:
        raise RuntimeError("the psi4 program was not found; use use_stored_psi4_results(...) or install Psi4")
    input_file = Path(input_file).resolve()
    output_file = Path(output_file).resolve() if output_file else input_file.with_suffix(".out")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    start = _dt.datetime.now()
    proc = subprocess.run([exe, "-n", str(threads), str(input_file), str(output_file)], cwd=output_file.parent,
                          capture_output=True, text=True, timeout=timeout)
    elapsed = (_dt.datetime.now() - start).total_seconds()
    if proc.returncode != 0:
        tail = output_file.read_text().splitlines()[-30:] if output_file.exists() else []
        raise RuntimeError(f"Psi4 failed (exit code {proc.returncode}).\n{proc.stderr[-2000:]}\n" + "\n".join(tail))
    return elapsed


def use_stored_psi4_results(monomer: Monomer, basis: str) -> bool:
    """Stand-in for step 4 when Psi4 is not available: copy the stored fchk file and Psi4 moments of this molecule.

    Works for the molecules in data/precomputed (the S22 water and formamide monomers, neon). Writes the fchk file,
    total.json and a psi4_results.json that records where the data came from. Returns False if nothing is stored.
    """
    tag = f"{monomer.name}_{basis_code(basis)}"
    fchk, total = STORED / f"{tag}.fchk", STORED / f"{tag}_total.json"
    if not (fchk.exists() and total.exists()):
        return False
    shutil.copyfile(fchk, monomer.path("fchk"))
    shutil.copyfile(total, monomer.path("total"))
    model = from_json(total)
    grac = lookup_grac(REFERENCE / "grac_shifts.json", monomer.name, model.meta.get("functional", "pbe0"), basis)
    results = {"molecule": monomer.name, "functional": model.meta.get("functional"), "basis": basis,
               "energy": model.meta.get("energy"), "grac": grac or {}, "source": f"stored: data/precomputed/{tag}*"}
    monomer.path("psi4_results").write_text(json.dumps(results, indent=1))
    return True


def total_moments(monomer: Monomer, lmax: int = 4) -> SiteMultipoles:
    """The single-centre (total) moments about the centre of mass, from psi4_results.json (step 6).

    Psi4's Cartesian moments about (0, 0, 0) are converted to Stone's spherical moments and moved to the centre of
    mass exactly (dmtools.psi4_driver). The result is also written to total.json. If total.json exists and
    psi4_results.json holds no moments (stored data), total.json is read instead.
    """
    from .psi4_driver import raw_from_oeprop_arrays, total_moments_from_raw  # noqa: PLC0415  (no Psi4 needed)

    results = json.loads(monomer.path("psi4_results").read_text())
    if "cartesian_moments_about_origin" not in results:
        return from_json(monomer.path("total"))
    arrays = {int(rank): values for rank, values in results["cartesian_moments_about_origin"].items()}
    raw = raw_from_oeprop_arrays({l: v for l, v in arrays.items() if l <= lmax}, results["net_charge"])
    meta = {"source": "psi4 oeprop (workflow)", "origin_label": "COM", "molecule": monomer.name,
            "functional": results.get("functional"), "basis": results.get("basis"),
            "grac_shift": (results.get("grac") or {}).get("shift"), "energy": results.get("energy"),
            "psi4_version": results.get("psi4_version")}
    model = total_moments_from_raw(raw, monomer.geometry.center_of_mass(), lmax, meta)
    to_json(model, monomer.path("total"))
    return model


# =============================================================================
# Steps 3 and 5: the horton-part input, and running it
# =============================================================================

@dataclass
class HortonSettings:
    """Choices that go into the horton-part input of each monomer (step 3)."""

    methods: tuple = ("mbis", "lisa")    # any of mbis, lisa, isa, gisa (and becke, as a counter-example)
    preset: str = "fine"                 # angular grid: coarse, medium, fine, veryfine, ultrafine, insane
    nrad: int = 150                      # radial points per atom
    lmax: int = 4                        # highest rank of the atomic multipoles
    threshold: float = 1e-8              # convergence of the pro-atoms
    maxiter: int = 1000
    lisa_basis: str = "set2"             # pro-atom basis of L-ISA: set2 (data/lisa_bases), or gauss / slater


def horton_input_text(monomer: Monomer, settings: HortonSettings) -> str:
    """The text of the YAML input that step 5 reads (comments explain every key)."""
    methods = ", ".join(settings.methods)
    return f"""# horton-part input for {monomer.name} (monomer {monomer.label}), written by dmtools.workflow.
# You may edit this file before step 5; the workflow reads whatever is here. The keys follow horton-part's own
# part-gen / part-dens configuration files where they overlap (nrad, type, lmax, threshold, maxiter, basis_func).

fchk: output/{monomer.path("fchk").name}      # the density from Psi4 (step 4), relative to the molecule folder

grid:                         # molecular integration grid (qc-grid): Becke-partitioned atomic grids
  preset: {settings.preset}  # angular grid: coarse, medium, fine, veryfine, ultrafine, insane
  nrad: {settings.nrad}                   # radial points per atom

methods: [{methods}]       # one partitioning per entry: mbis, lisa, isa, gisa (becke: geometric, for comparison)
lmax: {settings.lmax}                       # highest rank of the atomic multipoles (Stone's real spherical moments)
threshold: {settings.threshold:.1e}          # convergence threshold of the iterative (stockholder) methods
maxiter: {settings.maxiter}

lisa:                         # extra settings for L-ISA only
  basis_func: {settings.lisa_basis}           # pro-atom basis: set2 (data/lisa_bases/set2.json), gauss or slater
  solver: sc                  # self-consistent solver
"""


def read_horton_input(monomer: Monomer) -> dict:
    """The horton-part input of a monomer as a dictionary."""
    import yaml  # noqa: PLC0415  (installed with horton-part)

    return yaml.safe_load(monomer.path("horton_input").read_text())


def run_horton_part(monomer: Monomer, verbose: bool = False) -> dict[str, SiteMultipoles]:
    """Step 5: partition the density as horton_input.yaml says; write <method>.json and <method>.mom.

    Returns {method: distributed model}. The grid is built once and shared by all the methods.
    """
    from . import horton_driver as hd  # noqa: PLC0415

    settings = read_horton_input(monomer)
    fchk = monomer.folder / settings["fchk"]
    density = hd.load_density(fchk, preset=settings["grid"]["preset"], nrad=int(settings["grid"]["nrad"]))
    models = {}
    for method in settings["methods"]:
        extra = {}
        if method == "lisa":
            lisa = settings.get("lisa", {}) or {}
            basis = str(lisa.get("basis_func", "set2"))
            local = ROOT / "data" / "lisa_bases" / f"{basis}.json"
            extra = {"basis_func": str(local) if local.exists() else basis, "solver": lisa.get("solver", "sc")}
        model, part = hd.partition(density, method, lmax=int(settings["lmax"]),
                                   threshold=float(settings["threshold"]), maxiter=int(settings["maxiter"]),
                                   verbose=verbose, **extra)
        model.meta.update({"molecule": monomer.name, "workflow_input": settings,
                           "kl_divergence": _final_entropy(part), "maxiter": int(settings["maxiter"])})
        to_json(model, monomer.path(method))
        write_punch(model, monomer.path(method).with_suffix(".mom"), title=f"{monomer.name} {method.upper()}")
        models[method] = model
        if verbose:
            print(f"{monomer.name}: {method} done in {model.meta['time_s']:.1f} s")
    return models


def _final_entropy(part):
    """The Kullback-Leibler divergence of the AIM densities from the pro-atoms at convergence (None if not kept)."""
    try:
        return float(np.asarray(part.cache["history_entropies"])[-1])
    except Exception:  # noqa: BLE001  (Becke and some methods keep no history)
        return None


def load_models(monomer: Monomer, methods=None) -> dict[str, SiteMultipoles]:
    """The models of one monomer that steps 4-6 wrote: {"total": ..., "mbis": ..., ...} (those that exist)."""
    out = {}
    if monomer.path("total").exists():
        out["total"] = from_json(monomer.path("total"))
    names = methods if methods is not None else ("mbis", "lisa", "isa", "gisa", "becke")
    for method in names:
        if monomer.path(method).exists():
            out[method] = from_json(monomer.path(method))
    return out


def multipole_magnitudes(model: SiteMultipoles, lmax: int | None = None) -> np.ndarray:
    """|Q_l| = sqrt(sum_k Q_lk^2) of every site and rank: array (sites, lmax + 1), in e a0^l (rotation invariant)."""
    from .moments import rank_magnitudes  # noqa: PLC0415

    return rank_magnitudes(model.Q, lmax if lmax is not None else model.lmax)


# =============================================================================
# The data record of a molecule (after step 6)
# =============================================================================

def write_molecule_record(monomer: Monomer, methods=None, tail_window=(1e-3, 1e-5), notes: str = "") -> Path:
    """Collect the results of steps 1-6 of one molecule into its data record, <name>_record.json (dmtools.records).

    Reads psi4_results.json, the fchk file, total.json and the <method>.json files of the output folder.
    Returns the path of the record.
    """
    from . import records  # noqa: PLC0415

    results = json.loads(monomer.path("psi4_results").read_text())
    stored_total = from_json(monomer.path("total")) if monomer.path("total").exists() else None
    total = stored_total if stored_total is not None else total_moments(monomer)
    psi4_version = results.get("psi4_version") or total.meta.get("psi4_version")
    models = {m: model for m, model in load_models(monomer, methods).items() if m != "total"}
    relative = {m: str(monomer.path(m).relative_to(monomer.folder)) for m in models}
    wavefunction = records.wavefunction_info(monomer.path("fchk"), results,
                                             str(monomer.path("fchk").relative_to(monomer.folder)))
    record = records.build_record(monomer.name, monomer.label, monomer.geometry, wavefunction, total, models,
                                  psi4_version, tail_window, relative, notes)
    return records.write_record(record, monomer.path("record"))


# =============================================================================
# Steps 7 and 8: the exact potential on isodensity surfaces, and the errors of the models
# =============================================================================

def reference_potential_on_surfaces(monomer: Monomer, levels=(1e-3,), spacing: float = 0.25,
                                    max_points: int | None = 3000, seed: int = 0) -> dict:
    """Step 7: the exact electrostatic potential on isodensity surfaces rho = level, written to surface_<level>.npz.

    The surface is made by marching cubes on a cube grid (spacing in angstrom); the exact potential (nuclei +
    electrons, analytic integrals over the basis set, no multipole expansion) is evaluated at its vertices. This
    costs a few ms per point for small molecules, so at most `max_points` vertices (chosen at random) get a
    potential; the others are kept for drawing. Returns {level: dict with verts, faces, points, V (hartree/e)}.
    """
    from . import horton_driver as hd  # noqa: PLC0415
    from .surfaces import isodensity_surface  # noqa: PLC0415

    density = hd.load_density(monomer.path("fchk"), preset="coarse", nrad=50)     # the grid is not used here
    rng = np.random.default_rng(seed)
    out = {}
    for level in levels:
        verts, faces = isodensity_surface(density, level, spacing=spacing, margin=4.5 if level < 1e-3 else 3.5)
        index = np.arange(len(verts))
        if max_points is not None and len(verts) > max_points:
            index = np.sort(rng.choice(len(verts), max_points, replace=False))
        V = density.esp_at(verts[index])
        data = {"level": level, "verts": verts, "faces": faces, "index": index, "points": verts[index], "V": V}
        np.savez_compressed(monomer.output_dir / f"surface_{level:.0e}.npz", **data)
        out[level] = data
    return out


def load_surfaces(monomer: Monomer) -> dict:
    """The surfaces written by step 7: {level: dict with verts, faces, index, points, V}."""
    out = {}
    for path in sorted(monomer.output_dir.glob("surface_*.npz")):
        data = dict(np.load(path))
        out[float(data["level"])] = data
    return out


def potential_errors(model: SiteMultipoles, points, V_exact) -> np.ndarray:
    """Step 8: Delta V_L = V_L(model) - V_exact at the points, for L = 0 ... lmax, in kJ/mol/e.

    V_L is the potential of the model summed up to rank L on every site. Shape (number of points, lmax + 1).
    """
    from .potential import multipole_potential  # noqa: PLC0415

    V_L = np.cumsum(multipole_potential(model, points, by_rank=True), axis=1)
    return (V_L - np.asarray(V_exact)[:, None]) * HARTREE_TO_KJMOL


# =============================================================================
# Step 10: dimer energies
# =============================================================================

def dimer_shifts(A: Geometry, B: Geometry, factors=(1.0,), mode: str = "contact") -> dict[float, np.ndarray]:
    """Rigid translations of B (bohr) that scale the dimer: {factor: shift}. Factor 1 is the input geometry.

    mode "contact" follows the S22x5 convention (the closest intermolecular contact is scaled by the factor);
    "com" scales the distance between the centres of mass (dmtools.geometry.scan_shift).
    """
    return {float(f): np.asarray(scan_shift(A, B, f, mode)[0]) for f in factors}


def multipole_energies(model_A: SiteMultipoles, model_B: SiteMultipoles, shifts: dict, lmax: int = 4) -> dict:
    """Multipole interaction energy U_L (kJ/mol) for L = 0 ... lmax at every factor: {factor: array}.

    U_L keeps every term with l_A <= L and l_B <= L (rank L on every site); B is moved rigidly by the shift.
    """
    from .interaction import interaction_energy  # noqa: PLC0415

    return {f: np.array([interaction_energy(model_A, model_B.translate(s), lmax=L) for L in range(lmax + 1)])
            * HARTREE_TO_KJMOL for f, s in shifts.items()}


def penetration_energies(atoms_A, model_A: SiteMultipoles, atoms_B, model_B: SiteMultipoles, shifts: dict) -> dict:
    """Penetration energy (kJ/mol) of two sets of spherical atoms at every factor: {factor: E_pen}."""
    from .penetration import penetration_energy  # noqa: PLC0415

    return {f: penetration_energy(atoms_A, model_A.positions, atoms_B, model_B.translate(s).positions)
            * HARTREE_TO_KJMOL for f, s in shifts.items()}


@dataclass
class SaptSettings:
    """Choices for the SAPT(DFT) calculation of E(1)elst (step 10)."""

    functional: str = "pbe0"
    basis: str = "aug-cc-pvtz"
    memory: str = "8 GB"
    threads: int = 4
    options: dict = field(default_factory=lambda: {"scf_type": "df"})


def sapt_input_text(A: Geometry, B: Geometry, grac_A: float, grac_B: float, settings: SaptSettings,
                    factor: float, results_file: str) -> str:
    """The text of a Psi4 SAPT(DFT) input for the dimer A + B (B already moved to the wanted geometry).

    The GRAC shifts of the monomers are those of step 4 (SAPT(DFT) needs the asymptotically corrected monomers).
    The input writes E(1)elst and the other SAPT components to `results_file`.
    """
    opts = {"basis": settings.basis, "sapt_dft_functional": settings.functional,
            "sapt_dft_grac_shift_a": f"{grac_A:.10f}", "sapt_dft_grac_shift_b": f"{grac_B:.10f}", **settings.options}
    set_block = "\n".join(f"  {k:<24s} {v}" for k, v in opts.items())
    geometry_block = dimer_psi4_string(A, B).rstrip("\n")
    return f'''# Psi4 SAPT(DFT) input for {A.name} + {B.name} at factor {factor:g}, written by dmtools.workflow.
# You may edit it; keep the dimer frame (bohr, symmetry c1, no_com, no_reorient) and the last section.

memory {settings.memory}

molecule dimer {{
{geometry_block}
}}

set {{
{set_block}
}}

energy("sapt(dft)", molecule=dimer)

import json
import psi4
names = {{"elst1": "SAPT ELST ENERGY", "exch": "SAPT EXCH ENERGY", "ind": "SAPT IND ENERGY",
         "disp": "SAPT DISP ENERGY", "total": "SAPT TOTAL ENERGY"}}
results = {{"factor": {factor}, "components_hartree": {{k: variable(v) for k, v in names.items() if has_variable(v)}},
           "psi4_version": psi4.__version__}}
with open("{results_file}", "w") as handle:
    json.dump(results, handle, indent=1)
'''


def run_sapt(folder: Path, A: Geometry, B: Geometry, shifts: dict, grac_A: float, grac_B: float,
             settings: SaptSettings, overwrite_inputs: bool = False) -> dict:
    """Step 10: write (unless edited) and run one SAPT(DFT) input per factor; returns {factor: E(1)elst in kJ/mol}.

    Points whose results file already exists are not recomputed.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for f, s in shifts.items():
        stem = f"sapt_f{f:.3f}"
        results = folder / f"{stem}.json"
        if not results.exists():
            text = sapt_input_text(A, B.translate(s), grac_A, grac_B, settings, f, results.name)
            write_input(folder / f"{stem}.dat", text, overwrite=overwrite_inputs)
            run_psi4(folder / f"{stem}.dat", folder / f"{stem}.out", threads=settings.threads)
        out[f] = json.loads(results.read_text())["components_hartree"]["elst1"] * HARTREE_TO_KJMOL
    return out


def stored_sapt_energy(A: Geometry, B: Geometry, shifts: dict, basis: str) -> dict:
    """Stand-in for step 10 without Psi4: E(1)elst (kJ/mol) from a stored SAPT(DFT) scan of the same dimer.

    A stored scan is used only if it was made from the same two XYZ files (by name), in the same basis, and has a
    point with the same translation of B (to 1e-6 bohr). Returns {factor: E(1)elst} for the factors found.
    """
    code = basis_code(basis)
    out = {}
    for path in sorted(REFERENCE.glob(f"sapt_*_{code}.json")):
        scan = load_sapt(path)
        xyz = scan["meta"].get("monomer_xyz", {})
        if Path(xyz.get("A", "")).stem != A.name or Path(xyz.get("B", "")).stem != B.name:
            continue
        for f, s in shifts.items():
            match = np.where(np.linalg.norm(scan["shift_bohr"] - s, axis=1) < 1e-6)[0]
            if len(match):
                out[f] = float(scan["elst1"][match[0]]) * HARTREE_TO_KJMOL
    return out


def directory_tree(path: Path, max_files: int = 12) -> str:
    """A plain-text tree of a folder (like the `tree` command), for showing the container directory."""
    path = Path(path)
    lines = [f"{path.name}/"]

    def walk(folder, prefix):
        entries = sorted(folder.iterdir(), key=lambda p: (p.is_file(), p.name))
        for i, entry in enumerate(entries[:max_files]):
            last = i == len(entries[:max_files]) - 1 and len(entries) <= max_files
            lines.append(prefix + ("└── " if last else "├── ") + entry.name + ("/" if entry.is_dir() else ""))
            if entry.is_dir():
                walk(entry, prefix + ("    " if last else "│   "))
        if len(entries) > max_files:
            lines.append(prefix + f"└── ... ({len(entries) - max_files} more)")

    walk(path, "")
    return "\n".join(lines)


def angstrom(x):
    """bohr -> angstrom (for display)."""
    return np.asarray(x) * BOHR_TO_ANGSTROM
