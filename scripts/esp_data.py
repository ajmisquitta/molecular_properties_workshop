#!/usr/bin/env python
"""Data for Notebook 2: the exact electrostatic potential (ESP) of a molecule on a few point sets.

For each fchk file the exact ESP (nuclei + electrons, analytic integrals over the wavefunction's basis; no grid and
no multipole expansion) and the electron density are evaluated on

* ``plane``:  a square grid in the molecular plane (for an atom, the xz plane), +-6 angstrom, 0.15 angstrom spacing;
* ``iso``:    isodensity surfaces rho = 1e-2, 1e-3 and 1e-4 e/bohr^3 (marching cubes on a 0.2 angstrom cube grid),
              stored as vertices and triangular faces (keys iso_<level>_*, e.g. iso_1e-03_verts; the 1e-3 surface
              also under the plain keys iso_verts, iso_faces, iso_V);
* ``shells``: points on the surface of overlapping spheres of k x (van der Waals radius) around the atoms,
              k = 1.2 ... 8 (about three points per square angstrom, at most 800 points per shell). k = 1.4-2.0
              are the classic charge-fitting shells; the larger k follow the shape of the molecule out to where it
              looks like a point. Keys shell_<k>_points, shell_<k>_V (e.g. shell_1.4_points), shell_factors;
* ``line``:   outwards from the centroid of the nuclei through the heaviest atom, 0.3-8 angstrom beyond it
              (for an atom: along z from the nucleus);
* ``sphere``: 200 nearly uniform directions on spheres of radius 1.5-12 angstrom about the centre of mass
              (keys sphere_centre, sphere_radii, sphere_dirs, sphere_V with shape (nradii, 200)).

``--spheres-only`` and ``--shells-only`` add the spheres or the shells to an existing file without recomputing the rest.

Output: one compressed NumPy file per molecule, ``<out>/<stem>.npz`` (all coordinates in bohr, V in hartree/e,
rho in e/bohr^3). The ESP is the expensive part (about 20 ms per point for formamide/aug-cc-pVTZ).

    python scripts/esp_data.py data/precomputed/{h2o_A_s22_2,formamide_A_s22_4,ne}_avtz.fchk
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from dmtools.units import BOHR_TO_ANGSTROM  # noqa: E402

DEFAULT_OUT = ROOT / "data" / "esp"
A = 1.0 / BOHR_TO_ANGSTROM                        # one angstrom in bohr
VDW_ANGSTROM = {1: 1.20, 6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47, 10: 1.54, 16: 1.80, 17: 1.75}   # Bondi radii
SHELL_FACTORS = (1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0)
MAX_SHELL_POINTS = 800


def molecular_frame(coords):
    """Centroid and an orthonormal frame (e1, e2 in the best molecular plane, e3 normal to it)."""
    centre = coords.mean(axis=0)
    if len(coords) == 1:
        return centre, np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0])
    _, _, vt = np.linalg.svd(coords - centre)
    return centre, vt[0], vt[1], vt[2]


def fibonacci_sphere(n):
    """n nearly uniform unit vectors."""
    k = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * k / n)
    theta = np.pi * (1 + 5**0.5) * k
    return np.column_stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)])


def vdw_shell(coords, numbers, factor, density=3.0, max_points=None):
    """Points (bohr) on the outer surface of the union of spheres of radius factor x vdW around the atoms.

    density: points per square angstrom of each atom's sphere. If max_points is given and the shell would have more
    points, the density is lowered so that it has about max_points (the points stay evenly spread).
    """
    pts = _vdw_shell(coords, numbers, factor, density)
    if max_points is not None and len(pts) > max_points:
        pts = _vdw_shell(coords, numbers, factor, density * max_points / len(pts))
    return pts


def _vdw_shell(coords, numbers, factor, density):
    radii = np.array([VDW_ANGSTROM.get(int(z), 1.8) for z in numbers]) * factor * A
    pts = []
    for a, (x, r) in enumerate(zip(coords, radii)):
        n = max(20, int(density * 4 * np.pi * (r / A) ** 2))
        p = x + r * fibonacci_sphere(n)
        d = np.linalg.norm(p[:, None, :] - coords[None, :, :], axis=2)
        inside = (d < radii[None, :] - 1e-8)
        inside[:, a] = False
        pts.append(p[~inside.any(axis=1)])
    return np.vstack(pts)


def isodensity_surface(dens, level=1e-3, spacing=0.2, margin=3.5):
    """Vertices (bohr) and faces of the surface rho = level."""
    from skimage.measure import marching_cubes  # noqa: PLC0415

    X = dens.coordinates
    lo, hi = X.min(axis=0) - margin * A, X.max(axis=0) + margin * A
    h = spacing * A
    axes = [np.arange(lo[i], hi[i] + h, h) for i in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    rho = dens.density_at(grid.reshape(-1, 3)).reshape(grid.shape[:3])
    verts, faces, _, _ = marching_cubes(rho, level=level, spacing=(h, h, h))
    return verts + lo, faces


SPHERE_RADII_ANGSTROM = (1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0)


def sphere_data(dens, n=200):
    """Exact V on spheres about the centre of mass: (centre, radii in bohr, unit directions, V of shape (nr, n))."""
    from dmtools.geometry import Geometry, ATOMIC_NUMBERS  # noqa: PLC0415

    symbols = {z: s for s, z in ATOMIC_NUMBERS.items()}
    g = Geometry([symbols[int(z)] for z in dens.numbers], dens.coordinates)
    centre = g.center_of_mass()
    dirs = fibonacci_sphere(n)
    radii = np.array(SPHERE_RADII_ANGSTROM) * A
    V = np.array([dens.esp_at(centre + r * dirs) for r in radii])
    return {"sphere_centre": centre, "sphere_radii": radii, "sphere_dirs": dirs, "sphere_V": V}


def shell_data(dens, factors=SHELL_FACTORS):
    """Exact V on the vdW shells: keys shell_<k>_points (bohr), shell_<k>_V (hartree/e) and shell_factors."""
    out = {"shell_factors": np.array(factors)}
    for k in factors:
        S = vdw_shell(dens.coordinates, dens.numbers, k, max_points=MAX_SHELL_POINTS)
        out[f"shell_{k:.1f}_points"] = S
        out[f"shell_{k:.1f}_V"] = dens.esp_at(S)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fchk", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--half-width", type=float, default=6.0, help="plane half-width, angstrom")
    ap.add_argument("--step", type=float, default=0.15, help="plane spacing, angstrom")
    ap.add_argument("--spheres-only", action="store_true", help="add the sphere data to existing .npz files")
    ap.add_argument("--shells-only", action="store_true", help="add (or replace) the vdW shells in existing .npz files")
    ap.add_argument("--iso-levels", type=float, nargs="+", default=[1e-2, 1e-3, 1e-4],
                    help="isodensity levels (e/bohr^3) for the molecular surfaces")
    args = ap.parse_args(argv)

    from dmtools.horton_driver import load_density  # noqa: PLC0415

    args.out.mkdir(parents=True, exist_ok=True)
    for fchk in args.fchk:
        t0 = time.time()
        dens = load_density(fchk, preset="coarse", nrad=50)     # the grid is not used: rho and V come from the basis
        if args.spheres_only:
            path = args.out / f"{fchk.stem}.npz"
            out = dict(np.load(path))
            out.update(sphere_data(dens))
            np.savez_compressed(path, **out)
            print(f"{fchk.stem}: spheres added in {time.time() - t0:.0f} s -> {path}", flush=True)
            continue
        if args.shells_only:
            path = args.out / f"{fchk.stem}.npz"
            out = {k: v for k, v in np.load(path).items() if not k.startswith("shell_")}
            out.update(shell_data(dens))
            np.savez_compressed(path, **out)
            print(f"{fchk.stem}: shells added in {time.time() - t0:.0f} s -> {path}", flush=True)
            continue
        X, Z = dens.coordinates, dens.numbers
        centre, e1, e2, e3 = molecular_frame(X)
        out = {"numbers": Z, "coordinates": X, "centre": centre, "e1": e1, "e2": e2, "e3": e3}

        u = np.arange(-args.half_width, args.half_width + 1e-9, args.step) * A
        P = centre + u[:, None, None] * e1 + u[None, :, None] * e2
        P = P.reshape(-1, 3)
        out.update(plane_u=u, plane_points=P, plane_rho=dens.density_at(P), plane_V=dens.esp_at(P))
        print(f"{fchk.stem}: plane {len(P)} points, {time.time() - t0:.0f} s", flush=True)

        for level in args.iso_levels:
            verts, faces = isodensity_surface(dens, level=level, margin=4.5 if level < 1e-3 else 3.5)
            tag = f"iso_{level:.0e}"
            out.update({f"{tag}_verts": verts, f"{tag}_faces": faces, f"{tag}_V": dens.esp_at(verts)})
            if abs(level - 1e-3) < 1e-12:
                out.update(iso_verts=verts, iso_faces=faces, iso_V=out[f"{tag}_V"], iso_level=1e-3)
            print(f"{fchk.stem}: isodensity surface {level:.0e}: {len(verts)} vertices, {time.time() - t0:.0f} s", flush=True)
        out["iso_levels"] = np.array(args.iso_levels)

        out.update(shell_data(dens))
        print(f"{fchk.stem}: shells, {time.time() - t0:.0f} s", flush=True)

        a = int(np.argmax(Z))
        d = X[a] - centre
        d = d / np.linalg.norm(d) if np.linalg.norm(d) > 1e-6 else np.array([0.0, 0.0, 1.0])
        s = np.linspace(0.3, 8.0, 78) * A
        L = X[a] + s[:, None] * d
        out.update(line_atom=a, line_direction=d, line_s=s, line_points=L, line_V=dens.esp_at(L),
                   line_rho=dens.density_at(L))
        if len(Z) > 1:
            out.update(sphere_data(dens))
        np.savez_compressed(args.out / f"{fchk.stem}.npz", **out)
        print(f"{fchk.stem}: done in {time.time() - t0:.0f} s -> {args.out / (fchk.stem + '.npz')}", flush=True)


if __name__ == "__main__":
    main()
