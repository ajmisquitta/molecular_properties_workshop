"""Surfaces around a molecule on which potentials are compared (Notebooks 2 and 7b).

* isodensity surfaces rho = level, by marching cubes on a cube grid (scikit-image);
* van der Waals shells: the outer surface of the union of spheres of k x (Bondi radius) about the atoms.

All coordinates in bohr.
"""

from __future__ import annotations

import numpy as np

from .units import BOHR_TO_ANGSTROM

ANGSTROM = 1.0 / BOHR_TO_ANGSTROM                 # one angstrom in bohr
VDW_ANGSTROM = {1: 1.20, 6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47, 10: 1.54, 16: 1.80, 17: 1.75}   # Bondi radii

__all__ = ["isodensity_surface", "fibonacci_sphere", "vdw_shell", "VDW_ANGSTROM"]


def isodensity_surface(density, level: float = 1e-3, spacing: float = 0.2, margin: float = 3.5):
    """Vertices (bohr) and triangular faces of the surface rho = level.

    density : any object with `.coordinates` (nuclei, bohr) and `.density_at(points)` (e.g.
              dmtools.horton_driver.DensityOnGrid)
    spacing : cube-grid spacing in angstrom (0.2 gives a smooth surface; larger is faster)
    margin  : how far (angstrom) the cube extends beyond the nuclei; must enclose the surface
              (3.5 is enough for 1e-3, use about 4.5 for 1e-4)
    """
    from skimage.measure import marching_cubes  # noqa: PLC0415

    X = density.coordinates
    lo, hi = X.min(axis=0) - margin * ANGSTROM, X.max(axis=0) + margin * ANGSTROM
    h = spacing * ANGSTROM
    axes = [np.arange(lo[i], hi[i] + h, h) for i in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    rho = density.density_at(grid.reshape(-1, 3)).reshape(grid.shape[:3])
    verts, faces, _, _ = marching_cubes(rho, level=level, spacing=(h, h, h))
    return verts + lo, faces


def fibonacci_sphere(n: int) -> np.ndarray:
    """n nearly uniform unit vectors (a Fibonacci spiral)."""
    k = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * k / n)
    theta = np.pi * (1 + 5**0.5) * k
    return np.column_stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)])


def vdw_shell(coords, numbers, factor: float, density: float = 3.0, max_points: int | None = None) -> np.ndarray:
    """Points (bohr) on the outer surface of the union of spheres of radius factor x vdW radius around the atoms.

    density: points per square angstrom of each atom's sphere. If max_points is given and the shell would have more
    points, the density is lowered so that it has about max_points (the points stay evenly spread).
    """
    pts = _vdw_shell(coords, numbers, factor, density)
    if max_points is not None and len(pts) > max_points:
        pts = _vdw_shell(coords, numbers, factor, density * max_points / len(pts))
    return pts


def _vdw_shell(coords, numbers, factor, density):
    coords = np.asarray(coords, dtype=float)
    radii = np.array([VDW_ANGSTROM.get(int(z), 1.8) for z in numbers]) * factor * ANGSTROM
    pts = []
    for a, (x, r) in enumerate(zip(coords, radii)):
        n = max(20, int(density * 4 * np.pi * (r / ANGSTROM) ** 2))
        p = x + r * fibonacci_sphere(n)
        d = np.linalg.norm(p[:, None, :] - coords[None, :, :], axis=2)
        inside = (d < radii[None, :] - 1e-8)
        inside[:, a] = False
        pts.append(p[~inside.any(axis=1)])
    return np.vstack(pts)
