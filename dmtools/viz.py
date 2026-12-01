"""Pictures of molecules, and of properties on molecular surfaces, for the notebooks.

* :func:`show_structure` draws one or more molecules (a monomer, a dimer, any cluster) from XYZ files or
  :class:`~dmtools.geometry.Geometry` objects with py3Dmol: an interactive ball-and-stick view in Jupyter, JupyterLab
  and VS Code. Each fragment can get its own colour.
* :func:`plotly_surface_figure` draws values on a triangulated surface (e.g. the electrostatic potential on an
  isodensity surface) with the atoms, using plotly (interactive, no extra installation).
* :func:`mayavi_surface_image` draws the same with mayavi (VTK) off screen and returns an RGB image; mayavi is
  optional and not part of the standard environment.

Coordinates are in bohr unless a name says otherwise; pictures are drawn in ångström.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .geometry import ATOMIC_NUMBERS, Geometry
from .units import BOHR_TO_ANGSTROM

SYMBOLS = {z: s for s, z in ATOMIC_NUMBERS.items()}
# CPK-like colours and covalent radii (angstrom) for the elements of the tutorial; others fall back to grey / 0.8
CPK = {"H": "#f0f0f0", "C": "#404040", "N": "#3050f8", "O": "#ff0d0d", "F": "#90e050", "Ne": "#b3e3f5",
       "S": "#ffff30", "Cl": "#1ff01f", "P": "#ff8000", "Ar": "#80d1e3", "He": "#d9ffff", "Li": "#cc80ff"}
COVALENT = {"H": 0.31, "He": 0.28, "Li": 1.28, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57, "Ne": 0.58,
            "P": 1.07, "S": 1.05, "Cl": 1.02, "Ar": 1.06}
FRAGMENT_CARBON = ["greenCarbon", "cyanCarbon", "magentaCarbon", "yellowCarbon", "whiteCarbon", "orangeCarbon"]


def _geometries(items) -> list[Geometry]:
    out = []
    for it in items:
        if isinstance(it, (list, tuple)):
            out += _geometries(it)
        elif isinstance(it, Geometry):
            out.append(it)
        else:
            out.append(Geometry.from_xyz(Path(it)))
    return out


def geometry_from_arrays(numbers, coords_bohr, name: str = "molecule") -> Geometry:
    """A Geometry from atomic numbers and coordinates in bohr (e.g. from an fchk or an .npz file)."""
    return Geometry([SYMBOLS[int(z)] for z in numbers], np.asarray(coords_bohr, dtype=float), name=name)


def bonds(symbols, coords_angstrom, tol: float = 1.2) -> list[tuple[int, int]]:
    """Pairs of atoms closer than tol x (sum of covalent radii)."""
    c = np.asarray(coords_angstrom)
    pairs = []
    for i in range(len(symbols)):
        for j in range(i + 1, len(symbols)):
            rij = np.linalg.norm(c[i] - c[j])
            if rij < tol * (COVALENT.get(symbols[i], 0.8) + COVALENT.get(symbols[j], 0.8)):
                pairs.append((i, j))
    return pairs


def show_structure(*items, labels: bool = False, fragment_colors: bool = True, width: int = 480, height: int = 360,
                   style: str = "ball-and-stick", background: str = "white"):
    """Interactive 3D view of one or more molecules with py3Dmol.

    items: XYZ paths and/or Geometry objects (or lists of them); each is drawn as a separate fragment, so a dimer
    can be shown as `show_structure(geom_A, geom_B)`. labels: write the GDMA-style site label (O1, H1, ...) on
    each atom. fragment_colors: give the carbons of each fragment a different colour. style: "ball-and-stick",
    "stick" or "sphere". Returns the py3Dmol view (it displays itself as the last value in a cell).
    """
    import py3Dmol  # noqa: PLC0415

    geoms = _geometries(items)
    view = py3Dmol.view(width=width, height=height)
    for k, g in enumerate(geoms):
        xyz = f"{g.natom}\n{g.name}\n" + "\n".join(
            f"{s} {x:.6f} {y:.6f} {z:.6f}" for s, (x, y, z) in zip(g.symbols, g.coords_angstrom))
        view.addModel(xyz, "xyz")
        scheme = FRAGMENT_CARBON[k % len(FRAGMENT_CARBON)] if fragment_colors and len(geoms) > 1 else "default"
        if style == "stick":
            st = {"stick": {"radius": 0.15, "colorscheme": scheme}}
        elif style == "sphere":
            st = {"sphere": {"scale": 0.8, "colorscheme": scheme}}
        else:
            st = {"stick": {"radius": 0.12, "colorscheme": scheme}, "sphere": {"scale": 0.25, "colorscheme": scheme}}
        view.setStyle({"model": k}, st)
        if labels:
            for lab, (x, y, z) in zip(g.site_labels(), g.coords_angstrom):
                view.addLabel(lab, {"position": {"x": x, "y": y, "z": z}, "fontSize": 11, "fontColor": "black",
                                    "backgroundOpacity": 0.0, "inFront": True})
    view.setBackgroundColor(background)
    view.zoomTo()
    return view


def plotly_molecule_traces(geom: Geometry, size: float = 12.0):
    """plotly Scatter3d traces for the atoms (CPK colours) and bonds of a molecule, in angstrom."""
    import plotly.graph_objects as go  # noqa: PLC0415

    c = geom.coords_angstrom
    traces = []
    for i, j in bonds(geom.symbols, c):
        traces.append(go.Scatter3d(x=c[[i, j], 0], y=c[[i, j], 1], z=c[[i, j], 2], mode="lines",
                                   line=dict(color="#555555", width=6), hoverinfo="skip", showlegend=False))
    traces.append(go.Scatter3d(x=c[:, 0], y=c[:, 1], z=c[:, 2], mode="markers", text=geom.site_labels(),
                               hoverinfo="text", showlegend=False,
                               marker=dict(size=[size * (0.7 if s == "H" else 1.0) for s in geom.symbols],
                                           color=[CPK.get(s, "#a0a0a0") for s in geom.symbols],
                                           line=dict(color="black", width=1))))
    return traces


def plotly_surface_figure(verts_bohr, faces, panels, geom: Geometry | None = None, height: int = 420,
                          opacity: float = 0.7):
    """Values on a triangulated surface, one 3D panel per entry of `panels`, with the atoms drawn inside.

    panels: list of dicts with keys "values" (one per vertex), "title", and optionally "cmin", "cmax",
    "colorscale" (default "RdBu_r") and "unit". The surface is semi-transparent (`opacity`) so that the molecule
    drawn inside it (`geom`) can be seen. Each panel can be rotated and zoomed separately.
    """
    import plotly.graph_objects as go  # noqa: PLC0415
    from plotly.subplots import make_subplots  # noqa: PLC0415

    v = np.asarray(verts_bohr) * BOHR_TO_ANGSTROM
    f = np.asarray(faces)
    n = len(panels)
    fig = make_subplots(rows=1, cols=n, specs=[[{"type": "scene"}] * n],
                        subplot_titles=[p["title"] for p in panels], horizontal_spacing=0.02)
    for k, p in enumerate(panels):
        vals = np.asarray(p["values"])
        cmax = p.get("cmax", float(np.abs(vals).max()))
        cmin = p.get("cmin", -cmax)
        fig.add_trace(go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2], intensity=vals,
                                colorscale=p.get("colorscale", "RdBu_r"), cmin=cmin, cmax=cmax, opacity=opacity,
                                lighting=dict(ambient=0.7, diffuse=0.5, specular=0.1),
                                colorbar=dict(title=p.get("unit", ""), x=(k + 1) / n - 0.02, len=0.75, thickness=12),
                                hovertemplate="%{intensity:.1f}<extra></extra>"), row=1, col=k + 1)
        if geom is not None:
            for t in plotly_molecule_traces(geom):
                fig.add_trace(t, row=1, col=k + 1)
    fig.update_scenes(xaxis_visible=False, yaxis_visible=False, zaxis_visible=False, aspectmode="data")
    fig.update_layout(height=height, width=330 * n + 60, margin=dict(l=0, r=0, t=40, b=0))
    return fig


def mayavi_surface_image(verts_bohr, faces, values, vmin, vmax, geom: Geometry | None = None,
                         size=(420, 380), view=None, colormap: str = "RdBu", reverse: bool = True,
                         opacity: float = 0.6):
    """Render values on a surface with mayavi off screen and return the image as an (h, w, 3) array.

    Needs mayavi and VTK (optional; e.g. `conda install -c conda-forge mayavi` or `pip install mayavi vtk`).
    view: (azimuth, elevation, distance) for mlab.view. The atoms are drawn as spheres and the bonds as tubes,
    inside a semi-transparent surface (`opacity`).
    """
    import os  # noqa: PLC0415

    os.environ.setdefault("ETS_TOOLKIT", "null")
    from mayavi import mlab  # noqa: PLC0415

    mlab.options.offscreen = True
    v = np.asarray(verts_bohr) * BOHR_TO_ANGSTROM
    fig = mlab.figure(size=size, bgcolor=(1, 1, 1))
    mesh = mlab.triangular_mesh(v[:, 0], v[:, 1], v[:, 2], np.asarray(faces), scalars=np.asarray(values),
                                colormap=colormap, vmin=vmin, vmax=vmax, figure=fig)
    mesh.module_manager.scalar_lut_manager.reverse_lut = reverse
    mesh.actor.property.opacity = opacity                 # see the molecule inside
    if geom is not None:
        c = geom.coords_angstrom
        for s, x in zip(geom.symbols, c):
            col = tuple(int(CPK.get(s, "#a0a0a0")[k:k + 2], 16) / 255 for k in (1, 3, 5))
            mlab.points3d(*x, scale_factor=0.5 if s == "H" else 0.7, color=col, resolution=20, figure=fig)
        for i, j in bonds(geom.symbols, c):
            mlab.plot3d(c[[i, j], 0], c[[i, j], 1], c[[i, j], 2], tube_radius=0.08, color=(0.4, 0.4, 0.4), figure=fig)
    if view is not None:
        mlab.view(*view, figure=fig)
    img = mlab.screenshot(figure=fig, mode="rgb", antialiased=True)
    mlab.close(fig)
    return img
