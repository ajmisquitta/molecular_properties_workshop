r"""Reading and writing multipole models.

Two formats are supported.

1. **JSON** (``dmtools-multipoles/1``), the tutorial's own self-describing
   format: positions in bohr, moments in e a0^l labelled by Stone's labels,
   plus free-form provenance.

2. **Multipole "punch" files** as written by GDMA and read by ORIENT and
   CamCASP.  Each site is introduced by a line

       <label>  x  y  z  [Type <type>]  Rank <L>

   (positions in bohr unless a preceding ``Units angstrom`` line says
   otherwise) followed by the (L+1)^2 moments in Stone's order
   Q00; Q10 Q11c Q11s; Q20 Q21c Q21s Q22c Q22s; ..., one rank per group
   of lines with at most five values per line.  Lines starting with ``!``
   are comments.  The reader is free-format, so both the GDMA layout and the
   ORIENT/CamCASP layout (with ``Type`` and indented continuation lines) are
   accepted.  The writer can produce either layout.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import harmonics as h
from .moments import SiteMultipoles
from .units import ANGSTROM_TO_BOHR

__all__ = ["to_json", "from_json", "write_punch", "read_punch", "SCHEMA"]

SCHEMA = "dmtools-multipoles/1"
CONVENTION = "Stone2013-real-Racah"


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------

def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def to_json(model: SiteMultipoles, path=None, indent: int = 1) -> str:
    """Serialise a model; write it to `path` if given. Returns the JSON text."""
    labs = h.labels(model.lmax)
    sites = []
    for i, name in enumerate(model.labels):
        site = {"label": name, "position": model.positions[i].tolist(),
                "Q": {lab: float(v) for lab, v in zip(labs, model.Q[i])}}
        for key in ("site_types", "site_Z"):
            if key in model.meta and len(model.meta[key]) == model.nsite:
                site[key[5:]] = _jsonable(model.meta[key][i])
        sites.append(site)
    doc = {"schema": SCHEMA, "convention": CONVENTION,
           "units": {"length": "bohr", "moments": "e a0^l"},
           "lmax": model.lmax, "sites": sites, "meta": _jsonable(model.meta)}
    text = json.dumps(doc, indent=indent)
    if path is not None:
        Path(path).write_text(text + "\n")
    return text


def from_json(source) -> SiteMultipoles:
    """Read a model from a JSON file path or JSON text."""
    # JSON text starts with '{'; anything else is a path.  (Do not probe the
    # filesystem with the text itself: macOS raises ENAMETOOLONG for long strings.)
    if isinstance(source, str) and source.lstrip().startswith("{"):
        doc = json.loads(source)
    else:
        doc = json.loads(Path(source).read_text())
    if doc.get("schema") != SCHEMA:
        raise ValueError(f"not a {SCHEMA} document (schema={doc.get('schema')!r})")
    if doc.get("units", {}).get("length", "bohr") != "bohr":
        raise ValueError("only bohr positions are supported")
    lmax = int(doc["lmax"])
    labs = h.labels(lmax)
    names, pos, Q = [], [], []
    for s in doc["sites"]:
        names.append(s["label"])
        pos.append(s["position"])
        Q.append([float(s["Q"].get(lab, 0.0)) for lab in labs])
    return SiteMultipoles(names, np.array(pos), np.array(Q), lmax, dict(doc.get("meta", {})))


# ---------------------------------------------------------------------------
# Punch files (GDMA / ORIENT / CamCASP)
# ---------------------------------------------------------------------------

def read_punch(path, lmax: int | None = None) -> SiteMultipoles:
    """Read a GDMA/ORIENT/CamCASP multipole file.

    Sites may have different ranks; the model's lmax is the largest (or the
    `lmax` argument), and missing higher-rank moments are zero.  Site types,
    individual ranks and header comments are kept in ``meta``.
    """
    lines = Path(path).read_text().splitlines()
    scale = 1.0
    comments, names, types, ranks, pos, values = [], [], [], [], [], []
    i = 0
    while i < len(lines):
        raw = lines[i].strip()
        i += 1
        if not raw:
            continue
        if raw.startswith("!"):
            comments.append(raw.lstrip("!").strip())
            continue
        toks = raw.split()
        low = [t.lower() for t in toks]
        if low[0] == "units":
            unit = low[1] if len(low) > 1 else "bohr"
            if unit.startswith("ang"):
                scale = ANGSTROM_TO_BOHR
            elif unit.startswith("bohr"):
                scale = 1.0
            else:
                raise ValueError(f"unknown length unit {toks[1]!r}")
            continue
        if "rank" not in low:
            raise ValueError(f"{path}: unexpected line {i}: {raw!r}")
        L = int(toks[low.index("rank") + 1])
        typ = toks[low.index("type") + 1] if "type" in low else None
        names.append(toks[0])
        pos.append([float(x) * scale for x in toks[1:4]])
        types.append(typ)
        ranks.append(L)
        vals: list[float] = []
        need = h.ncomp(L)
        while len(vals) < need:
            if i >= len(lines):
                raise ValueError(f"{path}: file ends inside the moments of site {toks[0]}")
            line = lines[i].strip()
            i += 1
            if not line or line.startswith("!"):
                continue
            vals.extend(float(x) for x in line.split())
        if len(vals) != need:
            raise ValueError(f"{path}: site {toks[0]} has {len(vals)} values, expected {need}")
        values.append(vals)
    if not names:
        raise ValueError(f"{path}: no sites found")
    L = max(ranks) if lmax is None else lmax
    Q = np.zeros((len(names), h.ncomp(L)))
    for s, vals in enumerate(values):
        n = min(len(vals), h.ncomp(L))
        Q[s, :n] = vals[:n]
    meta = {"source": str(path), "comments": comments, "site_ranks": ranks}
    if any(t is not None for t in types):
        meta["site_types"] = types
    return SiteMultipoles(names, np.array(pos), Q, L, meta)


def _rank_lines(vals, width: int, decimals: int, indent_continuation: bool) -> list[str]:
    out = []
    for start in range(0, len(vals), 5):
        chunk = vals[start:start + 5]
        prefix = " " * width if (indent_continuation and start > 0) else ""
        out.append(prefix + "".join(f"{v:{width}.{decimals}f}" for v in chunk))
    return out


def write_punch(model: SiteMultipoles, path=None, style: str = "gdma",
                title: str | None = None, comments=None, site_types=None) -> str:
    """Write a GDMA- or ORIENT/CamCASP-style multipole file (positions in bohr).

    style : 'gdma' (``label x y z Rank L``, %17.10f moments) or
            'orient' (adds ``Type``; %15.6f moments, indented continuation lines).
    Returns the text; writes it to `path` if given.
    """
    if style not in ("gdma", "orient"):
        raise ValueError("style must be 'gdma' or 'orient'")
    lines = []
    if title:
        lines.append(f"!  {title}")
    for c in (comments or []):
        lines.append(f"!  {c}")
    lines.append("")
    types = site_types or model.meta.get("site_types") or [None] * model.nsite
    for s, name in enumerate(model.labels):
        x, y, z = model.positions[s]
        if style == "gdma":
            lines.append(f"{name:<8s}{x:16.10f}{y:16.10f}{z:16.10f}    Rank {model.lmax:2d}")
            width, dec, indent = 17, 10, False
        else:
            typ = types[s] or "".join(ch for ch in name if ch.isalpha()) or name
            lines.append(f"  {name:<2s}{x:15.8f}{y:15.8f}{z:15.8f}     Type {typ:>4s}      Rank {model.lmax:3d}")
            width, dec, indent = 15, 6, True
        for l in range(model.lmax + 1):
            lines.extend(_rank_lines(model.Q[s, l * l:(l + 1) ** 2], width, dec, indent))
        lines.append("")
    text = "\n".join(lines).rstrip("\n") + "\n"
    if path is not None:
        Path(path).write_text(text)
    return text
