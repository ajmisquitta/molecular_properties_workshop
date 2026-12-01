#!/usr/bin/env python
"""List review comments marked with a tag (default "AJM:") in notebooks and Markdown files.

Comments can be written anywhere in the session log (docs/log/*.md), in notebook copies (notebooks/*.ipynb, markdown
or code cells), or in other Markdown and Python files of the repository. A handled comment is marked "AJM (done):",
followed by a line starting with "Claude:"; only open comments are listed unless --all is given.

    python scripts/collect_comments.py                 # open comments in docs/log, notebooks, docs, scripts
    python scripts/collect_comments.py --all           # include handled ones
    python scripts/collect_comments.py notebooks/01_multipoles_psi4_hortonpart_ajm.ipynb

For each comment: the file, where it is (line, or cell number and line within the cell), the comment, and the text
just before it, so that it can be read without opening the file.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATHS = ["docs/log", "notebooks", "docs", "scripts"]


def _context(lines, k, n=2):
    """Up to n non-empty lines before line k (the text the comment refers to), shortened."""
    out = [ln.strip() for ln in lines[max(0, k - 6):k] if ln.strip() and "AJM" not in ln]
    return [ln[:150] for ln in out[-n:]]


_CODE_SPAN = re.compile(r"`[^`]*`")


def scan_text(lines, open_re, done_re, include_done):
    """Yield (line index, comment text, done?) for every tagged line.

    A marker inside inline code (`AJM:`) is ignored, so the convention can be described without creating a comment.
    """
    for k, raw in enumerate(lines):
        ln = _CODE_SPAN.sub("", raw)
        if done_re.search(ln):
            if include_done:
                yield k, raw.strip(), True
        elif open_re.search(ln):
            yield k, raw.strip(), False


def iter_files(paths):
    seen = set()
    for p in paths:
        p = (ROOT / p) if not Path(p).is_absolute() else Path(p)
        files = [p] if p.is_file() else sorted(list(p.rglob("*.md")) + list(p.rglob("*.ipynb")) + list(p.rglob("*.py")))
        for f in files:
            # README files explain the convention (and so contain the marker); this script likewise
            if ".ipynb_checkpoints" in f.parts or f.name in (Path(__file__).name, "README.md") or f in seen:
                continue
            seen.add(f)
            yield f


def main(argv=None):
    """Command-line entry point (see the module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", default=DEFAULT_PATHS)
    ap.add_argument("--tag", default="AJM", help="comment marker (default AJM)")
    ap.add_argument("--all", action="store_true", help="also list handled comments ('<tag> (done):')")
    args = ap.parse_args(argv)
    open_re = re.compile(rf"\b{re.escape(args.tag)}:")
    done_re = re.compile(rf"\b{re.escape(args.tag)} \(done\):")

    n_open = n_done = 0
    for f in iter_files(args.paths):
        rel = f.relative_to(ROOT) if f.is_relative_to(ROOT) else f
        hits = []
        if f.suffix == ".ipynb":
            try:
                cells = json.loads(f.read_text())["cells"]
            except (json.JSONDecodeError, KeyError):
                continue
            for c, cell in enumerate(cells):
                src = cell.get("source", "")
                lines = (src if isinstance(src, str) else "".join(src)).splitlines()
                for k, text, done in scan_text(lines, open_re, done_re, args.all):
                    hits.append((f"cell {c} ({cell.get('cell_type')}), line {k + 1}", text, done, _context(lines, k)))
        else:
            lines = f.read_text(errors="replace").splitlines()
            for k, text, done in scan_text(lines, open_re, done_re, args.all):
                hits.append((f"line {k + 1}", text, done, _context(lines, k)))
        if not hits:
            continue
        print(f"\n== {rel}")
        for where, text, done, ctx in hits:
            n_done += done
            n_open += not done
            print(f"  [{'done' if done else 'open'}] {where}: {text}")
            for c in ctx:
                print(f"         | {c}")
    print(f"\n{n_open} open comment(s)" + (f", {n_done} handled" if args.all else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
