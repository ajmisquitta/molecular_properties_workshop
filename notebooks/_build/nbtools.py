"""Minimal helpers to build notebooks from Python source (keeps diffs readable).

Each build script defines a list of cells with md("...") and code("...") and calls
write(path, cells).  Edit the build script, not the generated .ipynb.
"""

import textwrap
from pathlib import Path

import nbformat


def md(text: str):
    return nbformat.v4.new_markdown_cell(textwrap.dedent(text).strip("\n"))


def code(text: str):
    return nbformat.v4.new_code_cell(textwrap.dedent(text).strip("\n"))


def write(path, cells, kernel="python3"):
    nb = nbformat.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": kernel, "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    Path(path).write_text(nbformat.writes(nb))
    print(f"wrote {path} ({len(cells)} cells)")
