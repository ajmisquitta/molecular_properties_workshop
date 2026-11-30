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


def _details(summary: str, text: str):
    """A markdown cell holding a collapsed <details> block (expands on click in Jupyter, JupyterLab, VS Code).

    The blank lines around the body are needed for the markdown inside to be rendered.
    """
    body = textwrap.dedent(text).strip("\n")
    return nbformat.v4.new_markdown_cell(f"<details>\n<summary><b>{summary}</b></summary>\n\n{body}\n\n</details>")


def hint(text: str, label: str = "Hint"):
    """Collapsed hint, placed directly after an exercise."""
    return _details(label, text)


def solution(title: str, text: str):
    """Collapsed solution for the Solutions section at the end of a notebook."""
    return _details(f"Solution {title}", text)
