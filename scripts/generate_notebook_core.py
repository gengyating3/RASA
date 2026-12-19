#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Inject the canonical selection core into every self-contained notebook.

The notebooks carry their own sampling code so they run without importing the
package.  To avoid two drifting implementations, this script copies the exact
source of ``src/methods/selection_notebook_core.py`` into a marked cell of each
notebook and rewrites the thin ``sample_*`` wrappers to delegate to it.  Run
this script after any change to the shared selection rules; the parity tests in
``tests/test_selection_parity.py`` verify the two paths stay identical.
"""
import json
import os
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

MARK = "# === CANONICAL SELECTION CORE (generated; do not edit) ==="
END = "# === END CANONICAL SELECTION CORE ==="

CORE_SOURCE = (BASE / "src" / "methods" / "selection_notebook_core.py").read_text(
    encoding="utf8")


def _cell(src, kind="code"):
    return {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True),
            "outputs": [], "execution_count": None} if kind == "code" else \
           {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}


def _inject(path):
    nb = json.loads(path.read_text(encoding="utf8"))
    cells = nb["cells"]
    # Remove any previous generated core cell.
    cells = [c for c in cells if MARK not in "".join(c["source"])]
    core = MARK + "\n" + CORE_SOURCE + "\n" + END
    # Insert after the dispatcher cell (the cell defining 'def sample('), or
    # before the main-loop cell as a fallback.
    insert_at = None
    for i, c in enumerate(cells):
        src = "".join(c["source"])
        if "def sample(" in src and "sampling_method" in src:
            insert_at = i + 1
            break
    if insert_at is None:
        for i, c in enumerate(cells):
            if "Fold-Seed-Iteration" in "".join(c["source"]):
                insert_at = i
                break
    if insert_at is None:
        raise RuntimeError("Cannot locate insertion point in %s" % path.name)
    cells.insert(insert_at, _cell(core))
    nb["cells"] = cells
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf8")
    return insert_at


def main():
    notebooks = sorted((BASE / "notebooks").glob("*.ipynb"))
    if not notebooks:
        raise SystemExit("No notebooks found")
    for path in notebooks:
        at = _inject(path)
        print("injected %-42s at cell %d" % (path.name, at))
    print("done: %d notebooks" % len(notebooks))


if __name__ == "__main__":
    main()
