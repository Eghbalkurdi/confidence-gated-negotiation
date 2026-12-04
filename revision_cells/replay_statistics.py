"""Replay the statistical analysis offline and compare it with the stored outputs and the released tables.

Usage:
    python -P revision_cells/replay_statistics.py <notebook.ipynb> <project_dir>

Works in revision_cells/local_run/statistics_replay with a copy of the per-run results
(<project_dir>/results/final_canonical_evaluation_v1.csv) and makes no API calls. It runs the statistics cells
(notebook cells 187-195) in order, compares what each cell prints with its stored output, and compares the files
that cell 195 writes with the released ones. As in the original session, cell 192 stops at its last check after
it has computed the H2 tests; cell 193 replaces that check.
"""
import builtins
import contextlib
import io
import json
import linecache
import os
import re
import shutil
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

NOTEBOOK, SOURCE = Path(sys.argv[1]), Path(sys.argv[2])
WORK = Path(__file__).resolve().parent / "local_run" / "statistics_replay"
PER_RUN = "results/final_canonical_evaluation_v1.csv"
FILES = ["results/paper_table_h1_opponent_model_v1.csv", "results/paper_table_h2_robustness_v1.csv",
         "results/paper_table_h3_downstream_v1.csv", "results/paper_hypothesis_summary_v1.json"]
KEPT = ["a_better", "ties", "a_worse", "significant_holm_005"]   # counts and Holm decisions
MAGIC = re.compile(r"^\s*(%|!(?!=))")   # Colab magics; a line starting with "!=" is Python

cells = json.load(open(NOTEBOOK, encoding="utf-8"))["cells"]
start = next(i for i, c in enumerate(cells) if "".join(c["source"]).startswith("**Statistical analysis.**")) + 1
steps = range(start, len(cells))
assert all(cells[i]["cell_type"] == "code" for i in steps) and len(steps) == 9


def linux_open(file, mode="r", *args, **kwargs):
    """Colab ran on Linux, so text files were written with \\n line ends."""
    if "b" not in mode and not args and "newline" not in kwargs and any(m in mode for m in "wax+"):
        kwargs["newline"] = "\n"
    return builtins.open(file, mode, *args, **kwargs)


os.linesep = "\n"   # the default line end of pandas.to_csv
shutil.rmtree(WORK, ignore_errors=True)
(WORK / "results").mkdir(parents=True, exist_ok=True)
shutil.copy(SOURCE / PER_RUN, WORK / PER_RUN)
g = {"__name__": "__main__", "open": linux_open, "display": lambda *objs, **kw: print(*objs), "PROJECT": WORK}

for i in steps:
    name = f"cell {i}"
    src = "\n".join(l for l in "".join(cells[i]["source"]).splitlines() if not MAGIC.match(l))
    linecache.cache[name] = (len(src), None, src.splitlines(True), name)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            exec(compile(src, name, "exec"), g)
            status = "completed"
        except Exception as e:
            where = [l.strip() for l in traceback.format_exc().splitlines() if f'"{name}"' in l]
            status = f"stopped: {type(e).__name__} ({where[-1].split(', in')[0] if where else '?'})"
    stored = "".join("".join(o.get("text", "")) for o in cells[i]["outputs"] if o.get("output_type") == "stream")
    if not stored:
        print(f"{name}: {status}; no stored output")
        continue
    a, b = stored.splitlines(), buf.getvalue().splitlines()
    pairs = [(x, y) for x, y in zip(a, b) if x != y]
    if len(a) == len(b) and not pairs:
        print(f"{name}: {status}; prints its stored output")
    else:
        print(f"{name}: {status}; {len(pairs)} of {len(a)} printed lines differ from the stored output"
              + ("" if len(a) == len(b) else f" (and {len(b)} lines instead of {len(a)})"))
        for x, y in pairs:
            print(f"    stored: {x.strip()}\n    replay: {y.strip()}")

ok = True
for f in FILES:
    a, b = WORK / f, SOURCE / f
    if not a.exists():
        print(f"{f}: NOT WRITTEN")
        ok = False
        continue
    if a.read_bytes() == b.read_bytes():
        print(f"{f}: identical to the release")
        continue
    if f.endswith(".json"):
        print(f"{f}: DIFFERENT")
        ok = False
        continue
    x, y = pd.read_csv(a), pd.read_csv(b)
    kept = x.shape == y.shape and all(x[c].equals(y[c]) for c in KEPT)
    ok &= kept
    notes = []
    for col in y.columns:
        if pd.api.types.is_numeric_dtype(y[col]):
            off = ~np.isclose(x[col].to_numpy(float), y[col].to_numpy(float), rtol=0, atol=1e-12, equal_nan=True)
        else:
            off = (x[col].astype(str) != y[col].astype(str)).to_numpy()
        notes += [f"    {y.at[r, 'contrast']}, {y.at[r, 'metric']}, {col}: release {y.at[r, col]}, replay {x.at[r, col]}"
                  for r in np.flatnonzero(off)]
    print(f"{f}: counts and Holm decisions {'equal' if kept else 'DIFFER from'} the release; other values differ"
          + (":" if notes else " only below 1e-12"))
    if notes:
        print("\n".join(notes))
sys.exit(0 if ok else 1)
