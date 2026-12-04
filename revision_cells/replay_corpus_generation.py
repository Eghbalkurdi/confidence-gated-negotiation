"""Replay the corpus generation offline and compare it with the released files.

Usage:
    python -P revision_cells/replay_corpus_generation.py <notebook.ipynb> <project_dir>

Works in a copy of <project_dir>'s data/ and configs/ (revision_cells/local_run/corpus_replay) and makes
no API calls. It runs the corpus generator (notebook cell 121) and the correction cells 122-124 with the
definitions the notebook made before them. As in the original session, the generator stops at its gate
check, which fails for the 25 history-conflict records, and writes nothing; the diagnostic cell 123 stops
with a KeyError and writes nothing; cell 124 writes the corpus, index, gate check, and manifest, which must
equal the released files byte for byte.
"""
import ast
import builtins
import contextlib
import copy
import hashlib
import io
import json
import linecache
import os
import re
import shutil
import sys
import traceback
from itertools import product
from pathlib import Path
from typing import List, Literal, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

NOTEBOOK, SOURCE = Path(sys.argv[1]), Path(sys.argv[2])
WORK = Path(__file__).resolve().parent / "local_run" / "corpus_replay"
FILES = ["data/final_language_gold_v1.jsonl", "data/final_language_gold_v1_index.csv",
         "data/final_language_gold_v1_gate_check.csv", "configs/final_language_gold_v1_manifest.json"]
STEPS = [   # (role, first line of the cell)
    ("generator", 'print("=== FINAL GOLD LANGUAGE CORPUS V1: GENERATION + VALIDATION ===")'),
    ("diagnostic", 'print("=== GOLD CORPUS GATE FAILURE DIAGNOSTIC ===")'),
    ("diagnostic", 'print("=== HISTORY-CONFLICT CHECKER DIAGNOSTIC ===")'),
    ("correction", 'print("=== FINAL GOLD CORPUS PATCH: HISTORY-CONTEXT INTERFACE ===")')]
# Names these cells take from earlier cells.
NAMES = {"minute_to_clock", "outcome_to_offer", "GoldEvidence", "LanguageSample", "GoldEvidenceV2",
         "LanguageSampleV2", "sample_004", "LLMExtractedEvidence", "LLMExtractionOutput",
         "LLMExtractionOutputV2", "APIExtractedEvidence", "APIExtractionOutputV2", "gold_to_mock_llm_output",
         "satisfies_constraint", "validate_llm_payload", "assess_extraction_consistency",
         "compute_language_gate", "DEVELOPMENT_PROVIDER_IDS", "EVALUATION_PROVIDER_IDS"}
MAGIC = re.compile(r"^\s*(%|!(?!=))")   # Colab magics; a line starting with "!=" is Python

cells = json.load(open(NOTEBOOK, encoding="utf-8"))["cells"]
source = lambda c: "\n".join(l for l in "".join(c["source"]).splitlines() if not MAGIC.match(l))
index = [next(i for i, c in enumerate(cells) if "".join(c["source"]).split("\n", 1)[0] == line)
         for _, line in STEPS]


def linux_open(file, mode="r", *args, **kwargs):
    """Colab ran on Linux, so text files were written with \\n line ends."""
    if "b" not in mode and not args and "newline" not in kwargs and any(m in mode for m in "wax+"):
        kwargs["newline"] = "\n"
    return builtins.open(file, mode, *args, **kwargs)


os.linesep = "\n"   # the default line end of pandas.to_csv

shutil.rmtree(WORK, ignore_errors=True)
for sub in ["data", "configs"]:
    shutil.copytree(SOURCE / sub, WORK / sub, dirs_exist_ok=True)
for f in FILES:
    (WORK / f).unlink()

freeze = json.load(open(WORK / "configs" / "development_freeze_v1.json", encoding="utf-8"))
g = {"__name__": "__main__", "open": linux_open, "display": lambda *objs, **kw: print(*objs),
     "BaseModel": BaseModel, "ConfigDict": ConfigDict, "Field": Field, "ValidationError": ValidationError,
     "model_validator": model_validator, "Optional": Optional, "List": List, "Literal": Literal,
     "np": np, "pd": pd, "copy": copy, "PROJECT": WORK,
     "ISSUES": freeze["negotiation"]["issues"], "LANG_ETA": freeze["language_fusion"]["eta_lang"],
     "profiles": pd.read_csv(WORK / "data" / "provider_profiles_v0.csv")}
g["ALL_OUTCOMES"] = list(product(*(g["ISSUES"][k] for k in ["q_kw", "start_min", "duration_min", "compensation_eur"])))

# Earlier bindings of NAMES, in notebook order (so sample_004 is built with the schema of its own cell).
for c in cells[:index[0]]:
    if c["cell_type"] != "code":
        continue
    src = source(c)
    try:
        tree = ast.parse(src)
    except SyntaxError:
        continue
    for node in tree.body:
        bound = ([node.name] if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else
                 [t.id for t in node.targets if isinstance(t, ast.Name)] if isinstance(node, ast.Assign) else [])
        if NAMES & set(bound):
            exec(ast.get_source_segment(src, node), g)


def run(i):
    name = f"cell {i}"
    src = source(cells[i])
    linecache.cache[name] = (len(src), None, src.splitlines(True), name)   # for inspect.getsource
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            exec(compile(src, name, "exec"), g)
            return "completed"
        except Exception as e:
            where = [l.strip() for l in traceback.format_exc().splitlines() if f'"{name}"' in l]
            return f"stopped: {type(e).__name__} {e} ({where[-1].split(', in')[0] if where else '?'})"


released = open(SOURCE / FILES[0], encoding="utf-8").read().splitlines()
for (role, _), i in zip(STEPS, index):
    print(f"cell {i} ({role}): {run(i)}")
    if role == "generator":
        check = g["gold_gate_validation_df"]
        bad = check.loc[~check["valid"].astype(bool), "slot"].value_counts().to_dict()
        records = [json.dumps(s.model_dump(), ensure_ascii=False) for s in g["final_language_samples"]]
        same = [a == b for a, b in zip(records, released)]
        fields = {k for a, b, s in zip(records, released, same) if not s
                  for k, v in json.loads(a).items() if json.loads(b).get(k) != v}
        print(f"    gate check: {int(check['valid'].sum())} of {len(check)} valid; failing: {bad}")
        print(f"    records before the correction: {sum(same)} of {len(released)} equal the released corpus;"
              f" the others differ in {sorted(fields)}")

ok = True
for f in FILES:
    a, b = WORK / f, SOURCE / f
    same = a.exists() and a.read_bytes() == b.read_bytes()
    ok &= same
    print(f"{f}: {'identical to the release' if same else 'DIFFERENT' if a.exists() else 'NOT WRITTEN'}"
          f"  (SHA-256 {hashlib.sha256(b.read_bytes()).hexdigest()[:16]}...)")
sys.exit(0 if ok else 1)
