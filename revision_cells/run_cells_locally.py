"""Run the revision cells outside Colab, with the notebook's own definitions.

Usage:
    python -P run_cells_locally.py <notebook.ipynb> <project_dir> [--api [MAX_USD]] [--only CELL.py]

<project_dir> holds results/, data/ and configs/ (the release root, or the Drive folder
Confidence_Gated_SmartGrid_Negotiation). It is only read: results, data and configs are copied
to ./local_run next to this file, and the cells read and write there.

Without --api, the four cells that need no API run (validator, statistics, gate tables, span
check). With --api, the three extractor cells also run (repeated runs, Tables S7 and S9), using
OPENAI_API_KEY from the environment; API calls stop once the cost at the notebook's prices
passes MAX_USD (default 3). --only runs one cell, e.g. --only opaque_id_rerun_cell.py --api 3.
"""
import ast
import copy
import json
import re
import shutil
import sys
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from typing import List, Literal, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

def option(name, default=None):
    """Value following a command-line flag, or the default when the flag has no value."""
    if name not in sys.argv:
        return default
    i = sys.argv.index(name) + 1
    return sys.argv[i] if i < len(sys.argv) and not sys.argv[i].startswith("--") else default


HERE = Path(__file__).resolve().parent
NOTEBOOK, SOURCE = Path(sys.argv[1]), Path(sys.argv[2])
RUN_API = "--api" in sys.argv
MAX_USD = float(option("--api", 3.0))
ONLY = option("--only")                               # run a single cell file
INPUT_USD_PER_M, OUTPUT_USD_PER_M = 2.00, 12.00      # the notebook's price constants

# Definitions taken from the notebook (last definition of each name wins, as in Colab), up to the
# continuation after the runtime reset, whose cells rebuilt some of these names.
RESET = "**Continuation after the runtime reset.**"
NAMES = ["outcome_to_offer", "validate_hard_offer",
         "LLMExtractedEvidence", "LLMExtractionOutputV2", "APIExtractedEvidence",
         "APIExtractionOutputV2", "norm_num", "semantic_signature", "validate_llm_payload",
         "satisfies_constraint", "assess_extraction_consistency", "compute_language_gate",
         "apply_gated_language_update", "apply_gated_language_update_v2",
         "apply_gated_language_update_v3", "apply_gated_language_update_v4"]
CELLS = [ONLY] if ONLY else (
    ["validator_failure_paths_cell.py", "provider_level_stats_cell.py", "gate_component_tables_cell.py",
     "span_grounding_cell.py"]
    + (["llm_stability_rerun_cell.py", "plausible_error_llm_cell.py",
        "hard_message_confidence_cell.py"] if RUN_API else []))


MAGIC = re.compile(r"^\s*(%|!(?!=))")   # Colab magics; a line starting with "!=" is Python


def notebook_definitions(path):
    found = {}
    for cell in json.load(open(path, encoding="utf-8"))["cells"]:
        if "".join(cell["source"]).startswith(RESET):
            break
        if cell["cell_type"] != "code":
            continue
        src = "\n".join(line for line in "".join(cell["source"]).splitlines()
                        if not MAGIC.match(line))
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in NAMES:
                found[node.name] = ast.get_source_segment(src, node)
    missing = [n for n in NAMES if n not in found]
    assert not missing, f"Not defined in the notebook: {missing}"
    return found


class BudgetedResponses:
    """The rerun cell has no budget guard; refuse further calls once the cap is reached."""

    def __init__(self, responses, max_usd):
        self.responses, self.max_usd, self.spent = responses, max_usd, 0.0

    def parse(self, **kwargs):
        if self.spent >= self.max_usd:
            raise RuntimeError(f"budget cap ${self.max_usd:.2f} reached")
        response = self.responses.parse(**kwargs)
        if response.usage is not None:
            self.spent += (response.usage.input_tokens * INPUT_USD_PER_M
                           + response.usage.output_tokens * OUTPUT_USD_PER_M) / 1e6
        return response


# ---- working copy: the originals are never written ----
PROJECT = HERE / "local_run"
for sub in ["results", "data", "configs"]:
    shutil.copytree(SOURCE / sub, PROJECT / sub, dirs_exist_ok=True)   # keeps earlier outputs (resume)

freeze = json.load(open(PROJECT / "configs" / "development_freeze_v1.json", encoding="utf-8"))
g = {"__name__": "__main__", "BaseModel": BaseModel, "ConfigDict": ConfigDict, "Field": Field,
     "ValidationError": ValidationError, "model_validator": model_validator,
     "Optional": Optional, "List": List, "Literal": Literal, "np": np, "pd": pd, "copy": copy,
     "PROJECT": PROJECT, "CELL_DIR": HERE,
     "ISSUES": freeze["negotiation"]["issues"],
     "LANG_ETA": freeze["language_fusion"]["eta_lang"],
     "profiles": pd.read_csv(PROJECT / "data" / "provider_profiles_v0.csv"),
     "INPUT_USD_PER_M": INPUT_USD_PER_M, "OUTPUT_USD_PER_M": OUTPUT_USD_PER_M}
g["ALL_OUTCOMES"] = list(product(*(g["ISSUES"][k] for k in
                                   ["q_kw", "start_min", "duration_min", "compensation_eur"])))
definitions = notebook_definitions(NOTEBOOK)
for name in NAMES:
    exec(definitions[name], g)
g["LLMExtractionOutput"] = g["LLMExtractionOutputV2"]     # the notebook rebinds this in cell 101

with open(PROJECT / "data" / "final_language_gold_v1.jsonl", encoding="utf-8") as f:
    samples = {r["sample_id"]: SimpleNamespace(**r) for r in map(json.loads, f)}
with open(PROJECT / "results" / "final_gpt_extraction_cache_v1.jsonl", encoding="utf-8") as f:
    cache = {r["sample_id"]: r for r in map(json.loads, f)}

# Self-check: the loaded gate code reproduces every logged gate decision of the paper.
logged = pd.read_csv(PROJECT / "results" / "final_gpt_gate_eval_v1.csv").set_index("sample_id")
for sid, record in cache.items():
    gate = g["compute_language_gate"](
        sample=samples[sid], raw_llm_payload=record["extraction"],
        authoritative_profile=g["profiles"].iloc[int(samples[sid].provider_id)].copy())
    assert bool(gate["apply_language_update"]) == bool(logged.loc[sid, "apply_update"]), sid
    assert abs(gate["g_t"] - logged.loc[sid, "g_t"]) < 1e-9, sid
print(f"Loaded {len(NAMES)} notebook definitions; gate code reproduces all {len(cache)} logged "
      f"decisions. Working copy: {PROJECT}")

if RUN_API:
    from openai import OpenAI          # reads OPENAI_API_KEY from the environment
    budget = BudgetedResponses(OpenAI().responses, MAX_USD)
    g.update({
        "client": SimpleNamespace(responses=budget),
        "LLM_MODEL_DEV": freeze["llm"]["development_model"],
        "EXTRACTION_PROMPT": (HERE / "EXTRACTION_PROMPT.txt").read_text(encoding="utf-8"),
        "final_sample_lookup": samples,
        "final_language_gold_index_df": pd.read_csv(PROJECT / "data" / "final_language_gold_v1_index.csv"),
        "gold_gate_validation_df": pd.read_csv(PROJECT / "data" / "final_language_gold_v1_gate_check.csv"),
        "cache_record_lookup": cache,
    })

try:
    for cell in CELLS:
        print(f"\n{'#' * 78}\n# {cell}\n{'#' * 78}", flush=True)
        exec(compile((HERE / cell).read_text(encoding="utf-8"), cell, "exec"), g)
finally:
    if RUN_API:
        print(f"\nAPI spend this run at notebook prices: ${budget.spent:.2f} (cap ${MAX_USD:.2f})")
print("\nAll cells finished.")
